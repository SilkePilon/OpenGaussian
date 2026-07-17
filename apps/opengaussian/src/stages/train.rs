//! Train stage panel: configure and run Gaussian-splat training with a live
//! splat preview in the shared viewport, progress readouts, a PSNR /
//! splat-count chart, pause/resume/stop, and a one-shot automatic retry with
//! reduced settings when the GPU runs out of memory.
//!
//! [`og_train::TrainSession::start`] spawns its driver on tokio (the call
//! happens inside `crate::runtime().enter()`); [`og_train::TrainEvent`]s come
//! back over a tokio mpsc channel drained with `glib::spawn_future_local`
//! (the pattern used throughout the app). The session itself is stored on
//! [`crate::window::Window`] so it outlives the run — the Export stage
//! (Task 16) reads the trained splats from it. Live preview is free after
//! `Viewport::set_splat_view`: the viewport polls the session's splat slot
//! every render tick.

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Stage, StageStatus};
use og_train::{TrainEvent, TrainSession, TrainSettings};
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

use crate::metrics_chart::{MetricsChart, Series};

/// Resolution cap applied when retrying after an out-of-memory failure.
const OOM_RETRY_MAX_RESOLUTION: u32 = 1600;

/// Whether a failure message looks like a GPU out-of-memory condition.
fn is_oom(msg: &str) -> bool {
    let msg = msg.to_ascii_lowercase();
    ["out of memory", "outofmemory", "allocation"]
        .iter()
        .any(|needle| msg.contains(needle))
}

/// Settings for the automatic OOM retry: half the splat budget, resolution
/// capped at [`OOM_RETRY_MAX_RESOLUTION`], everything else unchanged.
fn reduced_for_oom(settings: &TrainSettings) -> TrainSettings {
    TrainSettings {
        max_splats: (settings.max_splats / 2).max(1),
        max_resolution: settings.max_resolution.min(OOM_RETRY_MAX_RESOLUTION),
        ..settings.clone()
    }
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct TrainPanel {
        /// Success summary after a finished/stopped run; hidden otherwise.
        pub banner: adw::Banner,
        /// Named children: "settings", "running", "failed", "nogpu".
        pub state_stack: gtk::Stack,
        pub steps_row: adw::SpinRow,
        pub sh_row: adw::SpinRow,
        pub max_splats_row: adw::SpinRow,
        pub max_res_row: adw::SpinRow,
        pub eval_row: adw::SpinRow,
        pub start_btn: gtk::Button,
        pub status_label: gtk::Label,
        pub progress: gtk::ProgressBar,
        pub splat_label: gtk::Label,
        pub elapsed_label: gtk::Label,
        pub chart: MetricsChart,
        pub pause_btn: gtk::Button,
        pub stop_btn: gtk::Button,
        /// Opens the live splat preview in the pop-out viewer window.
        pub view_btn: gtk::Button,
        pub failed_page: adw::StatusPage,
        pub running: Cell<bool>,
        pub paused: Cell<bool>,
        /// One automatic OOM retry per user-started run.
        pub oom_retried: Cell<bool>,
        /// Bumped whenever a session starts or a run terminally ends, so
        /// event loops of replaced sessions stop applying stale events.
        pub epoch: Cell<u64>,
        /// Settings of the running session — the basis for the OOM retry.
        pub run_settings: RefCell<TrainSettings>,
        /// Latest iteration seen this run; persisted on finish.
        pub last_iter: Cell<u32>,
        /// Elapsed time accumulated over previous un-paused spans.
        pub elapsed_base: Cell<Duration>,
        /// When the current un-paused span began; `None` while paused.
        pub span_started: Cell<Option<Instant>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for TrainPanel {
        const NAME: &'static str = "OgTrainPanel";
        type Type = super::TrainPanel;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for TrainPanel {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();

            self.banner.set_revealed(false);

            // --- "settings": training knobs + Start button ---
            let spin =
                |row: &adw::SpinRow, title: &str, subtitle: &str, cfg: (f64, f64, f64, f64)| {
                    let (min, max, step, value) = cfg;
                    row.set_title(title);
                    row.set_subtitle(subtitle);
                    row.set_adjustment(Some(&gtk::Adjustment::new(
                        value,
                        min,
                        max,
                        step,
                        step * 10.0,
                        0.0,
                    )));
                    row.set_value(value);
                };
            spin(
                &self.steps_row,
                "Steps",
                "Total training iterations",
                (1_000.0, 100_000.0, 1_000.0, 30_000.0),
            );
            spin(
                &self.sh_row,
                "SH degree",
                "Higher captures more view-dependent color",
                (0.0, 3.0, 1.0, 3.0),
            );
            spin(
                &self.max_splats_row,
                "Max splats",
                "Upper bound during densification",
                (100_000.0, 10_000_000.0, 100_000.0, 3_000_000.0),
            );
            spin(
                &self.max_res_row,
                "Max resolution",
                "Longest image side used for training, in pixels",
                (512.0, 4096.0, 64.0, 1920.0),
            );
            spin(
                &self.eval_row,
                "Eval every",
                "Steps between PSNR/SSIM evaluations",
                (100.0, 10_000.0, 100.0, 1_000.0),
            );

            let group = adw::PreferencesGroup::new();
            group.set_title("Training Settings");
            group.add(&self.steps_row);
            group.add(&self.sh_row);
            group.add(&self.max_splats_row);
            group.add(&self.max_res_row);
            group.add(&self.eval_row);

            self.start_btn.set_label("Start Training");
            self.start_btn.add_css_class("suggested-action");
            self.start_btn.add_css_class("pill");
            self.start_btn.set_halign(gtk::Align::Center);

            let settings_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            settings_box.append(&group);
            settings_box.append(&self.start_btn);
            let settings_clamp = adw::Clamp::builder()
                .maximum_size(480)
                .child(&settings_box)
                .build();
            let settings_scrolled = gtk::ScrolledWindow::builder()
                .child(&settings_clamp)
                .hscrollbar_policy(gtk::PolicyType::Never)
                .build();

            // --- "running": status + progress + readouts + chart + controls ---
            self.status_label.add_css_class("title-4");
            self.progress.set_show_text(true);
            self.splat_label.add_css_class("dim-label");
            self.splat_label.add_css_class("numeric");
            self.elapsed_label.add_css_class("dim-label");
            self.elapsed_label.add_css_class("numeric");

            let readouts = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            readouts.append(&self.splat_label);
            let spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
            spacer.set_hexpand(true);
            readouts.append(&spacer);
            readouts.append(&self.elapsed_label);

            self.pause_btn.set_label("Pause");
            self.pause_btn.add_css_class("pill");
            self.stop_btn.set_label("Stop");
            self.stop_btn.add_css_class("pill");
            self.stop_btn.add_css_class("destructive-action");
            let controls = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            controls.set_halign(gtk::Align::Center);
            controls.append(&self.pause_btn);
            controls.append(&self.stop_btn);

            self.view_btn.set_label("Open 3D View");
            self.view_btn.add_css_class("pill");
            self.view_btn.set_action_name(Some("win.open-3d-view"));
            controls.append(&self.view_btn);

            let running_box = gtk::Box::new(gtk::Orientation::Vertical, 8);
            running_box.append(&self.status_label);
            running_box.append(&self.progress);
            running_box.append(&readouts);
            running_box.append(&self.chart);
            running_box.append(&controls);
            let running_clamp = adw::Clamp::builder()
                .maximum_size(640)
                .child(&running_box)
                .build();

            // --- "failed": error status page (description set per error) ---
            let retry_btn = gtk::Button::with_label("Back to Settings");
            retry_btn.add_css_class("pill");
            retry_btn.set_halign(gtk::Align::Center);
            self.failed_page
                .set_icon_name(Some("dialog-error-symbolic"));
            self.failed_page.set_title("Training Failed");
            self.failed_page.set_child(Some(&retry_btn));
            let failed_scrolled = gtk::ScrolledWindow::builder()
                .child(&self.failed_page)
                .hscrollbar_policy(gtk::PolicyType::Never)
                .build();

            // --- "nogpu": training needs the viewer's GPU ---
            let nogpu_page = adw::StatusPage::builder()
                .icon_name("video-display-symbolic")
                .title("No Compatible GPU")
                .description("Training requires a Vulkan-capable GPU.")
                .build();

            self.state_stack
                .add_named(&settings_scrolled, Some("settings"));
            self.state_stack.add_named(&running_clamp, Some("running"));
            self.state_stack.add_named(&failed_scrolled, Some("failed"));
            self.state_stack.add_named(&nogpu_page, Some("nogpu"));
            self.state_stack.set_vexpand(true);

            let vbox = gtk::Box::new(gtk::Orientation::Vertical, 12);
            vbox.set_margin_top(12);
            vbox.set_margin_bottom(12);
            vbox.set_margin_start(12);
            vbox.set_margin_end(12);
            vbox.append(&self.banner);
            vbox.append(&self.state_stack);
            obj.set_child(Some(&vbox));

            // --- Interactions ---
            self.start_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.start_run()
            ));
            self.pause_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.toggle_pause()
            ));
            self.stop_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.confirm_stop()
            ));
            retry_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_idle_state()
            ));

            // Refresh whenever the panel becomes visible (stage selected /
            // project opened): GPU availability and the saved train state.
            obj.connect_map(|obj| obj.refresh_idle_state());
        }
    }

    impl WidgetImpl for TrainPanel {}
    impl BinImpl for TrainPanel {}
}

glib::wrapper! {
    pub struct TrainPanel(ObjectSubclass<imp::TrainPanel>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for TrainPanel {
    fn default() -> Self {
        glib::Object::new()
    }
}

impl TrainPanel {
    pub fn new() -> Self {
        Self::default()
    }

    /// The ancestor [`crate::window::Window`], once this widget is rooted.
    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

    /// Refresh the non-running UI: no-GPU guard, banner from saved train
    /// state, and the settings page. No-op mid-run.
    fn refresh_idle_state(&self) {
        let imp = self.imp();
        if imp.running.get() {
            return;
        }
        let Some(win) = self.window() else { return };
        if !win.viewport().gpu_available() {
            imp.state_stack.set_visible_child_name("nogpu");
            return;
        }
        if let Some(project) = win.project() {
            let train = project.borrow().meta.train.clone();
            if train.last_checkpoint.is_some() {
                imp.banner.set_title(&format!(
                    "Trained to iteration {} — splats ready for export",
                    train.last_iter
                ));
                imp.banner.set_revealed(true);
            } else {
                imp.banner.set_revealed(false);
            }
        }
        imp.state_stack.set_visible_child_name("settings");
    }

    /// The settings currently entered in the UI. `eval_split_every` is not
    /// exposed in v1 and stays at its default.
    fn read_settings(&self) -> TrainSettings {
        let imp = self.imp();
        TrainSettings {
            total_steps: imp.steps_row.value() as u32,
            sh_degree: imp.sh_row.value() as u32,
            max_splats: imp.max_splats_row.value() as u32,
            max_resolution: imp.max_res_row.value() as u32,
            eval_every: imp.eval_row.value() as u32,
            ..TrainSettings::default()
        }
    }

    /// Kick off a training run: validate preconditions, reset stale train
    /// state, switch the UI to Running, and start the first session.
    fn start_run(&self) {
        let imp = self.imp();
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        if imp.running.get() {
            return;
        }
        if !win.viewport().gpu_available() {
            imp.state_stack.set_visible_child_name("nogpu");
            return;
        }
        if !project.borrow().meta.sfm.done {
            win.show_toast("Run pose recovery first");
            return;
        }

        // A re-run replaces the checkpoints, so a previously Done stage must
        // not stay Done if this run fails or is stopped before any progress.
        {
            let mut p = project.borrow_mut();
            if p.meta.train.last_checkpoint.is_some() {
                p.meta.train = Default::default();
                if let Err(e) = p.save() {
                    tracing::error!("project save failed: {e}");
                    drop(p);
                    win.show_error_toast(&format!("Could not save project: {e}"));
                }
            }
        }

        // --- UI to Running ---
        imp.running.set(true);
        imp.paused.set(false);
        imp.oom_retried.set(false);
        imp.last_iter.set(0);
        imp.elapsed_base.set(Duration::ZERO);
        imp.span_started.set(Some(Instant::now()));
        imp.banner.set_revealed(false);
        imp.chart.clear();
        imp.status_label.set_text("Starting…");
        imp.progress.set_fraction(0.0);
        imp.progress.set_text(None);
        imp.splat_label.set_text("0 splats");
        imp.elapsed_label.set_text("0:00");
        imp.pause_btn.set_label("Pause");
        imp.state_stack.set_visible_child_name("running");
        win.refresh_stage_statuses(); // Export re-locks after the meta reset.
        win.set_stage_status(Stage::Train, &StageStatus::Running);

        // Elapsed ticker while running (paused time is excluded because the
        // pause folds the open span into `elapsed_base`).
        let weak = self.downgrade();
        glib::timeout_add_local(Duration::from_millis(500), move || match weak.upgrade() {
            Some(panel) if panel.imp().running.get() => {
                panel.update_elapsed();
                glib::ControlFlow::Continue
            }
            _ => glib::ControlFlow::Break,
        });

        self.start_session(self.read_settings());
    }

    /// Start one training session with `settings` and drain its events onto
    /// the main context. Called for the initial run and for the OOM retry.
    fn start_session(&self, settings: TrainSettings) {
        let imp = self.imp();
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        let project_dir = project.borrow().dir.clone();

        *imp.run_settings.borrow_mut() = settings.clone();
        imp.epoch.set(imp.epoch.get() + 1);
        let epoch = imp.epoch.get();

        // `TrainSession::start` spawns its driver on tokio, so enter the
        // runtime for the call. The shared burn device was registered by the
        // viewer warm-up at window construction, long before this point.
        let mut session = {
            let _guard = crate::runtime().enter();
            TrainSession::start(project_dir, settings)
        };
        let mut events = session.events();
        // The viewport polls this slot every render tick: the live preview.
        win.viewport().set_splat_view(session.splats());
        // Keep the session alive on the window — the Export stage (Task 16)
        // reads the trained splats from it after Done/stop. Replacing the
        // slot drops (and thereby aborts) any previous session.
        *win.train_session().borrow_mut() = Some(session);

        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            loop {
                let event = events.recv().await;
                let Some(panel) = weak.upgrade() else { break };
                if panel.imp().epoch.get() != epoch {
                    break; // A newer session (or a stop) superseded this one.
                }
                match event {
                    Some(event) => {
                        let terminal = matches!(event, TrainEvent::Done | TrainEvent::Failed(_));
                        panel.on_train_event(event);
                        if terminal {
                            break;
                        }
                    }
                    None => {
                        panel.on_stream_closed();
                        break;
                    }
                }
            }
        });
    }

    fn on_train_event(&self, event: TrainEvent) {
        let imp = self.imp();
        match event {
            TrainEvent::Loading => imp.status_label.set_text("Loading dataset…"),
            TrainEvent::DatasetReady { views } => {
                imp.status_label
                    .set_text(&format!("Training on {views} views"));
            }
            TrainEvent::Step { iter, total } => {
                imp.last_iter.set(iter);
                if total > 0 {
                    imp.progress
                        .set_fraction(f64::from(iter) / f64::from(total));
                }
                imp.progress.set_text(Some(&format!("{iter} / {total}")));
            }
            TrainEvent::Refined { splat_count } => {
                self.set_splat_count(splat_count);
                imp.chart
                    .push(Series::SplatCount, imp.last_iter.get(), splat_count as f32);
            }
            TrainEvent::Eval { iter, psnr, .. } => imp.chart.push(Series::Psnr, iter, psnr),
            TrainEvent::SplatsUpdated { count } => self.set_splat_count(count),
            TrainEvent::Warning(msg) => {
                tracing::warn!("training warning: {msg}");
                if let Some(win) = self.window() {
                    win.show_toast(&msg);
                }
            }
            TrainEvent::Done => self.finish_done(),
            TrainEvent::Failed(msg) => self.on_failed(msg),
        }
    }

    fn set_splat_count(&self, count: u32) {
        self.imp().splat_label.set_text(&format!(
            "{} splats",
            crate::chart_data::format_count(count)
        ));
    }

    fn update_elapsed(&self) {
        let imp = self.imp();
        let mut total = imp.elapsed_base.get();
        if let Some(started) = imp.span_started.get() {
            total += started.elapsed();
        }
        let secs = total.as_secs();
        let text = if secs >= 3600 {
            format!("{}:{:02}:{:02}", secs / 3600, (secs % 3600) / 60, secs % 60)
        } else {
            format!("{}:{:02}", secs / 60, secs % 60)
        };
        imp.elapsed_label.set_text(&text);
    }

    /// Pause/Resume toggle. Pausing freezes the training driver (a step
    /// already in flight still completes) and the elapsed clock; the sidebar
    /// stays on Running.
    fn toggle_pause(&self) {
        let imp = self.imp();
        if !imp.running.get() {
            return;
        }
        let Some(win) = self.window() else { return };
        let slot = win.train_session();
        let slot = slot.borrow();
        let Some(session) = slot.as_ref() else { return };
        if imp.paused.get() {
            session.resume();
            imp.paused.set(false);
            imp.span_started.set(Some(Instant::now()));
            imp.pause_btn.set_label("Pause");
            imp.status_label.set_text("Training…");
        } else {
            session.pause();
            imp.paused.set(true);
            if let Some(started) = imp.span_started.take() {
                imp.elapsed_base
                    .set(imp.elapsed_base.get() + started.elapsed());
            }
            imp.pause_btn.set_label("Resume");
            imp.status_label.set_text("Paused");
        }
    }

    fn confirm_stop(&self) {
        let Some(win) = self.window() else { return };
        let alert = adw::AlertDialog::builder()
            .heading("Stop Training?")
            .body("Current splats stay available for export.")
            .close_response("cancel")
            .default_response("cancel")
            .build();
        alert.add_responses(&[("cancel", "Cancel"), ("stop", "Stop")]);
        alert.set_response_appearance("stop", adw::ResponseAppearance::Destructive);
        let panel = self.clone();
        glib::spawn_future_local(async move {
            if alert.choose_future(Some(&win)).await == "stop" {
                panel.finish_stopped();
            }
        });
    }

    /// Stop the session and wind the run down. A run that made progress
    /// counts as trained — the last published splats stay readable on the
    /// kept-alive session, which is exactly what the stop dialog promises.
    fn finish_stopped(&self) {
        let imp = self.imp();
        if !imp.running.get() {
            return; // Training finished while the dialog was open.
        }
        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);
        let Some(win) = self.window() else { return };
        if let Some(session) = win.train_session().borrow().as_ref() {
            session.stop();
        }
        if imp.last_iter.get() > 0 {
            self.persist_train_state(&win, "stopped");
        }
        win.refresh_stage_statuses();
        win.show_toast("Training stopped");
        self.refresh_idle_state();
    }

    fn finish_done(&self) {
        let imp = self.imp();
        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);
        let Some(win) = self.window() else { return };
        self.persist_train_state(&win, "final");
        win.refresh_stage_statuses(); // Train Done; Export unlocks.
        win.show_toast("Training finished");
        self.refresh_idle_state();
    }

    fn on_failed(&self, msg: String) {
        let imp = self.imp();
        tracing::error!("training failed: {msg}");

        // Spec: one automatic retry with reduced settings on GPU OOM.
        if is_oom(&msg) && !imp.oom_retried.get() {
            imp.oom_retried.set(true);
            let reduced = reduced_for_oom(&imp.run_settings.borrow());
            if let Some(win) = self.window() {
                win.show_toast("Ran out of GPU memory — retrying with reduced settings.");
            }
            // The retry restarts from scratch: reset the per-run readouts,
            // but keep the elapsed clock going — it is one user-visible run.
            imp.last_iter.set(0);
            imp.chart.clear();
            imp.paused.set(false);
            imp.pause_btn.set_label("Pause");
            if imp.span_started.get().is_none() {
                imp.span_started.set(Some(Instant::now()));
            }
            imp.status_label.set_text("Retrying with reduced settings…");
            imp.progress.set_fraction(0.0);
            imp.progress.set_text(None);
            self.start_session(reduced);
            return;
        }

        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);
        imp.failed_page.set_description(Some(&msg));
        imp.state_stack.set_visible_child_name("failed");
        if let Some(win) = self.window() {
            win.set_stage_status(Stage::Train, &StageStatus::Failed(msg));
            win.show_toast("Training failed");
        }
    }

    /// The event stream ended without a terminal event: the driver was
    /// cancelled or the session was dropped from outside the panel (e.g. a
    /// different project was opened). Wind the UI back down without touching
    /// project state.
    fn on_stream_closed(&self) {
        let imp = self.imp();
        if !imp.running.get() {
            return;
        }
        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);
        if let Some(win) = self.window() {
            win.refresh_stage_statuses();
        }
        self.refresh_idle_state();
    }

    /// Persist the finished run into the project: `last_checkpoint` marks
    /// the Train stage Done (unlocking Export), `last_iter` records how far
    /// training got.
    fn persist_train_state(&self, win: &crate::window::Window, checkpoint: &str) {
        let Some(project) = win.project() else { return };
        let mut p = project.borrow_mut();
        p.meta.train.last_checkpoint = Some(checkpoint.to_owned());
        p.meta.train.last_iter = self.imp().last_iter.get();
        if let Err(e) = p.save() {
            tracing::error!("project save failed: {e}");
            drop(p);
            win.show_error_toast(&format!("Could not save project: {e}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oom_detection_matches_known_messages() {
        assert!(is_oom("wgpu error: Out of Memory"));
        assert!(is_oom("Device ran OUT OF MEMORY during dispatch"));
        assert!(is_oom("OutOfMemory"));
        assert!(is_oom("buffer allocation failed"));
        assert!(!is_oom("dataset not found"));
        assert!(!is_oom("shader compilation failed"));
    }

    #[test]
    fn oom_retry_halves_splats_and_caps_resolution() {
        let base = TrainSettings {
            max_splats: 3_000_000,
            max_resolution: 1920,
            ..TrainSettings::default()
        };
        let reduced = reduced_for_oom(&base);
        assert_eq!(reduced.max_splats, 1_500_000);
        assert_eq!(reduced.max_resolution, 1600);
        assert_eq!(reduced.total_steps, base.total_steps);
        assert_eq!(reduced.sh_degree, base.sh_degree);
        assert_eq!(reduced.eval_every, base.eval_every);
    }

    #[test]
    fn oom_retry_keeps_resolution_below_cap() {
        let base = TrainSettings {
            max_resolution: 1024,
            ..TrainSettings::default()
        };
        assert_eq!(reduced_for_oom(&base).max_resolution, 1024);
    }
}
