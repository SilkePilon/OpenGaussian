//! Poses stage panel: recover camera poses by running the bundled
//! COLMAP + GLOMAP pipeline (`og_sfm::runner::run_sfm`) over the imported
//! images, with live phase/progress feedback and a raw subprocess log.
//!
//! `run_sfm` is async (subprocess piping), so it runs on [`crate::runtime`]
//! via `spawn`; [`og_sfm::SfmEvent`]s and the final result come back over
//! tokio mpsc channels drained with `glib::spawn_future_local` (the pattern
//! used throughout the app). Cancellation is cooperative through a
//! [`CancellationToken`] fired by the Cancel button. On success the sparse
//! model is loaded off-thread with [`og_viewer::load_sparse`] and shown in
//! the shared viewport via [`crate::window::Window::refresh_scene_overlay`].

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Stage, StageStatus};
use og_sfm::{Matcher, SfmBinaries, SfmError, SfmEvent, SfmPhase, SfmResult};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Cap on retained log lines; the oldest are dropped beyond this so a long
/// exhaustive-matching run cannot grow the text buffer without bound.
const MAX_LOG_LINES: i32 = 5000;
/// Name of the end-of-log [`gtk::TextMark`] used for autoscroll.
const LOG_END_MARK: &str = "log-end";
/// A run counts as degraded (warning banner) below this registration ratio.
const WARN_RATIO: f64 = 0.8;

/// Events from a running SfM job back to the panel (main context).
enum RunEvent {
    Sfm(SfmEvent),
    Finished(Result<SfmResult, SfmError>),
}

/// The SfM phases in pipeline order, with their checklist row titles.
const PHASES: [(SfmPhase, &str); 3] = [
    (SfmPhase::Features, "Extract features"),
    (SfmPhase::Matching, "Match features"),
    (SfmPhase::Mapping, "Build map"),
];

fn phase_index(phase: SfmPhase) -> usize {
    PHASES
        .iter()
        .position(|(p, _)| *p == phase)
        .expect("phase is always in PHASES")
}

/// Display state of one checklist row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhaseUi {
    Pending,
    Active,
    Done,
}

/// Row states when `active` is running (`active == PHASES.len()` marks the
/// whole pipeline finished).
fn phase_ui_states(active: usize) -> [PhaseUi; PHASES.len()] {
    std::array::from_fn(|i| match i.cmp(&active) {
        std::cmp::Ordering::Less => PhaseUi::Done,
        std::cmp::Ordering::Equal => PhaseUi::Active,
        std::cmp::Ordering::Greater => PhaseUi::Pending,
    })
}

/// One phase-checklist row's widgets, kept for state updates.
pub struct PhaseRow {
    row: adw::ActionRow,
    spinner: adw::Spinner,
    check: gtk::Image,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct PosesPanel {
        /// Success summary ("N of M images registered"); hidden otherwise.
        pub banner: adw::Banner,
        /// Named children: "ready", "missing", "running", "failed".
        pub state_stack: gtk::Stack,
        pub matcher_row: adw::ComboRow,
        pub run_btn: gtk::Button,
        /// Shows the sparse cloud + frusta in the pop-out; visible once SfM
        /// has completed.
        pub view_btn: gtk::Button,
        /// "Recovering camera poses…" (or "Cancelling…") over the checklist.
        pub running_title: gtk::Label,
        /// One checklist row per [`PHASES`] entry.
        pub phase_rows: RefCell<Vec<PhaseRow>>,
        /// Index into [`PHASES`] of the phase currently running, if any.
        pub active_phase: Cell<Option<usize>>,
        pub elapsed_label: gtk::Label,
        pub run_started: Cell<Option<Instant>>,
        pub progress: gtk::ProgressBar,
        pub cancel_btn: gtk::Button,
        pub failed_page: adw::StatusPage,
        /// Raw subprocess output, shared across all states.
        pub log_expander: gtk::Expander,
        pub log_view: gtk::TextView,
        pub running: Cell<bool>,
        /// Current phase is Mapping: pulse the bar instead of a fraction
        /// (GLOMAP emits no usable `[done/total]` counters).
        pub mapping: Cell<bool>,
        pub cancel_token: RefCell<Option<CancellationToken>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for PosesPanel {
        const NAME: &'static str = "OgPosesPanel";
        type Type = super::PosesPanel;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for PosesPanel {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();

            self.banner.set_revealed(false);

            // --- "ready": matcher choice + Run button ---
            self.matcher_row.set_title("Matcher");
            self.matcher_row
                .set_subtitle("Auto uses Sequential for video frames, Exhaustive otherwise");
            self.matcher_row.set_model(Some(&gtk::StringList::new(&[
                "Auto",
                "Sequential",
                "Exhaustive",
            ])));

            let list = gtk::ListBox::new();
            list.add_css_class("boxed-list");
            list.set_selection_mode(gtk::SelectionMode::None);
            list.append(&self.matcher_row);

            self.run_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("find-location-symbolic")
                    .label("Run Pose Recovery")
                    .build(),
            ));
            self.run_btn.add_css_class("suggested-action");
            self.run_btn.add_css_class("pill");
            self.run_btn.set_halign(gtk::Align::Center);

            let blurb = gtk::Label::new(Some(
                "Recover camera poses from the imported images with COLMAP + GLOMAP.",
            ));
            blurb.add_css_class("dim-label");
            blurb.set_wrap(true);

            let ready_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            ready_box.set_valign(gtk::Align::Center);
            ready_box.append(&blurb);
            ready_box.append(&list);
            ready_box.append(&self.run_btn);

            self.view_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("view-reveal-symbolic")
                    .label("Open 3D View")
                    .build(),
            ));
            self.view_btn.add_css_class("pill");
            self.view_btn.set_halign(gtk::Align::Center);
            self.view_btn.set_action_name(Some("win.open-3d-view"));
            self.view_btn.set_visible(false);
            ready_box.append(&self.view_btn);

            let ready_clamp = adw::Clamp::builder()
                .maximum_size(480)
                .child(&ready_box)
                .build();

            // --- "missing": binaries not found ---
            let check_btn = gtk::Button::new();
            check_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("view-refresh-symbolic")
                    .label("Check Again")
                    .build(),
            ));
            check_btn.add_css_class("pill");
            check_btn.set_halign(gtk::Align::Center);
            let missing_page = adw::StatusPage::builder()
                .icon_name("dialog-warning-symbolic")
                .title("SfM Binaries Not Found")
                .description(
                    "Pose recovery needs the COLMAP and GLOMAP executables. \
                     Run scripts/fetch-sfm.sh to download them into vendor/sfm, \
                     or set $OPENGAUSSIAN_SFM_DIR to a directory containing them.",
                )
                .child(&check_btn)
                .build();

            // --- "running": phase checklist + progress + elapsed + cancel.
            // The checklist is the no-log-reading progress story: one row
            // per SfM phase with pending/spinner/checkmark states and the
            // live counter in the active row's subtitle. ---
            self.running_title.add_css_class("title-2");
            self.running_title.set_text("Recovering camera poses…");

            let phase_list = gtk::ListBox::new();
            phase_list.add_css_class("boxed-list");
            phase_list.set_selection_mode(gtk::SelectionMode::None);
            let mut phase_rows = Vec::new();
            for (_, title) in PHASES {
                let row = adw::ActionRow::builder().title(title).build();
                let spinner = adw::Spinner::new();
                spinner.set_visible(false);
                let check = gtk::Image::from_icon_name("object-select-symbolic");
                check.add_css_class("success");
                check.set_visible(false);
                row.add_suffix(&spinner);
                row.add_suffix(&check);
                phase_list.append(&row);
                phase_rows.push(PhaseRow {
                    row,
                    spinner,
                    check,
                });
            }
            *self.phase_rows.borrow_mut() = phase_rows;

            self.elapsed_label.add_css_class("dim-label");
            self.elapsed_label.add_css_class("numeric");
            self.elapsed_label.set_halign(gtk::Align::Center);

            self.cancel_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("process-stop-symbolic")
                    .label("Cancel")
                    .build(),
            ));
            self.cancel_btn.add_css_class("pill");
            self.cancel_btn.set_halign(gtk::Align::Center);

            let running_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            running_box.set_valign(gtk::Align::Center);
            running_box.append(&self.running_title);
            running_box.append(&phase_list);
            running_box.append(&self.progress);
            running_box.append(&self.elapsed_label);
            running_box.append(&self.cancel_btn);
            let running_clamp = adw::Clamp::builder()
                .maximum_size(480)
                .child(&running_box)
                .build();

            // --- "failed": error status page (title/description set per
            // error); scrolled because a stderr tail can be many lines ---
            let retry_btn = gtk::Button::new();
            retry_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("view-refresh-symbolic")
                    .label("Try Again")
                    .build(),
            ));
            retry_btn.add_css_class("pill");
            retry_btn.set_halign(gtk::Align::Center);
            self.failed_page
                .set_icon_name(Some("dialog-error-symbolic"));
            self.failed_page.set_child(Some(&retry_btn));
            let failed_scrolled = gtk::ScrolledWindow::builder()
                .child(&self.failed_page)
                .hscrollbar_policy(gtk::PolicyType::Never)
                .build();

            self.state_stack
                .set_transition_type(gtk::StackTransitionType::Crossfade);
            self.state_stack.set_transition_duration(200);
            self.state_stack.add_named(&ready_clamp, Some("ready"));
            self.state_stack.add_named(&missing_page, Some("missing"));
            self.state_stack.add_named(&running_clamp, Some("running"));
            self.state_stack.add_named(&failed_scrolled, Some("failed"));
            self.state_stack.set_vexpand(true);

            // --- Log expander ---
            self.log_view.set_editable(false);
            self.log_view.set_cursor_visible(false);
            self.log_view.set_monospace(true);
            self.log_view.set_left_margin(8);
            self.log_view.set_top_margin(4);
            self.log_view.set_bottom_margin(4);
            let buffer = self.log_view.buffer();
            buffer.create_mark(Some(LOG_END_MARK), &buffer.end_iter(), false);
            let log_scrolled = gtk::ScrolledWindow::builder()
                .child(&self.log_view)
                .min_content_height(120)
                .max_content_height(240)
                .propagate_natural_height(true)
                .build();
            self.log_expander.set_label(Some("Log"));
            self.log_expander.set_child(Some(&log_scrolled));
            self.log_expander.set_visible(false);

            let vbox = gtk::Box::new(gtk::Orientation::Vertical, 12);
            vbox.set_margin_top(12);
            vbox.set_margin_bottom(12);
            vbox.set_margin_start(12);
            vbox.set_margin_end(12);
            vbox.append(&self.banner);
            vbox.append(&self.state_stack);
            vbox.append(&self.log_expander);
            obj.set_child(Some(&vbox));

            // --- Interactions ---
            self.run_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.start_run()
            ));
            self.cancel_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.cancel_run()
            ));
            check_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_idle_state()
            ));
            retry_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_idle_state()
            ));

            // Refresh whenever the panel becomes visible (stage selected /
            // project opened): re-checks binaries and the saved SfM state.
            obj.connect_map(|obj| obj.refresh_idle_state());
        }
    }

    impl WidgetImpl for PosesPanel {}
    impl BinImpl for PosesPanel {}
}

glib::wrapper! {
    pub struct PosesPanel(ObjectSubclass<imp::PosesPanel>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for PosesPanel {
    fn default() -> Self {
        glib::Object::new()
    }
}

impl PosesPanel {
    pub fn new() -> Self {
        Self::default()
    }

    /// The ancestor [`crate::window::Window`], once this widget is rooted.
    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

    /// Refresh the non-running UI: banner from saved SfM state, and the
    /// ready/missing page depending on binary discovery. No-op mid-run.
    fn refresh_idle_state(&self) {
        let imp = self.imp();
        if imp.running.get() {
            return;
        }
        if let Some(project) = self.window().and_then(|w| w.project()) {
            let sfm = project.borrow().meta.sfm.clone();
            if sfm.done {
                self.show_success_banner(sfm.registered, sfm.total);
            } else {
                imp.banner.set_revealed(false);
            }
        }
        // Discovery is a handful of stat calls — cheap enough for the main
        // thread, and re-checking on every map picks up a fresh fetch-sfm.sh
        // run without restarting the app.
        match og_sfm::discover::find_binaries() {
            Ok(_) => imp.state_stack.set_visible_child_name("ready"),
            Err(_) => imp.state_stack.set_visible_child_name("missing"),
        }
        // The pop-out viewer only has content once a sparse model exists.
        let sfm_done = self
            .window()
            .and_then(|w| w.project())
            .is_some_and(|p| p.borrow().meta.sfm.done);
        imp.view_btn.set_visible(sfm_done);
    }

    fn show_success_banner(&self, registered: u32, total: u32) {
        let banner = &self.imp().banner;
        let low = total > 0 && (f64::from(registered) / f64::from(total)) < WARN_RATIO;
        let title = if low {
            format!("{registered} of {total} images registered — capture more overlapping views")
        } else {
            format!("{registered} of {total} images registered")
        };
        banner.set_title(&title);
        if low {
            banner.add_css_class("warning");
        } else {
            banner.remove_css_class("warning");
        }
        banner.set_revealed(true);
    }

    /// The matcher to use: the explicit choice, or for Auto: Sequential
    /// when the images came from a video (temporal ordering), else
    /// Exhaustive.
    fn chosen_matcher(&self, video_source: bool) -> Matcher {
        match self.imp().matcher_row.selected() {
            1 => Matcher::Sequential,
            2 => Matcher::Exhaustive,
            _ if video_source => Matcher::Sequential,
            _ => Matcher::Exhaustive,
        }
    }

    /// Kick off an SfM run: validate preconditions, reset stale SfM state
    /// (the run replaces the database and sparse model on disk), and spawn
    /// the pipeline on the runtime with events drained back here.
    fn start_run(&self) {
        let imp = self.imp();
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        if imp.running.get() {
            return;
        }
        if project.borrow().meta.import.image_count == 0 {
            win.show_toast("Import images first");
            return;
        }
        let bins = match og_sfm::discover::find_binaries() {
            Ok(bins) => bins,
            Err(_) => {
                imp.state_stack.set_visible_child_name("missing");
                return;
            }
        };

        let (images_dir, database, sparse_out, video_source) = {
            let p = project.borrow();
            (
                p.images_dir(),
                p.database_path(),
                p.sparse_dir(),
                p.meta.import.source.as_deref() == Some("video"),
            )
        };
        let matcher = self.chosen_matcher(video_source);

        // The run deletes the old database + sparse model, so a previously
        // Done stage must not stay Done if this run fails or is cancelled.
        {
            let mut p = project.borrow_mut();
            if p.meta.sfm.done {
                p.meta.sfm = Default::default();
                if let Err(e) = p.save() {
                    tracing::error!("project save failed: {e}");
                    drop(p);
                    win.show_error_toast(&format!("Could not save project: {e}"));
                }
            }
        }

        // --- UI to Running ---
        imp.running.set(true);
        imp.mapping.set(false);
        imp.banner.set_revealed(false);
        imp.running_title.set_text("Recovering camera poses…");
        imp.active_phase.set(None);
        self.set_phase_ui(&[PhaseUi::Pending; PHASES.len()]);
        imp.run_started.set(Some(Instant::now()));
        imp.elapsed_label.set_text("0:00");
        imp.progress.set_fraction(0.0);
        imp.cancel_btn.set_sensitive(true);
        imp.log_view.buffer().set_text("");
        imp.log_expander.set_visible(true);
        imp.state_stack.set_visible_child_name("running");
        win.set_stage_status(Stage::Poses, &StageStatus::Running);

        // Pulse timer: bar pulses only during Mapping (no usable counters);
        // the elapsed clock updates on the same tick.
        let weak = self.downgrade();
        glib::timeout_add_local(Duration::from_millis(120), move || match weak.upgrade() {
            Some(panel) if panel.imp().running.get() => {
                if panel.imp().mapping.get() {
                    panel.imp().progress.pulse();
                }
                if let Some(started) = panel.imp().run_started.get() {
                    panel
                        .imp()
                        .elapsed_label
                        .set_text(&super::format_duration_secs(started.elapsed().as_secs()));
                }
                glib::ControlFlow::Continue
            }
            _ => glib::ControlFlow::Break,
        });

        let token = CancellationToken::new();
        *imp.cancel_token.borrow_mut() = Some(token.clone());

        // run_sfm sends its events on a bounded channel; forward them (and
        // the final result, strictly afterwards) onto one unbounded channel
        // the main context drains.
        let (ui_tx, mut ui_rx) = tokio::sync::mpsc::unbounded_channel::<RunEvent>();
        let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel::<SfmEvent>(256);
        let forward_tx = ui_tx.clone();
        crate::runtime().spawn(async move {
            let forward = tokio::spawn(async move {
                while let Some(event) = evt_rx.recv().await {
                    if forward_tx.send(RunEvent::Sfm(event)).is_err() {
                        break; // Panel is gone.
                    }
                }
            });
            let result = run_pipeline(
                bins, images_dir, database, sparse_out, matcher, evt_tx, token,
            )
            .await;
            // evt_tx was moved into run_pipeline and is dropped by now, so
            // the forwarder has (or will) run dry: joining it guarantees
            // Finished arrives after every log/progress event.
            let _ = forward.await;
            let _ = ui_tx.send(RunEvent::Finished(result));
        });

        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            while let Some(event) = ui_rx.recv().await {
                let Some(panel) = weak.upgrade() else { break };
                match event {
                    RunEvent::Sfm(event) => panel.on_sfm_event(event),
                    RunEvent::Finished(result) => {
                        panel.finish_run(result);
                        break;
                    }
                }
            }
        });
    }

    fn cancel_run(&self) {
        let imp = self.imp();
        if let Some(token) = imp.cancel_token.borrow().as_ref() {
            token.cancel();
            imp.cancel_btn.set_sensitive(false);
            imp.running_title.set_text("Cancelling…");
        }
    }

    /// Apply one display state per checklist row.
    fn set_phase_ui(&self, states: &[PhaseUi; PHASES.len()]) {
        for (widgets, state) in self.imp().phase_rows.borrow().iter().zip(states) {
            widgets.spinner.set_visible(*state == PhaseUi::Active);
            widgets.check.set_visible(*state == PhaseUi::Done);
            widgets.row.set_opacity(match state {
                PhaseUi::Pending => 0.45,
                _ => 1.0,
            });
            if *state != PhaseUi::Active {
                widgets.row.set_subtitle("");
            }
        }
    }

    fn on_sfm_event(&self, event: SfmEvent) {
        let imp = self.imp();
        match event {
            SfmEvent::Phase(phase) => {
                imp.mapping.set(phase == SfmPhase::Mapping);
                let index = phase_index(phase);
                imp.active_phase.set(Some(index));
                self.set_phase_ui(&phase_ui_states(index));
                if phase == SfmPhase::Mapping
                    && let Some(widgets) = imp.phase_rows.borrow().get(index)
                {
                    widgets.row.set_subtitle("This can take a while…");
                }
                imp.progress.set_fraction(0.0);
            }
            SfmEvent::Progress { done, total } => {
                // Mapping keeps pulsing: GLOMAP's counters do not track
                // overall progress meaningfully.
                if !imp.mapping.get() && total > 0 {
                    imp.progress
                        .set_fraction(f64::from(done) / f64::from(total));
                    if let Some(index) = imp.active_phase.get()
                        && let Some(widgets) = imp.phase_rows.borrow().get(index)
                    {
                        widgets.row.set_subtitle(&format!("{done} / {total}"));
                    }
                }
            }
            SfmEvent::Log(line) => self.append_log(&line),
        }
    }

    /// Append one line to the log view, dropping the oldest lines beyond
    /// [`MAX_LOG_LINES`], and keep the end visible while expanded.
    fn append_log(&self, line: &str) {
        let imp = self.imp();
        let buffer = imp.log_view.buffer();
        let mut end = buffer.end_iter();
        buffer.insert(&mut end, line);
        buffer.insert(&mut end, "\n");

        let excess = buffer.line_count() - 1 - MAX_LOG_LINES;
        if excess > 0
            && let Some(mut cut) = buffer.iter_at_line(excess)
        {
            buffer.delete(&mut buffer.start_iter(), &mut cut);
        }

        if imp.log_expander.is_expanded()
            && let Some(mark) = buffer.mark(LOG_END_MARK)
        {
            imp.log_view.scroll_mark_onscreen(&mark);
        }
    }

    /// Back on the main context: persist the outcome, update the sidebar,
    /// and swap to the matching UI state.
    fn finish_run(&self, result: Result<SfmResult, SfmError>) {
        let imp = self.imp();
        imp.running.set(false);
        imp.mapping.set(false);
        imp.run_started.set(None);
        imp.cancel_token.borrow_mut().take();
        let Some(win) = self.window() else { return };

        match result {
            Ok(SfmResult { registered, total }) => {
                // All phases done (visible during the crossfade to ready).
                self.set_phase_ui(&phase_ui_states(PHASES.len()));
                if let Some(project) = win.project() {
                    let mut p = project.borrow_mut();
                    p.meta.sfm.registered = registered;
                    p.meta.sfm.total = total;
                    p.meta.sfm.done = true;
                    if let Err(e) = p.save() {
                        tracing::error!("project save failed: {e}");
                        drop(p);
                        win.show_error_toast(&format!("Could not save project: {e}"));
                    }
                }
                win.refresh_stage_statuses(); // Poses Done, Train unlocks.
                win.refresh_scene_overlay();
                imp.view_btn.set_visible(true);
                self.show_success_banner(registered, total);
                imp.state_stack.set_visible_child_name("ready");
                win.show_toast("Pose recovery finished");
            }
            Err(SfmError::Cancelled) => {
                win.refresh_stage_statuses(); // Back to derived Ready.
                imp.state_stack.set_visible_child_name("ready");
                win.show_toast("Pose recovery cancelled");
            }
            Err(SfmError::BinariesNotFound) => {
                // Only reachable if the binaries vanished between the
                // pre-run check and now; treat like the pre-run miss.
                win.refresh_stage_statuses();
                imp.state_stack.set_visible_child_name("missing");
            }
            Err(err) => {
                tracing::error!("SfM run failed: {err}");
                let (title, description) = match &err {
                    SfmError::TooFewRegistered { registered, total } => (
                        "Too Few Images Registered".to_string(),
                        format!(
                            "Only {registered} of {total} images could be posed — \
                             not enough for a usable reconstruction. Capture more \
                             overlapping views of the scene and run again."
                        ),
                    ),
                    other => ("Pose Recovery Failed".to_string(), other.to_string()),
                };
                imp.failed_page.set_title(&title);
                imp.failed_page.set_description(Some(&description));
                imp.log_expander.set_expanded(true);
                imp.state_stack.set_visible_child_name("failed");
                win.set_stage_status(Stage::Poses, &StageStatus::Failed(err.to_string()));
            }
        }
    }
}

/// Delete stale outputs (a leftover database or sparse model would corrupt
/// a re-run), then run the COLMAP + GLOMAP pipeline.
async fn run_pipeline(
    bins: SfmBinaries,
    images_dir: PathBuf,
    database: PathBuf,
    sparse_out: PathBuf,
    matcher: Matcher,
    events: tokio::sync::mpsc::Sender<SfmEvent>,
    cancel: CancellationToken,
) -> Result<SfmResult, SfmError> {
    fn ignore_missing(result: std::io::Result<()>) -> Result<(), SfmError> {
        match result {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }
    ignore_missing(tokio::fs::remove_file(&database).await)?;
    ignore_missing(tokio::fs::remove_dir_all(&sparse_out).await)?;
    og_sfm::runner::run_sfm(
        &bins,
        &images_dir,
        &database,
        &sparse_out,
        matcher,
        events,
        cancel,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_states_walk_the_checklist() {
        use PhaseUi::{Active, Done, Pending};
        assert_eq!(phase_ui_states(0), [Active, Pending, Pending]);
        assert_eq!(phase_ui_states(1), [Done, Active, Pending]);
        assert_eq!(phase_ui_states(2), [Done, Done, Active]);
        // PHASES.len() marks the whole pipeline finished.
        assert_eq!(phase_ui_states(PHASES.len()), [Done, Done, Done]);
    }

    #[test]
    fn phase_index_matches_pipeline_order() {
        assert_eq!(phase_index(SfmPhase::Features), 0);
        assert_eq!(phase_index(SfmPhase::Matching), 1);
        assert_eq!(phase_index(SfmPhase::Mapping), 2);
    }
}
