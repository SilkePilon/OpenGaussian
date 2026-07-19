use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Stage, StageStatus};
use og_train::{TrainEvent, TrainSession, TrainSettings};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::metrics_chart::{MetricsChart, Series};
use crate::stat_tile::{StatTile, section, tile_grid};

const OOM_RETRY_MAX_RESOLUTION: u32 = 1600;

fn is_oom(msg: &str) -> bool {
    let msg = msg.to_ascii_lowercase();
    ["out of memory", "outofmemory", "allocation"]
        .iter()
        .any(|needle| msg.contains(needle))
}

fn reduced_for_oom(settings: &TrainSettings) -> TrainSettings {
    TrainSettings {
        max_splats: (settings.max_splats / 2).max(1),
        max_resolution: settings.max_resolution.min(OOM_RETRY_MAX_RESOLUTION),
        ..settings.clone()
    }
}

const RATE_WINDOW: Duration = Duration::from_secs(15);
const LOG_LINE_LIMIT: i32 = 400;
const LOG_END_MARK: &str = "log-end";

fn format_progress(iter: u32, total: u32) -> String {
    if total == 0 {
        return format!("{} steps", super::format_thousands(iter));
    }
    let percent = (f64::from(iter) / f64::from(total) * 100.0).round();
    format!(
        "{} / {} steps · {percent:.0}%",
        super::format_thousands(iter),
        super::format_thousands(total)
    )
}

fn next_eval_iter(iter: u32, eval_every: u32, total: u32) -> Option<u32> {
    if eval_every == 0 {
        return None;
    }
    let next = (iter / eval_every + 1) * eval_every;
    (next <= total).then_some(next)
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct TrainPanel {
        pub banner: adw::Banner,
        pub state_stack: gtk::Stack,
        pub steps_row: adw::SpinRow,
        pub sh_row: adw::SpinRow,
        pub max_splats_row: adw::SpinRow,
        pub max_res_row: adw::SpinRow,
        pub eval_row: adw::SpinRow,
        pub start_btn: gtk::Button,
        pub status_label: gtk::Label,
        pub phase_label: gtk::Label,
        pub progress: gtk::ProgressBar,
        pub splat_tile: StatTile,
        pub rate_tile: StatTile,
        pub elapsed_tile: StatTile,
        pub eta_tile: StatTile,
        pub psnr_tile: StatTile,
        pub ssim_tile: StatTile,
        pub samples: RefCell<VecDeque<(Instant, u32)>>,
        pub last_total: Cell<u32>,
        pub pause_content: adw::ButtonContent,
        pub quality_chart: MetricsChart,
        pub splat_chart: MetricsChart,
        pub log_view: gtk::TextView,
        pub log_expander: gtk::Expander,
        pub run_rows: RefCell<Vec<adw::ActionRow>>,
        pub pause_btn: gtk::Button,
        pub stop_btn: gtk::Button,
        pub failed_page: adw::StatusPage,
        pub running: Cell<bool>,
        pub paused: Cell<bool>,
        pub last_splat_count: Cell<u32>,
        pub peak_splat_count: Cell<u32>,
        pub refine_count: Cell<u32>,
        pub views: Cell<u32>,
        pub last_eval: Cell<Option<(u32, f32, f32)>>,
        pub epoch: Cell<u64>,
        pub run_settings: RefCell<TrainSettings>,
        pub last_iter: Cell<u32>,
        pub elapsed_base: Cell<Duration>,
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
            let (splat_default, splat_subtitle) = match crate::gpu_mem::available_vram_mb() {
                Some(vram_mb) => {
                    let recommended = crate::gpu_mem::recommended_max_splats(vram_mb);
                    let rounded = (recommended / 100_000) * 100_000;
                    (
                        rounded.max(500_000) as f64,
                        format!(
                            "Upper bound during densification — {:.1} GB VRAM free, \
                             ~{:.1}M splats recommended",
                            vram_mb as f64 / 1024.0,
                            recommended as f64 / 1_000_000.0
                        ),
                    )
                }
                None => (3_000_000.0, "Upper bound during densification".to_string()),
            };
            spin(
                &self.max_splats_row,
                "Max splats",
                &splat_subtitle,
                (100_000.0, 10_000_000.0, 100_000.0, splat_default),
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

            self.start_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("media-playback-start-symbolic")
                    .label("Start Training")
                    .build(),
            ));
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

            self.status_label.add_css_class("title-2");
            self.status_label.set_xalign(0.0);
            self.status_label.set_wrap(true);
            self.phase_label.add_css_class("dim-label");
            self.phase_label.set_xalign(0.0);
            self.phase_label.set_wrap(true);
            self.progress.set_show_text(true);

            let header_box = gtk::Box::new(gtk::Orientation::Vertical, 4);
            header_box.append(&self.status_label);
            header_box.append(&self.phase_label);
            let header_section = gtk::Box::new(gtk::Orientation::Vertical, 10);
            header_section.append(&header_box);
            header_section.append(&self.progress);

            for (tile, title) in [
                (&self.splat_tile, "Splats"),
                (&self.rate_tile, "Speed"),
                (&self.elapsed_tile, "Elapsed"),
                (&self.eta_tile, "Remaining"),
                (&self.psnr_tile, "PSNR"),
                (&self.ssim_tile, "SSIM"),
            ] {
                tile.install(title);
            }
            let tiles = tile_grid(&[
                &self.splat_tile,
                &self.rate_tile,
                &self.elapsed_tile,
                &self.eta_tile,
                &self.psnr_tile,
                &self.ssim_tile,
            ]);

            self.quality_chart.set_content_height(170);
            self.splat_chart.set_content_height(140);
            let quality_frame = gtk::Frame::new(None);
            quality_frame.set_child(Some(&self.quality_chart));
            let splat_frame = gtk::Frame::new(None);
            splat_frame.set_child(Some(&self.splat_chart));

            let mut run_rows = Vec::new();
            let run_group = adw::PreferencesGroup::new();
            for title in [
                "Steps",
                "SH degree",
                "Max splats",
                "Max resolution",
                "Eval every",
            ] {
                let row = adw::ActionRow::builder().title(title).build();
                run_group.add(&row);
                run_rows.push(row);
            }
            *self.run_rows.borrow_mut() = run_rows;
            let run_expander = gtk::Expander::new(Some("Settings used for this run"));
            run_expander.set_child(Some(&run_group));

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
                .min_content_height(140)
                .max_content_height(220)
                .propagate_natural_height(true)
                .build();
            self.log_expander.set_child(Some(&log_scrolled));
            self.log_expander.set_expanded(true);

            self.pause_content
                .set_icon_name("media-playback-pause-symbolic");
            self.pause_content.set_label("Pause");
            self.pause_btn.set_child(Some(&self.pause_content));
            self.pause_btn.add_css_class("pill");
            self.stop_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("media-playback-stop-symbolic")
                    .label("Stop")
                    .build(),
            ));
            self.stop_btn.add_css_class("pill");
            self.stop_btn.add_css_class("destructive-action");
            let controls = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            controls.set_halign(gtk::Align::Center);
            controls.append(&self.pause_btn);
            controls.append(&self.stop_btn);

            self.quality_chart.set_series(
                &[Series::Psnr, Series::Ssim],
                "Quality is measured at the first evaluation step",
            );
            self.splat_chart.set_series(
                &[Series::SplatCount],
                "Splat count appears once densification starts",
            );
            self.log_expander.set_label(Some("Activity"));

            let running_box = gtk::Box::new(gtk::Orientation::Vertical, 18);
            running_box.append(&header_section);
            running_box.append(&section("Live stats", &tiles));
            running_box.append(&section("Reconstruction quality", &quality_frame));
            running_box.append(&section("Model size", &splat_frame));
            running_box.append(&self.log_expander);
            running_box.append(&run_expander);
            let running_clamp = adw::Clamp::builder()
                .maximum_size(720)
                .child(&running_box)
                .build();
            let running_scrolled = gtk::ScrolledWindow::builder()
                .child(&running_clamp)
                .hscrollbar_policy(gtk::PolicyType::Never)
                .vexpand(true)
                .build();
            let running_page = gtk::Box::new(gtk::Orientation::Vertical, 12);
            running_page.append(&running_scrolled);
            running_page.append(&controls);

            let retry_btn = gtk::Button::new();
            retry_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("go-previous-symbolic")
                    .label("Back to Settings")
                    .build(),
            ));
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

            let nogpu_page = adw::StatusPage::builder()
                .icon_name("video-display-symbolic")
                .title("No Compatible GPU")
                .description("Training requires a Vulkan-capable GPU.")
                .build();

            self.state_stack
                .set_transition_type(gtk::StackTransitionType::Crossfade);
            self.state_stack.set_transition_duration(200);
            self.state_stack
                .add_named(&settings_scrolled, Some("settings"));
            self.state_stack.add_named(&running_page, Some("running"));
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

    #[cfg(debug_assertions)]
    pub fn debug_start(&self) {
        self.start_run();
    }

    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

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
                let mut parts = vec![format!(
                    "Trained to iteration {}",
                    super::format_thousands(train.last_iter)
                )];
                if imp.last_splat_count.get() > 0 {
                    parts.push(format!(
                        "{} splats",
                        crate::chart_data::format_count(imp.last_splat_count.get())
                    ));
                }
                if let Some((_, psnr, ssim)) = imp.last_eval.get() {
                    parts.push(format!("PSNR {psnr:.2} dB, SSIM {ssim:.3}"));
                }
                imp.banner
                    .set_title(&format!("{} — splats ready for export", parts.join(" · ")));
                imp.banner.set_revealed(true);
            } else {
                imp.banner.set_revealed(false);
            }
        }
        imp.state_stack.set_visible_child_name("settings");
    }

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
        if let Some(vram_mb) = crate::gpu_mem::available_vram_mb() {
            let recommended = crate::gpu_mem::recommended_max_splats(vram_mb);
            let requested = imp.max_splats_row.value() as u64;
            if requested > recommended {
                win.show_toast(&format!(
                    "Max splats above the ~{:.1}M recommended for the free VRAM right now — training may run out of memory",
                    recommended as f64 / 1_000_000.0
                ));
            }
        }

        {
            let mut p = project.borrow_mut();
            if p.meta.train.last_checkpoint.is_some() {
                p.meta.train = Default::default();
                if let Err(e) = p.save() {
                    tracing::error!("project save failed: {e}");
                    drop(p);
                    win.show_toast(&format!("Could not save project: {e}"));
                }
            }
        }

        imp.running.set(true);
        imp.paused.set(false);
        imp.last_splat_count.set(0);
        imp.peak_splat_count.set(0);
        imp.refine_count.set(0);
        imp.views.set(0);
        imp.last_eval.set(None);
        imp.last_iter.set(0);
        imp.elapsed_base.set(Duration::ZERO);
        imp.span_started.set(Some(Instant::now()));
        imp.banner.set_revealed(false);
        imp.quality_chart.clear();
        imp.splat_chart.clear();
        imp.status_label.set_text("Starting…");
        imp.phase_label
            .set_text("Preparing the trainer and the dataset");
        imp.progress.set_fraction(0.0);
        imp.progress.set_text(None);
        imp.splat_tile.reset("0");
        imp.rate_tile.reset("—");
        imp.elapsed_tile.reset("0:00");
        imp.eta_tile.reset("—");
        imp.psnr_tile.set("—", "no evaluation yet");
        imp.ssim_tile.set("—", "no evaluation yet");
        imp.log_view.buffer().set_text("");
        imp.samples.borrow_mut().clear();
        imp.last_total.set(0);
        imp.pause_content
            .set_icon_name("media-playback-pause-symbolic");
        imp.pause_content.set_label("Pause");
        imp.state_stack.set_visible_child_name("running");
        win.set_splats_editable(false);
        win.refresh_stage_statuses();
        win.set_stage_status(Stage::Train, &StageStatus::Running);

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

    fn start_session(&self, settings: TrainSettings) {
        let imp = self.imp();
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        let project_dir = project.borrow().dir.clone();

        *imp.run_settings.borrow_mut() = settings.clone();
        let subtitles = [
            super::format_thousands(settings.total_steps),
            settings.sh_degree.to_string(),
            super::format_thousands(settings.max_splats),
            format!("{} px", settings.max_resolution),
            format!(
                "every {} steps",
                super::format_thousands(settings.eval_every)
            ),
        ];
        for (row, subtitle) in imp.run_rows.borrow().iter().zip(subtitles) {
            row.set_subtitle(&subtitle);
        }
        imp.epoch.set(imp.epoch.get() + 1);
        let epoch = imp.epoch.get();

        let mut session = {
            let _guard = crate::runtime().enter();
            TrainSession::start(project_dir, settings)
        };
        let mut events = session.events();
        win.viewport().set_splat_view(session.splats());
        *win.train_session().borrow_mut() = Some(session);

        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            loop {
                let event = events.recv().await;
                let Some(panel) = weak.upgrade() else { break };
                if panel.imp().epoch.get() != epoch {
                    break;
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
            TrainEvent::Loading => {
                imp.status_label.set_text("Loading dataset…");
                imp.phase_label
                    .set_text("Reading images and camera poses from the project");
                self.append_log("Loading dataset");
            }
            TrainEvent::DatasetReady { views } => {
                imp.views.set(views);
                imp.status_label.set_text("Training…");
                self.update_phase_label();
                self.append_log(&format!("Dataset ready — {views} views"));
            }
            TrainEvent::Step { iter, total } => {
                #[cfg(debug_assertions)]
                if iter.is_multiple_of(25) && std::env::var("OPENGAUSSIAN_AUTORUN").is_ok() {
                    tracing::info!("train step {iter}");
                }
                imp.last_iter.set(iter);
                imp.last_total.set(total);
                if total > 0 {
                    imp.progress
                        .set_fraction(f64::from(iter) / f64::from(total));
                }
                imp.progress.set_text(Some(&format_progress(iter, total)));
                if !imp.paused.get() {
                    if iter.is_multiple_of(10) {
                        self.update_phase_label();
                    }
                    let mut samples = imp.samples.borrow_mut();
                    let now = Instant::now();
                    samples.push_back((now, iter));
                    while let Some((t, _)) = samples.front() {
                        if now.duration_since(*t) > RATE_WINDOW {
                            samples.pop_front();
                        } else {
                            break;
                        }
                    }
                }
            }
            TrainEvent::Refined { splat_count } => {
                let previous = imp.last_splat_count.get();
                imp.refine_count.set(imp.refine_count.get() + 1);
                self.set_splat_count(splat_count);
                imp.splat_chart
                    .push(Series::SplatCount, imp.last_iter.get(), splat_count as f32);
                let delta = i64::from(splat_count) - i64::from(previous);
                self.append_log(&format!(
                    "Densified at iteration {} — {} splats ({}{})",
                    super::format_thousands(imp.last_iter.get()),
                    crate::chart_data::format_count(splat_count),
                    if delta < 0 { "-" } else { "+" },
                    crate::chart_data::format_count(delta.unsigned_abs() as u32),
                ));
            }
            TrainEvent::Eval { iter, psnr, ssim } => {
                imp.last_eval.set(Some((iter, psnr, ssim)));
                imp.quality_chart.push(Series::Psnr, iter, psnr);
                imp.quality_chart.push(Series::Ssim, iter, ssim);
                let at = format!("at iteration {}", super::format_thousands(iter));
                imp.psnr_tile.set(&format!("{psnr:.2} dB"), &at);
                imp.ssim_tile.set(&format!("{ssim:.3}"), &at);
                self.append_log(&format!(
                    "Evaluated at iteration {} — PSNR {psnr:.2} dB, SSIM {ssim:.3}",
                    super::format_thousands(iter)
                ));
                self.update_phase_label();
            }
            TrainEvent::SplatsUpdated { count } => self.set_splat_count(count),
            TrainEvent::Warning(msg) => {
                tracing::warn!("training warning: {msg}");
                self.append_log(&format!("Warning — {msg}"));
                if let Some(win) = self.window() {
                    win.show_toast(&msg);
                }
            }
            TrainEvent::Done => self.finish_done(),
            TrainEvent::Failed(msg) => self.on_failed(msg),
        }
    }

    fn set_splat_count(&self, count: u32) {
        let imp = self.imp();
        imp.last_splat_count.set(count);
        let peak = imp.peak_splat_count.get().max(count);
        imp.peak_splat_count.set(peak);
        let budget = imp.run_settings.borrow().max_splats;
        let caption = if budget > 0 {
            format!(
                "{:.0}% of the {} budget",
                f64::from(count) / f64::from(budget) * 100.0,
                crate::chart_data::format_count(budget)
            )
        } else {
            format!("peak {}", crate::chart_data::format_count(peak))
        };
        imp.splat_tile
            .set(&crate::chart_data::format_count(count), &caption);
    }

    fn update_phase_label(&self) {
        let imp = self.imp();
        if imp.paused.get() {
            imp.phase_label
                .set_text("Paused — splats stay editable until you resume");
            return;
        }
        let mut parts = Vec::new();
        let views = imp.views.get();
        if views > 0 {
            parts.push(format!("Optimising against {views} views"));
        } else {
            parts.push("Optimising splats".to_owned());
        }
        if imp.refine_count.get() > 0 {
            parts.push(format!("{} densify passes", imp.refine_count.get()));
        }
        let (eval_every, total) = {
            let s = imp.run_settings.borrow();
            (s.eval_every, imp.last_total.get().max(s.total_steps))
        };
        match next_eval_iter(imp.last_iter.get(), eval_every, total) {
            Some(next) => parts.push(format!(
                "next quality check at {}",
                super::format_thousands(next)
            )),
            None => parts.push("no further quality checks scheduled".to_owned()),
        }
        imp.phase_label.set_text(&parts.join(" · "));
    }

    fn elapsed(&self) -> Duration {
        let imp = self.imp();
        let mut total = imp.elapsed_base.get();
        if let Some(started) = imp.span_started.get() {
            total += started.elapsed();
        }
        total
    }

    fn append_log(&self, line: &str) {
        let imp = self.imp();
        let buffer = imp.log_view.buffer();
        let stamp = super::format_duration_secs(self.elapsed().as_secs());
        buffer.insert(&mut buffer.end_iter(), &format!("{stamp:>7}  {line}\n"));

        let overflow = buffer.line_count() - LOG_LINE_LIMIT;
        if overflow > 0 {
            let mut start = buffer.start_iter();
            let mut cut = buffer
                .iter_at_line(overflow)
                .unwrap_or_else(|| buffer.end_iter());
            buffer.delete(&mut start, &mut cut);
        }
        if let Some(mark) = buffer.mark(LOG_END_MARK) {
            buffer.move_mark(&mark, &buffer.end_iter());
            if imp.log_expander.is_expanded() {
                imp.log_view.scroll_mark_onscreen(&mark);
            }
        }
    }

    fn update_elapsed(&self) {
        let imp = self.imp();
        imp.elapsed_tile.set(
            &super::format_duration_secs(self.elapsed().as_secs()),
            if imp.paused.get() {
                "clock stopped while paused"
            } else {
                ""
            },
        );
        self.update_rate_eta();
    }

    fn update_rate_eta(&self) {
        let imp = self.imp();
        let estimate = (!imp.paused.get())
            .then(|| {
                let samples = imp.samples.borrow();
                let (first_t, first_i) = samples.front()?;
                let (last_t, last_i) = samples.back()?;
                let remaining = imp.last_total.get().saturating_sub(*last_i);
                if remaining == 0 {
                    return None;
                }
                super::rate_and_eta(
                    last_i.saturating_sub(*first_i),
                    last_t.duration_since(*first_t),
                    remaining,
                )
                .map(|(rate, eta)| (rate, eta, remaining))
            })
            .flatten();
        match estimate {
            Some((rate, eta, remaining)) => {
                imp.rate_tile
                    .set(&format!("{rate:.1}/s"), "steps per second");
                imp.eta_tile.set(
                    &format!("~{}", super::format_duration_secs(eta)),
                    &format!("{} steps to go", super::format_thousands(remaining)),
                );
            }
            None if imp.paused.get() => {
                imp.rate_tile.set("—", "paused");
                imp.eta_tile.set("—", "paused");
            }
            None => {
                imp.rate_tile.set("—", "measuring…");
                imp.eta_tile.set("—", "measuring…");
            }
        }
    }

    fn toggle_pause(&self) {
        let imp = self.imp();
        if !imp.running.get() {
            return;
        }
        let Some(win) = self.window() else { return };
        if imp.paused.get() {
            let has_edits = win
                .splat_editor()
                .borrow()
                .as_ref()
                .is_some_and(|e| e.state.has_edits());
            if has_edits {
                self.confirm_resume(win);
            } else {
                self.resume_training();
            }
            return;
        }
        let slot = win.train_session();
        let slot = slot.borrow();
        let Some(session) = slot.as_ref() else { return };
        session.pause();
        imp.paused.set(true);
        if let Some(started) = imp.span_started.take() {
            imp.elapsed_base
                .set(imp.elapsed_base.get() + started.elapsed());
        }
        imp.samples.borrow_mut().clear();
        imp.pause_content
            .set_icon_name("media-playback-start-symbolic");
        imp.pause_content.set_label("Resume");
        imp.status_label.set_text("Paused");
        self.update_phase_label();
        self.update_rate_eta();
        self.append_log(&format!(
            "Paused at iteration {}",
            super::format_thousands(imp.last_iter.get())
        ));
        win.set_splats_editable(true);
    }

    fn confirm_resume(&self, win: crate::window::Window) {
        let alert = adw::AlertDialog::builder()
            .heading("Discard Cleanup Edits?")
            .body("Resuming training rebuilds the model and discards deleted splats.")
            .close_response("cancel")
            .default_response("cancel")
            .build();
        alert.add_responses(&[("cancel", "Cancel"), ("discard", "Resume and Discard")]);
        alert.set_response_appearance("discard", adw::ResponseAppearance::Destructive);
        let panel = self.clone();
        glib::spawn_future_local(async move {
            if alert.choose_future(Some(&win)).await == "discard" {
                win.discard_cleanup_session();
                panel.resume_training();
            }
        });
    }

    fn resume_training(&self) {
        let imp = self.imp();
        if !imp.running.get() || !imp.paused.get() {
            return;
        }
        let Some(win) = self.window() else { return };
        let slot = win.train_session();
        let slot = slot.borrow();
        let Some(session) = slot.as_ref() else { return };
        session.resume();
        imp.paused.set(false);
        imp.span_started.set(Some(Instant::now()));
        imp.pause_content
            .set_icon_name("media-playback-pause-symbolic");
        imp.pause_content.set_label("Pause");
        imp.status_label.set_text("Training…");
        self.update_phase_label();
        self.append_log("Resumed");
        win.set_splats_editable(false);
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

    fn finish_stopped(&self) {
        let imp = self.imp();
        if !imp.running.get() {
            return;
        }
        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);
        let Some(win) = self.window() else { return };
        if let Some(session) = win.train_session().borrow().as_ref() {
            session.stop();
        }
        win.set_splats_editable(win.train_session().borrow().is_some());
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
        win.set_splats_editable(true);
        self.persist_train_state(&win, "final");
        win.refresh_stage_statuses();
        win.show_toast("Training finished");
        self.refresh_idle_state();
    }

    fn on_failed(&self, msg: String) {
        let imp = self.imp();
        tracing::error!("training failed: {msg}");

        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);

        let description = if is_oom(&msg) {
            if let Some(win) = self.window() {
                win.train_session().borrow_mut().take();
                win.viewport().clear_splat_view();
            }
            let reduced = reduced_for_oom(&imp.run_settings.borrow());
            format!(
                "Ran out of GPU memory at {} splats.\n\nLower Max splats (try {:.1}M) \
                 or Max resolution (try {}), then restart the app before training \
                 again — GPU state is unreliable after an out-of-memory error.",
                crate::chart_data::format_count(imp.last_splat_count.get()),
                reduced.max_splats as f64 / 1_000_000.0,
                reduced.max_resolution,
            )
        } else {
            msg.clone()
        };
        let description = format!("{description}\n\n{}", self.run_context());

        imp.failed_page.set_description(Some(&description));
        imp.state_stack.set_visible_child_name("failed");
        if let Some(win) = self.window() {
            win.set_splats_editable(win.train_session().borrow().is_some());
            win.set_stage_status(Stage::Train, &StageStatus::Failed(msg));
            win.show_toast("Training failed");
        }
    }

    fn run_context(&self) -> String {
        let imp = self.imp();
        let mut parts = vec![format!(
            "Reached iteration {} of {} after {}",
            super::format_thousands(imp.last_iter.get()),
            super::format_thousands(
                imp.last_total
                    .get()
                    .max(imp.run_settings.borrow().total_steps)
            ),
            super::format_duration_secs(self.elapsed().as_secs()),
        )];
        if imp.last_splat_count.get() > 0 {
            parts.push(format!(
                "with {} splats",
                crate::chart_data::format_count(imp.last_splat_count.get())
            ));
        }
        if let Some((iter, psnr, ssim)) = imp.last_eval.get() {
            parts.push(format!(
                "last quality check at iteration {}: PSNR {psnr:.2} dB, SSIM {ssim:.3}",
                super::format_thousands(iter)
            ));
        }
        parts.join(", ")
    }

    fn on_stream_closed(&self) {
        let imp = self.imp();
        if !imp.running.get() {
            return;
        }
        imp.epoch.set(imp.epoch.get() + 1);
        imp.running.set(false);
        imp.paused.set(false);
        let msg = "The training process stopped unexpectedly — this usually means the GPU \
                   ran out of memory. Lower Max splats or Max resolution and try again.";
        imp.failed_page
            .set_description(Some(&format!("{msg}\n\n{}", self.run_context())));
        imp.state_stack.set_visible_child_name("failed");
        if let Some(win) = self.window() {
            win.set_splats_editable(win.train_session().borrow().is_some());
            win.set_stage_status(Stage::Train, &StageStatus::Failed(msg.to_string()));
            win.show_toast("Training stopped unexpectedly");
        }
    }

    fn persist_train_state(&self, win: &crate::window::Window, checkpoint: &str) {
        let Some(project) = win.project() else { return };
        let mut p = project.borrow_mut();
        p.meta.train.last_checkpoint = Some(checkpoint.to_owned());
        p.meta.train.last_iter = self.imp().last_iter.get();
        if let Err(e) = p.save() {
            tracing::error!("project save failed: {e}");
            drop(p);
            win.show_toast(&format!("Could not save project: {e}"));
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
    fn progress_text_carries_steps_and_percent() {
        assert_eq!(format_progress(7_500, 30_000), "7,500 / 30,000 steps · 25%");
        assert_eq!(format_progress(120, 0), "120 steps");
    }

    #[test]
    fn next_eval_lands_on_the_following_multiple() {
        assert_eq!(next_eval_iter(0, 1_000, 30_000), Some(1_000));
        assert_eq!(next_eval_iter(999, 1_000, 30_000), Some(1_000));
        assert_eq!(next_eval_iter(1_000, 1_000, 30_000), Some(2_000));
    }

    #[test]
    fn next_eval_stops_at_the_end_of_the_run() {
        assert_eq!(next_eval_iter(29_999, 1_000, 30_000), Some(30_000));
        assert_eq!(next_eval_iter(30_000, 1_000, 30_000), None);
        assert_eq!(next_eval_iter(100, 0, 30_000), None);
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
