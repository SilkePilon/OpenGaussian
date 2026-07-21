use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Stage, StageStatus};
use og_sfm::{Matcher, SfmBinaries, SfmError, SfmEvent, SfmPhase, SfmResult};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use crate::stat_tile::{StatTile, section, tile_grid};

const MAX_LOG_LINES: i32 = 5000;
const LOG_END_MARK: &str = "log-end";
const WARN_RATIO: f64 = 0.8;
const RATE_WINDOW: Duration = Duration::from_secs(15);
const TICKS_PER_STAT_UPDATE: u32 = 4;

enum RunEvent {
    Sfm(SfmEvent),
    Finished(Result<SfmResult, SfmError>),
}

struct PhaseInfo {
    phase: SfmPhase,
    title: &'static str,
    blurb: &'static str,
    unit: &'static str,
}

const PHASES: [PhaseInfo; 3] = [
    PhaseInfo {
        phase: SfmPhase::Features,
        title: "Extract features",
        blurb: "Finding keypoints in every image",
        unit: "images",
    },
    PhaseInfo {
        phase: SfmPhase::Matching,
        title: "Match features",
        blurb: "Comparing image pairs to see which ones overlap",
        unit: "pairs",
    },
    PhaseInfo {
        phase: SfmPhase::Mapping,
        title: "Build map",
        blurb: "Solving camera poses and 3D points with COLMAP's global mapper \
                — this phase reports no step count, so the bar just shows it \
                is working",
        unit: "steps",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolsState {
    Ready,
    Outdated,
    Broken { detail: String },
    Missing,
}

fn tools_state() -> ToolsState {
    use og_sfm::discover::ColmapCapability;

    match og_sfm::discover::find_binaries() {
        Ok(bins) => match og_sfm::discover::colmap_capability(&bins.colmap) {
            ColmapCapability::GlobalMapper => ToolsState::Ready,
            ColmapCapability::TooOld => ToolsState::Outdated,
            ColmapCapability::Unusable { detail } => ToolsState::Broken { detail },
        },
        Err(_) => ToolsState::Missing,
    }
}

fn outdated_description(state: &ToolsState) -> String {
    match state {
        ToolsState::Broken { detail } => format!(
            "The installed COLMAP could not start:\n\n{detail}\n\nReinstalling \
             fetches a complete set of libraries.",
        ),
        _ => "The installed COLMAP has no global mapper. GLOMAP was retired and its \
              global pipeline now ships inside COLMAP 4.0 and newer — OpenGaussian \
              can install a current build for you."
            .to_owned(),
    }
}

fn phase_index(phase: SfmPhase) -> usize {
    PHASES
        .iter()
        .position(|info| info.phase == phase)
        .expect("phase is always in PHASES")
}

fn format_phase_progress(done: u32, total: u32, unit: &str) -> String {
    if total == 0 {
        return format!("{} {unit}", super::format_thousands(done));
    }
    let percent = (f64::from(done) / f64::from(total) * 100.0).round();
    format!(
        "{} / {} {unit} · {percent:.0}%",
        super::format_thousands(done),
        super::format_thousands(total)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhaseUi {
    Pending,
    Active,
    Done,
}

fn phase_ui_states(active: usize) -> [PhaseUi; PHASES.len()] {
    std::array::from_fn(|i| match i.cmp(&active) {
        std::cmp::Ordering::Less => PhaseUi::Done,
        std::cmp::Ordering::Equal => PhaseUi::Active,
        std::cmp::Ordering::Greater => PhaseUi::Pending,
    })
}

pub struct PhaseRow {
    row: adw::ActionRow,
    spinner: adw::Spinner,
    check: gtk::Image,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct PosesPanel {
        pub banner: adw::Banner,
        pub state_stack: gtk::Stack,
        pub matcher_row: adw::ComboRow,
        pub run_btn: gtk::Button,
        pub running_title: gtk::Label,
        pub phase_label: gtk::Label,
        pub phase_rows: RefCell<Vec<PhaseRow>>,
        pub active_phase: Cell<Option<usize>>,
        pub phase_started: Cell<Option<Instant>>,
        pub phase_tile: StatTile,
        pub images_tile: StatTile,
        pub work_tile: StatTile,
        pub rate_tile: StatTile,
        pub elapsed_tile: StatTile,
        pub eta_tile: StatTile,
        pub samples: RefCell<VecDeque<(Instant, u32)>>,
        pub last_progress: Cell<(u32, u32)>,
        pub run_rows: RefCell<Vec<adw::ActionRow>>,
        pub run_started: Cell<Option<Instant>>,
        pub tick: Cell<u32>,
        pub progress: gtk::ProgressBar,
        pub cancel_btn: gtk::Button,
        pub failed_page: adw::StatusPage,
        pub outdated_page: adw::StatusPage,
        pub log_expander: gtk::Expander,
        pub log_view: gtk::TextView,
        pub running: Cell<bool>,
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
                "Recover camera poses from the imported images with COLMAP's global mapper.",
            ));
            blurb.add_css_class("dim-label");
            blurb.set_wrap(true);

            let ready_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            ready_box.set_valign(gtk::Align::Center);
            ready_box.append(&blurb);
            ready_box.append(&list);
            ready_box.append(&self.run_btn);

            let ready_clamp = adw::Clamp::builder()
                .maximum_size(480)
                .child(&ready_box)
                .build();

            let check_btn = gtk::Button::new();
            check_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("view-refresh-symbolic")
                    .label("Check Again")
                    .build(),
            ));
            check_btn.add_css_class("pill");
            let install_btn = gtk::Button::new();
            install_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("folder-download-symbolic")
                    .label("Install SfM Tools…")
                    .build(),
            ));
            install_btn.add_css_class("pill");
            install_btn.add_css_class("suggested-action");
            install_btn.set_action_name(Some("win.install-sfm-tools"));
            let missing_buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            missing_buttons.set_halign(gtk::Align::Center);
            missing_buttons.append(&install_btn);
            missing_buttons.append(&check_btn);
            let outdated_buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            outdated_buttons.set_halign(gtk::Align::Center);
            let update_btn = gtk::Button::new();
            update_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("software-update-available-symbolic")
                    .label("Update COLMAP…")
                    .build(),
            ));
            update_btn.add_css_class("pill");
            update_btn.add_css_class("suggested-action");
            update_btn.set_action_name(Some("win.install-sfm-tools"));
            let recheck_btn = gtk::Button::new();
            recheck_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("view-refresh-symbolic")
                    .label("Check Again")
                    .build(),
            ));
            recheck_btn.add_css_class("pill");
            outdated_buttons.append(&update_btn);
            outdated_buttons.append(&recheck_btn);
            self.outdated_page
                .set_icon_name(Some("software-update-urgent-symbolic"));
            self.outdated_page.set_title("COLMAP Cannot Be Used");
            self.outdated_page.set_child(Some(&outdated_buttons));

            let missing_page = adw::StatusPage::builder()
                .icon_name("dialog-warning-symbolic")
                .title("SfM Tools Not Installed")
                .description(
                    "Pose recovery needs the COLMAP executable. \
                     OpenGaussian can download and install it for you.",
                )
                .child(&missing_buttons)
                .build();

            self.running_title.add_css_class("title-2");
            self.running_title.set_xalign(0.0);
            self.running_title.set_wrap(true);
            self.running_title.set_text("Recovering camera poses…");
            self.phase_label.add_css_class("dim-label");
            self.phase_label.set_xalign(0.0);
            self.phase_label.set_wrap(true);
            self.progress.set_show_text(true);

            let header_box = gtk::Box::new(gtk::Orientation::Vertical, 4);
            header_box.append(&self.running_title);
            header_box.append(&self.phase_label);
            let header_section = gtk::Box::new(gtk::Orientation::Vertical, 10);
            header_section.append(&header_box);
            header_section.append(&self.progress);

            for (tile, title) in [
                (&self.phase_tile, "Phase"),
                (&self.images_tile, "Images"),
                (&self.work_tile, "Phase progress"),
                (&self.rate_tile, "Speed"),
                (&self.elapsed_tile, "Elapsed"),
                (&self.eta_tile, "Remaining"),
            ] {
                tile.install(title);
            }
            let tiles = tile_grid(&[
                &self.phase_tile,
                &self.images_tile,
                &self.work_tile,
                &self.rate_tile,
                &self.elapsed_tile,
                &self.eta_tile,
            ]);

            let phase_list = gtk::ListBox::new();
            phase_list.add_css_class("boxed-list");
            phase_list.set_selection_mode(gtk::SelectionMode::None);
            let mut phase_rows = Vec::new();
            for info in &PHASES {
                let row = adw::ActionRow::builder().title(info.title).build();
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

            let mut run_rows = Vec::new();
            let run_group = adw::PreferencesGroup::new();
            for title in ["Matcher", "Images", "Source"] {
                let row = adw::ActionRow::builder().title(title).build();
                run_group.add(&row);
                run_rows.push(row);
            }
            *self.run_rows.borrow_mut() = run_rows;
            let run_expander = gtk::Expander::new(Some("Settings used for this run"));
            run_expander.set_child(Some(&run_group));

            self.cancel_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("process-stop-symbolic")
                    .label("Cancel")
                    .build(),
            ));
            self.cancel_btn.add_css_class("pill");
            self.cancel_btn.set_halign(gtk::Align::Center);

            let running_box = gtk::Box::new(gtk::Orientation::Vertical, 18);
            running_box.append(&header_section);
            running_box.append(&section("Live stats", &tiles));
            running_box.append(&section("Pipeline", &phase_list));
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
            running_page.append(&self.cancel_btn);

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
            self.state_stack
                .add_named(&self.outdated_page, Some("outdated"));
            self.state_stack.add_named(&running_page, Some("running"));
            self.state_stack.add_named(&failed_scrolled, Some("failed"));
            self.state_stack.set_vexpand(true);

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
                .max_content_height(240)
                .propagate_natural_height(true)
                .build();
            self.log_expander.set_label(Some("Activity"));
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
            for btn in [&check_btn, &recheck_btn] {
                btn.connect_clicked(clone!(
                    #[weak]
                    obj,
                    move |_| obj.refresh_idle_state()
                ));
            }
            retry_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_idle_state()
            ));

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

    #[cfg(debug_assertions)]
    pub fn debug_start(&self) {
        self.start_run();
    }

    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

    pub fn refresh_tools_state(&self) {
        self.refresh_idle_state();
    }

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
        let state = tools_state();
        imp.state_stack.set_visible_child_name(match &state {
            ToolsState::Ready => "ready",
            ToolsState::Outdated | ToolsState::Broken { .. } => {
                imp.outdated_page
                    .set_description(Some(&outdated_description(&state)));
                "outdated"
            }
            ToolsState::Missing => "missing",
        });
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

    fn chosen_matcher(&self, video_source: bool) -> Matcher {
        match self.imp().matcher_row.selected() {
            1 => Matcher::Sequential,
            2 => Matcher::Exhaustive,
            _ if video_source => Matcher::Sequential,
            _ => Matcher::Exhaustive,
        }
    }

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
        let bins = match (og_sfm::discover::find_binaries(), tools_state()) {
            (Ok(bins), ToolsState::Ready) => bins,
            (_, state) => {
                imp.state_stack.set_visible_child_name(match &state {
                    ToolsState::Outdated | ToolsState::Broken { .. } => {
                        imp.outdated_page
                            .set_description(Some(&outdated_description(&state)));
                        "outdated"
                    }
                    _ => "missing",
                });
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

        {
            let mut p = project.borrow_mut();
            if p.meta.sfm.done {
                p.meta.sfm = Default::default();
                if let Err(e) = p.save() {
                    tracing::error!("project save failed: {e}");
                    drop(p);
                    win.show_toast(&format!("Could not save project: {e}"));
                }
            }
        }

        let image_count = project.borrow().meta.import.image_count;
        let subtitles = [
            match matcher {
                Matcher::Sequential => "Sequential".to_owned(),
                Matcher::Exhaustive => "Exhaustive".to_owned(),
            },
            super::format_thousands(image_count),
            if video_source {
                "Video frames".to_owned()
            } else {
                "Imported photos".to_owned()
            },
        ];
        for (row, subtitle) in imp.run_rows.borrow().iter().zip(subtitles) {
            row.set_subtitle(&subtitle);
        }

        imp.running.set(true);
        imp.mapping.set(false);
        imp.banner.set_revealed(false);
        imp.running_title.set_text("Recovering camera poses…");
        imp.phase_label.set_text("Starting COLMAP");
        imp.active_phase.set(None);
        imp.phase_started.set(None);
        imp.last_progress.set((0, 0));
        imp.samples.borrow_mut().clear();
        imp.tick.set(0);
        self.set_phase_ui(&[PhaseUi::Pending; PHASES.len()]);
        imp.run_started.set(Some(Instant::now()));
        imp.phase_tile.set("—", "waiting for COLMAP");
        imp.images_tile
            .set(&super::format_thousands(image_count), "in this project");
        imp.work_tile.reset("—");
        imp.rate_tile.reset("—");
        imp.elapsed_tile.reset("0:00");
        imp.eta_tile.reset("—");
        imp.progress.set_fraction(0.0);
        imp.progress.set_text(None);
        imp.cancel_btn.set_sensitive(true);
        imp.log_view.buffer().set_text("");
        imp.log_expander.set_visible(true);
        imp.state_stack.set_visible_child_name("running");
        win.set_stage_status(Stage::Poses, &StageStatus::Running);

        let weak = self.downgrade();
        glib::timeout_add_local(Duration::from_millis(120), move || match weak.upgrade() {
            Some(panel) if panel.imp().running.get() => {
                let imp = panel.imp();
                if imp.mapping.get() {
                    imp.progress.pulse();
                }
                let tick = imp.tick.get() + 1;
                imp.tick.set(tick);
                if tick.is_multiple_of(TICKS_PER_STAT_UPDATE) {
                    panel.update_stats();
                }
                glib::ControlFlow::Continue
            }
            _ => glib::ControlFlow::Break,
        });

        let token = CancellationToken::new();
        *imp.cancel_token.borrow_mut() = Some(token.clone());

        let (ui_tx, mut ui_rx) = tokio::sync::mpsc::unbounded_channel::<RunEvent>();
        let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel::<SfmEvent>(256);
        let forward_tx = ui_tx.clone();
        crate::runtime().spawn(async move {
            let forward = tokio::spawn(async move {
                while let Some(event) = evt_rx.recv().await {
                    if forward_tx.send(RunEvent::Sfm(event)).is_err() {
                        break;
                    }
                }
            });
            let result = run_pipeline(
                bins, images_dir, database, sparse_out, matcher, evt_tx, token,
            )
            .await;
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
            imp.phase_label
                .set_text("Waiting for the current COLMAP step to stop");
            self.append_log("Cancel requested");
        }
    }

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
                let index = phase_index(phase);
                self.close_active_phase();
                imp.mapping.set(phase == SfmPhase::Mapping);
                imp.active_phase.set(Some(index));
                imp.phase_started.set(Some(Instant::now()));
                imp.last_progress.set((0, 0));
                imp.samples.borrow_mut().clear();
                self.set_phase_ui(&phase_ui_states(index));
                let info = &PHASES[index];
                imp.phase_label.set_text(info.blurb);
                imp.phase_tile.set(
                    info.title,
                    &format!("step {} of {}", index + 1, PHASES.len()),
                );
                imp.progress.set_fraction(0.0);
                if imp.mapping.get() {
                    imp.progress.set_text(Some("Building map — no step count"));
                    imp.work_tile.set("—", "not counted in this phase");
                    if let Some(widgets) = imp.phase_rows.borrow().get(index) {
                        widgets.row.set_subtitle("This can take a while…");
                    }
                } else {
                    imp.progress
                        .set_text(Some(&format_phase_progress(0, 0, info.unit)));
                    imp.work_tile.reset("—");
                }
                self.append_log(&format!("{} — {}", info.title, info.blurb));
            }
            SfmEvent::Progress { done, total } => {
                if !imp.mapping.get() && total > 0 {
                    imp.last_progress.set((done, total));
                    imp.progress
                        .set_fraction(f64::from(done) / f64::from(total));
                    let unit = imp
                        .active_phase
                        .get()
                        .map_or("steps", |index| PHASES[index].unit);
                    imp.progress
                        .set_text(Some(&format_phase_progress(done, total, unit)));
                    if let Some(index) = imp.active_phase.get()
                        && let Some(widgets) = imp.phase_rows.borrow().get(index)
                    {
                        widgets.row.set_subtitle(&format!(
                            "{} / {} {unit}",
                            super::format_thousands(done),
                            super::format_thousands(total)
                        ));
                    }
                    let mut samples = imp.samples.borrow_mut();
                    let now = Instant::now();
                    samples.push_back((now, done));
                    while let Some((t, _)) = samples.front() {
                        if now.duration_since(*t) > RATE_WINDOW {
                            samples.pop_front();
                        } else {
                            break;
                        }
                    }
                }
            }
            SfmEvent::Log(line) => self.append_log(&line),
        }
    }

    fn close_active_phase(&self) {
        let imp = self.imp();
        let (Some(index), Some(started)) = (imp.active_phase.get(), imp.phase_started.get()) else {
            return;
        };
        if let Some(widgets) = imp.phase_rows.borrow().get(index) {
            widgets.row.set_subtitle(&format!(
                "took {}",
                super::format_duration_secs(started.elapsed().as_secs())
            ));
        }
    }

    fn elapsed(&self) -> Duration {
        self.imp()
            .run_started
            .get()
            .map_or(Duration::ZERO, |started| started.elapsed())
    }

    fn update_stats(&self) {
        let imp = self.imp();
        imp.elapsed_tile.set(
            &super::format_duration_secs(self.elapsed().as_secs()),
            &imp.phase_started.get().map_or(String::new(), |started| {
                format!(
                    "{} in this phase",
                    super::format_duration_secs(started.elapsed().as_secs())
                )
            }),
        );

        let (done, total) = imp.last_progress.get();
        let unit = imp
            .active_phase
            .get()
            .map_or("steps", |index| PHASES[index].unit);
        if imp.mapping.get() {
            imp.work_tile.set("—", "not counted in this phase");
            imp.rate_tile.set("—", "not counted in this phase");
            imp.eta_tile.set("—", "map building has no estimate");
            return;
        }
        if total > 0 {
            imp.work_tile.set(
                &format!(
                    "{} / {}",
                    super::format_thousands(done),
                    super::format_thousands(total)
                ),
                unit,
            );
        }

        let estimate = (|| {
            let samples = imp.samples.borrow();
            let (first_t, first_done) = samples.front().copied()?;
            let (last_t, last_done) = samples.back().copied()?;
            let remaining = total.saturating_sub(last_done);
            if remaining == 0 {
                return None;
            }
            super::rate_and_eta(
                last_done.saturating_sub(first_done),
                last_t.saturating_duration_since(first_t),
                remaining,
            )
            .map(|(rate, eta)| (rate, eta, remaining))
        })();
        match estimate {
            Some((rate, eta, remaining)) => {
                imp.rate_tile
                    .set(&format!("{rate:.1}/s"), &format!("{unit} per second"));
                imp.eta_tile.set(
                    &format!("~{}", super::format_duration_secs(eta)),
                    &format!("{} {unit} to go", super::format_thousands(remaining)),
                );
            }
            None => {
                imp.rate_tile.set("—", "measuring…");
                imp.eta_tile.set("—", "measuring…");
            }
        }
    }

    fn run_context(&self) -> String {
        let imp = self.imp();
        let phase = imp
            .active_phase
            .get()
            .map_or("startup", |index| PHASES[index].title);
        let mut text = format!(
            "Stopped in “{phase}” after {}",
            super::format_duration_secs(self.elapsed().as_secs())
        );
        let (done, total) = imp.last_progress.get();
        if total > 0 {
            let unit = imp
                .active_phase
                .get()
                .map_or("steps", |index| PHASES[index].unit);
            text.push_str(&format!(
                ", {} of {} {unit} processed",
                super::format_thousands(done),
                super::format_thousands(total)
            ));
        }
        text
    }

    fn append_log(&self, line: &str) {
        let imp = self.imp();
        let buffer = imp.log_view.buffer();
        let mut end = buffer.end_iter();
        let stamp = super::format_duration_secs(self.elapsed().as_secs());
        buffer.insert(&mut end, &format!("{stamp:>7}  "));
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

    fn finish_run(&self, result: Result<SfmResult, SfmError>) {
        let imp = self.imp();
        let context = self.run_context();
        self.close_active_phase();
        imp.running.set(false);
        imp.mapping.set(false);
        imp.cancel_token.borrow_mut().take();
        let Some(win) = self.window() else { return };

        match result {
            Ok(SfmResult { registered, total }) => {
                self.append_log(&format!(
                    "Finished — {registered} of {total} images registered in {}",
                    super::format_duration_secs(self.elapsed().as_secs())
                ));
                imp.run_started.set(None);
                self.set_phase_ui(&phase_ui_states(PHASES.len()));
                if let Some(project) = win.project() {
                    let mut p = project.borrow_mut();
                    p.meta.sfm.registered = registered;
                    p.meta.sfm.total = total;
                    p.meta.sfm.done = true;
                    if let Err(e) = p.save() {
                        tracing::error!("project save failed: {e}");
                        drop(p);
                        win.show_toast(&format!("Could not save project: {e}"));
                    }
                }
                win.refresh_stage_statuses();
                win.refresh_scene_overlay();
                self.show_success_banner(registered, total);
                imp.state_stack.set_visible_child_name("ready");
                win.show_toast("Pose recovery finished");
            }
            Err(SfmError::Cancelled) => {
                self.append_log(&format!("Cancelled. {context}"));
                imp.run_started.set(None);
                win.refresh_stage_statuses();
                imp.state_stack.set_visible_child_name("ready");
                win.show_toast("Pose recovery cancelled");
            }
            Err(SfmError::BinariesNotFound) => {
                imp.run_started.set(None);
                win.refresh_stage_statuses();
                imp.state_stack.set_visible_child_name("missing");
            }
            Err(SfmError::ColmapTooOld) => {
                imp.run_started.set(None);
                win.refresh_stage_statuses();
                imp.state_stack.set_visible_child_name("outdated");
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
                self.append_log(&format!("Failed — {err}"));
                imp.run_started.set(None);
                imp.failed_page.set_title(&title);
                imp.failed_page
                    .set_description(Some(&format!("{description}\n\n{context}")));
                imp.log_expander.set_expanded(true);
                imp.state_stack.set_visible_child_name("failed");
                win.set_stage_status(Stage::Poses, &StageStatus::Failed(err.to_string()));
            }
        }
    }
}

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
    // The database lives in the cache directory, not the project folder, so
    // its parent may not exist yet.
    if let Some(parent) = database.parent() {
        tokio::fs::create_dir_all(parent).await?;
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
        assert_eq!(phase_ui_states(PHASES.len()), [Done, Done, Done]);
    }

    #[test]
    fn phase_index_matches_pipeline_order() {
        assert_eq!(phase_index(SfmPhase::Features), 0);
        assert_eq!(phase_index(SfmPhase::Matching), 1);
        assert_eq!(phase_index(SfmPhase::Mapping), 2);
    }

    #[test]
    fn phase_progress_names_the_unit_it_counts() {
        assert_eq!(
            format_phase_progress(412, 1_800, "pairs"),
            "412 / 1,800 pairs · 23%"
        );
        assert_eq!(
            format_phase_progress(0, 185, "images"),
            "0 / 185 images · 0%"
        );
    }

    #[test]
    fn phase_progress_without_a_total_just_counts() {
        assert_eq!(format_phase_progress(0, 0, "images"), "0 images");
        assert_eq!(format_phase_progress(1_500, 0, "pairs"), "1,500 pairs");
    }
}
