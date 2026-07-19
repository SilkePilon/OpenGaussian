use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Pipeline, Stage, StageStatus};
use og_core::project::Project;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

enum CleanupMessage {
    Progress {
        fraction: f32,
        label: &'static str,
    },
    Done {
        means: Vec<glam::Vec3>,
        report: og_train::cleanup::CleanupReport,
    },
    Failed(anyhow::Error),
}

fn cleanup_summary(report: &og_train::cleanup::CleanupReport, selected: usize) -> String {
    let parts: Vec<String> = report
        .breakdown()
        .into_iter()
        .map(|(label, count)| format!("{} {label}", crate::chart_data::format_count(count)))
        .collect();
    format!(
        "Selected {} splats to remove — {}",
        crate::chart_data::format_count(selected as u32),
        parts.join(", ")
    )
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Window {
        pub toast_overlay: adw::ToastOverlay,
        pub main_stack: gtk::Stack,
        pub nav_view: adw::NavigationView,
        pub stage_pages: RefCell<Vec<adw::NavigationPage>>,
        pub next_btns: RefCell<Vec<Option<gtk::Button>>>,
        pub step_indicators: RefCell<Vec<crate::step_indicator::StepIndicator>>,
        #[cfg(debug_assertions)]
        pub train_panel: RefCell<Option<crate::stages::train::TrainPanel>>,
        #[cfg(debug_assertions)]
        pub poses_panel: RefCell<Option<crate::stages::poses::PosesPanel>>,
        #[cfg(debug_assertions)]
        pub import_panel: RefCell<Option<crate::stages::import::ImportPanel>>,
        pub viewport: crate::viewport::Viewport,
        pub viewer_window: RefCell<Option<adw::Window>>,
        pub project: RefCell<Option<Rc<RefCell<Project>>>>,
        pub train_session: Rc<RefCell<Option<og_train::TrainSession>>>,
        pub splat_editor: Rc<RefCell<Option<crate::splat_editor::SplatEditor>>>,
        pub splats_editable: Cell<bool>,
        pub cleanup_epoch: Cell<u64>,
        pub cleanup_bar: RefCell<Option<crate::viewer_window::CleanupBar>>,
        pub auto_clean_running: Cell<bool>,
        pub camera_state: RefCell<og_viewer::CameraState>,
        pub timeline: RefCell<Option<crate::timeline::Timeline>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Window {
        const NAME: &'static str = "OgWindow";
        type Type = super::Window;
        type ParentType = adw::ApplicationWindow;
    }

    impl ObjectImpl for Window {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();
            obj.set_title(Some("OpenGaussian"));
            obj.set_default_size(640, 740);

            let train_panel = crate::stages::train::TrainPanel::new();
            let poses_panel = crate::stages::poses::PosesPanel::new();
            let import_panel = crate::stages::import::ImportPanel::new();
            #[cfg(debug_assertions)]
            {
                *self.train_panel.borrow_mut() = Some(train_panel.clone());
                *self.poses_panel.borrow_mut() = Some(poses_panel.clone());
                *self.import_panel.borrow_mut() = Some(import_panel.clone());
            }
            let panels: [gtk::Widget; 4] = [
                import_panel.upcast(),
                poses_panel.upcast(),
                train_panel.upcast(),
                crate::stages::export::ExportPanel::new().upcast(),
            ];
            let stages = Stage::all();
            let mut pages = Vec::new();
            let mut next_btns = Vec::new();
            let mut indicators = Vec::new();
            for (i, (stage, panel)) in stages.iter().zip(&panels).enumerate() {
                let header = adw::HeaderBar::new();
                header.set_title_widget(Some(&adw::WindowTitle::new(&stage.to_string(), "")));
                #[cfg(debug_assertions)]
                header.pack_end(&obj.debug_menu_button());

                let next_btn = stages.get(i + 1).map(|next_stage| {
                    let btn = gtk::Button::new();
                    btn.set_child(Some(
                        &adw::ButtonContent::builder()
                            .icon_name("go-next-symbolic")
                            .label("Next")
                            .build(),
                    ));
                    btn.add_css_class("suggested-action");
                    btn.set_sensitive(false);
                    let next_stage = *next_stage;
                    btn.connect_clicked(clone!(
                        #[weak]
                        obj,
                        move |_| {
                            let pages = obj.imp().stage_pages.borrow();
                            obj.imp().nav_view.push(&pages[stage_index(next_stage)]);
                        }
                    ));
                    header.pack_end(&btn);
                    btn
                });
                next_btns.push(next_btn);

                let view_btn = gtk::Button::from_icon_name("view-reveal-symbolic");
                view_btn.set_tooltip_text(Some("Open 3D View"));
                view_btn.set_action_name(Some("win.open-3d-view"));
                header.pack_end(&view_btn);

                let toolbar = adw::ToolbarView::new();
                toolbar.add_top_bar(&header);
                let indicator = crate::step_indicator::StepIndicator::new(*stage);
                toolbar.add_top_bar(&indicator);
                indicators.push(indicator);
                toolbar.set_content(Some(panel));

                let page = adw::NavigationPage::builder()
                    .title(stage.to_string())
                    .tag(stage.to_string())
                    .child(&toolbar)
                    .build();
                pages.push(page);
            }
            self.nav_view.add(&pages[0]);
            *self.stage_pages.borrow_mut() = pages;
            *self.next_btns.borrow_mut() = next_btns;
            *self.step_indicators.borrow_mut() = indicators;

            self.viewport.connect_gpu_name_notify(clone!(
                #[weak]
                obj,
                move |viewport| {
                    if let Some(name) = viewport.gpu_name() {
                        viewport.set_tooltip_text(Some(&format!("GPU: {name}")));
                        obj.imp()
                            .toast_overlay
                            .add_toast(adw::Toast::new(&format!("Using GPU: {name}")));
                    }
                }
            ));

            self.viewport.connect_shape_captured(clone!(
                #[weak]
                obj,
                move |shape, cam, viewport_px, mode| {
                    let editor = obj.splat_editor();
                    let applied = match editor.borrow_mut().as_mut() {
                        Some(editor) => {
                            editor.state.apply_shape(&shape, &cam, viewport_px, mode);
                            true
                        }
                        None => false,
                    };
                    if applied {
                        obj.cleanup_changed();
                    } else {
                        obj.ensure_cleanup_session();
                    }
                }
            ));

            let welcome = crate::welcome::Welcome::new();
            self.main_stack
                .set_transition_type(gtk::StackTransitionType::Crossfade);
            self.main_stack.set_transition_duration(250);
            self.main_stack.add_named(&welcome, Some("welcome"));
            self.main_stack.add_named(&self.nav_view, Some("wizard"));
            self.main_stack.set_visible_child_name("welcome");

            self.toast_overlay.set_child(Some(&self.main_stack));
            obj.set_content(Some(&self.toast_overlay));

            #[cfg(debug_assertions)]
            obj.install_debug_actions();

            let action = gio::SimpleAction::new("open-3d-view", None);
            action.connect_activate(clone!(
                #[weak]
                obj,
                move |_, _| crate::viewer_window::present(&obj)
            ));
            obj.add_action(&action);

            let action = gio::SimpleAction::new("install-sfm-tools", None);
            action.connect_activate(clone!(
                #[weak]
                obj,
                move |_, _| crate::sfm_installer::present(&obj)
            ));
            obj.add_action(&action);

            if std::env::var_os("OPENGAUSSIAN_AUTORUN").is_none() {
                glib::idle_add_local_once(clone!(
                    #[weak]
                    obj,
                    move || {
                        let usable = og_sfm::discover::find_binaries().is_ok_and(|bins| {
                            og_sfm::discover::supports_global_mapper(&bins.colmap)
                        });
                        if !usable {
                            crate::sfm_installer::present(&obj);
                        }
                    }
                ));
            }

            #[cfg(debug_assertions)]
            if let Ok(dir) = std::env::var("OPENGAUSSIAN_AUTORUN_POSES") {
                glib::timeout_add_seconds_local_once(
                    2,
                    clone!(
                        #[weak]
                        obj,
                        move || {
                            match og_core::project::Project::open(std::path::Path::new(&dir)) {
                                Ok(project) => obj.set_project(project),
                                Err(e) => {
                                    tracing::error!("autorun: could not open {dir}: {e}");
                                    return;
                                }
                            }
                            if let Some(panel) = obj.imp().poses_panel.borrow().as_ref() {
                                tracing::info!("autorun: starting pose recovery");
                                panel.debug_start();
                            }
                        }
                    ),
                );
            }

            #[cfg(debug_assertions)]
            if let Ok(spec) = std::env::var("OPENGAUSSIAN_AUTORUN_VIDEO_PICKER") {
                let (dir, video) = spec.split_once('|').unwrap_or((spec.as_str(), ""));
                let dir = dir.to_owned();
                let video = std::path::PathBuf::from(video);
                glib::timeout_add_seconds_local_once(
                    2,
                    clone!(
                        #[weak]
                        obj,
                        move || {
                            match og_core::project::Project::open(std::path::Path::new(&dir)) {
                                Ok(project) => obj.set_project(project),
                                Err(e) => {
                                    tracing::error!("autorun: could not open {dir}: {e}");
                                    return;
                                }
                            }
                            crate::video_picker::debug_present(&obj, video.clone());
                        }
                    ),
                );
            }

            #[cfg(debug_assertions)]
            if let Ok(dir) = std::env::var("OPENGAUSSIAN_AUTORUN") {
                glib::timeout_add_seconds_local(2, || {
                    tracing::info!("autorun: main loop alive");
                    glib::ControlFlow::Continue
                });
                glib::timeout_add_seconds_local_once(
                    2,
                    clone!(
                        #[weak]
                        obj,
                        move || {
                            match og_core::project::Project::open(std::path::Path::new(&dir)) {
                                Ok(project) => obj.set_project(project),
                                Err(e) => {
                                    tracing::error!("autorun: could not open {dir}: {e}");
                                    return;
                                }
                            }
                            crate::viewer_window::present(&obj);
                            if let Some(panel) = obj.imp().train_panel.borrow().as_ref() {
                                tracing::info!("autorun: starting training");
                                panel.debug_start();
                            }
                            autorun_video(&obj);
                        }
                    ),
                );
            }
        }
    }

    #[cfg(debug_assertions)]
    fn autorun_video(obj: &super::Window) {
        let Ok(output) = std::env::var("OPENGAUSSIAN_AUTORUN_VIDEO") else {
            return;
        };
        glib::timeout_add_seconds_local_once(
            25,
            clone!(
                #[weak]
                obj,
                move || {
                    let Some(timeline) = obj.timeline_slot().borrow().clone() else {
                        tracing::error!("autorun: no timeline");
                        return;
                    };
                    timeline.debug_demo_keys();
                    tracing::info!(
                        "autorun: rendering {} keys to {output}",
                        timeline.track().keys().len()
                    );
                    crate::render_job::debug_render(
                        &obj,
                        timeline.track(),
                        std::path::PathBuf::from(&output),
                    );
                    glib::timeout_add_seconds_local_once(
                        20,
                        clone!(
                            #[weak]
                            obj,
                            move || {
                                tracing::info!("autorun: reopening the 3D view");
                                let open = obj.viewer_window_slot().borrow().clone();
                                if let Some(window) = open {
                                    window.close();
                                }
                                crate::viewer_window::present(&obj);
                            }
                        ),
                    );
                }
            ),
        );
    }

    #[cfg(not(debug_assertions))]
    fn autorun_video(_: &super::Window) {}

    impl WidgetImpl for Window {}
    impl WindowImpl for Window {}
    impl ApplicationWindowImpl for Window {}
    impl AdwApplicationWindowImpl for Window {}
}

glib::wrapper! {
    pub struct Window(ObjectSubclass<imp::Window>)
        @extends adw::ApplicationWindow, gtk::ApplicationWindow, gtk::Window, gtk::Widget,
        @implements gio::ActionGroup, gio::ActionMap, gtk::Accessible, gtk::Buildable,
                    gtk::ConstraintTarget, gtk::Native, gtk::Root, gtk::ShortcutManager;
}

impl Window {
    pub fn new(app: &impl IsA<gtk::Application>) -> Self {
        glib::Object::builder().property("application", app).build()
    }

    pub fn set_project(&self, project: Project) {
        crate::recents::add(crate::recents::RecentEntry {
            name: project.meta.name.clone(),
            path: project.dir.clone(),
        });
        self.set_title(Some(&format!("{} — OpenGaussian", project.meta.name)));
        self.imp().train_session.borrow_mut().take();
        self.discard_cleanup_session();
        self.set_splats_editable(false);
        let resume_at = Pipeline::from_project(&project).first_pending();
        *self.imp().project.borrow_mut() = Some(Rc::new(RefCell::new(project)));
        self.refresh_stage_statuses();
        self.viewport().clear();
        self.load_camera_state();
        self.refresh_scene_overlay();
        self.imp().main_stack.set_visible_child_name("wizard");
        self.push_through(resume_at);
    }

    fn push_through(&self, stage: Stage) {
        let pages = self.imp().stage_pages.borrow();
        let stack: Vec<adw::NavigationPage> = pages[..=stage_index(stage)].to_vec();
        self.imp().nav_view.replace(&stack);
    }

    pub fn project(&self) -> Option<Rc<RefCell<Project>>> {
        self.imp().project.borrow().clone()
    }

    pub fn refresh_stage_statuses(&self) {
        let Some(project) = self.imp().project.borrow().clone() else {
            return;
        };
        let pipeline = Pipeline::from_project(&project.borrow());
        for stage in Stage::all() {
            self.set_stage_status(stage, &pipeline.status(stage));
        }
    }

    pub fn set_stage_status(&self, stage: Stage, status: &StageStatus) {
        let done = matches!(status, StageStatus::Done);
        for indicator in self.imp().step_indicators.borrow().iter() {
            indicator.set_done(stage, done);
        }
        let btns = self.imp().next_btns.borrow();
        let Some(Some(btn)) = btns.get(stage_index(stage)) else {
            return;
        };
        btn.set_sensitive(done);
        let continue_to = Stage::all()
            .get(stage_index(stage) + 1)
            .map(|next| format!("Continue to {next}"));
        btn.set_tooltip_text(match status {
            StageStatus::Done => continue_to.as_deref(),
            StageStatus::Running => Some("Waiting for this step to finish"),
            _ => Some("Complete this step first"),
        });
    }

    pub fn refresh_sfm_state(&self) {
        let pages = self.imp().stage_pages.borrow();
        for page in pages.iter() {
            if let Some(panel) = page
                .child()
                .and_downcast::<adw::ToolbarView>()
                .and_then(|t| t.content())
                .and_downcast::<crate::stages::poses::PosesPanel>()
            {
                panel.refresh_tools_state();
            }
        }
    }

    pub fn viewport(&self) -> crate::viewport::Viewport {
        self.imp().viewport.clone()
    }

    pub fn camera_state(&self) -> og_viewer::CameraState {
        self.imp().camera_state.borrow().clone()
    }

    pub fn timeline_slot(&self) -> &RefCell<Option<crate::timeline::Timeline>> {
        &self.imp().timeline
    }

    #[cfg(debug_assertions)]
    pub fn debug_extract_video(
        &self,
        video: std::path::PathBuf,
        opts: og_io::video::ExtractOptions,
    ) {
        if let Some(panel) = self.imp().import_panel.borrow().as_ref() {
            panel.debug_begin_video_import(video, opts);
        }
    }

    fn load_camera_state(&self) {
        let state = match self.project() {
            Some(project) => og_viewer::CameraState::load(&project.borrow().camera_file()),
            None => og_viewer::CameraState::default(),
        };
        self.viewport().set_grade(state.grade);
        if let Some(timeline) = self.imp().timeline.borrow().as_ref() {
            timeline.set_track(state.track.clone());
            timeline.set_effects(state.effects.clone());
        }
        *self.imp().camera_state.borrow_mut() = state;
    }

    pub fn save_camera_state(&self) {
        let imp = self.imp();
        {
            let mut state = imp.camera_state.borrow_mut();
            state.grade = self.viewport().grade();
            if let Some(timeline) = imp.timeline.borrow().as_ref() {
                state.track = timeline.track();
                state.effects = timeline.effects();
            }
        }
        let Some(project) = self.project() else {
            return;
        };
        let path = project.borrow().camera_file();
        if let Err(e) = imp.camera_state.borrow().save(&path) {
            tracing::warn!("could not save camera state to {}: {e}", path.display());
        }
    }

    pub fn viewer_window_slot(&self) -> &RefCell<Option<adw::Window>> {
        &self.imp().viewer_window
    }

    pub fn viewer_window_open(&self) -> bool {
        self.imp().viewer_window.borrow().is_some()
    }

    pub fn train_session(&self) -> Rc<RefCell<Option<og_train::TrainSession>>> {
        self.imp().train_session.clone()
    }

    pub fn splats_editable(&self) -> bool {
        self.imp().splats_editable.get()
    }

    pub fn set_splats_editable(&self, editable: bool) {
        self.imp().splats_editable.set(editable);
        if !editable {
            let imp = self.imp();
            imp.cleanup_epoch.set(imp.cleanup_epoch.get() + 1);
            self.discard_cleanup_session();
        }
        self.refresh_cleanup_bar();
    }

    pub fn splat_editor(&self) -> Rc<RefCell<Option<crate::splat_editor::SplatEditor>>> {
        self.imp().splat_editor.clone()
    }

    fn refresh_cleanup_bar(&self) {
        if let Some(bar) = self.imp().cleanup_bar.borrow().as_ref() {
            bar.refresh(self);
        }
    }

    pub fn ensure_cleanup_session(&self) {
        if self.imp().splat_editor.borrow().is_some() {
            return;
        }
        let Some(view) = self.train_session().borrow().as_ref().map(|s| s.splats()) else {
            return;
        };
        let Some(splats) = view.latest() else {
            self.show_toast("No splats to clean up yet");
            return;
        };
        let splats = splats.bake_min_scale();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let means_splats = splats.clone();
        crate::runtime().spawn(async move {
            let _ = tx.send(og_train::splat_means(&means_splats).await);
        });
        let epoch = self.imp().cleanup_epoch.get();
        let win = self.clone();
        glib::spawn_future_local(async move {
            let Some(result) = rx.recv().await else {
                return;
            };
            if win.imp().cleanup_epoch.get() != epoch || !win.splats_editable() {
                return;
            }
            match result {
                Ok(means) => {
                    let means: Vec<glam::Vec3> = means;
                    *win.imp().splat_editor.borrow_mut() = Some(crate::splat_editor::SplatEditor {
                        base: splats,
                        state: crate::splat_editor::SelectionState::new(means),
                    });
                    win.cleanup_changed();
                }
                Err(e) => {
                    tracing::error!("cleanup snapshot failed: {e:#}");
                    win.show_toast("Could not read the model for cleanup");
                    win.viewport().set_active_tool(None);
                    win.refresh_cleanup_bar();
                }
            }
        });
    }

    pub fn run_auto_cleanup(&self, settings: og_train::cleanup::CleanupSettings) {
        let imp = self.imp();
        if imp.auto_clean_running.get() {
            return;
        }
        if !self.splats_editable() {
            self.show_toast("Pause or finish training before cleaning up");
            return;
        }
        let existing = imp
            .splat_editor
            .borrow()
            .as_ref()
            .map(|editor| editor.base.clone());
        let splats = match existing {
            Some(splats) => splats,
            None => {
                let Some(view) = self.train_session().borrow().as_ref().map(|s| s.splats()) else {
                    return;
                };
                let Some(splats) = view.latest() else {
                    self.show_toast("No splats to clean up yet");
                    return;
                };
                splats.bake_min_scale()
            }
        };

        imp.auto_clean_running.set(true);
        self.set_cleanup_progress(Some((0.0, "Reading the model from the GPU")));
        self.refresh_cleanup_bar();
        let epoch = imp.cleanup_epoch.get();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let attr_splats = splats.clone();
        crate::runtime().spawn(async move {
            let attrs = match og_train::splat_attributes(&attr_splats).await {
                Ok(attrs) => attrs,
                Err(e) => {
                    let _ = tx.send(CleanupMessage::Failed(e));
                    return;
                }
            };
            let progress_tx = tx.clone();
            let flagged = tokio::task::spawn_blocking(move || {
                let report = og_train::cleanup::flag_splats_with_progress(
                    og_train::cleanup::SplatAttrs {
                        means: &attrs.means,
                        max_scales: &attrs.max_scales,
                        opacities: &attrs.opacities,
                    },
                    &settings,
                    &mut |p| {
                        let _ = progress_tx.send(CleanupMessage::Progress {
                            fraction: p.fraction,
                            label: p.label,
                        });
                    },
                );
                (attrs.means, report)
            })
            .await;
            let _ = match flagged {
                Ok((means, report)) => tx.send(CleanupMessage::Done { means, report }),
                Err(e) => tx.send(CleanupMessage::Failed(anyhow::anyhow!(
                    "cleanup task did not finish: {e}"
                ))),
            };
        });

        let win = self.clone();
        glib::spawn_future_local(async move {
            while let Some(message) = rx.recv().await {
                let stale = win.imp().cleanup_epoch.get() != epoch || !win.splats_editable();
                if stale {
                    break;
                }
                match message {
                    CleanupMessage::Progress { fraction, label } => {
                        win.set_cleanup_progress(Some((fraction, label)));
                        continue;
                    }
                    CleanupMessage::Done { means, report } => {
                        win.imp().auto_clean_running.set(false);
                        win.set_cleanup_progress(None);
                        win.apply_cleanup_report(splats, means, &report);
                    }
                    CleanupMessage::Failed(e) => {
                        tracing::error!("auto cleanup failed: {e:#}");
                        win.imp().auto_clean_running.set(false);
                        win.set_cleanup_progress(None);
                        win.show_toast("Could not read the model for cleanup");
                        win.refresh_cleanup_bar();
                    }
                }
                return;
            }
            win.imp().auto_clean_running.set(false);
            win.set_cleanup_progress(None);
            win.refresh_cleanup_bar();
        });
    }

    fn set_cleanup_progress(&self, state: Option<(f32, &str)>) {
        if let Some(bar) = self.imp().cleanup_bar.borrow().as_ref() {
            bar.set_progress(state);
        }
    }

    fn apply_cleanup_report(
        &self,
        splats: og_train::Splats,
        means: Vec<glam::Vec3>,
        report: &og_train::cleanup::CleanupReport,
    ) {
        let selected = {
            let slot = self.imp().splat_editor.clone();
            let mut slot = slot.borrow_mut();
            let editor = slot.get_or_insert_with(|| crate::splat_editor::SplatEditor {
                base: splats,
                state: crate::splat_editor::SelectionState::new(means),
            });
            editor.state.select_mask(&report.mask())
        };
        self.cleanup_changed();
        if selected == 0 {
            self.show_toast("Nothing to clean up — no floaters found");
        } else {
            self.show_toast(&cleanup_summary(report, selected));
        }
    }

    pub fn cleanup_changed(&self) {
        let render = self
            .imp()
            .splat_editor
            .borrow()
            .as_ref()
            .map(|e| e.render_splats());
        self.viewport().set_edited_splats(render);
        self.refresh_cleanup_bar();
    }

    pub fn discard_cleanup_session(&self) {
        let imp = self.imp();
        imp.cleanup_epoch.set(imp.cleanup_epoch.get() + 1);
        self.imp().splat_editor.borrow_mut().take();
        self.viewport().set_edited_splats(None);
        self.viewport().set_active_tool(None);
        self.refresh_cleanup_bar();
    }

    pub fn cleanup_export_splats(&self) -> Option<og_train::Splats> {
        self.imp()
            .splat_editor
            .borrow()
            .as_ref()
            .filter(|e| e.state.has_edits())
            .map(|e| e.export_splats())
    }

    pub fn refresh_scene_overlay(&self) {
        let viewport = self.viewport();
        viewport.set_scene_overlay(Vec::new(), Vec::new());
        if !self.viewer_window_open() {
            return;
        }
        let Some(project) = self.project() else {
            return;
        };
        let (project_dir, done, sparse0) = {
            let p = project.borrow();
            (p.dir.clone(), p.meta.sfm.done, p.sparse_dir().join("0"))
        };
        if !done || !sparse0.is_dir() {
            return;
        }

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        crate::runtime().spawn_blocking(move || {
            let _ = tx.send(og_viewer::load_sparse(&sparse0));
        });
        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            let Some(result) = rx.recv().await else {
                return;
            };
            let Some(win) = weak.upgrade() else { return };
            if win.project().is_none_or(|p| p.borrow().dir != project_dir) {
                return;
            }
            match result {
                Ok(scene) => {
                    win.viewport()
                        .frame_scene(scene.up, scene.center, scene.extent);
                    win.viewport().set_scene_overlay(scene.points, scene.frusta);
                }
                Err(e) => {
                    tracing::warn!("sparse overlay load failed: {e:#}");
                    win.show_toast("Could not load the sparse model for display");
                }
            }
        });
    }

    pub fn show_toast(&self, message: &str) {
        self.imp().toast_overlay.add_toast(adw::Toast::new(message));
    }

    pub fn add_toast(&self, toast: adw::Toast) {
        self.imp().toast_overlay.add_toast(toast);
    }

    #[cfg(debug_assertions)]
    fn debug_menu_button(&self) -> gtk::MenuButton {
        let menu = gio::Menu::new();
        menu.append(Some("Random splats"), Some("win.debug-random-splats"));
        menu.append(Some("Open PLY in viewport"), Some("win.debug-open-ply"));
        gtk::MenuButton::builder()
            .icon_name("applications-science-symbolic")
            .tooltip_text("Debug")
            .menu_model(&menu)
            .build()
    }

    #[cfg(debug_assertions)]
    fn install_debug_actions(&self) {
        let action = gio::SimpleAction::new("debug-random-splats", None);
        action.connect_activate(clone!(
            #[weak(rename_to = win)]
            self,
            move |_, _| {
                win.debug_random_splats();
            }
        ));
        self.add_action(&action);

        let action = gio::SimpleAction::new("debug-open-ply", None);
        action.connect_activate(clone!(
            #[weak(rename_to = win)]
            self,
            move |_, _| {
                win.debug_open_ply();
            }
        ));
        self.add_action(&action);
    }

    #[cfg(debug_assertions)]
    fn debug_random_splats(&self) {
        use brush_render::gaussian_splats::SplatRenderMode;
        use brush_train::{RandomSplatsConfig, create_random_splats};

        let viewport = self.viewport();
        let Some(device) = viewport.burn_device() else {
            self.show_toast("Viewer is still starting up — try again in a moment");
            return;
        };
        let cameras = vec![og_viewer::CameraRig::default().to_camera(16.0 / 9.0)];
        let splats = create_random_splats(
            &RandomSplatsConfig::new(),
            &cameras,
            Some(4.0),
            &mut rand::rng(),
            SplatRenderMode::Default,
            &device.into(),
        );
        viewport.set_debug_splats(splats);
    }

    #[cfg(debug_assertions)]
    fn debug_open_ply(&self) {
        use brush_render::gaussian_splats::SplatRenderMode;

        let Some(device) = self.viewport().burn_device() else {
            self.show_toast("Viewer is still starting up — try again in a moment");
            return;
        };

        let filter = gtk::FileFilter::new();
        filter.set_name(Some("PLY splats"));
        filter.add_suffix("ply");
        let filters = gio::ListStore::new::<gtk::FileFilter>();
        filters.append(&filter);
        let dialog = gtk::FileDialog::builder()
            .title("Open PLY")
            .filters(&filters)
            .default_filter(&filter)
            .build();

        let win = self.clone();
        glib::spawn_future_local(async move {
            let Ok(file) = dialog.open_future(Some(&win)).await else {
                return;
            };
            let Some(path) = file.path() else { return };

            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            crate::runtime().spawn(async move {
                let result: anyhow::Result<brush_serde::SplatData> = async {
                    let file = tokio::fs::File::open(&path).await?;
                    let message = brush_serde::load_splat_from_ply(file, None).await?;
                    Ok(message.data)
                }
                .await;
                let _ = tx.send(result);
            });
            let Some(result) = rx.recv().await else {
                return;
            };
            match result {
                Ok(data) => {
                    let splats = data.into_splats(&device.into(), SplatRenderMode::Default);
                    win.viewport().set_debug_splats(splats);
                }
                Err(e) => {
                    tracing::error!("debug PLY load failed: {e:#}");
                    win.show_toast(&format!("Could not load PLY: {e:#}"));
                }
            }
        });
    }
}

fn stage_index(stage: Stage) -> usize {
    Stage::all()
        .iter()
        .position(|s| *s == stage)
        .expect("stage is always in Stage::all()")
}
