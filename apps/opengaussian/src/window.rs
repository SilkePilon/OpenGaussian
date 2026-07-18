//! Main window: welcome view that swaps to an `adw::NavigationView` wizard
//! (one page per pipeline stage) once a project is set. The shared 3D
//! viewport lives in a pop-out viewer window, not in the main window.

use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Pipeline, Stage, StageStatus};
use og_core::project::Project;
use std::cell::RefCell;
use std::rc::Rc;

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Window {
        pub toast_overlay: adw::ToastOverlay,
        /// Two named children: "welcome" and "wizard".
        pub main_stack: gtk::Stack,
        pub nav_view: adw::NavigationView,
        /// One page per stage, in `Stage::all()` order.
        pub stage_pages: RefCell<Vec<adw::NavigationPage>>,
        /// "Continue to …" button per stage page; `None` for the last stage.
        pub next_btns: RefCell<Vec<Option<gtk::Button>>>,
        /// Step indicator per stage page (each page shows all four pills).
        pub step_indicators: RefCell<Vec<crate::step_indicator::StepIndicator>>,
        /// Debug-only typed handle for the OPENGAUSSIAN_AUTORUN repro hook.
        #[cfg(debug_assertions)]
        pub train_panel: RefCell<Option<crate::stages::train::TrainPanel>>,
        /// The shared 3D viewport (one per process — it owns the Viewer).
        /// Constructed eagerly (warm-up registers the burn device) but only
        /// parented while the pop-out viewer window is open (Task 3).
        pub viewport: crate::viewport::Viewport,
        /// Singleton pop-out viewer window while open (see viewer_window.rs).
        pub viewer_window: RefCell<Option<adw::Window>>,
        pub project: RefCell<Option<Rc<RefCell<Project>>>>,
        /// The live (or most recently finished) training session. `Rc` so
        /// stage panels can hold the slot without borrowing the imp struct.
        pub train_session: Rc<RefCell<Option<og_train::TrainSession>>>,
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

            // --- One wizard page per pipeline stage ---
            let train_panel = crate::stages::train::TrainPanel::new();
            #[cfg(debug_assertions)]
            {
                *self.train_panel.borrow_mut() = Some(train_panel.clone());
            }
            let panels: [gtk::Widget; 4] = [
                crate::stages::import::ImportPanel::new().upcast(),
                crate::stages::poses::PosesPanel::new().upcast(),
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
                // End-area order, left to right: 3D view, Next, debug menu
                // (pack_end packs toward the right edge, so pack in reverse).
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

                // One shared 3D-view opener per page, icon-only (the pop-out
                // follows the current step; nothing loaded shows an empty
                // scene).
                let view_btn = gtk::Button::from_icon_name("view-reveal-symbolic");
                view_btn.set_tooltip_text(Some("Open 3D View"));
                view_btn.set_action_name(Some("win.open-3d-view"));
                header.pack_end(&view_btn);

                let toolbar = adw::ToolbarView::new();
                toolbar.add_top_bar(&header);
                // Step pills under the header: position + completion at a
                // glance (replaces the "Step N of M" subtitle).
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
            self.nav_view.add(&pages[0]); // Import is the root page.
            *self.stage_pages.borrow_mut() = pages;
            *self.next_btns.borrow_mut() = next_btns;
            *self.step_indicators.borrow_mut() = indicators;

            // Surface which adapter won (hybrid laptops: dedicated GPU must
            // beat the iGPU — og-viewer ranks DiscreteGpu first) as the
            // viewport tooltip and a one-time toast.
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

            // --- Welcome / wizard stack behind a toast overlay ---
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

            // Scripted repro (debug builds): OPENGAUSSIAN_AUTORUN=<project>
            // opens the project, the 3D view, and starts training — the
            // exact sequence of the reported viewer+training freeze.
            #[cfg(debug_assertions)]
            if let Ok(dir) = std::env::var("OPENGAUSSIAN_AUTORUN") {
                // Main-loop heartbeat: if these lines stop while training
                // events continue, the GTK main thread is blocked.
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
                        }
                    ),
                );
            }
        }
    }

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

    /// Swap the welcome view for the wizard, remember the project as a
    /// recent, and resume at the first unfinished stage (the back stack is
    /// built to match pipeline order, so Back walks earlier stages).
    pub fn set_project(&self, project: Project) {
        crate::recents::add(crate::recents::RecentEntry {
            name: project.meta.name.clone(),
            path: project.dir.clone(),
        });
        self.set_title(Some(&format!("{} — OpenGaussian", project.meta.name)));
        // Drop any previous project's training session (aborting its driver).
        self.imp().train_session.borrow_mut().take();
        let resume_at = Pipeline::from_project(&project).first_pending();
        *self.imp().project.borrow_mut() = Some(Rc::new(RefCell::new(project)));
        self.refresh_stage_statuses();
        // Drop any previous project's scene; the pop-out (if open) reloads
        // the sparse overlay lazily.
        self.viewport().clear();
        self.refresh_scene_overlay();
        self.imp().main_stack.set_visible_child_name("wizard");
        self.push_through(resume_at);
    }

    /// Reset the navigation stack to Import..=`stage`, without animation.
    fn push_through(&self, stage: Stage) {
        let pages = self.imp().stage_pages.borrow();
        let stack: Vec<adw::NavigationPage> = pages[..=stage_index(stage)].to_vec();
        self.imp().nav_view.replace(&stack);
    }

    /// The current project, if one is loaded. Shared handle: stage panels
    /// mutate it and call [`Window::refresh_stage_statuses`] afterwards.
    pub fn project(&self) -> Option<Rc<RefCell<Project>>> {
        self.imp().project.borrow().clone()
    }

    /// Re-derive every stage's wizard-page status from the project state.
    pub fn refresh_stage_statuses(&self) {
        let Some(project) = self.imp().project.borrow().clone() else {
            return;
        };
        let pipeline = Pipeline::from_project(&project.borrow());
        for stage in Stage::all() {
            self.set_stage_status(stage, &pipeline.status(stage));
        }
    }

    /// Reflect one stage's status on its wizard page: the "Continue to …"
    /// button is only sensitive once the stage is Done, and every page's
    /// step indicator marks the stage's pill done or not.
    pub fn set_stage_status(&self, stage: Stage, status: &StageStatus) {
        let done = matches!(status, StageStatus::Done);
        for indicator in self.imp().step_indicators.borrow().iter() {
            indicator.set_done(stage, done);
        }
        let btns = self.imp().next_btns.borrow();
        let Some(Some(btn)) = btns.get(stage_index(stage)) else {
            return; // Last stage has no Next button.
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

    /// The shared 3D viewport (one per process — it owns the Viewer). Shown
    /// in the pop-out viewer window, not the main window.
    pub fn viewport(&self) -> crate::viewport::Viewport {
        self.imp().viewport.clone()
    }

    /// Slot holding the pop-out viewer window while it is open. `Rc`-free:
    /// the slot lives on the window imp; viewer_window.rs manages it.
    pub fn viewer_window_slot(&self) -> &RefCell<Option<adw::Window>> {
        &self.imp().viewer_window
    }

    /// Whether the pop-out 3D view is currently open.
    pub fn viewer_window_open(&self) -> bool {
        self.imp().viewer_window.borrow().is_some()
    }

    /// Slot holding the live (or most recently finished) training session.
    /// The Train panel stores each session here so it outlives the run — the
    /// Export stage (Task 16) reads the trained splats from it after Done or
    /// stop. Replacing the contents drops the previous session, aborting its
    /// driver task.
    pub fn train_session(&self) -> Rc<RefCell<Option<og_train::TrainSession>>> {
        self.imp().train_session.clone()
    }

    /// Rebuild the viewport's sparse-cloud + camera-frusta overlay from the
    /// project's saved SfM output, clearing it first. Lazy: the load is
    /// skipped entirely while the pop-out viewer window is closed —
    /// `viewer_window::present` re-calls this on open. `og_viewer::load_sparse`
    /// reads and parses model files, so it runs on the blocking pool; the
    /// geometry is applied back on the main context, guarded against the
    /// project having changed while the load was in flight.
    pub fn refresh_scene_overlay(&self) {
        let viewport = self.viewport();
        viewport.set_scene_overlay(Vec::new(), Vec::new());
        // Lazy: parsing the sparse model is pointless while the pop-out is
        // closed; viewer_window::present re-calls this on open.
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
                return; // A different project was opened mid-load.
            }
            match result {
                Ok(scene) => {
                    win.viewport()
                        .frame_scene(scene.up, scene.center, scene.extent);
                    win.viewport().set_scene_overlay(scene.points, scene.frusta);
                }
                Err(e) => {
                    tracing::warn!("sparse overlay load failed: {e:#}");
                    win.show_error_toast("Could not load the sparse model for display");
                }
            }
        });
    }

    /// Show a transient toast over whatever view is active.
    pub fn show_toast(&self, message: &str) {
        self.imp().toast_overlay.add_toast(adw::Toast::new(message));
    }

    /// Show a pre-built toast (e.g. one carrying an action button) over
    /// whatever view is active.
    pub fn add_toast(&self, toast: adw::Toast) {
        self.imp().toast_overlay.add_toast(toast);
    }

    /// Show a transient error toast over whatever view is active.
    pub fn show_error_toast(&self, message: &str) {
        self.show_toast(message);
    }

    /// A fresh debug menu button (one per page header — a widget can only
    /// have one parent). All buttons share the same window actions.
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

    /// Debug-build-only actions: "Random splats" fills the viewport with a
    /// random splat cloud, exercising the whole render path interactively;
    /// "Open PLY in viewport" loads an exported PLY back for verification.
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

    /// Generate random splats on the viewer's burn device and display them.
    #[cfg(debug_assertions)]
    fn debug_random_splats(&self) {
        use brush_render::gaussian_splats::SplatRenderMode;
        use brush_train::{RandomSplatsConfig, create_random_splats};

        let viewport = self.viewport();
        // The burn device only exists once `Viewer::new()` has completed;
        // splats must live on it to render (and it must never be re-inited).
        let Some(device) = viewport.burn_device() else {
            self.show_error_toast("Viewer is still starting up — try again in a moment");
            return;
        };
        // Sample points in the frustum of a camera matching the default rig.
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

    /// Pick a PLY file, parse it off the main thread, and display the splats
    /// in the viewport — the round-trip check for exported files.
    #[cfg(debug_assertions)]
    fn debug_open_ply(&self) {
        use brush_render::gaussian_splats::SplatRenderMode;

        // Splats must live on the viewer's burn device to render.
        let Some(device) = self.viewport().burn_device() else {
            self.show_error_toast("Viewer is still starting up — try again in a moment");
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
            // Err covers dismissal as well as real failures; nothing to do.
            let Ok(file) = dialog.open_future(Some(&win)).await else {
                return;
            };
            let Some(path) = file.path() else { return };

            // Parse on tokio (the loader wants an AsyncRead); only the CPU
            // buffers come back — tensors are created on the main context,
            // mirroring the random-splats action.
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
                    win.show_error_toast(&format!("Could not load PLY: {e:#}"));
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
