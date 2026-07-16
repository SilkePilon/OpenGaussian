//! Main window: welcome view that swaps to an `adw::NavigationSplitView`
//! pipeline view with a stage sidebar once a project is set.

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

type StageCallback = Box<dyn Fn(Stage)>;

/// Widgets making up one sidebar stage row.
pub struct StageRow {
    pub row: gtk::ListBoxRow,
    /// Two named children: "icon" (the [`gtk::Image`]) and "spinner".
    pub icon_stack: gtk::Stack,
    pub icon: gtk::Image,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Window {
        pub toast_overlay: adw::ToastOverlay,
        /// Two named children: "welcome" and "pipeline".
        pub main_stack: gtk::Stack,
        pub split_view: adw::NavigationSplitView,
        pub stage_list: gtk::ListBox,
        pub stage_rows: RefCell<Vec<StageRow>>,
        /// One placeholder page per stage, named by `Stage`'s Display string.
        pub content_stack: gtk::Stack,
        /// The shared 3D viewport (one per process — it owns the Viewer).
        pub viewport: crate::viewport::Viewport,
        pub project: RefCell<Option<Rc<RefCell<Project>>>>,
        /// The live (or most recently finished) training session. `Rc` so
        /// stage panels can hold the slot without borrowing the imp struct.
        pub train_session: Rc<RefCell<Option<og_train::TrainSession>>>,
        pub stage_selected_cbs: RefCell<Vec<super::StageCallback>>,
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
            obj.set_default_size(1100, 720);

            // --- Sidebar: one row per pipeline stage ---
            self.stage_list.add_css_class("navigation-sidebar");
            let mut rows = Vec::new();
            for stage in Stage::all() {
                let icon = gtk::Image::from_icon_name("changes-prevent-symbolic");
                let spinner = adw::Spinner::new();
                let icon_stack = gtk::Stack::new();
                icon_stack.add_named(&icon, Some("icon"));
                icon_stack.add_named(&spinner, Some("spinner"));
                icon_stack.set_visible_child_name("icon");

                let hbox = gtk::Box::new(gtk::Orientation::Horizontal, 12);
                hbox.set_margin_top(10);
                hbox.set_margin_bottom(10);
                hbox.set_margin_start(6);
                hbox.set_margin_end(6);
                hbox.append(&icon_stack);
                hbox.append(&gtk::Label::new(Some(&stage.to_string())));

                let row = gtk::ListBoxRow::new();
                row.set_child(Some(&hbox));
                self.stage_list.append(&row);
                rows.push(StageRow {
                    row,
                    icon_stack,
                    icon,
                });
            }
            *self.stage_rows.borrow_mut() = rows;

            let sidebar_toolbar = adw::ToolbarView::new();
            sidebar_toolbar.add_top_bar(&adw::HeaderBar::new());
            sidebar_toolbar.set_content(Some(&self.stage_list));
            let sidebar_page = adw::NavigationPage::new(&sidebar_toolbar, "Pipeline");

            // --- Content: one real panel per pipeline stage ---
            let import_panel = crate::stages::import::ImportPanel::new();
            self.content_stack
                .add_named(&import_panel, Some(&Stage::Import.to_string()));
            let poses_panel = crate::stages::poses::PosesPanel::new();
            self.content_stack
                .add_named(&poses_panel, Some(&Stage::Poses.to_string()));
            let train_panel = crate::stages::train::TrainPanel::new();
            self.content_stack
                .add_named(&train_panel, Some(&Stage::Train.to_string()));
            let export_panel = crate::stages::export::ExportPanel::new();
            self.content_stack
                .add_named(&export_panel, Some(&Stage::Export.to_string()));

            // Vertical split: shared 3D viewport on top, stage panel below.
            let paned = gtk::Paned::new(gtk::Orientation::Vertical);
            paned.set_start_child(Some(&self.viewport));
            paned.set_end_child(Some(&self.content_stack));
            paned.set_resize_start_child(true);
            paned.set_shrink_start_child(false);
            paned.set_resize_end_child(false);
            paned.set_position(400);

            // Constructing the Viewport spawned the Viewer warm-up (which
            // registers the shared burn device). If it fails, the viewport
            // shows its no-GPU page and we lock the Train stage.
            self.viewport.connect_gpu_available_notify(clone!(
                #[weak]
                obj,
                move |viewport| {
                    if viewport.gpu_available() {
                        return;
                    }
                    let rows = obj.imp().stage_rows.borrow();
                    if let Some(sr) = rows.get(stage_index(Stage::Train)) {
                        sr.row.set_sensitive(false);
                        sr.row
                            .set_tooltip_text(Some("Training requires a Vulkan-capable GPU"));
                    }
                }
            ));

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

            let content_header = adw::HeaderBar::new();
            #[cfg(debug_assertions)]
            {
                let menu = gio::Menu::new();
                menu.append(Some("Random splats"), Some("win.debug-random-splats"));
                menu.append(Some("Open PLY in viewport"), Some("win.debug-open-ply"));
                let debug_button = gtk::MenuButton::builder()
                    .icon_name("applications-science-symbolic")
                    .tooltip_text("Debug")
                    .menu_model(&menu)
                    .build();
                content_header.pack_end(&debug_button);
                obj.install_debug_actions();
            }

            let content_toolbar = adw::ToolbarView::new();
            content_toolbar.add_top_bar(&content_header);
            content_toolbar.set_content(Some(&paned));
            let content_page = adw::NavigationPage::new(&content_toolbar, "Stage");

            self.split_view.set_sidebar(Some(&sidebar_page));
            self.split_view.set_content(Some(&content_page));

            self.stage_list.connect_row_selected(clone!(
                #[weak]
                obj,
                move |_, row| {
                    let Some(row) = row else { return };
                    let stage = Stage::all()[row.index() as usize];
                    let imp = obj.imp();
                    imp.content_stack.set_visible_child_name(&stage.to_string());
                    content_page.set_title(&stage.to_string());
                    for cb in imp.stage_selected_cbs.borrow().iter() {
                        cb(stage);
                    }
                }
            ));

            // --- Welcome / pipeline stack behind a toast overlay ---
            let welcome = crate::welcome::Welcome::new();
            self.main_stack.add_named(&welcome, Some("welcome"));
            self.main_stack
                .add_named(&self.split_view, Some("pipeline"));
            self.main_stack.set_visible_child_name("welcome");

            self.toast_overlay.set_child(Some(&self.main_stack));
            obj.set_content(Some(&self.toast_overlay));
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

    /// Swap the welcome view for the pipeline view, remember the project as a
    /// recent, and refresh the sidebar stage statuses.
    pub fn set_project(&self, project: Project) {
        crate::recents::add(crate::recents::RecentEntry {
            name: project.meta.name.clone(),
            path: project.dir.clone(),
        });
        self.set_title(Some(&format!("{} — OpenGaussian", project.meta.name)));
        // Drop any previous project's training session (aborting its driver).
        self.imp().train_session.borrow_mut().take();
        *self.imp().project.borrow_mut() = Some(Rc::new(RefCell::new(project)));
        self.refresh_stage_statuses();
        // Drop any previous project's scene, then show this one's sparse
        // model right away if pose recovery already ran.
        self.viewport().clear();
        self.refresh_scene_overlay();
        self.imp().main_stack.set_visible_child_name("pipeline");
        let list = &self.imp().stage_list;
        list.select_row(list.row_at_index(0).as_ref());
    }

    /// The current project, if one is loaded. Shared handle: stage panels
    /// mutate it and call [`Window::refresh_stage_statuses`] afterwards.
    pub fn project(&self) -> Option<Rc<RefCell<Project>>> {
        self.imp().project.borrow().clone()
    }

    /// Re-derive every sidebar status icon from the project state.
    pub fn refresh_stage_statuses(&self) {
        let Some(project) = self.imp().project.borrow().clone() else {
            return;
        };
        let pipeline = Pipeline::from_project(&project.borrow());
        for stage in Stage::all() {
            self.set_stage_status(stage, &pipeline.status(stage));
        }
    }

    /// Set one sidebar row's status icon directly — used for transient
    /// `Running`/`Failed` states that are not derived from saved project state.
    pub fn set_stage_status(&self, stage: Stage, status: &StageStatus) {
        let rows = self.imp().stage_rows.borrow();
        let Some(sr) = rows
            .iter()
            .find(|sr| sr.row.index() as usize == stage_index(stage))
        else {
            return;
        };
        if matches!(status, StageStatus::Running) {
            sr.icon_stack.set_visible_child_name("spinner");
            sr.row.set_tooltip_text(None);
            return;
        }
        let (icon, css, tooltip) = match status {
            StageStatus::Blocked => (
                "changes-prevent-symbolic",
                "dim-label",
                Some("Blocked — complete the previous stage first"),
            ),
            StageStatus::Ready => ("media-record-symbolic", "accent", None),
            StageStatus::Done => ("object-select-symbolic", "success", None),
            StageStatus::Failed(msg) => ("dialog-warning-symbolic", "error", Some(msg.as_str())),
            StageStatus::Running => unreachable!(),
        };
        sr.icon.set_icon_name(Some(icon));
        sr.icon.set_css_classes(&[css]);
        sr.icon_stack.set_visible_child_name("icon");
        sr.row.set_tooltip_text(tooltip);
    }

    /// Register a callback fired whenever the user selects a stage row.
    /// Stage panels (Tasks 13-16) use this to swap in their content.
    #[allow(dead_code)] // consumed by the stage panels (Tasks 13-16)
    pub fn connect_stage_selected<F: Fn(Stage) + 'static>(&self, f: F) {
        self.imp().stage_selected_cbs.borrow_mut().push(Box::new(f));
    }

    /// The shared 3D viewport shown above every stage panel.
    pub fn viewport(&self) -> crate::viewport::Viewport {
        self.imp().viewport.clone()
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
    /// project's saved SfM output, clearing it first. `og_viewer::load_sparse`
    /// reads and parses model files, so it runs on the blocking pool; the
    /// geometry is applied back on the main context, guarded against the
    /// project having changed while the load was in flight.
    pub fn refresh_scene_overlay(&self) {
        let viewport = self.viewport();
        viewport.set_scene_overlay(Vec::new(), Vec::new());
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
                Ok((points, frusta)) => win.viewport().set_scene_overlay(points, frusta),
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
