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
        pub project: RefCell<Option<Rc<RefCell<Project>>>>,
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

            // --- Content: placeholder status page per stage (Tasks 13-16) ---
            for stage in Stage::all() {
                let (icon, blurb) = match stage {
                    Stage::Import => (
                        "folder-pictures-symbolic",
                        "Add photos or a video to the project.",
                    ),
                    Stage::Poses => (
                        "camera-photo-symbolic",
                        "Recover camera poses from the imported images.",
                    ),
                    Stage::Train => (
                        "emblem-system-symbolic",
                        "Train the Gaussian splat on the posed images.",
                    ),
                    Stage::Export => (
                        "document-save-symbolic",
                        "Export the trained splat for use elsewhere.",
                    ),
                };
                let page = adw::StatusPage::builder()
                    .title(stage.to_string())
                    .description(blurb)
                    .icon_name(icon)
                    .build();
                self.content_stack
                    .add_named(&page, Some(&stage.to_string()));
            }

            let content_toolbar = adw::ToolbarView::new();
            content_toolbar.add_top_bar(&adw::HeaderBar::new());
            content_toolbar.set_content(Some(&self.content_stack));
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
        *self.imp().project.borrow_mut() = Some(Rc::new(RefCell::new(project)));
        self.refresh_stage_statuses();
        self.imp().main_stack.set_visible_child_name("pipeline");
        let list = &self.imp().stage_list;
        list.select_row(list.row_at_index(0).as_ref());
    }

    /// The current project, if one is loaded. Shared handle: stage panels
    /// mutate it and call [`Window::refresh_stage_statuses`] afterwards.
    #[allow(dead_code)] // consumed by the stage panels (Tasks 13-16)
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

    /// Show a transient error toast over whatever view is active.
    pub fn show_error_toast(&self, message: &str) {
        self.imp().toast_overlay.add_toast(adw::Toast::new(message));
    }
}

fn stage_index(stage: Stage) -> usize {
    Stage::all()
        .iter()
        .position(|s| *s == stage)
        .expect("stage is always in Stage::all()")
}
