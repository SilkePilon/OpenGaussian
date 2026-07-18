//! Welcome view: new/open project buttons plus a recent-projects list.

use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::project::Project;
use std::path::{Path, PathBuf};

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Welcome;

    #[glib::object_subclass]
    impl ObjectSubclass for Welcome {
        const NAME: &'static str = "OgWelcome";
        type Type = super::Welcome;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for Welcome {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();

            let new_btn = gtk::Button::new();
            new_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("folder-new-symbolic")
                    .label("New Project…")
                    .build(),
            ));
            new_btn.add_css_class("suggested-action");
            new_btn.add_css_class("pill");
            new_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.new_project_flow()
            ));

            let open_btn = gtk::Button::new();
            open_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("folder-open-symbolic")
                    .label("Open Project…")
                    .build(),
            ));
            open_btn.add_css_class("pill");
            open_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.open_project_flow()
            ));

            let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            buttons.set_halign(gtk::Align::Center);
            buttons.append(&new_btn);
            buttons.append(&open_btn);

            let vbox = gtk::Box::new(gtk::Orientation::Vertical, 24);
            vbox.set_halign(gtk::Align::Center);
            vbox.append(&buttons);

            let recents = crate::recents::load();
            if !recents.is_empty() {
                let list = gtk::ListBox::new();
                list.add_css_class("boxed-list");
                list.set_selection_mode(gtk::SelectionMode::None);
                list.set_size_request(400, -1);
                for entry in recents {
                    let row = adw::ActionRow::builder()
                        .title(&entry.name)
                        .subtitle(entry.path.display().to_string())
                        .activatable(true)
                        .build();
                    row.add_prefix(&gtk::Image::from_icon_name("folder-symbolic"));
                    row.add_suffix(&gtk::Image::from_icon_name("go-next-symbolic"));
                    row.connect_activated(clone!(
                        #[weak]
                        obj,
                        move |_| obj.open_project_at(&entry.path)
                    ));
                    list.append(&row);
                }
                let label = gtk::Label::new(Some("Recent Projects"));
                label.add_css_class("heading");
                label.set_halign(gtk::Align::Start);
                vbox.append(&label);
                vbox.append(&list);
            }

            let status = adw::StatusPage::builder()
                .title("OpenGaussian")
                .description("Turn photos and video into Gaussian splats")
                .icon_name("image-x-generic-symbolic")
                .child(&vbox)
                .build();

            let toolbar = adw::ToolbarView::new();
            toolbar.add_top_bar(&adw::HeaderBar::new());
            toolbar.set_content(Some(&status));
            obj.set_child(Some(&toolbar));
        }
    }

    impl WidgetImpl for Welcome {}
    impl BinImpl for Welcome {}
}

glib::wrapper! {
    pub struct Welcome(ObjectSubclass<imp::Welcome>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for Welcome {
    fn default() -> Self {
        glib::Object::new()
    }
}

impl Welcome {
    pub fn new() -> Self {
        Self::default()
    }

    /// The ancestor [`crate::window::Window`], once this widget is rooted.
    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

    /// New Project: pick a folder, confirm a name, create the project there.
    fn new_project_flow(&self) {
        let Some(win) = self.window() else { return };
        let dialog = gtk::FileDialog::builder()
            .title("Choose a Folder for the New Project")
            .build();
        dialog.select_folder(
            Some(&win),
            gio::Cancellable::NONE,
            clone!(
                #[weak]
                win,
                move |result| {
                    // Err covers both dismissal and real failures; either way
                    // there is nothing to create.
                    let Ok(folder) = result else { return };
                    let Some(path) = folder.path() else { return };
                    ask_project_name(&win, path);
                }
            ),
        );
    }

    /// Open Project: pick a folder, open it, toast on failure.
    fn open_project_flow(&self) {
        let Some(win) = self.window() else { return };
        let dialog = gtk::FileDialog::builder()
            .title("Open a Project Folder")
            .build();
        dialog.select_folder(
            Some(&win),
            gio::Cancellable::NONE,
            clone!(
                #[weak]
                win,
                move |result| {
                    let Ok(folder) = result else { return };
                    let Some(path) = folder.path() else { return };
                    open_into_window(&win, &path);
                }
            ),
        );
    }

    fn open_project_at(&self, path: &Path) {
        let Some(win) = self.window() else { return };
        open_into_window(&win, path);
    }
}

fn open_into_window(win: &crate::window::Window, path: &Path) {
    match Project::open(path) {
        Ok(project) => win.set_project(project),
        Err(e) => win.show_error_toast(&format!("Could not open project: {e}")),
    }
}

/// Name-entry dialog for a new project; defaults to the folder's basename.
/// The project is created in the chosen folder directly, not a subdirectory.
fn ask_project_name(win: &crate::window::Window, folder: PathBuf) {
    let default_name = folder
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Untitled".to_owned());

    let entry = gtk::Entry::builder()
        .text(&default_name)
        .activates_default(true)
        .placeholder_text("Project name")
        .build();

    let alert = adw::AlertDialog::builder()
        .heading("New Project")
        .body(format!(
            "The project will be created in {}",
            folder.display()
        ))
        .extra_child(&entry)
        .close_response("cancel")
        .default_response("create")
        .build();
    alert.add_responses(&[("cancel", "Cancel"), ("create", "Create")]);
    alert.set_response_appearance("create", adw::ResponseAppearance::Suggested);

    alert.connect_response(
        Some("create"),
        clone!(
            #[weak]
            win,
            move |_, _| {
                let name = entry.text().trim().to_owned();
                let name = if name.is_empty() {
                    default_name.clone()
                } else {
                    name
                };
                match Project::create(&folder, &name) {
                    Ok(project) => win.set_project(project),
                    Err(e) => win.show_error_toast(&format!("Could not create project: {e}")),
                }
            }
        ),
    );
    alert.present(Some(win));
}
