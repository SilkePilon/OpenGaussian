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
    pub struct Welcome {
        /// "Recent Projects" heading + list; rebuilt on every map so the
        /// list stays current and rows can be removed/deleted in place.
        pub recents_heading: gtk::Label,
        pub recents_list: gtk::ListBox,
    }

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

            self.recents_heading.set_text("Recent Projects");
            self.recents_heading.add_css_class("heading");
            self.recents_heading.set_halign(gtk::Align::Start);
            self.recents_list.add_css_class("boxed-list");
            self.recents_list
                .set_selection_mode(gtk::SelectionMode::None);
            self.recents_list.set_size_request(400, -1);
            vbox.append(&self.recents_heading);
            vbox.append(&self.recents_list);

            // Rebuild whenever the welcome view is shown: picks up new
            // entries and reflects removals/deletions immediately.
            obj.connect_map(|obj| obj.rebuild_recents());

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

    /// Rebuild the recent-projects list from disk; hides the section when
    /// the list is empty.
    fn rebuild_recents(&self) {
        let imp = self.imp();
        imp.recents_list.remove_all();
        let recents = crate::recents::load();
        let visible = !recents.is_empty();
        imp.recents_heading.set_visible(visible);
        imp.recents_list.set_visible(visible);
        for entry in recents {
            let row = adw::ActionRow::builder()
                .title(&entry.name)
                .subtitle(entry.path.display().to_string())
                .activatable(true)
                .build();
            row.add_prefix(&gtk::Image::from_icon_name("folder-symbolic"));

            let delete_btn = gtk::Button::from_icon_name("user-trash-symbolic");
            delete_btn.add_css_class("flat");
            delete_btn.set_valign(gtk::Align::Center);
            delete_btn.set_tooltip_text(Some("Delete Project…"));
            let entry_for_delete = entry.clone();
            delete_btn.connect_clicked(clone!(
                #[weak(rename_to = welcome)]
                self,
                move |_| welcome.confirm_delete(entry_for_delete.clone())
            ));
            row.add_suffix(&delete_btn);
            row.add_suffix(&gtk::Image::from_icon_name("go-next-symbolic"));

            row.connect_activated(clone!(
                #[weak(rename_to = welcome)]
                self,
                move |_| welcome.open_project_at(&entry.path)
            ));
            imp.recents_list.append(&row);
        }
    }

    /// Ask what to do with a recent project: drop it from the list, or
    /// also delete its files from disk.
    fn confirm_delete(&self, entry: crate::recents::RecentEntry) {
        let Some(win) = self.window() else { return };
        let alert = adw::AlertDialog::builder()
            .heading(format!("Delete “{}”?", entry.name))
            .body(format!(
                "Deleting files permanently removes this project's images, \
                 poses, and checkpoints from disk. Other files in {} are \
                 kept. This cannot be undone.",
                entry.path.display()
            ))
            .close_response("cancel")
            .default_response("cancel")
            .build();
        alert.add_responses(&[
            ("cancel", "Cancel"),
            ("remove", "Remove from List"),
            ("delete", "Delete Files"),
        ]);
        alert.set_response_appearance("delete", adw::ResponseAppearance::Destructive);

        let welcome = self.clone();
        glib::spawn_future_local(async move {
            match alert.choose_future(Some(&win)).await.as_str() {
                "remove" => {
                    crate::recents::remove(&entry.path);
                    win.show_toast(&format!("Removed “{}” from the list", entry.name));
                    welcome.rebuild_recents();
                }
                "delete" => welcome.delete_project(entry),
                _ => {}
            }
        });
    }

    /// Delete the project's files on the blocking pool, then drop it from
    /// the recents list. On failure the entry stays so the user can retry.
    fn delete_project(&self, entry: crate::recents::RecentEntry) {
        let Some(win) = self.window() else { return };
        let path = entry.path.clone();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        crate::runtime().spawn_blocking(move || {
            let _ = tx.send(og_core::project::Project::delete_artifacts(&path));
        });
        let welcome = self.clone();
        glib::spawn_future_local(async move {
            let Some(result) = rx.recv().await else {
                return;
            };
            match result {
                Ok(()) => {
                    crate::recents::remove(&entry.path);
                    win.show_toast(&format!("Deleted “{}”", entry.name));
                }
                Err(e) => {
                    tracing::error!("project delete failed: {e}");
                    win.show_error_toast(&format!("Could not delete project: {e}"));
                }
            }
            welcome.rebuild_recents();
        });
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
