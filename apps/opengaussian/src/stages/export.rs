//! Export stage panel: save the trained splats as PLY (universal) or SPZ
//! (compact), with a destination picker, a success toast that can open the
//! containing folder, and a transient success page that closes out the
//! wizard ("Open Folder" / "Export Again").
//!
//! Two export sources exist. With a live [`og_train::TrainSession`] on the
//! window (training just ran), the latest splat snapshot is read from the
//! session's [`og_train::SplatView`] — a `Send` clone, so the GPU readback /
//! serialization runs on [`crate::runtime`] without borrowing the session
//! across an await. Without a session in memory (the app was restarted after
//! training), PLY export copies the newest brush checkpoint from the
//! project's `checkpoints/` directory (`checkpoint_{iter}.ply`, newest by
//! iteration number); SPZ needs splats on the GPU, so it is only offered
//! while a session is alive.

use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_io::spz::write_spz;
use og_train::SplatView;
use std::cell::{Cell, RefCell};
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Export file formats, in the order they appear in the format combo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Ply,
    Spz,
}

impl Format {
    fn extension(self) -> &'static str {
        match self {
            Format::Ply => "ply",
            Format::Spz => "spz",
        }
    }
}

/// Combo entries when a live session exists (both formats)...
const FORMATS_LIVE: [&str; 2] = ["PLY — universal", "SPZ — compact"];
/// ...and when only a checkpoint file is available (PLY copy only).
const FORMATS_CHECKPOINT: [&str; 1] = ["PLY — universal"];

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct ExportPanel {
        /// Named children: "locked" (train first), "ready", and "done"
        /// (transient success page after an export).
        pub state_stack: gtk::Stack,
        /// Success page shown after an export; description carries the path.
        pub done_page: adw::StatusPage,
        /// Destination of the last successful export, for "Open Folder".
        pub last_export_path: RefCell<Option<PathBuf>>,
        pub format_row: adw::ComboRow,
        /// Where the splats will come from (live session / checkpoint file).
        pub source_row: adw::ActionRow,
        pub export_btn: gtk::Button,
        pub btn_spinner: adw::Spinner,
        pub btn_label: gtk::Label,
        pub exporting: Cell<bool>,
        /// Whether the format combo currently offers SPZ (live session only).
        pub spz_offered: Cell<bool>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for ExportPanel {
        const NAME: &'static str = "OgExportPanel";
        type Type = super::ExportPanel;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for ExportPanel {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();

            // --- "locked": Export needs a trained splat first ---
            let locked_page = adw::StatusPage::builder()
                .icon_name("changes-prevent-symbolic")
                .title("Train First")
                .description("Run the Train stage — the trained splats are what gets exported.")
                .build();

            // --- "ready": format + source rows, Export button ---
            self.format_row.set_title("Format");
            self.format_row
                .set_model(Some(&gtk::StringList::new(&FORMATS_LIVE)));

            self.source_row.set_title("Source");
            self.source_row.add_css_class("property");

            let group = adw::PreferencesGroup::new();
            group.set_title("Export Splats");
            group.add(&self.format_row);
            group.add(&self.source_row);

            self.btn_spinner.set_visible(false);
            self.btn_label.set_text("Export…");
            let btn_box = gtk::Box::new(gtk::Orientation::Horizontal, 8);
            btn_box.set_halign(gtk::Align::Center);
            btn_box.append(&gtk::Image::from_icon_name("document-save-symbolic"));
            btn_box.append(&self.btn_spinner);
            btn_box.append(&self.btn_label);
            self.export_btn.set_child(Some(&btn_box));
            self.export_btn.add_css_class("suggested-action");
            self.export_btn.add_css_class("pill");
            self.export_btn.set_halign(gtk::Align::Center);

            let ready_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            ready_box.append(&group);
            ready_box.append(&self.export_btn);
            let ready_clamp = adw::Clamp::builder()
                .maximum_size(480)
                .child(&ready_box)
                .build();
            let ready_scrolled = gtk::ScrolledWindow::builder()
                .child(&ready_clamp)
                .hscrollbar_policy(gtk::PolicyType::Never)
                .build();

            // --- "done": transient success page after an export ---
            self.done_page.set_icon_name(Some("object-select-symbolic"));
            self.done_page.set_title("Export Complete");
            let open_btn = gtk::Button::new();
            open_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("folder-open-symbolic")
                    .label("Open Folder")
                    .build(),
            ));
            open_btn.add_css_class("suggested-action");
            open_btn.add_css_class("pill");
            open_btn.set_halign(gtk::Align::Center);
            let again_btn = gtk::Button::new();
            again_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("view-refresh-symbolic")
                    .label("Export Again")
                    .build(),
            ));
            again_btn.add_css_class("pill");
            again_btn.set_halign(gtk::Align::Center);
            let done_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            done_box.append(&open_btn);
            done_box.append(&again_btn);
            self.done_page.set_child(Some(&done_box));

            self.state_stack
                .set_transition_type(gtk::StackTransitionType::Crossfade);
            self.state_stack.set_transition_duration(200);
            self.state_stack.add_named(&locked_page, Some("locked"));
            self.state_stack.add_named(&ready_scrolled, Some("ready"));
            self.state_stack.add_named(&self.done_page, Some("done"));
            self.state_stack.set_vexpand(true);

            let vbox = gtk::Box::new(gtk::Orientation::Vertical, 12);
            vbox.set_margin_top(12);
            vbox.set_margin_bottom(12);
            vbox.set_margin_start(12);
            vbox.set_margin_end(12);
            vbox.append(&self.state_stack);
            obj.set_child(Some(&vbox));

            // --- Interactions ---
            self.export_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.export_flow()
            ));

            // Back to the ready state (re-derived, like showing the panel).
            again_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_state()
            ));

            // Same mechanism as the success toast's "Open Folder" action.
            open_btn.connect_clicked(clone!(
                #[weak(rename_to = panel)]
                obj,
                move |_| {
                    let Some(path) = panel.imp().last_export_path.borrow().clone() else {
                        return;
                    };
                    let launcher = gtk::FileLauncher::new(Some(&gio::File::for_path(&path)));
                    launcher.open_containing_folder(
                        panel.window().as_ref(),
                        None::<&gio::Cancellable>,
                        |res| {
                            if let Err(e) = res {
                                tracing::warn!("open containing folder failed: {e}");
                            }
                        },
                    );
                }
            ));

            // Refresh whenever the panel becomes visible (stage selected /
            // project opened): session may have come or gone.
            obj.connect_map(|obj| obj.refresh_state());
        }
    }

    impl WidgetImpl for ExportPanel {}
    impl BinImpl for ExportPanel {}
}

glib::wrapper! {
    pub struct ExportPanel(ObjectSubclass<imp::ExportPanel>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for ExportPanel {
    fn default() -> Self {
        glib::Object::new()
    }
}

impl ExportPanel {
    pub fn new() -> Self {
        Self::default()
    }

    /// The ancestor [`crate::window::Window`], once this widget is rooted.
    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

    /// Re-derive the panel state: locked until something exportable exists
    /// (a live session or a saved checkpoint); SPZ only with a live session.
    /// No-op mid-export so the running UI is not torn down.
    fn refresh_state(&self) {
        let imp = self.imp();
        if imp.exporting.get() {
            return;
        }
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };

        let session_alive = win.train_session().borrow().is_some();
        let (trained, last_iter) = {
            let p = project.borrow();
            (
                p.meta.train.last_checkpoint.is_some(),
                p.meta.train.last_iter,
            )
        };
        if !session_alive && !trained {
            imp.state_stack.set_visible_child_name("locked");
            return;
        }

        // Only rebuild the combo model when the offering actually changes,
        // so re-showing the panel keeps the user's format selection.
        if imp.spz_offered.get() != session_alive || imp.format_row.model().is_none() {
            let entries: &[&str] = if session_alive {
                &FORMATS_LIVE
            } else {
                &FORMATS_CHECKPOINT
            };
            imp.format_row
                .set_model(Some(&gtk::StringList::new(entries)));
            imp.format_row.set_selected(0);
            imp.spz_offered.set(session_alive);
        }
        if session_alive {
            imp.format_row.set_tooltip_text(None);
            imp.source_row
                .set_subtitle(&format!("Live training session (iteration {last_iter})"));
        } else {
            imp.format_row
                .set_tooltip_text(Some("SPZ export needs an in-session training run"));
            imp.source_row
                .set_subtitle("Newest saved checkpoint (the app was restarted since training)");
        }
        imp.state_stack.set_visible_child_name("ready");
    }

    /// The format currently selected in the combo.
    fn selected_format(&self) -> Format {
        match self.imp().format_row.selected() {
            1 if self.imp().spz_offered.get() => Format::Spz,
            _ => Format::Ply,
        }
    }

    /// "Export…": pick a destination (the save dialog confirms overwrites
    /// natively), then run the export off the main thread.
    fn export_flow(&self) {
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        if self.imp().exporting.get() {
            return;
        }
        let format = self.selected_format();
        let suggested = suggested_file_name(&project.borrow().meta.name, format.extension());

        let filter = gtk::FileFilter::new();
        filter.set_name(Some(match format {
            Format::Ply => "PLY splats",
            Format::Spz => "SPZ splats",
        }));
        filter.add_suffix(format.extension());
        let filters = gio::ListStore::new::<gtk::FileFilter>();
        filters.append(&filter);
        let dialog = gtk::FileDialog::builder()
            .title("Export Splats")
            .initial_name(&suggested)
            .filters(&filters)
            .default_filter(&filter)
            .build();

        let panel = self.clone();
        glib::spawn_future_local(async move {
            // Err covers dismissal as well as real failures; nothing to do.
            let Ok(file) = dialog.save_future(Some(&win)).await else {
                return;
            };
            let Some(path) = file.path() else { return };
            panel.begin_export(format, path);
        });
    }

    /// Run the export on [`crate::runtime`] and report the result back on
    /// the main context. The splat view (when a session is alive) is cloned
    /// out under a short borrow — never held across an await.
    fn begin_export(&self, format: Format, path: PathBuf) {
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        let checkpoints_dir = project.borrow().checkpoints_dir();
        let view: Option<SplatView> = win
            .train_session()
            .borrow()
            .as_ref()
            .map(og_train::TrainSession::splats);

        let imp = self.imp();
        imp.exporting.set(true);
        imp.export_btn.set_sensitive(false);
        imp.format_row.set_sensitive(false);
        imp.btn_spinner.set_visible(true);
        imp.btn_label.set_text("Exporting…");

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<anyhow::Result<()>>();
        let job_path = path.clone();
        crate::runtime().spawn(async move {
            let _ = tx.send(run_export(format, view, checkpoints_dir, job_path).await);
        });

        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            let Some(result) = rx.recv().await else {
                return;
            };
            let Some(panel) = weak.upgrade() else { return };
            panel.finish_export(result, &path);
        });
    }

    /// Back on the main context: restore the idle UI and toast the outcome
    /// (success toasts carry an "Open Folder" action on the exported file).
    fn finish_export(&self, result: anyhow::Result<()>, path: &Path) {
        let imp = self.imp();
        imp.exporting.set(false);
        imp.export_btn.set_sensitive(true);
        imp.format_row.set_sensitive(true);
        imp.btn_spinner.set_visible(false);
        imp.btn_label.set_text("Export…");
        let Some(win) = self.window() else { return };

        let success = result.is_ok();
        match result {
            Ok(()) => {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let toast = adw::Toast::builder()
                    .title(format!("Exported {name}"))
                    .button_label("Open Folder")
                    .build();
                let file = gio::File::for_path(path);
                let win_for_launch = win.clone();
                toast.connect_button_clicked(move |_| {
                    let launcher = gtk::FileLauncher::new(Some(&file));
                    launcher.open_containing_folder(
                        Some(&win_for_launch),
                        None::<&gio::Cancellable>,
                        |res| {
                            if let Err(e) = res {
                                tracing::warn!("open containing folder failed: {e}");
                            }
                        },
                    );
                });
                win.add_toast(toast);
                imp.last_export_path
                    .borrow_mut()
                    .replace(path.to_path_buf());
                // StatusPage descriptions are Pango markup: escape the path.
                imp.done_page
                    .set_description(Some(&glib::markup_escape_text(&path.display().to_string())));
            }
            Err(e) => {
                tracing::error!("export failed: {e:#}");
                win.show_error_toast(&format!("Export failed: {e:#}"));
            }
        }
        // Re-derive the ready/locked UI (rows, combo) for a later "Export
        // Again", then land on the transient success page. Navigating away
        // and back re-runs refresh_state on map, resetting to ready/locked —
        // the success screen is deliberately not persisted.
        self.refresh_state();
        if success {
            imp.state_stack.set_visible_child_name("done");
        }
    }
}

/// The actual export work, run on the tokio runtime.
///
/// PLY prefers the live session snapshot and falls back to copying the
/// newest checkpoint file; SPZ requires the live snapshot (the UI only
/// offers it then, but the session may have published nothing yet).
async fn run_export(
    format: Format,
    view: Option<SplatView>,
    checkpoints_dir: PathBuf,
    path: PathBuf,
) -> anyhow::Result<()> {
    use anyhow::Context as _;

    let live = view.as_ref().is_some_and(|v| !v.is_empty());
    match format {
        Format::Ply if live => {
            og_train::export_ply_from(view.as_ref().expect("live implies Some"), &path).await
        }
        Format::Ply => {
            // No splats in memory: copy the newest brush checkpoint.
            let newest = tokio::task::spawn_blocking(move || newest_checkpoint(&checkpoints_dir))
                .await
                .context("checkpoint scan task failed")?
                .context("no checkpoint found — run training again")?;
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            tokio::fs::copy(&newest, &path)
                .await
                .with_context(|| format!("copying {} to {}", newest.display(), path.display()))?;
            Ok(())
        }
        Format::Spz => {
            let view = view.context("SPZ export needs an in-session training run")?;
            let raw = og_train::read_splats_from(&view)
                .await
                .context("no splats available to export yet")?;
            // Gzip-compressing millions of splats is CPU-bound: keep it off
            // the async workers.
            tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)
                        .with_context(|| format!("creating {}", parent.display()))?;
                }
                let file = std::fs::File::create(&path)
                    .with_context(|| format!("creating {}", path.display()))?;
                let mut writer = std::io::BufWriter::new(file);
                write_spz(&mut writer, &raw).context("encoding SPZ")?;
                writer.flush().context("flushing SPZ file")?;
                Ok(())
            })
            .await
            .context("SPZ write task failed")?
        }
    }
}

/// Suggested destination file name: the project name with whitespace and
/// path separators replaced, plus the format extension.
fn suggested_file_name(project_name: &str, extension: &str) -> String {
    let sanitized: String = project_name
        .trim()
        .chars()
        .map(|c| {
            if c.is_whitespace() || c == '/' || c == '\\' {
                '-'
            } else {
                c
            }
        })
        .collect();
    let stem = if sanitized.is_empty() {
        "splats".to_owned()
    } else {
        sanitized
    };
    format!("{stem}.{extension}")
}

/// The iteration number encoded in a brush checkpoint file name
/// (`checkpoint_{iter}.ply`, per og-train's `apply_settings`).
fn checkpoint_iter(file_name: &str) -> Option<u64> {
    file_name
        .strip_prefix("checkpoint_")?
        .strip_suffix(".ply")?
        .parse()
        .ok()
}

/// The checkpoint file with the highest iteration number in `dir`, by file
/// name (not mtime — a re-run may rewrite older iterations later).
fn newest_checkpoint(dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let iter = checkpoint_iter(path.file_name()?.to_str()?)?;
            path.is_file().then_some((iter, path))
        })
        .max_by_key(|(iter, _)| *iter)
        .map(|(_, path)| path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggested_name_sanitizes_spaces_and_separators() {
        assert_eq!(suggested_file_name("My Scene", "ply"), "My-Scene.ply");
        assert_eq!(suggested_file_name("a/b\\c", "spz"), "a-b-c.spz");
        assert_eq!(suggested_file_name("  padded  ", "ply"), "padded.ply");
        assert_eq!(suggested_file_name("plain", "spz"), "plain.spz");
    }

    #[test]
    fn suggested_name_falls_back_for_empty_project_names() {
        assert_eq!(suggested_file_name("", "ply"), "splats.ply");
        assert_eq!(suggested_file_name("   ", "spz"), "splats.spz");
    }

    #[test]
    fn checkpoint_iter_parses_brush_names_only() {
        assert_eq!(checkpoint_iter("checkpoint_30000.ply"), Some(30_000));
        assert_eq!(checkpoint_iter("checkpoint_500.ply"), Some(500));
        assert_eq!(checkpoint_iter("checkpoint_.ply"), None);
        assert_eq!(checkpoint_iter("checkpoint_12.spz"), None);
        assert_eq!(checkpoint_iter("splat.ply"), None);
        assert_eq!(checkpoint_iter("checkpoint_abc.ply"), None);
    }

    #[test]
    fn newest_checkpoint_picks_highest_iteration_not_mtime() {
        let tmp = tempfile::tempdir().unwrap();
        // Write the highest iteration FIRST so mtime order disagrees with
        // iteration order.
        std::fs::write(tmp.path().join("checkpoint_30000.ply"), b"new").unwrap();
        std::fs::write(tmp.path().join("checkpoint_7000.ply"), b"old").unwrap();
        std::fs::write(tmp.path().join("notes.txt"), b"x").unwrap();
        let newest = newest_checkpoint(tmp.path()).unwrap();
        assert_eq!(newest.file_name().unwrap(), "checkpoint_30000.ply");
    }

    #[test]
    fn newest_checkpoint_none_when_empty_or_missing() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(newest_checkpoint(tmp.path()), None);
        assert_eq!(newest_checkpoint(&tmp.path().join("nope")), None);
    }
}
