use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_train::SplatView;
use std::cell::{Cell, RefCell};
use std::io::Write as _;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Ply,
    Spz,
    Sog,
    Gltf,
}

impl Format {
    fn extension(self) -> &'static str {
        match self {
            Format::Ply => "ply",
            Format::Spz => "spz",
            Format::Sog => "sog",
            Format::Gltf => "glb",
        }
    }

    fn filter_name(self) -> &'static str {
        match self {
            Format::Ply => "PLY splats",
            Format::Spz => "SPZ splats",
            Format::Sog => "SOG splats",
            Format::Gltf => "glTF binary",
        }
    }
}

/// The format combo's rows, in display order.
///
/// One table so the labels and the index -> [`Format`] mapping cannot drift:
/// reordering a row moves both at once. The combo model is built from
/// [`format_labels`] and the selection is read back through
/// [`format_at`], both of which read this.
const FORMAT_ROWS: &[(&str, Format)] = &[
    ("PLY", Format::Ply),
    ("SPZ", Format::Spz),
    ("SOG", Format::Sog),
    ("glTF (provisional)", Format::Gltf),
];

fn format_labels() -> Vec<&'static str> {
    FORMAT_ROWS.iter().map(|(label, _)| *label).collect()
}

/// The format at combo position `index`, defaulting to the first row.
fn format_at(index: u32) -> Format {
    FORMAT_ROWS
        .get(index as usize)
        .map_or(FORMAT_ROWS[0].1, |(_, format)| *format)
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct ExportPanel {
        pub state_stack: gtk::Stack,
        pub done_page: adw::StatusPage,
        pub last_export_path: RefCell<Option<PathBuf>>,
        pub format_row: adw::ComboRow,
        pub source_row: adw::ActionRow,
        pub export_btn: gtk::Button,
        pub btn_spinner: adw::Spinner,
        pub btn_label: gtk::Label,
        pub exporting: Cell<bool>,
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

            let locked_page = adw::StatusPage::builder()
                .icon_name("changes-prevent-symbolic")
                .title("Train First")
                .description("Run the Train stage — the trained splats are what gets exported.")
                .build();

            self.format_row.set_title("Format");
            self.format_row
                .set_model(Some(&gtk::StringList::new(&format_labels())));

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

            self.export_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.export_flow()
            ));

            again_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_state()
            ));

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

    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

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

        if imp.format_row.model().is_none() {
            imp.format_row
                .set_model(Some(&gtk::StringList::new(&format_labels())));
            imp.format_row.set_selected(0);
        }
        imp.format_row.set_tooltip_text(Some(
            "glTF uses KHR_gaussian_splatting, a release candidate that may \
             change before ratification",
        ));
        let subtitle = if session_alive {
            format!("Live training session (iteration {last_iter})")
        } else {
            "Newest saved checkpoint".to_owned()
        };
        imp.source_row.set_subtitle(&subtitle);
        imp.state_stack.set_visible_child_name("ready");
    }

    fn selected_format(&self) -> Format {
        format_at(self.imp().format_row.selected())
    }

    fn export_flow(&self) {
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        if self.imp().exporting.get() {
            return;
        }
        let format = self.selected_format();
        let suggested = suggested_file_name(&project.borrow().meta.name, format.extension());

        let filter = gtk::FileFilter::new();
        filter.set_name(Some(format.filter_name()));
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
            let Ok(file) = dialog.save_future(Some(&win)).await else {
                return;
            };
            let Some(path) = file.path() else { return };
            panel.begin_export(format, path);
        });
    }

    fn begin_export(&self, format: Format, path: PathBuf) {
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        let checkpoints_dir = project.borrow().checkpoints_dir();
        let view: Option<SplatView> = win
            .train_session()
            .borrow()
            .as_ref()
            .map(og_train::TrainSession::splats);
        let edited = win.cleanup_export_splats();
        let device = win.viewport().burn_device();

        let imp = self.imp();
        imp.exporting.set(true);
        imp.export_btn.set_sensitive(false);
        imp.format_row.set_sensitive(false);
        imp.btn_spinner.set_visible(true);
        imp.btn_label.set_text("Exporting…");

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<anyhow::Result<()>>();
        let job_path = path.clone();
        crate::runtime().spawn(async move {
            let _ =
                tx.send(run_export(format, view, edited, device, checkpoints_dir, job_path).await);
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
                imp.done_page
                    .set_description(Some(&glib::markup_escape_text(&path.display().to_string())));
            }
            Err(e) => {
                tracing::error!("export failed: {e:#}");
                win.show_toast(&format!("Export failed: {e:#}"));
            }
        }
        self.refresh_state();
        if success {
            imp.state_stack.set_visible_child_name("done");
        }
    }
}

async fn run_export(
    format: Format,
    view: Option<SplatView>,
    edited: Option<og_train::Splats>,
    device: Option<burn_wgpu::WgpuDevice>,
    checkpoints_dir: PathBuf,
    path: PathBuf,
) -> anyhow::Result<()> {
    use anyhow::Context as _;

    let live = view.as_ref().is_some_and(|v| !v.is_empty());

    // PLY from an unedited checkpoint stays a file copy: decoding and
    // re-encoding a PLY we already have on disk would only lose precision.
    if format == Format::Ply && edited.is_none() && !live {
        let newest = tokio::task::spawn_blocking(move || newest_checkpoint(&checkpoints_dir))
            .await
            .context("checkpoint scan task failed")?
            .context("no checkpoint found — run training again")?;
        create_parent(&path).await?;
        let temp = temp_beside(&path).await?;
        tokio::fs::copy(&newest, temp.path())
            .await
            .with_context(|| format!("copying {} to {}", newest.display(), path.display()))?;
        return persist(temp, &path).await;
    }

    if format == Format::Ply {
        create_parent(&path).await?;
        // The PLY writers take a path rather than a handle, so they get the
        // temp file's path; the rename below is what makes the export
        // visible.
        let temp = temp_beside(&path).await?;
        match edited {
            Some(splats) => og_train::export_ply_splats(splats, temp.path()).await?,
            None => {
                og_train::export_ply_from(view.as_ref().expect("live implies Some"), temp.path())
                    .await?
            }
        }
        return persist(temp, &path).await;
    }

    let raw = match edited {
        Some(splats) => og_train::read_splats(splats).await?,
        None if live => og_train::read_splats_from(view.as_ref().expect("live implies Some"))
            .await
            .context("no splats available to export yet")?,
        None => {
            let device = device.context("Viewer is still starting up — try again in a moment")?;
            let newest = tokio::task::spawn_blocking(move || newest_checkpoint(&checkpoints_dir))
                .await
                .context("checkpoint scan task failed")?
                .context("no checkpoint found — run training again")?;
            og_train::read_splats_from_checkpoint(&newest, device).await?
        }
    };

    create_parent(&path).await?;
    let temp = temp_beside(&path).await?;
    let temp = tokio::task::spawn_blocking(move || -> anyhow::Result<tempfile::NamedTempFile> {
        let mut temp = temp;
        match format {
            Format::Spz => {
                og_io::export::spz::write_spz(&mut temp, &raw).context("encoding SPZ")?;
            }
            Format::Sog => {
                og_io::export::sog::write_sog(&mut temp, &raw).context("encoding SOG")?;
            }
            Format::Gltf => {
                og_io::export::gltf::write_glb(&mut temp, &raw).context("encoding glTF")?;
            }
            Format::Ply => unreachable!("PLY is handled above"),
        }
        temp.flush().context("flushing export")?;
        Ok(temp)
    })
    .await
    .context("export write task failed")??;
    persist(temp, &path).await
}

/// A temporary file in the destination's directory.
///
/// Every export writes here first and is renamed into place by [`persist`],
/// so a failed export leaves no partial file at the path the user chose —
/// including the PLY paths, which write through a path rather than a handle.
/// Same directory, so the rename is atomic rather than a cross-filesystem
/// copy.
async fn temp_beside(path: &Path) -> anyhow::Result<tempfile::NamedTempFile> {
    use anyhow::Context as _;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    tokio::task::spawn_blocking(move || {
        tempfile::NamedTempFile::new_in(&dir)
            .with_context(|| format!("creating a temporary file in {}", dir.display()))
    })
    .await
    .context("temporary file task failed")?
}

/// The mode exports land with on Unix.
///
/// [`tempfile::NamedTempFile`] deliberately creates 0600 files and
/// [`tempfile::NamedTempFile::persist`] keeps that mode, but an export is a
/// user-facing artifact people copy to servers and hand to other tools, so it
/// has to be readable like anything else the user creates.
///
/// The faithful value would be `0o666 & !umask`, but reading the umask means
/// the `umask(0); umask(old)` round trip, which is a process-wide race — and
/// this runs on a `spawn_blocking` worker in a threaded app, so another thread
/// creating a file during that window would see mode 0. A crate that caches the
/// umask safely would be a new dependency. 0644 is therefore fixed: it matches
/// the default umask (022), and the tradeoff is that a user with an unusual
/// umask (say 077) gets a more permissive export than their other files.
#[cfg(unix)]
const EXPORT_MODE: u32 = 0o644;

/// Give a finished export the normal file mode instead of the temp file's 0600.
///
/// Applied to the temp file before the rename so the export is never briefly
/// visible at its final path with the wrong mode.
#[cfg(unix)]
fn relax_temp_permissions(temp: &tempfile::NamedTempFile) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    temp.as_file()
        .set_permissions(std::fs::Permissions::from_mode(EXPORT_MODE))
}

#[cfg(not(unix))]
fn relax_temp_permissions(_temp: &tempfile::NamedTempFile) -> std::io::Result<()> {
    // Non-Unix platforms have no umask and `NamedTempFile` does not restrict
    // the file, so there is nothing to undo.
    Ok(())
}

/// Rename a completed export into place, replacing any previous file.
async fn persist(temp: tempfile::NamedTempFile, path: &Path) -> anyhow::Result<()> {
    use anyhow::Context as _;
    let dest = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        relax_temp_permissions(&temp)
            .with_context(|| format!("setting permissions on the export for {}", dest.display()))?;
        temp.persist(&dest)
            .with_context(|| format!("writing {}", dest.display()))?;
        anyhow::Ok(())
    })
    .await
    .context("export rename task failed")?
}

async fn create_parent(path: &Path) -> anyhow::Result<()> {
    use anyhow::Context as _;
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    Ok(())
}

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

fn checkpoint_iter(file_name: &str) -> Option<u64> {
    file_name
        .strip_prefix("checkpoint_")?
        .strip_suffix(".ply")?
        .parse()
        .ok()
}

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

    /// The combo is positional, so the labels and the formats they select
    /// must come from one table. Reordering `FORMAT_ROWS` keeps this passing;
    /// reintroducing a hand-written index match would not.
    #[test]
    fn combo_indices_map_to_their_own_labels() {
        let labels = format_labels();
        assert_eq!(labels.len(), FORMAT_ROWS.len());
        for (i, (label, format)) in FORMAT_ROWS.iter().enumerate() {
            assert_eq!(labels[i], *label);
            assert_eq!(format_at(i as u32), *format, "row {i} ({label})");
        }
        // Every format is reachable, so none can be silently dropped.
        for format in [Format::Ply, Format::Spz, Format::Sog, Format::Gltf] {
            assert!(
                FORMAT_ROWS.iter().any(|(_, f)| *f == format),
                "{format:?} has no combo row"
            );
        }
        // GTK's "no selection" sentinel must not pick a random format.
        assert_eq!(format_at(u32::MAX), Format::Ply);
    }

    /// The atomicity guarantee: nothing appears at the destination until the
    /// rename, and a dropped temp file cleans itself up.
    #[tokio::test]
    async fn temp_file_only_becomes_the_export_on_persist() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("scene.ply");

        let temp = temp_beside(&dest).await.unwrap();
        std::fs::write(temp.path(), b"partial").unwrap();
        assert!(!dest.exists(), "destination must stay absent until persist");
        assert_eq!(temp.path().parent(), dest.parent(), "same directory");

        // A failed export drops the temp file instead of persisting it.
        let stray = temp.path().to_path_buf();
        drop(temp);
        assert!(!stray.exists(), "dropped temp file must be removed");
        assert!(!dest.exists(), "a failed export leaves no partial file");

        let temp = temp_beside(&dest).await.unwrap();
        std::fs::write(temp.path(), b"complete").unwrap();
        persist(temp, &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"complete");

        // Persisting again replaces the previous export.
        let temp = temp_beside(&dest).await.unwrap();
        std::fs::write(temp.path(), b"newer").unwrap();
        persist(temp, &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"newer");
    }

    /// Exports must land with the normal file mode, not the temp file's 0600.
    ///
    /// Every format persists through [`persist`], so this covers PLY, SPZ, SOG
    /// and glTF at once — the format-specific code above only ever writes into
    /// the handle this hands over.
    #[cfg(unix)]
    #[tokio::test]
    async fn persisted_exports_are_world_readable() {
        use std::os::unix::fs::PermissionsExt as _;

        let mode_of = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;

        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("scene.spz");

        let temp = temp_beside(&dest).await.unwrap();
        // The behaviour being corrected: tempfile hands back an owner-only file.
        assert_eq!(mode_of(temp.path()), 0o600, "tempfile still creates 0600");
        std::fs::write(temp.path(), b"payload").unwrap();
        persist(temp, &dest).await.unwrap();
        assert_eq!(mode_of(&dest), EXPORT_MODE, "export must not stay 0600");

        // Re-exporting over a 0600 file repairs it rather than inheriting it.
        std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o600)).unwrap();
        let temp = temp_beside(&dest).await.unwrap();
        std::fs::write(temp.path(), b"newer").unwrap();
        persist(temp, &dest).await.unwrap();
        assert_eq!(mode_of(&dest), EXPORT_MODE);
        assert_eq!(std::fs::read(&dest).unwrap(), b"newer");
    }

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
