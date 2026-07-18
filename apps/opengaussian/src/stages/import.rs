//! Import stage panel: ingest photos, image folders, or a video into the
//! project's `images/` directory via drag-and-drop or file dialogs.
//!
//! The og-io import calls are blocking, so they run on [`crate::runtime`]
//! via `spawn_blocking`; results and video decode progress come back over a
//! tokio mpsc channel drained with `glib::spawn_future_local` (the pattern
//! used throughout the app). Thumbnails are decoded off-thread as raw pixel
//! data (`gdk::Texture` construction is main-thread-only) and displayed in a
//! `gtk::FlowBox`, capped at [`MAX_THUMBS`] with a "+N more" summary.

use gtk::{gdk, gdk_pixbuf, gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_core::pipeline::{Stage, StageStatus};
use og_io::images::SUPPORTED_EXTENSIONS;
use og_io::video::ExtractOptions;
use og_io::{ImportError, ImportReport};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Displayed thumbnail edge in logical pixels (decoded at 2x for HiDPI).
const THUMB_SIZE: i32 = 96;
/// Cap on rendered thumbnails; the rest are summarized as "+N more".
const MAX_THUMBS: usize = 200;
const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "webm"];

/// Events from a blocking import job back to the panel (main context).
enum JobEvent {
    /// Running count of decoded video frames (video import only).
    Progress(u32),
    Finished(Result<ImportReport, ImportError>),
}

/// A decoded thumbnail as raw pixel data. Built on a worker thread and
/// turned into a `gdk::MemoryTexture` on the main thread, because GTK
/// texture constructors assert the initialized main thread.
struct Thumb {
    width: i32,
    height: i32,
    stride: usize,
    has_alpha: bool,
    bytes: glib::Bytes,
}

/// Last-rendered listing: images dir + its sorted image files. Kept to skip
/// redundant thumbnail reloads when the panel is re-shown unchanged.
type LoadedListing = (PathBuf, Vec<PathBuf>);

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct ImportPanel {
        pub add_images_btn: gtk::Button,
        pub add_video_btn: gtk::Button,
        pub count_label: gtk::Label,
        /// Hidden unless an import is running; pulsed by a timer.
        pub progress: gtk::ProgressBar,
        /// Two named children: "empty" (drop hint) and "grid" (thumbnails).
        pub content_switcher: gtk::Stack,
        pub flow: gtk::FlowBox,
        pub more_label: gtk::Label,
        /// Skipped-file log, hidden unless the last import skipped files.
        pub skipped_expander: gtk::Expander,
        pub skipped_view: gtk::TextView,
        pub importing: Cell<bool>,
        /// Bumped per thumbnail reload so stale in-flight loads are dropped.
        pub thumb_generation: Cell<u64>,
        pub loaded: RefCell<Option<LoadedListing>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for ImportPanel {
        const NAME: &'static str = "OgImportPanel";
        type Type = super::ImportPanel;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for ImportPanel {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();

            // --- Header: add buttons + image count ---
            self.add_images_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("image-x-generic-symbolic")
                    .label("Add Images…")
                    .build(),
            ));
            self.add_video_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("video-x-generic-symbolic")
                    .label("Add Video…")
                    .build(),
            ));
            self.count_label.add_css_class("dim-label");
            self.count_label.set_hexpand(true);
            self.count_label.set_halign(gtk::Align::End);

            let header = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            header.append(&self.add_images_btn);
            header.append(&self.add_video_btn);
            header.append(&self.count_label);

            self.progress.set_visible(false);
            self.progress.set_show_text(true);

            // --- Empty hint / thumbnail grid ---
            let empty = adw::StatusPage::builder()
                .icon_name("folder-pictures-symbolic")
                .title("No Images Yet")
                .description(
                    "Drop photos, an image folder, or a video here — \
                     or use the buttons above.",
                )
                .build();

            self.flow.set_selection_mode(gtk::SelectionMode::None);
            self.flow.set_homogeneous(true);
            self.flow.set_column_spacing(8);
            self.flow.set_row_spacing(8);
            self.flow.set_min_children_per_line(2);
            self.flow.set_max_children_per_line(100);
            self.flow.set_valign(gtk::Align::Start);

            self.more_label.add_css_class("dim-label");
            self.more_label.set_visible(false);

            let grid_box = gtk::Box::new(gtk::Orientation::Vertical, 8);
            grid_box.append(&self.flow);
            grid_box.append(&self.more_label);
            let scrolled = gtk::ScrolledWindow::builder()
                .child(&grid_box)
                .hscrollbar_policy(gtk::PolicyType::Never)
                .vexpand(true)
                .build();

            self.content_switcher
                .set_transition_type(gtk::StackTransitionType::Crossfade);
            self.content_switcher.set_transition_duration(200);
            self.content_switcher.add_named(&empty, Some("empty"));
            self.content_switcher.add_named(&scrolled, Some("grid"));
            self.content_switcher.set_visible_child_name("empty");
            self.content_switcher.set_vexpand(true);

            // --- Skipped-file log ---
            self.skipped_view.set_editable(false);
            self.skipped_view.set_cursor_visible(false);
            self.skipped_view.set_monospace(true);
            self.skipped_view.set_left_margin(8);
            self.skipped_view.set_top_margin(4);
            self.skipped_view.set_bottom_margin(4);
            let log_scrolled = gtk::ScrolledWindow::builder()
                .child(&self.skipped_view)
                .min_content_height(80)
                .max_content_height(160)
                .propagate_natural_height(true)
                .build();
            self.skipped_expander.set_child(Some(&log_scrolled));
            self.skipped_expander.set_visible(false);

            let vbox = gtk::Box::new(gtk::Orientation::Vertical, 12);
            vbox.set_margin_top(12);
            vbox.set_margin_bottom(12);
            vbox.set_margin_start(12);
            vbox.set_margin_end(12);
            vbox.append(&header);
            vbox.append(&self.progress);
            vbox.append(&self.content_switcher);
            vbox.append(&self.skipped_expander);
            obj.set_child(Some(&vbox));

            // --- Interactions ---
            self.add_images_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.add_images_flow()
            ));
            self.add_video_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.add_video_flow()
            ));

            // Refresh whenever the panel becomes visible (stage selected /
            // project opened): cheap when the images dir is unchanged.
            obj.connect_map(|obj| obj.refresh_thumbnails(false));

            // Drop target: a video file, image files, or image folders.
            // While a drag hovers the panel, a dashed accent outline shows
            // the drop will land here (see style.css `.drop-hover`).
            let drop = gtk::DropTarget::new(gdk::FileList::static_type(), gdk::DragAction::COPY);
            drop.connect_enter(clone!(
                #[weak]
                obj,
                #[upgrade_or]
                gdk::DragAction::empty(),
                move |_, _, _| {
                    obj.add_css_class("drop-hover");
                    gdk::DragAction::COPY
                }
            ));
            drop.connect_leave(clone!(
                #[weak]
                obj,
                move |_| obj.remove_css_class("drop-hover")
            ));
            drop.connect_drop(clone!(
                #[weak]
                obj,
                #[upgrade_or]
                false,
                move |_, value, _, _| {
                    obj.remove_css_class("drop-hover");
                    let Ok(list) = value.get::<gdk::FileList>() else {
                        return false;
                    };
                    let paths: Vec<PathBuf> =
                        list.files().iter().filter_map(|f| f.path()).collect();
                    if paths.is_empty() {
                        return false;
                    }
                    obj.handle_paths(paths);
                    true
                }
            ));
            obj.add_controller(drop);
        }
    }

    impl WidgetImpl for ImportPanel {}
    impl BinImpl for ImportPanel {}
}

glib::wrapper! {
    pub struct ImportPanel(ObjectSubclass<imp::ImportPanel>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for ImportPanel {
    fn default() -> Self {
        glib::Object::new()
    }
}

impl ImportPanel {
    pub fn new() -> Self {
        Self::default()
    }

    /// The ancestor [`crate::window::Window`], once this widget is rooted.
    fn window(&self) -> Option<crate::window::Window> {
        self.root().and_downcast()
    }

    /// Route dropped paths: a single video file opens the extraction
    /// dialog; anything else is treated as an image import, with folders
    /// expanded to the supported images inside (sorted).
    fn handle_paths(&self, paths: Vec<PathBuf>) {
        let Some(win) = self.window() else { return };
        if self.imp().importing.get() {
            win.show_toast("An import is already running");
            return;
        }
        if paths.len() == 1 && is_video(&paths[0]) {
            self.video_options_flow(paths[0].clone());
            return;
        }
        let mut sources = Vec::new();
        for path in paths {
            if path.is_dir() {
                sources.extend(list_images(&path));
            } else {
                sources.push(path);
            }
        }
        if sources.is_empty() {
            win.show_toast("No importable files found");
            return;
        }
        self.begin_images_import(sources);
    }

    /// "Add Images…": multi-select file dialog filtered to image types.
    fn add_images_flow(&self) {
        let Some(win) = self.window() else { return };
        let filter = gtk::FileFilter::new();
        filter.set_name(Some("Images"));
        for ext in SUPPORTED_EXTENSIONS {
            filter.add_suffix(ext);
        }
        let dialog = file_dialog("Add Images", &filter);
        let panel = self.clone();
        glib::spawn_future_local(async move {
            // Err covers dismissal as well as real failures; nothing to do.
            let Ok(files) = dialog.open_multiple_future(Some(&win)).await else {
                return;
            };
            let paths: Vec<PathBuf> = files
                .iter::<gio::File>()
                .flatten()
                .filter_map(|f| f.path())
                .collect();
            if !paths.is_empty() {
                panel.begin_images_import(paths);
            }
        });
    }

    /// "Add Video…": file dialog filtered to video types, then the
    /// frame-extraction options dialog.
    fn add_video_flow(&self) {
        let Some(win) = self.window() else { return };
        let filter = gtk::FileFilter::new();
        filter.set_name(Some("Videos"));
        for ext in VIDEO_EXTENSIONS {
            filter.add_suffix(ext);
        }
        let dialog = file_dialog("Add Video", &filter);
        let panel = self.clone();
        glib::spawn_future_local(async move {
            let Ok(file) = dialog.open_future(Some(&win)).await else {
                return;
            };
            if let Some(path) = file.path() {
                panel.video_options_flow(path);
            }
        });
    }

    /// Frame-extraction options: sampling interval + sharpness selection.
    fn video_options_flow(&self, video: PathBuf) {
        let Some(win) = self.window() else { return };

        let spin = adw::SpinRow::with_range(1.0, 120.0, 1.0);
        spin.set_title("Keep 1 frame every N");
        spin.set_value(10.0);
        let sharp = adw::SwitchRow::new();
        sharp.set_title("Prefer sharpest frame");
        sharp.set_active(true);

        let list = gtk::ListBox::new();
        list.add_css_class("boxed-list");
        list.set_selection_mode(gtk::SelectionMode::None);
        list.append(&spin);
        list.append(&sharp);

        let name = video
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| video.display().to_string());
        let alert = adw::AlertDialog::builder()
            .heading("Extract Frames")
            .body(format!("Frames from {name} will be added to the project."))
            .extra_child(&list)
            .close_response("cancel")
            .default_response("extract")
            .build();
        alert.add_responses(&[("cancel", "Cancel"), ("extract", "Extract")]);
        alert.set_response_appearance("extract", adw::ResponseAppearance::Suggested);

        let panel = self.clone();
        glib::spawn_future_local(async move {
            if alert.choose_future(Some(&win)).await != "extract" {
                return;
            }
            let every_nth = spin.value() as u32;
            let opts = ExtractOptions {
                every_nth,
                // The switch enables per-window sharpness scoring; the
                // window is the sampling interval itself.
                sharpness_window: if sharp.is_active() { every_nth } else { 0 },
            };
            panel.begin_video_import(video, opts);
        });
    }

    fn begin_images_import(&self, sources: Vec<PathBuf>) {
        self.start_import("images", "Importing images…", move |dest, _progress| {
            og_io::images::import_images(&sources, dest)
        });
    }

    fn begin_video_import(&self, video: PathBuf, opts: ExtractOptions) {
        self.start_import("video", "Decoding video…", move |dest, progress| {
            og_io::video::extract_frames(&video, dest, &opts, progress)
        });
    }

    /// Common import entry: confirm replacement when the images dir is
    /// non-empty, then run `work` on the blocking pool.
    ///
    /// `import_images`/`extract_frames` always restart numbering at
    /// `frame_00001` and would overwrite existing frames out of order, so
    /// v1 never merges into a non-empty images dir: the user confirms a
    /// destructive full replacement and the dir is cleared first.
    fn start_import<W>(&self, source: &'static str, label: &'static str, work: W)
    where
        W: FnOnce(&Path, &mut dyn FnMut(u32)) -> Result<ImportReport, ImportError> + Send + 'static,
    {
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        if self.imp().importing.get() {
            win.show_toast("An import is already running");
            return;
        }
        let images_dir = project.borrow().images_dir();
        // Count only images: the confirmation dialog talks about images,
        // and stray non-image files alone are not worth a scary prompt.
        let existing = list_images(&images_dir).len();

        let panel = self.clone();
        glib::spawn_future_local(async move {
            let clear_first = existing > 0;
            if clear_first {
                let alert = adw::AlertDialog::builder()
                    .heading(format!("Replace {existing} Existing Images?"))
                    .body(
                        "Importing replaces everything in the project's \
                         images folder. This cannot be undone.",
                    )
                    .close_response("cancel")
                    .default_response("cancel")
                    .build();
                alert.add_responses(&[("cancel", "Cancel"), ("replace", "Replace")]);
                alert.set_response_appearance("replace", adw::ResponseAppearance::Destructive);
                if alert.choose_future(Some(&win)).await != "replace" {
                    return;
                }
            }
            panel.run_import(source, label, clear_first, work);
        });
    }

    /// Run `work` on the blocking pool with progress + completion events
    /// drained back onto the main context.
    fn run_import<W>(&self, source: &'static str, label: &str, clear_first: bool, work: W)
    where
        W: FnOnce(&Path, &mut dyn FnMut(u32)) -> Result<ImportReport, ImportError> + Send + 'static,
    {
        let Some(win) = self.window() else { return };
        let Some(project) = win.project() else { return };
        let images_dir = project.borrow().images_dir();

        let imp = self.imp();
        imp.importing.set(true);
        imp.add_images_btn.set_sensitive(false);
        imp.add_video_btn.set_sensitive(false);
        imp.progress.set_fraction(0.0);
        imp.progress.set_text(Some(label));
        imp.progress.set_visible(true);
        win.set_stage_status(Stage::Import, &StageStatus::Running);

        // Total frame/file count is unknown up front, so the bar pulses on
        // a timer for as long as the job runs.
        let weak = self.downgrade();
        glib::timeout_add_local(Duration::from_millis(120), move || match weak.upgrade() {
            Some(panel) if panel.imp().importing.get() => {
                panel.imp().progress.pulse();
                glib::ControlFlow::Continue
            }
            _ => glib::ControlFlow::Break,
        });

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<JobEvent>();
        crate::runtime().spawn_blocking(move || {
            let result = (|| {
                if clear_first {
                    clear_dir(&images_dir)?;
                }
                let progress_tx = tx.clone();
                let mut progress = move |n: u32| {
                    // Throttle: decode can run at hundreds of fps.
                    if n == 1 || n.is_multiple_of(25) {
                        let _ = progress_tx.send(JobEvent::Progress(n));
                    }
                };
                work(&images_dir, &mut progress)
            })();
            let _ = tx.send(JobEvent::Finished(result));
        });

        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            while let Some(event) = rx.recv().await {
                let Some(panel) = weak.upgrade() else { break };
                match event {
                    JobEvent::Progress(n) => {
                        panel
                            .imp()
                            .progress
                            .set_text(Some(&format!("Decoded {n} frames")));
                    }
                    JobEvent::Finished(result) => {
                        panel.finish_import(source, clear_first, result);
                        break;
                    }
                }
            }
        });
    }

    /// Back on the main context: report the outcome, persist the project
    /// state, and refresh the sidebar + thumbnails.
    fn finish_import(
        &self,
        source: &'static str,
        cleared: bool,
        result: Result<ImportReport, ImportError>,
    ) {
        let imp = self.imp();
        imp.importing.set(false);
        imp.add_images_btn.set_sensitive(true);
        imp.add_video_btn.set_sensitive(true);
        imp.progress.set_visible(false);
        let Some(win) = self.window() else { return };

        let report = match result {
            Ok(report) => report,
            Err(e) => {
                tracing::error!("import failed: {e}");
                win.show_error_toast(&format!("Import failed: {e}"));
                if cleared {
                    self.reset_import_meta(&win);
                    self.refresh_thumbnails(true);
                }
                win.set_stage_status(Stage::Import, &StageStatus::Failed(e.to_string()));
                return;
            }
        };

        self.show_skipped(&report.skipped);

        if report.imported == 0 {
            // All sources were skipped (e.g. every file unsupported):
            // explain why instead of silently doing nothing.
            win.show_error_toast(&format!(
                "Nothing imported — {} file(s) skipped (see the skipped-files log)",
                report.skipped.len()
            ));
            if cleared {
                self.reset_import_meta(&win);
            }
            win.refresh_stage_statuses(); // clear the transient Running state
            self.refresh_thumbnails(true);
            return;
        }

        if let Some(project) = win.project() {
            let mut p = project.borrow_mut();
            if cleared {
                p.meta.import.image_count = report.imported;
            } else {
                p.meta.import.image_count += report.imported;
            }
            p.meta.import.source = Some(source.to_string());
            if let Err(e) = p.save() {
                tracing::error!("project save failed: {e}");
                drop(p);
                win.show_error_toast(&format!("Could not save project: {e}"));
            }
        }
        win.refresh_stage_statuses();

        let noun = if source == "video" {
            "frames"
        } else {
            "images"
        };
        let msg = if report.skipped.is_empty() {
            format!("Imported {} {noun}", report.imported)
        } else {
            format!(
                "Imported {} {noun} — {} skipped (see log)",
                report.imported,
                report.skipped.len()
            )
        };
        win.show_toast(&msg);
        self.refresh_thumbnails(true);
    }

    /// The images dir was cleared but the import produced nothing: persist
    /// that reality (count 0, no source) so Import does not stay Done —
    /// and Poses unlocked — against a dataset that no longer exists.
    fn reset_import_meta(&self, win: &crate::window::Window) {
        let Some(project) = win.project() else { return };
        let mut p = project.borrow_mut();
        p.meta.import.image_count = 0;
        p.meta.import.source = None;
        if let Err(e) = p.save() {
            tracing::error!("project save failed: {e}");
            drop(p);
            win.show_error_toast(&format!("Could not save project: {e}"));
        }
    }

    /// Populate (or hide) the skipped-files log and warn each skip.
    fn show_skipped(&self, skipped: &[(PathBuf, String)]) {
        let imp = self.imp();
        if skipped.is_empty() {
            imp.skipped_expander.set_visible(false);
            return;
        }
        for (path, reason) in skipped {
            tracing::warn!("skipped {}: {reason}", path.display());
        }
        let text = skipped
            .iter()
            .map(|(path, reason)| format!("{} — {reason}", path.display()))
            .collect::<Vec<_>>()
            .join("\n");
        imp.skipped_view.buffer().set_text(&text);
        imp.skipped_expander
            .set_label(Some(&format!("Skipped files ({})", skipped.len())));
        imp.skipped_expander.set_expanded(false);
        imp.skipped_expander.set_visible(true);
    }

    /// Re-list the images dir and rebuild the thumbnail grid. `force`
    /// skips the unchanged-listing shortcut (used right after an import).
    /// Decoding happens on the blocking pool; textures stream in lazily.
    fn refresh_thumbnails(&self, force: bool) {
        let imp = self.imp();
        let Some(project) = self.window().and_then(|w| w.project()) else {
            return;
        };
        let dir = project.borrow().images_dir();
        let files = list_images(&dir);
        let listing = (dir, files);
        if !force && imp.loaded.borrow().as_ref() == Some(&listing) {
            return;
        }
        let (_, files) = &listing;
        let files = files.clone();
        *imp.loaded.borrow_mut() = Some(listing);

        imp.flow.remove_all();
        let total = files.len();
        imp.count_label.set_text(&match total {
            1 => "1 image".to_string(),
            n => format!("{n} images"),
        });
        if total == 0 {
            imp.content_switcher.set_visible_child_name("empty");
            imp.more_label.set_visible(false);
            return;
        }
        imp.content_switcher.set_visible_child_name("grid");
        let shown = total.min(MAX_THUMBS);
        imp.more_label.set_visible(total > MAX_THUMBS);
        if total > MAX_THUMBS {
            imp.more_label
                .set_text(&format!("+{} more", total - MAX_THUMBS));
        }

        let generation = imp.thumb_generation.get() + 1;
        imp.thumb_generation.set(generation);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Thumb>();
        let to_load: Vec<PathBuf> = files[..shown].to_vec();
        crate::runtime().spawn_blocking(move || {
            for path in to_load {
                // Scaled decode keeps memory bounded (a full-size texture
                // per photo would be tens of MB each).
                let edge = THUMB_SIZE * 2;
                match gdk_pixbuf::Pixbuf::from_file_at_scale(&path, edge, edge, true) {
                    Ok(pixbuf) => {
                        let thumb = Thumb {
                            width: pixbuf.width(),
                            height: pixbuf.height(),
                            stride: pixbuf.rowstride() as usize,
                            has_alpha: pixbuf.has_alpha(),
                            bytes: pixbuf.read_pixel_bytes(),
                        };
                        if tx.send(thumb).is_err() {
                            return; // Panel is gone or reloaded.
                        }
                    }
                    Err(e) => {
                        tracing::warn!("thumbnail load failed for {}: {e}", path.display());
                    }
                }
            }
        });

        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            while let Some(thumb) = rx.recv().await {
                let Some(panel) = weak.upgrade() else { break };
                let imp = panel.imp();
                if imp.thumb_generation.get() != generation {
                    break; // A newer reload superseded this one.
                }
                let format = if thumb.has_alpha {
                    gdk::MemoryFormat::R8g8b8a8
                } else {
                    gdk::MemoryFormat::R8g8b8
                };
                let texture = gdk::MemoryTexture::new(
                    thumb.width,
                    thumb.height,
                    format,
                    &thumb.bytes,
                    thumb.stride,
                );
                let picture = gtk::Picture::for_paintable(&texture);
                picture.set_size_request(THUMB_SIZE, THUMB_SIZE);
                picture.set_content_fit(gtk::ContentFit::Cover);
                picture.set_overflow(gtk::Overflow::Hidden);
                picture.add_css_class("card");
                picture.add_css_class("thumb-in"); // fade-in (style.css)
                imp.flow.insert(&picture, -1);
            }
        });
    }
}

/// A single-filter [`gtk::FileDialog`].
fn file_dialog(title: &str, filter: &gtk::FileFilter) -> gtk::FileDialog {
    let filters = gio::ListStore::new::<gtk::FileFilter>();
    filters.append(filter);
    gtk::FileDialog::builder()
        .title(title)
        .filters(&filters)
        .default_filter(filter)
        .build()
}

fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| extensions.contains(&e.to_ascii_lowercase().as_str()))
}

fn is_video(path: &Path) -> bool {
    path.is_file() && has_extension(path, VIDEO_EXTENSIONS)
}

/// Supported image files directly inside `dir`, sorted by path.
fn list_images(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && has_extension(p, SUPPORTED_EXTENSIONS))
        .collect();
    files.sort();
    files
}

/// Delete everything inside `dir` (but not `dir` itself).
fn clear_dir(dir: &Path) -> Result<(), ImportError> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            std::fs::remove_dir_all(&path)?;
        } else {
            std::fs::remove_file(&path)?;
        }
    }
    Ok(())
}
