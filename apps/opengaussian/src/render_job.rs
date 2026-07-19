use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::export::video::{
    EncodeSettings, FrameSink, Quality, VideoFormat, available_formats, default_output,
    ffmpeg_status,
};
use og_viewer::CameraTrack;
use og_viewer::effects::{Active, EffectTrack};

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::window::Window;

const RESOLUTIONS: [(u32, u32); 4] = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)];
const QUALITIES: [Quality; 3] = [Quality::Low, Quality::Medium, Quality::High];

pub fn even(n: u32) -> u32 {
    n.max(2) & !1
}

pub fn resolution_label(w: u32, h: u32) -> String {
    let name = match (w, h) {
        (1280, 720) => Some("HD"),
        (1920, 1080) => Some("Full HD"),
        (2560, 1440) => Some("QHD"),
        (3840, 2160) => Some("4K UHD"),
        _ => None,
    };
    match name {
        Some(name) => format!("{w} × {h} ({name})"),
        None => format!("{w} × {h}"),
    }
}

pub fn progress_text(done: u32, total: u32, elapsed: std::time::Duration) -> String {
    let frames = format!("{done} of {total} frames");
    if done == 0 || done >= total {
        return frames;
    }
    let per_frame = elapsed.as_secs_f64() / f64::from(done);
    let remaining = per_frame * f64::from(total - done);
    format!("{frames} · about {} left", duration_text(remaining))
}

fn duration_text(seconds: f64) -> String {
    let seconds = seconds.max(0.0).round() as u64;
    if seconds < 60 {
        return format!("{seconds}s");
    }
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

struct Ui {
    dialog: adw::Dialog,
    stack: gtk::Stack,
    status: adw::StatusPage,
    bar: gtk::ProgressBar,
    detail: gtk::Label,
    cancel: gtk::Button,
    done: adw::StatusPage,
    open_folder: gtk::Button,
}

pub fn present(win: &Window, track: CameraTrack, effects: EffectTrack) {
    if track.keys().len() < 2 {
        win.show_toast("Add at least two keys before rendering");
        return;
    }
    let formats = available_formats();
    let format = Rc::new(Cell::new(
        *formats.first().expect("PNG is always available"),
    ));
    let quality = Rc::new(Cell::new(Quality::Medium));
    let size = Rc::new(Cell::new(RESOLUTIONS[1]));
    let output = Rc::new(RefCell::new(default_path(win, format.get())));

    let list = gtk::ListBox::new();
    list.add_css_class("boxed-list");
    list.set_selection_mode(gtk::SelectionMode::None);

    let resolution_row = adw::ComboRow::builder()
        .title("Resolution")
        .model(&string_list(
            &RESOLUTIONS
                .iter()
                .map(|(w, h)| resolution_label(*w, *h))
                .collect::<Vec<_>>(),
        ))
        .selected(1)
        .build();
    resolution_row.connect_selected_notify(clone!(
        #[strong]
        size,
        move |row| {
            if let Some(res) = RESOLUTIONS.get(row.selected() as usize) {
                size.set(*res);
            }
        }
    ));
    list.append(&resolution_row);

    let format_row = adw::ComboRow::builder()
        .title("Format")
        .model(&string_list(
            &formats
                .iter()
                .map(|f| f.label().to_owned())
                .collect::<Vec<_>>(),
        ))
        .build();
    list.append(&format_row);

    let quality_row = adw::ComboRow::builder()
        .title("Quality")
        .model(&string_list(
            &QUALITIES
                .iter()
                .map(|q| q.label().to_owned())
                .collect::<Vec<_>>(),
        ))
        .selected(1)
        .build();
    quality_row.connect_selected_notify(clone!(
        #[strong]
        quality,
        move |row| {
            if let Some(q) = QUALITIES.get(row.selected() as usize) {
                quality.set(*q);
            }
        }
    ));
    list.append(&quality_row);

    let output_row = adw::ActionRow::builder()
        .title("Save to")
        .subtitle(output.borrow().display().to_string())
        .build();
    let choose = gtk::Button::from_icon_name("folder-open-symbolic");
    choose.set_valign(gtk::Align::Center);
    choose.add_css_class("flat");
    choose.set_tooltip_text(Some("Choose where to save"));
    output_row.add_suffix(&choose);
    list.append(&output_row);

    format_row.connect_selected_notify(clone!(
        #[strong]
        format,
        #[strong]
        output,
        #[weak]
        output_row,
        #[strong]
        formats,
        move |row| {
            let Some(new) = formats.get(row.selected() as usize).copied() else {
                return;
            };
            format.set(new);
            let parent = output
                .borrow()
                .parent()
                .map(PathBuf::from)
                .unwrap_or_else(glib::home_dir);
            let stem = output
                .borrow()
                .file_stem()
                .map(|s| s.to_string_lossy().replace("_frames", ""))
                .unwrap_or_else(|| "render".to_owned());
            let next = default_output(&parent, &stem, new);
            output_row.set_subtitle(&next.display().to_string());
            *output.borrow_mut() = next;
        }
    ));

    let ui = Rc::new(build_ui(win, &list));

    choose.connect_clicked(clone!(
        #[weak(rename_to = dialog)]
        ui.dialog,
        #[strong]
        format,
        #[strong]
        output,
        #[weak]
        output_row,
        #[weak]
        win,
        move |_| {
            let current = output.borrow().clone();
            let file_parent = dialog_parent(&win);
            let file_dialog = gtk::FileDialog::builder()
                .title("Render To")
                .initial_name(
                    current
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                )
                .build();
            if let Some(parent) = current.parent() {
                file_dialog.set_initial_folder(Some(&gio::File::for_path(parent)));
            }
            let pick_folder = format.get() == VideoFormat::PngSequence;
            let output = output.clone();
            let output_row = output_row.clone();
            let finish = move |file: Result<gio::File, glib::Error>| {
                if let Some(path) = file.ok().and_then(|f| f.path()) {
                    output_row.set_subtitle(&path.display().to_string());
                    *output.borrow_mut() = path;
                }
            };
            let _ = dialog;
            if pick_folder {
                file_dialog.select_folder(Some(&file_parent), gio::Cancellable::NONE, finish);
            } else {
                file_dialog.save(Some(&file_parent), gio::Cancellable::NONE, finish);
            }
        }
    ));

    let start = gtk::Button::with_label("Render");
    start.add_css_class("suggested-action");
    start.add_css_class("pill");
    start.connect_clicked(clone!(
        #[weak]
        win,
        #[strong]
        ui,
        #[strong]
        track,
        #[strong]
        effects,
        #[strong]
        format,
        #[strong]
        quality,
        #[strong]
        size,
        #[strong]
        output,
        move |_| {
            let (w, h) = size.get();
            let settings = EncodeSettings {
                format: format.get(),
                width: even(w),
                height: even(h),
                fps: track.fps.max(1),
                quality: quality.get(),
                output: output.borrow().clone(),
            };
            ui.stack.set_visible_child_name("progress");
            run(&win, ui.clone(), track.clone(), effects.clone(), settings);
        }
    ));
    ui.settings_footer(&start);

    ui.dialog.present(Some(&dialog_parent(win)));
}

/// The window the render dialog belongs to. Render Video is pressed on the 3D
/// view's timeline, so the dialog opens there rather than behind it on the main
/// window; with the 3D view closed the main window takes it.
fn dialog_parent(win: &Window) -> gtk::Window {
    match win.viewer_window_slot().borrow().clone() {
        Some(viewer) => viewer.upcast(),
        None => win.clone().upcast(),
    }
}

#[cfg(debug_assertions)]
pub fn debug_render(win: &Window, track: CameraTrack, output: PathBuf) {
    let ui = Rc::new(build_ui(win, &gtk::ListBox::new()));
    ui.dialog.present(Some(&dialog_parent(win)));
    ui.stack.set_visible_child_name("progress");
    let settings = EncodeSettings {
        format: VideoFormat::H264,
        width: 640,
        height: 360,
        fps: track.fps.max(1),
        quality: Quality::Low,
        output,
    };
    run(win, ui, track, EffectTrack::default(), settings);
}

fn default_path(win: &Window, format: VideoFormat) -> PathBuf {
    let (dir, stem) = match win.project() {
        Some(project) => {
            let project = project.borrow();
            (project.dir.clone(), sanitise(&project.meta.name))
        }
        None => (glib::home_dir(), "render".to_owned()),
    };
    default_output(&dir, &stem, format)
}

fn sanitise(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_').to_owned();
    if trimmed.is_empty() {
        "render".to_owned()
    } else {
        trimmed
    }
}

fn string_list(items: &[String]) -> gtk::StringList {
    let list = gtk::StringList::new(&[]);
    for item in items {
        list.append(item);
    }
    list
}

impl Ui {
    fn settings_footer(&self, button: &gtk::Button) {
        if let Some(page) = self
            .stack
            .child_by_name("settings")
            .and_downcast::<gtk::Box>()
        {
            page.append(button);
        }
    }
}

fn build_ui(win: &Window, list: &gtk::ListBox) -> Ui {
    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();

    let settings_page = gtk::Box::new(gtk::Orientation::Vertical, 18);
    settings_page.set_margin_top(18);
    settings_page.set_margin_bottom(18);
    settings_page.set_margin_start(18);
    settings_page.set_margin_end(18);
    settings_page.append(list);
    if matches!(ffmpeg_status(), og_io::export::video::FfmpegStatus::Missing) {
        let banner = adw::Banner::builder()
            .title("ffmpeg is not installed — only a PNG sequence can be written")
            .revealed(true)
            .build();
        settings_page.prepend(&banner);
    }
    stack.add_named(&settings_page, Some("settings"));

    let bar = gtk::ProgressBar::new();
    bar.set_show_text(true);
    let detail = gtk::Label::new(None);
    detail.add_css_class("dim-label");
    detail.add_css_class("caption");
    let cancel = gtk::Button::with_label("Cancel");
    cancel.add_css_class("pill");
    cancel.set_halign(gtk::Align::Center);
    let progress_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
    progress_box.append(&bar);
    progress_box.append(&detail);
    progress_box.append(&cancel);
    let status = adw::StatusPage::builder()
        .icon_name("camera-video-symbolic")
        .title("Rendering")
        .child(&progress_box)
        .build();
    stack.add_named(&status, Some("progress"));

    let open_folder = gtk::Button::with_label("Show in Files");
    open_folder.add_css_class("pill");
    let close = gtk::Button::with_label("Close");
    close.add_css_class("pill");
    close.add_css_class("suggested-action");
    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    buttons.set_halign(gtk::Align::Center);
    buttons.append(&open_folder);
    buttons.append(&close);
    let done = adw::StatusPage::builder().child(&buttons).build();
    stack.add_named(&done, Some("done"));

    let dialog = adw::Dialog::builder()
        .title("Render Video")
        .content_width(560)
        .child(&stack)
        .build();
    close.connect_clicked(clone!(
        #[weak]
        dialog,
        move |_| {
            dialog.close();
        }
    ));
    let _ = win;

    Ui {
        dialog,
        stack,
        status,
        bar,
        detail,
        cancel,
        done,
        open_folder,
    }
}

/// The effects running at frame `index`, so a render lands on exactly the same
/// moment the timeline shows while scrubbing.
fn effects_for_frame(effects: &EffectTrack, index: u32, fps: u32) -> Vec<Active> {
    effects.active_at(index as f32 / fps.max(1) as f32)
}

fn run(
    win: &Window,
    ui: Rc<Ui>,
    track: CameraTrack,
    effects: EffectTrack,
    settings: EncodeSettings,
) {
    let total = track.frame_count().max(1);
    let cancelled = Arc::new(AtomicBool::new(false));
    ui.cancel.set_sensitive(true);
    ui.cancel.connect_clicked(clone!(
        #[strong]
        cancelled,
        move |button| {
            cancelled.store(true, Ordering::Relaxed);
            button.set_sensitive(false);
        }
    ));
    ui.status.set_title("Rendering");
    ui.bar.set_fraction(0.0);
    ui.detail
        .set_text(&progress_text(0, total, std::time::Duration::ZERO));

    let (frame_tx, mut frame_rx) = tokio::sync::mpsc::channel::<Vec<u8>>(2);
    let (result_tx, result_rx) = tokio::sync::oneshot::channel();
    let sink_settings = settings.clone();
    let sink_cancelled = cancelled.clone();
    crate::runtime().spawn_blocking(move || {
        let result = (|| -> Result<PathBuf, String> {
            let mut sink = FrameSink::start(&sink_settings).map_err(|e| e.to_string())?;
            while let Some(frame) = frame_rx.blocking_recv() {
                if sink_cancelled.load(Ordering::Relaxed) {
                    sink.abort();
                    return Err(String::new());
                }
                if let Err(e) = sink.push(&frame) {
                    return Err(e.to_string());
                }
            }
            if sink_cancelled.load(Ordering::Relaxed) {
                sink.abort();
                return Err(String::new());
            }
            sink.finish().map_err(|e| e.to_string())
        })();
        let _ = result_tx.send(result);
    });

    let viewport = win.viewport();
    viewport.set_offscreen_busy(true);

    glib::spawn_future_local(clone!(
        #[weak]
        win,
        #[strong]
        ui,
        #[strong]
        cancelled,
        async move {
            let started = Instant::now();
            let mut failure: Option<String> = None;
            for index in 0..total {
                if cancelled.load(Ordering::Relaxed) {
                    break;
                }
                let time = index as f32 / settings.fps.max(1) as f32;
                let Some(rig) = track.sample(time) else {
                    failure = Some("the animation has no keys".to_owned());
                    break;
                };
                let frame_effects = effects_for_frame(&effects, index, settings.fps);
                match viewport
                    .render_frame(rig, frame_effects, settings.width, settings.height)
                    .await
                {
                    Ok(frame) => {
                        if frame_tx.send(frame.rgba).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
                let done = index + 1;
                ui.bar.set_fraction(f64::from(done) / f64::from(total));
                ui.detail
                    .set_text(&progress_text(done, total, started.elapsed()));
            }
            drop(frame_tx);
            viewport.set_offscreen_busy(false);

            let encoded = result_rx
                .await
                .unwrap_or_else(|_| Err("the encoder stopped unexpectedly".to_owned()));
            let outcome = match (failure, encoded) {
                (Some(e), _) => Err(e),
                (None, other) => other,
            };
            finish(&win, &ui, cancelled.load(Ordering::Relaxed), outcome);
        }
    ));
}

fn finish(win: &Window, ui: &Rc<Ui>, cancelled: bool, outcome: Result<PathBuf, String>) {
    if cancelled {
        ui.dialog.close();
        win.show_toast("Render cancelled");
        return;
    }
    match outcome {
        Ok(path) => {
            ui.done.set_icon_name(Some("object-select-symbolic"));
            ui.done.set_title("Render Finished");
            ui.done.set_description(Some(&path.display().to_string()));
            ui.open_folder.set_visible(true);
            let target = path.clone();
            ui.open_folder.connect_clicked(move |_| {
                let launcher = gtk::FileLauncher::new(Some(&gio::File::for_path(&target)));
                launcher.open_containing_folder(
                    None::<&gtk::Window>,
                    gio::Cancellable::NONE,
                    |_| {},
                );
            });
            win.show_toast("Video rendered");
        }
        Err(message) => {
            ui.done.set_icon_name(Some("dialog-error-symbolic"));
            ui.done.set_title("Render Failed");
            ui.done.set_description(Some(&message));
            ui.open_folder.set_visible(false);
        }
    }
    ui.stack.set_visible_child_name("done");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn dimensions_are_rounded_to_even() {
        assert_eq!(even(1920), 1920);
        assert_eq!(even(1081), 1080);
        assert_eq!(even(0), 2);
        assert_eq!(even(1), 2);
    }

    #[test]
    fn known_resolutions_get_their_name() {
        assert_eq!(resolution_label(1920, 1080), "1920 × 1080 (Full HD)");
        assert_eq!(resolution_label(3840, 2160), "3840 × 2160 (4K UHD)");
        assert_eq!(resolution_label(800, 600), "800 × 600");
    }

    #[test]
    fn progress_estimates_from_what_has_been_rendered() {
        assert_eq!(progress_text(0, 180, Duration::ZERO), "0 of 180 frames");
        let text = progress_text(10, 180, Duration::from_secs(10));
        assert_eq!(text, "10 of 180 frames · about 2:50 left");
        assert_eq!(
            progress_text(180, 180, Duration::from_secs(60)),
            "180 of 180 frames"
        );
    }

    #[test]
    fn short_estimates_read_in_seconds() {
        let text = progress_text(90, 100, Duration::from_secs(9));
        assert!(text.ends_with("about 1s left"), "{text}");
    }

    #[test]
    fn project_names_become_safe_file_stems() {
        assert_eq!(sanitise("Scan 1"), "Scan_1");
        assert_eq!(sanitise("../etc/passwd"), "etc_passwd");
        assert_eq!(sanitise("   "), "render");
        assert_eq!(sanitise(""), "render");
    }
}
