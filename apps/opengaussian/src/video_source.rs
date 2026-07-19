use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::youtube;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "webm"];

enum Msg {
    Probed(Result<youtube::VideoInfo, youtube::YoutubeError>),
    Progress(youtube::Progress),
    Done(Result<PathBuf, youtube::YoutubeError>),
}

fn looks_like_url(text: &str) -> bool {
    let text = text.trim();
    (text.starts_with("http://") || text.starts_with("https://")) && text.len() > 10
}

pub fn present<F>(win: &crate::window::Window, on_video: F)
where
    F: Fn(PathBuf) + Clone + 'static,
{
    let local = adw::ActionRow::builder()
        .title("Local video file…")
        .subtitle("MP4, MOV, MKV, AVI, or WebM on this computer")
        .activatable(true)
        .build();
    local.add_prefix(&gtk::Image::from_icon_name("video-x-generic-symbolic"));
    local.add_suffix(&gtk::Image::from_icon_name("go-next-symbolic"));

    let youtube_row = adw::ActionRow::builder()
        .title("YouTube link…")
        .subtitle("Downloads the highest-quality video stream")
        .activatable(true)
        .build();
    youtube_row.add_prefix(&gtk::Image::from_icon_name("web-browser-symbolic"));
    youtube_row.add_suffix(&gtk::Image::from_icon_name("go-next-symbolic"));

    let list = gtk::ListBox::new();
    list.add_css_class("boxed-list");
    list.set_selection_mode(gtk::SelectionMode::None);
    list.append(&local);
    list.append(&youtube_row);

    let choose = gtk::Box::new(gtk::Orientation::Vertical, 12);
    choose.set_margin_top(12);
    choose.set_margin_bottom(12);
    choose.set_margin_start(12);
    choose.set_margin_end(12);
    choose.append(&list);

    let entry = adw::EntryRow::builder().title("YouTube URL").build();
    let fetch = gtk::Button::with_label("Fetch");
    fetch.add_css_class("suggested-action");
    fetch.add_css_class("pill");
    fetch.set_halign(gtk::Align::End);
    let url_list = gtk::ListBox::new();
    url_list.add_css_class("boxed-list");
    url_list.set_selection_mode(gtk::SelectionMode::None);
    url_list.append(&entry);
    let url_page = gtk::Box::new(gtk::Orientation::Vertical, 12);
    url_page.set_margin_top(12);
    url_page.set_margin_bottom(12);
    url_page.set_margin_start(12);
    url_page.set_margin_end(12);
    url_page.append(&url_list);
    url_page.append(&fetch);

    let bar = gtk::ProgressBar::new();
    bar.set_show_text(true);
    let detail = gtk::Label::new(Some("Starting…"));
    detail.add_css_class("dim-label");
    detail.set_ellipsize(gtk::pango::EllipsizeMode::Middle);
    let cancel_btn = gtk::Button::with_label("Cancel");
    cancel_btn.add_css_class("pill");
    cancel_btn.set_halign(gtk::Align::Center);
    let progress_page = gtk::Box::new(gtk::Orientation::Vertical, 12);
    progress_page.set_margin_top(24);
    progress_page.set_margin_bottom(24);
    progress_page.set_margin_start(24);
    progress_page.set_margin_end(24);
    progress_page.append(&bar);
    progress_page.append(&detail);
    progress_page.append(&cancel_btn);

    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();
    stack.add_named(&choose, Some("choose"));
    stack.add_named(&url_page, Some("url"));
    stack.add_named(&progress_page, Some("progress"));

    let back = gtk::Button::from_icon_name("go-previous-symbolic");
    back.set_tooltip_text(Some("Back to the video sources"));
    back.set_visible(false);
    let header = adw::HeaderBar::new();
    header.pack_start(&back);
    header.set_title_widget(Some(&adw::WindowTitle::new("Add Video", "")));

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.set_content(Some(&stack));

    let dialog = adw::Dialog::builder()
        .title("Add Video")
        .content_width(480)
        .child(&toolbar)
        .build();

    back.connect_clicked(clone!(
        #[weak]
        stack,
        move |_| stack.set_visible_child_name("choose")
    ));
    stack.connect_visible_child_name_notify(clone!(
        #[weak]
        back,
        move |stack| back.set_visible(stack.visible_child_name().as_deref() == Some("url"))
    ));

    local.connect_activated(clone!(
        #[weak]
        win,
        #[weak]
        dialog,
        #[strong]
        on_video,
        move |_| {
            dialog.close();
            pick_local_file(&win, on_video.clone());
        }
    ));

    youtube_row.connect_activated(clone!(
        #[weak]
        stack,
        move |_| stack.set_visible_child_name("url")
    ));

    let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    cancel_btn.connect_clicked(clone!(
        #[strong]
        cancel,
        move |btn| {
            cancel.store(true, Ordering::Relaxed);
            btn.set_sensitive(false);
        }
    ));

    fetch.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        dialog,
        #[weak]
        stack,
        #[weak]
        entry,
        #[weak]
        bar,
        #[weak]
        detail,
        #[weak]
        cancel_btn,
        #[strong]
        cancel,
        #[strong]
        on_video,
        move |fetch_btn| {
            let url = entry.text().trim().to_owned();
            if !looks_like_url(&url) {
                win.show_toast("Enter a full https:// video URL");
                return;
            }
            if win.project().is_none() {
                win.show_toast("Open a project first");
                return;
            }
            fetch_btn.set_sensitive(false);
            let ui = DownloadUi {
                win: win.clone(),
                dialog: dialog.clone(),
                stack: stack.clone(),
                bar: bar.clone(),
                detail: detail.clone(),
                fetch: fetch_btn.clone(),
                cancel_btn: cancel_btn.clone(),
            };
            crate::ytdlp_installer::ensure(&win, {
                let ui = ui.clone();
                let cancel = cancel.clone();
                let on_video = on_video.clone();
                move |bin| match bin {
                    Some(bin) => {
                        start_download(&ui, bin, url.clone(), cancel.clone(), on_video.clone())
                    }
                    None => ui.back_to_url_page(),
                }
            });
        }
    ));

    dialog.connect_closed(clone!(
        #[strong]
        cancel,
        move |_| cancel.store(true, Ordering::Relaxed)
    ));

    dialog.present(Some(win));
}

#[derive(Clone)]
struct DownloadUi {
    win: crate::window::Window,
    dialog: adw::Dialog,
    stack: gtk::Stack,
    bar: gtk::ProgressBar,
    detail: gtk::Label,
    fetch: gtk::Button,
    cancel_btn: gtk::Button,
}

impl DownloadUi {
    fn back_to_url_page(&self) {
        self.stack.set_visible_child_name("url");
        self.cancel_btn.set_sensitive(true);
        self.fetch.set_sensitive(true);
    }
}

fn start_download<F>(
    ui: &DownloadUi,
    bin: PathBuf,
    url: String,
    cancel: Arc<AtomicBool>,
    on_video: F,
) where
    F: Fn(PathBuf) + Clone + 'static,
{
    let Some(project) = ui.win.project() else {
        ui.win.show_toast("Open a project first");
        ui.back_to_url_page();
        return;
    };
    let dest = project.borrow().source_dir();

    cancel.store(false, Ordering::Relaxed);
    ui.stack.set_visible_child_name("progress");
    ui.cancel_btn.set_sensitive(true);
    ui.bar.set_fraction(0.0);
    ui.bar.set_text(Some("Fetching video details…"));
    ui.detail.set_text(&url);

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
    let flag = cancel.clone();
    crate::runtime().spawn_blocking(move || {
        let info = youtube::probe(&bin, &url);
        let cached = info
            .as_ref()
            .ok()
            .and_then(|info| youtube::existing_download(&dest, &info.id));
        let _ = tx.send(Msg::Probed(info));
        if flag.load(Ordering::Relaxed) {
            let _ = tx.send(Msg::Done(Err(youtube::YoutubeError::Cancelled)));
            return;
        }
        if let Some(path) = cached {
            let _ = tx.send(Msg::Done(Ok(path)));
            return;
        }
        let progress_tx = tx.clone();
        let mut progress = move |p: youtube::Progress| {
            let _ = progress_tx.send(Msg::Progress(p));
        };
        let result = youtube::download(&bin, &url, &dest, &flag, &mut progress);
        let _ = tx.send(Msg::Done(result));
    });

    let ui = ui.clone();
    glib::spawn_future_local(async move {
        while let Some(msg) = rx.recv().await {
            match msg {
                Msg::Probed(Ok(info)) => {
                    ui.detail.set_text(&info.title);
                    ui.bar.set_text(Some("Downloading…"));
                }
                Msg::Probed(Err(_)) => ui.bar.set_text(Some("Downloading…")),
                Msg::Progress(p) => {
                    ui.bar.set_fraction((p.percent / 100.0).clamp(0.0, 1.0));
                    ui.bar.set_text(Some(&match p.eta {
                        Some(eta) => format!("Downloading — {:.0}% ({eta} left)", p.percent),
                        None => format!("Downloading — {:.0}%", p.percent),
                    }));
                }
                Msg::Done(result) => {
                    match result {
                        Ok(_) | Err(youtube::YoutubeError::Cancelled)
                            if cancel.load(Ordering::Relaxed) =>
                        {
                            ui.back_to_url_page();
                            ui.win.show_toast("Download cancelled");
                        }
                        Ok(path) => {
                            ui.dialog.close();
                            on_video(path);
                        }
                        Err(youtube::YoutubeError::Cancelled) => {
                            ui.back_to_url_page();
                            ui.win.show_toast("Download cancelled");
                        }
                        Err(e @ youtube::YoutubeError::Stale(_)) => {
                            ui.back_to_url_page();
                            ui.win
                                .show_toast(&format!("{e} — use Update yt-dlp and try again"));
                        }
                        Err(e) => {
                            ui.back_to_url_page();
                            ui.win.show_toast(&format!("Download failed: {e}"));
                        }
                    }
                    break;
                }
            }
        }
    });
}

fn pick_local_file<F>(win: &crate::window::Window, on_video: F)
where
    F: Fn(PathBuf) + 'static,
{
    let filter = gtk::FileFilter::new();
    filter.set_name(Some("Videos"));
    for ext in VIDEO_EXTENSIONS {
        filter.add_suffix(ext);
    }
    let filters = gio::ListStore::new::<gtk::FileFilter>();
    filters.append(&filter);
    let dialog = gtk::FileDialog::builder()
        .title("Add Video")
        .filters(&filters)
        .default_filter(&filter)
        .build();

    let win = win.clone();
    glib::spawn_future_local(async move {
        let Ok(file) = dialog.open_future(Some(&win)).await else {
            return;
        };
        if let Some(path) = file.path() {
            on_video(path);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::looks_like_url;

    #[test]
    fn looks_like_url_accepts_youtube_forms() {
        assert!(looks_like_url("https://www.youtube.com/watch?v=abc"));
        assert!(looks_like_url("https://youtu.be/abc"));
        assert!(looks_like_url("http://youtube.com/shorts/abc"));
    }

    #[test]
    fn looks_like_url_rejects_junk() {
        assert!(!looks_like_url(""));
        assert!(!looks_like_url("   "));
        assert!(!looks_like_url("just some words"));
        assert!(!looks_like_url("/home/me/clip.mp4"));
    }
}
