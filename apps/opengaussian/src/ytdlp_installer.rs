use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::youtube;
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

enum Msg {
    Installed(Result<PathBuf, youtube::YoutubeError>),
    Updated(Result<String, youtube::YoutubeError>),
}

type ReadyFn = Box<dyn Fn(Option<PathBuf>)>;

pub fn ensure<F: Fn(Option<PathBuf>) + 'static>(win: &crate::window::Window, on_ready: F) {
    if let Some(bin) = youtube::resolve() {
        on_ready(Some(bin));
        return;
    }
    present(win, Some(Box::new(on_ready)));
}

#[allow(dead_code)]
pub fn present_standalone(win: &crate::window::Window) {
    present(win, None);
}

fn present(win: &crate::window::Window, on_ready: Option<ReadyFn>) {
    let Some(dir) = youtube::default_bin_dir() else {
        win.show_toast("Could not determine the data directory for yt-dlp");
        return;
    };

    let installed = youtube::resolve().is_some();

    let status = adw::StatusPage::builder()
        .icon_name("folder-download-symbolic")
        .title("yt-dlp Required")
        .description(
            "Downloading from YouTube needs yt-dlp. \
             OpenGaussian can install it for this user only.",
        )
        .build();

    let install_btn = gtk::Button::with_label(if installed {
        "Reinstall yt-dlp"
    } else {
        "Install yt-dlp"
    });
    install_btn.add_css_class("suggested-action");
    install_btn.add_css_class("pill");
    install_btn.set_halign(gtk::Align::Center);

    let update_btn = gtk::Button::with_label("Update yt-dlp");
    update_btn.add_css_class("pill");
    update_btn.set_halign(gtk::Align::Center);
    update_btn.set_visible(installed);

    let buttons = gtk::Box::new(gtk::Orientation::Vertical, 8);
    buttons.append(&install_btn);
    buttons.append(&update_btn);
    status.set_child(Some(&buttons));

    let spinner = adw::Spinner::new();
    spinner.set_size_request(48, 48);
    let progress_status = adw::StatusPage::builder()
        .title("Installing yt-dlp…")
        .child(&spinner)
        .build();

    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();
    stack.add_named(&status, Some("choose"));
    stack.add_named(&progress_status, Some("progress"));

    let dialog = adw::Dialog::builder()
        .title("yt-dlp")
        .content_width(460)
        .child(&stack)
        .build();

    let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    let ready: Rc<RefCell<Option<ReadyFn>>> = Rc::new(RefCell::new(on_ready));

    install_btn.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        dialog,
        #[weak]
        stack,
        #[strong]
        dir,
        #[strong]
        cancel,
        #[strong]
        ready,
        move |btn| {
            btn.set_sensitive(false);
            stack.set_visible_child_name("progress");
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
            let flag = cancel.clone();
            let dest = dir.clone();
            crate::runtime().spawn_blocking(move || {
                let _ = tx.send(Msg::Installed(youtube::install(&dest, &flag)));
            });
            let cancel = cancel.clone();
            let ready = ready.clone();
            glib::spawn_future_local(async move {
                while let Some(msg) = rx.recv().await {
                    let Msg::Installed(result) = msg else {
                        continue;
                    };
                    let dismissed = cancel.load(Ordering::Relaxed);
                    let ready_fn = ready.borrow_mut().take();
                    dialog.close();
                    let outcome = match result {
                        Ok(bin) => {
                            win.show_toast("yt-dlp installed");
                            if dismissed { None } else { Some(bin) }
                        }
                        Err(youtube::YoutubeError::Cancelled) => None,
                        Err(e) => {
                            win.show_toast(&format!("yt-dlp install failed: {e}"));
                            None
                        }
                    };
                    if let Some(f) = ready_fn {
                        f(outcome);
                    }
                }
            });
        }
    ));

    update_btn.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        stack,
        move |btn| {
            let Some(bin) = youtube::resolve() else {
                win.show_toast("yt-dlp is not installed");
                return;
            };
            btn.set_sensitive(false);
            stack.set_visible_child_name("progress");
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
            crate::runtime().spawn_blocking(move || {
                let _ = tx.send(Msg::Updated(youtube::update(&bin)));
            });
            glib::spawn_future_local(clone!(
                #[weak]
                btn,
                async move {
                    while let Some(msg) = rx.recv().await {
                        let Msg::Updated(result) = msg else { continue };
                        stack.set_visible_child_name("choose");
                        btn.set_sensitive(true);
                        match result {
                            Ok(text) => win.show_toast(&summarise_update(&text)),
                            Err(e) => win.show_toast(&format!("yt-dlp update failed: {e}")),
                        }
                    }
                }
            ));
        }
    ));

    dialog.connect_closed(clone!(
        #[strong]
        cancel,
        #[strong]
        ready,
        move |_| {
            cancel.store(true, Ordering::Relaxed);
            let ready_fn = ready.borrow_mut().take();
            if let Some(f) = ready_fn {
                f(None);
            }
        }
    ));
    dialog.present(Some(win));
}

fn summarise_update(text: &str) -> String {
    text.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("yt-dlp updated")
        .trim()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::summarise_update;

    #[test]
    fn summarise_update_takes_the_last_useful_line() {
        assert_eq!(
            summarise_update("Current version: 1\nUpdating to 2\n\n"),
            "Updating to 2"
        );
        assert_eq!(summarise_update("   "), "yt-dlp updated");
    }
}
