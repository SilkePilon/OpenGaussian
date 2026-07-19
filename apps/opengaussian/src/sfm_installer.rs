use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_sfm::install::{
    GpuSupport, InstallError, InstallMeta, Variant, default_install_dir, default_variant,
    detect_gpu_support, install,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

enum InstallMsg {
    Line(String),
    Done(Result<(), InstallError>),
}

pub fn present(win: &crate::window::Window) {
    let Some(dest) = default_install_dir() else {
        win.show_toast("Could not determine the data directory for the SfM tools");
        return;
    };
    let support = detect_gpu_support();
    let preselected = default_variant(&support);
    let existing = InstallMeta::load(&dest);

    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();

    let dialog = adw::Dialog::builder()
        .title("SfM Tools")
        .content_width(520)
        .child(&stack)
        .build();

    let choose = build_choose_page(&support, preselected, existing.as_ref(), &dest);
    stack.add_named(&choose.page, Some("choose"));

    let progress = ProgressPage::build();
    stack.add_named(&progress.page, Some("progress"));

    let done = DonePage::build();
    stack.add_named(&done.page, Some("done"));

    let cancel_flag: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));

    choose.skip_btn.connect_clicked(clone!(
        #[weak]
        dialog,
        move |_| {
            dialog.close();
        }
    ));

    let flag = cancel_flag.clone();
    progress.cancel_btn.connect_clicked(move |btn| {
        flag.store(true, Ordering::Relaxed);
        btn.set_sensitive(false);
    });

    done.close_btn.connect_clicked(clone!(
        #[weak]
        dialog,
        move |_| {
            dialog.close();
        }
    ));

    let install_win = win.clone();
    let install_progress = progress.clone();
    let install_done = done.clone();
    let install_dest = dest.clone();
    let install_flag = cancel_flag.clone();
    let cuda_check = choose.cuda_check.clone();
    choose.install_btn.connect_clicked(clone!(
        #[weak]
        stack,
        move |btn| {
            btn.set_sensitive(false);
            let variant = if cuda_check.as_ref().is_some_and(|c| c.is_active()) {
                Variant::Cuda
            } else {
                Variant::Cpu
            };
            stack.set_visible_child_name("progress");
            run_install(
                install_win.clone(),
                stack.clone(),
                install_progress.clone(),
                install_done.clone(),
                btn.clone(),
                install_dest.clone(),
                variant,
                install_flag.clone(),
                true,
            );
        }
    ));

    let flag = cancel_flag.clone();
    let retry_install_btn = choose.install_btn.clone();
    done.retry_btn.connect_clicked(clone!(
        #[weak]
        stack,
        move |_| {
            flag.store(false, Ordering::Relaxed);
            retry_install_btn.set_sensitive(true);
            stack.set_visible_child_name("choose");
        }
    ));

    let flag = cancel_flag.clone();
    dialog.connect_closed(move |_| flag.store(true, Ordering::Relaxed));

    dialog.present(Some(win));
}

struct ChoosePage {
    page: gtk::Widget,
    cuda_check: Option<gtk::CheckButton>,
    install_btn: gtk::Button,
    skip_btn: gtk::Button,
}

fn build_choose_page(
    support: &GpuSupport,
    preselected: Variant,
    existing: Option<&InstallMeta>,
    dest: &std::path::Path,
) -> ChoosePage {
    let list = gtk::ListBox::new();
    list.add_css_class("boxed-list");
    list.set_selection_mode(gtk::SelectionMode::None);

    let mut cuda_check = None;
    match support {
        GpuSupport::Nvidia => {
            let cuda = gtk::CheckButton::new();
            cuda.set_active(preselected == Variant::Cuda);
            let cuda_row = adw::ActionRow::builder()
                .title("NVIDIA GPU (CUDA build)")
                .subtitle("SIFT and bundle adjustment run on the GPU — ~2 GB download")
                .activatable_widget(&cuda)
                .build();
            cuda_row.add_prefix(&cuda);
            let cpu = gtk::CheckButton::new();
            cpu.set_group(Some(&cuda));
            cpu.set_active(preselected == Variant::Cpu);
            let cpu_row = adw::ActionRow::builder()
                .title("CPU build")
                .subtitle("Works everywhere — ~2 GB download")
                .activatable_widget(&cpu)
                .build();
            cpu_row.add_prefix(&cpu);
            list.append(&cuda_row);
            list.append(&cpu_row);
            cuda_check = Some(cuda);
        }
        GpuSupport::MesaDiscrete { driver } => {
            list.append(
                &adw::ActionRow::builder()
                    .title("CPU build with OpenGL GPU acceleration")
                    .subtitle(format!(
                        "SIFT runs on your discrete GPU ({driver}) via DRI_PRIME — ~2 GB download"
                    ))
                    .build(),
            );
        }
        GpuSupport::CpuOnly => {
            list.append(
                &adw::ActionRow::builder()
                    .title("CPU build")
                    .subtitle("~2 GB download")
                    .build(),
            );
        }
    }

    let install_btn = gtk::Button::with_label(if existing.is_some() {
        "Reinstall"
    } else {
        "Install"
    });
    install_btn.add_css_class("suggested-action");
    install_btn.add_css_class("pill");
    let skip_btn = gtk::Button::with_label("Skip for Now");
    skip_btn.add_css_class("pill");
    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    buttons.set_halign(gtk::Align::Center);
    buttons.append(&skip_btn);
    buttons.append(&install_btn);

    let mut description = match existing {
        Some(meta) => format!(
            "A {} build is installed in {}. Reinstalling replaces it.",
            meta.variant,
            dest.display()
        ),
        None => "Pose recovery needs COLMAP 4.1 or newer, which carries the \
                 global mapper. OpenGaussian can download it for you."
            .to_owned(),
    };
    if std::env::var_os("OPENGAUSSIAN_SFM_DIR").is_some() {
        description.push_str(" Note: OPENGAUSSIAN_SFM_DIR is set and overrides installed tools.");
    }
    let content = gtk::Box::new(gtk::Orientation::Vertical, 18);
    content.append(&list);
    content.append(&buttons);
    let page = adw::StatusPage::builder()
        .icon_name("folder-download-symbolic")
        .title("Install SfM Tools")
        .description(&description)
        .child(&content)
        .build();

    ChoosePage {
        page: page.upcast(),
        cuda_check,
        install_btn,
        skip_btn,
    }
}

#[derive(Clone)]
struct ProgressPage {
    page: gtk::Widget,
    bar: gtk::ProgressBar,
    status: gtk::Label,
    cancel_btn: gtk::Button,
}

impl ProgressPage {
    fn build() -> Self {
        let bar = gtk::ProgressBar::new();
        bar.set_pulse_step(0.05);
        let status = gtk::Label::new(None);
        status.add_css_class("dim-label");
        status.add_css_class("caption");
        status.set_ellipsize(gtk::pango::EllipsizeMode::End);
        status.set_max_width_chars(60);
        let cancel_btn = gtk::Button::with_label("Cancel");
        cancel_btn.add_css_class("pill");
        cancel_btn.set_halign(gtk::Align::Center);
        let content = gtk::Box::new(gtk::Orientation::Vertical, 12);
        content.append(&bar);
        content.append(&status);
        content.append(&cancel_btn);
        let page = adw::StatusPage::builder()
            .icon_name("folder-download-symbolic")
            .title("Installing SfM Tools")
            .child(&content)
            .build();
        Self {
            page: page.upcast(),
            bar,
            status,
            cancel_btn,
        }
    }
}

#[derive(Clone)]
struct DonePage {
    page: gtk::Widget,
    status: adw::StatusPage,
    retry_btn: gtk::Button,
    close_btn: gtk::Button,
}

impl DonePage {
    fn build() -> Self {
        let retry_btn = gtk::Button::with_label("Try Again");
        retry_btn.add_css_class("pill");
        let close_btn = gtk::Button::with_label("Close");
        close_btn.add_css_class("pill");
        close_btn.add_css_class("suggested-action");
        let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
        buttons.set_halign(gtk::Align::Center);
        buttons.append(&retry_btn);
        buttons.append(&close_btn);
        let status = adw::StatusPage::builder().child(&buttons).build();
        Self {
            page: status.clone().upcast(),
            status,
            retry_btn,
            close_btn,
        }
    }

    fn show_success(&self, variant: Variant, dest: &std::path::Path) {
        self.status.set_icon_name(Some("object-select-symbolic"));
        self.status.set_title("SfM Tools Installed");
        self.status.set_description(Some(&format!(
            "{} build installed in {}",
            variant.label(),
            dest.display()
        )));
        self.retry_btn.set_visible(false);
    }

    fn show_failure(&self, message: &str) {
        self.status.set_icon_name(Some("dialog-error-symbolic"));
        self.status.set_title("Installation Failed");
        self.status.set_description(Some(message));
        self.retry_btn.set_visible(true);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_install(
    win: crate::window::Window,
    stack: gtk::Stack,
    progress: ProgressPage,
    done: DonePage,
    install_btn: gtk::Button,
    dest: std::path::PathBuf,
    variant: Variant,
    cancel: Arc<AtomicBool>,
    allow_cpu_fallback: bool,
) {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let engine_dest = dest.clone();
    let engine_cancel = cancel.clone();
    crate::runtime().spawn_blocking(move || {
        let mut report = |line: String| {
            let _ = tx.send(InstallMsg::Line(line));
        };
        let result = install(&engine_dest, variant, &engine_cancel, &mut report);
        let _ = tx.send(InstallMsg::Done(result));
    });

    let pulse = glib::timeout_add_local(
        std::time::Duration::from_millis(120),
        clone!(
            #[weak(rename_to = bar)]
            progress.bar,
            #[upgrade_or]
            glib::ControlFlow::Break,
            move || {
                bar.pulse();
                glib::ControlFlow::Continue
            }
        ),
    );

    glib::spawn_future_local(async move {
        let outcome = loop {
            match rx.recv().await {
                Some(InstallMsg::Line(line)) => progress.status.set_text(&line),
                Some(InstallMsg::Done(result)) => break result,
                None => break Err(InstallError::Download("worker vanished".to_owned())),
            }
        };
        pulse.remove();
        match outcome {
            Ok(()) => {
                win.show_toast("SfM tools installed");
                win.refresh_sfm_state();
                done.show_success(variant, &dest);
                stack.set_visible_child_name("done");
            }
            Err(InstallError::Cancelled) => {
                stack.set_visible_child_name("choose");
                install_btn.set_sensitive(true);
                progress.cancel_btn.set_sensitive(true);
                cancel.store(false, Ordering::Relaxed);
            }
            Err(InstallError::CudaSolveFailed { .. }) if allow_cpu_fallback => {
                progress
                    .status
                    .set_text("CUDA build unavailable — falling back to the CPU build…");
                run_install(
                    win,
                    stack,
                    progress,
                    done,
                    install_btn,
                    dest,
                    Variant::Cpu,
                    cancel,
                    false,
                );
            }
            Err(err) => {
                done.show_failure(&err.to_string());
                stack.set_visible_child_name("done");
                progress.cancel_btn.set_sensitive(true);
            }
        }
    });
}
