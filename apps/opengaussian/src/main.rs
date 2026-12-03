mod app;
mod chart_data;
mod effect_inspector;
mod gpu_mem;
mod grading;
mod metrics_chart;
mod recents;
mod render_job;
mod sfm_installer;
mod splat_editor;
mod stages;
mod stat_tile;
mod step_indicator;
mod timeline;
mod video_picker;
mod video_source;
mod viewer_window;
mod viewport;
mod welcome;
mod window;
mod ytdlp_installer;

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;
use std::sync::OnceLock;

/// The reverse-DNS application id. It doubles as the desktop-file and metainfo
/// basename, so the shell can match a running window to its .desktop entry.
pub const APP_ID: &str = "io.github.silkepilon.OpenGaussian";

pub fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to build tokio runtime")
    })
}

fn main() -> glib::ExitCode {
    // Before anything opens a TLS connection: make aws-lc-rs (hybrid
    // post-quantum key exchange) the process-wide rustls provider.
    og_net::install_default_crypto_provider();
    if std::env::var_os("RUST_BACKTRACE").is_none() {
        unsafe { std::env::set_var("RUST_BACKTRACE", "1") };
    }
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "opengaussian=info".into()),
        )
        .init();
    let _ = runtime();

    gstreamer::init().expect("gstreamer init");
    gstgtk4::plugin_register_static().expect("gtk4paintablesink registration");

    use adw::prelude::*;
    app::App::new().run()
}
