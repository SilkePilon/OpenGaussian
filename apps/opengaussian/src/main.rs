//! OpenGaussian — GNOME Gaussian-splatting app.
//!
//! Owns the global tokio runtime and boots the adwaita application. UI code
//! bridges async work via `runtime().spawn(...)` + `tokio::sync::mpsc`, with
//! `glib::spawn_future_local` draining the receiver on the GTK main context.

mod app;
mod chart_data;
mod metrics_chart;
mod recents;
mod stages;
mod step_indicator;
mod viewer_window;
mod viewport;
mod welcome;
mod window;

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;
use std::sync::OnceLock;

/// Global multi-thread tokio runtime, shared by all UI-triggered async work.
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
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "opengaussian=info".into()),
        )
        .init();
    // Build the runtime before GTK spins up so the first spawn never races.
    let _ = runtime();

    use adw::prelude::*;
    app::App::new().run()
}
