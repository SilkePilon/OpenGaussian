//! `adw::Application` subclass: creates the main window on activate.

use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::subclass::prelude::*;

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct App;

    #[glib::object_subclass]
    impl ObjectSubclass for App {
        const NAME: &'static str = "OgApp";
        type Type = super::App;
        type ParentType = adw::Application;
    }

    impl ObjectImpl for App {}

    impl ApplicationImpl for App {
        fn startup(&self) {
            self.parent_startup();
            // App-wide CSS: step-indicator pills, drop-hover highlight,
            // thumbnail fade-in (see style.css).
            let provider = gtk::CssProvider::new();
            provider.load_from_string(include_str!("style.css"));
            if let Some(display) = gtk::gdk::Display::default() {
                gtk::style_context_add_provider_for_display(
                    &display,
                    &provider,
                    gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
                );
            }
        }

        fn activate(&self) {
            self.parent_activate();
            use adw::prelude::*;
            // One window per process: the viewport owns the process-wide
            // Viewer/burn device, which must not be created twice.
            if let Some(window) = self.obj().active_window() {
                window.present();
                return;
            }
            let window = crate::window::Window::new(&*self.obj());
            window.present();
        }
    }

    impl GtkApplicationImpl for App {}
    impl AdwApplicationImpl for App {}
}

glib::wrapper! {
    pub struct App(ObjectSubclass<imp::App>)
        @extends adw::Application, gtk::Application, gio::Application,
        @implements gio::ActionGroup, gio::ActionMap;
}

impl Default for App {
    fn default() -> Self {
        glib::Object::builder()
            .property("application-id", "org.opengaussian.OpenGaussian")
            .build()
    }
}

impl App {
    pub fn new() -> Self {
        Self::default()
    }
}
