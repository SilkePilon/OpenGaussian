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
            // Wayland matches a window to its .desktop entry by icon name, so
            // both have to be the application id.
            gtk::Window::set_default_icon_name(crate::APP_ID);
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
            .property("application-id", crate::APP_ID)
            .build()
    }
}

impl App {
    pub fn new() -> Self {
        Self::default()
    }
}
