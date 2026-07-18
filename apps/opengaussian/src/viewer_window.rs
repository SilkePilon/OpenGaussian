//! Singleton pop-out "3D View" window.
//!
//! Holds the process's single [`crate::viewport::Viewport`] while open.
//! The viewport widget is owned by the main [`crate::window::Window`] and
//! only *parented* here; closing the window unparents it again, which stops
//! its frame-clock ticks — so a closed viewer window costs zero rendering,
//! readback, and texture-upload work (training gets the whole GPU).

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;

/// Present the singleton viewer window, creating it on first use. Also
/// (re)loads the sparse overlay, which is skipped while no window exists.
pub fn present(win: &crate::window::Window) {
    if let Some(existing) = win.viewer_window_slot().borrow().as_ref() {
        existing.present();
        return;
    }

    let title = match win.project() {
        Some(p) => format!("3D View — {}", p.borrow().meta.name),
        None => "3D View".to_string(),
    };
    let header = adw::HeaderBar::new();

    // Overlay layer toggles. State lives on the viewport, so it survives
    // closing and reopening the window.
    let viewport = win.viewport();
    let points_btn = gtk::ToggleButton::new();
    points_btn.set_icon_name("view-app-grid-symbolic");
    points_btn.set_tooltip_text(Some("Show sparse points"));
    points_btn.set_active(viewport.show_points());
    points_btn.connect_toggled(clone!(
        #[weak]
        viewport,
        move |btn| viewport.set_show_points(btn.is_active())
    ));
    let poses_btn = gtk::ToggleButton::new();
    poses_btn.set_icon_name("camera-photo-symbolic");
    poses_btn.set_tooltip_text(Some("Show camera poses"));
    poses_btn.set_active(viewport.show_frusta());
    poses_btn.connect_toggled(clone!(
        #[weak]
        viewport,
        move |btn| viewport.set_show_frusta(btn.is_active())
    ));
    let splats_btn = gtk::ToggleButton::new();
    splats_btn.set_icon_name("weather-fog-symbolic");
    splats_btn.set_tooltip_text(Some("Show splats"));
    splats_btn.set_active(viewport.show_splats());
    splats_btn.connect_toggled(clone!(
        #[weak]
        viewport,
        move |btn| viewport.set_show_splats(btn.is_active())
    ));
    header.pack_start(&splats_btn);
    header.pack_start(&points_btn);
    header.pack_start(&poses_btn);

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.set_content(Some(&win.viewport()));

    let window = adw::Window::builder()
        .title(&title)
        .default_width(960)
        .default_height(640)
        .content(&toolbar)
        .build();

    // Ctrl+W closes only this pop-out (never the app); the close-request
    // handler below does the unparenting.
    let shortcuts = gtk::ShortcutController::new();
    // Capture phase: intercept before the focused viewport's key handler.
    shortcuts.set_propagation_phase(gtk::PropagationPhase::Capture);
    shortcuts.add_shortcut(gtk::Shortcut::new(
        gtk::ShortcutTrigger::parse_string("<Control>w"),
        gtk::ShortcutAction::parse_string("action(window.close)"),
    ));
    window.add_controller(shortcuts);

    // Closing unparents the viewport (stopping render ticks) and clears the
    // singleton slot; the viewport object and its Viewer task live on.
    window.connect_close_request(clone!(
        #[weak]
        win,
        #[upgrade_or]
        glib::Propagation::Proceed,
        move |window| {
            if let Some(toolbar) = window.content().and_downcast::<adw::ToolbarView>() {
                toolbar.set_content(gtk::Widget::NONE);
            }
            win.viewer_window_slot().borrow_mut().take();
            glib::Propagation::Proceed
        }
    ));

    *win.viewer_window_slot().borrow_mut() = Some(window.clone());
    window.present();
    // Overlay loading is lazy: it only runs while a viewer window exists.
    win.refresh_scene_overlay();
}
