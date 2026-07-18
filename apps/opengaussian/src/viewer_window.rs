use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;

fn layer_toggle(
    viewport: &crate::viewport::Viewport,
    icon: &str,
    tooltip: &str,
    active: bool,
    set_visible: fn(&crate::viewport::Viewport, bool),
) -> gtk::ToggleButton {
    let btn = gtk::ToggleButton::new();
    btn.set_icon_name(icon);
    btn.set_tooltip_text(Some(tooltip));
    btn.set_active(active);
    btn.connect_toggled(clone!(
        #[weak]
        viewport,
        move |btn| set_visible(&viewport, btn.is_active())
    ));
    btn
}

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

    let viewport = win.viewport();
    header.pack_start(&layer_toggle(
        &viewport,
        "weather-fog-symbolic",
        "Show splats",
        viewport.show_splats(),
        crate::viewport::Viewport::set_show_splats,
    ));
    header.pack_start(&layer_toggle(
        &viewport,
        "view-app-grid-symbolic",
        "Show sparse points",
        viewport.show_points(),
        crate::viewport::Viewport::set_show_points,
    ));
    header.pack_start(&layer_toggle(
        &viewport,
        "camera-photo-symbolic",
        "Show camera poses",
        viewport.show_frusta(),
        crate::viewport::Viewport::set_show_frusta,
    ));

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.set_content(Some(&win.viewport()));

    let window = adw::Window::builder()
        .title(&title)
        .default_width(960)
        .default_height(640)
        .content(&toolbar)
        .build();

    let shortcuts = gtk::ShortcutController::new();
    shortcuts.set_propagation_phase(gtk::PropagationPhase::Capture);
    shortcuts.add_shortcut(gtk::Shortcut::new(
        gtk::ShortcutTrigger::parse_string("<Control>w"),
        gtk::ShortcutAction::parse_string("action(window.close)"),
    ));
    window.add_controller(shortcuts);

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
    win.refresh_scene_overlay();
}
