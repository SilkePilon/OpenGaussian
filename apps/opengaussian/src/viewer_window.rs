use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;

pub struct CleanupBar {
    tools: Vec<(crate::viewport::CleanupTool, gtk::ToggleButton)>,
    invert: gtk::Button,
    deselect: gtk::Button,
    undo: gtk::Button,
    delete: gtk::Button,
}

impl CleanupBar {
    pub fn refresh(&self, win: &crate::window::Window) {
        let editable = win.splats_editable();
        let editor = win.splat_editor();
        let editor = editor.borrow();
        let (selection, edits) = editor
            .as_ref()
            .map(|e| (e.state.selection_len(), e.state.has_edits()))
            .unwrap_or((0, false));
        let active = win.viewport().active_tool();
        for (tool, btn) in &self.tools {
            btn.set_sensitive(editable);
            let should_be_active = active == Some(*tool);
            if btn.is_active() != should_be_active {
                btn.set_active(should_be_active);
            }
        }
        self.invert.set_sensitive(editable && editor.is_some());
        self.deselect.set_sensitive(editable && selection > 0);
        self.undo.set_sensitive(editable && edits);
        self.delete.set_sensitive(editable && selection > 0);
        self.delete.set_tooltip_text(Some(&if selection > 0 {
            format!("Delete {} splats", thousands(selection))
        } else {
            "Delete selected splats".to_string()
        }));
    }
}

fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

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

    header.pack_start(&gtk::Separator::new(gtk::Orientation::Vertical));

    let tool_defs = [
        (
            crate::viewport::CleanupTool::Rect,
            "selection-mode-symbolic",
            "Rectangle select",
        ),
        (
            crate::viewport::CleanupTool::Ellipse,
            "media-record-symbolic",
            "Ellipse select",
        ),
        (
            crate::viewport::CleanupTool::Lasso,
            "edit-cut-symbolic",
            "Lasso select",
        ),
        (
            crate::viewport::CleanupTool::Brush,
            "applications-graphics-symbolic",
            "Brush select",
        ),
    ];
    let mut tools = Vec::new();
    for (tool, icon, tip) in tool_defs {
        let btn = gtk::ToggleButton::new();
        btn.set_icon_name(icon);
        btn.set_tooltip_text(Some(tip));
        header.pack_start(&btn);
        tools.push((tool, btn));
    }
    for (tool, btn) in &tools {
        let others: Vec<gtk::ToggleButton> = tools
            .iter()
            .filter(|(t, _)| t != tool)
            .map(|(_, b)| b.clone())
            .collect();
        let tool = *tool;
        btn.connect_toggled(clone!(
            #[weak]
            win,
            move |btn| {
                if btn.is_active() {
                    for other in &others {
                        other.set_active(false);
                    }
                    win.viewport().set_active_tool(Some(tool));
                    win.ensure_cleanup_session();
                } else if win.viewport().active_tool() == Some(tool) {
                    win.viewport().set_active_tool(None);
                }
            }
        ));
    }

    header.pack_start(&gtk::Separator::new(gtk::Orientation::Vertical));

    let invert = gtk::Button::from_icon_name("edit-select-all-symbolic");
    invert.set_tooltip_text(Some("Invert selection"));
    invert.connect_clicked(clone!(
        #[weak]
        win,
        move |_| {
            if let Some(editor) = win.splat_editor().borrow_mut().as_mut() {
                editor.state.invert();
            }
            win.cleanup_changed();
        }
    ));
    let deselect = gtk::Button::from_icon_name("edit-clear-symbolic");
    deselect.set_tooltip_text(Some("Deselect all"));
    deselect.connect_clicked(clone!(
        #[weak]
        win,
        move |_| {
            if let Some(editor) = win.splat_editor().borrow_mut().as_mut() {
                editor.state.clear_selection();
            }
            win.cleanup_changed();
        }
    ));
    let undo = gtk::Button::from_icon_name("edit-undo-symbolic");
    undo.set_tooltip_text(Some("Undo delete"));
    undo.connect_clicked(clone!(
        #[weak]
        win,
        move |_| {
            let undone = win
                .splat_editor()
                .borrow_mut()
                .as_mut()
                .is_some_and(|e| e.state.undo());
            if undone {
                win.cleanup_changed();
            }
        }
    ));
    let delete = gtk::Button::from_icon_name("user-trash-symbolic");
    delete.add_css_class("destructive-action");
    delete.connect_clicked(clone!(
        #[weak]
        win,
        move |_| {
            let deleted = win
                .splat_editor()
                .borrow_mut()
                .as_mut()
                .is_some_and(|e| e.state.delete_selection());
            if deleted {
                win.cleanup_changed();
            } else if win.splat_editor().borrow().is_some() {
                win.show_toast("At least one splat must remain");
            }
        }
    ));
    for btn in [&invert, &deselect, &undo, &delete] {
        header.pack_start(btn);
    }

    let bar = CleanupBar {
        tools,
        invert,
        deselect,
        undo,
        delete,
    };
    bar.refresh(win);
    *win.imp().cleanup_bar.borrow_mut() = Some(bar);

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
    shortcuts.add_shortcut(gtk::Shortcut::new(
        gtk::ShortcutTrigger::parse_string("Escape"),
        Some(gtk::CallbackAction::new(clone!(
            #[weak]
            win,
            #[upgrade_or]
            glib::Propagation::Proceed,
            move |_, _| {
                if win.viewport().active_tool().is_none() {
                    return glib::Propagation::Proceed;
                }
                win.viewport().set_active_tool(None);
                if let Some(bar) = win.imp().cleanup_bar.borrow().as_ref() {
                    for (_, btn) in &bar.tools {
                        btn.set_active(false);
                    }
                }
                glib::Propagation::Stop
            }
        ))),
    ));
    shortcuts.add_shortcut(gtk::Shortcut::new(
        gtk::ShortcutTrigger::parse_string("<Control>z"),
        Some(gtk::CallbackAction::new(clone!(
            #[weak]
            win,
            #[upgrade_or]
            glib::Propagation::Proceed,
            move |_, _| {
                let undone = win
                    .splat_editor()
                    .borrow_mut()
                    .as_mut()
                    .is_some_and(|e| e.state.undo());
                if undone {
                    win.cleanup_changed();
                }
                glib::Propagation::Stop
            }
        ))),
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
            win.imp().cleanup_bar.borrow_mut().take();
            win.viewport().set_active_tool(None);
            win.viewer_window_slot().borrow_mut().take();
            glib::Propagation::Proceed
        }
    ));

    *win.viewer_window_slot().borrow_mut() = Some(window.clone());
    window.present();
    win.refresh_scene_overlay();
}
