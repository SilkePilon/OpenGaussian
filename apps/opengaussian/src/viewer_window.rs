use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;

pub struct CleanupBar {
    tools: Vec<(crate::viewport::CleanupTool, gtk::ToggleButton)>,
    auto_clean: gtk::MenuButton,
    progress: gtk::Revealer,
    progress_bar: gtk::ProgressBar,
    progress_label: gtk::Label,
    invert: gtk::Button,
    deselect: gtk::Button,
    undo: gtk::Button,
    delete: gtk::Button,
}

impl CleanupBar {
    pub fn set_progress(&self, state: Option<(f32, &str)>) {
        match state {
            Some((fraction, label)) => {
                self.progress_label.set_text(label);
                self.progress_bar
                    .set_fraction(f64::from(fraction).clamp(0.0, 1.0));
                self.progress_bar
                    .set_text(Some(&format!("{:.0}%", fraction * 100.0)));
                self.progress.set_reveal_child(true);
            }
            None => self.progress.set_reveal_child(false),
        }
    }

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
        self.auto_clean
            .set_sensitive(editable && !win.imp().auto_clean_running.get());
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

fn auto_clean_button(win: &crate::window::Window) -> gtk::MenuButton {
    use og_train::cleanup::{CleanupSettings, Strength};

    let strength = adw::ComboRow::builder()
        .title("Strength")
        .subtitle("How readily a splat counts as junk")
        .model(&gtk::StringList::new(&["Gentle", "Balanced", "Aggressive"]))
        .selected(1)
        .build();

    let switch_row = |title: &str, subtitle: &str| {
        adw::SwitchRow::builder()
            .title(title)
            .subtitle(subtitle)
            .active(true)
            .build()
    };
    let transparent = switch_row("Near-transparent", "Barely visible splats that add haze");
    let oversized = switch_row("Oversized", "Splats far larger than the rest of the model");
    let isolated = switch_row("Isolated", "Specks floating away from any surface");

    let list = gtk::ListBox::new();
    list.add_css_class("boxed-list");
    list.set_selection_mode(gtk::SelectionMode::None);
    list.append(&strength);
    for row in [&transparent, &oversized, &isolated] {
        list.append(row);
    }

    let run = gtk::Button::new();
    run.set_child(Some(
        &adw::ButtonContent::builder()
            .icon_name("edit-find-symbolic")
            .label("Find Floaters")
            .build(),
    ));
    run.add_css_class("suggested-action");
    run.add_css_class("pill");

    let hint = gtk::Label::new(Some(
        "Flagged splats are selected and highlighted — nothing is removed until you press Delete.",
    ));
    hint.add_css_class("caption");
    hint.add_css_class("dim-label");
    hint.set_wrap(true);
    hint.set_max_width_chars(34);
    hint.set_xalign(0.0);

    let content = gtk::Box::new(gtk::Orientation::Vertical, 12);
    content.set_margin_top(12);
    content.set_margin_bottom(12);
    content.set_margin_start(12);
    content.set_margin_end(12);
    content.append(&list);
    content.append(&hint);
    content.append(&run);

    let popover = gtk::Popover::builder().child(&content).build();
    let button = gtk::MenuButton::builder()
        .icon_name("edit-clear-all-symbolic")
        .tooltip_text("Auto-clean floaters")
        .popover(&popover)
        .build();

    run.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        popover,
        #[weak]
        strength,
        #[weak]
        transparent,
        #[weak]
        oversized,
        #[weak]
        isolated,
        move |_| {
            let preset = CleanupSettings::preset(match strength.selected() {
                0 => Strength::Gentle,
                2 => Strength::Aggressive,
                _ => Strength::Balanced,
            });
            let settings = CleanupSettings {
                opacity_below: transparent
                    .is_active()
                    .then_some(preset.opacity_below)
                    .flatten(),
                scale_above_median: oversized
                    .is_active()
                    .then_some(preset.scale_above_median)
                    .flatten(),
                isolation: isolated.is_active().then_some(preset.isolation).flatten(),
            };
            popover.popdown();
            if !settings.any_enabled() {
                win.show_toast("Turn on at least one cleanup pass");
                return;
            }
            win.run_auto_cleanup(settings);
        }
    ));

    button
}

fn cleanup_progress_strip() -> (gtk::Revealer, gtk::ProgressBar, gtk::Label) {
    let spinner = adw::Spinner::new();
    spinner.set_size_request(16, 16);

    let label = gtk::Label::new(None);
    label.set_xalign(0.0);
    label.set_ellipsize(gtk::pango::EllipsizeMode::End);

    let bar = gtk::ProgressBar::new();
    bar.set_show_text(true);
    bar.set_valign(gtk::Align::Center);
    bar.set_hexpand(true);

    let row = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    row.set_margin_top(6);
    row.set_margin_bottom(6);
    row.set_margin_start(12);
    row.set_margin_end(12);
    row.append(&spinner);
    row.append(&label);
    row.append(&bar);

    let revealer = gtk::Revealer::builder()
        .transition_type(gtk::RevealerTransitionType::SlideDown)
        .transition_duration(150)
        .reveal_child(false)
        .child(&row)
        .build();
    (revealer, bar, label)
}

fn refresh_camera_path(win: &crate::window::Window) {
    let viewport = win.viewport();
    let aspect = (viewport.width().max(1) as f32) / (viewport.height().max(1) as f32);
    let lines = match win.timeline_slot().borrow().as_ref() {
        Some(timeline) => timeline.track().overlay_lines(aspect),
        None => Vec::new(),
    };
    viewport.set_camera_path(lines);
}

fn timeline_bottom_bar(win: &crate::window::Window) -> (gtk::Revealer, crate::timeline::Timeline) {
    let timeline = crate::timeline::Timeline::new();
    timeline.set_track(win.camera_state().track);
    timeline.set_effects(win.camera_state().effects);

    timeline.connect_effects_changed(clone!(
        #[weak]
        win,
        move |active| win.viewport().set_effects(active)
    ));

    timeline.connect_live_rig(clone!(
        #[weak]
        win,
        #[upgrade_or]
        None,
        move || Some(win.viewport().rig())
    ));
    timeline.connect_camera(clone!(
        #[weak]
        win,
        move |rig| win.viewport().set_rig(rig)
    ));
    timeline.connect_changed(clone!(
        #[weak]
        win,
        move || {
            win.save_camera_state();
            refresh_camera_path(&win);
        }
    ));
    timeline.connect_geometry_changed(clone!(
        #[weak]
        win,
        move || refresh_camera_path(&win)
    ));
    timeline.connect_render(clone!(
        #[weak]
        win,
        move || {
            let (track, effects) = win
                .timeline_slot()
                .borrow()
                .as_ref()
                .map(|timeline| (timeline.track(), timeline.effects()))
                .unwrap_or_default();
            crate::render_job::present(&win, track, effects);
        }
    ));

    win.viewport().connect_camera_moved(clone!(
        #[weak]
        win,
        move || {
            if let Some(timeline) = win.timeline_slot().borrow().as_ref() {
                timeline.stop();
            }
        }
    ));

    *win.timeline_slot().borrow_mut() = Some(timeline.clone());
    refresh_camera_path(win);

    let revealer = gtk::Revealer::builder()
        .transition_type(gtk::RevealerTransitionType::SlideUp)
        .reveal_child(false)
        .child(&timeline)
        .build();

    #[cfg(debug_assertions)]
    if std::env::var_os("OPENGAUSSIAN_AUTORUN_EFFECTS").is_some() {
        revealer.set_reveal_child(true);
        timeline.debug_demo_effects();
    }

    (revealer, timeline)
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

    let header = adw::HeaderBar::new();
    header.set_show_title(false);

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

    let auto_clean = auto_clean_button(win);
    header.pack_start(&auto_clean);

    let (progress, progress_bar, progress_label) = cleanup_progress_strip();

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

    header.pack_end(&crate::grading::grading_button(win));

    let (timeline_bar, _timeline) = timeline_bottom_bar(win);
    let timeline_toggle = gtk::ToggleButton::new();
    timeline_toggle.set_icon_name("camera-video-symbolic");
    timeline_toggle.set_tooltip_text(Some("Camera animation timeline"));
    timeline_toggle.connect_toggled(clone!(
        #[weak]
        timeline_bar,
        #[weak]
        win,
        move |btn| {
            timeline_bar.set_reveal_child(btn.is_active());
            if !btn.is_active()
                && let Some(timeline) = win.timeline_slot().borrow().as_ref()
            {
                timeline.stop();
            }
        }
    ));
    header.pack_end(&timeline_toggle);

    let progress_strip = progress.clone();
    let bar = CleanupBar {
        tools,
        auto_clean,
        progress,
        progress_bar,
        progress_label,
        invert,
        deselect,
        undo,
        delete,
    };
    bar.refresh(win);
    *win.imp().cleanup_bar.borrow_mut() = Some(bar);

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.add_top_bar(&progress_strip);
    let content = gtk::Box::new(gtk::Orientation::Vertical, 0);
    let viewport = win.viewport();
    viewport.set_vexpand(true);
    content.append(&viewport);
    content.append(&timeline_bar);
    toolbar.set_content(Some(&content));

    let window = adw::Window::builder()
        .title("3D View")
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
        gtk::ShortcutTrigger::parse_string("space"),
        Some(gtk::CallbackAction::new(clone!(
            #[weak]
            win,
            #[upgrade_or]
            glib::Propagation::Proceed,
            move |_, _| {
                let Some(timeline) = win.timeline_slot().borrow().clone() else {
                    return glib::Propagation::Proceed;
                };
                timeline.toggle_playback();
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
            if let Some(parent) = win.viewport().parent().and_downcast::<gtk::Box>() {
                parent.remove(&win.viewport());
            }
            if let Some(toolbar) = window.content().and_downcast::<adw::ToolbarView>() {
                toolbar.set_content(gtk::Widget::NONE);
            }
            if let Some(timeline) = win.timeline_slot().borrow_mut().take() {
                timeline.stop();
            }
            win.viewport().set_camera_path(Vec::new());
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
