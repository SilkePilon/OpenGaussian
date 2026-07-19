use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_viewer::grade::{Grade, Wheel};

use crate::window::Window;

pub fn grading_button(win: &Window) -> gtk::MenuButton {
    let button = gtk::MenuButton::new();
    button.set_icon_name("color-select-symbolic");
    button.set_tooltip_text(Some("Colour grading"));
    button.set_popover(Some(&grading_popover(win)));
    button
}

fn grading_popover(win: &Window) -> gtk::Popover {
    let content = gtk::Box::new(gtk::Orientation::Vertical, 12);
    content.set_margin_top(12);
    content.set_margin_bottom(12);
    content.set_margin_start(12);
    content.set_margin_end(12);
    content.set_size_request(340, -1);

    let grade = win.viewport().grade();

    let basics = group("Image");
    basics.add(&slider_row(
        win,
        "Exposure",
        "EV",
        (-3.0, 3.0, 0.05),
        f64::from(grade.exposure_ev),
        |g, v| g.exposure_ev = v as f32,
    ));
    basics.add(&slider_row(
        win,
        "Contrast",
        "",
        (0.0, 2.0, 0.01),
        f64::from(grade.contrast),
        |g, v| g.contrast = v as f32,
    ));
    basics.add(&slider_row(
        win,
        "Saturation",
        "",
        (0.0, 2.0, 0.01),
        f64::from(grade.saturation),
        |g, v| g.saturation = v as f32,
    ));
    basics.add(&slider_row(
        win,
        "Temperature",
        "cool ↔ warm",
        (-1.0, 1.0, 0.01),
        f64::from(grade.temperature),
        |g, v| g.temperature = v as f32,
    ));
    basics.add(&slider_row(
        win,
        "Tint",
        "green ↔ magenta",
        (-1.0, 1.0, 0.01),
        f64::from(grade.tint),
        |g, v| g.tint = v as f32,
    ));
    content.append(&basics);

    let ranges = group("Shadows, Midtones, Highlights");
    for (title, get, set) in wheel_accessors() {
        ranges.add(&wheel_row(win, title, get, set));
    }
    content.append(&ranges);

    let output = group("Output");

    let tone = adw::SwitchRow::builder()
        .title("Filmic tone map")
        .subtitle("ACES curve — rolls off bright areas instead of clipping them")
        .active(grade.tone_map)
        .build();
    tone.connect_active_notify(clone!(
        #[weak]
        win,
        move |row| {
            let active = row.is_active();
            update(&win, move |g| g.tone_map = active);
        }
    ));
    output.add(&tone);

    let background = adw::ActionRow::builder()
        .title("Background")
        .subtitle("Shown where nothing is rendered; transparent keeps alpha in PNGs")
        .build();
    let color =
        gtk::ColorDialogButton::new(Some(gtk::ColorDialog::builder().with_alpha(true).build()));
    color.set_valign(gtk::Align::Center);
    color.set_rgba(&rgba(grade.background));
    color.connect_rgba_notify(clone!(
        #[weak]
        win,
        move |button| {
            let c = button.rgba();
            let value = [c.red(), c.green(), c.blue(), c.alpha()];
            update(&win, move |g| g.background = value);
        }
    ));
    background.add_suffix(&color);
    output.add(&background);
    content.append(&output);

    let reset = gtk::Button::with_label("Reset Grading");
    reset.add_css_class("flat");
    reset.connect_clicked(clone!(
        #[weak]
        win,
        move |button| {
            update(&win, |g| *g = Grade::default());
            if let Some(popover) = button
                .ancestor(gtk::Popover::static_type())
                .and_downcast::<gtk::Popover>()
            {
                popover.set_child(Some(&grading_popover(&win).child().expect("content")));
            }
        }
    ));
    content.append(&reset);

    let scroller = gtk::ScrolledWindow::builder()
        .propagate_natural_height(true)
        .max_content_height(560)
        .hscrollbar_policy(gtk::PolicyType::Never)
        .child(&content)
        .build();

    gtk::Popover::builder().child(&scroller).build()
}

type WheelGet = fn(&Grade) -> Wheel;
type WheelSet = fn(&mut Grade, Wheel);

fn wheel_accessors() -> [(&'static str, WheelGet, WheelSet); 3] {
    [
        (
            "Shadows",
            (|g| g.shadows) as WheelGet,
            (|g, w| g.shadows = w) as WheelSet,
        ),
        ("Midtones", |g| g.midtones, |g, w| g.midtones = w),
        ("Highlights", |g| g.highlights, |g, w| g.highlights = w),
    ]
}

fn group(title: &str) -> adw::PreferencesGroup {
    adw::PreferencesGroup::builder().title(title).build()
}

fn slider_row(
    win: &Window,
    title: &str,
    subtitle: &str,
    range: (f64, f64, f64),
    value: f64,
    set: fn(&mut Grade, f64),
) -> adw::ActionRow {
    let (min, max, step) = range;
    let row = adw::ActionRow::builder().title(title).build();
    if !subtitle.is_empty() {
        row.set_subtitle(subtitle);
    }
    let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, min, max, step);
    scale.set_value(value);
    scale.set_size_request(160, -1);
    scale.set_valign(gtk::Align::Center);
    scale.set_draw_value(false);
    let neutral = if min < 0.0 {
        0.0
    } else {
        1.0f64.clamp(min, max)
    };
    scale.add_mark(neutral, gtk::PositionType::Bottom, None);
    scale.connect_value_changed(clone!(
        #[weak]
        win,
        move |scale| {
            let v = scale.value();
            update(&win, move |g| set(g, v));
        }
    ));
    row.add_suffix(&scale);
    row
}

fn wheel_row(win: &Window, title: &str, get: WheelGet, set: WheelSet) -> adw::ExpanderRow {
    let current = get(&win.viewport().grade());
    let row = adw::ExpanderRow::builder().title(title).build();

    let level = adw::ActionRow::builder().title("Level").build();
    let level_scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, -1.0, 1.0, 0.01);
    level_scale.set_value(f64::from(current.level));
    level_scale.set_size_request(160, -1);
    level_scale.set_valign(gtk::Align::Center);
    level_scale.set_draw_value(false);
    level_scale.add_mark(0.0, gtk::PositionType::Bottom, None);
    level_scale.connect_value_changed(clone!(
        #[weak]
        win,
        move |scale| {
            let v = scale.value() as f32;
            update(&win, move |g| {
                let mut wheel = get(g);
                wheel.level = v;
                set(g, wheel);
            });
        }
    ));
    level.add_suffix(&level_scale);
    row.add_row(&level);

    let tint = adw::ActionRow::builder().title("Colour").build();
    let color = gtk::ColorDialogButton::new(Some(gtk::ColorDialog::new()));
    color.set_valign(gtk::Align::Center);
    color.set_rgba(&rgba([
        current.color[0],
        current.color[1],
        current.color[2],
        1.0,
    ]));
    color.connect_rgba_notify(clone!(
        #[weak]
        win,
        move |button| {
            let c = button.rgba();
            let value = [c.red(), c.green(), c.blue()];
            update(&win, move |g| {
                let mut wheel = get(g);
                wheel.color = value;
                set(g, wheel);
            });
        }
    ));
    tint.add_suffix(&color);
    row.add_row(&tint);

    let strength = adw::ActionRow::builder()
        .title("Strength")
        .subtitle("How hard the colour is pushed into this range")
        .build();
    let strength_scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, 1.0, 0.01);
    strength_scale.set_value(f64::from(current.strength));
    strength_scale.set_size_request(160, -1);
    strength_scale.set_valign(gtk::Align::Center);
    strength_scale.set_draw_value(false);
    strength_scale.connect_value_changed(clone!(
        #[weak]
        win,
        move |scale| {
            let v = scale.value() as f32;
            update(&win, move |g| {
                let mut wheel = get(g);
                wheel.strength = v;
                set(g, wheel);
            });
        }
    ));
    strength.add_suffix(&strength_scale);
    row.add_row(&strength);

    row
}

fn rgba(c: [f32; 4]) -> gtk::gdk::RGBA {
    gtk::gdk::RGBA::new(c[0], c[1], c[2], c[3])
}

fn update(win: &Window, f: impl FnOnce(&mut Grade)) {
    let mut grade = win.viewport().grade();
    f(&mut grade);
    win.viewport().set_grade(grade);
    win.save_camera_state();
}
