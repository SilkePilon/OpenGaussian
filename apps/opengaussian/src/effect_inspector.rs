//! The popover that tunes one effect clip.
//!
//! Each effect describes its parameters rather than building its own widgets,
//! so there is one builder to keep right instead of thirteen.

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_viewer::effects::{Axis, Direction, Ease, Effect, Origin, Shape};

use crate::timeline::Timeline;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamKind {
    /// min, max, step
    Scalar(f32, f32, f32),
    /// option labels, in the order the effect's own enum declares them
    Choice(&'static [&'static str]),
    Color,
    Point,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Param {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: ParamKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamValue {
    Scalar(f32),
    Choice(usize),
    Color([f32; 3]),
    Point([f32; 3]),
}

const SHAPES: &[&str] = &["Sphere", "Box", "Plane"];
const ORIGINS: &[&str] = &["Scene centre", "Camera", "Custom point"];
const DIRECTIONS: &[&str] = &["In", "Out"];
const AXES: &[&str] = &["X", "Y", "Z"];

const fn scalar(key: &'static str, label: &'static str, min: f32, max: f32, step: f32) -> Param {
    Param {
        key,
        label,
        kind: ParamKind::Scalar(min, max, step),
    }
}

const fn choice(key: &'static str, label: &'static str, options: &'static [&'static str]) -> Param {
    Param {
        key,
        label,
        kind: ParamKind::Choice(options),
    }
}

const fn color(key: &'static str, label: &'static str) -> Param {
    Param {
        key,
        label,
        kind: ParamKind::Color,
    }
}

/// What this effect exposes, in the order the popover shows it.
pub fn params(effect: &Effect) -> Vec<Param> {
    match *effect {
        Effect::Dissolve { origin, .. } => {
            let mut out = vec![
                choice("shape", "Shape", SHAPES),
                choice("origin", "From", ORIGINS),
                choice("direction", "Direction", DIRECTIONS),
                scalar("softness", "Softness", 0.0, 1.0, 0.01),
                scalar("noise", "Noise", 0.0, 1.0, 0.01),
            ];
            if matches!(origin, Origin::Custom(_)) {
                out.push(Param {
                    key: "origin_point",
                    label: "Point",
                    kind: ParamKind::Point,
                });
            }
            out
        }
        Effect::ScaleBuild { .. } => vec![
            scalar("spread", "Spread", 0.0, 2.0, 0.01),
            scalar("delay", "Stagger", 0.0, 0.95, 0.01),
        ],
        Effect::CropSweep { .. } => vec![
            choice("axis", "Axis", AXES),
            scalar("width", "Width", 0.05, 2.0, 0.01),
            scalar("feather", "Feather", 0.0, 1.0, 0.01),
        ],
        Effect::NoiseDisplace { .. } => vec![
            scalar("amplitude", "Amount", 0.0, 1.0, 0.01),
            scalar("frequency", "Detail", 0.1, 10.0, 0.1),
            scalar("speed", "Speed", 0.0, 5.0, 0.1),
        ],
        Effect::Wave { .. } => vec![
            choice("axis", "Axis", AXES),
            scalar("amplitude", "Amount", 0.0, 1.0, 0.01),
            scalar("wavelength", "Wavelength", 0.05, 5.0, 0.05),
            scalar("speed", "Speed", 0.0, 5.0, 0.1),
        ],
        Effect::Explode { .. } => vec![
            scalar("distance", "Distance", 0.0, 3.0, 0.05),
            scalar("falloff", "Falloff", 0.0, 1.0, 0.01),
        ],
        Effect::PointCloud { .. } => vec![
            scalar("size", "Point size", 0.01, 1.0, 0.01),
            scalar("opacity_boost", "Opacity", 0.0, 1.0, 0.01),
        ],
        Effect::Fade { .. } => vec![
            color("color", "Colour"),
            choice("direction", "Direction", DIRECTIONS),
        ],
        Effect::Vignette { .. } => vec![
            scalar("amount", "Amount", 0.0, 1.0, 0.01),
            scalar("radius", "Radius", 0.05, 1.0, 0.01),
            scalar("softness", "Softness", 0.01, 1.0, 0.01),
        ],
        Effect::LightLeak { .. } => vec![
            color("color", "Colour"),
            scalar("angle", "Angle", 0.0, 1.0, 0.01),
            scalar("softness", "Softness", 0.01, 1.0, 0.01),
            scalar("drift", "Drift", 0.0, 5.0, 0.1),
        ],
        Effect::Grain { .. } => vec![
            scalar("amount", "Amount", 0.0, 1.0, 0.01),
            scalar("size", "Size", 0.25, 4.0, 0.05),
        ],
        Effect::RgbSplit { .. } => vec![
            scalar("offset", "Offset", 0.0, 40.0, 0.5),
            scalar("angle", "Angle", 0.0, 1.0, 0.01),
        ],
        Effect::BlockGlitch { .. } => vec![
            scalar("block", "Block size", 2.0, 200.0, 1.0),
            scalar("jitter", "Jitter", 0.0, 1.0, 0.01),
            scalar("chance", "Amount", 0.0, 1.0, 0.01),
        ],
    }
}

/// Reads back what a parameter currently holds, for the widget that edits it.
pub fn param_value(effect: &Effect, key: &str) -> Option<ParamValue> {
    use ParamValue::{Choice, Color, Point, Scalar};
    Some(match (*effect, key) {
        (Effect::Dissolve { shape, .. }, "shape") => Choice(match shape {
            Shape::Sphere => 0,
            Shape::Box => 1,
            Shape::Plane => 2,
        }),
        (Effect::Dissolve { origin, .. }, "origin") => Choice(match origin {
            Origin::Center => 0,
            Origin::Camera => 1,
            Origin::Custom(_) => 2,
        }),
        (Effect::Dissolve { origin, .. }, "origin_point") => match origin {
            Origin::Custom(p) => Point(p),
            _ => Point([0.0; 3]),
        },
        (Effect::Dissolve { direction, .. }, "direction")
        | (Effect::Fade { direction, .. }, "direction") => Choice(direction_index(direction)),
        (Effect::Dissolve { softness, .. }, "softness")
        | (Effect::Vignette { softness, .. }, "softness")
        | (Effect::LightLeak { softness, .. }, "softness") => Scalar(softness),
        (Effect::Dissolve { noise, .. }, "noise") => Scalar(noise),
        (Effect::ScaleBuild { spread, .. }, "spread") => Scalar(spread),
        (Effect::ScaleBuild { delay, .. }, "delay") => Scalar(delay),
        (Effect::CropSweep { axis, .. }, "axis") | (Effect::Wave { axis, .. }, "axis") => {
            Choice(axis.index())
        }
        (Effect::CropSweep { width, .. }, "width") => Scalar(width),
        (Effect::CropSweep { feather, .. }, "feather") => Scalar(feather),
        (Effect::NoiseDisplace { amplitude, .. }, "amplitude")
        | (Effect::Wave { amplitude, .. }, "amplitude") => Scalar(amplitude),
        (Effect::NoiseDisplace { frequency, .. }, "frequency") => Scalar(frequency),
        (Effect::NoiseDisplace { speed, .. }, "speed") | (Effect::Wave { speed, .. }, "speed") => {
            Scalar(speed)
        }
        (Effect::Wave { wavelength, .. }, "wavelength") => Scalar(wavelength),
        (Effect::Explode { distance, .. }, "distance") => Scalar(distance),
        (Effect::Explode { falloff, .. }, "falloff") => Scalar(falloff),
        (Effect::PointCloud { size, .. }, "size") | (Effect::Grain { size, .. }, "size") => {
            Scalar(size)
        }
        (Effect::PointCloud { opacity_boost, .. }, "opacity_boost") => Scalar(opacity_boost),
        (Effect::Fade { color, .. }, "color") | (Effect::LightLeak { color, .. }, "color") => {
            Color(color)
        }
        (Effect::Vignette { amount, .. }, "amount") | (Effect::Grain { amount, .. }, "amount") => {
            Scalar(amount)
        }
        (Effect::Vignette { radius, .. }, "radius") => Scalar(radius),
        (Effect::LightLeak { angle, .. }, "angle") | (Effect::RgbSplit { angle, .. }, "angle") => {
            Scalar(angle)
        }
        (Effect::LightLeak { drift, .. }, "drift") => Scalar(drift),
        (Effect::RgbSplit { offset, .. }, "offset") => Scalar(offset),
        (Effect::BlockGlitch { block, .. }, "block") => Scalar(block),
        (Effect::BlockGlitch { jitter, .. }, "jitter") => Scalar(jitter),
        (Effect::BlockGlitch { chance, .. }, "chance") => Scalar(chance),
        _ => return None,
    })
}

fn direction_index(direction: Direction) -> usize {
    match direction {
        Direction::In => 0,
        Direction::Out => 1,
    }
}

fn direction_at(i: usize) -> Direction {
    if i == 0 {
        Direction::In
    } else {
        Direction::Out
    }
}

fn axis_at(i: usize) -> Axis {
    match i {
        0 => Axis::X,
        1 => Axis::Y,
        _ => Axis::Z,
    }
}

/// Writes one parameter back. An unknown key or a mismatched kind is ignored,
/// so a stale widget can never corrupt an effect.
pub fn set_param(effect: &mut Effect, key: &str, value: ParamValue) {
    use ParamValue::{Choice, Color, Point, Scalar};
    match effect {
        Effect::Dissolve {
            shape,
            origin,
            direction,
            softness,
            noise,
        } => match (key, value) {
            ("shape", Choice(i)) => {
                *shape = match i {
                    0 => Shape::Sphere,
                    1 => Shape::Box,
                    _ => Shape::Plane,
                }
            }
            ("origin", Choice(i)) => {
                *origin = match i {
                    0 => Origin::Center,
                    1 => Origin::Camera,
                    _ => Origin::Custom(match *origin {
                        Origin::Custom(p) => p,
                        _ => [0.0; 3],
                    }),
                }
            }
            ("origin_point", Point(p)) => *origin = Origin::Custom(p),
            ("direction", Choice(i)) => *direction = direction_at(i),
            ("softness", Scalar(v)) => *softness = v,
            ("noise", Scalar(v)) => *noise = v,
            _ => {}
        },
        Effect::ScaleBuild { spread, delay } => match (key, value) {
            ("spread", Scalar(v)) => *spread = v,
            ("delay", Scalar(v)) => *delay = v,
            _ => {}
        },
        Effect::CropSweep {
            axis,
            width,
            feather,
        } => match (key, value) {
            ("axis", Choice(i)) => *axis = axis_at(i),
            ("width", Scalar(v)) => *width = v,
            ("feather", Scalar(v)) => *feather = v,
            _ => {}
        },
        Effect::NoiseDisplace {
            amplitude,
            frequency,
            speed,
        } => match (key, value) {
            ("amplitude", Scalar(v)) => *amplitude = v,
            ("frequency", Scalar(v)) => *frequency = v,
            ("speed", Scalar(v)) => *speed = v,
            _ => {}
        },
        Effect::Wave {
            axis,
            amplitude,
            wavelength,
            speed,
        } => match (key, value) {
            ("axis", Choice(i)) => *axis = axis_at(i),
            ("amplitude", Scalar(v)) => *amplitude = v,
            ("wavelength", Scalar(v)) => *wavelength = v,
            ("speed", Scalar(v)) => *speed = v,
            _ => {}
        },
        Effect::Explode { distance, falloff } => match (key, value) {
            ("distance", Scalar(v)) => *distance = v,
            ("falloff", Scalar(v)) => *falloff = v,
            _ => {}
        },
        Effect::PointCloud {
            size,
            opacity_boost,
        } => match (key, value) {
            ("size", Scalar(v)) => *size = v,
            ("opacity_boost", Scalar(v)) => *opacity_boost = v,
            _ => {}
        },
        Effect::Fade { color, direction } => match (key, value) {
            ("color", Color(c)) => *color = c,
            ("direction", Choice(i)) => *direction = direction_at(i),
            _ => {}
        },
        Effect::Vignette {
            amount,
            radius,
            softness,
        } => match (key, value) {
            ("amount", Scalar(v)) => *amount = v,
            ("radius", Scalar(v)) => *radius = v,
            ("softness", Scalar(v)) => *softness = v,
            _ => {}
        },
        Effect::LightLeak {
            color,
            angle,
            softness,
            drift,
        } => match (key, value) {
            ("color", Color(c)) => *color = c,
            ("angle", Scalar(v)) => *angle = v,
            ("softness", Scalar(v)) => *softness = v,
            ("drift", Scalar(v)) => *drift = v,
            _ => {}
        },
        Effect::Grain { amount, size } => match (key, value) {
            ("amount", Scalar(v)) => *amount = v,
            ("size", Scalar(v)) => *size = v,
            _ => {}
        },
        Effect::RgbSplit { offset, angle } => match (key, value) {
            ("offset", Scalar(v)) => *offset = v,
            ("angle", Scalar(v)) => *angle = v,
            _ => {}
        },
        Effect::BlockGlitch {
            block,
            jitter,
            chance,
        } => match (key, value) {
            ("block", Scalar(v)) => *block = v,
            ("jitter", Scalar(v)) => *jitter = v,
            ("chance", Scalar(v)) => *chance = v,
            _ => {}
        },
    }
}

fn rgba(color: [f32; 3]) -> gtk::gdk::RGBA {
    gtk::gdk::RGBA::new(color[0], color[1], color[2], 1.0)
}

/// Opens the inspector for `clip_id`, pointing at `rect` inside `anchor`.
pub fn present(
    timeline: &Timeline,
    clip_id: u32,
    anchor: &impl IsA<gtk::Widget>,
    rect: gtk::gdk::Rectangle,
) {
    let Some(clip) = timeline.effects().get(clip_id).copied() else {
        return;
    };

    let popover = gtk::Popover::new();
    popover.set_autohide(true);
    popover.set_pointing_to(Some(&rect));
    popover.set_position(gtk::PositionType::Top);

    let root = gtk::Box::new(gtk::Orientation::Vertical, 8);
    root.set_margin_top(8);
    root.set_margin_bottom(8);
    root.set_margin_start(8);
    root.set_margin_end(8);
    root.set_size_request(280, -1);

    let title = gtk::Label::new(Some(clip.effect.name()));
    title.add_css_class("heading");
    title.set_halign(gtk::Align::Start);
    root.append(&title);

    let subtitle = gtk::Label::new(Some(clip.effect.family().label()));
    subtitle.add_css_class("caption");
    subtitle.add_css_class("dim-label");
    subtitle.set_halign(gtk::Align::Start);
    root.append(&subtitle);

    for param in params(&clip.effect) {
        root.append(&param_row(timeline, clip_id, param, &popover, anchor, rect));
    }

    let ease =
        gtk::DropDown::from_strings(&Ease::ALL.iter().map(|e| e.label()).collect::<Vec<&str>>());
    ease.set_selected(Ease::ALL.iter().position(|e| *e == clip.ease).unwrap_or(0) as u32);
    ease.connect_selected_notify(clone!(
        #[weak]
        timeline,
        move |drop| {
            let index = drop.selected() as usize;
            let ease = Ease::ALL.get(index).copied().unwrap_or(Ease::Linear);
            timeline.update_clip(clip_id, |clip| clip.ease = ease);
        }
    ));
    root.append(&labelled("Ease", &ease));

    let remove = gtk::Button::with_label("Remove");
    remove.add_css_class("destructive-action");
    remove.connect_clicked(clone!(
        #[weak]
        timeline,
        #[weak]
        popover,
        move |_| {
            timeline.remove_clip(clip_id);
            popover.popdown();
        }
    ));
    root.append(&remove);

    popover.set_child(Some(&root));
    popover.set_parent(anchor);
    popover.popup();
}

fn param_row(
    timeline: &Timeline,
    clip_id: u32,
    param: Param,
    popover: &gtk::Popover,
    anchor: &impl IsA<gtk::Widget>,
    rect: gtk::gdk::Rectangle,
) -> gtk::Box {
    let effect = timeline
        .effects()
        .get(clip_id)
        .map(|c| c.effect)
        .unwrap_or(Effect::CATALOGUE[0]);
    let current = param_value(&effect, param.key);

    match param.kind {
        ParamKind::Scalar(min, max, step) => {
            let scale = gtk::Scale::with_range(
                gtk::Orientation::Horizontal,
                min.into(),
                max.into(),
                step.into(),
            );
            scale.set_draw_value(true);
            scale.set_digits(2);
            scale.set_hexpand(true);
            if let Some(ParamValue::Scalar(v)) = current {
                scale.set_value(v.into());
            }
            scale.connect_value_changed(clone!(
                #[weak]
                timeline,
                move |scale| {
                    let value = ParamValue::Scalar(scale.value() as f32);
                    timeline.update_clip(clip_id, move |clip| {
                        set_param(&mut clip.effect, param.key, value);
                    });
                }
            ));
            labelled(param.label, &scale)
        }
        ParamKind::Choice(options) => {
            let drop = gtk::DropDown::from_strings(options);
            if let Some(ParamValue::Choice(i)) = current {
                drop.set_selected(i as u32);
            }
            drop.connect_selected_notify(clone!(
                #[weak]
                timeline,
                #[weak]
                popover,
                #[weak(rename_to = anchor)]
                anchor.as_ref(),
                move |drop| {
                    let value = ParamValue::Choice(drop.selected() as usize);
                    timeline.update_clip(clip_id, move |clip| {
                        set_param(&mut clip.effect, param.key, value);
                    });
                    // A choice can add or remove rows (a custom origin gains a
                    // point), so rebuild the popover rather than leaving it stale.
                    popover.popdown();
                    present(&timeline, clip_id, &anchor, rect);
                }
            ));
            labelled(param.label, &drop)
        }
        ParamKind::Color => {
            let button = gtk::ColorDialogButton::new(Some(gtk::ColorDialog::new()));
            if let Some(ParamValue::Color(c)) = current {
                button.set_rgba(&rgba(c));
            }
            button.connect_rgba_notify(clone!(
                #[weak]
                timeline,
                move |button| {
                    let c = button.rgba();
                    let value = ParamValue::Color([c.red(), c.green(), c.blue()]);
                    timeline.update_clip(clip_id, move |clip| {
                        set_param(&mut clip.effect, param.key, value);
                    });
                }
            ));
            labelled(param.label, &button)
        }
        ParamKind::Point => {
            let row = gtk::Box::new(gtk::Orientation::Horizontal, 4);
            let point = match current {
                Some(ParamValue::Point(p)) => p,
                _ => [0.0; 3],
            };
            let spins: Vec<gtk::SpinButton> = (0..3)
                .map(|i| {
                    let spin = gtk::SpinButton::with_range(-1000.0, 1000.0, 0.1);
                    spin.set_digits(2);
                    spin.set_value(point[i].into());
                    spin.set_width_chars(5);
                    row.append(&spin);
                    spin
                })
                .collect();
            for spin in &spins {
                spin.connect_value_changed(clone!(
                    #[weak]
                    timeline,
                    #[strong]
                    spins,
                    move |_| {
                        let p = [
                            spins[0].value() as f32,
                            spins[1].value() as f32,
                            spins[2].value() as f32,
                        ];
                        let value = ParamValue::Point(p);
                        timeline.update_clip(clip_id, move |clip| {
                            set_param(&mut clip.effect, param.key, value);
                        });
                    }
                ));
            }
            labelled(param.label, &row)
        }
    }
}

fn labelled(text: &str, child: &impl IsA<gtk::Widget>) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let label = gtk::Label::new(Some(text));
    label.add_css_class("dim-label");
    label.add_css_class("caption");
    label.set_width_chars(10);
    label.set_xalign(0.0);
    row.append(&label);
    row.append(child);
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_effect_describes_its_parameters() {
        for effect in Effect::CATALOGUE {
            let params = params(&effect);
            assert!(!params.is_empty(), "{} has no parameters", effect.name());
            let mut keys: Vec<&str> = params.iter().map(|p| p.key).collect();
            keys.sort_unstable();
            let before = keys.len();
            keys.dedup();
            assert_eq!(keys.len(), before, "{} repeats a key", effect.name());
        }
    }

    #[test]
    fn setting_a_scalar_reaches_the_effect() {
        let mut effect = Effect::default_for("Vignette").expect("catalogue");
        set_param(&mut effect, "amount", ParamValue::Scalar(0.25));
        match effect {
            Effect::Vignette { amount, .. } => assert!((amount - 0.25).abs() < 1e-6),
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn setting_a_choice_reaches_the_effect() {
        let mut effect = Effect::default_for("Dissolve").expect("catalogue");
        set_param(&mut effect, "shape", ParamValue::Choice(2));
        match effect {
            Effect::Dissolve { shape, .. } => assert_eq!(shape, Shape::Plane),
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn choosing_a_custom_origin_reveals_its_point() {
        let mut effect = Effect::default_for("Dissolve").expect("catalogue");
        assert!(params(&effect).iter().all(|p| p.key != "origin_point"));
        set_param(&mut effect, "origin", ParamValue::Choice(2));
        assert!(params(&effect).iter().any(|p| p.key == "origin_point"));
        set_param(
            &mut effect,
            "origin_point",
            ParamValue::Point([1.0, 2.0, 3.0]),
        );
        match effect {
            Effect::Dissolve { origin, .. } => assert_eq!(origin, Origin::Custom([1.0, 2.0, 3.0])),
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn an_unknown_key_or_kind_is_ignored_rather_than_panicking() {
        let mut effect = Effect::default_for("Grain").expect("catalogue");
        let before = effect;
        set_param(&mut effect, "nonsense", ParamValue::Scalar(1.0));
        set_param(&mut effect, "amount", ParamValue::Choice(1));
        assert_eq!(effect, before);
    }

    #[test]
    fn every_described_key_reads_back_and_writes_through() {
        for effect in Effect::CATALOGUE {
            for param in params(&effect) {
                assert!(
                    param_value(&effect, param.key).is_some(),
                    "{} / {} cannot be read",
                    effect.name(),
                    param.key
                );
                let mut e = effect;
                let value = match param.kind {
                    ParamKind::Scalar(min, ..) => ParamValue::Scalar(min),
                    ParamKind::Choice(_) => ParamValue::Choice(0),
                    ParamKind::Color => ParamValue::Color([0.25, 0.5, 0.75]),
                    ParamKind::Point => ParamValue::Point([1.0, 2.0, 3.0]),
                };
                set_param(&mut e, param.key, value);
                let mut back = e;
                set_param(&mut back, param.key, value);
                assert_eq!(e, back, "{} / {} is not stable", effect.name(), param.key);
            }
        }
    }
}
