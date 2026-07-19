//! The "Add Effect" popover: the catalogue, grouped by family, and the rule for
//! where a freshly chosen effect lands.

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_viewer::effects::{Ease, Effect, EffectClip, EffectTrack, Family, MIN_CLIP_S};

use super::Timeline;

/// How long a new clip is, unless the timeline is shorter than that.
pub const DEFAULT_CLIP_S: f32 = 1.5;

/// Where a freshly added clip goes: at the playhead, pulled back onto the
/// timeline if it would overhang, on the first lane with room.
pub fn placement(track: &EffectTrack, playhead: f32, duration_s: f32) -> Option<(f32, f32, u8)> {
    let len = DEFAULT_CLIP_S.min(duration_s).max(MIN_CLIP_S);
    let start = playhead.clamp(0.0, (duration_s - len).max(0.0));
    let end = start + len;
    track.free_lane(start, end).map(|lane| (start, end, lane))
}

/// Opens the catalogue over `anchor`.
pub fn present(timeline: &Timeline, anchor: &impl IsA<gtk::Widget>) {
    let popover = gtk::Popover::new();
    popover.set_autohide(true);

    let root = gtk::Box::new(gtk::Orientation::Vertical, 12);
    root.set_margin_top(6);
    root.set_margin_bottom(6);
    root.set_margin_start(6);
    root.set_margin_end(6);
    root.set_hexpand(true);

    let notice = gtk::Label::new(None);
    notice.add_css_class("caption");
    notice.add_css_class("warning");
    notice.set_wrap(true);
    notice.set_visible(false);
    root.append(&notice);

    for family in Family::ALL {
        let heading = gtk::Label::new(Some(family.label()));
        heading.add_css_class("caption-heading");
        heading.add_css_class("dim-label");
        heading.set_halign(gtk::Align::Start);
        root.append(&heading);

        let list = gtk::ListBox::new();
        list.add_css_class("boxed-list");
        list.set_selection_mode(gtk::SelectionMode::None);
        for effect in Effect::CATALOGUE
            .into_iter()
            .filter(|e| e.family() == family)
        {
            let row = adw::ActionRow::builder()
                .title(effect.name())
                .subtitle(effect.description())
                .activatable(true)
                .build();
            row.connect_activated(clone!(
                #[weak]
                timeline,
                #[weak]
                popover,
                #[weak]
                notice,
                move |_| {
                    if add_effect(&timeline, effect) {
                        popover.popdown();
                    } else {
                        notice.set_text(
                            "Every lane is busy here — move the playhead or shorten a clip.",
                        );
                        notice.set_visible(true);
                    }
                }
            ));
            list.append(&row);
        }
        root.append(&list);
    }

    // A ScrolledWindow has no natural size of its own, so without these the
    // popover collapses to a few pixels.
    let scroller = gtk::ScrolledWindow::builder()
        .propagate_natural_height(true)
        .propagate_natural_width(true)
        .min_content_width(360)
        .min_content_height(320)
        .max_content_height(520)
        .hscrollbar_policy(gtk::PolicyType::Never)
        .child(&root)
        .build();
    popover.set_child(Some(&scroller));
    popover.set_parent(anchor);
    popover.popup();
}

/// Drops `effect` at the playhead. Returns false when no lane has room.
fn add_effect(timeline: &Timeline, effect: Effect) -> bool {
    let duration = timeline.track().duration_s;
    let mut effects = timeline.effects();
    let Some((start_s, end_s, lane)) = placement(&effects, timeline.playhead(), duration) else {
        return false;
    };
    let id = effects.add(EffectClip {
        id: 0,
        lane,
        start_s,
        end_s,
        ease: Ease::InOut,
        effect,
    });
    timeline.commit_effects(effects);
    timeline.select_clip(Some(id));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use og_viewer::effects::LANES;

    fn clip(lane: u8, start: f32, end: f32) -> EffectClip {
        EffectClip {
            id: 0,
            lane,
            start_s: start,
            end_s: end,
            ease: Ease::Linear,
            effect: Effect::default_for("Grain").expect("catalogue"),
        }
    }

    #[test]
    fn a_new_clip_lands_at_the_playhead_with_the_default_length() {
        let track = EffectTrack::default();
        let (start, end, lane) = placement(&track, 2.0, 10.0).expect("room");
        assert!((start - 2.0).abs() < 1e-6);
        assert!((end - (2.0 + DEFAULT_CLIP_S)).abs() < 1e-6);
        assert_eq!(lane, 0);
    }

    #[test]
    fn a_clip_at_the_very_end_is_pulled_back_onto_the_timeline() {
        let track = EffectTrack::default();
        let (start, end, _) = placement(&track, 9.9, 10.0).expect("room");
        assert!(end <= 10.0 + 1e-6);
        assert!(start < end);
    }

    #[test]
    fn a_very_short_timeline_still_takes_a_clip() {
        let track = EffectTrack::default();
        let (start, end, _) = placement(&track, 0.0, 0.4).expect("room");
        assert!(start >= 0.0 && end <= 0.4 + 1e-6 && end > start);
    }

    #[test]
    fn a_busy_lane_pushes_the_clip_down() {
        let mut track = EffectTrack::default();
        track.add(clip(0, 1.5, 4.0));
        assert_eq!(placement(&track, 2.0, 10.0).expect("room").2, 1);
    }

    #[test]
    fn with_every_lane_busy_there_is_no_room() {
        let mut track = EffectTrack::default();
        for lane in 0..LANES {
            track.add(clip(lane, 0.0, 10.0));
        }
        assert_eq!(placement(&track, 2.0, 10.0), None);
    }
}
