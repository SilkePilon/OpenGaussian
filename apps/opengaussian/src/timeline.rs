use gtk::{gdk, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_viewer::effects::{Active, EffectClip, EffectTrack, LANES};
use og_viewer::{CameraRig, CameraTrack};

use std::cell::{Cell, RefCell};

pub mod fx;
pub mod library;

const TRACK_HEIGHT: i32 = 48;
const KEY_RADIUS: f64 = 6.0;
const GRAB_PIXELS: f64 = 9.0;
const TRACK_MARGIN: f64 = 12.0;

pub fn format_timecode(seconds: f32) -> String {
    let seconds = seconds.max(0.0);
    let minutes = (seconds / 60.0).floor() as u32;
    let rest = seconds - minutes as f32 * 60.0;
    format!("{minutes}:{rest:04.1}")
}

pub fn time_at_x(x: f64, width: f64, duration_s: f32) -> f32 {
    let span = (width - 2.0 * TRACK_MARGIN).max(1.0);
    let fraction = ((x - TRACK_MARGIN) / span).clamp(0.0, 1.0);
    (fraction as f32 * duration_s).clamp(0.0, duration_s.max(0.0))
}

pub fn x_at_time(time_s: f32, width: f64, duration_s: f32) -> f64 {
    let span = (width - 2.0 * TRACK_MARGIN).max(1.0);
    let fraction = if duration_s > 0.0 {
        (time_s / duration_s).clamp(0.0, 1.0)
    } else {
        0.0
    };
    TRACK_MARGIN + f64::from(fraction) * span
}

pub fn tick_step(duration_s: f32) -> f32 {
    match duration_s {
        d if d <= 12.0 => 1.0,
        d if d <= 30.0 => 5.0,
        d if d <= 120.0 => 10.0,
        _ => 30.0,
    }
}

type RigFn = Box<dyn Fn() -> Option<CameraRig>>;
type CameraFn = Box<dyn Fn(CameraRig)>;
type VoidFn = Box<dyn Fn()>;
type EffectsFn = Box<dyn Fn(Vec<Active>)>;

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Timeline {
        pub track: RefCell<CameraTrack>,
        pub playhead: Cell<f32>,
        pub playing: Cell<bool>,
        pub selected: Cell<Option<usize>>,
        pub dragging: Cell<Option<usize>>,
        pub tick: RefCell<Option<glib::SourceId>>,

        pub effects: RefCell<EffectTrack>,
        pub selected_clip: Cell<Option<u32>>,
        pub clip_drag: Cell<Option<(super::fx::Hit, f32, f32)>>,

        pub area: RefCell<Option<gtk::DrawingArea>>,
        pub fx_area: RefCell<Option<gtk::DrawingArea>>,
        pub play_button: RefCell<Option<gtk::Button>>,
        pub time_label: RefCell<Option<gtk::Label>>,
        pub summary_label: RefCell<Option<gtk::Label>>,
        pub remove_button: RefCell<Option<gtk::Button>>,
        pub render_button: RefCell<Option<gtk::Button>>,

        pub live_rig: RefCell<Option<RigFn>>,
        pub on_camera: RefCell<Option<CameraFn>>,
        pub on_changed: RefCell<Option<VoidFn>>,
        pub on_render: RefCell<Option<VoidFn>>,
        pub on_geometry: RefCell<Option<VoidFn>>,
        pub on_effects: RefCell<Option<EffectsFn>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Timeline {
        const NAME: &'static str = "OgTimeline";
        type Type = super::Timeline;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for Timeline {
        fn constructed(&self) {
            self.parent_constructed();
            self.obj().build();
        }

        fn dispose(&self) {
            if let Some(id) = self.tick.borrow_mut().take() {
                id.remove();
            }
        }
    }

    impl WidgetImpl for Timeline {}
    impl BinImpl for Timeline {}
}

glib::wrapper! {
    pub struct Timeline(ObjectSubclass<imp::Timeline>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for Timeline {
    fn default() -> Self {
        Self::new()
    }
}

impl Timeline {
    pub fn new() -> Self {
        glib::Object::new()
    }

    fn build(&self) {
        let imp = self.imp();
        let root = gtk::Box::new(gtk::Orientation::Vertical, 6);
        root.add_css_class("timeline-bar");

        let transport = gtk::Box::new(gtk::Orientation::Horizontal, 6);

        let play = icon_button("media-playback-start-symbolic", "Play the camera move");
        play.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |_| this.toggle_playback()
        ));
        transport.append(&play);
        *imp.play_button.borrow_mut() = Some(play);

        let prev = icon_button("media-skip-backward-symbolic", "Previous key");
        prev.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |_| this.step_key(-1)
        ));
        transport.append(&prev);

        let next = icon_button("media-skip-forward-symbolic", "Next key");
        next.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |_| this.step_key(1)
        ));
        transport.append(&next);

        transport.append(&gtk::Separator::new(gtk::Orientation::Vertical));

        let add = icon_button("list-add-symbolic", "Key the current camera here");
        add.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |_| this.add_key_at_playhead()
        ));
        transport.append(&add);

        let remove = icon_button("list-remove-symbolic", "Remove the key here");
        remove.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |_| this.remove_key_at_playhead()
        ));
        transport.append(&remove);
        *imp.remove_button.borrow_mut() = Some(remove);

        transport.append(&gtk::Separator::new(gtk::Orientation::Vertical));

        let add_fx = gtk::Button::with_label("Add Effect…");
        add_fx.add_css_class("flat");
        add_fx.set_tooltip_text(Some("Drop an effect at the playhead"));
        add_fx.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |button| library::present(&this, button)
        ));
        transport.append(&add_fx);

        let summary = gtk::Label::new(None);
        summary.add_css_class("dim-label");
        summary.add_css_class("caption");
        summary.set_hexpand(true);
        summary.set_halign(gtk::Align::Start);
        summary.set_margin_start(6);
        transport.append(&summary);
        *imp.summary_label.borrow_mut() = Some(summary);

        let time = gtk::Label::new(None);
        time.add_css_class("caption");
        time.add_css_class("numeric");
        transport.append(&time);
        *imp.time_label.borrow_mut() = Some(time);

        root.append(&transport);

        let area = gtk::DrawingArea::new();
        area.set_content_height(TRACK_HEIGHT);
        area.set_hexpand(true);
        area.set_draw_func(clone!(
            #[weak(rename_to = this)]
            self,
            move |_, cr, w, h| this.draw_track(cr, w as f64, h as f64)
        ));
        self.install_track_input(&area);
        root.append(&area);
        *imp.area.borrow_mut() = Some(area);

        let fx_area = gtk::DrawingArea::new();
        fx_area.set_content_height(fx::LANE_HEIGHT * i32::from(LANES));
        fx_area.set_hexpand(true);
        fx_area.set_draw_func(clone!(
            #[weak(rename_to = this)]
            self,
            move |_, cr, w, h| this.draw_lanes(cr, w as f64, h as f64)
        ));
        self.install_lane_input(&fx_area);
        root.append(&fx_area);
        *imp.fx_area.borrow_mut() = Some(fx_area);

        let settings = gtk::Box::new(gtk::Orientation::Horizontal, 12);

        let fps = gtk::SpinButton::with_range(1.0, 120.0, 1.0);
        fps.set_value(f64::from(imp.track.borrow().fps));
        fps.set_tooltip_text(Some("Frames per second"));
        fps.connect_value_changed(clone!(
            #[weak(rename_to = this)]
            self,
            move |spin| {
                this.imp().track.borrow_mut().fps = spin.value().round() as u32;
                this.changed();
            }
        ));
        settings.append(&labelled("FPS", &fps));

        let length = gtk::SpinButton::with_range(0.5, 600.0, 0.5);
        length.set_digits(1);
        length.set_value(f64::from(imp.track.borrow().duration_s));
        length.set_tooltip_text(Some("Length of the move, in seconds"));
        length.connect_value_changed(clone!(
            #[weak(rename_to = this)]
            self,
            move |spin| {
                let duration = spin.value() as f32;
                this.imp().track.borrow_mut().duration_s = duration;
                this.imp().effects.borrow_mut().clamp_to_duration(duration);
                this.clamp_playhead();
                this.changed();
            }
        ));
        settings.append(&labelled("Length", &length));

        let smooth = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, 1.0, 0.05);
        smooth.set_value(f64::from(imp.track.borrow().smoothness));
        smooth.set_size_request(120, -1);
        smooth.set_draw_value(false);
        smooth.set_tooltip_text(Some(
            "0 keeps straight lines between keys, 1 rounds the corners",
        ));
        smooth.connect_value_changed(clone!(
            #[weak(rename_to = this)]
            self,
            move |scale| {
                this.imp().track.borrow_mut().smoothness = scale.value() as f32;
                this.changed();
            }
        ));
        settings.append(&labelled("Smoothness", &smooth));

        let spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
        spacer.set_hexpand(true);
        settings.append(&spacer);

        let render = gtk::Button::with_label("Render Video…");
        render.add_css_class("suggested-action");
        render.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |_| {
                if let Some(cb) = this.imp().on_render.borrow().as_ref() {
                    cb();
                }
            }
        ));
        settings.append(&render);
        *imp.render_button.borrow_mut() = Some(render);

        root.append(&settings);
        self.set_child(Some(&root));
        self.refresh();
    }

    pub fn connect_live_rig(&self, f: impl Fn() -> Option<CameraRig> + 'static) {
        *self.imp().live_rig.borrow_mut() = Some(Box::new(f));
    }

    pub fn connect_camera(&self, f: impl Fn(CameraRig) + 'static) {
        *self.imp().on_camera.borrow_mut() = Some(Box::new(f));
    }

    pub fn connect_changed(&self, f: impl Fn() + 'static) {
        *self.imp().on_changed.borrow_mut() = Some(Box::new(f));
    }

    pub fn connect_geometry_changed(&self, f: impl Fn() + 'static) {
        *self.imp().on_geometry.borrow_mut() = Some(Box::new(f));
    }

    pub fn connect_render(&self, f: impl Fn() + 'static) {
        *self.imp().on_render.borrow_mut() = Some(Box::new(f));
    }

    pub fn track(&self) -> CameraTrack {
        self.imp().track.borrow().clone()
    }

    pub fn set_track(&self, track: CameraTrack) {
        let duration = track.duration_s;
        *self.imp().track.borrow_mut() = track;
        self.imp().effects.borrow_mut().clamp_to_duration(duration);
        self.clamp_playhead();
        self.refresh();
        self.geometry_changed();
    }

    pub fn is_playing(&self) -> bool {
        self.imp().playing.get()
    }

    pub fn toggle_playback(&self) {
        if self.is_playing() {
            self.stop();
        } else {
            self.play();
        }
    }

    pub fn play(&self) {
        let imp = self.imp();
        let track = imp.track.borrow().clone();
        if track.keys().len() < 2 {
            return;
        }
        if self.playhead() >= track.duration_s - f32::EPSILON {
            imp.playhead.set(0.0);
        }
        imp.playing.set(true);
        let interval = std::time::Duration::from_secs_f64(1.0 / f64::from(track.fps.max(1)));
        let id = glib::timeout_add_local(
            interval,
            clone!(
                #[weak(rename_to = this)]
                self,
                #[upgrade_or]
                glib::ControlFlow::Break,
                move || this.advance()
            ),
        );
        if let Some(old) = imp.tick.borrow_mut().replace(id) {
            old.remove();
        }
        self.refresh();
    }

    pub fn stop(&self) {
        let imp = self.imp();
        if let Some(id) = imp.tick.borrow_mut().take() {
            id.remove();
        }
        if imp.playing.replace(false) {
            self.refresh();
        }
    }

    fn advance(&self) -> glib::ControlFlow {
        let imp = self.imp();
        let track = imp.track.borrow().clone();
        let step = 1.0 / track.fps.max(1) as f32;
        let next = self.playhead() + step;
        if next >= track.duration_s {
            self.seek(track.duration_s);
            self.stop();
            return glib::ControlFlow::Break;
        }
        self.seek(next);
        glib::ControlFlow::Continue
    }

    pub fn playhead(&self) -> f32 {
        self.imp().playhead.get()
    }

    pub fn seek(&self, time_s: f32) {
        let imp = self.imp();
        let duration = imp.track.borrow().duration_s;
        let time_s = time_s.clamp(0.0, duration.max(0.0));
        imp.playhead.set(time_s);

        let sampled = if imp.playing.get() {
            imp.track.borrow().sample(time_s)
        } else {
            imp.track.borrow().sample_raw(time_s)
        };
        if let (Some(rig), Some(cb)) = (sampled, imp.on_camera.borrow().as_ref()) {
            cb(rig);
        }
        self.push_effects();
        self.refresh();
    }

    fn clamp_playhead(&self) {
        let imp = self.imp();
        let duration = imp.track.borrow().duration_s;
        imp.playhead
            .set(imp.playhead.get().clamp(0.0, duration.max(0.0)));
    }

    fn step_key(&self, direction: i32) {
        let imp = self.imp();
        let track = imp.track.borrow().clone();
        let now = self.playhead();
        let slack = 0.5 / track.fps.max(1) as f32;
        let target = if direction > 0 {
            track.keys().iter().find(|k| k.time_s > now + slack)
        } else {
            track.keys().iter().rev().find(|k| k.time_s < now - slack)
        };
        if let Some(key) = target {
            self.stop();
            self.seek(key.time_s);
        }
    }

    pub fn add_key_at_playhead(&self) {
        let imp = self.imp();
        let Some(rig) = imp.live_rig.borrow().as_ref().and_then(|f| f()) else {
            return;
        };
        self.stop();
        let index = imp.track.borrow_mut().set_key(self.playhead(), rig);
        imp.selected.set(Some(index));
        self.changed();
    }

    fn remove_key_at_playhead(&self) {
        let imp = self.imp();
        let removed = imp.track.borrow_mut().remove_key_at(self.playhead());
        if removed {
            imp.selected.set(None);
            self.changed();
        }
    }

    #[cfg(debug_assertions)]
    pub fn debug_demo_keys(&self) {
        let Some(rig) = self.imp().live_rig.borrow().as_ref().and_then(|f| f()) else {
            return;
        };
        let end = CameraRig {
            yaw: rig.yaw + std::f32::consts::PI,
            distance: rig.distance * 0.7,
            ..rig
        };
        let duration = self.imp().track.borrow().duration_s;
        {
            let mut track = self.imp().track.borrow_mut();
            track.set_key(0.0, rig);
            track.set_key(duration, end);
        }
        self.changed();
    }

    /// Drops one clip of every family across the timeline, so the lanes can be
    /// exercised without clicking through the library.
    #[cfg(debug_assertions)]
    pub fn debug_demo_effects(&self) {
        let duration = self.imp().track.borrow().duration_s;
        let demo = [("Dissolve", 0u8), ("Wave", 1), ("Light Leak", 2)];
        let mut effects = EffectTrack::default();
        for (index, (name, lane)) in demo.into_iter().enumerate() {
            let Some(effect) = og_viewer::Effect::default_for(name) else {
                continue;
            };
            let start = duration * 0.2 * index as f32;
            effects.add(EffectClip {
                id: 0,
                lane,
                start_s: start,
                end_s: (start + duration * 0.5).min(duration),
                ease: og_viewer::Ease::InOut,
                effect,
            });
        }
        self.commit_effects(effects);
        self.seek(duration * 0.5);
    }

    fn changed(&self) {
        self.push_effects();
        self.refresh();
        self.geometry_changed();
        if let Some(cb) = self.imp().on_changed.borrow().as_ref() {
            cb();
        }
    }

    fn geometry_changed(&self) {
        if let Some(cb) = self.imp().on_geometry.borrow().as_ref() {
            cb();
        }
    }

    pub fn refresh(&self) {
        let imp = self.imp();
        let track = imp.track.borrow().clone();
        let playing = imp.playing.get();

        if let Some(button) = imp.play_button.borrow().as_ref() {
            button.set_icon_name(if playing {
                "media-playback-stop-symbolic"
            } else {
                "media-playback-start-symbolic"
            });
            button.set_sensitive(track.keys().len() >= 2);
        }
        if let Some(label) = imp.time_label.borrow().as_ref() {
            label.set_text(&format!(
                "{} / {}",
                format_timecode(self.playhead()),
                format_timecode(track.duration_s)
            ));
        }
        if let Some(label) = imp.summary_label.borrow().as_ref() {
            label.set_text(&summary_text(&track));
        }
        if let Some(button) = imp.remove_button.borrow().as_ref() {
            let window = 0.5 / track.fps.max(1) as f32;
            button.set_sensitive(track.index_near(self.playhead(), window).is_some());
        }
        if let Some(button) = imp.render_button.borrow().as_ref() {
            button.set_sensitive(track.keys().len() >= 2);
            button.set_tooltip_text(
                (track.keys().len() < 2).then_some("Add at least two keys to render a move"),
            );
        }
        if let Some(area) = imp.area.borrow().as_ref() {
            area.queue_draw();
        }
        if let Some(area) = imp.fx_area.borrow().as_ref() {
            area.queue_draw();
        }
    }

    fn install_track_input(&self, area: &gtk::DrawingArea) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);

        drag.connect_drag_begin(clone!(
            #[weak(rename_to = this)]
            self,
            #[weak]
            area,
            move |gesture, x, _| {
                gesture.set_state(gtk::EventSequenceState::Claimed);
                this.stop();
                let width = f64::from(area.width());
                let track = this.imp().track.borrow().clone();
                match this.key_near(x, width, &track) {
                    Some(index) => {
                        this.imp().dragging.set(Some(index));
                        this.imp().selected.set(Some(index));
                        this.seek(track.keys()[index].time_s);
                    }
                    None => {
                        this.imp().dragging.set(None);
                        this.imp().selected.set(None);
                        this.seek(time_at_x(x, width, track.duration_s));
                    }
                }
            }
        ));

        let update =
            |this: &Timeline, area: &gtk::DrawingArea, gesture: &gtk::GestureDrag, ox: f64| {
                let start = gesture.start_point().map(|(x, _)| x).unwrap_or(0.0);
                let x = start + ox;
                let width = f64::from(area.width());
                let duration = this.imp().track.borrow().duration_s;
                let time = time_at_x(x, width, duration);
                if let Some(index) = this.imp().dragging.get() {
                    let moved = this.imp().track.borrow_mut().move_key(index, time);
                    if let Some(new_index) = moved {
                        this.imp().dragging.set(Some(new_index));
                        this.imp().selected.set(Some(new_index));
                        this.geometry_changed();
                    }
                }
                this.seek(time);
            };

        drag.connect_drag_update(clone!(
            #[weak(rename_to = this)]
            self,
            #[weak]
            area,
            move |gesture, ox, _| update(&this, &area, gesture, ox)
        ));
        drag.connect_drag_end(clone!(
            #[weak(rename_to = this)]
            self,
            #[weak]
            area,
            move |gesture, ox, _| {
                update(&this, &area, gesture, ox);
                if this.imp().dragging.take().is_some() {
                    this.changed();
                }
            }
        ));
        area.add_controller(drag);
    }

    fn key_near(&self, x: f64, width: f64, track: &CameraTrack) -> Option<usize> {
        track
            .keys()
            .iter()
            .enumerate()
            .map(|(i, key)| {
                (
                    i,
                    (x_at_time(key.time_s, width, track.duration_s) - x).abs(),
                )
            })
            .filter(|(_, d)| *d <= GRAB_PIXELS)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    fn draw_track(&self, cr: &gtk::cairo::Context, width: f64, height: f64) {
        let imp = self.imp();
        let track = imp.track.borrow().clone();
        let fg = self.color();
        let accent = self.accent_color();
        let baseline = height * 0.55;

        cr.set_line_width(1.0);
        cr.set_source_rgba(
            f64::from(fg.red()),
            f64::from(fg.green()),
            f64::from(fg.blue()),
            0.25,
        );
        cr.move_to(TRACK_MARGIN, baseline);
        cr.line_to(width - TRACK_MARGIN, baseline);
        let _ = cr.stroke();

        let step = tick_step(track.duration_s);
        let mut t = 0.0;
        while t <= track.duration_s + f32::EPSILON {
            let x = x_at_time(t, width, track.duration_s);
            cr.move_to(x, baseline - 4.0);
            cr.line_to(x, baseline + 4.0);
            let _ = cr.stroke();
            t += step;
        }

        for (i, key) in track.keys().iter().enumerate() {
            let x = x_at_time(key.time_s, width, track.duration_s);
            let selected = imp.selected.get() == Some(i);
            cr.set_source_rgba(
                f64::from(accent.red()),
                f64::from(accent.green()),
                f64::from(accent.blue()),
                1.0,
            );
            let r = if selected {
                KEY_RADIUS + 1.5
            } else {
                KEY_RADIUS
            };
            cr.move_to(x, baseline - r);
            cr.line_to(x + r, baseline);
            cr.line_to(x, baseline + r);
            cr.line_to(x - r, baseline);
            cr.close_path();
            let _ = cr.fill_preserve();
            cr.set_source_rgba(
                f64::from(fg.red()),
                f64::from(fg.green()),
                f64::from(fg.blue()),
                if selected { 0.9 } else { 0.4 },
            );
            let _ = cr.stroke();
        }

        let x = x_at_time(self.playhead(), width, track.duration_s);
        cr.set_source_rgba(
            f64::from(fg.red()),
            f64::from(fg.green()),
            f64::from(fg.blue()),
            0.85,
        );
        cr.set_line_width(1.5);
        cr.move_to(x, 2.0);
        cr.line_to(x, height - 2.0);
        let _ = cr.stroke();
    }

    // --- effects -------------------------------------------------------

    pub fn effects(&self) -> EffectTrack {
        self.imp().effects.borrow().clone()
    }

    /// Replaces the track without telling the project it changed — this is the
    /// load path, and saving what was just loaded would be pointless.
    pub fn set_effects(&self, effects: EffectTrack) {
        let duration = self.imp().track.borrow().duration_s;
        {
            let mut slot = self.imp().effects.borrow_mut();
            *slot = effects;
            slot.clamp_to_duration(duration);
        }
        self.push_effects();
        self.refresh();
    }

    /// Replaces the track as an edit: the viewport updates and the project saves.
    pub fn commit_effects(&self, effects: EffectTrack) {
        self.set_effects(effects);
        self.changed();
    }

    pub fn selected_clip(&self) -> Option<u32> {
        self.imp().selected_clip.get()
    }

    pub fn select_clip(&self, id: Option<u32>) {
        self.imp().selected_clip.set(id);
        self.refresh();
    }

    /// Edits one clip in place and pushes the result straight to the viewport,
    /// so a slider drag shows up while it is being dragged.
    pub fn update_clip(&self, id: u32, edit: impl FnOnce(&mut EffectClip)) {
        {
            let mut effects = self.imp().effects.borrow_mut();
            let Some(clip) = effects.get_mut(id) else {
                return;
            };
            edit(clip);
        }
        self.changed();
    }

    pub fn remove_clip(&self, id: u32) {
        let removed = self.imp().effects.borrow_mut().remove(id);
        if removed {
            if self.selected_clip() == Some(id) {
                self.imp().selected_clip.set(None);
            }
            self.changed();
        }
    }

    /// What is running at the playhead right now.
    pub fn active_effects(&self) -> Vec<Active> {
        self.imp().effects.borrow().active_at(self.playhead())
    }

    pub fn connect_effects_changed(&self, f: impl Fn(Vec<Active>) + 'static) {
        *self.imp().on_effects.borrow_mut() = Some(Box::new(f));
        self.push_effects();
    }

    fn push_effects(&self) {
        if let Some(cb) = self.imp().on_effects.borrow().as_ref() {
            cb(self.active_effects());
        }
    }

    /// Times a dragged clip edge should stick to: the camera keys, the other
    /// clip edges, the playhead and both ends of the timeline.
    fn snap_anchors(&self, except: u32) -> Vec<f32> {
        let imp = self.imp();
        let track = imp.track.borrow();
        let mut anchors: Vec<f32> = track.keys().iter().map(|k| k.time_s).collect();
        anchors.push(0.0);
        anchors.push(track.duration_s);
        anchors.push(self.playhead());
        for clip in imp.effects.borrow().clips() {
            if clip.id != except {
                anchors.push(clip.start_s);
                anchors.push(clip.end_s);
            }
        }
        anchors
    }

    fn install_lane_input(&self, area: &gtk::DrawingArea) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);

        drag.connect_drag_begin(clone!(
            #[weak(rename_to = this)]
            self,
            #[weak]
            area,
            move |gesture, x, y| {
                gesture.set_state(gtk::EventSequenceState::Claimed);
                this.stop();
                let width = f64::from(area.width());
                let duration = this.imp().track.borrow().duration_s;
                let lane = fx::lane_at_y(y);
                let effects = this.imp().effects.borrow().clone();
                match fx::hit_test(&effects, lane, x, width, duration) {
                    Some(hit) => {
                        let clip = effects.get(hit.id()).copied();
                        let grab = clip
                            .map(|c| time_at_x(x, width, duration) - c.start_s)
                            .unwrap_or(0.0);
                        // The edge that is not being dragged stays put, so a
                        // resize can never drag the whole clip along with it.
                        let anchor = match (hit, clip) {
                            (fx::Hit::Start(_), Some(c)) => c.end_s,
                            (fx::Hit::End(_), Some(c)) => c.start_s,
                            _ => 0.0,
                        };
                        this.imp().clip_drag.set(Some((hit, grab, anchor)));
                        this.imp().selected_clip.set(Some(hit.id()));
                        this.refresh();
                    }
                    None => {
                        this.imp().clip_drag.set(None);
                        this.imp().selected_clip.set(None);
                        this.seek(time_at_x(x, width, duration));
                    }
                }
            }
        ));

        let update = |this: &Timeline,
                      area: &gtk::DrawingArea,
                      gesture: &gtk::GestureDrag,
                      ox: f64,
                      oy: f64| {
            let Some((hit, grab, anchor)) = this.imp().clip_drag.get() else {
                return;
            };
            let (sx, sy) = gesture.start_point().unwrap_or((0.0, 0.0));
            let width = f64::from(area.width());
            let duration = this.imp().track.borrow().duration_s;
            let time = time_at_x(sx + ox, width, duration);
            let anchors = this.snap_anchors(hit.id());
            let mut effects = this.imp().effects.borrow_mut();
            match hit {
                fx::Hit::Body(id) => {
                    let start = fx::snap_time(time - grab, &anchors, width, duration);
                    effects.move_clip(id, start, fx::lane_at_y(sy + oy), duration);
                }
                fx::Hit::Start(id) => {
                    let start = fx::snap_time(time, &anchors, width, duration);
                    effects.resize_clip(id, start, anchor, duration);
                }
                fx::Hit::End(id) => {
                    let end = fx::snap_time(time, &anchors, width, duration);
                    effects.resize_clip(id, anchor, end, duration);
                }
            }
            drop(effects);
            this.push_effects();
            this.refresh();
        };

        drag.connect_drag_update(clone!(
            #[weak(rename_to = this)]
            self,
            #[weak]
            area,
            move |gesture, ox, oy| update(&this, &area, gesture, ox, oy)
        ));
        drag.connect_drag_end(clone!(
            #[weak(rename_to = this)]
            self,
            #[weak]
            area,
            move |gesture, ox, oy| {
                update(&this, &area, gesture, ox, oy);
                let dragged = this.imp().clip_drag.take();
                if dragged.is_some() {
                    this.changed();
                }
                // A click that did not move the clip opens its inspector.
                if let Some((hit, _, _)) = dragged
                    && ox.abs() < 3.0
                    && oy.abs() < 3.0
                {
                    this.present_inspector(&area, hit.id());
                }
            }
        ));
        area.add_controller(drag);

        let keys = gtk::EventControllerKey::new();
        keys.connect_key_pressed(clone!(
            #[weak(rename_to = this)]
            self,
            #[upgrade_or]
            glib::Propagation::Proceed,
            move |_, key, _, _| {
                if matches!(key, gdk::Key::Delete | gdk::Key::BackSpace)
                    && let Some(id) = this.selected_clip()
                {
                    this.remove_clip(id);
                    return glib::Propagation::Stop;
                }
                glib::Propagation::Proceed
            }
        ));
        area.add_controller(keys);
    }

    fn present_inspector(&self, area: &gtk::DrawingArea, id: u32) {
        let width = f64::from(area.width());
        let duration = self.imp().track.borrow().duration_s;
        let Some(clip) = self.imp().effects.borrow().get(id).copied() else {
            return;
        };
        let x0 = x_at_time(clip.start_s, width, duration);
        let x1 = x_at_time(clip.end_s, width, duration);
        let top = f64::from(clip.lane) * f64::from(fx::LANE_HEIGHT);
        let rect = gdk::Rectangle::new(
            x0 as i32,
            top as i32,
            (x1 - x0).max(1.0) as i32,
            fx::LANE_HEIGHT,
        );
        crate::effect_inspector::present(self, id, area, rect);
    }

    fn draw_lanes(&self, cr: &gtk::cairo::Context, width: f64, height: f64) {
        let imp = self.imp();
        let duration = imp.track.borrow().duration_s;
        let effects = imp.effects.borrow().clone();
        let fg = self.color();
        let selected = imp.selected_clip.get();

        cr.set_line_width(1.0);
        for lane in 0..LANES {
            let y = f64::from(lane) * f64::from(fx::LANE_HEIGHT) + f64::from(fx::LANE_HEIGHT) / 2.0;
            cr.set_source_rgba(
                f64::from(fg.red()),
                f64::from(fg.green()),
                f64::from(fg.blue()),
                0.10,
            );
            cr.move_to(TRACK_MARGIN, y);
            cr.line_to(width - TRACK_MARGIN, y);
            let _ = cr.stroke();
        }

        for clip in effects.clips() {
            let x0 = x_at_time(clip.start_s, width, duration);
            let x1 = x_at_time(clip.end_s, width, duration).max(x0 + 2.0);
            let top = f64::from(clip.lane) * f64::from(fx::LANE_HEIGHT) + 3.0;
            let h = f64::from(fx::LANE_HEIGHT) - 6.0;
            let color = clip.effect.family().color();

            rounded_rect(cr, x0, top, x1 - x0, h, 4.0);
            cr.set_source_rgba(
                f64::from(color[0]),
                f64::from(color[1]),
                f64::from(color[2]),
                0.35,
            );
            let _ = cr.fill_preserve();
            let chosen = selected == Some(clip.id);
            cr.set_source_rgba(
                f64::from(color[0]),
                f64::from(color[1]),
                f64::from(color[2]),
                if chosen { 1.0 } else { 0.7 },
            );
            cr.set_line_width(if chosen { 2.0 } else { 1.0 });
            let _ = cr.stroke();

            if x1 - x0 > 40.0 {
                cr.set_source_rgba(
                    f64::from(fg.red()),
                    f64::from(fg.green()),
                    f64::from(fg.blue()),
                    0.9,
                );
                cr.set_font_size(11.0);
                cr.move_to(x0 + 6.0, top + h - 5.0);
                let _ = cr.show_text(clip.effect.name());
            }
        }

        let x = x_at_time(self.playhead(), width, duration);
        cr.set_source_rgba(
            f64::from(fg.red()),
            f64::from(fg.green()),
            f64::from(fg.blue()),
            0.6,
        );
        cr.set_line_width(1.5);
        cr.move_to(x, 0.0);
        cr.line_to(x, height);
        let _ = cr.stroke();
    }

    fn accent_color(&self) -> gtk::gdk::RGBA {
        adw::StyleManager::default().accent_color_rgba()
    }
}

fn rounded_rect(cr: &gtk::cairo::Context, x: f64, y: f64, w: f64, h: f64, r: f64) {
    let r = r.min(w / 2.0).min(h / 2.0);
    let pi = std::f64::consts::PI;
    cr.new_sub_path();
    cr.arc(x + w - r, y + r, r, -pi / 2.0, 0.0);
    cr.arc(x + w - r, y + h - r, r, 0.0, pi / 2.0);
    cr.arc(x + r, y + h - r, r, pi / 2.0, pi);
    cr.arc(x + r, y + r, r, pi, 1.5 * pi);
    cr.close_path();
}

fn summary_text(track: &CameraTrack) -> String {
    match track.keys().len() {
        0 => "No keys yet — fly the camera and press +".to_owned(),
        1 => "1 key — add another to make a move".to_owned(),
        n => format!("{n} keys · {} frames", track.frame_count()),
    }
}

fn icon_button(icon: &str, tooltip: &str) -> gtk::Button {
    let button = gtk::Button::from_icon_name(icon);
    button.set_tooltip_text(Some(tooltip));
    button.add_css_class("flat");
    button
}

fn labelled(text: &str, child: &impl IsA<gtk::Widget>) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    let label = gtk::Label::new(Some(text));
    label.add_css_class("dim-label");
    label.add_css_class("caption");
    row.append(&label);
    row.append(child);
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timecodes_read_as_minutes_and_tenths() {
        assert_eq!(format_timecode(0.0), "0:00.0");
        assert_eq!(format_timecode(6.0), "0:06.0");
        assert_eq!(format_timecode(65.25), "1:05.2");
        assert_eq!(format_timecode(-3.0), "0:00.0");
    }

    #[test]
    fn positions_and_times_round_trip() {
        let width = 400.0;
        for t in [0.0, 1.0, 3.5, 6.0] {
            let x = x_at_time(t, width, 6.0);
            assert!((time_at_x(x, width, 6.0) - t).abs() < 1e-3, "t = {t}");
        }
    }

    #[test]
    fn positions_outside_the_track_clamp() {
        assert_eq!(time_at_x(-100.0, 400.0, 6.0), 0.0);
        assert_eq!(time_at_x(9999.0, 400.0, 6.0), 6.0);
        let x = x_at_time(99.0, 400.0, 6.0);
        assert!(x <= 400.0 - TRACK_MARGIN + 1e-6, "{x}");
    }

    #[test]
    fn a_zero_length_track_does_not_divide_by_zero() {
        assert_eq!(x_at_time(1.0, 400.0, 0.0), TRACK_MARGIN);
        assert_eq!(time_at_x(200.0, 400.0, 0.0), 0.0);
    }

    #[test]
    fn tick_spacing_stays_readable_as_the_track_grows() {
        assert_eq!(tick_step(6.0), 1.0);
        assert_eq!(tick_step(20.0), 5.0);
        assert_eq!(tick_step(60.0), 10.0);
        assert_eq!(tick_step(300.0), 30.0);
    }

    #[test]
    fn the_summary_says_what_is_missing() {
        let mut track = CameraTrack::default();
        assert!(summary_text(&track).contains("No keys"));
        track.set_key(0.0, CameraRig::default());
        assert!(summary_text(&track).contains("add another"));
        track.set_key(2.0, CameraRig::default());
        assert_eq!(summary_text(&track), "2 keys · 180 frames");
    }
}
