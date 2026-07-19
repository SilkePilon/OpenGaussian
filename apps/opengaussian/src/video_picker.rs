use gtk::glib;
use gtk4 as gtk;

use gstreamer as gst;
use gstreamer::prelude::*;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::video::{Edge, ExtractOptions, Section, SectionList};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::{Rc, Weak};

const TRACK_HEIGHT: i32 = 64;
const EDGE_GRAB_PX: f64 = 8.0;
const NEW_SECTION_S: f64 = 2.0;

pub fn format_timecode(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    let minutes = (seconds / 60.0).floor();
    let rest = seconds - minutes * 60.0;
    let minutes = minutes as u64;
    format!("{minutes}:{rest:04.1}")
}

pub fn time_at_x(x: f64, width: f64, duration_s: f64) -> f64 {
    if width <= 0.0 || duration_s <= 0.0 {
        return 0.0;
    }
    (x / width * duration_s).clamp(0.0, duration_s)
}

pub fn x_at_time(t: f64, width: f64, duration_s: f64) -> f64 {
    if duration_s <= 0.0 {
        return 0.0;
    }
    (t / duration_s).clamp(0.0, 1.0) * width
}

fn new_section_at(playhead_s: f64, duration_s: f64) -> Section {
    let span = NEW_SECTION_S.min(duration_s.max(0.0));
    let start = playhead_s.clamp(0.0, (duration_s - span).max(0.0));
    Section::new(start, start + span)
}

fn row_labels(sections: &SectionList) -> Vec<(String, String)> {
    sections
        .as_slice()
        .iter()
        .map(|section| {
            (
                format!(
                    "{} – {}",
                    format_timecode(section.start_s),
                    format_timecode(section.end_s)
                ),
                format!("{:.1} s", section.duration_s()),
            )
        })
        .collect()
}

struct State {
    sections: RefCell<SectionList>,
    shown: RefCell<Option<SectionList>>,
    duration_s: Cell<f64>,
    playhead_s: Cell<f64>,
    drag: Cell<Option<(usize, Edge)>>,
    pending_in: Cell<Option<f64>>,
    whole_clip: Cell<bool>,
    error_shown: Cell<bool>,
}

impl State {
    fn take_whole_clip(&self) {
        if self.whole_clip.replace(false) {
            *self.sections.borrow_mut() = SectionList::new();
        }
    }
}

type RefreshSlot = Rc<RefCell<Option<Weak<dyn Fn()>>>>;

fn call_refresh(slot: &RefreshSlot) {
    let refresh = slot.borrow().as_ref().and_then(Weak::upgrade);
    if let Some(refresh) = refresh {
        refresh();
    }
}

pub fn present<F>(win: &crate::window::Window, video: PathBuf, on_extract: F)
where
    F: Fn(PathBuf, ExtractOptions) + 'static,
{
    let state = Rc::new(State {
        sections: RefCell::new(SectionList::new()),
        shown: RefCell::new(None),
        duration_s: Cell::new(0.0),
        playhead_s: Cell::new(0.0),
        drag: Cell::new(None),
        pending_in: Cell::new(None),
        whole_clip: Cell::new(false),
        error_shown: Cell::new(false),
    });

    let sink = gst::ElementFactory::make("gtk4paintablesink")
        .build()
        .expect("gtk4paintablesink is registered in main");
    let paintable: gtk::gdk::Paintable = sink.property("paintable");
    let picture = gtk::Picture::for_paintable(&paintable);
    picture.set_content_fit(gtk::ContentFit::Contain);
    picture.set_vexpand(true);
    picture.set_size_request(-1, 320);

    let playbin = gst::ElementFactory::make("playbin")
        .build()
        .expect("playbin is part of gst-plugins-base");
    let uri = glib::filename_to_uri(&video, None).expect("video path is absolute");
    playbin.set_property("uri", &uri);
    playbin.set_property("video-sink", &sink);
    playbin.set_property(
        "audio-sink",
        gst::ElementFactory::make("fakesink")
            .build()
            .expect("fakesink is part of gstreamer core"),
    );
    let _ = playbin.set_state(gst::State::Paused);

    let track = gtk::DrawingArea::new();
    track.set_content_height(TRACK_HEIGHT);
    track.set_hexpand(true);

    let time_label = gtk::Label::new(Some("0:00.0 / 0:00.0"));
    time_label.add_css_class("dim-label");
    time_label.add_css_class("numeric");

    let play_btn = gtk::Button::from_icon_name("media-playback-start-symbolic");
    play_btn.add_css_class("circular");
    play_btn.set_tooltip_text(Some("Play or pause the clip"));
    let set_in = gtk::Button::with_label("Set In");
    set_in.set_tooltip_text(Some("Start a section at the playhead"));
    set_in.set_sensitive(false);
    let set_out = gtk::Button::with_label("Set Out");
    set_out.set_tooltip_text(Some("End the pending section at the playhead"));
    set_out.set_sensitive(false);
    let add_section = gtk::Button::with_label("Add Section");
    add_section.set_tooltip_text(Some("Add a short section at the playhead"));
    add_section.set_sensitive(false);

    let transport = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    transport.append(&play_btn);
    transport.append(&time_label);
    let spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    spacer.set_hexpand(true);
    transport.append(&spacer);
    transport.append(&set_in);
    transport.append(&set_out);
    transport.append(&add_section);

    let rows = gtk::ListBox::new();
    rows.add_css_class("boxed-list");
    rows.set_selection_mode(gtk::SelectionMode::None);

    let every_nth = adw::SpinRow::with_range(1.0, 120.0, 1.0);
    every_nth.set_title("Keep 1 frame every N");
    every_nth.set_value(10.0);
    let sharpest = adw::SwitchRow::new();
    sharpest.set_title("Prefer sharpest frame");
    sharpest.set_subtitle("Picks the crispest frame in each window instead of a fixed stride");
    sharpest.set_active(true);
    let settings = gtk::ListBox::new();
    settings.add_css_class("boxed-list");
    settings.set_selection_mode(gtk::SelectionMode::None);
    settings.append(&every_nth);
    settings.append(&sharpest);

    let body = gtk::Box::new(gtk::Orientation::Vertical, 12);
    body.set_margin_top(12);
    body.set_margin_bottom(12);
    body.set_margin_start(12);
    body.set_margin_end(12);
    body.append(&picture);
    body.append(&transport);
    body.append(&track);
    body.append(&rows);
    body.append(&settings);

    let scrolled = gtk::ScrolledWindow::builder()
        .child(&body)
        .hscrollbar_policy(gtk::PolicyType::Never)
        .vexpand(true)
        .build();

    let cancel_btn = gtk::Button::with_label("Cancel");
    let extract_btn = gtk::Button::with_label("Extract Frames");
    extract_btn.add_css_class("suggested-action");
    extract_btn.set_sensitive(false);

    let header = adw::HeaderBar::new();
    header.pack_start(&cancel_btn);
    header.pack_end(&extract_btn);
    header.set_title_widget(Some(&adw::WindowTitle::new(
        "Select Sections",
        &video
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
    )));

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.set_content(Some(&scrolled));

    let window = adw::Window::builder()
        .title("Select Sections")
        .default_width(860)
        .default_height(720)
        .transient_for(win)
        .modal(true)
        .content(&toolbar)
        .build();

    let slot: RefreshSlot = Rc::new(RefCell::new(None));

    let refresh: Rc<dyn Fn()> = {
        let state = state.clone();
        let track = track.clone();
        let rows = rows.clone();
        let extract_btn = extract_btn.clone();
        let time_label = time_label.clone();
        let set_in = set_in.clone();
        let set_out = set_out.clone();
        let add_section = add_section.clone();
        let slot = slot.clone();
        Rc::new(move || {
            track.queue_draw();
            let duration = state.duration_s.get();
            let ready = duration > 0.0;
            extract_btn.set_sensitive(!state.sections.borrow().is_empty());
            set_in.set_sensitive(ready);
            add_section.set_sensitive(ready);
            set_out.set_sensitive(ready && state.pending_in.get().is_some());
            time_label.set_text(&format!(
                "{} / {}",
                format_timecode(state.playhead_s.get()),
                format_timecode(duration)
            ));
            let stale = state.drag.get().is_none()
                && state.shown.borrow().as_ref() != Some(&*state.sections.borrow());
            if stale {
                *state.shown.borrow_mut() = Some(state.sections.borrow().clone());
                rebuild_rows(&rows, &state, &slot);
            }
        })
    };
    *slot.borrow_mut() = Some(Rc::downgrade(&refresh));

    track.set_draw_func({
        let state = state.clone();
        move |_, cr, width, height| draw_track(cr, width, height, &state)
    });

    let drag = gtk::GestureDrag::new();
    drag.set_button(gtk::gdk::BUTTON_PRIMARY);
    drag.connect_drag_begin({
        let state = state.clone();
        let track = track.clone();
        let playbin = playbin.clone();
        let play_btn = play_btn.clone();
        let slot = slot.clone();
        move |gesture, x, _| {
            gesture.set_state(gtk::EventSequenceState::Claimed);
            pause(&playbin, &play_btn);
            let width = f64::from(track.width());
            let duration = state.duration_s.get();
            let t = time_at_x(x, width, duration);
            let tolerance = time_at_x(EDGE_GRAB_PX, width, duration);
            let hit = state.sections.borrow().edge_at(t, tolerance);
            match hit {
                Some(hit) => {
                    state.whole_clip.set(false);
                    state.drag.set(Some(hit));
                }
                None => {
                    state.drag.set(None);
                    state.playhead_s.set(t);
                    seek(&playbin, t);
                }
            }
            call_refresh(&slot);
        }
    });
    drag.connect_drag_update({
        let state = state.clone();
        let track = track.clone();
        let playbin = playbin.clone();
        let slot = slot.clone();
        move |gesture, ox, _| {
            let Some((start_x, _)) = gesture.start_point() else {
                return;
            };
            let width = f64::from(track.width());
            let duration = state.duration_s.get();
            let t = time_at_x(start_x + ox, width, duration);
            match state.drag.get() {
                Some((index, edge)) => {
                    let moved = state.sections.borrow_mut().set_edge(index, edge, t);
                    state.drag.set(Some(moved));
                }
                None => {
                    state.playhead_s.set(t);
                    seek(&playbin, t);
                }
            }
            call_refresh(&slot);
        }
    });
    drag.connect_drag_end({
        let state = state.clone();
        let slot = slot.clone();
        move |_, _, _| {
            state.drag.set(None);
            call_refresh(&slot);
        }
    });
    track.add_controller(drag);

    play_btn.connect_clicked({
        let playbin = playbin.clone();
        move |btn| {
            let playing = playbin.current_state() == gst::State::Playing;
            let _ = playbin.set_state(if playing {
                gst::State::Paused
            } else {
                gst::State::Playing
            });
            btn.set_icon_name(if playing {
                "media-playback-start-symbolic"
            } else {
                "media-playback-pause-symbolic"
            });
        }
    });

    set_in.connect_clicked({
        let state = state.clone();
        let slot = slot.clone();
        move |_| {
            state.pending_in.set(Some(state.playhead_s.get()));
            call_refresh(&slot);
        }
    });
    set_out.connect_clicked({
        let state = state.clone();
        let slot = slot.clone();
        move |_| {
            if let Some(start) = state.pending_in.take() {
                let end = state.playhead_s.get();
                state.take_whole_clip();
                state.sections.borrow_mut().insert(Section::new(start, end));
            }
            call_refresh(&slot);
        }
    });
    add_section.connect_clicked({
        let state = state.clone();
        let slot = slot.clone();
        move |_| {
            let section = new_section_at(state.playhead_s.get(), state.duration_s.get());
            state.take_whole_clip();
            state.sections.borrow_mut().insert(section);
            call_refresh(&slot);
        }
    });

    let tick = {
        let state = state.clone();
        let playbin = playbin.clone();
        let play_btn = play_btn.clone();
        let refresh = refresh.clone();
        let bus = playbin.bus();
        let win = win.clone();
        glib::timeout_add_local(std::time::Duration::from_millis(100), move || {
            if let Some(bus) = bus.as_ref() {
                while let Some(msg) = bus.pop() {
                    match msg.view() {
                        gst::MessageView::Error(_) if !state.error_shown.replace(true) => {
                            win.show_toast(&format!(
                                "Could not play this video: {}",
                                bus_error_text(&msg)
                            ));
                        }
                        gst::MessageView::Eos(_) => {
                            pause(&playbin, &play_btn);
                            state.playhead_s.set(0.0);
                            seek(&playbin, 0.0);
                        }
                        _ => {}
                    }
                }
            }
            if state.duration_s.get() <= 0.0
                && let Some(d) = playbin.query_duration::<gst::ClockTime>()
            {
                let seconds = d.nseconds() as f64 / 1e9;
                state.duration_s.set(seconds);
                if state.sections.borrow().is_empty() {
                    state.whole_clip.set(true);
                    state
                        .sections
                        .borrow_mut()
                        .insert(Section::new(0.0, seconds));
                }
            }
            if state.drag.get().is_none()
                && playbin.current_state() == gst::State::Playing
                && let Some(p) = playbin.query_position::<gst::ClockTime>()
            {
                state.playhead_s.set(p.nseconds() as f64 / 1e9);
            }
            refresh();
            glib::ControlFlow::Continue
        })
    };
    let tick = RefCell::new(Some(tick));

    cancel_btn.connect_clicked(clone!(
        #[weak]
        window,
        move |_| window.close()
    ));

    extract_btn.connect_clicked(clone!(
        #[weak]
        window,
        #[strong]
        state,
        #[strong]
        every_nth,
        #[strong]
        sharpest,
        #[strong]
        video,
        move |_| {
            let n = (every_nth.value() as u32).max(1);
            let opts = ExtractOptions {
                every_nth: n,
                sharpness_window: if sharpest.is_active() { n } else { 0 },
                sections: state.sections.borrow().clone(),
            };
            if opts.sections.is_empty() {
                return;
            }
            window.close();
            on_extract(video.clone(), opts);
        }
    ));

    window.connect_close_request(move |_| {
        let _ = playbin.set_state(gst::State::Null);
        if let Some(id) = tick.borrow_mut().take() {
            id.remove();
        }
        glib::Propagation::Proceed
    });

    refresh();
    window.present();

    #[cfg(debug_assertions)]
    if std::env::var_os("OPENGAUSSIAN_AUTORUN_VIDEO_PICKER").is_some() {
        let state = state.clone();
        let extract_btn = extract_btn.clone();
        let slot = slot.clone();
        glib::timeout_add_seconds_local_once(3, move || {
            let duration = state.duration_s.get();
            let mut sections = SectionList::new();
            sections.insert(Section::new(duration * 0.1, duration * 0.3));
            sections.insert(Section::new(duration * 0.6, duration * 0.8));
            state.whole_clip.set(false);
            *state.sections.borrow_mut() = sections;
            call_refresh(&slot);
            extract_btn.emit_clicked();
        });
    }
}

#[cfg(debug_assertions)]
pub fn debug_present(win: &crate::window::Window, video: PathBuf) {
    let panel_win = win.clone();
    present(win, video, move |video, opts| {
        tracing::info!(
            "autorun: extracting {} sections from {}",
            opts.sections.len(),
            video.display()
        );
        panel_win.debug_extract_video(video, opts);
    });
}

fn pause(playbin: &gst::Element, play_btn: &gtk::Button) {
    if playbin.current_state() == gst::State::Playing {
        let _ = playbin.set_state(gst::State::Paused);
    }
    play_btn.set_icon_name("media-playback-start-symbolic");
}

fn bus_error_text(msg: &gst::Message) -> String {
    match msg.view() {
        gst::MessageView::Error(e) => e.error().to_string(),
        _ => "unknown pipeline error".into(),
    }
}

fn seek(playbin: &gst::Element, seconds: f64) {
    let position = gst::ClockTime::from_nseconds((seconds.max(0.0) * 1e9) as u64);
    let _ = playbin.seek_simple(gst::SeekFlags::FLUSH | gst::SeekFlags::KEY_UNIT, position);
}

fn draw_track(cr: &gtk::cairo::Context, width: i32, height: i32, state: &State) {
    let width = f64::from(width);
    let height = f64::from(height);
    let duration = state.duration_s.get();

    cr.set_source_rgba(1.0, 1.0, 1.0, 0.06);
    cr.rectangle(0.0, 0.0, width, height);
    let _ = cr.fill();

    for section in state.sections.borrow().as_slice() {
        let x0 = x_at_time(section.start_s, width, duration);
        let x1 = x_at_time(section.end_s, width, duration);
        cr.set_source_rgba(0.35, 0.70, 1.00, 0.35);
        cr.rectangle(x0, 0.0, (x1 - x0).max(1.0), height);
        let _ = cr.fill();
        cr.set_source_rgba(0.35, 0.70, 1.00, 0.95);
        cr.set_line_width(2.0);
        for x in [x0, x1] {
            cr.move_to(x, 0.0);
            cr.line_to(x, height);
        }
        let _ = cr.stroke();
    }

    if let Some(start) = state.pending_in.get() {
        cr.set_source_rgba(1.00, 0.76, 0.20, 0.9);
        cr.set_line_width(2.0);
        let x = x_at_time(start, width, duration);
        cr.move_to(x, 0.0);
        cr.line_to(x, height);
        let _ = cr.stroke();
    }

    cr.set_source_rgba(1.0, 1.0, 1.0, 0.9);
    cr.set_line_width(2.0);
    let x = x_at_time(state.playhead_s.get(), width, duration);
    cr.move_to(x, 0.0);
    cr.line_to(x, height);
    let _ = cr.stroke();
}

fn rebuild_rows(rows: &gtk::ListBox, state: &Rc<State>, slot: &RefreshSlot) {
    while let Some(child) = rows.first_child() {
        rows.remove(&child);
    }
    for (index, (title, subtitle)) in row_labels(&state.sections.borrow()).into_iter().enumerate() {
        let row = adw::ActionRow::builder()
            .title(title)
            .subtitle(subtitle)
            .build();
        let delete = gtk::Button::from_icon_name("user-trash-symbolic");
        delete.add_css_class("flat");
        delete.set_valign(gtk::Align::Center);
        delete.set_tooltip_text(Some("Remove this section"));
        delete.connect_clicked({
            let state = state.clone();
            let slot = slot.clone();
            move |_| {
                state.whole_clip.set(false);
                state.sections.borrow_mut().remove(index);
                call_refresh(&slot);
            }
        });
        row.add_suffix(&delete);
        rows.append(&row);
    }
}

#[cfg(test)]
mod tests {
    use super::{NEW_SECTION_S, format_timecode, new_section_at, row_labels, time_at_x, x_at_time};
    use og_io::video::{Section, SectionList};

    #[test]
    fn timecode_formats_minutes_and_tenths() {
        assert_eq!(format_timecode(0.0), "0:00.0");
        assert_eq!(format_timecode(9.45), "0:09.4");
        assert_eq!(format_timecode(75.0), "1:15.0");
        assert_eq!(format_timecode(-3.0), "0:00.0");
    }

    #[test]
    fn time_and_x_are_inverses() {
        let width = 400.0;
        let duration = 20.0;
        for t in [0.0, 3.25, 19.9, 20.0] {
            let x = x_at_time(t, width, duration);
            assert!((time_at_x(x, width, duration) - t).abs() < 1e-6, "t={t}");
        }
    }

    #[test]
    fn time_at_x_clamps_to_the_clip() {
        assert_eq!(time_at_x(-50.0, 400.0, 20.0), 0.0);
        assert_eq!(time_at_x(9999.0, 400.0, 20.0), 20.0);
    }

    #[test]
    fn a_zero_duration_clip_does_not_divide_by_zero() {
        assert_eq!(time_at_x(100.0, 400.0, 0.0), 0.0);
        assert_eq!(x_at_time(5.0, 400.0, 0.0), 0.0);
    }

    #[test]
    fn a_new_section_stays_inside_the_clip() {
        let section = new_section_at(0.0, 10.0);
        assert_eq!((section.start_s, section.end_s), (0.0, NEW_SECTION_S));

        let section = new_section_at(9.5, 10.0);
        assert_eq!(
            (section.start_s, section.end_s),
            (10.0 - NEW_SECTION_S, 10.0)
        );

        let short = new_section_at(0.4, 0.5);
        assert_eq!((short.start_s, short.end_s), (0.0, 0.5));

        let unknown = new_section_at(0.0, 0.0);
        assert_eq!(unknown.duration_s(), 0.0);
    }

    #[test]
    fn deleting_a_row_removes_the_section_the_user_clicked() {
        let mut sections = SectionList::from_sections(vec![
            Section::new(0.0, 1.0),
            Section::new(4.0, 5.0),
            Section::new(8.0, 9.0),
        ]);
        assert_eq!(
            row_labels(&sections)
                .iter()
                .map(|(title, _)| title.clone())
                .collect::<Vec<_>>(),
            ["0:00.0 – 0:01.0", "0:04.0 – 0:05.0", "0:08.0 – 0:09.0"]
        );

        sections.remove(1);
        let labels = row_labels(&sections);
        assert_eq!(labels.len(), 2);
        assert_eq!(labels[1].0, "0:08.0 – 0:09.0");
        assert_eq!(labels[1].1, "1.0 s");

        sections.remove(1);
        assert_eq!(row_labels(&sections).len(), 1);
        assert_eq!(row_labels(&sections)[0].0, "0:00.0 – 0:01.0");
    }
}
