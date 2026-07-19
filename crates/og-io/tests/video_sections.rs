use gstreamer as gst;
use gstreamer::prelude::*;
use og_io::video::{ExtractOptions, Section, SectionList, extract_frames};
use std::path::Path;

const RED: u32 = 0xffff0000;
const GREEN: u32 = 0xff00ff00;
const BLUE: u32 = 0xff0000ff;

fn build_colour_clip(out: &Path) -> bool {
    if let Err(e) = gst::init() {
        eprintln!("SKIP: gst::init() failed: {e}");
        return false;
    }
    for element in ["videotestsrc", "concat", "x264enc", "mp4mux", "filesink"] {
        if gst::ElementFactory::find(element).is_none() {
            eprintln!("SKIP: GStreamer element `{element}` not available");
            return false;
        }
    }

    let mut desc = format!(
        "concat name=c ! videoconvert ! x264enc key-int-max=10 bframes=0 ! mp4mux ! filesink location={}",
        out.display()
    );
    for colour in [RED, GREEN, BLUE] {
        desc.push_str(&format!(
            " videotestsrc pattern=solid-color foreground-color={colour} num-buffers=30 \
             ! video/x-raw,width=64,height=64,framerate=30/1 ! c."
        ));
    }

    let pipeline = gst::parse::launch(&desc).expect("parse encode pipeline");
    pipeline
        .set_state(gst::State::Playing)
        .expect("encode pipeline to playing");
    let bus = pipeline.bus().expect("encode pipeline has a bus");
    let msg = bus.timed_pop_filtered(
        gst::ClockTime::from_seconds(60),
        &[gst::MessageType::Eos, gst::MessageType::Error],
    );
    pipeline
        .set_state(gst::State::Null)
        .expect("encode pipeline to null");

    match msg {
        Some(msg) => match msg.view() {
            gst::MessageView::Eos(_) => true,
            gst::MessageView::Error(e) => panic!("encode pipeline error: {}", e.error()),
            _ => unreachable!("filtered to Eos/Error"),
        },
        None => panic!("encode pipeline timed out"),
    }
}

fn dominant_channel(path: &Path) -> char {
    let img = image::open(path).expect("decode extracted jpg").to_rgb8();
    let mut sums = [0u64; 3];
    for pixel in img.pixels() {
        for (c, sum) in sums.iter_mut().enumerate() {
            *sum += u64::from(pixel.0[c]);
        }
    }
    let max = sums.iter().copied().max().expect("three channels");
    match sums.iter().position(|s| *s == max) {
        Some(0) => 'r',
        Some(1) => 'g',
        _ => 'b',
    }
}

fn frames(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .expect("read dest dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    paths.sort();
    paths
}

#[test]
fn sections_extract_only_their_own_footage() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames");
    let opts = ExtractOptions {
        every_nth: 10,
        sharpness_window: 0,
        sections: SectionList::from_sections(vec![Section::new(1.1, 1.9), Section::new(2.1, 2.9)]),
    };
    let report = extract_frames(&clip, &dest, &opts, |_| {}).expect("extract_frames");

    let paths = frames(&dest);
    assert_eq!(paths.len() as u32, report.imported);
    assert!(
        report.imported >= 4,
        "two 0.8 s sections at 30 fps, every 10th => at least 4 frames, got {}",
        report.imported
    );

    let colours: String = paths.iter().map(|p| dominant_channel(p)).collect();
    assert!(
        colours.chars().all(|c| c == 'g' || c == 'b'),
        "sections cover only the green and blue seconds, got {colours}"
    );
    assert!(colours.contains('g'), "first section is green: {colours}");
    assert!(colours.contains('b'), "second section is blue: {colours}");
    assert_eq!(
        colours.find('b').expect("a blue frame"),
        colours.rfind('g').expect("a green frame") + 1,
        "output is ordered by time, greens then blues: {colours}"
    );
}

#[test]
fn an_empty_section_list_extracts_the_whole_clip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames_all");
    let opts = ExtractOptions {
        every_nth: 10,
        sharpness_window: 0,
        sections: SectionList::new(),
    };
    let report = extract_frames(&clip, &dest, &opts, |_| {}).expect("extract_frames");
    assert_eq!(report.imported, 9, "90 frames, every 10th");
}

#[test]
fn a_section_with_no_frames_is_reported_as_skipped() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames_gap");
    let opts = ExtractOptions {
        every_nth: 1,
        sharpness_window: 0,
        sections: SectionList::from_sections(vec![
            Section::new(1.1, 1.9),
            Section::new(60.0, 70.0),
        ]),
    };
    let report = extract_frames(&clip, &dest, &opts, |_| {}).expect("extract_frames");

    assert!(
        report.imported > 0,
        "the healthy section still yields frames"
    );
    assert_eq!(frames(&dest).len() as u32, report.imported);
    assert_eq!(
        report.skipped.len(),
        1,
        "the frame-less section is reported once, got {:?}",
        report.skipped
    );
    let (path, reason) = &report.skipped[0];
    assert_eq!(path, &clip.canonicalize().expect("canonical clip path"));
    assert!(
        reason.starts_with("no frames in section") && reason.contains("60.00s-70.00s"),
        "the reason names the empty range, got {reason}"
    );
}

#[test]
fn a_section_past_the_end_yields_an_error_not_a_hang() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames_void");
    let opts = ExtractOptions {
        every_nth: 1,
        sharpness_window: 0,
        sections: SectionList::from_sections(vec![Section::new(60.0, 70.0)]),
    };
    assert!(extract_frames(&clip, &dest, &opts, |_| {}).is_err());
}
