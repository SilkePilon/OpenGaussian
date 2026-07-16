//! Integration test for GStreamer-backed frame extraction. Builds a
//! tiny H.264/MP4 clip with `videotestsrc` and extracts frames from it.
//! Skips gracefully (with a note on stderr) when GStreamer or the
//! required encoder elements are unavailable on the machine.

use gstreamer as gst;
use gstreamer::prelude::*;
use og_io::video::{ExtractOptions, extract_frames};
use std::path::Path;

/// Encode a 30-frame 64x64 test clip at `out`. Returns `false` (skip)
/// if GStreamer init fails or required elements are missing.
fn build_test_clip(out: &Path) -> bool {
    if let Err(e) = gst::init() {
        eprintln!("SKIP: gst::init() failed: {e}");
        return false;
    }
    for element in ["videotestsrc", "x264enc", "mp4mux", "filesink"] {
        if gst::ElementFactory::find(element).is_none() {
            eprintln!("SKIP: GStreamer element `{element}` not available");
            return false;
        }
    }

    let desc = format!(
        "videotestsrc num-buffers=30 ! video/x-raw,width=64,height=64 \
         ! x264enc ! mp4mux ! filesink location={}",
        out.display()
    );
    let pipeline = gst::parse::launch(&desc).expect("parse encode pipeline");
    pipeline
        .set_state(gst::State::Playing)
        .expect("encode pipeline to playing");

    let bus = pipeline.bus().expect("encode pipeline has a bus");
    let msg = bus.timed_pop_filtered(
        gst::ClockTime::from_seconds(30),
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

fn jpg_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read dest dir")
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn extracts_every_nth_frame_from_test_clip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("clip.mp4");
    if !build_test_clip(&clip) {
        return; // skip note already printed
    }

    // Plain interval sampling: 30 frames / every 10th => 3 jpgs.
    let dest = tmp.path().join("frames_nth");
    let mut calls: Vec<u32> = Vec::new();
    let opts = ExtractOptions {
        every_nth: 10,
        sharpness_window: 0,
    };
    let report = extract_frames(&clip, &dest, &opts, |n| calls.push(n)).expect("extract_frames");

    assert_eq!(report.imported, 3, "30 frames, every 10th => 3 kept");
    assert!(report.skipped.is_empty());
    assert_eq!(
        jpg_names(&dest),
        vec!["frame_00001.jpg", "frame_00002.jpg", "frame_00003.jpg"]
    );
    assert!(!calls.is_empty(), "progress callback must be invoked");
    assert_eq!(*calls.last().unwrap(), 30, "all 30 frames decoded");
    assert!(
        calls.windows(2).all(|w| w[0] < w[1]),
        "progress is monotonic"
    );

    // Decoded jpgs should have the clip's dimensions.
    let img = image::open(dest.join("frame_00001.jpg")).expect("decode extracted jpg");
    assert_eq!((img.width(), img.height()), (64, 64));

    // Sharpness selection: same clip, windows of 10, keep sharpest => 3 jpgs.
    let dest_sharp = tmp.path().join("frames_sharp");
    let mut last = 0u32;
    let opts = ExtractOptions {
        every_nth: 10,
        sharpness_window: 1,
    };
    let report =
        extract_frames(&clip, &dest_sharp, &opts, |n| last = n).expect("extract_frames sharp");
    assert_eq!(report.imported, 3, "3 windows of 10 => 3 sharpest kept");
    assert_eq!(
        jpg_names(&dest_sharp),
        vec!["frame_00001.jpg", "frame_00002.jpg", "frame_00003.jpg"]
    );
    assert_eq!(last, 30);
}

#[test]
fn every_nth_zero_keeps_every_frame() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("clip.mp4");
    if !build_test_clip(&clip) {
        return; // skip note already printed
    }

    let dest = tmp.path().join("frames_all");
    let opts = ExtractOptions {
        every_nth: 0,
        sharpness_window: 0,
    };
    let report = extract_frames(&clip, &dest, &opts, |_| {}).expect("extract_frames");
    assert_eq!(report.imported, 30, "every_nth == 0 behaves as 1");
    assert_eq!(jpg_names(&dest).len(), 30);
}

#[test]
fn garbage_file_errors_instead_of_hanging() {
    if gst::init().is_err() {
        eprintln!("SKIP: gst::init() failed");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    // Valid extension, garbage bytes: typefind/decodebin fails after
    // construction, so the error surfaces on the bus mid-pipeline. This
    // exercises the post-construction failure path (teardown must still
    // run and the call must return an error rather than spin forever).
    let bogus = tmp.path().join("garbage.mp4");
    std::fs::write(&bogus, vec![0xABu8; 4096]).expect("write garbage clip");

    let opts = ExtractOptions {
        every_nth: 1,
        sharpness_window: 0,
    };
    let result = extract_frames(&bogus, &tmp.path().join("frames"), &opts, |_| {});
    assert!(result.is_err(), "garbage input must error, not hang");
}

#[test]
fn missing_file_is_an_error() {
    if gst::init().is_err() {
        eprintln!("SKIP: gst::init() failed");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let opts = ExtractOptions {
        every_nth: 1,
        sharpness_window: 0,
    };
    let result = extract_frames(
        &tmp.path().join("does_not_exist.mp4"),
        &tmp.path().join("frames"),
        &opts,
        |_| {},
    );
    assert!(result.is_err(), "nonexistent input must error, not hang");
}
