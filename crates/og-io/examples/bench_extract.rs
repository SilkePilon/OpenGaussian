use og_io::video::{ExtractOptions, SectionList, extract_frames};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let clip = PathBuf::from(
        args.next()
            .expect("usage: bench_extract <clip> [every_nth] [win]"),
    );
    let every_nth: u32 = args.next().map_or(10, |v| v.parse().expect("every_nth"));
    let sharpness_window: u32 = args.next().map_or(10, |v| v.parse().expect("window"));

    let tmp = std::env::temp_dir().join(format!("bench_extract_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    let opts = ExtractOptions {
        every_nth,
        sharpness_window,
        sections: SectionList::new(),
    };
    let start = Instant::now();
    let report = extract_frames(&clip, &tmp, &opts, |_| {}).expect("extract_frames");
    let elapsed = start.elapsed();
    let bytes: u64 = std::fs::read_dir(&tmp)
        .expect("read dest")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum();
    println!(
        "{} every_nth={every_nth} window={sharpness_window}: {:.3}s, {} frames, {} bytes",
        clip.display(),
        elapsed.as_secs_f64(),
        report.imported,
        bytes
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
