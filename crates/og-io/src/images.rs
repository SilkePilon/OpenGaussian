//! Image import: copy supported image files into a project's images
//! directory, normalizing filenames to `frame_NNNNN.<ext>` in sorted
//! source order. Unsupported files are skipped with a reason rather than
//! failing the whole import.

use crate::{ImportError, ImportReport};
use std::path::{Path, PathBuf};

/// Image file extensions (lowercase) that [`import_images`] accepts.
/// Exported so UIs can build matching file filters.
pub const SUPPORTED_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp"];

/// Import `sources` into `dest_dir`, copying supported image files as
/// `frame_00001.<ext>`, `frame_00002.<ext>`, … in sorted source order
/// (original extension, lowercased). Files with unsupported or missing
/// extensions are recorded in [`ImportReport::skipped`] rather than
/// aborting the import.
///
/// Returns [`ImportError::NoImages`] only if `sources` is empty. A
/// non-empty source list where every file was skipped returns
/// `Ok(report)` with `imported == 0` and the skip reasons populated,
/// so callers can explain why nothing was imported.
pub fn import_images(sources: &[PathBuf], dest_dir: &Path) -> Result<ImportReport, ImportError> {
    if sources.is_empty() {
        return Err(ImportError::NoImages);
    }

    let mut sorted: Vec<&PathBuf> = sources.iter().collect();
    sorted.sort();

    let mut report = ImportReport::default();
    let mut next_index: u32 = 1;
    let mut dir_created = false;

    for src in sorted {
        let ext = src
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);

        let Some(ext) = ext else {
            report
                .skipped
                .push((src.clone(), "missing file extension".to_string()));
            continue;
        };

        if !SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
            report
                .skipped
                .push((src.clone(), format!("unsupported extension: .{ext}")));
            continue;
        }

        if !dir_created {
            std::fs::create_dir_all(dest_dir)?;
            dir_created = true;
        }

        let dest_path = dest_dir.join(format!("frame_{next_index:05}.{ext}"));
        std::fs::copy(src, &dest_path)?;
        next_index += 1;
        report.imported += 1;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use std::fs;
    use tempfile::tempdir;

    fn write_test_image(path: &Path) {
        let img = RgbImage::from_fn(2, 2, |x, y| Rgb([(x * 50) as u8, (y * 50) as u8, 100]));
        img.save(path).expect("failed to write test fixture image");
    }

    #[test]
    fn imports_supported_images_and_skips_others() {
        let src_dir = tempdir().unwrap();
        let dest_dir = tempdir().unwrap();

        let a = src_dir.path().join("a.jpg");
        let b = src_dir.path().join("b.png");
        let notes = src_dir.path().join("notes.txt");

        write_test_image(&a);
        write_test_image(&b);
        fs::write(&notes, b"just some notes").unwrap();

        let sources = vec![a.clone(), b.clone(), notes.clone()];
        let report = import_images(&sources, dest_dir.path()).expect("import should succeed");

        assert_eq!(report.imported, 2);
        assert!(dest_dir.path().join("frame_00001.jpg").is_file());
        assert!(dest_dir.path().join("frame_00002.png").is_file());

        assert_eq!(report.skipped.len(), 1);
        assert_eq!(report.skipped[0].0, notes);
    }

    #[test]
    fn empty_source_list_is_an_error() {
        let dest_dir = tempdir().unwrap();
        let sources: Vec<PathBuf> = Vec::new();

        let err = import_images(&sources, dest_dir.path()).unwrap_err();
        assert!(matches!(err, ImportError::NoImages));
    }

    #[test]
    fn all_unsupported_sources_returns_report_with_skip_reasons() {
        let src_dir = tempdir().unwrap();
        let dest_dir = tempdir().unwrap();

        let notes = src_dir.path().join("notes.txt");
        fs::write(&notes, b"not an image").unwrap();

        let sources = vec![notes.clone()];
        let report = import_images(&sources, dest_dir.path())
            .expect("non-empty sources should not error even if all are skipped");

        assert_eq!(report.imported, 0);
        assert_eq!(report.skipped.len(), 1);
        assert_eq!(report.skipped[0].0, notes);
        assert!(
            !report.skipped[0].1.is_empty(),
            "skip reason must be present"
        );
    }

    #[test]
    fn extension_is_lowercased_regardless_of_source_casing() {
        let src_dir = tempdir().unwrap();
        let dest_dir = tempdir().unwrap();

        let upper = src_dir.path().join("c.JPG");
        write_test_image(&upper);

        let sources = vec![upper];
        let report = import_images(&sources, dest_dir.path()).expect("import should succeed");

        assert_eq!(report.imported, 1);
        assert!(dest_dir.path().join("frame_00001.jpg").is_file());
    }
}
