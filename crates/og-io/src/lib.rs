//! Import: image loading, GStreamer video decode, smart frame extraction
//! (sharpness scoring, interval sampling). Export: PLY, SPZ.

use std::path::PathBuf;

pub mod images;
pub mod sharpness;
pub mod spz;
pub mod video;

/// Outcome of an import operation: how many files were imported, and which
/// were skipped (with a human-readable reason).
///
/// Shared across import kinds (images now, video/smart-sampling later) so
/// callers get a consistent report shape regardless of source.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportReport {
    pub imported: u32,
    pub skipped: Vec<(PathBuf, String)>,
}

/// Errors common to `og-io` import operations. Import-kind-specific variants
/// are added here as later tasks (video decode, smart sampling) land.
#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("no source images provided")]
    NoImages,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// GStreamer initialization or pipeline construction/state failure.
    #[error("gstreamer: {0}")]
    Gst(String),
    /// The video decoded but produced unusable data (bad caps, no
    /// frames, malformed buffers).
    #[error("decode: {0}")]
    Decode(String),
}
