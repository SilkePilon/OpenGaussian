use std::path::PathBuf;

pub mod export;
pub mod images;
pub mod sharpness;
pub mod video;

/// Back-compat alias: the SPZ writer used to live at `og_io::spz`.
pub use export::spz;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportReport {
    pub imported: u32,
    pub skipped: Vec<(PathBuf, String)>,
}

#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("no source images provided")]
    NoImages,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("gstreamer: {0}")]
    Gst(String),
    #[error("decode: {0}")]
    Decode(String),
}
