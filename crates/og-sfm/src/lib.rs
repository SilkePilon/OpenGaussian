use std::path::PathBuf;

pub mod discover;
pub mod gpu;
pub mod install;
pub mod progress;
pub mod runner;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SfmBinaries {
    pub colmap: PathBuf,
    pub glomap: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matcher {
    Sequential,
    Exhaustive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfmPhase {
    Features,
    Matching,
    Mapping,
}

impl std::fmt::Display for SfmPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Features => write!(f, "feature extraction"),
            Self::Matching => write!(f, "feature matching"),
            Self::Mapping => write!(f, "mapping"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SfmEvent {
    Phase(SfmPhase),
    Progress { done: u32, total: u32 },
    Log(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfmResult {
    pub registered: u32,
    pub total: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum SfmError {
    #[error(
        "COLMAP/GLOMAP binaries not found; set $OPENGAUSSIAN_SFM_DIR or run scripts/fetch-sfm.sh"
    )]
    BinariesNotFound,
    #[error("too few images registered: {registered} of {total}")]
    TooFewRegistered { registered: u32, total: u32 },
    #[error("{phase} failed:\n{stderr_tail}")]
    ProcessFailed {
        phase: SfmPhase,
        stderr_tail: String,
    },
    #[error("SfM run cancelled")]
    Cancelled,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}
