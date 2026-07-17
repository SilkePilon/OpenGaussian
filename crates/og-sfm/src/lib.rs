//! Drives bundled COLMAP + GLOMAP binaries as subprocesses: binary
//! discovery, stdout/stderr progress parsing, and an async runner that
//! executes the feature-extraction → matching → mapping pipeline and
//! reads back the resulting sparse model via `colmap-reader`.

use std::path::PathBuf;

pub mod discover;
pub mod gpu;
pub mod progress;
pub mod runner;

/// Resolved paths to the two SfM executables. Both always come from the
/// same discovery source (see [`discover::find_binaries`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SfmBinaries {
    pub colmap: PathBuf,
    pub glomap: PathBuf,
}

/// Feature-matching strategy: `Sequential` for video-sourced frames
/// (temporal ordering), `Exhaustive` for unordered photo sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matcher {
    Sequential,
    Exhaustive,
}

/// The three pipeline phases, in execution order.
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

/// Progress events emitted by [`runner::run_sfm`] while subprocesses run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SfmEvent {
    /// A new phase started.
    Phase(SfmPhase),
    /// A `[done/total]` progress line was parsed from subprocess output.
    Progress { done: u32, total: u32 },
    /// A raw output line (every stdout/stderr line is forwarded).
    Log(String),
}

/// Outcome of a successful SfM run: how many of the input images the
/// mapper managed to register (pose-estimate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfmResult {
    pub registered: u32,
    pub total: u32,
}

/// Errors from discovery and the pipeline runner.
#[derive(Debug, thiserror::Error)]
pub enum SfmError {
    #[error(
        "COLMAP/GLOMAP binaries not found; set $OPENGAUSSIAN_SFM_DIR or run scripts/fetch-sfm.sh"
    )]
    BinariesNotFound,
    /// Mapping succeeded but registered too few images for a usable
    /// reconstruction (fewer than 3, or fewer than 20% of the input set).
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
