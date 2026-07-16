//! Wraps brush training. Training loop control (start/pause/resume/stop),
//! checkpointing, live splat snapshots, progress/metrics events, and CPU
//! readback of the trained splats for SPZ export.

pub mod session;
pub mod settings;

pub use brush_process::slot::Slot;
// Re-exported so the app and the viewer initialize/share a single wgpu
// device with the trainer.
pub use brush_process::{burn_init_device, burn_init_setup};
pub use brush_render::Splats;
/// CPU-side splat buffers, in exactly the layout `og_io::spz::write_spz`
/// consumes (log scales, pre-sigmoid alphas, `[x, y, z, w]` quaternions).
pub use og_io::spz::SplatBuffers as RawSplats;
pub use session::{TrainEvent, TrainSession, export_ply_from, read_splats_from};
pub use settings::{TrainSettings, apply_settings};

/// Live, cloneable view of the training process's latest splat snapshot.
pub type SplatView = Slot<Splats>;
