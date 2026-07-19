pub mod cleanup;
pub mod edit;
pub mod session;
pub mod settings;

pub use brush_process::slot::Slot;
pub use brush_process::{burn_init_device, burn_init_setup};
pub use brush_render::Splats;
pub use og_io::export::SplatBuffers as RawSplats;
pub use session::{
    SplatAttributes, TrainEvent, TrainSession, export_ply_from, export_ply_splats, read_splats,
    read_splats_from, read_splats_from_checkpoint, splat_attributes, splat_means,
};
pub use settings::{TrainSettings, apply_settings};

pub type SplatView = Slot<Splats>;
