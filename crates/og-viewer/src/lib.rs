//! Real-time renderer: splats + sparse points + camera frusta. wgpu
//! offscreen render; v1 presents via CPU readback into `GdkMemoryTexture`
//! (portable). Zero-copy dmabuf + `GraphicsOffload` is a planned
//! optimization (milestone 4). Orbit and fly camera controls.

pub mod camera_rig;
pub mod overlay;
pub mod renderer;

pub use camera_rig::CameraRig;
pub use overlay::{FrustumLines, PointVertex, SparseScene, frustum_lines, load_sparse};
pub use renderer::{RgbaFrame, SceneInput, Viewer};
