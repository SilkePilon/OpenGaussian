//! Real-time renderer: splats + sparse points + camera frusta. wgpu
//! offscreen render; v1 presents via CPU readback into `GdkMemoryTexture`
//! (portable). Zero-copy dmabuf + `GraphicsOffload` is a planned
//! optimization (milestone 4). Orbit and fly camera controls.
