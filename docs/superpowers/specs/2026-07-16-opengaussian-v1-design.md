# OpenGaussian v1 — Design

Date: 2026-07-16
Status: Approved

## Summary

OpenGaussian is a GNOME-native Gaussian splatting studio for Linux, written in Rust. It targets feature parity with Postshot (Windows-only) over several milestones. v1 delivers the full core loop: import images or video, estimate camera poses, train a 3D Gaussian splat with live preview, and export the result.

## Goals

- "Just works out of the box" on Linux: no user-installed CUDA, COLMAP, or Python.
- Runs on any Vulkan-capable GPU (NVIDIA, AMD, Intel) via wgpu.
- GNOME HIG-compliant UI (GTK4 + libadwaita).
- Training quality and speed competitive with existing 3DGS tooling.

## Non-goals for v1 (later milestones)

- Milestone 2: waypoint camera paths and in-app video export (MP4).
- Milestone 3: advanced training profiles (MCMC, splat count caps, masking, SH degree control).
- Milestone 4: Flatpak packaging and Flathub release.

## Key decisions

| Decision | Choice | Rationale |
|---|---|---|
| GPU backend | wgpu (pure Rust, Vulkan) | Portable across vendors, no CUDA toolkit, Flatpak-friendly. ~2-4x slower than CUDA but equal quality. |
| Training engine | Depend on `brush` crates (`brush-train`, `brush-render`, Apache-2.0) | Proven wgpu 3DGS trainer; effort goes to app/UX instead of kernels. Can patch or fork later if needed. |
| Pose estimation | Bundle COLMAP (features/matching) + GLOMAP (global mapper), driven as subprocess | Battle-tested, GPU SIFT, GLOMAP is 10-50x faster than incremental mapping. Invisible to user. |
| Video decode | GStreamer | GNOME-native, hardware decode, wide codec support. |
| UI toolkit | GTK4 + libadwaita | GNOME target. |

## Architecture — Cargo workspace

| Crate | Purpose | Depends on |
|---|---|---|
| `opengaussian` | App binary. GTK4/libadwaita UI, viewport widget, stage panels. UI only. | all below |
| `og-core` | Project model (`project.json` schema), pipeline state machine, stage orchestration, typed errors. No UI, no GPU. | og-io, og-sfm, og-train (via traits) |
| `og-io` | Import: image loading, GStreamer video decode, smart frame extraction (sharpness scoring, interval sampling). Export: PLY, SPZ. | gstreamer, image |
| `og-sfm` | Drives bundled COLMAP + GLOMAP binaries as subprocesses. Parses COLMAP sparse model (cameras.bin, images.bin, points3D.bin). Progress parsing from stdout. | — |
| `og-train` | Wraps brush training. Training loop control (start/pause/resume/stop), checkpointing, live splat snapshots over channel, loss/PSNR metrics stream. | brush-train, brush-render, burn |
| `og-viewer` | Real-time renderer: splats + sparse points + camera frusta. wgpu offscreen render; v1 presents via CPU readback into `GdkMemoryTexture` (portable). Zero-copy dmabuf + `GraphicsOffload` is a planned optimization (milestone 4). Orbit and fly camera controls. | brush-render, wgpu |

Unit boundaries: each crate exposes a small public API; `og-core` defines stage traits so the UI never talks to COLMAP or brush directly. `og-sfm` and `og-train` are replaceable behind those traits (future CUDA backend slots in here).

## UI flow

`AdwNavigationSplitView`: sidebar lists pipeline stages; main area is the 3D viewport plus a bottom stage panel.

1. **Import** — drag-and-drop images or a video file. Video shows extracted frame count, sharpness filter, and sampling interval controls with thumbnail preview.
2. **Poses** — one-click SfM run with progress bar (feature extraction, matching, mapping phases). On completion the viewport shows the sparse point cloud and camera frusta. Unregistered images reported with count and reason.
3. **Train** — start/pause/stop controls, steps and splat-count readouts, loss/PSNR sparkline. Viewport shows the live training preview (snapshots streamed from trainer).
4. **Export** — dialog with format (PLY, SPZ) and destination.

Project on disk: a directory containing `project.json`, `images/`, `sparse/`, `checkpoints/`.

## Data flow and concurrency

- Pipeline stages run as tokio tasks spawned by `og-core`; the trainer runs on a dedicated thread that owns its GPU queue.
- Progress events, metrics, and splat snapshots flow over async channels bridged into the GLib main loop; the UI thread never blocks.
- Viewport rendering is independent of training cadence: it renders the latest snapshot at display refresh.

## Error handling

- Every stage returns typed errors defined in `og-core`.
- Failures surface as an `AdwStatusPage` in the stage panel plus a toast; a collapsible log pane exposes raw COLMAP/GLOMAP output for diagnosis.
- Handled-with-guidance cases: too few images or matches (suggest more overlap), no Vulkan GPU (clear message), out-of-VRAM during training (auto-lower splat cap and retry once, inform user).

## Testing

- `og-sfm`: parser unit tests against fixture COLMAP binary outputs; progress-parsing tests against captured logs.
- `og-io`: frame-extraction tests on a tiny bundled clip; PLY/SPZ export round-trip tests.
- `og-core`: pipeline state machine unit tests (transitions, cancellation, error propagation).
- Integration: tiny bundled dataset (~10 images), headless end-to-end run in CI with a PSNR floor.
- `og-viewer`: headless wgpu smoke render test.

## Milestones

1. **v1 (this spec):** full core pipeline.
2. Waypoint video export: timeline keyframes, spline interpolation, in-app MP4 render (GStreamer encode).
3. Advanced training: profiles, splat caps, masking, SH degree.
4. Flatpak: manifest bundling COLMAP/GLOMAP, Flathub submission.
