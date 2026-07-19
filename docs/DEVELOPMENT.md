# Developing OpenGaussian

OpenGaussian is a GNOME (GTK4 + libadwaita) app for turning short video clips
into 3D Gaussian splats, built as a Rust Cargo workspace.

## Prerequisites

### Rust

Stable Rust via [rustup](https://rustup.rs/). No pinned toolchain file is
currently checked in; `cargo build` / `cargo test` against `stable` is
sufficient (this workspace was developed against `rustc 1.95`).

```sh
rustup toolchain install stable
rustup default stable
```

### GTK4 + libadwaita

The UI (`apps/opengaussian`) targets GTK4 and libadwaita. Install the
development headers so the GTK/adwaita crates can link:

```sh
# Fedora
sudo dnf install gtk4-devel libadwaita-devel

# Debian/Ubuntu
sudo apt install libgtk-4-dev libadwaita-1-dev
```

### GStreamer

`og-io` (video frame extraction) links against GStreamer at build time and
needs the core + base development headers:

```sh
# Fedora
sudo dnf install gstreamer1-devel gstreamer1-plugins-base-devel

# Debian/Ubuntu
sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
```

These were required to build `og-io` — without them, `cargo build`/`cargo
test` fails at the `gstreamer-sys`/`gstreamer-app-sys` link step.

At **runtime**, `og-io`'s integration test
(`crates/og-io/tests/video_extract.rs`) builds a small H.264/MP4 test clip
using the `videotestsrc`, `x264enc`, `mp4mux`, and `filesink` GStreamer
elements. `x264enc` is not part of the base/good plugin sets on Fedora — it
ships in the "ugly" plugin set:

```sh
# Fedora
sudo dnf install gstreamer1-plugins-good gstreamer1-plugins-ugly-free

# Debian/Ubuntu
sudo apt install gstreamer1.0-plugins-good gstreamer1.0-plugins-ugly
```

If these plugin elements are missing, the test detects it and **skips
itself** (prints a `SKIP:` note to stderr and returns early) rather than
failing — so a missing codec plugin will not break `cargo test`, but you
won't get real coverage of the extraction path either.

### ffmpeg (video export)

Rendering a camera animation to MP4/WebM shells out to the `ffmpeg` binary;
frames are piped to its stdin as raw RGBA. It is a **runtime** dependency
only — nothing links against it:

```sh
# Fedora (RPM Fusion)
sudo dnf install ffmpeg

# Debian/Ubuntu
sudo apt install ffmpeg
```

`og_io::export::video::ffmpeg_status()` probes `ffmpeg -encoders` once per
process and caches the answer, so the render dialog offers exactly the
formats this machine can write. Without ffmpeg the PNG-sequence output
still works — it is written by the `image` crate.

### SfM binaries (COLMAP)

Structure-from-motion (camera pose estimation) is driven by a bundled
COLMAP binary, invoked as a subprocess by `og-sfm`. The mapping phase runs
`colmap global_mapper` — GLOMAP was archived upstream in March 2026 and its
global pipeline now lives inside COLMAP, so **COLMAP 4.0 or newer is
required** and the standalone `glomap` binary is no longer used or looked
for. Fetch a CUDA-free conda-forge build into `vendor/sfm` with:

```sh
scripts/fetch-sfm.sh
```

This is idempotent — safe to re-run. It downloads a bootstrap `micromamba`
binary, uses it to solve/install `colmap>=4.1` from conda-forge
(pinned to the `cpu_*` build variant — conda-forge also has CUDA builds,
and the solver will greedily prefer those on a machine with an NVIDIA driver
installed, which we don't want for a portable dev toolchain), and symlinks
the resulting executables to:

- `vendor/sfm/bin/colmap`

Expect roughly a 2 GB download and several minutes to solve/install
(conda-forge's colmap pulls in Qt, OpenCV-adjacent imaging libs,
Ceres Solver, etc.). `vendor/` is gitignored — only `scripts/fetch-sfm.sh`
and this doc are committed; every developer (and CI, once set up) runs the
script locally to populate `vendor/sfm`.

Sanity-check the install:

```sh
vendor/sfm/bin/colmap --help
vendor/sfm/bin/colmap help | grep global_mapper   # must print the command
```

`og-sfm` locates the binaries at runtime using the following discovery
order (first match wins):

1. `$OPENGAUSSIAN_SFM_DIR` — an explicit directory containing an executable
   `colmap`, either under a `bin/` subdirectory
   (`$OPENGAUSSIAN_SFM_DIR/bin/colmap`, matching the `vendor/sfm` layout)
   or directly inside it (e.g. a system install or an alternate vendor
   location). When this variable is set it is authoritative: if the
   binary isn't found there, discovery fails immediately instead of
   falling through to the tiers below.
2. `<exe_dir>/../vendor/sfm/bin` relative to the running executable
   (covers packaged/installed builds that ship their own vendor tree next
   to the binary).
3. A `vendor/sfm/bin` directory found by walking up the ancestors of the
   current working directory, then of the executable's directory (covers
   the normal local dev loop after running `scripts/fetch-sfm.sh` — a
   `cargo run`/`cargo test` executable lives in `<workspace>/target/…`).
4. `colmap` resolved from `$PATH` via a which-style scan (covers a system
   package install).

Once found, `og-sfm` asks the binary whether it has `global_mapper` (via
`colmap help`, cached per path). A COLMAP without it is reported to the UI
as out of date, and the Poses tab offers to install a current build.

## GPU selection

Rendering and training share one wgpu device, chosen deterministically at
startup: a dedicated (discrete) GPU always beats an integrated one, which
beats virtual/software adapters. On hybrid laptops (Intel iGPU + NVIDIA
dGPU) this means the dedicated card is always used — `PowerPreference`
alone is only a hint and is not trusted. The chosen adapter is logged at
startup, shown as a toast and as the viewport tooltip.

`OPENGAUSSIAN_GPU=<substring>` overrides the ranking by case-insensitive
adapter-name match (e.g. `OPENGAUSSIAN_GPU=intel cargo run` to force the
iGPU for testing). An unmatched value logs a warning and falls back to the
automatic choice.

Note: GTK itself composites the UI on the desktop's default GPU (usually
the iGPU on hybrid laptops) — seeing iGPU activity in a system monitor is
normal and does not mean splat training runs there.

COLMAP's SIFT feature extraction and matching (the pose-estimation
stage) run on the discrete GPU by default, with a per-vendor mechanism:

- **NVIDIA proprietary**: `scripts/fetch-sfm.sh` detects the driver and
  installs the CUDA build of COLMAP, whose SIFT path runs as pure CUDA
  compute — no OpenGL, so it cannot land on the iGPU and also works
  headless. (GL-based PRIME offload is *not* attempted here: forcing
  `__GLX_VENDOR_LIBRARY_NAME=nvidia` onto the conda-forge COLMAP's
  bundled libglvnd yields a legacy indirect GL context without
  shaders/FBOs and SiftGPU aborts — reproduced on Wayland + NVIDIA.)
- **Mesa-driven discrete GPUs** (AMD `amdgpu`/`radeon`, NVIDIA `nouveau`,
  Intel discrete `i915`/`xe`): the cpu/OpenGL COLMAP build is used and
  `crates/og-sfm/src/gpu.rs` routes the subprocess onto the discrete card
  with `DRI_PRIME=pci-<slot>` (detected from `/sys/class/drm`, same tag
  format switcheroo-control uses). Works on X11 and Wayland.

`OPENGAUSSIAN_SFM_GPU_OFFLOAD=0` opts out of the environment routing;
already-set variables (`DRI_PRIME`, `__NV_PRIME_RENDER_OFFLOAD`, …) are
never overridden. `OPENGAUSSIAN_SFM_VARIANT=cpu|gpu` forces the COLMAP
variant at fetch time. The global mapper is pure CPU either way.

## Dependency pinning (brush / burn / wgpu)

Splat training is built on [brush], pinned to an exact git rev in the root
`Cargo.toml`. Two quirks of brush's own dependency setup have to be
replicated on our side, and both live in the root `Cargo.toml` /
`Cargo.lock` — do not "clean up" either without reading this:

- **`[patch]` tables for the wgpu family.** brush patches `wgpu`,
  `wgpu-core`, `wgpu-hal`, `wgpu-types`, and `naga` to ArthurBrussee's fork
  at *its* workspace root. Cargo `[patch]` tables do not propagate through
  git dependencies, so without replicating them here the graph resolves two
  incompatible wgpu trees (burn/cubecl's git pin vs. the crates-io release)
  and the build fails. The root `Cargo.toml` therefore carries
  `[patch.crates-io]` and `[patch."https://github.com/gfx-rs/wgpu.git"]`
  tables pinning all five crates to the fork rev that brush's own lockfile
  resolves at our pinned brush rev.

- **burn is pinned via `Cargo.lock`, not `Cargo.toml`.** brush depends on
  burn by `branch = "main"` — a moving target that regularly makes
  breaking API changes. Our committed `Cargo.lock` pins burn to the rev
  brush's lockfile used at the pinned brush rev
  (`da67c9397048e8fcdadda4ebc7de1e16182a999c`).

Consequences:

- A plain `cargo update` (or deleting `Cargo.lock`) **will break the
  build** by floating burn to the tip of `main`. If you must update, re-pin
  afterwards: `cargo update burn --precise <rev from brush's Cargo.lock>`.
- When bumping the pinned brush rev, refresh both pins from brush's
  `Cargo.lock` at the new rev: the burn rev, and the wgpu-fork rev in the
  `[patch]` tables.

[brush]: https://github.com/ArthurBrussee/brush

## Building

```sh
cargo build --workspace
```

## Running tests

The default test run needs no GPU and no SfM binaries:

```sh
cargo test --workspace
```

Some tests are marked `#[ignore]` because they need extra hardware or
external state that isn't available in a plain checkout:

```sh
cargo test --workspace -- --ignored
```

These ignored tiers depend on one or more of:

- A GPU (for `og-train`/`og-viewer` splat training and rendering paths).
- `$OPENGAUSSIAN_SFM_DIR` (or a `vendor/sfm/bin` populated via
  `scripts/fetch-sfm.sh`) — for tests that actually shell out to COLMAP.
- `$OPENGAUSSIAN_TEST_CHECKPOINT` — a checkpoint PLY from a finished run,
  for `crates/og-train/tests/cleanup_gpu.rs`, which runs the splat-cleanup
  passes over a real model and prints what each strength flags.
- `ffmpeg` and `ffprobe` on `$PATH` — for `crates/og-io/tests/video_encode.rs`
  (encodes 10 synthetic frames in every available format and probes the
  result) and `tests-e2e/video_render.rs` (renders a keyframed camera move
  of GPU-rendered splats straight into an MP4 and checks its dimensions and
  frame count).
- `$OPENGAUSSIAN_TEST_DATASET` — an environment variable pointing at a
  local dataset directory containing an `images/` folder of real photos.
  `scripts/fetch-test-dataset.sh` provides one: it downloads a small
  (~34 MB) 30-image subset of the Mip-NeRF 360 "kitchen" capture into
  `vendor/testdata/kitchen` (idempotent; prints `dataset OK` when ready).

Run `scripts/fetch-sfm.sh` and set the relevant environment variable(s)
before running the ignored tier(s), e.g.:

```sh
scripts/fetch-sfm.sh
scripts/fetch-test-dataset.sh
OPENGAUSSIAN_SFM_DIR="$PWD/vendor/sfm/bin" \
OPENGAUSSIAN_TEST_DATASET="$PWD/vendor/testdata/kitchen" \
  cargo test --workspace -- --ignored
```

Tests that need a capability that isn't present (missing GPU, unset env
var, missing GStreamer plugin element) are expected to skip themselves
gracefully rather than fail — see `crates/og-io/tests/video_extract.rs` for
the pattern.

**No test in this workspace touches the network.** That includes the
YouTube-download tier: `og-io`'s `youtube::` unit tests drive a fake
`yt-dlp` shell script written into a temp directory, so they exercise the
argument construction, progress parsing and error classification without
ever contacting YouTube. The one thing that cannot be covered this way —
a real download — is a manual check.

### Video section tests

`crates/og-io/tests/video_sections.rs` is the section-extraction tier. It
builds its fixture with GStreamer rather than ffmpeg: `videotestsrc` feeds
three solid-colour segments (red, then green, then blue) through `x264enc`
/ `mp4mux` into a temp MP4, so every point in the clip has a known colour.
The tests then extract sections that fall inside one colour band each and
assert the **colour of the extracted frames** — which proves the seek
landed in the right footage, not merely that the right number of JPEGs came
out. Continuous `frame_00001.jpg…` numbering across sections and the
`ImportReport.skipped` entry for a section that yields no frames are checked
the same way.

Like the other GStreamer tests, it skips itself if `x264enc` and friends are
missing. Run the video tiers on their own with:

```sh
cargo test -p og-io --test video_sections --test video_extract
cargo test -p og-io --lib youtube::
```

### Video render test

`tests-e2e/video_render.rs` covers everything the "Render Video" button
does except the GTK widgets: it samples a two-key camera track, renders
each frame on the GPU with a non-default grade, pipes the frames into
ffmpeg, and checks the output with `ffprobe`. It needs a GPU and ffmpeg but
no dataset:

```sh
cargo test -p tests-e2e --test video_render -- --ignored --nocapture
```

The GUI side has its own smoke run. In a debug build,
`OPENGAUSSIAN_AUTORUN_VIDEO=<path>` (alongside `OPENGAUSSIAN_AUTORUN`) waits
for training to produce splats, keys a half-turn orbit on the timeline and
renders it — driving the real timeline widget, frame loop and progress
dialog without a mouse:

```sh
OPENGAUSSIAN_AUTORUN=<project dir> OPENGAUSSIAN_AUTORUN_VIDEO=/tmp/smoke.mp4 \
  cargo run
```

### Video picker smoke run

The section picker has the same kind of hook. In a debug build,

```
OPENGAUSSIAN_AUTORUN_VIDEO_PICKER="<project-dir>|<video-path>"
```

opens the project, opens the picker on the video, waits 3 s for the playbin
to preroll and report a duration, replaces the sections with two fixed ones
(10–30 % and 60–80 % of the clip) and presses **Extract Frames**. Note the
`|` separator between the two paths. Everything downstream — the picker
widgets, the import panel, the progress dialog and the project manifest
update — runs exactly as it does for a user's clicks; only the pointer
events are synthesised.

```sh
cargo build -p opengaussian
mkdir -p /tmp/og-picker/proj
gst-launch-1.0 -e videotestsrc num-buffers=300 \
  ! video/x-raw,width=320,height=240,framerate=30/1 \
  ! x264enc ! mp4mux ! filesink location=/tmp/og-picker/clip.mp4
OPENGAUSSIAN_AUTORUN_VIDEO_PICKER="/tmp/og-picker/proj|/tmp/og-picker/clip.mp4" \
  timeout 45 ./target/debug/opengaussian 2>&1 | tee /tmp/og-picker/log.txt
```

The project directory must already be a project (a `project.json` next to
`images/`); create it from the welcome screen once. Expect
`autorun: extracting 2 sections` in the log, no line matching
`CRITICAL` or `WARNING **`, frames in `<project>/images`, and
`import.image_count` updated in `project.json`.

### End-to-end pipeline test

`tests-e2e` is a test-only workspace member holding the v1 acceptance
test: import → SfM (COLMAP subprocesses) → GPU training (brush)
→ PLY + SPZ export, asserting registration rate, eval PSNR, and export
sanity along the way. It needs everything from the list above (GPU, SfM
binaries, test dataset) and takes a few minutes:

```sh
scripts/fetch-sfm.sh
scripts/fetch-test-dataset.sh
OPENGAUSSIAN_TEST_DATASET="$PWD/vendor/testdata/kitchen" \
  cargo test -p tests-e2e -- --ignored --nocapture
```

Run it with `RUST_LOG=info` to also see which wgpu adapter burn picked
for training (relevant on hybrid iGPU + dGPU laptops).
