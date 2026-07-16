# OpenGaussian v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GNOME-native Gaussian splatting studio: import images/video → COLMAP+GLOMAP pose estimation → brush-based 3DGS training with live preview → PLY/SPZ export.

**Architecture:** Cargo workspace with UI-free pipeline crates (`og-core`, `og-io`, `og-sfm`, `og-train`, `og-viewer`) and one GTK4/libadwaita binary (`opengaussian`). Training and rendering run on wgpu via the `brush` crates (git dependency). SfM runs bundled COLMAP/GLOMAP binaries as subprocesses. Async pipeline on tokio; events bridged into the GLib main loop.

**Tech Stack:** Rust edition 2024, gtk4-rs + libadwaita-rs, brush (git, pinned), burn/wgpu (via brush), GStreamer (gstreamer-rs) for video, tokio, serde.

## Global Constraints

- Rust edition **2024**, workspace resolver **"3"**.
- brush git dependency pinned to rev **`3b80985709e2ec04fd6c8622a40e36473647a8e0`** (main, 2026-07-01). All brush crates must use this same rev.
- Never add a direct `wgpu`/`burn` version that differs from what brush's pinned rev resolves — re-export needed types from `og-train`/`og-viewer` instead. Check `cargo tree -d` for duplicates after adding GPU deps.
- GTK: `gtk4` crate ≥ 0.11 with feature `v4_14`; `libadwaita` crate ≥ 0.8 with feature `v1_7`. System has GTK 4.22 / libadwaita 1.9.
- App ID: `org.opengaussian.OpenGaussian`. Binary/app name: `opengaussian`.
- No CUDA anywhere. wgpu/Vulkan only.
- Pipeline crates (`og-*`) must not depend on gtk4/libadwaita.
- Every commit message follows conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Tests requiring GPU or the real COLMAP binaries are `#[ignore]`-marked with a comment naming the requirement; plain `cargo test --workspace` must pass on a machine with neither.
- brush field names in this plan (e.g. `TrainConfig.total_steps`) were read from the pinned rev where shown; where a task says "verify against pinned rev", read the actual struct in `~/.cargo/git/checkouts/brush-*/3b80985/` (or the GitHub URL at that rev) before coding the mapping.

---

### Task 1: Workspace scaffold

**Files:**
- Create: `Cargo.toml` (workspace root)
- Create: `crates/og-core/Cargo.toml`, `crates/og-core/src/lib.rs`
- Create: `crates/og-io/Cargo.toml`, `crates/og-io/src/lib.rs`
- Create: `crates/og-sfm/Cargo.toml`, `crates/og-sfm/src/lib.rs`
- Create: `crates/og-train/Cargo.toml`, `crates/og-train/src/lib.rs`
- Create: `crates/og-viewer/Cargo.toml`, `crates/og-viewer/src/lib.rs`
- Create: `apps/opengaussian/Cargo.toml`, `apps/opengaussian/src/main.rs`
- Create: `.gitignore`, `rustfmt.toml`

**Interfaces:**
- Produces: compiling empty workspace; crate names `og-core`, `og-io`, `og-sfm`, `og-train`, `og-viewer`, `opengaussian`.

- [ ] **Step 1: Write workspace root `Cargo.toml`**

```toml
[workspace]
resolver = "3"
members = [
    "crates/og-core",
    "crates/og-io",
    "crates/og-sfm",
    "crates/og-train",
    "crates/og-viewer",
    "apps/opengaussian",
]
default-members = ["apps/opengaussian"]

[workspace.package]
edition = "2024"
version = "0.1.0"
license = "GPL-3.0-or-later"
repository = "https://github.com/silkepilon/OpenGaussian"

[workspace.dependencies]
anyhow = "1"
thiserror = "2"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tokio = { version = "1", features = ["rt-multi-thread", "sync", "process", "io-util", "macros", "fs", "time"] }
tokio-stream = "0.1"
glam = "0.30"
image = { version = "0.25", default-features = false, features = ["png", "jpeg", "webp"] }
tracing = "0.1"
tempfile = "3"

# brush — pinned rev, see Global Constraints
brush-render = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }
brush-train = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }
brush-process = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }
brush-dataset = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }
brush-serde = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }
brush-vfs = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }
colmap-reader = { git = "https://github.com/ArthurBrussee/brush", rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0" }

[profile.dev.package."*"]
opt-level = 2

[profile.release]
lto = "thin"
```

- [ ] **Step 2: Create the six member crates**

Each `crates/og-*/Cargo.toml` (adjust `name`):

```toml
[package]
name = "og-core"
edition.workspace = true
version.workspace = true
license.workspace = true

[dependencies]
```

Each `crates/og-*/src/lib.rs` starts empty except a doc comment naming the crate's responsibility (copy from the spec's crate table).

`apps/opengaussian/Cargo.toml`:

```toml
[package]
name = "opengaussian"
edition.workspace = true
version.workspace = true
license.workspace = true

[dependencies]
```

`apps/opengaussian/src/main.rs`:

```rust
fn main() {
    println!("opengaussian");
}
```

`.gitignore`:

```
/target
/vendor/sfm
```

`rustfmt.toml`: empty file (defaults; presence pins style).

- [ ] **Step 3: Verify workspace compiles**

Run: `cargo check --workspace`
Expected: `Finished` with no errors.

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "chore: scaffold cargo workspace with og-* crates"
```

---

### Task 2: og-core project model

**Files:**
- Create: `crates/og-core/src/project.rs`
- Modify: `crates/og-core/src/lib.rs`
- Modify: `crates/og-core/Cargo.toml` (add serde, serde_json, thiserror, tempfile as dev-dep)

**Interfaces:**
- Produces:
  - `og_core::project::Project` — `pub fn create(dir: &Path, name: &str) -> Result<Project, ProjectError>`, `pub fn open(dir: &Path) -> Result<Project, ProjectError>`, `pub fn save(&self) -> Result<(), ProjectError>`
  - `Project` fields: `pub dir: PathBuf`, `pub meta: ProjectMeta`
  - `ProjectMeta { pub name: String, pub version: u32, pub import: ImportState, pub sfm: SfmState, pub train: TrainState }` (all serde)
  - Path helpers: `pub fn images_dir(&self) -> PathBuf` (`<dir>/images`), `pub fn sparse_dir(&self) -> PathBuf` (`<dir>/sparse`), `pub fn checkpoints_dir(&self) -> PathBuf` (`<dir>/checkpoints`), `pub fn database_path(&self) -> PathBuf` (`<dir>/colmap.db`)
  - `ImportState { pub image_count: u32, pub source: Option<String> }`, `SfmState { pub registered: u32, pub total: u32, pub done: bool }`, `TrainState { pub last_iter: u32, pub last_checkpoint: Option<String> }` — all `Default`.

- [ ] **Step 1: Write failing tests** in `crates/og-core/src/project.rs` `#[cfg(test)]` module

```rust
#[test]
fn create_makes_dirs_and_manifest() {
    let tmp = tempfile::tempdir().unwrap();
    let p = Project::create(&tmp.path().join("scan1"), "Scan 1").unwrap();
    assert!(p.images_dir().is_dir());
    assert!(p.sparse_dir().is_dir());
    assert!(p.checkpoints_dir().is_dir());
    assert!(p.dir.join("project.json").is_file());
    assert_eq!(p.meta.name, "Scan 1");
    assert_eq!(p.meta.version, 1);
}

#[test]
fn open_roundtrips_saved_state() {
    let tmp = tempfile::tempdir().unwrap();
    let mut p = Project::create(tmp.path(), "x").unwrap();
    p.meta.import.image_count = 42;
    p.save().unwrap();
    let re = Project::open(tmp.path()).unwrap();
    assert_eq!(re.meta.import.image_count, 42);
}

#[test]
fn open_missing_manifest_is_error() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(matches!(Project::open(tmp.path()), Err(ProjectError::NotAProject(_))));
}

#[test]
fn open_future_version_is_error() {
    let tmp = tempfile::tempdir().unwrap();
    let p = Project::create(tmp.path(), "x").unwrap();
    let raw = std::fs::read_to_string(p.dir.join("project.json")).unwrap()
        .replace("\"version\": 1", "\"version\": 999");
    std::fs::write(p.dir.join("project.json"), raw).unwrap();
    assert!(matches!(Project::open(tmp.path()), Err(ProjectError::UnsupportedVersion(999))));
}
```

- [ ] **Step 2: Run tests, verify failure**

Run: `cargo test -p og-core`
Expected: compile error (Project undefined).

- [ ] **Step 3: Implement**

```rust
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const PROJECT_VERSION: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("not an OpenGaussian project: {0}")]
    NotAProject(PathBuf),
    #[error("project version {0} is newer than this app supports")]
    UnsupportedVersion(u32),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("manifest parse: {0}")]
    Parse(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImportState { pub image_count: u32, pub source: Option<String> }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SfmState { pub registered: u32, pub total: u32, pub done: bool }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainState { pub last_iter: u32, pub last_checkpoint: Option<String> }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectMeta {
    pub name: String,
    pub version: u32,
    #[serde(default)] pub import: ImportState,
    #[serde(default)] pub sfm: SfmState,
    #[serde(default)] pub train: TrainState,
}

#[derive(Debug, Clone)]
pub struct Project { pub dir: PathBuf, pub meta: ProjectMeta }

impl Project {
    pub fn create(dir: &Path, name: &str) -> Result<Self, ProjectError> {
        let p = Self {
            dir: dir.to_path_buf(),
            meta: ProjectMeta { name: name.into(), version: PROJECT_VERSION,
                import: Default::default(), sfm: Default::default(), train: Default::default() },
        };
        std::fs::create_dir_all(p.images_dir())?;
        std::fs::create_dir_all(p.sparse_dir())?;
        std::fs::create_dir_all(p.checkpoints_dir())?;
        p.save()?;
        Ok(p)
    }

    pub fn open(dir: &Path) -> Result<Self, ProjectError> {
        let manifest = dir.join("project.json");
        if !manifest.is_file() {
            return Err(ProjectError::NotAProject(dir.to_path_buf()));
        }
        let meta: ProjectMeta = serde_json::from_str(&std::fs::read_to_string(manifest)?)?;
        if meta.version > PROJECT_VERSION {
            return Err(ProjectError::UnsupportedVersion(meta.version));
        }
        Ok(Self { dir: dir.to_path_buf(), meta })
    }

    pub fn save(&self) -> Result<(), ProjectError> {
        let tmp = self.dir.join("project.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&self.meta)?)?;
        std::fs::rename(tmp, self.dir.join("project.json"))?;
        Ok(())
    }

    pub fn images_dir(&self) -> PathBuf { self.dir.join("images") }
    pub fn sparse_dir(&self) -> PathBuf { self.dir.join("sparse") }
    pub fn checkpoints_dir(&self) -> PathBuf { self.dir.join("checkpoints") }
    pub fn database_path(&self) -> PathBuf { self.dir.join("colmap.db") }
}
```

`lib.rs`: `pub mod project;`

- [ ] **Step 4: Run tests, verify pass**

Run: `cargo test -p og-core`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/og-core && git commit -m "feat(core): project model with on-disk layout and manifest"
```

---

### Task 3: og-core pipeline state machine

**Files:**
- Create: `crates/og-core/src/pipeline.rs`
- Modify: `crates/og-core/src/lib.rs`

**Interfaces:**
- Produces:
  - `pub enum Stage { Import, Poses, Train, Export }`
  - `pub enum StageStatus { Blocked, Ready, Running, Done, Failed(String) }`
  - `pub struct Pipeline` — `pub fn from_project(p: &Project) -> Pipeline`, `pub fn status(&self, s: Stage) -> StageStatus`, `pub fn set_running(&mut self, s: Stage)`, `pub fn set_done(&mut self, s: Stage)`, `pub fn set_failed(&mut self, s: Stage, msg: String)`
  - Rule: a stage is `Ready` iff previous stage `Done` (Import always ≥ Ready). Later stages `Blocked` until then. `from_project` derives Done-ness: Import done if `image_count > 0`, Poses done if `sfm.done`, Train done if `train.last_checkpoint.is_some()`.

- [ ] **Step 1: Write failing tests** (`#[cfg(test)]` in `pipeline.rs`)

```rust
#[test]
fn fresh_project_only_import_ready() {
    let tmp = tempfile::tempdir().unwrap();
    let p = Project::create(tmp.path(), "x").unwrap();
    let pl = Pipeline::from_project(&p);
    assert_eq!(pl.status(Stage::Import), StageStatus::Ready);
    assert_eq!(pl.status(Stage::Poses), StageStatus::Blocked);
    assert_eq!(pl.status(Stage::Train), StageStatus::Blocked);
    assert_eq!(pl.status(Stage::Export), StageStatus::Blocked);
}

#[test]
fn stages_unlock_in_order() {
    let tmp = tempfile::tempdir().unwrap();
    let mut p = Project::create(tmp.path(), "x").unwrap();
    p.meta.import.image_count = 10;
    p.meta.sfm.done = true;
    let pl = Pipeline::from_project(&p);
    assert_eq!(pl.status(Stage::Import), StageStatus::Done);
    assert_eq!(pl.status(Stage::Poses), StageStatus::Done);
    assert_eq!(pl.status(Stage::Train), StageStatus::Ready);
    assert_eq!(pl.status(Stage::Export), StageStatus::Blocked);
}

#[test]
fn failure_is_sticky_and_downstream_blocked() {
    let tmp = tempfile::tempdir().unwrap();
    let mut p = Project::create(tmp.path(), "x").unwrap();
    p.meta.import.image_count = 10;
    let mut pl = Pipeline::from_project(&p);
    pl.set_running(Stage::Poses);
    pl.set_failed(Stage::Poses, "boom".into());
    assert_eq!(pl.status(Stage::Poses), StageStatus::Failed("boom".into()));
    assert_eq!(pl.status(Stage::Train), StageStatus::Blocked);
}
```

- [ ] **Step 2: Run, verify fail** — `cargo test -p og-core pipeline` → compile error.

- [ ] **Step 3: Implement** — `Pipeline` stores `[StageStatus; 4]` plus derives `Blocked`/`Ready` dynamically in `status()` from predecessor Done-ness; explicit `Running/Done/Failed` set by mutators override. `Stage` gets `pub fn all() -> [Stage; 4]` and `Display` ("Import", "Poses", "Train", "Export"). `StageStatus` derives `Clone, Debug, PartialEq`.

- [ ] **Step 4: Run, verify pass** — `cargo test -p og-core` all green.

- [ ] **Step 5: Commit** — `git commit -m "feat(core): pipeline stage state machine"`

---

### Task 4: og-io image import

**Files:**
- Create: `crates/og-io/src/images.rs`
- Modify: `crates/og-io/src/lib.rs`, `crates/og-io/Cargo.toml` (deps: image, thiserror; dev: tempfile)

**Interfaces:**
- Produces: `og_io::images::import_images(sources: &[PathBuf], dest_dir: &Path) -> Result<ImportReport, ImportError>`
  - Copies supported files (jpg/jpeg/png/webp, case-insensitive) into `dest_dir` as `frame_00001.<ext>` … in sorted source order; skips unsupported with reason.
  - `ImportReport { pub imported: u32, pub skipped: Vec<(PathBuf, String)> }`

- [ ] **Step 1: Failing tests** — create tmp dir with `a.jpg`, `b.png` (write 2×2 real images via `image` crate), `notes.txt`; assert `imported == 2`, files named `frame_00001.jpg`, `frame_00002.png` exist in dest, `skipped` holds `notes.txt`. Second test: empty source list → `ImportError::NoImages`.

- [ ] **Step 2: Run, verify fail.**

- [ ] **Step 3: Implement** — extension whitelist, `std::fs::copy`, zero-padded 5-digit numbering, sorted input. Error enum: `NoImages`, `Io(#[from] std::io::Error)`.

- [ ] **Step 4: Run, verify pass** — `cargo test -p og-io`.

- [ ] **Step 5: Commit** — `git commit -m "feat(io): image import with normalization and skip report"`

---

### Task 5: og-io video import (GStreamer)

**Files:**
- Create: `crates/og-io/src/video.rs`, `crates/og-io/src/sharpness.rs`
- Modify: `crates/og-io/src/lib.rs`, `crates/og-io/Cargo.toml` (deps: gstreamer = "0.24", gstreamer-app = "0.24" — use latest compatible with system GStreamer; image)

**Interfaces:**
- Produces:
  - `og_io::video::extract_frames(video: &Path, dest_dir: &Path, opts: &ExtractOptions, progress: impl FnMut(u32)) -> Result<ImportReport, ImportError>`
  - `ExtractOptions { pub every_nth: u32, pub sharpness_window: u32 }` — decode all frames; from each consecutive window of `every_nth` frames keep the sharpest (variance-of-Laplacian); `sharpness_window == 0` disables scoring (keep every nth directly). Frames written as `frame_%05d.jpg` (quality 92).
  - `og_io::sharpness::variance_of_laplacian(gray: &[u8], w: u32, h: u32) -> f64`

- [ ] **Step 1: Failing test for sharpness** — flat gray image scores ~0.0; same image with random noise scores higher; checkerboard scores higher than blurred checkerboard (box-blur helper in test).

- [ ] **Step 2: Run, verify fail.**

- [ ] **Step 3: Implement `variance_of_laplacian`** — 3×3 Laplacian kernel `[0,1,0,1,-4,1,0,1,0]`, accumulate mean and M2 (Welford) over interior pixels, return variance.

- [ ] **Step 4: Run sharpness tests, verify pass.**

- [ ] **Step 5: Failing test for extraction** — `#[test]` gated: skip (return early, print skip note) if `gst::init()` fails. Build 30-frame test video in tmp with pipeline `videotestsrc num-buffers=30 ! video/x-raw,width=64,height=64 ! x264enc ! mp4mux ! filesink`; then `extract_frames` with `every_nth=10` → assert 3 jpgs, progress called.

- [ ] **Step 6: Implement extraction** — GStreamer `uridecodebin ! videoconvert ! video/x-raw,format=RGB ! appsink`; pull samples via `gstreamer_app::AppSink`, convert to `image::RgbImage`, score with grayscale copy, keep per-window best, write jpgs.

- [ ] **Step 7: Run, verify pass** — `cargo test -p og-io`.

- [ ] **Step 8: Commit** — `git commit -m "feat(io): video frame extraction with sharpness selection"`

---

### Task 6: og-io SPZ export writer

**Files:**
- Create: `crates/og-io/src/spz.rs`
- Modify: `crates/og-io/src/lib.rs`, `crates/og-io/Cargo.toml` (dep: flate2 = "1")

**Interfaces:**
- Consumes: nothing internal — takes plain slices so og-train can feed CPU-side splat data without og-io depending on burn.
- Produces: `og_io::spz::write_spz(w: impl Write, splats: &SplatBuffers) -> Result<(), SpzError>`
  - `SplatBuffers { pub means: Vec<[f32;3]>, pub scales: Vec<[f32;3]>, pub rotations: Vec<[f32;4]>, pub alphas: Vec<f32>, pub colors: Vec<[f32;3]>, pub sh: Vec<f32>, pub sh_degree: u8 }`
  - Implements SPZ v2 (Niantic spec: gzip stream; header magic `0x5053474e` ("NGSP"), version 2, uint32 numPoints, uint8 shDegree, uint8 fractionalBits=12, uint8 flags=0, uint8 reserved=0; then packed positions (24-bit fixed point), alphas (u8 sigmoid-encoded), colors (u8), scales (u8 log-encoded), rotations (3×u8 smallest-three… follow spec at https://github.com/nianticlabs/spz `src/cc/load-spz.cc` exactly).

- [ ] **Step 1: Failing tests** — write 2 known splats, gunzip result in test (flate2 read), assert: magic bytes, version==2, numPoints==2, shDegree matches, total payload length equals spec-computed size for 2 points at degree 0.

- [ ] **Step 2: Run, verify fail.**

- [ ] **Step 3: Implement per Niantic reference** (packing order positions→alphas→colors→scales→rotations→sh, little-endian, gzip via `flate2::write::GzEncoder`).

- [ ] **Step 4: Run, verify pass.**

- [ ] **Step 5: Commit** — `git commit -m "feat(io): SPZ v2 export writer"`

---

### Task 7: SfM binaries fetch script

**Files:**
- Create: `scripts/fetch-sfm.sh` (executable)
- Create: `docs/DEVELOPMENT.md`

**Interfaces:**
- Produces: `vendor/sfm/bin/colmap`, `vendor/sfm/bin/glomap` runnable on this machine (og-sfm discovery in Task 8 looks here).

- [ ] **Step 1: Write `scripts/fetch-sfm.sh`**

```bash
#!/usr/bin/env bash
# Fetches COLMAP + GLOMAP (CUDA-free builds) from conda-forge into vendor/sfm
# using micromamba. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/vendor/sfm"
MAMBA="$DEST/micromamba"
mkdir -p "$DEST"
if [ ! -x "$MAMBA" ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C "$DEST" --strip-components=1 bin/micromamba
  mv "$DEST/micromamba" "$MAMBA" 2>/dev/null || true
fi
"$MAMBA" create -y -r "$DEST/mamba" -p "$DEST/env" -c conda-forge colmap glomap
mkdir -p "$DEST/bin"
ln -sf "$DEST/env/bin/colmap" "$DEST/bin/colmap"
ln -sf "$DEST/env/bin/glomap" "$DEST/bin/glomap"
"$DEST/bin/colmap" --help >/dev/null && echo "colmap OK"
"$DEST/bin/glomap" --help >/dev/null && echo "glomap OK"
```

Note: conda-forge package name for glomap is `glomap`; if the tarball layout from micromamba's API changes, fall back to documented install: `curl micro.mamba.pm/install.sh`. Verify both binaries print help.

- [ ] **Step 2: Run it** — `bash scripts/fetch-sfm.sh`
Expected: ends with `colmap OK` and `glomap OK`. (~1 GB download; fine on dev machine.)

- [ ] **Step 3: Write `docs/DEVELOPMENT.md`** — prerequisites (Rust, GTK4/libadwaita devel packages, GStreamer plugins, `scripts/fetch-sfm.sh`), how to run tests including `--ignored` GPU/SfM tiers.

- [ ] **Step 4: Commit** — `git add scripts docs && git commit -m "chore: sfm binaries fetch script and dev docs"` (vendor/ is gitignored).

---

### Task 8: og-sfm pipeline runner

**Files:**
- Create: `crates/og-sfm/src/discover.rs`, `crates/og-sfm/src/progress.rs`, `crates/og-sfm/src/runner.rs`
- Create: `crates/og-sfm/tests/fixtures/feature_log.txt`, `matcher_log.txt` (captured or hand-written COLMAP-format lines)
- Modify: `crates/og-sfm/src/lib.rs`, `crates/og-sfm/Cargo.toml` (deps: tokio, tokio-util = "0.7", thiserror, tracing; dev: tempfile)

**Interfaces:**
- Produces:
  - `og_sfm::discover::find_binaries() -> Result<SfmBinaries, SfmError>` — order: env `OPENGAUSSIAN_SFM_DIR` (expects `bin/colmap`, `bin/glomap` inside) → `<exe_dir>/../vendor/sfm/bin` → workspace `vendor/sfm/bin` (dev) → `$PATH`. `SfmBinaries { pub colmap: PathBuf, pub glomap: PathBuf }`
  - `og_sfm::runner::run_sfm(bins: &SfmBinaries, images_dir: &Path, database: &Path, sparse_out: &Path, matcher: Matcher, events: tokio::sync::mpsc::Sender<SfmEvent>, cancel: tokio_util::sync::CancellationToken) -> Result<SfmResult, SfmError>` (async)
  - `enum Matcher { Sequential, Exhaustive }` (Sequential for video-sourced, Exhaustive for unordered photos)
  - `enum SfmEvent { Phase(SfmPhase), Progress { done: u32, total: u32 }, Log(String) }`; `enum SfmPhase { Features, Matching, Mapping }`
  - `SfmResult { pub registered: u32, pub total: u32 }` — parsed from resulting `sparse/0` via `colmap-reader` (count images) vs input image count.
  - `SfmError` variants: `BinariesNotFound`, `TooFewRegistered { registered: u32, total: u32 }` (< 3 or < 20% of total), `ProcessFailed { phase: SfmPhase, stderr_tail: String }`, `Cancelled`, `Io(std::io::Error)`
- Consumes: colmap-reader (pinned brush rev) for reading `sparse/0/images.bin`.

- [ ] **Step 1: Failing tests for progress parser** — `progress.rs` exposes `pub fn parse_line(line: &str) -> Option<(u32, u32)>` matching COLMAP's `Processed file [123/456]` and `Matching block [12/34, 5/34]` and `Matching image [7/50]` forms (regex `\[(\d+)/(\d+)`); fixture-file test feeds every line of `tests/fixtures/*.txt`, asserts monotonic progress and final == total.

- [ ] **Step 2: Run, verify fail; implement parser; verify pass.**

- [ ] **Step 3: Failing test for discovery** — with `OPENGAUSSIAN_SFM_DIR` pointed at tmp dir containing exec-bit stub shell scripts `bin/colmap`, `bin/glomap`, `find_binaries()` returns those paths; with nothing set and empty PATH, returns `BinariesNotFound`. (Use a serial-test guard or set env within one test to avoid env races: add dev-dep `serial_test = "3"`, mark env tests `#[serial]`.)

- [ ] **Step 4: Implement discovery; verify pass.**

- [ ] **Step 5: Failing test for runner with stub binaries** — stub `colmap` script: prints 3 `Processed file [i/3]` lines for `feature_extractor`, matcher lines for `exhaustive_matcher`, exits 0; stub `glomap` creates `$output_path/0/` and copies pre-made minimal `images.bin`/`cameras.bin`/`points3D.bin` fixtures (generate fixtures in test setup by writing via colmap-reader's binary format — if colmap-reader has no writer, hand-assemble bytes for a 3-image model in a test helper; format documented at colmap.github.io/format.html). Assert: events sequence has all 3 phases, `SfmResult{registered:3}`.
  Second test: stub colmap exits 1 with stderr → `ProcessFailed` with stderr tail.
  Third test: cancel token fired mid-run → `Cancelled`, child killed.

- [ ] **Step 6: Implement runner** — `tokio::process::Command` per phase:
  1. `colmap feature_extractor --database_path <db> --image_path <images> --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV`
  2. `colmap {sequential|exhaustive}_matcher --database_path <db>`
  3. `glomap mapper --database_path <db> --image_path <images> --output_path <sparse_out>`
  Stream stdout+stderr lines: parse progress, forward raw lines as `Log`. Kill on cancel (`child.kill()`). After mapping, read `sparse_out/0/images.bin` with colmap-reader to count registered; apply `TooFewRegistered` rule.
  GPU flags: do NOT pass `--SiftExtraction.use_gpu` (COLMAP autodetects; conda-forge build may be CPU-only SIFT — acceptable).

- [ ] **Step 7: Run all og-sfm tests, verify pass.**

- [ ] **Step 8: `#[ignore]` integration test with real binaries** — requires `vendor/sfm` + a mini image set: generate 6 renders of a textured cube via `image` crate? No — synthetic featureless images won't register. Instead: test is `#[ignore]`, takes dataset dir from env `OPENGAUSSIAN_TEST_DATASET` (documented in DEVELOPMENT.md; Task 17 provides a downloader). Body: run full `run_sfm`, assert `registered >= 3`.

- [ ] **Step 9: Commit** — `git commit -m "feat(sfm): colmap+glomap runner with progress events and discovery"`

---

### Task 9: og-train brush wrapper

**Files:**
- Create: `crates/og-train/src/lib.rs` (replace stub), `crates/og-train/src/settings.rs`, `crates/og-train/src/session.rs`
- Modify: `crates/og-train/Cargo.toml` (deps: brush-process, brush-render, brush-serde, brush-vfs, tokio, tokio-stream, tokio-util = "0.7", anyhow, thiserror, glam)

**Interfaces:**
- Consumes: project layout from Task 2 — training data source is the project dir itself (brush-dataset natively loads a dir containing `images/` + `sparse/0/`).
- Produces:
  - `og_train::settings::TrainSettings { pub total_steps: u32, pub sh_degree: u32, pub max_splats: u32, pub max_resolution: u32, pub eval_every: u32 }` with `Default` (30_000, 3, 3_000_000, 1920, 1000)
  - `og_train::session::TrainSession::start(project_dir: PathBuf, settings: TrainSettings) -> TrainSession`
  - `TrainSession` methods: `pub fn events(&mut self) -> tokio::sync::mpsc::Receiver<TrainEvent>` (taken once), `pub fn splats(&self) -> brush_process::slot::Slot<brush_render::Splats>` (re-exported as `og_train::SplatView`), `pub fn pause(&self)`, `pub fn resume(&self)`, `pub fn stop(&self)`, `pub async fn export_ply(&self, path: &Path) -> anyhow::Result<()>` (latest splats → `brush_serde::splat_to_ply` → file), `pub async fn read_splats(&self) -> Option<RawSplats>` where `RawSplats { means: Vec<[f32;3]>, scales: Vec<[f32;3]>, rotations: Vec<[f32;4]>, alphas: Vec<f32>, colors: Vec<[f32;3]>, sh: Vec<f32>, sh_degree: u8 }` (CPU readback via burn `into_data()`); the app converts `RawSplats` → `og_io::spz::SplatBuffers` field-for-field.
  - `pub enum TrainEvent { Loading, DatasetReady { views: u32 }, Step { iter: u32, total: u32 }, Refined { splat_count: u32 }, Eval { iter: u32, psnr: f32, ssim: f32 }, SplatsUpdated { count: u32 }, Warning(String), Done, Failed(String) }`
  - `pub use brush_process::{burn_init_setup, burn_init_device};` re-export so the app/viewer share one wgpu device.
- Pause semantics: brush's stream only advances when polled; the session's driver task awaits a `tokio::sync::watch::Receiver<bool>` gate before each `stream.next()` — pause = set false, resume = true, stop = cancel token aborts driver and drops stream.

- [ ] **Step 1: Failing unit tests (no GPU)** — settings→config mapping: build brush `TrainStreamConfig` default via the `config_fn` path is GPU-free? It is plain data (clap/serde derive) — construct `TrainStreamConfig::parse_from(["x"])` and apply `apply_settings(&mut cfg, &TrainSettings{...})`; assert changed fields. **Verify field names against pinned rev** (`brush_train::config::TrainConfig` — total steps field, max splat count field; `LoadDatasetConfig.max_resolution`, `eval_split_every`; `ModelConfig.sh_degree`; `ProcessConfig.eval_every`) and encode the real names in both test and impl.
  Also: `ProcessMessage → TrainEvent` mapping test for each variant (construct `ProcessMessage`s with dummy data where constructible without GPU; skip `SplatsUpdated` if `Splats` needs a device — map it in code, cover via ignored e2e).

- [ ] **Step 2: Run, verify fail; implement `settings.rs` mapping; verify pass.**

- [ ] **Step 3: Implement `session.rs`**

```rust
pub struct TrainSession {
    events_rx: Option<mpsc::Receiver<TrainEvent>>,
    splat_view: Slot<Splats>,
    gate: watch::Sender<bool>,
    cancel: CancellationToken,
    driver: tokio::task::JoinHandle<()>,
}

impl TrainSession {
    pub fn start(project_dir: PathBuf, settings: TrainSettings) -> Self {
        let (tx, rx) = mpsc::channel(256);
        let (gate_tx, gate_rx) = watch::channel(true);
        let cancel = CancellationToken::new();
        let running = brush_process::create_process(
            DataSource::Path(project_dir.to_string_lossy().into_owned()),
            move |mut cfg| async move { apply_settings(&mut cfg, &settings); Some(cfg) },
        );
        let splat_view = running.splat_view.clone();
        let driver = tokio::spawn(drive(running.stream, tx, gate_rx, cancel.clone()));
        Self { events_rx: Some(rx), splat_view, gate: gate_tx, cancel, driver }
    }
}

async fn drive(mut stream: Pin<Box<dyn ProcessStream>>, tx: mpsc::Sender<TrainEvent>,
               mut gate: watch::Receiver<bool>, cancel: CancellationToken) {
    loop {
        while !*gate.borrow() {
            if gate.changed().await.is_err() { return; }
        }
        tokio::select! {
            _ = cancel.cancelled() => return,
            msg = stream.next() => match msg {
                Some(Ok(m)) => { if tx.send(map_message(m)).await.is_err() { return; } }
                Some(Err(e)) => { let _ = tx.send(TrainEvent::Failed(e.to_string())).await; return; }
                None => { let _ = tx.send(TrainEvent::Done).await; return; }
            },
        }
    }
}
```

(`map_message` folds `TrainMessage::TrainStep{iter,..}` → `Step`, `RefineStep` → `Refined`, `EvalResult` → `Eval`, `ProcessMessage::SplatsUpdated{num_splats,..}` → `SplatsUpdated`, `Warning` → `Warning`, `DoneTraining` → `Done`; `Dataset` → `DatasetReady` with `dataset.train.views.len() as u32` — check actual `brush_dataset::Dataset` shape at pinned rev.)

- [ ] **Step 4: `cargo check -p og-train` clean; unit tests pass.**

- [ ] **Step 5: `#[ignore]` GPU e2e smoke** — requires GPU + `OPENGAUSSIAN_TEST_DATASET` (COLMAP-format dir): start session with `total_steps: 200`, collect events until `Done` (600s timeout), assert ≥1 `Step`, ≥1 `SplatsUpdated`, `splat_view.latest().is_some()`, then `export_ply` to tmp and assert file starts with `ply\n` bytes and > 10 kB.

Run: `cargo test -p og-train -- --ignored` (on this machine, after Task 17's dataset fetch; if run before that, document skip).

- [ ] **Step 6: Commit** — `git commit -m "feat(train): brush training session with pause/resume and export"`

---

### Task 10: og-viewer renderer

**Files:**
- Create: `crates/og-viewer/src/camera_rig.rs`, `crates/og-viewer/src/renderer.rs`, `crates/og-viewer/src/overlay.rs`, `crates/og-viewer/src/overlay.wgsl`
- Modify: `crates/og-viewer/src/lib.rs`, `crates/og-viewer/Cargo.toml` (deps: brush-render, brush-process, glam, bytemuck; wgpu via the exact version brush's burn resolves — add `wgpu = "<same>"` after checking `cargo tree -p burn-wgpu | grep ' wgpu '`, per Global Constraints)

**Interfaces:**
- Consumes: `brush_render::{Splats, camera::Camera, render_splats, TextureMode}`; `og_train::SplatView`.
- Produces:
  - `og_viewer::camera_rig::CameraRig` — orbit state `{ target: Vec3, distance: f32, yaw: f32, pitch: f32, fov_y: f64 }`; `pub fn orbit(&mut self, dx: f32, dy: f32)`, `pub fn pan(&mut self, dx: f32, dy: f32)`, `pub fn zoom(&mut self, delta: f32)`, `pub fn fly(&mut self, forward: f32, right: f32, up: f32, dt: f32)`, `pub fn to_camera(&self, aspect: f32) -> brush_render::camera::Camera`
  - `og_viewer::renderer::Viewer::new() -> Viewer` (async; owns wgpu instance/device/queue, calls `og_train::burn_init_device(adapter, device, queue)` once so burn shares it)
  - `Viewer::render_splats_rgba(&mut self, splats: &Splats, cam: &Camera, w: u32, h: u32) -> RgbaFrame` (async) — `render_splats(...)` → tensor `into_data_async()` → `RgbaFrame { pub width: u32, pub height: u32, pub rgba: Vec<u8> }` (convert f32 [0,1] HWC to u8 RGBA)
  - `Viewer::render_overlay_rgba(&mut self, points: &[PointVertex], frusta: &[FrustumLines], cam: &Camera, w: u32, h: u32) -> RgbaFrame` — own wgpu pipeline: point list + line list, depth-less alpha-over; `PointVertex { pos: [f32;3], color: [f32;3] }`; `pub fn frustum_lines(cam_pos: Vec3, cam_rot: Quat, fov_x: f64, fov_y: f64, scale: f32) -> FrustumLines` (`FrustumLines { pub verts: [[f32;3]; 16] }` — 8 lines as pairs)
  - `og_viewer::load_sparse(sparse0: &Path) -> anyhow::Result<(Vec<PointVertex>, Vec<FrustumLines>)>` — via colmap-reader (points3D with RGB, image poses → frusta). Note COLMAP stores world-to-cam; invert to cam-to-world for frusta placement.
- The app composites overlay above splat frame (or requests overlay only, pre-SfM). Single `render` entry: `Viewer::render_scene(&mut self, scene: SceneInput, cam, w, h) -> RgbaFrame` where `SceneInput { splats: Option<&Splats>, points: &[PointVertex], frusta: &[FrustumLines], show_overlay: bool }` — implement compositing on GPU target texture then one readback.

- [ ] **Step 1: Failing tests for CameraRig** (pure math, no GPU) — orbit changes yaw/pitch with pitch clamped to ±89°; zoom multiplies distance (clamped min 0.01); `to_camera` at yaw=0,pitch=0,distance=5,target=origin → position ≈ (0,0,5) looking at origin (assert rotation transforms -Z to point at target within 1e-4).

- [ ] **Step 2: Run, verify fail; implement rig; verify pass.**

- [ ] **Step 3: Failing test for `frustum_lines`** — identity pose, fov 90°: near-plane corners at expected ±scale offsets.

- [ ] **Step 4: Implement overlay pipeline + `load_sparse` + `Viewer`.** Overlay WGSL: vertex = `pos * view_proj`, point primitive via 1px point-list (wgpu PointList), frusta via LineList; uniform buffer holds `view_proj: mat4x4<f32>`. Build view-proj from `Camera` fields (perspective from fov_x/fov_y, view from position/rotation inverse).

- [ ] **Step 5: `#[ignore]` GPU smoke tests** — (a) overlay: render 1000 random colored points, assert some non-zero pixels; (b) splats: `brush_train::create_random_splats(RandomSplatsConfig::default(), device)`-style init (check exact constructor at pinned rev) rendered via `render_scene`, assert non-uniform output.

Run: `cargo test -p og-viewer -- --ignored` on this machine.
Expected: pass (RTX 4070 present).

- [ ] **Step 6: Commit** — `git commit -m "feat(viewer): wgpu splat+overlay renderer with orbit/fly camera"`

---

### Task 11: GTK app shell

**Files:**
- Create: `apps/opengaussian/src/app.rs`, `apps/opengaussian/src/window.rs`, `apps/opengaussian/src/welcome.rs`
- Modify: `apps/opengaussian/src/main.rs`, `apps/opengaussian/Cargo.toml` (deps: gtk4 = { version = "0.11", features = ["v4_14"] }, libadwaita = { version = "0.8", features = ["v1_7"] }, og-core, tokio, tracing-subscriber, glib runtime bridging)

**Interfaces:**
- Consumes: `og_core::project::Project`, `og_core::pipeline::{Stage, StageStatus, Pipeline}`.
- Produces:
  - `main.rs` — builds a global tokio runtime (`once_cell`/`std::sync::OnceLock`), `pub fn runtime() -> &'static tokio::runtime::Runtime`, then `adw::Application` with app ID `org.opengaussian.OpenGaussian`, runs `Window`.
  - `window.rs` — `pub struct Window` (subclass of `adw::ApplicationWindow` via gtk4-rs subclassing) hosting `adw::NavigationSplitView`: sidebar `gtk::ListBox` of 4 stage rows (name + status icon), content = placeholder `adw::StatusPage` per stage for now. `pub fn set_project(&self, p: Project)` swaps welcome → pipeline view, stores `Rc<RefCell<Project>>`, refreshes sidebar statuses from `Pipeline::from_project`.
  - `welcome.rs` — `adw::StatusPage` with New Project (folder-create dialog via `gtk::FileDialog::select_folder` + name entry in `adw::AlertDialog`) and Open Project buttons; recent projects list stored in gsettings-free JSON at `glib::user_config_dir()/opengaussian/recent.json` (max 10 entries).
- Pattern note for all UI tasks: UI structs are gtk subclasses (`glib::wrapper!` + `ObjectSubclass`), stage panels get a `SignalHandler`-free callback wiring via closures with `#[weak]` `glib::clone!`. Async pipeline calls: `runtime().spawn(...)` + `tokio::sync::mpsc` → `glib::spawn_future_local` receiver loop updating widgets.

- [ ] **Step 1: Implement main.rs + app.rs + window.rs + welcome.rs.** No unit tests for GTK widgets (would need a display); compile gate + manual smoke instead.

- [ ] **Step 2: Build** — `cargo build -p opengaussian`. Expected: clean.

- [ ] **Step 3: Manual smoke (needs display)** — run `cargo run -p opengaussian`; verify: window opens, welcome page shows, New Project creates dir with `project.json` and switches to pipeline view with Import row `Ready`, others `Blocked`; reopen app → project in recents; Open works. Record what was checked in the commit message body.

- [ ] **Step 4: Commit** — `git commit -m "feat(app): adwaita shell with welcome flow and stage sidebar"`

---

### Task 12: Viewport widget

**Files:**
- Create: `apps/opengaussian/src/viewport.rs`
- Modify: `apps/opengaussian/src/window.rs` (content pane = vertical split: viewport on top, stage panel below), `apps/opengaussian/Cargo.toml` (add og-viewer, og-train, bytemuck)

**Interfaces:**
- Consumes: `og_viewer::{Viewer, CameraRig, PointVertex, FrustumLines, RgbaFrame}`; `og_train::SplatView`.
- Produces: `pub struct Viewport` (subclass of `gtk::Widget`) —
  - `pub fn set_scene_overlay(&self, points: Vec<PointVertex>, frusta: Vec<FrustumLines>)`
  - `pub fn set_splat_view(&self, view: og_train::SplatView)` (viewport polls `view.latest()` each render tick while set)
  - `pub fn clear(&self)`
  - Internals: owns `CameraRig`; input via `GtkGestureDrag` (orbit; +Shift = pan), `GtkEventControllerScroll` (zoom), `GtkEventControllerKey` WASD+QE (fly, while focused). Render loop: `add_tick_callback`; each tick (throttled to ≤30 fps render requests, skip if a render is in flight) sends `(rig snapshot, size)` request over mpsc to a render task on `runtime()`; result `RgbaFrame` comes back via channel → `gdk::MemoryTexture::new(w, h, gdk::MemoryFormat::R8g8b8a8, &glib::Bytes::from(&frame.rgba), stride)` stored; widget `snapshot()` vfunc appends the texture scaled to widget bounds. Widget requests min size 320×240, hexpand/vexpand.
  - The render task lazily constructs `Viewer::new()` on first request (this is also what calls `burn_init_device`, so it MUST run before any `TrainSession::start` — enforce: window constructs Viewport and triggers one warm-up render at startup).
  - **No-GPU handling (spec requirement):** if `Viewer::new()` fails (no Vulkan adapter), the Viewport shows an `adw::StatusPage` ("No compatible GPU found — OpenGaussian needs a Vulkan-capable GPU.") instead of the canvas, and Window disables the Train stage row.

- [ ] **Step 1: Implement viewport.rs and mount in window.**

- [ ] **Step 2: Build** — `cargo build -p opengaussian` clean.

- [ ] **Step 3: Manual smoke** — temporary debug action (menu item "Debug ▸ Random splats", kept behind `cfg(debug_assertions)`): generates random splats via brush and sets them; verify orbit/zoom/pan/fly work, no UI stutter (render off main thread), resizing window keeps aspect. 

- [ ] **Step 4: Commit** — `git commit -m "feat(app): async wgpu viewport widget with camera controls"`

---

### Task 13: Import stage UI

**Files:**
- Create: `apps/opengaussian/src/stages/import.rs`, `apps/opengaussian/src/stages/mod.rs`
- Modify: `apps/opengaussian/src/window.rs` (real Import panel replaces placeholder), `apps/opengaussian/Cargo.toml` (add og-io)

**Interfaces:**
- Consumes: `og_io::images::import_images`, `og_io::video::{extract_frames, ExtractOptions}`, `Project` mutation + `save()`, sidebar refresh callback `Fn()` provided by Window.
- Produces: `pub struct ImportPanel` — drop target (`gtk::DropTarget` for `gio::File`) + "Add Images…"/"Add Video…" buttons (`gtk::FileDialog::open_multiple` / `open`); video path opens `adw::Dialog` with `adw::SpinRow` "Keep 1 frame every N" (default 10) and `adw::SwitchRow` "Prefer sharpest frame" (default on → `sharpness_window = every_nth`); progress via inline `gtk::ProgressBar` in panel; import runs on `runtime()`, result updates `project.meta.import`, saves, refreshes sidebar; imported thumbnails in `gtk::GridView` with `gtk::gdk::Texture::from_filename` thumbnails loaded lazily (FlowBox acceptable if simpler); skipped-file report as `adw::Toast` with count + expandable log line.

- [ ] **Step 1: Implement panel; wire into window.**
- [ ] **Step 2: Build clean.**
- [ ] **Step 3: Manual smoke** — drop a folder of images: grid fills, Import goes Done, Poses unlocks. Import a short phone video: dialog options honored, frames land in `images/`.
- [ ] **Step 4: Commit** — `git commit -m "feat(app): import stage with image/video ingestion"`

---

### Task 14: Poses stage UI

**Files:**
- Create: `apps/opengaussian/src/stages/poses.rs`
- Modify: `apps/opengaussian/src/window.rs`, `apps/opengaussian/Cargo.toml` (add og-sfm)

**Interfaces:**
- Consumes: `og_sfm::{discover::find_binaries, runner::run_sfm, Matcher, SfmEvent, SfmPhase, SfmError}`; `og_viewer::load_sparse`; `Viewport::set_scene_overlay`; project paths from Task 2.
- Produces: `pub struct PosesPanel` — matcher choice `adw::ComboRow` (Auto: Sequential if import source was video, else Exhaustive), Run button; running state shows phase label + progress bar (indeterminate/pulse during Mapping) + Cancel button (fires CancellationToken); collapsible `gtk::Expander` "Log" with `gtk::TextView` (monospace, appends `SfmEvent::Log` lines, autoscroll); on success: update `project.meta.sfm`, save, `load_sparse` → viewport overlay, show `adw::Banner` "N of M images registered" (warning style if < 80%); on `SfmError::BinariesNotFound` show `adw::StatusPage` explaining `scripts/fetch-sfm.sh` / `OPENGAUSSIAN_SFM_DIR`; other errors → error `adw::StatusPage` with stderr tail + log expander open.

- [ ] **Step 1: Implement panel; wire.**
- [ ] **Step 2: Build clean.**
- [ ] **Step 3: Manual smoke** — real dataset (Task 17 fetcher or own photos): run; phases advance, cancel works mid-run and returns panel to Ready; on completion sparse cloud + frusta visible in viewport; Train unlocks.
- [ ] **Step 4: Commit** — `git commit -m "feat(app): poses stage running colmap+glomap with live log"`

---

### Task 15: Train stage UI

**Files:**
- Create: `apps/opengaussian/src/stages/train.rs`, `apps/opengaussian/src/metrics_chart.rs`
- Modify: `apps/opengaussian/src/window.rs`

**Interfaces:**
- Consumes: `og_train::{TrainSession, TrainSettings, TrainEvent}`; `Viewport::set_splat_view`.
- Produces:
  - `pub struct MetricsChart` (subclass `gtk::DrawingArea`) — `pub fn push(&self, series: Series, iter: u32, value: f32)` (`enum Series { Psnr, SplatCount }`), draws two normalized polylines via cairo with last-value labels; ring buffer 4096 points/series.
  - `pub struct TrainPanel` — settings `adw::PreferencesGroup`: Steps (SpinRow 1k–100k, default 30k), SH degree (SpinRow 0–3, default 3), Max splats (SpinRow, default 3M), Max resolution (SpinRow, default 1920), Eval every (SpinRow, default 1000). Buttons: Start / Pause–Resume (toggle) / Stop (confirm via `adw::AlertDialog` — "Stop training? Current splats stay available for export."). Readouts: iter/total progress bar, splat count label, elapsed. Event loop: `glib::spawn_future_local` consuming `session.events()`; `SplatsUpdated` keeps viewport live (splat view already streams via Slot); `Eval` → chart Psnr; `Refined` → chart SplatCount; `Done`/`Failed` → toast + state reset; on `Done` set `project.meta.train.last_checkpoint = Some("final".into())`, save, unlock Export.
  - Settings are not persisted into `project.json` in v1 — defaults each run (spec lists advanced profiles as milestone 3).
  - **OOM retry (spec requirement):** if a `TrainEvent::Failed` message matches out-of-memory (case-insensitive contains "out of memory", "OutOfMemory", or "allocation"), TrainPanel automatically restarts the session once with `max_splats` halved and `max_resolution` capped at 1600, and shows a toast "Ran out of GPU memory — retrying with reduced settings." Second failure surfaces normally.

- [ ] **Step 1: Implement chart + panel; wire.**
- [ ] **Step 2: Build clean.**
- [ ] **Step 3: Manual smoke on real dataset** — start training: live splats appear in viewport within first refine cycles and sharpen over time; pause freezes GPU load (check `nvidia-smi`), resume continues; PSNR curve trends up; stop mid-run leaves viewer interactive with last splats.
- [ ] **Step 4: Commit** — `git commit -m "feat(app): train stage with live preview, metrics, pause/stop"`

---

### Task 16: Export stage UI

**Files:**
- Create: `apps/opengaussian/src/stages/export.rs`
- Modify: `apps/opengaussian/src/window.rs`

**Interfaces:**
- Consumes: `og_train::TrainSession::{export_ply, read_splats}` (Window keeps the finished/stopped session alive until project close or new training run), `og_io::spz::{write_spz, SplatBuffers}`.
- Produces: `pub struct ExportPanel` — format `adw::ComboRow` (PLY — universal / SPZ — compact), destination via `gtk::FileDialog::save` (suggested name `<project>.<ext>`), Export button with spinner; success toast with "Open folder" action (`gio::AppInfo::launch_default_for_uri` on parent dir); if no session in memory but `checkpoints/` has a brush-exported ply (brush's `export_every` writes into project export path — configure `ProcessConfig.export_path` in Task 9's `apply_settings` to `<project>/checkpoints/` and `export_name` to `checkpoint_{iter}.ply`), PLY export = copy newest checkpoint file; SPZ from checkpoint = load via `brush_serde::load_splat_from_ply` then `read_splats` path (needs GPU device — reuse viewer's).

- [ ] **Step 1: Implement panel; wire. Also adjust Task 9's `apply_settings` if checkpoint path not yet set (single source of truth in og-train).**
- [ ] **Step 2: Build clean; `cargo test --workspace` still green.**
- [ ] **Step 3: Manual smoke** — export PLY after a training run; open exported file in an external splat viewer if available, else assert loads back via debug menu "Open PLY in viewport" (add behind `cfg(debug_assertions)`: `load_splat_from_ply` → viewport). Export SPZ; verify gunzip-able and plausible size (SPZ ≈ 10–20% of PLY).
- [ ] **Step 4: Commit** — `git commit -m "feat(app): export stage with PLY and SPZ"`

---

### Task 17: E2E test, dataset fetcher, README

**Files:**
- Create: `scripts/fetch-test-dataset.sh`, `tests-e2e/pipeline.rs` (new workspace member `tests-e2e` or `crates/og-core/tests/e2e.rs` — use a dedicated `xtask`-style member `tests-e2e` with `[[test]]`), `README.md`
- Modify: root `Cargo.toml` (add member), `docs/DEVELOPMENT.md`

**Interfaces:**
- Consumes: everything pipeline-side (no GTK): og-core, og-io, og-sfm, og-train.

- [ ] **Step 1: `scripts/fetch-test-dataset.sh`** — downloads a small standard capture (use the brush-endorsed mipnerf `bicycle` is too big; use `south-building` too big; pick TanksAndTemples-lite? Choose: COLMAP's `gerrard-hall` subset is large too — instead download brush's own test data if present in repo (`crates/brush-dataset` test assets) or the widely mirrored `lego` synthetic NeRF set converted… Simplest robust choice: `wget` the ~25-image "fern" LLFF sample from the official LLFF mirror and use raw `images/`). Script contract: creates `vendor/testdata/fern/images/*.jpg`, prints `dataset OK`; idempotent. If mirror choice fails at implementation time, any ≤50-image real photo folder checked into a public mirror works — requirement is only: real photos with parallax that COLMAP can register. Export env hint line: `export OPENGAUSSIAN_TEST_DATASET=$PWD/vendor/testdata/fern`.
- [ ] **Step 2: E2E `#[ignore]` test** — `import_images(dataset/images) → run_sfm → TrainSession(total_steps=500) → export_ply + write_spz`; asserts: ≥80% registered, training reaches `Done`, final `Eval` PSNR ≥ 18.0, PLY > 100 kB, SPZ smaller than PLY. Timeout 30 min.
- [ ] **Step 3: Run it on this machine** — `bash scripts/fetch-sfm.sh && bash scripts/fetch-test-dataset.sh && OPENGAUSSIAN_TEST_DATASET=vendor/testdata/fern cargo test -p tests-e2e -- --ignored --nocapture`. Expected: pass. This is the v1 acceptance gate.
- [ ] **Step 4: README.md** — what it is, screenshot placeholder comment (no fake screenshots), install/build (link DEVELOPMENT.md), pipeline walkthrough (Import → Poses → Train → Export), roadmap table (milestones 2–4 from spec), license note (GPL-3.0-or-later app, Apache-2.0 brush dependency).
- [ ] **Step 5: Full-workspace gate** — `cargo fmt --check && cargo clippy --workspace -- -D warnings && cargo test --workspace`. Fix fallout.
- [ ] **Step 6: Commit** — `git commit -m "test: end-to-end pipeline test, dataset fetcher, readme"`

---

## Task order / parallelism

Sequential is fine. If parallelizing subagents: {2,3} → {4,5,6} ∥ {7,8} ∥ {9,10} → 11 → 12 → {13,14,15,16} → 17.
