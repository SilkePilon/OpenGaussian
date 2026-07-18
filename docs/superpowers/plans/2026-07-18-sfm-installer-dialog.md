# In-App SfM Installer Dialog Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the manual `scripts/fetch-sfm.sh` step with an in-app installer dialog that detects the GPU, downloads the matching COLMAP/GLOMAP builds into the user data dir, and is reachable from first launch, the Poses step, and a menu entry.

**Architecture:** A glib-free installer engine in `og-sfm::install` (micromamba download via ureq, conda-forge solve via subprocess with streamed output); discovery gains a user-data-dir candidate that shadows `vendor/sfm`; the app adds an `adw::Dialog` (`sfm_installer.rs`) wired to a `win.install-sfm-tools` action triggered from startup, the Poses missing-tools page, and a welcome-header menu.

**Tech Stack:** Rust, ureq 2 (rustls), serde/serde_json, tokio (blocking engine run on `crate::runtime().spawn_blocking`), gtk4-rs 0.11 (v4_14) + libadwaita 0.9 (v1_7).

## Global Constraints

- No code comments in Rust code (repo convention; Cargo.toml pin comments exempt). `cargo fmt --all --check` and `cargo clippy --workspace --all-targets` clean after every task.
- Engine (og-sfm) must stay GTK/glib-free; the install destination is passed in as a parameter.
- Conda specs verbatim: `colmap=*=gpu*` (Cuda variant), `colmap=*=cpu*` (Cpu variant), `glomap=*=cpu*` always; channel `conda-forge`.
- Install destination: `<XDG data dir>/opengaussian/sfm` (`$XDG_DATA_HOME` or `~/.local/share` fallback — same path glib's `user_data_dir()` yields, but computed without glib).
- Discovery candidate order: `OPENGAUSSIAN_SFM_DIR` > user data dir > `vendor/sfm` (cwd + exe ancestors) > PATH.
- `OPENGAUSSIAN_SFM_VARIANT=cpu|gpu` overrides GPU detection (parity with the script).
- NVIDIA detection: `/proc/driver/nvidia/version` exists. Mesa-discrete detection: reuse `og_sfm::gpu::{scan_cards, pick_discrete}`.
- Micromamba: standalone static binary from `https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64` (x86_64) / `micromamba-linux-aarch64` (aarch64). No tarball extraction.
- On verification failure the `bin/` symlinks must be removed.
- A failed CUDA solve reports a distinct error so the UI auto-retries the CPU variant with a notice.
- Dialog copy: download-size hint "~400 MB download" (CPU) / "~1 GB download" (CUDA).
- `scripts/fetch-sfm.sh` stays untouched.
- Never touch `~/Pictures/Testing`; smoke runs use the existing temp-copy pattern.

---

### Task 1: `og-sfm::install` — variants, GPU detection, paths, meta (no network)

**Files:**
- Create: `crates/og-sfm/src/install.rs`
- Modify: `crates/og-sfm/src/lib.rs` (add `pub mod install;` next to the existing `pub mod` lines)
- Modify: `crates/og-sfm/Cargo.toml` (add `serde = { workspace = true }`, `serde_json = { workspace = true }` to `[dependencies]`)
- Modify: `Cargo.toml` (ensure `[workspace.dependencies]` has `serde` and `serde_json` — both already exist; no change expected, verify only)

**Interfaces:**
- Consumes: `og_sfm::gpu::{scan_cards, pick_discrete, DrmCard}` (fields `vendor: u16`, `driver: String`, `boot_vga: bool`).
- Produces (used by Tasks 2, 3, 4):
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum Variant { Cuda, Cpu }` with `pub fn colmap_spec(self) -> &'static str` (`"colmap=*=gpu*"` / `"colmap=*=cpu*"`) and `pub fn label(self) -> &'static str` (`"CUDA"` / `"CPU"`)
  - `#[derive(Clone, Debug, PartialEq, Eq)] pub enum GpuSupport { Nvidia, MesaDiscrete { driver: String }, CpuOnly }`
  - `pub fn detect_gpu_support() -> GpuSupport` and `pub fn detect_gpu_support_in(nvidia_probe: &Path, drm_root: &Path) -> GpuSupport`
  - `pub fn default_variant(support: &GpuSupport) -> Variant` (env override respected)
  - `pub fn micromamba_url(arch: &str) -> Option<&'static str>`
  - `pub fn default_install_dir() -> Option<PathBuf>` (`$XDG_DATA_HOME`/`$HOME/.local/share` + `opengaussian/sfm`)
  - `#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)] pub struct InstallMeta { pub variant: String, pub installed_at_unix: u64 }` with `pub fn load(dir: &Path) -> Option<InstallMeta>` and `pub fn save(&self, dir: &Path) -> std::io::Result<()>` (file `meta.json` in the install dir)

- [ ] **Step 1: Write the failing tests**

`crates/og-sfm/src/install.rs` (tests at the bottom of the new module):

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_specs_match_script_globs() {
        assert_eq!(Variant::Cuda.colmap_spec(), "colmap=*=gpu*");
        assert_eq!(Variant::Cpu.colmap_spec(), "colmap=*=cpu*");
    }

    #[test]
    fn micromamba_url_maps_supported_arches() {
        assert!(micromamba_url("x86_64").unwrap().ends_with("micromamba-linux-64"));
        assert!(
            micromamba_url("aarch64")
                .unwrap()
                .ends_with("micromamba-linux-aarch64")
        );
        assert_eq!(micromamba_url("riscv64"), None);
    }

    #[test]
    fn nvidia_probe_wins_over_drm() {
        let tmp = tempfile::tempdir().unwrap();
        let probe = tmp.path().join("version");
        std::fs::write(&probe, "NVRM version: ...").unwrap();
        assert_eq!(
            detect_gpu_support_in(&probe, &tmp.path().join("empty-drm")),
            GpuSupport::Nvidia
        );
    }

    #[test]
    fn missing_probe_and_no_discrete_is_cpu_only() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(
            detect_gpu_support_in(&tmp.path().join("nope"), &tmp.path().join("no-drm")),
            GpuSupport::CpuOnly
        );
    }

    #[test]
    fn default_variant_follows_support_and_env_override() {
        assert_eq!(default_variant_with(&GpuSupport::Nvidia, None), Variant::Cuda);
        assert_eq!(
            default_variant_with(&GpuSupport::MesaDiscrete { driver: "amdgpu".into() }, None),
            Variant::Cpu
        );
        assert_eq!(default_variant_with(&GpuSupport::CpuOnly, None), Variant::Cpu);
        assert_eq!(
            default_variant_with(&GpuSupport::CpuOnly, Some("gpu")),
            Variant::Cuda
        );
        assert_eq!(
            default_variant_with(&GpuSupport::Nvidia, Some("cpu")),
            Variant::Cpu
        );
        assert_eq!(
            default_variant_with(&GpuSupport::Nvidia, Some("auto")),
            Variant::Cuda
        );
    }

    #[test]
    fn meta_round_trips_through_json() {
        let tmp = tempfile::tempdir().unwrap();
        let meta = InstallMeta {
            variant: "CUDA".into(),
            installed_at_unix: 1_784_000_000,
        };
        meta.save(tmp.path()).unwrap();
        assert_eq!(InstallMeta::load(tmp.path()), Some(meta));
        assert_eq!(InstallMeta::load(&tmp.path().join("nope")), None);
    }
}
```

- [ ] **Step 2: Run tests to verify they fail to compile**

Run: `cargo test -p og-sfm install 2>&1 | head -15`
Expected: compile errors — `Variant`, `micromamba_url`, etc. not found.

- [ ] **Step 3: Implement**

```rust
use std::path::{Path, PathBuf};

use crate::gpu::{pick_discrete, scan_cards};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Cuda,
    Cpu,
}

impl Variant {
    pub fn colmap_spec(self) -> &'static str {
        match self {
            Self::Cuda => "colmap=*=gpu*",
            Self::Cpu => "colmap=*=cpu*",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Cpu => "CPU",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuSupport {
    Nvidia,
    MesaDiscrete { driver: String },
    CpuOnly,
}

pub fn detect_gpu_support() -> GpuSupport {
    detect_gpu_support_in(
        Path::new("/proc/driver/nvidia/version"),
        Path::new("/sys/class/drm"),
    )
}

pub fn detect_gpu_support_in(nvidia_probe: &Path, drm_root: &Path) -> GpuSupport {
    if nvidia_probe.exists() {
        return GpuSupport::Nvidia;
    }
    let cards = scan_cards(drm_root);
    match pick_discrete(&cards) {
        Some(card) => GpuSupport::MesaDiscrete {
            driver: card.driver.clone(),
        },
        None => GpuSupport::CpuOnly,
    }
}

pub fn default_variant(support: &GpuSupport) -> Variant {
    let override_var = std::env::var("OPENGAUSSIAN_SFM_VARIANT").ok();
    default_variant_with(support, override_var.as_deref())
}

fn default_variant_with(support: &GpuSupport, override_var: Option<&str>) -> Variant {
    match override_var {
        Some("gpu") => Variant::Cuda,
        Some("cpu") => Variant::Cpu,
        _ => match support {
            GpuSupport::Nvidia => Variant::Cuda,
            _ => Variant::Cpu,
        },
    }
}

pub fn micromamba_url(arch: &str) -> Option<&'static str> {
    match arch {
        "x86_64" => Some(
            "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64",
        ),
        "aarch64" => Some(
            "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-aarch64",
        ),
        _ => None,
    }
}

pub fn default_install_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("opengaussian/sfm"))
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct InstallMeta {
    pub variant: String,
    pub installed_at_unix: u64,
}

impl InstallMeta {
    pub fn load(dir: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(dir.join("meta.json")).ok()?;
        serde_json::from_str(&text).ok()
    }

    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(dir.join("meta.json"), text)
    }
}
```

Add `pub mod install;` to `crates/og-sfm/src/lib.rs` and the two serde deps to `crates/og-sfm/Cargo.toml`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-sfm install`
Expected: 6 tests PASS.

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add crates/og-sfm Cargo.toml Cargo.lock
git commit -m "feat(sfm): installer variants, GPU detection, install paths"
```

---

### Task 2: `og-sfm::install` — download, solve, verify (network engine)

**Files:**
- Modify: `crates/og-sfm/src/install.rs`
- Modify: `crates/og-sfm/Cargo.toml` (add `ureq = { workspace = true }`)
- Modify: `Cargo.toml` (add `ureq = "2"` to `[workspace.dependencies]`)
- Create: `crates/og-sfm/tests/install_net.rs`

**Interfaces:**
- Consumes: Task 1 (`Variant`, `InstallMeta`, `micromamba_url`).
- Produces (used by Task 4):
  - `#[derive(Debug, thiserror::Error)] pub enum InstallError { #[error("download failed: {0}")] Download(String), #[error("CUDA build solve failed")] CudaSolveFailed { log_tail: String }, #[error("package solve failed")] SolveFailed { log_tail: String }, #[error("installed binaries failed verification: {0}")] Verify(String), #[error("installation cancelled")] Cancelled, #[error(transparent)] Io(#[from] std::io::Error) }`
  - `pub fn install(dest: &Path, variant: Variant, cancel: &std::sync::atomic::AtomicBool, progress: &mut dyn FnMut(String)) -> Result<(), InstallError>` — blocking; caller runs it on a worker thread.

- [ ] **Step 1: Write the failing tests**

Unit tests appended to the `tests` module in `install.rs`:

```rust
    #[test]
    fn ensure_micromamba_skips_existing_executable() {
        let tmp = tempfile::tempdir().unwrap();
        let mm = tmp.path().join("micromamba");
        std::fs::write(&mm, "#!/bin/sh\nexit 0\n").unwrap();
        make_executable(&mm);
        ensure_micromamba(tmp.path(), &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&mm).unwrap(), b"#!/bin/sh\nexit 0\n");
    }

    #[test]
    fn verify_failure_removes_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        for name in ["colmap", "glomap"] {
            let target = env_bin.join(name);
            std::fs::write(&target, "#!/bin/sh\nexit 1\n").unwrap();
            make_executable(&target);
        }
        let err = link_and_verify(tmp.path()).unwrap_err();
        assert!(matches!(err, InstallError::Verify(_)));
        assert!(!tmp.path().join("bin/colmap").exists());
        assert!(!tmp.path().join("bin/glomap").exists());
    }

    #[test]
    fn link_and_verify_accepts_working_binaries() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        for name in ["colmap", "glomap"] {
            let target = env_bin.join(name);
            std::fs::write(&target, "#!/bin/sh\nexit 0\n").unwrap();
            make_executable(&target);
        }
        link_and_verify(tmp.path()).unwrap();
        assert!(tmp.path().join("bin/colmap").exists());
    }

    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms).unwrap();
    }
```

`crates/og-sfm/tests/install_net.rs` (real network + solver, ignored):

```rust
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

#[test]
#[ignore = "downloads micromamba + solves conda env (~400 MB); set OPENGAUSSIAN_INSTALL_TEST=1"]
fn cpu_install_end_to_end() {
    if std::env::var("OPENGAUSSIAN_INSTALL_TEST").is_err() {
        eprintln!("OPENGAUSSIAN_INSTALL_TEST not set; skipping");
        return;
    }
    let dest = std::env::var("OPENGAUSSIAN_INSTALL_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("og-install-test"));
    let cancel = AtomicBool::new(false);
    let mut lines = Vec::new();
    og_sfm::install::install(
        &dest,
        og_sfm::install::Variant::Cpu,
        &cancel,
        &mut |line| lines.push(line),
    )
    .expect("install");
    assert!(dest.join("bin/colmap").exists());
    assert!(dest.join("bin/glomap").exists());
    assert!(og_sfm::install::InstallMeta::load(&dest).is_some());
    assert!(!lines.is_empty());
}
```

- [ ] **Step 2: Verify compile failure**

Run: `cargo test -p og-sfm install 2>&1 | head -10`
Expected: `ensure_micromamba`, `link_and_verify`, `install` not found.

- [ ] **Step 3: Implement**

Append to `install.rs` (above the tests):

```rust
use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, thiserror::Error)]
pub enum InstallError {
    #[error("download failed: {0}")]
    Download(String),
    #[error("CUDA build solve failed")]
    CudaSolveFailed { log_tail: String },
    #[error("package solve failed")]
    SolveFailed { log_tail: String },
    #[error("installed binaries failed verification: {0}")]
    Verify(String),
    #[error("installation cancelled")]
    Cancelled,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub fn install(
    dest: &Path,
    variant: Variant,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(String),
) -> Result<(), InstallError> {
    std::fs::create_dir_all(dest)?;
    ensure_micromamba(dest, progress)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(InstallError::Cancelled);
    }
    solve_env(dest, variant, cancel, progress)?;
    link_and_verify(dest)?;
    InstallMeta {
        variant: variant.label().to_owned(),
        installed_at_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    }
    .save(dest)?;
    progress("Installation complete".to_owned());
    Ok(())
}

fn ensure_micromamba(dest: &Path, progress: &mut dyn FnMut(String)) -> Result<(), InstallError> {
    let mm = dest.join("micromamba");
    if is_executable_file(&mm) {
        return Ok(());
    }
    let arch = std::env::consts::ARCH;
    let url = micromamba_url(arch)
        .ok_or_else(|| InstallError::Download(format!("unsupported architecture {arch}")))?;
    progress("Downloading micromamba…".to_owned());
    let response = ureq::get(url)
        .call()
        .map_err(|e| InstallError::Download(e.to_string()))?;
    let mut bytes = Vec::new();
    response
        .into_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| InstallError::Download(e.to_string()))?;
    let tmp = dest.join("micromamba.partial");
    std::fs::write(&tmp, &bytes)?;
    make_executable_file(&tmp)?;
    std::fs::rename(&tmp, &mm)?;
    Ok(())
}

fn solve_env(
    dest: &Path,
    variant: Variant,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(String),
) -> Result<(), InstallError> {
    progress(format!(
        "Solving COLMAP ({} build) + GLOMAP from conda-forge…",
        variant.label()
    ));
    let mut child = Command::new(dest.join("micromamba"))
        .args(["create", "-y", "-r"])
        .arg(dest.join("mamba"))
        .arg("-p")
        .arg(dest.join("env"))
        .args(["-c", "conda-forge", variant.colmap_spec(), "glomap=*=cpu*"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut tail: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let stderr_thread = std::thread::spawn(move || {
        let mut lines = Vec::new();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            lines.push(line);
        }
        lines
    });
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(InstallError::Cancelled);
        }
        if tail.len() >= 40 {
            tail.pop_front();
        }
        tail.push_back(line.clone());
        progress(line);
    }
    let stderr_lines = stderr_thread.join().unwrap_or_default();
    let status = child.wait()?;
    if cancel.load(Ordering::Relaxed) {
        return Err(InstallError::Cancelled);
    }
    if !status.success() {
        tail.extend(stderr_lines.into_iter().rev().take(20).rev());
        let log_tail = tail.into_iter().collect::<Vec<_>>().join("\n");
        return Err(match variant {
            Variant::Cuda => InstallError::CudaSolveFailed { log_tail },
            Variant::Cpu => InstallError::SolveFailed { log_tail },
        });
    }
    Ok(())
}

fn link_and_verify(dest: &Path) -> Result<(), InstallError> {
    let bin = dest.join("bin");
    std::fs::create_dir_all(&bin)?;
    for name in ["colmap", "glomap"] {
        let link = bin.join(name);
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(dest.join("env/bin").join(name), &link)?;
    }
    for name in ["colmap", "glomap"] {
        let ok = Command::new(bin.join(name))
            .arg("--help")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            for cleanup in ["colmap", "glomap"] {
                let _ = std::fs::remove_file(bin.join(cleanup));
            }
            return Err(InstallError::Verify(format!("{name} --help failed")));
        }
    }
    Ok(())
}

fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

fn make_executable_file(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)
}
```

Note: `ureq::get(...).call()` / `into_reader()` is the ureq 2.x API. If the resolved ureq is 3.x, the reader call is `into_body().into_reader()` — pin `ureq = "2"` in the workspace table as specified to keep the 2.x API.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-sfm` (unit tests incl. the 3 new ones pass; net test shows ignored).
Then run the real thing once (network + ~400 MB, this machine is fine):
`OPENGAUSSIAN_INSTALL_TEST=1 OPENGAUSSIAN_INSTALL_TEST_DIR=$CLAUDE_JOB_DIR/tmp/install-test cargo test -p og-sfm --test install_net -- --ignored --nocapture`
Expected: PASS with `bin/colmap`, `bin/glomap` present. Delete the test dir afterwards (`rm -rf $CLAUDE_JOB_DIR/tmp/install-test`).

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add Cargo.toml Cargo.lock crates/og-sfm
git commit -m "feat(sfm): micromamba-based installer engine"
```

---

### Task 3: Discovery — user-data-dir candidate

**Files:**
- Modify: `crates/og-sfm/src/discover.rs`

**Interfaces:**
- Consumes: Task 1 `install::default_install_dir()`.
- Produces: unchanged public API (`find_binaries()`); new candidate order `OPENGAUSSIAN_SFM_DIR` > data dir > vendor (cwd + exe ancestors) > PATH.

- [ ] **Step 1: Write the failing test**

Add to `discover.rs` tests (mirror the existing test style — `make_exec`, `empty_ctx` helpers already exist; extend `DiscoveryContext` with `data_dir`):

```rust
    #[test]
    fn data_dir_beats_vendor_tree() {
        let data = tempfile::tempdir().unwrap();
        let vendor = tempfile::tempdir().unwrap();
        make_exec(&data.path().join("bin/colmap"));
        make_exec(&data.path().join("bin/glomap"));
        make_exec(&vendor.path().join("vendor/sfm/bin/colmap"));
        make_exec(&vendor.path().join("vendor/sfm/bin/glomap"));
        let ctx = DiscoveryContext {
            data_dir: Some(data.path().to_path_buf()),
            cwd: Some(vendor.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, data.path().join("bin/colmap"));
    }

    #[test]
    fn env_dir_beats_data_dir() {
        let env = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        make_exec(&env.path().join("bin/colmap"));
        make_exec(&env.path().join("bin/glomap"));
        make_exec(&data.path().join("bin/colmap"));
        make_exec(&data.path().join("bin/glomap"));
        let ctx = DiscoveryContext {
            env_dir: Some(env.path().to_path_buf()),
            data_dir: Some(data.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, env.path().join("bin/colmap"));
    }
```

`empty_ctx()` must gain `data_dir: None`. If `DiscoveryContext` does not implement the struct-update syntax used above (it has no `Default`), follow the existing tests' construction style instead — read them first and match it.

- [ ] **Step 2: Verify compile failure**

Run: `cargo test -p og-sfm discover 2>&1 | head -5`
Expected: no field `data_dir`.

- [ ] **Step 3: Implement**

In `DiscoveryContext` add `data_dir: Option<PathBuf>`. In `find_binaries()` set it: `data_dir: crate::install::default_install_dir()`. In `find_in`, after the `env_dir` block and before the vendor/cwd scan, insert:

```rust
    if let Some(dir) = &ctx.data_dir
        && let Some(bins) = pair_in_dir(&dir.join("bin"))
    {
        return Ok(bins);
    }
```

(The env-dir block is authoritative-when-set and errors if incomplete — keep that behavior; the data-dir candidate is a plain fall-through like vendor.)

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-sfm`
Expected: all pass, incl. 2 new.

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add crates/og-sfm/src/discover.rs
git commit -m "feat(sfm): discover installs in the user data dir"
```

---

### Task 4: Installer dialog (`sfm_installer.rs`)

**Files:**
- Create: `apps/opengaussian/src/sfm_installer.rs`
- Modify: `apps/opengaussian/src/main.rs` (add `mod sfm_installer;` alphabetically)

**Interfaces:**
- Consumes: `og_sfm::install::{detect_gpu_support, default_variant, default_install_dir, install, GpuSupport, InstallError, InstallMeta, Variant}`; `crate::runtime()`; `crate::window::Window` (`show_toast`).
- Produces: `pub fn present(win: &crate::window::Window)` — shows the dialog (adw::Dialog presented on the window). Task 5 calls only this.

- [ ] **Step 1: Build the dialog**

No unit tests for this GTK file (repo precedent: widget files are untested; logic lives in og-sfm). Implementation:

```rust
use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_sfm::install::{
    GpuSupport, InstallError, InstallMeta, Variant, default_install_dir, default_variant,
    detect_gpu_support, install,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn present(win: &crate::window::Window) {
    let Some(dest) = default_install_dir() else {
        win.show_toast("Could not determine the data directory for the SfM tools");
        return;
    };
    let support = detect_gpu_support();
    let preselected = default_variant(&support);
    let existing = InstallMeta::load(&dest);

    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();

    let dialog = adw::Dialog::builder()
        .title("SfM Tools")
        .content_width(520)
        .child(&stack)
        .build();

    let choose = build_choose_page(&support, preselected, existing.as_ref(), &dest);
    stack.add_named(&choose.page, Some("choose"));

    let progress = ProgressPage::build();
    stack.add_named(&progress.page, Some("progress"));

    let done = DonePage::build();
    stack.add_named(&done.page, Some("done"));

    let cancel_flag: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));

    choose.skip_btn.connect_clicked(clone!(
        #[weak]
        dialog,
        move |_| dialog.close()
    ));

    progress.cancel_btn.connect_clicked(clone!(
        #[strong]
        cancel_flag,
        move |btn| {
            cancel_flag.store(true, Ordering::Relaxed);
            btn.set_sensitive(false);
        }
    ));

    done.close_btn.connect_clicked(clone!(
        #[weak]
        dialog,
        move |_| dialog.close()
    ));

    let win2 = win.clone();
    choose.install_btn.connect_clicked(clone!(
        #[weak]
        stack,
        #[strong]
        cancel_flag,
        move |_| {
            let variant = if choose.cuda_check.as_ref().is_some_and(|c| c.is_active()) {
                Variant::Cuda
            } else {
                Variant::Cpu
            };
            stack.set_visible_child_name("progress");
            run_install(
                win2.clone(),
                stack.clone(),
                progress.clone(),
                done.clone(),
                dest.clone(),
                variant,
                cancel_flag.clone(),
                true,
            );
        }
    ));

    done.retry_btn.connect_clicked(clone!(
        #[weak]
        stack,
        #[strong]
        cancel_flag,
        move |_| {
            cancel_flag.store(false, Ordering::Relaxed);
            stack.set_visible_child_name("choose");
        }
    ));

    dialog.present(Some(win));
}

struct ChoosePage {
    page: gtk::Widget,
    cuda_check: Option<gtk::CheckButton>,
    install_btn: gtk::Button,
    skip_btn: gtk::Button,
}

fn build_choose_page(
    support: &GpuSupport,
    preselected: Variant,
    existing: Option<&InstallMeta>,
    dest: &std::path::Path,
) -> ChoosePage {
    let list = gtk::ListBox::new();
    list.add_css_class("boxed-list");
    list.set_selection_mode(gtk::SelectionMode::None);

    let mut cuda_check = None;
    match support {
        GpuSupport::Nvidia => {
            let cuda = gtk::CheckButton::new();
            cuda.set_active(preselected == Variant::Cuda);
            let cuda_row = adw::ActionRow::builder()
                .title("NVIDIA GPU (CUDA build)")
                .subtitle("SIFT and bundle adjustment run on the GPU — ~1 GB download")
                .activatable_widget(&cuda)
                .build();
            cuda_row.add_prefix(&cuda);
            let cpu = gtk::CheckButton::new();
            cpu.set_group(Some(&cuda));
            cpu.set_active(preselected == Variant::Cpu);
            let cpu_row = adw::ActionRow::builder()
                .title("CPU build")
                .subtitle("Works everywhere — ~400 MB download")
                .activatable_widget(&cpu)
                .build();
            cpu_row.add_prefix(&cpu);
            list.append(&cuda_row);
            list.append(&cpu_row);
            cuda_check = Some(cuda);
        }
        GpuSupport::MesaDiscrete { driver } => {
            list.append(
                &adw::ActionRow::builder()
                    .title("CPU build with OpenGL GPU acceleration")
                    .subtitle(&format!(
                        "SIFT runs on your discrete GPU ({driver}) via DRI_PRIME — ~400 MB download"
                    ))
                    .build(),
            );
        }
        GpuSupport::CpuOnly => {
            list.append(
                &adw::ActionRow::builder()
                    .title("CPU build")
                    .subtitle("~400 MB download")
                    .build(),
            );
        }
    }

    let install_btn = gtk::Button::with_label(if existing.is_some() {
        "Reinstall"
    } else {
        "Install"
    });
    install_btn.add_css_class("suggested-action");
    install_btn.add_css_class("pill");
    let skip_btn = gtk::Button::with_label("Skip for Now");
    skip_btn.add_css_class("pill");
    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    buttons.set_halign(gtk::Align::Center);
    buttons.append(&skip_btn);
    buttons.append(&install_btn);

    let description = match existing {
        Some(meta) => format!(
            "A {} build is installed in {}. Reinstalling replaces it.",
            meta.variant,
            dest.display()
        ),
        None => "Pose recovery needs the COLMAP and GLOMAP tools. \
                 OpenGaussian can download them for you."
            .to_owned(),
    };
    let content = gtk::Box::new(gtk::Orientation::Vertical, 18);
    content.append(&list);
    content.append(&buttons);
    let page = adw::StatusPage::builder()
        .icon_name("folder-download-symbolic")
        .title("Install SfM Tools")
        .description(&description)
        .child(&content)
        .build();

    ChoosePage {
        page: page.upcast(),
        cuda_check,
        install_btn,
        skip_btn,
    }
}

#[derive(Clone)]
struct ProgressPage {
    page: gtk::Widget,
    bar: gtk::ProgressBar,
    status: gtk::Label,
    cancel_btn: gtk::Button,
}

impl ProgressPage {
    fn build() -> Self {
        let bar = gtk::ProgressBar::new();
        bar.set_pulse_step(0.05);
        let status = gtk::Label::new(None);
        status.add_css_class("dim-label");
        status.add_css_class("caption");
        status.set_ellipsize(gtk::pango::EllipsizeMode::End);
        status.set_max_width_chars(60);
        let cancel_btn = gtk::Button::with_label("Cancel");
        cancel_btn.add_css_class("pill");
        cancel_btn.set_halign(gtk::Align::Center);
        let content = gtk::Box::new(gtk::Orientation::Vertical, 12);
        content.append(&bar);
        content.append(&status);
        content.append(&cancel_btn);
        let page = adw::StatusPage::builder()
            .icon_name("folder-download-symbolic")
            .title("Installing SfM Tools")
            .child(&content)
            .build();
        Self {
            page: page.upcast(),
            bar,
            status,
            cancel_btn,
        }
    }
}

#[derive(Clone)]
struct DonePage {
    page: gtk::Widget,
    status: adw::StatusPage,
    retry_btn: gtk::Button,
    close_btn: gtk::Button,
}

impl DonePage {
    fn build() -> Self {
        let retry_btn = gtk::Button::with_label("Try Again");
        retry_btn.add_css_class("pill");
        let close_btn = gtk::Button::with_label("Close");
        close_btn.add_css_class("pill");
        close_btn.add_css_class("suggested-action");
        let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
        buttons.set_halign(gtk::Align::Center);
        buttons.append(&retry_btn);
        buttons.append(&close_btn);
        let status = adw::StatusPage::builder().child(&buttons).build();
        Self {
            page: status.clone().upcast(),
            status,
            retry_btn,
            close_btn,
        }
    }

    fn show_success(&self, variant: Variant, dest: &std::path::Path) {
        self.status.set_icon_name(Some("object-select-symbolic"));
        self.status.set_title("SfM Tools Installed");
        self.status.set_description(Some(&format!(
            "{} build installed in {}",
            variant.label(),
            dest.display()
        )));
        self.retry_btn.set_visible(false);
    }

    fn show_failure(&self, message: &str) {
        self.status.set_icon_name(Some("dialog-error-symbolic"));
        self.status.set_title("Installation Failed");
        self.status.set_description(Some(message));
        self.retry_btn.set_visible(true);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_install(
    win: crate::window::Window,
    stack: gtk::Stack,
    progress: ProgressPage,
    done: DonePage,
    dest: std::path::PathBuf,
    variant: Variant,
    cancel: Arc<AtomicBool>,
    allow_cpu_fallback: bool,
) {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let engine_dest = dest.clone();
    let engine_cancel = cancel.clone();
    crate::runtime().spawn_blocking(move || {
        let mut report = |line: String| {
            let _ = tx.send(Ok(line));
        };
        let result = install(&engine_dest, variant, &engine_cancel, &mut report);
        drop(report);
        let _ = tx.send(match result {
            Ok(()) => Err(None),
            Err(e) => Err(Some(e)),
        });
    });

    let pulse = glib::timeout_add_local(
        std::time::Duration::from_millis(120),
        clone!(
            #[weak(rename_to = bar)]
            progress.bar,
            #[upgrade_or]
            glib::ControlFlow::Break,
            move || {
                bar.pulse();
                glib::ControlFlow::Continue
            }
        ),
    );

    glib::spawn_future_local(async move {
        let outcome = loop {
            match rx.recv().await {
                Some(Ok(line)) => progress.status.set_text(&line),
                Some(Err(outcome)) => break outcome,
                None => break Some(InstallError::Download("worker vanished".to_owned())),
            }
        };
        pulse.remove();
        match outcome {
            None => {
                win.show_toast("SfM tools installed");
                done.show_success(variant, &dest);
                stack.set_visible_child_name("done");
                win.refresh_sfm_state();
            }
            Some(InstallError::Cancelled) => {
                stack.set_visible_child_name("choose");
                progress.cancel_btn.set_sensitive(true);
                cancel.store(false, Ordering::Relaxed);
            }
            Some(InstallError::CudaSolveFailed { .. }) if allow_cpu_fallback => {
                progress
                    .status
                    .set_text("CUDA build unavailable — falling back to the CPU build…");
                run_install(
                    win, stack, progress, done, dest, Variant::Cpu, cancel, false,
                );
            }
            Some(err) => {
                done.show_failure(&err.to_string());
                stack.set_visible_child_name("done");
                progress.cancel_btn.set_sensitive(true);
            }
        }
    });
}
```

Notes for the implementer:
- The `tx.send(Ok(line))` / `tx.send(Err(outcome))` encoding uses `Result<String, Option<InstallError>>`: `Ok` = progress line, `Err(None)` = success, `Err(Some(e))` = failure. If this reads poorly, replace with a small `enum InstallMsg { Line(String), Done(Result<(), InstallError>) }` — equivalent behavior required.
- `win.refresh_sfm_state()` is added in Task 5; until then call nothing (Task 5 wires it) — to keep this task compiling standalone, add the method in Task 5 and in THIS task guard the call behind nothing: simply omit the line here and let Task 5 add it. (Final code after Task 5 must contain the call.)
- `progress.cancel_btn` re-enable on retry path matters — trace every exit.
- `drop(report)` before the final send keeps the borrow checker happy since `report` borrows `tx`; if it compiles without, remove the `drop`.

- [ ] **Step 2: Build + clippy**

Run: `cargo clippy -p opengaussian --all-targets`
Expected: clean (add `mod sfm_installer;` to main.rs; `#[allow(dead_code)]` on the mod only if clippy complains about the not-yet-wired `present` — note it for Task 5 removal).

- [ ] **Step 3: Commit**

```bash
cargo fmt --all
git add apps/opengaussian/src/sfm_installer.rs apps/opengaussian/src/main.rs
git commit -m "feat(ui): SfM installer dialog"
```

---

### Task 5: Entry points — startup, Poses fallback, menu; verification

**Files:**
- Modify: `apps/opengaussian/src/window.rs`
- Modify: `apps/opengaussian/src/welcome.rs`
- Modify: `apps/opengaussian/src/stages/poses.rs`

**Interfaces:**
- Consumes: `crate::sfm_installer::present`, `og_sfm::discover::find_binaries`.
- Produces: `win.install-sfm-tools` gio action on Window; `Window::refresh_sfm_state()` (re-runs the Poses panel's binary check so the missing page flips to ready after an install).

- [ ] **Step 1: Window action + startup check + refresh_sfm_state**

In `imp::Window::constructed` (next to the existing `open-3d-view` action):

```rust
            let action = gio::SimpleAction::new("install-sfm-tools", None);
            action.connect_activate(clone!(
                #[weak]
                obj,
                move |_, _| crate::sfm_installer::present(&obj)
            ));
            obj.add_action(&action);

            glib::idle_add_local_once(clone!(
                #[weak]
                obj,
                move || {
                    if og_sfm::discover::find_binaries().is_err() {
                        crate::sfm_installer::present(&obj);
                    }
                }
            ));
```

Guard the startup check against the autorun harness (it must not pop a dialog over scripted runs): wrap the `idle_add_local_once` block in `if std::env::var_os("OPENGAUSSIAN_AUTORUN").is_none() { ... }`.

Add to `impl Window`:

```rust
    pub fn refresh_sfm_state(&self) {
        let pages = self.imp().stage_pages.borrow();
        for page in pages.iter() {
            if let Some(panel) = page
                .child()
                .and_downcast::<adw::ToolbarView>()
                .and_then(|t| t.content())
                .and_downcast::<crate::stages::poses::PosesPanel>()
            {
                panel.refresh_tools_state();
            }
        }
    }
```

Check how the Poses panel exposes its state refresh — the existing method containing `match og_sfm::discover::find_binaries()` (poses.rs ~line 315-328) is the one to re-run; if it is private, add a `pub fn refresh_tools_state(&self)` wrapper on `PosesPanel` that calls it. Also check the actual widget tree (`page.child()` may be the ToolbarView directly — read window.rs's page construction at ~line 96-108 and adapt the downcast chain; the StepIndicator is a top bar, not the content).

`apps/opengaussian` needs the `og-sfm` dependency — it already has one (poses.rs uses `og_sfm::`), verify and move on.

- [ ] **Step 2: Welcome-header menu**

In `welcome.rs` `constructed` (~line 89-92), replace `toolbar.add_top_bar(&adw::HeaderBar::new());` with:

```rust
            let header = adw::HeaderBar::new();
            let menu = gio::Menu::new();
            menu.append(Some("Install SfM Tools…"), Some("win.install-sfm-tools"));
            let menu_btn = gtk::MenuButton::builder()
                .icon_name("open-menu-symbolic")
                .menu_model(&menu)
                .build();
            header.pack_end(&menu_btn);
            toolbar.add_top_bar(&header);
```

(`use gtk::gio;` import needed — check the file's existing imports; welcome.rs may not import gio yet.)

- [ ] **Step 3: Poses missing-page rewrite**

In `poses.rs` (~line 137-155): change the missing page so it opens the dialog. Replace the description and add an install button before the existing Check Again button:

```rust
            let install_btn = gtk::Button::new();
            install_btn.set_child(Some(
                &adw::ButtonContent::builder()
                    .icon_name("folder-download-symbolic")
                    .label("Install SfM Tools…")
                    .build(),
            ));
            install_btn.add_css_class("pill");
            install_btn.add_css_class("suggested-action");
            install_btn.set_action_name(Some("win.install-sfm-tools"));
            let missing_buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            missing_buttons.set_halign(gtk::Align::Center);
            missing_buttons.append(&install_btn);
            missing_buttons.append(&check_btn);
            let missing_page = adw::StatusPage::builder()
                .icon_name("dialog-warning-symbolic")
                .title("SfM Tools Not Installed")
                .description(
                    "Pose recovery needs the COLMAP and GLOMAP executables. \
                     OpenGaussian can download and install them for you.",
                )
                .child(&missing_buttons)
                .build();
```

(`check_btn`'s `set_halign(gtk::Align::Center)` moves to the box; drop the per-button halign if present.) Add the `pub fn refresh_tools_state(&self)` wrapper Step 1 needs if the existing check method is private.

- [ ] **Step 4: Full verification**

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets
cargo test --workspace
```
All clean/green. Remove any `#[allow(dead_code)]` left on `mod sfm_installer;` from Task 4. Ensure `run_install`'s success arm now calls `win.refresh_sfm_state()` (Task 4 note).

Live smoke (existing temp-copy pattern; autorun suppresses the startup dialog by design):

```bash
T=/home/silke/.claude/jobs/0bf81993/tmp
rm -rf "$T/proj" && mkdir -p "$T/proj"
cp ~/Pictures/Testing/project.json ~/Pictures/Testing/colmap.db "$T/proj/" 2>/dev/null || true
ln -s ~/Pictures/Testing/images "$T/proj/images"
cp -r ~/Pictures/Testing/sparse "$T/proj/sparse"
for p in $(pgrep -x opengaussian); do case "$(readlink /proc/$p/exe)" in *OpenGaussian/target*) kill $p;; esac; done
cargo build -p opengaussian
OPENGAUSSIAN_AUTORUN="$T/proj" timeout 45 ./target/debug/opengaussian > "$T/smoke.log" 2>&1 || true
grep -c 'main loop alive' "$T/smoke.log"; grep 'train step' "$T/smoke.log" | tail -2
grep -iE 'panic|device lost|render failed' "$T/smoke.log" | head
```
Expected: ≥20 heartbeats, steps climbing, no panic lines.

Dialog smoke (startup path, no autorun — vendor/sfm exists in this repo so the dialog will NOT auto-open; verify the menu path instead): launch `timeout 15 ./target/debug/opengaussian` and confirm clean startup with no GTK criticals in output. Full visual pass (menu entry, install run) is the user's.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/window.rs apps/opengaussian/src/welcome.rs apps/opengaussian/src/stages/poses.rs apps/opengaussian/src/sfm_installer.rs
git commit -m "feat(ui): SfM installer entry points on startup, Poses, and menu"
```
