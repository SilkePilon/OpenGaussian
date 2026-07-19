use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::gpu::{pick_discrete, scan_cards};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Cuda,
    Cpu,
}

impl Variant {
    pub fn colmap_spec(self) -> &'static str {
        match self {
            Self::Cuda => "colmap>=4.1=cuda*",
            Self::Cpu => "colmap>=4.1=cpu*",
        }
    }

    pub fn runtime_specs(self) -> [&'static str; 2] {
        match self {
            Self::Cuda => ["libfaiss=*=cuda*openblas*", "openimageio"],
            Self::Cpu => ["libfaiss=*=cpu_openblas*", "openimageio"],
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
    #[error("another installation is already running")]
    Busy,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

static INSTALL_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct InFlightGuard;

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        INSTALL_IN_FLIGHT.store(false, Ordering::SeqCst);
    }
}

pub fn install(
    dest: &Path,
    variant: Variant,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(String),
) -> Result<(), InstallError> {
    if INSTALL_IN_FLIGHT.swap(true, Ordering::SeqCst) {
        return Err(InstallError::Busy);
    }
    let _guard = InFlightGuard;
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
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(300))
        .build();
    let response = agent
        .get(url)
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
        "Solving COLMAP ({} build) from conda-forge…",
        variant.label()
    ));
    let mut child = Command::new(dest.join("micromamba"))
        .args(["create", "-y", "-r"])
        .arg(dest.join("mamba"))
        .arg("-p")
        .arg(dest.join("env"))
        .args(["-c", "conda-forge", variant.colmap_spec()])
        .args(variant.runtime_specs())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let child = std::sync::Mutex::new(child);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Relaxed) {
                    if let Ok(mut child) = child.lock() {
                        let _ = child.kill();
                    }
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
        let result = (|| {
            let mut tail: std::collections::VecDeque<String> = std::collections::VecDeque::new();
            let stderr_thread = std::thread::spawn(move || {
                let mut lines = Vec::new();
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    lines.push(line);
                }
                lines
            });
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if cancel.load(Ordering::Relaxed) {
                    if let Ok(mut child) = child.lock() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                    return Err(InstallError::Cancelled);
                }
                if tail.len() >= 40 {
                    tail.pop_front();
                }
                tail.push_back(line.clone());
                progress(line);
            }
            let stderr_lines = stderr_thread.join().unwrap_or_default();
            let status = child.lock().unwrap().wait()?;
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
        })();
        done.store(true, Ordering::Relaxed);
        result
    })
}

fn link_and_verify(dest: &Path) -> Result<(), InstallError> {
    let bin = dest.join("bin");
    std::fs::create_dir_all(&bin)?;
    let link = bin.join("colmap");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(dest.join("env/bin/colmap"), &link)?;
    let _ = std::fs::remove_file(bin.join("glomap"));

    match crate::discover::colmap_capability(&link) {
        crate::discover::ColmapCapability::GlobalMapper => Ok(()),
        crate::discover::ColmapCapability::TooOld => {
            let _ = std::fs::remove_file(&link);
            Err(InstallError::Verify(
                "the installed COLMAP has no global_mapper command".to_owned(),
            ))
        }
        crate::discover::ColmapCapability::Unusable { detail } => {
            let _ = std::fs::remove_file(&link);
            Err(InstallError::Verify(format!(
                "the installed COLMAP could not run: {detail}"
            )))
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_specs_pin_a_colmap_with_the_global_mapper() {
        assert_eq!(Variant::Cuda.colmap_spec(), "colmap>=4.1=cuda*");
        assert_eq!(Variant::Cpu.colmap_spec(), "colmap>=4.1=cpu*");
    }

    #[test]
    fn runtime_specs_cover_colmaps_undeclared_libraries() {
        for variant in [Variant::Cuda, Variant::Cpu] {
            let specs = variant.runtime_specs();
            assert!(
                specs.iter().any(|s| s.starts_with("libfaiss")),
                "{variant:?} must pull libfaiss explicitly"
            );
            assert!(
                specs.contains(&"openimageio"),
                "{variant:?} must pull OpenImageIO explicitly"
            );
            assert!(
                specs.iter().all(|s| !s.contains("mkl")),
                "{variant:?} must avoid the MKL faiss builds: {specs:?}"
            );
        }
        assert!(Variant::Cpu.runtime_specs()[0].contains("cpu"));
    }

    #[test]
    fn micromamba_url_maps_supported_arches() {
        assert!(
            micromamba_url("x86_64")
                .unwrap()
                .ends_with("micromamba-linux-64")
        );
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
        assert_eq!(
            default_variant_with(&GpuSupport::Nvidia, None),
            Variant::Cuda
        );
        assert_eq!(
            default_variant_with(
                &GpuSupport::MesaDiscrete {
                    driver: "amdgpu".into()
                },
                None
            ),
            Variant::Cpu
        );
        assert_eq!(
            default_variant_with(&GpuSupport::CpuOnly, None),
            Variant::Cpu
        );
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
    fn install_rejects_concurrent_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let mm = tmp.path().join("micromamba");
        std::fs::write(&mm, "#!/bin/sh\nsleep 2\nexit 1\n").unwrap();
        make_executable(&mm);
        let dest = tmp.path().to_path_buf();
        let first = std::thread::spawn(move || {
            let cancel = AtomicBool::new(false);
            install(&dest, Variant::Cpu, &cancel, &mut |_| {})
        });
        std::thread::sleep(std::time::Duration::from_millis(300));
        let cancel = AtomicBool::new(false);
        let second = install(tmp.path(), Variant::Cpu, &cancel, &mut |_| {});
        assert!(matches!(second, Err(InstallError::Busy)));
        let first = first.join().unwrap();
        assert!(matches!(first, Err(InstallError::SolveFailed { .. })));
    }

    #[test]
    fn verify_failure_removes_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        let target = env_bin.join("colmap");
        std::fs::write(&target, "#!/bin/sh\nexit 1\n").unwrap();
        make_executable(&target);
        let err = link_and_verify(tmp.path()).unwrap_err();
        assert!(matches!(err, InstallError::Verify(_)));
        assert!(!tmp.path().join("bin/colmap").exists());
    }

    #[test]
    fn a_colmap_that_cannot_load_its_libraries_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        let target = env_bin.join("colmap");
        std::fs::write(
            &target,
            "#!/bin/sh\necho 'colmap: error while loading shared libraries: \
             libfaiss.so: cannot open shared object file' >&2\nexit 127\n",
        )
        .unwrap();
        make_executable(&target);

        let err = link_and_verify(tmp.path()).unwrap_err();
        assert!(
            matches!(&err, InstallError::Verify(msg) if msg.contains("libfaiss.so")),
            "the loader error is the whole diagnosis; got {err:?}"
        );
    }

    #[test]
    fn a_colmap_without_the_global_mapper_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        let target = env_bin.join("colmap");
        std::fs::write(&target, "#!/bin/sh\necho '  hierarchical_mapper'\nexit 0\n").unwrap();
        make_executable(&target);

        let err = link_and_verify(tmp.path()).unwrap_err();
        assert!(
            matches!(&err, InstallError::Verify(msg) if msg.contains("global_mapper")),
            "got {err:?}"
        );
        assert!(!tmp.path().join("bin/colmap").exists());
    }

    #[test]
    fn a_stale_glomap_symlink_is_cleared_on_reinstall() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        let target = env_bin.join("colmap");
        std::fs::write(
            &target,
            "#!/bin/sh\nif [ \"$1\" = help ]; then echo '  global_mapper'; fi\nexit 0\n",
        )
        .unwrap();
        make_executable(&target);
        let bin = tmp.path().join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join("glomap"), "leftover").unwrap();

        link_and_verify(tmp.path()).unwrap();
        assert!(tmp.path().join("bin/colmap").exists());
        assert!(!bin.join("glomap").exists());
    }

    #[test]
    fn link_and_verify_accepts_working_binaries() {
        let tmp = tempfile::tempdir().unwrap();
        let env_bin = tmp.path().join("env/bin");
        std::fs::create_dir_all(&env_bin).unwrap();
        let target = env_bin.join("colmap");
        std::fs::write(
            &target,
            "#!/bin/sh\nif [ \"$1\" = help ]; then echo '  global_mapper'; fi\nexit 0\n",
        )
        .unwrap();
        make_executable(&target);
        link_and_verify(tmp.path()).unwrap();
        assert!(tmp.path().join("bin/colmap").exists());
    }

    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms).unwrap();
    }
}
