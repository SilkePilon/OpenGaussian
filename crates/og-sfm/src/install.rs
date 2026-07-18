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
}
