//! Vendor-agnostic discrete-GPU routing for SfM subprocesses.
//!
//! On hybrid-graphics machines (integrated + discrete GPU) the driver
//! default for OpenGL/Vulkan is the integrated GPU, so COLMAP's SiftGPU
//! would silently run on the slow card. This module enumerates GPUs from
//! `/sys/class/drm`, picks the discrete card, and derives the environment
//! variables that route a child process onto it:
//!
//! * **Mesa drivers** (`amdgpu`, `radeon`, `nouveau`, and Intel discrete
//!   cards on `i915`/`xe`): `DRI_PRIME=pci-<slot>`, handled natively by
//!   Mesa for both GLX and EGL, X11 and Wayland.
//! * **NVIDIA proprietary** (`nvidia`): `__NV_PRIME_RENDER_OFFLOAD=1` plus
//!   `__VK_LAYER_NV_optimus=NVIDIA_only`. `__GLX_VENDOR_LIBRARY_NAME` is
//!   deliberately **not** set: with the conda-forge COLMAP's bundled
//!   libglvnd it produces a legacy indirect GL context (no shaders/FBOs)
//!   and SiftGPU SIGABRTs. GL offload is therefore not attempted on the
//!   proprietary driver — instead `scripts/fetch-sfm.sh` installs the CUDA
//!   build of COLMAP on NVIDIA machines, whose SIFT path runs as pure CUDA
//!   compute and needs no GL at all.
//!
//! Routing is on by default; `OPENGAUSSIAN_SFM_GPU_OFFLOAD=0` (or `false`)
//! disables it. Variables already present in the parent environment are
//! never overridden.

use std::path::Path;

use tokio::process::Command;

/// PCI vendor id of NVIDIA Corporation.
const VENDOR_NVIDIA: u16 = 0x10de;
/// PCI vendor ids of AMD/ATI.
const VENDOR_AMD: [u16; 2] = [0x1002, 0x1022];

/// One DRM render device parsed from `/sys/class/drm/card*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrmCard {
    /// PCI slot, e.g. `0000:01:00.0`.
    pub pci_slot: String,
    /// PCI vendor id, e.g. `0x10de` for NVIDIA.
    pub vendor: u16,
    /// Kernel driver name bound to the device, e.g. `nvidia`, `amdgpu`, `i915`.
    pub driver: String,
    /// Whether firmware marked this card as the boot display device — on
    /// hybrid laptops that is the integrated GPU.
    pub boot_vga: bool,
}

/// Enumerate DRM cards under `drm_root` (normally `/sys/class/drm`).
///
/// Only `cardN` entries are considered (connectors like `card0-eDP-1` and
/// `renderD*` nodes are skipped). Cards whose vendor, driver, or PCI slot
/// cannot be read are ignored rather than failing the scan.
pub fn scan_cards(drm_root: &Path) -> Vec<DrmCard> {
    let Ok(entries) = std::fs::read_dir(drm_root) else {
        return Vec::new();
    };
    let mut cards: Vec<DrmCard> = entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.strip_prefix("card")
                .is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit()))
        })
        .filter_map(|e| parse_card(&e.path().join("device")))
        .collect();
    cards.sort_by(|a, b| a.pci_slot.cmp(&b.pci_slot));
    cards
}

/// Parse one card's `device/` directory into a [`DrmCard`].
fn parse_card(device: &Path) -> Option<DrmCard> {
    // The `device` symlink resolves to the PCI device directory; its
    // basename is the PCI slot ("0000:01:00.0").
    let pci_slot = device
        .canonicalize()
        .ok()?
        .file_name()?
        .to_str()?
        .to_owned();
    let vendor = std::fs::read_to_string(device.join("vendor")).ok()?;
    let vendor = u16::from_str_radix(vendor.trim().trim_start_matches("0x"), 16).ok()?;
    let driver = device
        .join("driver")
        .canonicalize()
        .ok()?
        .file_name()?
        .to_str()?
        .to_owned();
    let boot_vga = std::fs::read_to_string(device.join("boot_vga")).is_ok_and(|v| v.trim() == "1");
    Some(DrmCard {
        pci_slot,
        vendor,
        driver,
        boot_vga,
    })
}

/// Pick the discrete GPU to offload onto, or `None` when the machine has
/// no usable hybrid pair (single GPU, or nothing distinguishes the cards).
///
/// The discrete card is a non-boot-VGA card on a machine that also has a
/// boot-VGA card. Among several candidates, NVIDIA/AMD cards are preferred
/// over others (e.g. a second integrated-class device).
pub fn pick_discrete(cards: &[DrmCard]) -> Option<&DrmCard> {
    if cards.len() < 2 || !cards.iter().any(|c| c.boot_vga) {
        return None;
    }
    cards
        .iter()
        .filter(|c| !c.boot_vga)
        .max_by_key(|c| match c.vendor {
            v if v == VENDOR_NVIDIA => 2,
            v if VENDOR_AMD.contains(&v) => 1,
            _ => 0,
        })
}

/// Environment variables that route a child process onto `card`.
pub fn offload_env(card: &DrmCard) -> Vec<(&'static str, String)> {
    if card.driver == "nvidia" {
        // Proprietary driver: PRIME render offload for GLX/Vulkan. See the
        // module docs for why __GLX_VENDOR_LIBRARY_NAME must stay unset.
        vec![
            ("__NV_PRIME_RENDER_OFFLOAD", "1".to_owned()),
            ("__VK_LAYER_NV_optimus", "NVIDIA_only".to_owned()),
        ]
    } else {
        // Mesa drivers all honor DRI_PRIME with the pci-tag syntax
        // (same format switcheroo-control advertises).
        let tag = format!("pci-{}", card.pci_slot.replace([':', '.'], "_"));
        vec![("DRI_PRIME", tag)]
    }
}

/// Returns `false` when `OPENGAUSSIAN_SFM_GPU_OFFLOAD` is set to `0` or
/// `false` (case-insensitive); routing is enabled otherwise.
fn offload_enabled() -> bool {
    !std::env::var("OPENGAUSSIAN_SFM_GPU_OFFLOAD")
        .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
}

/// Route `cmd` onto the discrete GPU, if one is found and routing is not
/// opted out of. Variables already present in the parent environment are
/// left untouched.
pub fn apply_offload(cmd: &mut Command) {
    if !offload_enabled() {
        tracing::debug!("SfM GPU offload disabled via OPENGAUSSIAN_SFM_GPU_OFFLOAD");
        return;
    }
    let cards = scan_cards(Path::new("/sys/class/drm"));
    let Some(card) = pick_discrete(&cards) else {
        tracing::debug!(?cards, "no discrete GPU found; leaving driver default");
        return;
    };
    tracing::info!(
        slot = %card.pci_slot,
        driver = %card.driver,
        "routing SfM subprocess onto discrete GPU"
    );
    for (key, value) in offload_env(card) {
        if std::env::var_os(key).is_none() {
            cmd.env(key, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a fake `/sys/class/drm` with one `cardN` per spec, backed by
    /// fake PCI device directories, and return its root.
    fn fake_drm(cards: &[(&str, &str, u16, &str, bool)]) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        let drm = tmp.path().join("drm");
        std::fs::create_dir_all(&drm).unwrap();
        for (name, slot, vendor, driver, boot_vga) in cards {
            let pci_dev = tmp.path().join("pci").join(slot);
            std::fs::create_dir_all(&pci_dev).unwrap();
            std::fs::write(pci_dev.join("vendor"), format!("0x{vendor:04x}\n")).unwrap();
            std::fs::write(
                pci_dev.join("boot_vga"),
                if *boot_vga { "1\n" } else { "0\n" },
            )
            .unwrap();
            let driver_dir = tmp.path().join("drivers").join(driver);
            std::fs::create_dir_all(&driver_dir).unwrap();
            std::os::unix::fs::symlink(&driver_dir, pci_dev.join("driver")).unwrap();
            let card = drm.join(name);
            std::fs::create_dir_all(&card).unwrap();
            std::os::unix::fs::symlink(&pci_dev, card.join("device")).unwrap();
        }
        // Connector and render nodes must be skipped by the scan.
        std::fs::create_dir_all(drm.join("card0-eDP-1")).unwrap();
        std::fs::create_dir_all(drm.join("renderD128")).unwrap();
        tmp
    }

    fn drm_root(tmp: &tempfile::TempDir) -> std::path::PathBuf {
        tmp.path().join("drm")
    }

    #[test]
    fn scans_hybrid_intel_nvidia() {
        let tmp = fake_drm(&[
            ("card0", "0000:01:00.0", 0x10de, "nvidia", false),
            ("card1", "0000:00:02.0", 0x8086, "i915", true),
        ]);
        let cards = scan_cards(&drm_root(&tmp));
        assert_eq!(cards.len(), 2);
        // Sorted by PCI slot: iGPU (00:02.0) first.
        assert_eq!(cards[0].driver, "i915");
        assert!(cards[0].boot_vga);
        assert_eq!(cards[1].vendor, 0x10de);
        assert_eq!(cards[1].pci_slot, "0000:01:00.0");
    }

    #[test]
    fn picks_nvidia_discrete() {
        let tmp = fake_drm(&[
            ("card0", "0000:01:00.0", 0x10de, "nvidia", false),
            ("card1", "0000:00:02.0", 0x8086, "i915", true),
        ]);
        let cards = scan_cards(&drm_root(&tmp));
        let picked = pick_discrete(&cards).unwrap();
        assert_eq!(picked.driver, "nvidia");
    }

    #[test]
    fn picks_amd_discrete_on_amd_apu() {
        // AMD APU (boot VGA) + AMD discrete: distinguished by boot_vga.
        let cards = vec![
            DrmCard {
                pci_slot: "0000:04:00.0".into(),
                vendor: 0x1002,
                driver: "amdgpu".into(),
                boot_vga: true,
            },
            DrmCard {
                pci_slot: "0000:03:00.0".into(),
                vendor: 0x1002,
                driver: "amdgpu".into(),
                boot_vga: false,
            },
        ];
        assert_eq!(pick_discrete(&cards).unwrap().pci_slot, "0000:03:00.0");
    }

    #[test]
    fn single_gpu_is_not_offloaded() {
        let cards = vec![DrmCard {
            pci_slot: "0000:00:02.0".into(),
            vendor: 0x8086,
            driver: "i915".into(),
            boot_vga: true,
        }];
        assert_eq!(pick_discrete(&cards), None);
    }

    #[test]
    fn no_boot_vga_means_no_pick() {
        // Nothing distinguishes the cards -> stay on the driver default.
        let cards = vec![
            DrmCard {
                pci_slot: "0000:01:00.0".into(),
                vendor: 0x10de,
                driver: "nouveau".into(),
                boot_vga: false,
            },
            DrmCard {
                pci_slot: "0000:00:02.0".into(),
                vendor: 0x8086,
                driver: "i915".into(),
                boot_vga: false,
            },
        ];
        assert_eq!(pick_discrete(&cards), None);
    }

    #[test]
    fn nvidia_env_has_no_glx_vendor_override() {
        let card = DrmCard {
            pci_slot: "0000:01:00.0".into(),
            vendor: 0x10de,
            driver: "nvidia".into(),
            boot_vga: false,
        };
        let env = offload_env(&card);
        assert!(
            env.iter()
                .any(|(k, v)| *k == "__NV_PRIME_RENDER_OFFLOAD" && v == "1")
        );
        // Forcing the GLX vendor SIGABRTs conda-forge COLMAP's SiftGPU.
        assert!(env.iter().all(|(k, _)| *k != "__GLX_VENDOR_LIBRARY_NAME"));
        assert!(env.iter().all(|(k, _)| *k != "DRI_PRIME"));
    }

    #[test]
    fn mesa_env_uses_dri_prime_pci_tag() {
        for driver in ["amdgpu", "radeon", "nouveau", "i915", "xe"] {
            let card = DrmCard {
                pci_slot: "0000:03:00.0".into(),
                vendor: 0x1002,
                driver: driver.into(),
                boot_vga: false,
            };
            let env = offload_env(&card);
            assert_eq!(env, vec![("DRI_PRIME", "pci-0000_03_00_0".to_owned())]);
        }
    }

    #[test]
    #[serial_test::serial]
    fn opt_out_disables_offload() {
        // SAFETY: serialized with other env-mutating tests.
        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_GPU_OFFLOAD", "0") };
        assert!(!offload_enabled());
        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_GPU_OFFLOAD", "false") };
        assert!(!offload_enabled());
        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_GPU_OFFLOAD", "1") };
        assert!(offload_enabled());
        unsafe { std::env::remove_var("OPENGAUSSIAN_SFM_GPU_OFFLOAD") };
        assert!(offload_enabled());
    }
}
