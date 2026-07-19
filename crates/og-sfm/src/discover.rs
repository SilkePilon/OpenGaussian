use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::{SfmBinaries, SfmError};

const COLMAP: &str = "colmap";

pub fn find_binaries() -> Result<SfmBinaries, SfmError> {
    let ctx = DiscoveryContext {
        env_dir: std::env::var_os("OPENGAUSSIAN_SFM_DIR").map(PathBuf::from),
        data_dir: crate::install::default_install_dir(),
        exe_dir: std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf)),
        cwd: std::env::current_dir().ok(),
        path_var: std::env::var_os("PATH"),
    };
    find_in(&ctx)
}

struct DiscoveryContext {
    env_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    cwd: Option<PathBuf>,
    path_var: Option<OsString>,
}

fn find_in(ctx: &DiscoveryContext) -> Result<SfmBinaries, SfmError> {
    if let Some(dir) = &ctx.env_dir {
        return colmap_in_dir(&dir.join("bin"))
            .or_else(|| colmap_in_dir(dir))
            .ok_or_else(|| {
                tracing::warn!(
                    dir = %dir.display(),
                    "OPENGAUSSIAN_SFM_DIR is set but contains no executable \
                     colmap (looked in bin/ and the directory itself)"
                );
                SfmError::BinariesNotFound
            });
    }

    if let Some(dir) = &ctx.data_dir
        && let Some(bins) = colmap_in_dir(&dir.join("bin"))
    {
        return Ok(bins);
    }

    if let Some(exe_dir) = &ctx.exe_dir
        && let Some(prefix) = exe_dir.parent()
        && let Some(bins) = colmap_in_dir(&prefix.join("vendor/sfm/bin"))
    {
        return Ok(bins);
    }

    for start in [&ctx.cwd, &ctx.exe_dir].into_iter().flatten() {
        for ancestor in start.ancestors() {
            if let Some(bins) = colmap_in_dir(&ancestor.join("vendor/sfm/bin")) {
                return Ok(bins);
            }
        }
    }

    if let Some(path_var) = &ctx.path_var {
        let lookup = |name: &str| {
            std::env::split_paths(path_var)
                .map(|entry| entry.join(name))
                .find(|candidate| is_executable(candidate))
        };
        if let Some(colmap) = lookup(COLMAP) {
            return Ok(SfmBinaries { colmap });
        }
    }

    Err(SfmError::BinariesNotFound)
}

fn colmap_in_dir(dir: &Path) -> Option<SfmBinaries> {
    let colmap = dir.join(COLMAP);
    is_executable(&colmap).then_some(SfmBinaries { colmap })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColmapCapability {
    GlobalMapper,
    TooOld,
    Unusable { detail: String },
}

pub fn colmap_capability(colmap: &Path) -> ColmapCapability {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<PathBuf, ColmapCapability>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(cache) = cache.lock()
        && let Some(known) = cache.get(colmap)
    {
        return known.clone();
    }

    let capability = probe_capability(colmap);
    if capability != ColmapCapability::GlobalMapper {
        tracing::warn!(colmap = %colmap.display(), ?capability, "unusable COLMAP");
    }
    if let Ok(mut cache) = cache.lock() {
        cache.insert(colmap.to_path_buf(), capability.clone());
    }
    capability
}

pub fn supports_global_mapper(colmap: &Path) -> bool {
    colmap_capability(colmap) == ColmapCapability::GlobalMapper
}

fn probe_capability(colmap: &Path) -> ColmapCapability {
    let output = match std::process::Command::new(colmap).arg("help").output() {
        Ok(output) => output,
        Err(e) => {
            return ColmapCapability::Unusable {
                detail: e.to_string(),
            };
        }
    };
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let listing = String::from_utf8_lossy(&output.stdout).into_owned() + &stderr;
    if listing.contains("global_mapper") {
        return ColmapCapability::GlobalMapper;
    }
    if !output.status.success() {
        let detail = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("could not run colmap")
            .trim()
            .to_owned();
        return ColmapCapability::Unusable { detail };
    }
    ColmapCapability::TooOld
}

fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    fn make_exec(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn empty_ctx() -> DiscoveryContext {
        DiscoveryContext {
            env_dir: None,
            data_dir: None,
            exe_dir: None,
            cwd: None,
            path_var: None,
        }
    }

    #[test]
    fn env_dir_with_bin_layout_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("bin/colmap"));

        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("bin/colmap"));
    }

    #[test]
    fn env_dir_with_flat_layout_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("colmap"));

        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("colmap"));
    }

    #[test]
    fn a_leftover_glomap_is_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("bin/colmap"));
        make_exec(&tmp.path().join("bin/glomap"));

        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("bin/colmap"));
    }

    #[test]
    fn env_dir_is_authoritative_when_set() {
        let vendor = tempfile::tempdir().unwrap();
        make_exec(&vendor.path().join("vendor/sfm/bin/colmap"));
        let empty = tempfile::tempdir().unwrap();

        let ctx = DiscoveryContext {
            env_dir: Some(empty.path().to_path_buf()),
            cwd: Some(vendor.path().to_path_buf()),
            ..empty_ctx()
        };
        assert!(matches!(find_in(&ctx), Err(SfmError::BinariesNotFound)));
    }

    #[test]
    fn a_glomap_without_colmap_is_not_an_install() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("bin/glomap"));
        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        assert!(matches!(find_in(&ctx), Err(SfmError::BinariesNotFound)));
    }

    #[test]
    fn non_executable_files_are_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("bin/colmap");
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, "not executable").unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        assert!(matches!(find_in(&ctx), Err(SfmError::BinariesNotFound)));
    }

    #[test]
    fn data_dir_beats_vendor_tree() {
        let data = tempfile::tempdir().unwrap();
        let vendor = tempfile::tempdir().unwrap();
        make_exec(&data.path().join("bin/colmap"));
        make_exec(&vendor.path().join("vendor/sfm/bin/colmap"));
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
        make_exec(&data.path().join("bin/colmap"));
        let ctx = DiscoveryContext {
            env_dir: Some(env.path().to_path_buf()),
            data_dir: Some(data.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, env.path().join("bin/colmap"));
    }

    #[test]
    fn exe_relative_vendor_tree_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("vendor/sfm/bin/colmap"));

        let ctx = DiscoveryContext {
            exe_dir: Some(tmp.path().join("bin")),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("vendor/sfm/bin/colmap"));
    }

    #[test]
    fn workspace_vendor_tree_is_found_from_nested_cwd() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("vendor/sfm/bin/colmap"));
        let nested = tmp.path().join("crates/og-sfm");
        fs::create_dir_all(&nested).unwrap();

        let ctx = DiscoveryContext {
            cwd: Some(nested),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("vendor/sfm/bin/colmap"));
    }

    #[test]
    fn workspace_vendor_tree_is_found_from_exe_ancestors() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("vendor/sfm/bin/colmap"));
        let exe_dir = tmp.path().join("target/debug/deps");
        fs::create_dir_all(&exe_dir).unwrap();

        let ctx = DiscoveryContext {
            exe_dir: Some(exe_dir),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("vendor/sfm/bin/colmap"));
    }

    #[test]
    fn path_scan_finds_colmap() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        make_exec(&b.path().join("colmap"));

        let mut path_var = OsString::from(a.path());
        path_var.push(":");
        path_var.push(b.path());
        let ctx = DiscoveryContext {
            path_var: Some(path_var),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, b.path().join("colmap"));
    }

    #[test]
    fn nothing_available_is_not_found() {
        assert!(matches!(
            find_in(&empty_ctx()),
            Err(SfmError::BinariesNotFound)
        ));
    }

    #[test]
    fn global_mapper_support_is_read_from_the_command_listing() {
        let tmp = tempfile::tempdir().unwrap();

        let modern = tmp.path().join("colmap-4");
        fs::write(&modern, "#!/bin/sh\necho '  global_mapper'\n").unwrap();
        fs::set_permissions(&modern, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(supports_global_mapper(&modern));

        let legacy = tmp.path().join("colmap-3");
        fs::write(
            &legacy,
            "#!/bin/sh\necho '  mapper'\necho '  hierarchical_mapper'\n",
        )
        .unwrap();
        fs::set_permissions(&legacy, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(!supports_global_mapper(&legacy));

        assert!(
            !supports_global_mapper(&tmp.path().join("not-there")),
            "a binary that cannot even be run does not support anything"
        );
    }

    #[test]
    #[serial]
    fn public_find_binaries_honours_env_dir() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("bin/colmap"));

        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_DIR", tmp.path()) };
        let result = find_binaries();
        unsafe { std::env::remove_var("OPENGAUSSIAN_SFM_DIR") };

        let bins = result.unwrap();
        assert_eq!(bins.colmap, tmp.path().join("bin/colmap"));
    }

    #[test]
    #[serial]
    fn public_find_binaries_fails_on_empty_env_dir() {
        let tmp = tempfile::tempdir().unwrap();

        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_DIR", tmp.path()) };
        let result = find_binaries();
        unsafe { std::env::remove_var("OPENGAUSSIAN_SFM_DIR") };

        assert!(matches!(result, Err(SfmError::BinariesNotFound)));
    }
}
