use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::{SfmBinaries, SfmError};

const COLMAP: &str = "colmap";
const GLOMAP: &str = "glomap";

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
        return pair_in_dir(&dir.join("bin"))
            .or_else(|| pair_in_dir(dir))
            .ok_or_else(|| {
                tracing::warn!(
                    dir = %dir.display(),
                    "OPENGAUSSIAN_SFM_DIR is set but does not contain \
                     executable colmap + glomap (looked in bin/ and the \
                     directory itself)"
                );
                SfmError::BinariesNotFound
            });
    }

    if let Some(dir) = &ctx.data_dir
        && let Some(bins) = pair_in_dir(&dir.join("bin"))
    {
        return Ok(bins);
    }

    if let Some(exe_dir) = &ctx.exe_dir
        && let Some(prefix) = exe_dir.parent()
        && let Some(bins) = pair_in_dir(&prefix.join("vendor/sfm/bin"))
    {
        return Ok(bins);
    }

    for start in [&ctx.cwd, &ctx.exe_dir].into_iter().flatten() {
        for ancestor in start.ancestors() {
            if let Some(bins) = pair_in_dir(&ancestor.join("vendor/sfm/bin")) {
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
        if let (Some(colmap), Some(glomap)) = (lookup(COLMAP), lookup(GLOMAP)) {
            return Ok(SfmBinaries { colmap, glomap });
        }
    }

    Err(SfmError::BinariesNotFound)
}

fn pair_in_dir(dir: &Path) -> Option<SfmBinaries> {
    let colmap = dir.join(COLMAP);
    let glomap = dir.join(GLOMAP);
    (is_executable(&colmap) && is_executable(&glomap)).then_some(SfmBinaries { colmap, glomap })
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
        make_exec(&tmp.path().join("bin/glomap"));

        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("bin/colmap"));
        assert_eq!(bins.glomap, tmp.path().join("bin/glomap"));
    }

    #[test]
    fn env_dir_with_flat_layout_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("colmap"));
        make_exec(&tmp.path().join("glomap"));

        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, tmp.path().join("colmap"));
        assert_eq!(bins.glomap, tmp.path().join("glomap"));
    }

    #[test]
    fn env_dir_is_authoritative_when_set() {
        let vendor = tempfile::tempdir().unwrap();
        make_exec(&vendor.path().join("vendor/sfm/bin/colmap"));
        make_exec(&vendor.path().join("vendor/sfm/bin/glomap"));
        let empty = tempfile::tempdir().unwrap();

        let ctx = DiscoveryContext {
            env_dir: Some(empty.path().to_path_buf()),
            cwd: Some(vendor.path().to_path_buf()),
            ..empty_ctx()
        };
        assert!(matches!(find_in(&ctx), Err(SfmError::BinariesNotFound)));
    }

    #[test]
    fn env_dir_requires_both_binaries() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("bin/colmap"));
        let ctx = DiscoveryContext {
            env_dir: Some(tmp.path().to_path_buf()),
            ..empty_ctx()
        };
        assert!(matches!(find_in(&ctx), Err(SfmError::BinariesNotFound)));
    }

    #[test]
    fn non_executable_files_are_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        for name in ["bin/colmap", "bin/glomap"] {
            let p = tmp.path().join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, "not executable").unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
        }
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

    #[test]
    fn exe_relative_vendor_tree_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("vendor/sfm/bin/colmap"));
        make_exec(&tmp.path().join("vendor/sfm/bin/glomap"));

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
        make_exec(&tmp.path().join("vendor/sfm/bin/glomap"));
        let nested = tmp.path().join("crates/og-sfm");
        fs::create_dir_all(&nested).unwrap();

        let ctx = DiscoveryContext {
            cwd: Some(nested),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.glomap, tmp.path().join("vendor/sfm/bin/glomap"));
    }

    #[test]
    fn workspace_vendor_tree_is_found_from_exe_ancestors() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("vendor/sfm/bin/colmap"));
        make_exec(&tmp.path().join("vendor/sfm/bin/glomap"));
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
    fn path_scan_finds_binaries_across_entries() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        make_exec(&a.path().join("colmap"));
        make_exec(&b.path().join("glomap"));

        let mut path_var = OsString::from(a.path());
        path_var.push(":");
        path_var.push(b.path());
        let ctx = DiscoveryContext {
            path_var: Some(path_var),
            ..empty_ctx()
        };
        let bins = find_in(&ctx).unwrap();
        assert_eq!(bins.colmap, a.path().join("colmap"));
        assert_eq!(bins.glomap, b.path().join("glomap"));
    }

    #[test]
    fn path_scan_requires_both() {
        let a = tempfile::tempdir().unwrap();
        make_exec(&a.path().join("colmap"));
        let ctx = DiscoveryContext {
            path_var: Some(OsString::from(a.path())),
            ..empty_ctx()
        };
        assert!(matches!(find_in(&ctx), Err(SfmError::BinariesNotFound)));
    }

    #[test]
    fn nothing_available_is_not_found() {
        assert!(matches!(
            find_in(&empty_ctx()),
            Err(SfmError::BinariesNotFound)
        ));
    }

    #[test]
    #[serial]
    fn public_find_binaries_honours_env_dir() {
        let tmp = tempfile::tempdir().unwrap();
        make_exec(&tmp.path().join("bin/colmap"));
        make_exec(&tmp.path().join("bin/glomap"));

        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_DIR", tmp.path()) };
        let result = find_binaries();
        unsafe { std::env::remove_var("OPENGAUSSIAN_SFM_DIR") };

        let bins = result.unwrap();
        assert_eq!(bins.colmap, tmp.path().join("bin/colmap"));
        assert_eq!(bins.glomap, tmp.path().join("bin/glomap"));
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
