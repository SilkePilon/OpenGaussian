//! Locates the COLMAP and GLOMAP executables.
//!
//! Discovery order (first match wins; both binaries must come from the
//! same source):
//!
//! 1. `$OPENGAUSSIAN_SFM_DIR` — a directory containing the binaries either
//!    under `bin/` (`$DIR/bin/colmap`) or directly (`$DIR/colmap`). When
//!    this variable is set it is authoritative: if the binaries are not
//!    there, discovery fails rather than falling through.
//! 2. `<exe_dir>/../vendor/sfm/bin` — packaged builds shipping a vendor
//!    tree next to the executable.
//! 3. A `vendor/sfm/bin` directory found by walking up the ancestors of
//!    the current working directory, then of the executable's directory
//!    (covers the local dev loop after `scripts/fetch-sfm.sh`).
//! 4. `$PATH` — a which-style scan of each `PATH` entry; both binaries
//!    must resolve from `PATH` (possibly different entries).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::{SfmBinaries, SfmError};

const COLMAP: &str = "colmap";
const GLOMAP: &str = "glomap";

/// Find the `colmap` and `glomap` executables using the documented
/// discovery order.
pub fn find_binaries() -> Result<SfmBinaries, SfmError> {
    let ctx = DiscoveryContext {
        env_dir: std::env::var_os("OPENGAUSSIAN_SFM_DIR").map(PathBuf::from),
        exe_dir: std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf)),
        cwd: std::env::current_dir().ok(),
        path_var: std::env::var_os("PATH"),
    };
    find_in(&ctx)
}

/// Inputs to discovery, split out from the process environment so the
/// lookup logic is deterministic and testable.
struct DiscoveryContext {
    env_dir: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    cwd: Option<PathBuf>,
    path_var: Option<OsString>,
}

fn find_in(ctx: &DiscoveryContext) -> Result<SfmBinaries, SfmError> {
    // 1. Explicit override: authoritative when set.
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

    // 2. Vendor tree next to the executable (packaged layout).
    if let Some(exe_dir) = &ctx.exe_dir
        && let Some(prefix) = exe_dir.parent()
        && let Some(bins) = pair_in_dir(&prefix.join("vendor/sfm/bin"))
    {
        return Ok(bins);
    }

    // 3. Workspace vendor tree: walk up from cwd, then from the exe dir
    //    (which sits in <workspace>/target/... during development).
    for start in [&ctx.cwd, &ctx.exe_dir].into_iter().flatten() {
        for ancestor in start.ancestors() {
            if let Some(bins) = pair_in_dir(&ancestor.join("vendor/sfm/bin")) {
                return Ok(bins);
            }
        }
    }

    // 4. $PATH, which-style; both binaries must resolve.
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

/// Both binaries in `dir`, executable — or `None`.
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

    /// Create an executable stub file at `path` (parents included).
    fn make_exec(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn empty_ctx() -> DiscoveryContext {
        DiscoveryContext {
            env_dir: None,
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
        // A valid vendor tree is reachable from cwd, but the explicitly
        // set (empty) env dir must win and fail discovery.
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
    fn exe_relative_vendor_tree_is_found() {
        // Packaged layout: <prefix>/bin/opengaussian + <prefix>/vendor/sfm/bin.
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
        // Dev layout: exe lives in <workspace>/target/debug/deps.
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

        // SAFETY: guarded by #[serial]; no other test thread touches the
        // environment concurrently.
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

        // SAFETY: guarded by #[serial].
        unsafe { std::env::set_var("OPENGAUSSIAN_SFM_DIR", tmp.path()) };
        let result = find_binaries();
        unsafe { std::env::remove_var("OPENGAUSSIAN_SFM_DIR") };

        assert!(matches!(result, Err(SfmError::BinariesNotFound)));
    }
}
