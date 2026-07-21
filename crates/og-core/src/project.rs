use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const PROJECT_VERSION: u32 = 1;

/// The cache directory, as the XDG basedir spec defines it. Inside the
/// flatpak this is the app's own `~/.var/app/…/cache`.
fn cache_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    match std::env::var_os("HOME") {
        Some(home) => PathBuf::from(home).join(".cache"),
        None => std::env::temp_dir(),
    }
}

/// A stable, filesystem-safe name for a project folder: FNV-1a over its path,
/// which is enough to keep two projects from sharing one database.
fn project_key(project_dir: &Path) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in project_dir.as_os_str().as_encoded_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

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
pub struct ImportState {
    pub image_count: u32,
    pub source: Option<String>,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SfmState {
    pub registered: u32,
    pub total: u32,
    pub done: bool,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainState {
    pub last_iter: u32,
    pub last_checkpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectMeta {
    pub name: String,
    pub version: u32,
    #[serde(default)]
    pub import: ImportState,
    #[serde(default)]
    pub sfm: SfmState,
    #[serde(default)]
    pub train: TrainState,
}

#[derive(Debug, Clone)]
pub struct Project {
    pub dir: PathBuf,
    pub meta: ProjectMeta,
}

impl Project {
    pub fn create(dir: &Path, name: &str) -> Result<Self, ProjectError> {
        let p = Self {
            dir: dir.to_path_buf(),
            meta: ProjectMeta {
                name: name.into(),
                version: PROJECT_VERSION,
                import: Default::default(),
                sfm: Default::default(),
                train: Default::default(),
            },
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
        Ok(Self {
            dir: dir.to_path_buf(),
            meta,
        })
    }

    pub fn save(&self) -> Result<(), ProjectError> {
        let tmp = self.dir.join("project.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&self.meta)?)?;
        std::fs::rename(tmp, self.dir.join("project.json"))?;
        Ok(())
    }

    pub fn images_dir(&self) -> PathBuf {
        self.dir.join("images")
    }
    pub fn sparse_dir(&self) -> PathBuf {
        self.dir.join("sparse")
    }
    pub fn checkpoints_dir(&self) -> PathBuf {
        self.dir.join("checkpoints")
    }
    pub fn source_dir(&self) -> PathBuf {
        self.dir.join("source")
    }
    /// Where COLMAP's working database goes.
    ///
    /// Not in the project folder. COLMAP opens the database with `PRAGMA
    /// journal_mode=WAL`, and WAL needs a shared-memory mapping; a folder
    /// picked through the file chooser is a document-portal FUSE mount, which
    /// cannot provide one, and sqlite fails the open with a bare "disk I/O
    /// error". The database is a rebuildable intermediate, so it lives in the
    /// cache directory instead, keyed by the project it belongs to.
    pub fn database_path(&self) -> PathBuf {
        Self::database_path_in(&cache_root(), &self.dir)
    }

    pub fn database_path_in(cache_root: &Path, project_dir: &Path) -> PathBuf {
        cache_root
            .join("opengaussian")
            .join("sfm")
            .join(project_key(project_dir))
            .join("colmap.db")
    }
    pub fn camera_file(&self) -> PathBuf {
        self.dir.join("camera.json")
    }

    pub fn delete_artifacts(dir: &Path) -> std::io::Result<()> {
        Self::delete_artifacts_in(&cache_root(), dir)
    }

    pub fn delete_artifacts_in(cache_root: &Path, dir: &Path) -> std::io::Result<()> {
        fn ignore_missing(result: std::io::Result<()>) -> std::io::Result<()> {
            match result {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            }
        }
        ignore_missing(std::fs::remove_dir_all(
            Self::database_path_in(cache_root, dir).parent().unwrap(),
        ))?;
        for file in [
            "project.json",
            "project.json.tmp",
            "colmap.db",
            "camera.json",
            "camera.json.tmp",
        ] {
            ignore_missing(std::fs::remove_file(dir.join(file)))?;
        }
        for subdir in ["images", "sparse", "checkpoints", "source"] {
            ignore_missing(std::fs::remove_dir_all(dir.join(subdir)))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_database_lives_outside_the_project_directory() {
        // COLMAP opens its database with `PRAGMA journal_mode=WAL`, and WAL
        // needs a shared-memory mapping the document portal's FUSE mount
        // cannot provide. A project folder picked through the file chooser is
        // exactly such a mount, so the database has to live somewhere else.
        let cache = Path::new("/cache");
        let project = Path::new("/run/user/1000/doc/abcd/Testing");

        let db = Project::database_path_in(cache, project);

        assert!(db.starts_with(cache));
        assert!(!db.starts_with(project));
        assert_eq!(db.file_name().unwrap(), "colmap.db");
    }

    #[test]
    fn each_project_gets_its_own_database() {
        let cache = Path::new("/cache");
        let a = Project::database_path_in(cache, Path::new("/photos/one"));
        let b = Project::database_path_in(cache, Path::new("/photos/two"));

        assert_ne!(a, b);
        assert_eq!(a, Project::database_path_in(cache, Path::new("/photos/one")));
    }

    #[test]
    fn delete_artifacts_removes_the_scratch_database() {
        let cache = tempfile::tempdir().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let db = Project::database_path_in(cache.path(), tmp.path());
        std::fs::create_dir_all(db.parent().unwrap()).unwrap();
        std::fs::write(&db, b"db").unwrap();

        Project::delete_artifacts_in(cache.path(), tmp.path()).unwrap();

        assert!(!db.exists());
    }

    #[test]
    fn delete_artifacts_spares_unrelated_files() {
        let cache = tempfile::tempdir().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let p = Project::create(tmp.path(), "x").unwrap();
        // A database left in the project folder by an older version.
        std::fs::write(tmp.path().join("colmap.db"), b"db").unwrap();
        std::fs::write(tmp.path().join("notes.txt"), b"mine").unwrap();

        Project::delete_artifacts_in(cache.path(), tmp.path()).unwrap();

        assert!(!p.dir.join("project.json").exists());
        assert!(!p.images_dir().exists());
        assert!(!p.sparse_dir().exists());
        assert!(!p.checkpoints_dir().exists());
        assert!(!tmp.path().join("colmap.db").exists());
        assert!(tmp.path().join("notes.txt").is_file());
    }

    #[test]
    fn delete_artifacts_ignores_missing_pieces() {
        let tmp = tempfile::tempdir().unwrap();
        Project::delete_artifacts(tmp.path()).unwrap();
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
        assert!(matches!(
            Project::open(tmp.path()),
            Err(ProjectError::NotAProject(_))
        ));
    }

    #[test]
    fn open_future_version_is_error() {
        let tmp = tempfile::tempdir().unwrap();
        let p = Project::create(tmp.path(), "x").unwrap();
        let raw = std::fs::read_to_string(p.dir.join("project.json"))
            .unwrap()
            .replace("\"version\": 1", "\"version\": 999");
        std::fs::write(p.dir.join("project.json"), raw).unwrap();
        assert!(matches!(
            Project::open(tmp.path()),
            Err(ProjectError::UnsupportedVersion(999))
        ));
    }

    #[test]
    fn delete_artifacts_removes_downloaded_source_video() {
        let tmp = tempfile::tempdir().unwrap();
        let p = Project::create(tmp.path(), "x").unwrap();
        std::fs::create_dir_all(p.source_dir()).unwrap();
        std::fs::write(p.source_dir().join("abc.mp4"), b"video").unwrap();

        Project::delete_artifacts(tmp.path()).unwrap();

        assert!(!p.source_dir().exists());
    }
}
