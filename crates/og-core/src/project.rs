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
    pub fn database_path(&self) -> PathBuf {
        self.dir.join("colmap.db")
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
}
