//! Pipeline stage state machine: derives each stage's status from project
//! state, with explicit overrides for running/done/failed transitions.

use crate::project::Project;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Import,
    Poses,
    Train,
    Export,
}

impl Stage {
    pub fn all() -> [Stage; 4] {
        [Stage::Import, Stage::Poses, Stage::Train, Stage::Export]
    }

    fn index(self) -> usize {
        match self {
            Stage::Import => 0,
            Stage::Poses => 1,
            Stage::Train => 2,
            Stage::Export => 3,
        }
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Stage::Import => "Import",
            Stage::Poses => "Poses",
            Stage::Train => "Train",
            Stage::Export => "Export",
        };
        f.write_str(name)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum StageStatus {
    Blocked,
    Ready,
    Running,
    Done,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct Pipeline {
    /// Explicit status set by `set_running`/`set_done`/`set_failed`; when
    /// present it overrides the derived `Blocked`/`Ready`/`Done` status for
    /// that stage.
    overrides: [Option<StageStatus>; 4],
    /// Done-ness derived from project state at construction time.
    derived_done: [bool; 4],
}

impl Pipeline {
    pub fn from_project(p: &Project) -> Pipeline {
        Pipeline {
            overrides: [None, None, None, None],
            derived_done: [
                p.meta.import.image_count > 0,
                p.meta.sfm.done,
                p.meta.train.last_checkpoint.is_some(),
                false,
            ],
        }
    }

    pub fn status(&self, s: Stage) -> StageStatus {
        if let Some(status) = &self.overrides[s.index()] {
            return status.clone();
        }
        if self.derived_done[s.index()] {
            return StageStatus::Done;
        }
        match s {
            Stage::Import => StageStatus::Ready,
            _ => {
                let prev = Stage::all()[s.index() - 1];
                if self.is_done(prev) {
                    StageStatus::Ready
                } else {
                    StageStatus::Blocked
                }
            }
        }
    }

    /// The first stage that is not `Done` — where the wizard should resume.
    /// Export never derives `Done`, so it is the fallback when everything
    /// upstream is finished.
    pub fn first_pending(&self) -> Stage {
        Stage::all()
            .into_iter()
            .find(|s| !matches!(self.status(*s), StageStatus::Done))
            .unwrap_or(Stage::Export)
    }

    fn is_done(&self, s: Stage) -> bool {
        matches!(self.status(s), StageStatus::Done)
    }

    pub fn set_running(&mut self, s: Stage) {
        self.overrides[s.index()] = Some(StageStatus::Running);
    }

    pub fn set_done(&mut self, s: Stage) {
        self.overrides[s.index()] = Some(StageStatus::Done);
    }

    pub fn set_failed(&mut self, s: Stage, msg: String) {
        self.overrides[s.index()] = Some(StageStatus::Failed(msg));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn first_pending_walks_the_stages() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = Project::create(tmp.path(), "x").unwrap();
        assert_eq!(Pipeline::from_project(&p).first_pending(), Stage::Import);

        p.meta.import.image_count = 10;
        assert_eq!(Pipeline::from_project(&p).first_pending(), Stage::Poses);

        p.meta.sfm.done = true;
        assert_eq!(Pipeline::from_project(&p).first_pending(), Stage::Train);

        p.meta.train.last_checkpoint = Some("checkpoint_100.ply".into());
        assert_eq!(Pipeline::from_project(&p).first_pending(), Stage::Export);
    }

    #[test]
    fn first_pending_ignores_transient_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = Project::create(tmp.path(), "x").unwrap();
        p.meta.import.image_count = 10;
        let mut pl = Pipeline::from_project(&p);
        pl.set_running(Stage::Poses);
        // A running (not Done) stage is still the pending one.
        assert_eq!(pl.first_pending(), Stage::Poses);
    }
}
