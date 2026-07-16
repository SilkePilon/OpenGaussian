//! User-facing training settings and their mapping onto brush's
//! [`TrainStreamConfig`].

use std::path::Path;

use brush_process::config::TrainStreamConfig;

/// The handful of knobs OpenGaussian exposes for training. Everything else
/// stays at brush's defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainSettings {
    /// Total number of training iterations.
    pub total_steps: u32,
    /// Spherical-harmonics degree of the trained splats (0..=4 for brush,
    /// 0..=3 if the result is to be exported as SPZ).
    pub sh_degree: u32,
    /// Upper bound on the splat count during densification.
    pub max_splats: u32,
    /// Max resolution (longest side, pixels) images are loaded at.
    pub max_resolution: u32,
    /// Run an eval pass every this many steps (only has an effect when the
    /// dataset has an eval split).
    pub eval_every: u32,
    /// Hold out every nth image as the eval split (`None` = train on all
    /// images, but then no eval ever runs and no PSNR/SSIM events are
    /// emitted).
    pub eval_split_every: Option<u32>,
}

impl Default for TrainSettings {
    fn default() -> Self {
        Self {
            total_steps: 30_000,
            sh_degree: 3,
            max_splats: 3_000_000,
            max_resolution: 1920,
            eval_every: 1000,
            eval_split_every: Some(8),
        }
    }
}

/// Apply [`TrainSettings`] on top of a brush [`TrainStreamConfig`]
/// (defaults, or values loaded from an `args.txt` in the dataset).
///
/// Also points brush's periodic checkpoint export at
/// `<project_dir>/checkpoints/` with `checkpoint_{iter}.ply` filenames, so
/// later pipeline stages can pick up the newest checkpoint from a known
/// location. The path is absolute, which survives brush's
/// "relative-to-dataset-parent" join unchanged.
pub fn apply_settings(cfg: &mut TrainStreamConfig, settings: &TrainSettings, project_dir: &Path) {
    cfg.train_config.total_train_iters = settings.total_steps;
    cfg.train_config.max_splats = settings.max_splats;
    cfg.model_config.sh_degree = settings.sh_degree;
    cfg.load_config.max_resolution = settings.max_resolution;
    // brush computes `iter % eval_every`; keep it nonzero.
    cfg.process_config.eval_every = settings.eval_every.max(1);
    // brush computes `view_index % split` (panics on 0), and a split of 1
    // would hold out *every* view, leaving nothing to train on — clamp to 2.
    cfg.load_config.eval_split_every = settings.eval_split_every.map(|split| split.max(2) as usize);
    cfg.process_config.export_path = project_dir
        .join("checkpoints")
        .to_string_lossy()
        .into_owned();
    cfg.process_config.export_name = "checkpoint_{iter}.ply".to_owned();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn defaults_match_spec() {
        let s = TrainSettings::default();
        assert_eq!(s.total_steps, 30_000);
        assert_eq!(s.sh_degree, 3);
        assert_eq!(s.max_splats, 3_000_000);
        assert_eq!(s.max_resolution, 1920);
        assert_eq!(s.eval_every, 1000);
        assert_eq!(s.eval_split_every, Some(8));
    }

    #[test]
    fn apply_settings_maps_every_field() {
        let mut cfg = TrainStreamConfig::default();
        let settings = TrainSettings {
            total_steps: 12_345,
            sh_degree: 2,
            max_splats: 654_321,
            max_resolution: 1024,
            eval_every: 250,
            eval_split_every: Some(10),
        };
        let project = PathBuf::from("/tmp/some-project");
        apply_settings(&mut cfg, &settings, &project);

        assert_eq!(cfg.train_config.total_train_iters, 12_345);
        assert_eq!(cfg.train_config.max_splats, 654_321);
        assert_eq!(cfg.model_config.sh_degree, 2);
        assert_eq!(cfg.load_config.max_resolution, 1024);
        assert_eq!(cfg.load_config.eval_split_every, Some(10));
        assert_eq!(cfg.process_config.eval_every, 250);
        assert_eq!(
            cfg.process_config.export_path,
            project.join("checkpoints").to_string_lossy()
        );
        assert_eq!(cfg.process_config.export_name, "checkpoint_{iter}.ply");
    }

    #[test]
    fn apply_settings_leaves_unrelated_defaults_alone() {
        let mut cfg = TrainStreamConfig::default();
        let defaults = TrainStreamConfig::default();
        apply_settings(
            &mut cfg,
            &TrainSettings::default(),
            Path::new("/tmp/project"),
        );

        assert_eq!(
            cfg.train_config.refine_every,
            defaults.train_config.refine_every
        );
        assert_eq!(cfg.process_config.seed, defaults.process_config.seed);
        assert_eq!(
            cfg.process_config.start_iter,
            defaults.process_config.start_iter
        );
        assert_eq!(
            cfg.process_config.export_every,
            defaults.process_config.export_every
        );
        assert_eq!(cfg.load_config.max_frames, defaults.load_config.max_frames);
    }

    #[test]
    fn default_settings_produce_an_eval_split_of_eight() {
        let mut cfg = TrainStreamConfig::default();
        assert_eq!(cfg.load_config.eval_split_every, None);
        apply_settings(
            &mut cfg,
            &TrainSettings::default(),
            Path::new("/tmp/project"),
        );
        assert_eq!(cfg.load_config.eval_split_every, Some(8));
    }

    #[test]
    fn eval_split_none_stays_none() {
        let mut cfg = TrainStreamConfig::default();
        let settings = TrainSettings {
            eval_split_every: None,
            ..TrainSettings::default()
        };
        apply_settings(&mut cfg, &settings, Path::new("/tmp/project"));
        assert_eq!(cfg.load_config.eval_split_every, None);
    }

    #[test]
    fn degenerate_eval_splits_are_clamped_to_two() {
        for split in [0, 1] {
            let mut cfg = TrainStreamConfig::default();
            let settings = TrainSettings {
                eval_split_every: Some(split),
                ..TrainSettings::default()
            };
            apply_settings(&mut cfg, &settings, Path::new("/tmp/project"));
            assert_eq!(cfg.load_config.eval_split_every, Some(2));
        }
    }

    #[test]
    fn eval_every_zero_is_clamped_to_one() {
        let mut cfg = TrainStreamConfig::default();
        let settings = TrainSettings {
            eval_every: 0,
            ..TrainSettings::default()
        };
        apply_settings(&mut cfg, &settings, Path::new("/tmp/project"));
        assert_eq!(cfg.process_config.eval_every, 1);
    }
}
