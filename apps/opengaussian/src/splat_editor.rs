use brush_render::camera::Camera;
use glam::{Vec2, Vec3};
use og_train::Splats;
use og_viewer::selection::{ScreenShape, select};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SelectMode {
    Replace,
    Add,
    Subtract,
}

pub struct SelectionState {
    means: Vec<Vec3>,
    alive: Vec<bool>,
    selected: Vec<bool>,
    undo_stack: Vec<Vec<u32>>,
}

impl SelectionState {
    pub fn new(means: Vec<Vec3>) -> Self {
        let n = means.len();
        Self {
            means,
            alive: vec![true; n],
            selected: vec![false; n],
            undo_stack: Vec::new(),
        }
    }

    pub fn apply_shape(
        &mut self,
        shape: &ScreenShape,
        cam: &Camera,
        viewport_px: Vec2,
        mode: SelectMode,
    ) {
        if mode == SelectMode::Replace {
            self.selected.fill(false);
        }
        for i in select(&self.means, cam, viewport_px, shape) {
            let i = i as usize;
            if self.alive[i] {
                self.selected[i] = mode != SelectMode::Subtract;
            }
        }
    }

    pub fn invert(&mut self) {
        for (sel, alive) in self.selected.iter_mut().zip(&self.alive) {
            if *alive {
                *sel = !*sel;
            }
        }
    }

    pub fn clear_selection(&mut self) {
        self.selected.fill(false);
    }

    pub fn select_mask(&mut self, flags: &[bool]) -> usize {
        assert_eq!(flags.len(), self.means.len(), "mask length mismatch");
        let mut selected = 0;
        for (i, flag) in flags.iter().enumerate() {
            self.selected[i] = *flag && self.alive[i];
            selected += usize::from(self.selected[i]);
        }
        selected
    }

    pub fn delete_selection(&mut self) -> bool {
        let doomed: Vec<u32> = self
            .selected
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (*s && self.alive[i]).then_some(i as u32))
            .collect();
        if doomed.is_empty() || doomed.len() >= self.splat_count() {
            return false;
        }
        for &i in &doomed {
            self.alive[i as usize] = false;
            self.selected[i as usize] = false;
        }
        self.undo_stack.push(doomed);
        true
    }

    pub fn undo(&mut self) -> bool {
        let Some(restored) = self.undo_stack.pop() else {
            return false;
        };
        for i in restored {
            self.alive[i as usize] = true;
        }
        true
    }

    pub fn selection_len(&self) -> usize {
        self.selected.iter().filter(|s| **s).count()
    }

    pub fn splat_count(&self) -> usize {
        self.alive.iter().filter(|a| **a).count()
    }

    pub fn has_edits(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn alive_indices(&self) -> Vec<i32> {
        self.alive
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.then_some(i as i32))
            .collect()
    }

    pub fn selected_flags_for_alive(&self) -> Vec<bool> {
        self.alive
            .iter()
            .zip(&self.selected)
            .filter_map(|(a, s)| a.then_some(*s))
            .collect()
    }
}

pub struct SplatEditor {
    pub base: Splats,
    pub state: SelectionState,
}

impl SplatEditor {
    pub fn render_splats(&self) -> Splats {
        let kept = og_train::edit::keep_rows(&self.base, &self.state.alive_indices());
        if self.state.selection_len() == 0 {
            return kept;
        }
        og_train::edit::tint_rows(
            &kept,
            &self.state.selected_flags_for_alive(),
            og_train::edit::HIGHLIGHT_COLOR,
        )
    }

    pub fn export_splats(&self) -> Splats {
        if self.state.has_edits() {
            og_train::edit::keep_rows(&self.base, &self.state.alive_indices())
        } else {
            self.base.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec2, Vec3};
    use og_viewer::CameraRig;

    fn grid_state() -> SelectionState {
        let means = (0..10)
            .map(|i| Vec3::new(i as f32 * 0.1 - 0.45, 0.0, 0.0))
            .collect();
        SelectionState::new(means)
    }

    fn full_shape() -> ScreenShape {
        ScreenShape::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(800.0, 800.0),
        }
    }

    fn cam() -> Camera {
        CameraRig::default().to_camera(1.0)
    }

    const VP: Vec2 = Vec2::new(800.0, 800.0);

    #[test]
    fn replace_add_subtract_modes() {
        let mut s = grid_state();
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        assert_eq!(s.selection_len(), 10);
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Subtract);
        assert_eq!(s.selection_len(), 0);
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Add);
        assert_eq!(s.selection_len(), 10);
        s.apply_shape(
            &ScreenShape::Rect {
                min: Vec2::ZERO,
                max: Vec2::ZERO,
            },
            &cam(),
            VP,
            SelectMode::Replace,
        );
        assert_eq!(s.selection_len(), 0);
    }

    #[test]
    fn invert_flips_only_alive() {
        let mut s = grid_state();
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        s.invert();
        assert_eq!(s.selection_len(), 0);
        s.invert();
        assert_eq!(s.selection_len(), 10);
    }

    #[test]
    fn delete_and_undo_round_trip() {
        let mut s = grid_state();
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        s.invert();
        assert!(!s.delete_selection(), "empty selection deletes nothing");
        s.invert();
        assert!(!s.delete_selection(), "deleting all splats is blocked");
        s.clear_selection();

        let half = ScreenShape::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(400.0, 800.0),
        };
        s.apply_shape(&half, &cam(), VP, SelectMode::Replace);
        let n = s.selection_len();
        assert!(n > 0 && n < 10);
        assert!(s.delete_selection());
        assert_eq!(s.splat_count(), 10 - n);
        assert_eq!(s.selection_len(), 0);
        assert!(s.has_edits());
        assert_eq!(s.alive_indices().len(), 10 - n);

        assert!(s.undo());
        assert_eq!(s.splat_count(), 10);
        assert!(!s.has_edits());
        assert!(!s.undo());
    }

    #[test]
    fn select_mask_replaces_the_selection() {
        let mut s = grid_state();
        let mut flags = vec![false; 10];
        flags[2] = true;
        flags[7] = true;
        assert_eq!(s.select_mask(&flags), 2);
        assert_eq!(s.selection_len(), 2);
        assert_eq!(s.select_mask(&[false; 10]), 0);
    }

    #[test]
    fn select_mask_skips_already_deleted_splats() {
        let mut s = grid_state();
        let mut doomed = vec![false; 10];
        doomed[0] = true;
        s.select_mask(&doomed);
        assert!(s.delete_selection());

        assert_eq!(
            s.select_mask(&[true; 10]),
            9,
            "the deleted splat must not come back as a selection"
        );
    }

    #[test]
    fn selected_flags_align_with_alive_rows() {
        let mut s = SelectionState::new(vec![
            Vec3::new(-0.3, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.3, 0.0, 0.0),
        ]);
        let left = ScreenShape::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(400.0, 800.0),
        };
        s.apply_shape(&left, &cam(), VP, SelectMode::Replace);
        assert!(s.delete_selection());
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        let flags = s.selected_flags_for_alive();
        assert_eq!(flags.len(), s.splat_count());
        assert!(flags.iter().all(|f| *f));
    }
}
