# Splat Cleanup Tools — Design

Date: 2026-07-18
Status: approved

## Goal

Let the user clean a trained model inside the pop-out 3D View: select unwanted
splats with rectangle / ellipse / lasso / brush tools, invert or clear the
selection, and delete the selected splats. The cleaned model is what Export
writes.

## User flow

- Cleanup tools live in the 3D View header, after the camera-poses toggle,
  behind a vertical separator.
- Tools are insensitive while the trainer is running. They enable when
  training is paused or finished and a splat snapshot exists.
- Activating a tool (exclusive toggle group) snapshots the current model as
  the edit base. Left-drag draws the selection shape; releasing computes the
  selection. Selection is through-model: every splat whose center projects
  inside the shape is selected, at any depth.
- Modifiers: Shift adds to the selection, Ctrl subtracts, plain drag
  replaces.
- Selected splats are tinted orange in the viewport.
- Invert flips the mask over all live splats. Deselect clears it.
- Delete removes the selected splats from the in-memory model immediately.
  Export (live-session path) then writes the cleaned model. Nothing on disk
  changes until export.
- Undo (toolbar button and Ctrl+Z in the viewer window) restores the most
  recent delete; repeated undo walks the stack.
- Esc, or clicking the active tool again, leaves selection mode and returns
  the left mouse button to camera orbit. Pan/zoom on right/middle/scroll work
  regardless of mode.
- Resuming training discards edits: the trainer owns its own splat copy and
  edits cannot be fed back into it. A confirm dialog warns before resuming
  when edits exist.

## Toolbar layout

```
[splats][points][poses] | [rect][ellipse][lasso][brush] | [invert][deselect][undo][delete]
```

- The four tools are an exclusive toggle group.
- Delete uses the destructive-action style and its tooltip shows the live
  count, e.g. "Delete 12,304 splats".
- Invert/deselect/undo/delete are insensitive whenever they would be a
  no-op (empty selection, empty undo stack).

## Architecture

### og-viewer::selection (new module, pure CPU math)

- `ScreenShape` enum: `Rect { min: Vec2, max: Vec2 }`,
  `Ellipse { center: Vec2, radii: Vec2 }`, `Lasso(Vec<Vec2>)`,
  `Brush { stroke: Vec<Vec2>, radius: f32 }`.
- `select(means: &[Vec3], view_proj: Mat4, viewport_px: Vec2, shape: &ScreenShape) -> Vec<u32>`
  projects each splat center to pixel coordinates and tests containment.
  Points behind the camera are excluded. A shape bounding-box prefilter runs
  before the exact test. Unit-tested with synthetic point sets.

### og-train::edit (new module, GPU tensor ops)

- `delete_rows(splats: &Splats, remove: &[u32]) -> Splats` — gathers the kept
  rows of every per-splat tensor into a new `Splats`.
- `tint_rows(splats: &Splats, indices: &[u32], color: [f32; 3]) -> Splats` —
  clones the SH tensor and renders the given rows flat orange: the DC band is
  set to the highlight color and the higher SH bands are zeroed so
  view-dependent color cannot mask the highlight.
- GPU tests (ignored by default, same pattern as existing e2e_gpu tests)
  verify row counts and values.

### apps/opengaussian/src/splat_editor.rs (new)

`SplatEditor` owns the edit session:

- base `Splats` snapshot plus a CPU copy of the means (read once at session
  start),
- selection mask over live splats,
- undo stack: each delete pushes the removed index set (indices into the
  base model),
- cached render splats — rebuilt lazily (at most once per render tick) when
  the mask or the live set changes: edits applied, then tint if a selection
  exists,
- `export_splats()` — edits applied, no tint.

API: `new(splats) -> anyhow::Result<Self>`, `apply_shape(shape, view_proj,
viewport_px, mode)`, `invert()`, `clear_selection()`, `delete_selection()`,
`undo()`, `selection_len()`, `splat_count()`, `render_splats()`,
`export_splats()`, `has_edits()`.

### Viewport changes

- Active-tool state; when a tool is active the primary drag routes to shape
  capture instead of orbit.
- Marquee feedback drawn in `snapshot()` with `gsk::Path` stroke (rect,
  ellipse, lasso outline, brush stroke circle).
- On drag release the captured shape, current camera view-proj, and viewport
  pixel size go to the editor; the render loop picks up the editor's splats
  in place of the live/debug snapshot while an edit session exists.

### Export integration

`run_export`'s live-session branch uses the editor's `export_splats()` when
an edit session with edits exists; otherwise unchanged.

## Error handling

- Editor snapshot failure (GPU readback): toast, tools stay off.
- Empty selection: delete/invert/deselect insensitive, no-ops impossible.
- Deleting every splat is blocked; at least one splat must remain (toast
  explains).
- Selection over zero splats: no-op.

## Performance notes

- CPU selection over 3M splats with prefilter: a few ms in release builds.
- Tint rebuild is throttled to the render tick (≤ ~30/s) and only rewrites
  the SH tensor of selected rows (DC set, higher bands zeroed), so
  brush-paint drags stay smooth.

## Testing

- Unit: shape containment for all four shapes incl. edge cases (point on
  edge, behind camera, empty shapes); mask add/subtract/replace/invert;
  undo stack behavior.
- GPU (ignored by default): delete_rows / tint_rows correctness.
- Manual: OPENGAUSSIAN_AUTORUN smoke run; visual pass on the user's capture.

## Out of scope (v1)

- Feeding edits back into a resumed training run.
- Depth-aware (front-surface-only) selection.
- Persisting edits across app restart.
- Selection grow/shrink, box-in-3D, plane cuts.
