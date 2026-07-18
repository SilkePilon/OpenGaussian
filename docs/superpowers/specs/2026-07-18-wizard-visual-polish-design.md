# Wizard Visual Polish — Design

Date: 2026-07-18
Status: Implemented autonomously (user requested redesign in a background session; review welcome)

## Summary

A visual/UX polish pass over the existing `AdwNavigationView` wizard. No
structural or pipeline changes: the goal is that a user can follow every
stage's progress from purpose-built UI (phase checklists, live readouts,
ETA) without ever opening the raw log, and that the app feels animated and
iconographic rather than plain-label GTK.

## Goals

- Smooth transitions between every UI state (welcome ↔ wizard, panel state
  stacks, thumbnail arrival, drag-and-drop hover).
- Rich status feedback during long jobs: what phase is running, how far
  along, how fast, how much longer — the log stays available but optional.
- Symbolic icons on every action button and list row (GNOME HIG,
  `AdwButtonContent`).
- A step indicator on every wizard page showing position and completion.

## Non-goals

- No layout restructuring (the wizard flow, pop-out 3D window, and page
  order stay exactly as specced on 2026-07-17).
- No changes to crates outside `apps/opengaussian`.
- No custom drawing beyond CSS (the metrics chart stays as-is).

## Design

### Global chrome

- **App CSS**: a `style.css` loaded in `App::startup` via `GtkCssProvider`
  (`STYLE_PROVIDER_PRIORITY_APPLICATION`). Provides: step-indicator pills,
  drag-hover highlight, thumbnail fade-in keyframes.
- **Animated stacks**: the welcome ↔ wizard `GtkStack` and every panel's
  state stack get `Crossfade` transitions (200–250 ms). `AdwNavigationView`
  page pushes are already animated natively.
- **Step indicator**: a new `StepIndicator` widget (a row of four pills —
  icon + stage name) added as a second top bar on every wizard page.
  Per-page the "current" pill is accent-tinted; completed stages show a
  checkmark; pending stages are dimmed. Driven from
  `Window::refresh_stage_statuses` / `set_stage_status`. The header
  subtitle "Step N of 4" is dropped (the indicator replaces it). Not
  clickable — the flow stays linear with Back, per the 2026-07-17 spec.
- **Icons**: `AdwButtonContent` (icon + label) on all pill/action buttons:
  Add Images, Add Video, Run Pose Recovery, Cancel, Start Training,
  Pause/Resume, Stop, Open 3D View, Export, Open Folder, Export Again,
  Try/Check Again, Continue-to-next, New/Open Project. Recents rows get a
  folder prefix icon.

### Import

- Drag-and-drop hover feedback: `DropTarget::enter/leave` toggles a
  `drop-hover` CSS class on the panel (dashed accent outline + tint) so
  dropping feels targeted.
- Thumbnails fade in via a CSS opacity keyframe animation as they stream
  in, instead of popping.
- The pulsing import progress bar gains an explicit label at start
  ("Importing images…" / "Decoding video…" already present) — unchanged
  otherwise.

### Poses (feedback without logs)

- The single phase label + bar is replaced by a **phase checklist**: a
  boxed list with one row per SfM phase — "Extract features", "Match
  features", "Build map". Row suffix shows state: nothing (pending),
  `AdwSpinner` (active), checkmark icon (done). The active row's subtitle
  carries the live counter ("312 / 4021") or "This can take a while…" for
  mapping.
- The overall progress bar stays beneath the list (fraction during
  Features/Matching, pulse during Mapping), plus an elapsed-time label.
- The raw log stays behind the collapsed expander; failure auto-expands it
  as today.

### Train (feedback without logs)

- Running view becomes a small dashboard: the existing step progress bar
  plus a readout row of **splat count · steps/s · time left (ETA) · elapsed**.
  Rate is computed from a rolling sample window updated by the existing
  500 ms ticker; ETA = remaining steps ÷ rate, hidden until the rate
  stabilizes.
- Pause/Resume/Stop/Open-3D-View get playback icons; Pause flips its icon
  and label to Resume.

### Welcome & Export

- Welcome: icons on New/Open Project; recents rows get folder icons.
- Export: icons on Export/Open Folder/Export Again; success page unchanged
  structurally.

## Error handling

Unchanged: state stacks, failure status pages, banners, toasts. The phase
checklist resets on every run start; a failed run leaves the last known
states visible behind the failure page (stack swap), exactly as the phase
label did.

## Testing

- Pure logic extracted where practical: ETA/rate formatting and phase-state
  mapping get unit tests (no GTK needed).
- `cargo fmt`, `cargo clippy`, `cargo test -p opengaussian`, full build.
- Manual checklist (needs a display): drop-hover highlight; thumbnail
  fade-in; crossfades on every state change; phase checklist during a real
  SfM run; ETA sanity during training; icon rendering in light/dark.
