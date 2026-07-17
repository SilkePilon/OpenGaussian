# Wizard Layout Redesign — Design

Date: 2026-07-17
Status: Approved

## Summary

Replace the sidebar + bottom-panel layout (`AdwNavigationSplitView` + `GtkPaned`) with a linear setup-wizard flow: one `AdwNavigationPage` per pipeline stage, pushed and popped on an `AdwNavigationView`. The 3D viewport leaves the main window entirely and moves into a singleton pop-out "3D View" window opened on demand from the Poses and Train steps. With the pop-out closed, per-frame rendering and CPU readback stop completely, so pose recovery and training get the full GPU.

## Goals

- Wizard-style flow: minimal information per step, obvious forward path, native back navigation.
- Pop-out 3D view for Poses and Train; zero render cost while it is closed.
- Lean harder on stock libadwaita widgets and GNOME HIG patterns (GNOME Initial Setup idiom, not `GtkAssistant`).

## Non-goals

- No changes to `og-core`, `og-sfm`, `og-train`, `og-viewer` public APIs beyond what lazy overlay loading needs.
- No two-simultaneous-3D-windows support (engine has one `Viewer` per process; the pipeline is sequential, so one shared window is enough).
- No jumpable step indicator; the flow is linear with back.

## Decisions (user-confirmed)

| Decision | Choice |
|---|---|
| 3D view home | Pop-out only; main window has no embedded viewport |
| Flow style | Linear + back (`AdwNavigationView` push/pop) |
| Pop-out count | One shared singleton window; content follows current step |
| Wizard structure | `AdwNavigationPage` per stage (approach A over Carousel / custom Stack) |

## Main window architecture

- Shell unchanged: `AdwToastOverlay` wrapping a `GtkStack` with "welcome" and "wizard" children. The Welcome view (project picker + recents) stays as the entry screen.
- The "wizard" child is an `AdwNavigationView` with four pages: Import, Poses, Train, Export. The sidebar, `NavigationSplitView`, `GtkPaned`, and embedded viewport are removed.
- Each page is an `AdwToolbarView`:
  - Top: `AdwHeaderBar` with the native back button, page title (e.g. "Poses"), and subtitle "Step 2 of 4".
  - Content: `AdwClamp` (max width ~560 px) around a `GtkScrolledWindow` holding the step content.
  - Bottom bar: one pill `suggested-action` "Next" button. Sensitive only when the stage's `Pipeline::status` is Done; label per step.
- Pages are constructed once and kept alive; push/pop does not rebuild them (stage panels keep their current internal state stacks).
- Opening a project resumes at the first non-Done stage: pages up to and including it are pushed so the back stack matches pipeline order.
- Debug menu (debug builds): actions stay installed on the window as today; a `MenuButton` sharing one `gio::Menu` model is packed at the end of every page's header bar. Debug splat actions target the pop-out viewport (opening it if closed).
- Default window size shrinks to roughly 640×740 (portrait wizard proportions).
- Stage status icons disappear with the sidebar; each page communicates its own status via its existing banners and state stacks.

## Step pages

All four pages keep their current internal logic (async job pattern, state stacks, banners); only the outer chrome changes to clamped wizard-page content.

- **Import** — drag-and-drop area plus Add Photos / Add Video buttons; thumbnail `GtkFlowBox` (capped at 200, scrolls); video sampling controls as rows. Image count surfaces in the page subtitle once imported. Next enables under the same conditions the Poses stage unlocks today.
- **Poses** — matcher selection row; "Recover Poses" pill button. Running state: centered spinner, phase label, progress bar, Cancel. Raw log stays behind a collapsed `GtkExpander`. Success: existing "N of M images registered" banner (warning styling below the 0.8 ratio unchanged) plus an **"Open 3D View"** button showing the sparse cloud and camera frusta in the pop-out.
- **Train** — settings rows (steps, SH degree, max splats, resolution) as today. Running state: step/splat readouts, the existing CPU-drawn PSNR/splat chart (kept so there is feedback while the viewer window is closed), pause/stop, and **"Open 3D View"** for the live splat preview. OOM auto-retry behavior unchanged. Next enables when a run has finished or was stopped with splats available.
- **Export** — format row (PLY/SPZ availability rules unchanged), destination picker, Export button. After a successful export, a success `AdwStatusPage` with an "Open folder" action closes out the flow.

## Pop-out 3D window

- New `ViewerWindow`: an `AdwWindow` with its own `AdwHeaderBar`, title "3D View — {project name}". It contains the process's single `Viewport` widget.
- Singleton: "Open 3D View" presents the existing window if open, otherwise creates it. Content follows the current step automatically through the existing overlay / splat-slot mechanisms — no per-step window variants.
- **Viewport lifetime is decoupled from the window.** The `Viewport` is still constructed eagerly at startup by the main `Window`, because `Viewer::new` registers the shared burn device that training requires and drives the GPU-available check. The widget is simply not parented anywhere until the pop-out opens. Closing the pop-out unparents the viewport and destroys the window; the viewport object (and Viewer render task) live on.
- **Performance, automatic:** render requests are driven by the widget's frame clock; an unmapped widget gets no ticks, so a closed window means no per-frame GPU render, no CPU readback, no texture upload.
- **Performance, explicit:** the sparse-overlay load (`og_viewer::load_sparse`, file parse on the blocking pool) becomes lazy — it runs when the pop-out opens (and after SfM completes *if* the pop-out is open), not eagerly on project load. The trainer's splat-snapshot slot is a cheap Arc swap and stays as-is.
- GPU-unavailable: the viewport's existing no-GPU status page shows inside the pop-out; the Train-stage lock driven by the `gpu-available` property stays on the main window.
- Ctrl+W / close button closes only the pop-out, never the app.

## Error handling

- Inherited: per-stage state stacks, failure `AdwStatusPage`s, banners, and toasts all stay. Toasts always target the main window's overlay; the viewer window has none (render errors are logged and retried as today).
- Back-and-redo: re-running an earlier stage re-derives downstream statuses via `Pipeline::from_project`; Next buttons re-check on every status refresh, so stale downstream results simply disable Next again. No new state machine.
- Pop-out with nothing to show renders an empty scene; the "Open 3D View" button only appears on pages where content exists.

## Testing

- The headless end-to-end pipeline test is unaffected (it does not touch the UI).
- New unit test: wizard resume logic — mapping project state to the expected initial page stack is a pure function, testable without GTK.
- Manual verification checklist (to be embedded in the implementation plan): full flow walkthrough; back-and-redo of each stage; pop-out open/close during training; training steps/sec with the pop-out open vs closed to confirm the performance claim.

## References

- [GNOME HIG patterns](https://developer.gnome.org/hig/patterns.html)
- [libadwaita adaptive layouts](https://gnome.pages.gitlab.gnome.org/libadwaita/doc/main/adaptive-layouts.html)
- Toolkit: gtk4-rs 0.11 (`v4_14`), libadwaita-rs 0.9 (`v1_7`); system libadwaita 1.9.2.
