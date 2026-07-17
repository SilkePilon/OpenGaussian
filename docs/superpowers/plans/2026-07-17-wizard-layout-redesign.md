# Wizard Layout Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the sidebar + bottom-panel layout with a linear `AdwNavigationView` wizard, and move the 3D viewport into a singleton pop-out window so training/pose recovery run render-free when it is closed.

**Architecture:** The main `Window` swaps its `AdwNavigationSplitView` + `GtkPaned` for an `AdwNavigationView` with one `AdwNavigationPage` per pipeline stage (Import, Poses, Train, Export). Stage panels (`adw::Bin` subclasses in `apps/opengaussian/src/stages/`) are reused as page content unchanged except for new "Open 3D View" buttons. The process's single `Viewport` widget stays owned by `Window` (its construction registers the shared burn device) but is only parented into a pop-out `adw::Window` on demand; unmapped widget = no frame-clock ticks = no rendering.

**Tech Stack:** Rust, gtk4-rs 0.11 (`v4_14`), libadwaita-rs 0.9 (`v1_7`), tokio, existing og-core/og-viewer/og-train crates.

**Spec:** `docs/superpowers/specs/2026-07-17-wizard-layout-redesign-design.md`

## Global Constraints

- Toolkit floors: gtk4 `v4_14`, libadwaita `v1_7` (already set in workspace `Cargo.toml`) — do not raise them.
- One `Viewer` per process: the `Viewport` must still be constructed eagerly in `Window`'s `constructed()` (its warm-up registers the burn device training needs). Never construct a second `Viewport`.
- Stage panels keep their existing internal state stacks, banners, and async job pattern. Do not restructure panel internals beyond what a task states.
- Existing `Window` methods used by panels must keep their signatures: `project()`, `refresh_stage_statuses()`, `set_stage_status(Stage, &StageStatus)`, `viewport()`, `train_session()`, `refresh_scene_overlay()`, `show_toast()`, `add_toast()`, `show_error_toast()`, `set_project(Project)`.
- Every task ends with `cargo build -p opengaussian` and `cargo clippy -p opengaussian -- -D warnings` clean, plus a commit.
- Run all commands from the repo root `/home/silke/Documents/GitHub/OpenGaussian`.

---

### Task 1: `Pipeline::first_pending()` in og-core

The wizard needs "which stage should the user be on" when a project opens. This is a pure function on `Pipeline` — TDD it in og-core.

**Files:**
- Modify: `crates/og-core/src/pipeline.rs`

**Interfaces:**
- Produces: `pub fn first_pending(&self) -> Stage` on `Pipeline` — the first stage whose status is not `Done`; `Stage::Export` if Import/Poses/Train are all done (Export's derived status is never `Done`, so it is always the fallback).
- Consumed by: Task 2 (`Window::set_project` resume logic).

- [ ] **Step 1: Write the failing tests**

Append to the `tests` module at the bottom of `crates/og-core/src/pipeline.rs`:

```rust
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p og-core first_pending`
Expected: FAIL to compile with "no method named `first_pending`".

- [ ] **Step 3: Implement**

Add to `impl Pipeline` (after `status`):

```rust
    /// The first stage that is not `Done` — where the wizard should resume.
    /// Export never derives `Done`, so it is the fallback when everything
    /// upstream is finished.
    pub fn first_pending(&self) -> Stage {
        Stage::all()
            .into_iter()
            .find(|s| !matches!(self.status(*s), StageStatus::Done))
            .unwrap_or(Stage::Export)
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p og-core`
Expected: all og-core tests PASS, including the two new ones.

- [ ] **Step 5: Commit**

```bash
git add crates/og-core/src/pipeline.rs
git commit -m "feat(core): Pipeline::first_pending for wizard resume"
```

---

### Task 2: Rewrite `Window` as a NavigationView wizard

Replace the sidebar/split-view/paned layout in `apps/opengaussian/src/window.rs` with the wizard shell. The viewport stays a `Window` field but is no longer parented anywhere (Task 3 parents it into the pop-out).

**Files:**
- Modify: `apps/opengaussian/src/window.rs` (the `imp` struct, `constructed()`, `set_project`, `set_stage_status`, `refresh_stage_statuses`; delete `StageRow`, `StageCallback`, `connect_stage_selected`, `stage_index`)

**Interfaces:**
- Consumes: `Pipeline::first_pending()` from Task 1.
- Produces: `Window` with private helpers `stage_page(&self, Stage) -> adw::NavigationPage` and `push_through(&self, Stage)`; public API surface unchanged (see Global Constraints). `set_stage_status` now drives Next-button sensitivity instead of sidebar icons.
- Panels' `connect_map` refresh still fires: `AdwNavigationView` maps a page when it becomes visible.

- [ ] **Step 1: Replace the imp struct fields**

In `mod imp`, replace the `Window` struct with:

```rust
    #[derive(Default)]
    pub struct Window {
        pub toast_overlay: adw::ToastOverlay,
        /// Two named children: "welcome" and "wizard".
        pub main_stack: gtk::Stack,
        pub nav_view: adw::NavigationView,
        /// One page per stage, in `Stage::all()` order.
        pub stage_pages: RefCell<Vec<adw::NavigationPage>>,
        /// "Continue to …" button per stage page; `None` for the last stage.
        pub next_btns: RefCell<Vec<Option<gtk::Button>>>,
        /// The shared 3D viewport (one per process — it owns the Viewer).
        /// Constructed eagerly (warm-up registers the burn device) but only
        /// parented while the pop-out viewer window is open (Task 3).
        pub viewport: crate::viewport::Viewport,
        pub project: RefCell<Option<Rc<RefCell<Project>>>>,
        /// The live (or most recently finished) training session. `Rc` so
        /// stage panels can hold the slot without borrowing the imp struct.
        pub train_session: Rc<RefCell<Option<og_train::TrainSession>>>,
    }
```

Delete the `StageRow` struct and the `StageCallback` type alias at the top of the file.

- [ ] **Step 2: Rewrite `constructed()`**

Replace the body of `constructed()` (keep `parent_constructed()`, title, and the two viewport signal hookups, with the Train-row part changed as shown):

```rust
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();
            obj.set_title(Some("OpenGaussian"));
            obj.set_default_size(640, 740);

            // --- One wizard page per pipeline stage ---
            let panels: [gtk::Widget; 4] = [
                crate::stages::import::ImportPanel::new().upcast(),
                crate::stages::poses::PosesPanel::new().upcast(),
                crate::stages::train::TrainPanel::new().upcast(),
                crate::stages::export::ExportPanel::new().upcast(),
            ];
            let stages = Stage::all();
            let mut pages = Vec::new();
            let mut next_btns = Vec::new();
            for (i, (stage, panel)) in stages.iter().zip(&panels).enumerate() {
                let header = adw::HeaderBar::new();
                header.set_title_widget(Some(&adw::WindowTitle::new(
                    &stage.to_string(),
                    &format!("Step {} of {}", i + 1, stages.len()),
                )));
                #[cfg(debug_assertions)]
                header.pack_end(&obj.debug_menu_button());

                let toolbar = adw::ToolbarView::new();
                toolbar.add_top_bar(&header);
                toolbar.set_content(Some(panel));

                let next_btn = stages.get(i + 1).map(|next_stage| {
                    let btn = gtk::Button::with_label(&format!("Continue to {next_stage}"));
                    btn.add_css_class("suggested-action");
                    btn.add_css_class("pill");
                    btn.set_halign(gtk::Align::Center);
                    btn.set_margin_top(12);
                    btn.set_margin_bottom(12);
                    btn.set_sensitive(false);
                    let next_stage = *next_stage;
                    btn.connect_clicked(clone!(
                        #[weak]
                        obj,
                        move |_| {
                            let pages = obj.imp().stage_pages.borrow();
                            obj.imp().nav_view.push(&pages[stage_index(next_stage)]);
                        }
                    ));
                    toolbar.add_bottom_bar(&btn);
                    btn
                });
                next_btns.push(next_btn);

                let page = adw::NavigationPage::builder()
                    .title(stage.to_string())
                    .tag(stage.to_string())
                    .child(&toolbar)
                    .build();
                pages.push(page);
            }
            self.nav_view.add(&pages[0]); // Import is the root page.
            *self.stage_pages.borrow_mut() = pages;
            *self.next_btns.borrow_mut() = next_btns;

            // Surface which adapter won (hybrid laptops: dedicated GPU must
            // beat the iGPU — og-viewer ranks DiscreteGpu first) as the
            // viewport tooltip and a one-time toast.
            self.viewport.connect_gpu_name_notify(clone!(
                #[weak]
                obj,
                move |viewport| {
                    if let Some(name) = viewport.gpu_name() {
                        viewport.set_tooltip_text(Some(&format!("GPU: {name}")));
                        obj.imp()
                            .toast_overlay
                            .add_toast(adw::Toast::new(&format!("Using GPU: {name}")));
                    }
                }
            ));

            // --- Welcome / wizard stack behind a toast overlay ---
            let welcome = crate::welcome::Welcome::new();
            self.main_stack.add_named(&welcome, Some("welcome"));
            self.main_stack.add_named(&self.nav_view, Some("wizard"));
            self.main_stack.set_visible_child_name("welcome");

            self.toast_overlay.set_child(Some(&self.main_stack));
            obj.set_content(Some(&self.toast_overlay));
        }
```

Notes for the implementer:
- The old `connect_gpu_available_notify` block that disabled the Train sidebar row is **deleted entirely** — `TrainPanel::refresh_idle_state` already shows its "nogpu" state page by checking `win.viewport().gpu_available()` on map.
- `stage_index` stays (it is used above); it remains the free function at the bottom of the file.
- The debug `MenuButton` moves out of `constructed()` into a helper because each page header needs its own button instance (a widget can only have one parent). Add to `impl Window` (inside the existing `#[cfg(debug_assertions)]` section):

```rust
    /// A fresh debug menu button (one per page header — a widget can only
    /// have one parent). All buttons share the same window actions.
    #[cfg(debug_assertions)]
    fn debug_menu_button(&self) -> gtk::MenuButton {
        let menu = gio::Menu::new();
        menu.append(Some("Random splats"), Some("win.debug-random-splats"));
        menu.append(Some("Open PLY in viewport"), Some("win.debug-open-ply"));
        gtk::MenuButton::builder()
            .icon_name("applications-science-symbolic")
            .tooltip_text("Debug")
            .menu_model(&menu)
            .build()
    }
```

and call `obj.install_debug_actions();` once at the end of `constructed()` inside a `#[cfg(debug_assertions)]` block:

```rust
            #[cfg(debug_assertions)]
            obj.install_debug_actions();
```

- [ ] **Step 3: Rewrite `set_project`, `set_stage_status`, `refresh_stage_statuses`; delete dead API**

Replace `set_project`:

```rust
    /// Swap the welcome view for the wizard, remember the project as a
    /// recent, and resume at the first unfinished stage (the back stack is
    /// built to match pipeline order, so Back walks earlier stages).
    pub fn set_project(&self, project: Project) {
        crate::recents::add(crate::recents::RecentEntry {
            name: project.meta.name.clone(),
            path: project.dir.clone(),
        });
        self.set_title(Some(&format!("{} — OpenGaussian", project.meta.name)));
        // Drop any previous project's training session (aborting its driver).
        self.imp().train_session.borrow_mut().take();
        let resume_at = Pipeline::from_project(&project).first_pending();
        *self.imp().project.borrow_mut() = Some(Rc::new(RefCell::new(project)));
        self.refresh_stage_statuses();
        // Drop any previous project's scene; the pop-out (if open) reloads
        // the sparse overlay lazily.
        self.viewport().clear();
        self.refresh_scene_overlay();
        self.imp().main_stack.set_visible_child_name("wizard");
        self.push_through(resume_at);
    }

    /// Reset the navigation stack to Import..=`stage`, without animation.
    fn push_through(&self, stage: Stage) {
        let pages = self.imp().stage_pages.borrow();
        let stack: Vec<_> = pages[..=stage_index(stage)].iter().collect();
        self.imp().nav_view.replace(&stack);
    }
```

Replace `set_stage_status` and keep `refresh_stage_statuses` as-is (it already just loops calling `set_stage_status`):

```rust
    /// Reflect one stage's status on its wizard page: the "Continue to …"
    /// button is only sensitive once the stage is Done.
    pub fn set_stage_status(&self, stage: Stage, status: &StageStatus) {
        let btns = self.imp().next_btns.borrow();
        let Some(Some(btn)) = btns.get(stage_index(stage)) else {
            return; // Last stage has no Next button.
        };
        let done = matches!(status, StageStatus::Done);
        btn.set_sensitive(done);
        btn.set_tooltip_text(match status {
            StageStatus::Done => None,
            StageStatus::Running => Some("Waiting for this step to finish"),
            _ => Some("Complete this step first"),
        });
    }
```

Delete `connect_stage_selected` and its `stage_selected_cbs` plumbing (already removed from the struct in Step 1). Also update the module doc comment at the top of the file:

```rust
//! Main window: welcome view that swaps to an `adw::NavigationView` wizard
//! (one page per pipeline stage) once a project is set. The shared 3D
//! viewport lives in a pop-out viewer window, not in the main window.
```

- [ ] **Step 4: Build and lint**

Run: `cargo build -p opengaussian && cargo clippy -p opengaussian -- -D warnings`
Expected: clean. (`refresh_scene_overlay` still references the viewport; it compiles unchanged — Task 3 makes it lazy.)

- [ ] **Step 5: Smoke-run**

Run: `cargo run -p opengaussian` (needs a display; skip if headless and note it in the report).
Expected: welcome view; opening/creating a project shows the Import page with "Step 1 of 4", a disabled "Continue to Poses" pill at the bottom, native back button appears after pushing pages. No 3D viewport in the main window.

- [ ] **Step 6: Commit**

```bash
git add apps/opengaussian/src/window.rs
git commit -m "feat(ui): replace sidebar layout with NavigationView wizard"
```

---

### Task 3: Pop-out viewer window + lazy sparse overlay

Singleton pop-out holding the `Viewport`, opened via a `win.open-3d-view` action; sparse overlay loads only while the pop-out exists.

**Files:**
- Create: `apps/opengaussian/src/viewer_window.rs`
- Modify: `apps/opengaussian/src/main.rs` (add `mod viewer_window;`)
- Modify: `apps/opengaussian/src/window.rs` (add `viewer_window` field + action + `open_viewer_window` + lazy `refresh_scene_overlay`)

**Interfaces:**
- Produces: `crate::viewer_window::present(win: &crate::window::Window)` — creates or presents the singleton; `Window::viewer_window_open(&self) -> bool`; window action `win.open-3d-view` (usable via `set_action_name` from any panel, Task 4).
- Consumes: `Window::viewport()` (existing), `Window::refresh_scene_overlay()` (existing, made lazy here).

- [ ] **Step 1: Create `apps/opengaussian/src/viewer_window.rs`**

```rust
//! Singleton pop-out "3D View" window.
//!
//! Holds the process's single [`crate::viewport::Viewport`] while open.
//! The viewport widget is owned by the main [`crate::window::Window`] and
//! only *parented* here; closing the window unparents it again, which stops
//! its frame-clock ticks — so a closed viewer window costs zero rendering,
//! readback, and texture-upload work (training gets the whole GPU).

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;

/// Present the singleton viewer window, creating it on first use. Also
/// (re)loads the sparse overlay, which is skipped while no window exists.
pub fn present(win: &crate::window::Window) {
    if let Some(existing) = win.imp().viewer_window.borrow().as_ref() {
        existing.present();
        return;
    }

    let title = match win.project() {
        Some(p) => format!("3D View — {}", p.borrow().meta.name),
        None => "3D View".to_string(),
    };
    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&adw::HeaderBar::new());
    toolbar.set_content(Some(&win.viewport()));

    let window = adw::Window::builder()
        .title(&title)
        .default_width(960)
        .default_height(640)
        .content(&toolbar)
        .build();

    // Closing unparents the viewport (stopping render ticks) and clears the
    // singleton slot; the viewport object and its Viewer task live on.
    window.connect_close_request(clone!(
        #[weak]
        win,
        #[upgrade_or]
        glib::Propagation::Proceed,
        move |window| {
            if let Some(toolbar) = window.content().and_downcast::<adw::ToolbarView>() {
                toolbar.set_content(gtk::Widget::NONE);
            }
            win.imp().viewer_window.borrow_mut().take();
            glib::Propagation::Proceed
        }
    ));

    *win.imp().viewer_window.borrow_mut() = Some(window.clone());
    window.present();
    // Overlay loading is lazy: it only runs while a viewer window exists.
    win.refresh_scene_overlay();
}
```

Note: `win.imp()` is only visible inside the crate if the imp module is reachable. `window.rs` already exposes what panels need via public methods; for this file, add the two small public accessors in Step 2 instead of reaching into `imp` — i.e. replace the three `win.imp().viewer_window` uses above with `win.viewer_window_slot()` as defined in Step 2. Concretely: the borrow at the top becomes `win.viewer_window_slot().borrow()`, and the two mutations become `win.viewer_window_slot().borrow_mut()`.

- [ ] **Step 2: Wire the slot + action into `Window`**

In `apps/opengaussian/src/window.rs`, add to the imp struct:

```rust
        /// Singleton pop-out viewer window while open (see viewer_window.rs).
        pub viewer_window: RefCell<Option<adw::Window>>,
```

Add to `impl Window`:

```rust
    /// Slot holding the pop-out viewer window while it is open. `Rc`-free:
    /// the slot lives on the window imp; viewer_window.rs manages it.
    pub fn viewer_window_slot(&self) -> &RefCell<Option<adw::Window>> {
        &self.imp().viewer_window
    }

    /// Whether the pop-out 3D view is currently open.
    pub fn viewer_window_open(&self) -> bool {
        self.imp().viewer_window.borrow().is_some()
    }
```

`viewer_window_slot` returning `&RefCell` from `&self` does not compile directly (imp borrow lifetime is fine — `imp()` returns `&imp::Window` tied to `&self`, so this works as written). If the borrow checker rejects it in practice, fall back to keeping the three `imp` accesses in `viewer_window.rs` and add `pub use imp;`-style visibility instead — but try the accessor first.

At the end of `constructed()`, install the action:

```rust
            let action = gio::SimpleAction::new("open-3d-view", None);
            action.connect_activate(clone!(
                #[weak]
                obj,
                move |_, _| crate::viewer_window::present(&obj)
            ));
            obj.add_action(&action);
```

- [ ] **Step 3: Make `refresh_scene_overlay` lazy**

At the top of `Window::refresh_scene_overlay`, after clearing the overlay, bail out when no viewer window exists:

```rust
    pub fn refresh_scene_overlay(&self) {
        let viewport = self.viewport();
        viewport.set_scene_overlay(Vec::new(), Vec::new());
        // Lazy: parsing the sparse model is pointless while the pop-out is
        // closed; viewer_window::present re-calls this on open.
        if !self.viewer_window_open() {
            return;
        }
        // ... rest unchanged ...
```

Also update the doc comment on the method to mention the laziness.

In `apps/opengaussian/src/main.rs`, add `mod viewer_window;` alongside the other module declarations.

- [ ] **Step 4: Build and lint**

Run: `cargo build -p opengaussian && cargo clippy -p opengaussian -- -D warnings`
Expected: clean.

- [ ] **Step 5: Smoke-run (with display)**

Run: `cargo run -p opengaussian`, open a project, then in a debug build use the debug menu → "Random splats" — it should complain or show nothing in the main window (viewport unparented). Activate the `win.open-3d-view` action (Task 4 adds the buttons; for now test via the debug "Open PLY in viewport" flow after opening the pop-out manually with `gtk::prelude::WidgetExt::activate_action(&window, "win.open-3d-view", None)` from a temporary debug menu item, or just defer interactive testing to Task 4).
Expected: pop-out opens titled "3D View — {project}", shows the viewport; closing it leaves the app running; reopening works (singleton — no double-Viewer crash).

- [ ] **Step 6: Commit**

```bash
git add apps/opengaussian/src/viewer_window.rs apps/opengaussian/src/window.rs apps/opengaussian/src/main.rs
git commit -m "feat(ui): pop-out 3D viewer window with lazy sparse overlay"
```

---

### Task 4: "Open 3D View" buttons on Poses and Train

**Files:**
- Modify: `apps/opengaussian/src/stages/poses.rs`
- Modify: `apps/opengaussian/src/stages/train.rs`

**Interfaces:**
- Consumes: window action `win.open-3d-view` from Task 3 (buttons use `set_action_name`, no signal wiring needed).

- [ ] **Step 1: Poses panel button**

In `poses.rs` imp struct, add:

```rust
        /// Shows the sparse cloud + frusta in the pop-out; visible once SfM
        /// has completed.
        pub view_btn: gtk::Button,
```

In `constructed()`, after `self.run_btn` is configured, configure and place the button in the ready state box (`ready_box`), directly after `self.run_btn`:

```rust
            self.view_btn.set_label("Open 3D View");
            self.view_btn.add_css_class("pill");
            self.view_btn.set_halign(gtk::Align::Center);
            self.view_btn.set_action_name(Some("win.open-3d-view"));
            self.view_btn.set_visible(false);
            ready_box.append(&self.view_btn);
```

In `refresh_idle_state` (poses.rs:252), after the existing state handling, set visibility from project state — the button shows only when SfM is done:

```rust
        let sfm_done = self
            .window()
            .and_then(|w| w.project())
            .is_some_and(|p| p.borrow().meta.sfm.done);
        imp.view_btn.set_visible(sfm_done);
```

Also make the SfM success path (the `Finished(Ok(..))` arm around poses.rs:502, where `win.refresh_scene_overlay()` is called) show it immediately:

```rust
                imp.view_btn.set_visible(true);
```

- [ ] **Step 2: Train panel button**

In `train.rs` imp struct, add:

```rust
        /// Opens the live splat preview in the pop-out viewer window.
        pub view_btn: gtk::Button,
```

In `constructed()`, add the button to the running-state `controls` box (train.rs:198, next to pause/stop):

```rust
            self.view_btn.set_label("Open 3D View");
            self.view_btn.add_css_class("pill");
            self.view_btn.set_action_name(Some("win.open-3d-view"));
            controls.append(&self.view_btn);
```

The button is always visible in the running state — the live preview is exactly what you open mid-run, and after finish/stop the state stack returns to "settings" anyway.

- [ ] **Step 3: Build and lint**

Run: `cargo build -p opengaussian && cargo clippy -p opengaussian -- -D warnings`
Expected: clean.

- [ ] **Step 4: Smoke-run (with display)**

Run: `cargo run -p opengaussian` with a project that has completed SfM (or run a small SfM). On the Poses page: "Open 3D View" visible, click opens pop-out showing sparse points + frusta. Start training: button in the running controls opens the pop-out with live splats; closing it mid-run keeps training going (watch steps/sec continue in the readouts).
Expected: all of the above; no crash on repeated open/close.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/stages/poses.rs apps/opengaussian/src/stages/train.rs
git commit -m "feat(ui): Open 3D View buttons on Poses and Train pages"
```

---

### Task 5: Export success page

Give the wizard a closing screen: after a successful export, the Export page shows a success `AdwStatusPage` with an "Open Folder" button (reusing the folder-opening the success toast already does) and an "Export Again" back-link to the ready state.

**Files:**
- Modify: `apps/opengaussian/src/stages/export.rs`

**Interfaces:**
- Consumes: nothing new. The existing export success path (where the success toast with its open-folder action is built) is extended.

- [ ] **Step 1: Add the "done" state page**

In `export.rs` imp struct, add:

```rust
        /// Success page shown after an export; description carries the path.
        pub done_page: adw::StatusPage,
```

In `constructed()`, before the `state_stack.add_named` calls, build the page:

```rust
            self.done_page.set_icon_name(Some("object-select-symbolic"));
            self.done_page.set_title("Export Complete");
            let open_btn = gtk::Button::with_label("Open Folder");
            open_btn.add_css_class("suggested-action");
            open_btn.add_css_class("pill");
            open_btn.set_halign(gtk::Align::Center);
            let again_btn = gtk::Button::with_label("Export Again");
            again_btn.add_css_class("pill");
            again_btn.set_halign(gtk::Align::Center);
            let done_box = gtk::Box::new(gtk::Orientation::Vertical, 12);
            done_box.append(&open_btn);
            done_box.append(&again_btn);
            self.done_page.set_child(Some(&done_box));
```

Register it: `self.state_stack.add_named(&self.done_page, Some("done"));` next to the existing `add_named` calls.

Wire `again_btn` to return to the ready state:

```rust
            again_btn.connect_clicked(clone!(
                #[weak]
                obj,
                move |_| obj.refresh_state()
            ));
```

Wire `open_btn` exactly like the existing success toast's open-folder action: find the success arm of `export_flow` (search for where the toast is built after a successful write — it launches the file manager for the destination directory) and reuse the same launch call, reading the destination from a new imp field set at that point:

```rust
        /// Destination of the last successful export, for the Open Folder button.
        pub last_export_dir: RefCell<Option<std::path::PathBuf>>,
```

```rust
            open_btn.connect_clicked(clone!(
                #[weak(rename_to = panel)]
                obj,
                move |_| {
                    if let Some(dir) = panel.imp().last_export_dir.borrow().clone() {
                        gtk::FileLauncher::new(Some(&gio::File::for_path(&dir)))
                            .launch(gtk::Window::NONE, gio::Cancellable::NONE, |_| {});
                    }
                }
            ));
```

(If the existing toast code uses a different launch mechanism, copy that mechanism instead — consistency with what's already tested wins.)

- [ ] **Step 2: Show it on success**

In the export success arm (after the toast is queued), set the description and switch state:

```rust
                imp.last_export_dir.borrow_mut().replace(dir.clone());
                imp.done_page
                    .set_description(Some(&dest.display().to_string()));
                imp.state_stack.set_visible_child_name("done");
```

where `dest` is the exported file path and `dir` its parent directory (both already in scope in that arm — adapt names to the actual locals).

`refresh_state` must not immediately clobber the "done" state on the next map: at the top of `refresh_state`, treat "done" like the mid-export guard **only when triggered by map** — simplest correct rule: leave `refresh_state` unchanged (map/Export-Again both re-derive to "ready"/"locked"), and accept that leaving the page and coming back resets to "ready". That matches wizard semantics (the success screen is transient) and needs no new state.

- [ ] **Step 3: Build, lint, smoke**

Run: `cargo build -p opengaussian && cargo clippy -p opengaussian -- -D warnings`
Expected: clean. With a display and a trained project: export → success page with working "Open Folder" and "Export Again".

- [ ] **Step 4: Commit**

```bash
git add apps/opengaussian/src/stages/export.rs
git commit -m "feat(ui): export success page closes out the wizard"
```

---

### Task 6: Final sweep — tests, docs, manual verification

**Files:**
- Modify: `README.md` (only if it describes the old sidebar layout — check first)
- Modify: `docs/superpowers/specs/2026-07-16-opengaussian-v1-design.md` — do NOT edit (historical record); skip.

- [ ] **Step 1: Full workspace check**

Run: `cargo fmt --all -- --check && cargo clippy --workspace -- -D warnings && cargo test --workspace`
Expected: all clean/pass. Fix anything that isn't, then re-run.

- [ ] **Step 2: README check**

Run: `grep -n -i "sidebar\|bottom panel\|split" README.md`
If hits describe the old layout, update the wording to the wizard + pop-out design. Otherwise skip.

- [ ] **Step 3: Manual verification checklist (needs display + GPU)**

Walk through and record results:

1. Fresh project: welcome → Import ("Step 1 of 4"), Next disabled until images imported.
2. Import images → Next enables → Poses → run SfM → banner + "Open 3D View" appears → pop-out shows sparse cloud + frusta.
3. Train: start a short run; "Open 3D View" shows live splats; **close the pop-out mid-run and confirm steps/sec in the readouts increases** (the perf claim); reopen — preview resumes.
4. Back from Train to Import, re-import → downstream Next buttons disable again (statuses re-derived).
5. Export: export PLY → success page → "Open Folder" works → "Export Again" returns to form.
6. Reopen the project after quitting mid-pipeline: wizard resumes at first unfinished stage with a correct back stack.
7. Ctrl+W on the pop-out closes only the pop-out.

- [ ] **Step 4: Commit any fixes**

```bash
git add -A
git commit -m "chore: post-redesign fixes from manual verification"
```

(Skip the commit if nothing changed.)

---

## Self-Review Notes

- Spec coverage: main-window wizard (Task 2), step pages/minimal chrome (Tasks 2, 4, 5 — panels reused per spec), pop-out + eager-viewport/lazy-parenting + lazy overlay (Task 3), resume logic + unit test (Task 1), error handling inherited (no task needed — nothing removed), manual perf checklist (Task 6).
- Type consistency: `first_pending()` (Task 1) consumed in Task 2 `set_project`; `viewer_window_slot()`/`viewer_window_open()` (Task 3 Step 2) consumed in Task 3 Step 1/3; `win.open-3d-view` action name consistent across Tasks 3 and 4.
- Known judgment calls for implementers: the `viewer_window_slot` accessor note in Task 3 Step 2, and the export success `FileLauncher` note in Task 5 Step 1 — both spell out the fallback.
