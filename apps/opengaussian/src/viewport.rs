//! Async wgpu viewport widget.
//!
//! A `gtk::Widget` subclass that shows the 3D scene (splats, sparse points,
//! camera frusta) rendered off the GTK main thread. A single render loop on
//! a dedicated OS thread owns the [`og_viewer::Viewer`] (one per process —
//! its `Viewer::new` also calls `burn_init_device`, which must happen before
//! any training starts; the dedicated thread keeps cubecl's thread-derived
//! stream id stable, see `spawn_render_task`). Each frame-clock tick sends
//! at most one render request
//! (camera rig + size + scene snapshot) over an mpsc channel; finished
//! [`RgbaFrame`]s come back on another channel drained with
//! `glib::spawn_future_local` and are displayed as a `gdk::MemoryTexture`.
//!
//! Input: left-drag orbits (Shift+drag pans), scroll zooms, and WASD+QE fly
//! the camera while the widget has keyboard focus.

use gtk::{gdk, glib, graphene};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use glib::clone;
use og_train::{SplatView, Splats};
use og_viewer::{CameraRig, FrustumLines, PointVertex, RgbaFrame, SceneInput, Viewer};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Minimum interval between render requests (~30 fps).
const RENDER_INTERVAL: Duration = Duration::from_millis(33);
/// Orbit sensitivity in radians per pixel of drag.
const ORBIT_SPEED: f32 = 0.008;
/// Rig zoom units per scroll-wheel unit (each unit halves/doubles distance).
const ZOOM_SPEED: f32 = 0.15;

/// Snapshot of everything one frame needs, sent to the render task. Points
/// and frusta are shared via `Arc` so per-frame sends never copy the scene;
/// splat tensors are internally refcounted so the clone is cheap too.
struct RenderRequest {
    rig: CameraRig,
    width: u32,
    height: u32,
    splats: Option<Splats>,
    points: Arc<Vec<PointVertex>>,
    frusta: Arc<Vec<FrustumLines>>,
    show_overlay: bool,
}

/// Events from the render task back to the widget (main context).
enum RenderEvent {
    /// `Viewer::new()` succeeded; carries the shared burn device so callers
    /// (e.g. the debug splat generator) can create tensors on the viewer GPU,
    /// plus the adapter name for display (hybrid-laptop users can confirm
    /// the dedicated GPU was picked).
    Ready(burn_wgpu::WgpuDevice, String),
    Frame(RgbaFrame),
    /// One render failed; clears the in-flight flag so ticks keep trying.
    RenderError(String),
    /// `Viewer::new()` failed — no compatible GPU. Terminal.
    GpuUnavailable(String),
}

mod imp {
    use super::*;

    #[derive(glib::Properties, Default)]
    #[properties(wrapper_type = super::Viewport)]
    pub struct Viewport {
        /// True until `Viewer::new()` fails (no Vulkan-capable adapter).
        /// Window listens for the notify to disable GPU-dependent stages.
        #[property(get)]
        pub gpu_available: Cell<bool>,
        /// Adapter name once the viewer is up (e.g. "NVIDIA GeForce RTX
        /// 4070 Laptop GPU"); Window shows it so hybrid-laptop users can
        /// confirm the dedicated GPU was picked.
        #[property(get)]
        pub gpu_name: RefCell<Option<String>>,
        pub rig: Cell<CameraRig>,
        pub texture: RefCell<Option<gdk::MemoryTexture>>,
        req_tx: RefCell<Option<mpsc::UnboundedSender<RenderRequest>>>,
        pub burn_device: RefCell<Option<burn_wgpu::WgpuDevice>>,
        pub points: RefCell<Arc<Vec<PointVertex>>>,
        pub frusta: RefCell<Arc<Vec<FrustumLines>>>,
        /// Layer visibility toggles (viewer-window header buttons).
        pub show_points: Cell<bool>,
        pub show_frusta: Cell<bool>,
        pub show_splats: Cell<bool>,
        pub splat_view: RefCell<Option<SplatView>>,
        /// Boxed: `Splats` is 64-byte aligned, above the 16-byte limit
        /// GObject instance private data supports.
        pub debug_splats: RefCell<Option<Box<Splats>>>,
        /// Something changed (camera, scene, size) since the last request.
        pub needs_render: Cell<bool>,
        /// A request is with the render task; skip ticks until it answers.
        pub in_flight: Cell<bool>,
        pub last_request: Cell<Option<Instant>>,
        /// Previous tick instant, for the fly-camera dt.
        pub last_tick: Cell<Option<Instant>>,
        pub last_size: Cell<(i32, i32)>,
        /// Last drag offset, so drag-update deltas are incremental.
        pub drag_last: Cell<(f64, f64)>,
        pub pressed_keys: RefCell<HashSet<char>>,
        /// Set when the GPU is unavailable; drawn instead of the canvas.
        pub status_page: RefCell<Option<adw::StatusPage>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Viewport {
        const NAME: &'static str = "OgViewport";
        type Type = super::Viewport;
        type ParentType = gtk::Widget;

        fn class_init(klass: &mut Self::Class) {
            klass.set_layout_manager_type::<gtk::BinLayout>();
        }
    }

    #[glib::derived_properties]
    impl ObjectImpl for Viewport {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();
            obj.set_size_request(320, 240);
            obj.set_hexpand(true);
            obj.set_vexpand(true);
            obj.set_focusable(true);
            self.gpu_available.set(true);
            self.show_points.set(true);
            self.show_frusta.set(true);
            self.show_splats.set(true);
            self.needs_render.set(true);

            self.spawn_render_task();
            self.setup_input();

            obj.add_tick_callback(|widget, _clock| {
                widget.imp().on_tick();
                glib::ControlFlow::Continue
            });
        }

        fn dispose(&self) {
            if let Some(page) = self.status_page.take() {
                page.unparent();
            }
        }
    }

    impl WidgetImpl for Viewport {
        fn snapshot(&self, snapshot: &gtk::Snapshot) {
            let obj = self.obj();
            let bounds = graphene::Rect::new(0.0, 0.0, obj.width() as f32, obj.height() as f32);
            if self.status_page.borrow().is_none() {
                // Dark backdrop behind the (partially transparent) render.
                snapshot.append_color(&gdk::RGBA::new(0.08, 0.08, 0.10, 1.0), &bounds);
            }
            if let Some(texture) = self.texture.borrow().as_ref() {
                snapshot.append_texture(texture, &bounds);
            }
            // Draw children — the no-GPU status page, when present.
            self.parent_snapshot(snapshot);
        }
    }

    impl Viewport {
        /// Spawn the render task owning the [`Viewer`] plus the local future
        /// draining its events. Called once from `constructed`.
        fn spawn_render_task(&self) {
            let (req_tx, mut req_rx) = mpsc::unbounded_channel::<RenderRequest>();
            let (evt_tx, mut evt_rx) = mpsc::unbounded_channel::<RenderEvent>();
            *self.req_tx.borrow_mut() = Some(req_tx);

            // The Viewer is created eagerly: this is the process-wide burn
            // device warm-up that must precede any training session.
            //
            // The render loop runs on ONE dedicated OS thread, not on the
            // shared tokio pool: cubecl derives its stream id from the
            // current thread, so a render future migrating across tokio
            // workers mints a fresh compute stream per hop. The resulting
            // unplanned cross-stream semaphore dependencies can deadlock
            // against the trainer inside wgpu's fence lock (observed as the
            // app freezing — sometimes losing the device — whenever the 3D
            // view was open during training). One thread = one stable
            // stream, the same model as brush's own app.
            let render_thread = std::thread::Builder::new().name("og-render".into());
            render_thread
                .spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_time()
                        .build()
                        .expect("failed to build render-thread runtime");
                    rt.block_on(async move {
                        let mut viewer = match Viewer::new().await {
                            Ok(viewer) => viewer,
                            Err(e) => {
                                tracing::error!("viewer init failed: {e:#}");
                                let _ = evt_tx.send(RenderEvent::GpuUnavailable(format!("{e:#}")));
                                return;
                            }
                        };
                        let _ = evt_tx.send(RenderEvent::Ready(
                            viewer.burn_device().clone(),
                            viewer.adapter_name().to_owned(),
                        ));
                        while let Some(req) = req_rx.recv().await {
                            let camera = req.rig.to_camera(req.width as f32 / req.height as f32);
                            let scene = SceneInput {
                                splats: req.splats.as_ref(),
                                points: &req.points,
                                frusta: &req.frusta,
                                show_overlay: req.show_overlay,
                            };
                            let event = match viewer
                                .render_scene(scene, &camera, req.width, req.height)
                                .await
                            {
                                Ok(frame) => RenderEvent::Frame(frame),
                                Err(e) => RenderEvent::RenderError(format!("{e:#}")),
                            };
                            if evt_tx.send(event).is_err() {
                                break; // Widget is gone.
                            }
                        }
                    });
                })
                .expect("failed to spawn render thread");

            let weak = self.obj().downgrade();
            glib::spawn_future_local(async move {
                while let Some(event) = evt_rx.recv().await {
                    let Some(obj) = weak.upgrade() else { break };
                    obj.imp().on_render_event(event);
                }
            });
        }

        fn on_render_event(&self, event: RenderEvent) {
            match event {
                RenderEvent::Ready(device, adapter) => {
                    tracing::info!("rendering and training on GPU: {adapter}");
                    *self.burn_device.borrow_mut() = Some(device);
                    *self.gpu_name.borrow_mut() = Some(adapter);
                    self.obj().notify_gpu_name();
                }
                RenderEvent::Frame(frame) => {
                    self.in_flight.set(false);
                    let stride = frame.width as usize * 4;
                    // RgbaFrame alpha is premultiplied (see its docs): brush
                    // outputs rgb already scaled by coverage. A straight tag
                    // would make GSK re-multiply, darkening splat edges.
                    let texture = gdk::MemoryTexture::new(
                        frame.width as i32,
                        frame.height as i32,
                        gdk::MemoryFormat::R8g8b8a8Premultiplied,
                        &glib::Bytes::from_owned(frame.rgba),
                        stride,
                    );
                    *self.texture.borrow_mut() = Some(texture);
                    self.obj().queue_draw();
                }
                RenderEvent::RenderError(msg) => {
                    self.in_flight.set(false);
                    tracing::warn!("viewport render failed: {msg}");
                }
                RenderEvent::GpuUnavailable(msg) => {
                    tracing::error!("no compatible GPU: {msg}");
                    self.req_tx.borrow_mut().take();
                    self.texture.borrow_mut().take();
                    let page = adw::StatusPage::builder()
                        .icon_name("video-display-symbolic")
                        .title("No compatible GPU found")
                        .description("OpenGaussian needs a Vulkan-capable GPU.")
                        .build();
                    page.set_parent(&*self.obj());
                    *self.status_page.borrow_mut() = Some(page);
                    self.gpu_available.set(false);
                    self.obj().notify_gpu_available();
                    self.obj().queue_draw();
                }
            }
        }

        /// Frame-clock tick: advance the fly camera, then send at most one
        /// throttled render request when something changed (or a live splat
        /// view is attached, which re-renders continuously while training).
        fn on_tick(&self) {
            let obj = self.obj();
            let now = Instant::now();
            let dt = self
                .last_tick
                .replace(Some(now))
                .map(|t| (now - t).as_secs_f32().min(0.1))
                .unwrap_or(0.0);

            {
                let keys = self.pressed_keys.borrow();
                if !keys.is_empty() && dt > 0.0 {
                    let axis = |neg: char, pos: char| {
                        (keys.contains(&pos) as i32 - keys.contains(&neg) as i32) as f32
                    };
                    let (forward, right, up) = (axis('s', 'w'), axis('a', 'd'), axis('q', 'e'));
                    if forward != 0.0 || right != 0.0 || up != 0.0 {
                        let mut rig = self.rig.get();
                        rig.fly(forward, right, up, dt);
                        self.rig.set(rig);
                        self.needs_render.set(true);
                    }
                }
            }

            if !self.gpu_available.get() {
                return;
            }
            let scale = obj.scale_factor();
            let (w, h) = (obj.width() * scale, obj.height() * scale);
            if w <= 0 || h <= 0 {
                return;
            }
            if self.last_size.replace((w, h)) != (w, h) {
                self.needs_render.set(true);
            }

            let live_view = self.splat_view.borrow().is_some();
            if !(self.needs_render.get() || live_view) || self.in_flight.get() {
                return;
            }
            if let Some(last) = self.last_request.get()
                && now - last < RENDER_INTERVAL
            {
                return;
            }
            let Some(tx) = self.req_tx.borrow().clone() else {
                return;
            };

            let splats = self
                .show_splats
                .get()
                .then(|| {
                    self.splat_view
                        .borrow()
                        .as_ref()
                        .and_then(|view| view.latest())
                        .or_else(|| self.debug_splats.borrow().as_deref().cloned())
                })
                .flatten();
            let points = if self.show_points.get() {
                self.points.borrow().clone()
            } else {
                Arc::new(Vec::new())
            };
            let frusta = if self.show_frusta.get() {
                self.frusta.borrow().clone()
            } else {
                Arc::new(Vec::new())
            };
            let show_overlay = !points.is_empty() || !frusta.is_empty();
            let request = RenderRequest {
                rig: self.rig.get(),
                width: w as u32,
                height: h as u32,
                splats,
                points,
                frusta,
                show_overlay,
            };
            if tx.send(request).is_ok() {
                self.in_flight.set(true);
                self.needs_render.set(false);
                self.last_request.set(Some(now));
            }
        }

        /// Apply one incremental pan from a drag, in widget pixels.
        fn pan_by(&self, dx: f32, dy: f32) {
            let obj = self.obj();
            let (w, h) = (obj.width().max(1) as f32, obj.height().max(1) as f32);
            let mut rig = self.rig.get();
            rig.pan(dx / w, dy / h);
            self.rig.set(rig);
            self.needs_render.set(true);
        }

        /// Attach the drag/scroll/key controllers. Called from `constructed`.
        /// 3D-app conventions: left-drag orbits (Shift+left pans), right- or
        /// middle-drag pans, scroll zooms, WASD+QE fly.
        fn setup_input(&self) {
            let obj = self.obj();

            let drag = gtk::GestureDrag::new();
            drag.connect_drag_begin(clone!(
                #[weak]
                obj,
                move |_, _, _| {
                    obj.imp().drag_last.set((0.0, 0.0));
                    obj.grab_focus();
                }
            ));
            drag.connect_drag_update(clone!(
                #[weak]
                obj,
                move |gesture, ox, oy| {
                    let imp = obj.imp();
                    let (lx, ly) = imp.drag_last.replace((ox, oy));
                    let (dx, dy) = ((ox - lx) as f32, (oy - ly) as f32);
                    let shift = gesture
                        .current_event_state()
                        .contains(gdk::ModifierType::SHIFT_MASK);
                    if shift {
                        imp.pan_by(dx, dy);
                    } else {
                        // Scene follows the cursor: drag right orbits the
                        // camera left; drag down raises the camera.
                        let mut rig = imp.rig.get();
                        rig.orbit(-dx * ORBIT_SPEED, dy * ORBIT_SPEED);
                        imp.rig.set(rig);
                        imp.needs_render.set(true);
                    }
                }
            ));
            obj.add_controller(drag);

            // Right- and middle-button drags pan (each gesture keeps its own
            // last-offset so the shared `drag_last` cell stays left-only).
            for button in [gdk::BUTTON_SECONDARY, gdk::BUTTON_MIDDLE] {
                let pan = gtk::GestureDrag::new();
                pan.set_button(button);
                let last = std::rc::Rc::new(Cell::new((0.0f64, 0.0f64)));
                let begin_last = last.clone();
                pan.connect_drag_begin(clone!(
                    #[weak]
                    obj,
                    move |_, _, _| {
                        begin_last.set((0.0, 0.0));
                        obj.grab_focus();
                    }
                ));
                pan.connect_drag_update(clone!(
                    #[weak]
                    obj,
                    move |_, ox, oy| {
                        let (lx, ly) = last.replace((ox, oy));
                        obj.imp().pan_by((ox - lx) as f32, (oy - ly) as f32);
                    }
                ));
                obj.add_controller(pan);
            }

            let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
            scroll.connect_scroll(clone!(
                #[weak]
                obj,
                #[upgrade_or]
                glib::Propagation::Proceed,
                move |_, _dx, dy| {
                    let imp = obj.imp();
                    let mut rig = imp.rig.get();
                    rig.zoom(-dy as f32 * ZOOM_SPEED);
                    imp.rig.set(rig);
                    imp.needs_render.set(true);
                    glib::Propagation::Stop
                }
            ));
            obj.add_controller(scroll);

            let keys = gtk::EventControllerKey::new();
            keys.connect_key_pressed(clone!(
                #[weak]
                obj,
                #[upgrade_or]
                glib::Propagation::Proceed,
                move |_, keyval, _, state| {
                    // Modified keys are never fly keys: window shortcuts like
                    // Ctrl+W must pass through to their own handlers.
                    if state
                        .intersects(gdk::ModifierType::CONTROL_MASK | gdk::ModifierType::ALT_MASK)
                    {
                        return glib::Propagation::Proceed;
                    }
                    if let Some(key) = fly_key(keyval) {
                        obj.imp().pressed_keys.borrow_mut().insert(key);
                        return glib::Propagation::Stop;
                    }
                    glib::Propagation::Proceed
                }
            ));
            keys.connect_key_released(clone!(
                #[weak]
                obj,
                move |_, keyval, _, _| {
                    if let Some(key) = fly_key(keyval) {
                        obj.imp().pressed_keys.borrow_mut().remove(&key);
                    }
                }
            ));
            obj.add_controller(keys);

            // Losing focus must not leave fly keys stuck down.
            let focus = gtk::EventControllerFocus::new();
            focus.connect_leave(clone!(
                #[weak]
                obj,
                move |_| {
                    obj.imp().pressed_keys.borrow_mut().clear();
                }
            ));
            obj.add_controller(focus);
        }
    }
}

/// Map a keyval to its fly-control character (`w`/`a`/`s`/`d`/`q`/`e`).
fn fly_key(keyval: gdk::Key) -> Option<char> {
    match keyval.to_lower().to_unicode() {
        Some(c @ ('w' | 'a' | 's' | 'd' | 'q' | 'e')) => Some(c),
        _ => None,
    }
}

glib::wrapper! {
    pub struct Viewport(ObjectSubclass<imp::Viewport>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Viewport {
    pub fn new() -> Self {
        glib::Object::new()
    }

    /// Replace the sparse-point / camera-frustum overlay.
    #[allow(dead_code)] // consumed by the stage panels (Tasks 13-16)
    pub fn set_scene_overlay(&self, points: Vec<PointVertex>, frusta: Vec<FrustumLines>) {
        let imp = self.imp();
        *imp.points.borrow_mut() = Arc::new(points);
        *imp.frusta.borrow_mut() = Arc::new(frusta);
        imp.needs_render.set(true);
    }

    /// Frame a newly loaded scene: orient the rig to its up axis and orbit
    /// its center from a distance that fits the camera cloud.
    pub fn frame_scene(&self, up: glam::Vec3, center: glam::Vec3, extent: f32) {
        let imp = self.imp();
        let mut rig = imp.rig.get();
        rig.set_up(up);
        if center.is_finite() {
            rig.target = center;
        }
        if extent.is_finite() {
            rig.distance = extent.max(0.1);
        }
        imp.rig.set(rig);
        imp.needs_render.set(true);
    }

    /// Show or hide the sparse-point overlay layer.
    pub fn set_show_points(&self, show: bool) {
        self.imp().show_points.set(show);
        self.imp().needs_render.set(true);
    }

    pub fn show_points(&self) -> bool {
        self.imp().show_points.get()
    }

    /// Show or hide the camera-pose (frustum) overlay layer.
    pub fn set_show_frusta(&self, show: bool) {
        self.imp().show_frusta.set(show);
        self.imp().needs_render.set(true);
    }

    pub fn show_frusta(&self) -> bool {
        self.imp().show_frusta.get()
    }

    /// Show or hide the splat layer (live training view / debug splats).
    pub fn set_show_splats(&self, show: bool) {
        self.imp().show_splats.set(show);
        self.imp().needs_render.set(true);
    }

    pub fn show_splats(&self) -> bool {
        self.imp().show_splats.get()
    }

    /// Attach a live training splat view; the viewport polls `latest()` every
    /// render tick while set, so training progress shows up continuously.
    #[allow(dead_code)] // consumed by the train panel (Task 15)
    pub fn set_splat_view(&self, view: SplatView) {
        let imp = self.imp();
        *imp.splat_view.borrow_mut() = Some(view);
        imp.needs_render.set(true);
    }

    /// Show a fixed set of splats (debug builds: the "Random splats" action).
    /// A live [`SplatView`] with content takes precedence when attached.
    #[cfg(debug_assertions)]
    pub fn set_debug_splats(&self, splats: Splats) {
        let imp = self.imp();
        *imp.debug_splats.borrow_mut() = Some(Box::new(splats));
        imp.needs_render.set(true);
    }

    /// Drop all scene content (overlay, splat view, debug splats).
    #[allow(dead_code)] // consumed by the stage panels (Tasks 13-16)
    pub fn clear(&self) {
        let imp = self.imp();
        *imp.points.borrow_mut() = Arc::new(Vec::new());
        *imp.frusta.borrow_mut() = Arc::new(Vec::new());
        imp.splat_view.borrow_mut().take();
        imp.debug_splats.borrow_mut().take();
        imp.needs_render.set(true);
    }

    /// The burn device shared with the viewer's wgpu context, once
    /// `Viewer::new()` has completed. Tensors for display should be created
    /// on this device so they render without copies.
    #[allow(dead_code)] // consumed by the train panel (Task 15)
    pub fn burn_device(&self) -> Option<burn_wgpu::WgpuDevice> {
        self.imp().burn_device.borrow().clone()
    }
}

impl Default for Viewport {
    fn default() -> Self {
        Self::new()
    }
}
