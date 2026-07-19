use gtk::{gdk, glib, graphene, gsk};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use brush_render::camera::Camera;
use glib::clone;
use og_train::{SplatView, Splats};
use og_viewer::effects::Active;
use og_viewer::effects::splat::SplatContext;
use og_viewer::selection::ScreenShape;
use og_viewer::{CameraRig, FrustumLines, Grade, PointVertex, RgbaFrame, SceneInput, Viewer};

use crate::splat_editor::SelectMode;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

type ShapeCapturedCb = Box<dyn Fn(ScreenShape, Camera, glam::Vec2, SelectMode)>;

const RENDER_INTERVAL: Duration = Duration::from_millis(33);
const ORBIT_SPEED: f32 = 0.008;
const ZOOM_SPEED: f32 = 0.15;

struct RenderRequest {
    rig: CameraRig,
    width: u32,
    height: u32,
    splats: Option<Splats>,
    points: Arc<Vec<PointVertex>>,
    frusta: Arc<Vec<FrustumLines>>,
    lines: Arc<Vec<PointVertex>>,
    show_overlay: bool,
    grade: Grade,
    effects: Arc<Vec<Active>>,
    bounds: (glam::Vec3, f32),
    reply: Option<tokio::sync::oneshot::Sender<Result<RgbaFrame, String>>>,
}

enum RenderEvent {
    Ready(burn_wgpu::WgpuDevice, String),
    Frame(RgbaFrame),
    RenderError(String),
    GpuUnavailable(String),
}

mod imp {
    use super::*;

    #[derive(glib::Properties, Default)]
    #[properties(wrapper_type = super::Viewport)]
    pub struct Viewport {
        #[property(get)]
        pub gpu_available: Cell<bool>,
        #[property(get)]
        pub gpu_name: RefCell<Option<String>>,
        pub rig: Cell<CameraRig>,
        pub texture: RefCell<Option<gdk::MemoryTexture>>,
        req_tx: RefCell<Option<mpsc::UnboundedSender<RenderRequest>>>,
        pub burn_device: RefCell<Option<burn_wgpu::WgpuDevice>>,
        pub points: RefCell<Arc<Vec<PointVertex>>>,
        pub frusta: RefCell<Arc<Vec<FrustumLines>>>,
        pub camera_path: RefCell<Arc<Vec<PointVertex>>>,
        pub show_points: Cell<bool>,
        pub show_frusta: Cell<bool>,
        pub show_splats: Cell<bool>,
        pub splat_view: RefCell<Option<SplatView>>,
        pub debug_splats: RefCell<Option<Box<Splats>>>,
        pub needs_render: Cell<bool>,
        pub in_flight: Cell<bool>,
        pub last_request: Cell<Option<Instant>>,
        pub last_tick: Cell<Option<Instant>>,
        pub last_size: Cell<(i32, i32)>,
        pub pressed_keys: RefCell<HashSet<char>>,
        pub status_page: RefCell<Option<adw::StatusPage>>,
        pub active_tool: Cell<Option<super::CleanupTool>>,
        pub tool_points: RefCell<Vec<(f64, f64)>>,
        pub edited_splats: RefCell<Option<Box<Splats>>>,
        pub shape_captured: RefCell<Option<ShapeCapturedCb>>,
        pub grade: Cell<Grade>,
        pub effects: RefCell<Arc<Vec<Active>>>,
        pub scene_bounds: Cell<Option<(glam::Vec3, f32)>>,
        pub offscreen_busy: Cell<bool>,
        pub camera_moved: RefCell<Option<Box<dyn Fn()>>>,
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
                snapshot.append_color(&gdk::RGBA::new(0.08, 0.08, 0.10, 1.0), &bounds);
            }
            if let Some(texture) = self.texture.borrow().as_ref() {
                snapshot.append_texture(texture, &bounds);
            }
            let points = self.tool_points.borrow();
            if let (Some(tool), true) = (self.active_tool.get(), points.len() >= 2) {
                let first = points[0];
                let last = *points.last().expect("len checked");
                let builder = gsk::PathBuilder::new();
                match tool {
                    super::CleanupTool::Rect => {
                        let rect = graphene::Rect::new(
                            first.0.min(last.0) as f32,
                            first.1.min(last.1) as f32,
                            (last.0 - first.0).abs() as f32,
                            (last.1 - first.1).abs() as f32,
                        );
                        builder.add_rect(&rect);
                    }
                    super::CleanupTool::Ellipse => {
                        let center = graphene::Point::new(
                            ((first.0 + last.0) / 2.0) as f32,
                            ((first.1 + last.1) / 2.0) as f32,
                        );
                        let (rx, ry) = (
                            ((last.0 - first.0) / 2.0).abs() as f32,
                            ((last.1 - first.1) / 2.0).abs() as f32,
                        );
                        add_ellipse(&builder, center, rx, ry);
                    }
                    super::CleanupTool::Lasso => {
                        builder.move_to(first.0 as f32, first.1 as f32);
                        for p in points.iter().skip(1) {
                            builder.line_to(p.0 as f32, p.1 as f32);
                        }
                        builder.close();
                    }
                    super::CleanupTool::Brush => {
                        builder.move_to(first.0 as f32, first.1 as f32);
                        for p in points.iter().skip(1) {
                            builder.line_to(p.0 as f32, p.1 as f32);
                        }
                        builder.add_circle(
                            &graphene::Point::new(last.0 as f32, last.1 as f32),
                            super::Viewport::BRUSH_RADIUS as f32,
                        );
                    }
                }
                let path = builder.to_path();
                let stroke = gsk::Stroke::new(1.5);
                snapshot.append_stroke(&path, &stroke, &gdk::RGBA::new(1.0, 1.0, 1.0, 0.9));
            }
            self.parent_snapshot(snapshot);
        }
    }

    impl Viewport {
        fn spawn_render_task(&self) {
            let (req_tx, mut req_rx) = mpsc::unbounded_channel::<RenderRequest>();
            let (evt_tx, mut evt_rx) = mpsc::unbounded_channel::<RenderEvent>();
            *self.req_tx.borrow_mut() = Some(req_tx);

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
                                lines: &req.lines,
                                show_overlay: req.show_overlay,
                                grade: req.grade,
                                effects: &req.effects,
                                splat_context: SplatContext {
                                    center: req.bounds.0.to_array(),
                                    radius: req.bounds.1,
                                    camera_pos: camera.position.to_array(),
                                },
                            };
                            let result = viewer
                                .render_scene(scene, &camera, req.width, req.height)
                                .await
                                .map_err(|e| format!("{e:#}"));
                            if let Some(reply) = req.reply {
                                let _ = reply.send(result.clone());
                            }
                            let event = match result {
                                Ok(frame) => RenderEvent::Frame(frame),
                                Err(e) => RenderEvent::RenderError(e),
                            };
                            if evt_tx.send(event).is_err() {
                                break;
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
                        self.notify_camera_moved();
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

            let live_view =
                self.splat_view.borrow().is_some() && self.edited_splats.borrow().is_none();
            if self.offscreen_busy.get() {
                return;
            }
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

            let splats = self.current_splats();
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
            let lines = self.camera_path.borrow().clone();
            let show_overlay = !points.is_empty() || !frusta.is_empty() || !lines.is_empty();
            let request = RenderRequest {
                rig: self.rig.get(),
                width: w as u32,
                height: h as u32,
                splats,
                points,
                frusta,
                lines,
                show_overlay,
                grade: self.grade.get(),
                effects: self.effects.borrow().clone(),
                bounds: self.bounds(),
                reply: None,
            };
            if tx.send(request).is_ok() {
                self.in_flight.set(true);
                self.needs_render.set(false);
                self.last_request.set(Some(now));
            }
        }

        /// Where the scene sits, so effects can size themselves to it. Falls
        /// back to the camera rig, which always frames whatever is loaded.
        pub(super) fn bounds(&self) -> (glam::Vec3, f32) {
            self.scene_bounds.get().unwrap_or_else(|| {
                let rig = self.rig.get();
                (rig.target, rig.distance.max(0.1))
            })
        }

        pub(super) fn request_sender(&self) -> Option<mpsc::UnboundedSender<RenderRequest>> {
            self.req_tx.borrow().clone()
        }

        pub(super) fn current_splats(&self) -> Option<Splats> {
            if !self.show_splats.get() {
                return None;
            }
            self.edited_splats
                .borrow()
                .as_deref()
                .cloned()
                .or_else(|| {
                    self.splat_view
                        .borrow()
                        .as_ref()
                        .and_then(|view| view.latest())
                })
                .or_else(|| self.debug_splats.borrow().as_deref().cloned())
        }

        pub(super) fn notify_camera_moved(&self) {
            if let Some(cb) = self.camera_moved.borrow().as_ref() {
                cb();
            }
        }

        fn pan_by(&self, dx: f32, dy: f32) {
            let obj = self.obj();
            let (w, h) = (obj.width().max(1) as f32, obj.height().max(1) as f32);
            let mut rig = self.rig.get();
            rig.pan(dx / w, dy / h);
            self.rig.set(rig);
            self.needs_render.set(true);
            self.notify_camera_moved();
        }

        fn setup_input(&self) {
            let obj = self.obj();

            let orbit = drag_gesture(obj.as_ref(), gdk::BUTTON_PRIMARY, |obj, gesture, dx, dy| {
                let imp = obj.imp();
                if imp.active_tool.get().is_some() {
                    if let Some((sx, sy)) = gesture.start_point() {
                        let (ox, oy) = gesture.offset().unwrap_or((0.0, 0.0));
                        imp.tool_points.borrow_mut().push((sx + ox, sy + oy));
                        obj.queue_draw();
                    }
                    return;
                }
                let shift = gesture
                    .current_event_state()
                    .contains(gdk::ModifierType::SHIFT_MASK);
                if shift {
                    imp.pan_by(dx, dy);
                } else {
                    let mut rig = imp.rig.get();
                    rig.orbit(-dx * ORBIT_SPEED, dy * ORBIT_SPEED);
                    imp.rig.set(rig);
                    imp.needs_render.set(true);
                    imp.notify_camera_moved();
                }
            });
            orbit.connect_drag_end(clone!(
                #[weak]
                obj,
                move |gesture, _, _| {
                    let imp = obj.imp();
                    let Some(tool) = imp.active_tool.get() else {
                        return;
                    };
                    let points = std::mem::take(&mut *imp.tool_points.borrow_mut());
                    obj.queue_draw();
                    let Some(shape) = shape_from_points(tool, &points) else {
                        return;
                    };
                    let state = gesture.current_event_state();
                    let mode = if state.contains(gdk::ModifierType::SHIFT_MASK) {
                        SelectMode::Add
                    } else if state.contains(gdk::ModifierType::CONTROL_MASK) {
                        SelectMode::Subtract
                    } else {
                        SelectMode::Replace
                    };
                    let scale = (obj.scale_factor() as f32).max(1.0);
                    let (w, h) = (obj.width() as f32 * scale, obj.height() as f32 * scale);
                    if w <= 0.0 || h <= 0.0 {
                        return;
                    }
                    let cam = imp.rig.get().to_camera(w / h);
                    let viewport_px = glam::Vec2::new(w, h);
                    if let Some(cb) = imp.shape_captured.borrow().as_ref() {
                        cb(scale_shape(shape, scale), cam, viewport_px, mode);
                    }
                }
            ));
            obj.add_controller(orbit);

            for button in [gdk::BUTTON_SECONDARY, gdk::BUTTON_MIDDLE] {
                let pan = drag_gesture(obj.as_ref(), button, |obj, _, dx, dy| {
                    obj.imp().pan_by(dx, dy);
                });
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
                    imp.notify_camera_moved();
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

fn drag_gesture(
    obj: &Viewport,
    button: u32,
    on_delta: impl Fn(&Viewport, &gtk::GestureDrag, f32, f32) + 'static,
) -> gtk::GestureDrag {
    let drag = gtk::GestureDrag::new();
    drag.set_button(button);
    let last = std::rc::Rc::new(Cell::new((0.0f64, 0.0f64)));
    let begin_last = last.clone();
    drag.connect_drag_begin(clone!(
        #[weak]
        obj,
        move |_, _, _| {
            begin_last.set((0.0, 0.0));
            obj.grab_focus();
        }
    ));
    drag.connect_drag_update(clone!(
        #[weak]
        obj,
        move |gesture, ox, oy| {
            let (lx, ly) = last.replace((ox, oy));
            on_delta(&obj, gesture, (ox - lx) as f32, (oy - ly) as f32);
        }
    ));
    drag
}

fn shape_from_points(tool: CleanupTool, points: &[(f64, f64)]) -> Option<ScreenShape> {
    let pts: Vec<glam::Vec2> = points
        .iter()
        .map(|(x, y)| glam::Vec2::new(*x as f32, *y as f32))
        .collect();
    let (first, last) = (*pts.first()?, *pts.last()?);
    let shape = match tool {
        CleanupTool::Rect => ScreenShape::Rect {
            min: first.min(last),
            max: first.max(last),
        },
        CleanupTool::Ellipse => ScreenShape::Ellipse {
            center: (first + last) / 2.0,
            radii: ((last - first) / 2.0).abs(),
        },
        CleanupTool::Lasso => {
            if pts.len() < 3 {
                return None;
            }
            ScreenShape::Lasso(pts)
        }
        CleanupTool::Brush => ScreenShape::Brush {
            stroke: pts,
            radius: Viewport::BRUSH_RADIUS as f32,
        },
    };
    Some(shape)
}

fn scale_shape(shape: ScreenShape, k: f32) -> ScreenShape {
    match shape {
        ScreenShape::Rect { min, max } => ScreenShape::Rect {
            min: min * k,
            max: max * k,
        },
        ScreenShape::Ellipse { center, radii } => ScreenShape::Ellipse {
            center: center * k,
            radii: radii * k,
        },
        ScreenShape::Lasso(pts) => ScreenShape::Lasso(pts.into_iter().map(|p| p * k).collect()),
        ScreenShape::Brush { stroke, radius } => ScreenShape::Brush {
            stroke: stroke.into_iter().map(|p| p * k).collect(),
            radius: radius * k,
        },
    }
}

fn add_ellipse(builder: &gsk::PathBuilder, c: graphene::Point, rx: f32, ry: f32) {
    const K: f32 = 0.552_284_8;
    let (x, y) = (c.x(), c.y());
    builder.move_to(x + rx, y);
    builder.cubic_to(x + rx, y + K * ry, x + K * rx, y + ry, x, y + ry);
    builder.cubic_to(x - K * rx, y + ry, x - rx, y + K * ry, x - rx, y);
    builder.cubic_to(x - rx, y - K * ry, x - K * rx, y - ry, x, y - ry);
    builder.cubic_to(x + K * rx, y - ry, x + rx, y - K * ry, x + rx, y);
    builder.close();
}

fn fly_key(keyval: gdk::Key) -> Option<char> {
    match keyval.to_lower().to_unicode() {
        Some(c @ ('w' | 'a' | 's' | 'd' | 'q' | 'e')) => Some(c),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CleanupTool {
    Rect,
    Ellipse,
    Lasso,
    Brush,
}

glib::wrapper! {
    pub struct Viewport(ObjectSubclass<imp::Viewport>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Viewport {
    pub const BRUSH_RADIUS: f64 = 30.0;

    pub fn new() -> Self {
        glib::Object::new()
    }

    pub fn set_active_tool(&self, tool: Option<CleanupTool>) {
        self.imp().active_tool.set(tool);
        self.imp().tool_points.borrow_mut().clear();
        self.queue_draw();
    }

    pub fn active_tool(&self) -> Option<CleanupTool> {
        self.imp().active_tool.get()
    }

    pub fn connect_shape_captured(
        &self,
        f: impl Fn(ScreenShape, Camera, glam::Vec2, SelectMode) + 'static,
    ) {
        *self.imp().shape_captured.borrow_mut() = Some(Box::new(f));
    }

    pub fn set_edited_splats(&self, splats: Option<Splats>) {
        *self.imp().edited_splats.borrow_mut() = splats.map(Box::new);
        self.imp().needs_render.set(true);
    }

    pub fn set_camera_path(&self, lines: Vec<PointVertex>) {
        let imp = self.imp();
        *imp.camera_path.borrow_mut() = Arc::new(lines);
        imp.needs_render.set(true);
    }

    pub fn set_scene_overlay(&self, points: Vec<PointVertex>, frusta: Vec<FrustumLines>) {
        let imp = self.imp();
        *imp.points.borrow_mut() = Arc::new(points);
        *imp.frusta.borrow_mut() = Arc::new(frusta);
        imp.needs_render.set(true);
    }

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
        if center.is_finite() && extent.is_finite() {
            imp.scene_bounds.set(Some((center, extent.max(1e-3))));
        }
        imp.needs_render.set(true);
    }

    /// The effects running right now, pushed by the timeline as the playhead moves.
    pub fn set_effects(&self, effects: Vec<Active>) {
        let imp = self.imp();
        if imp.effects.borrow().as_slice() != effects.as_slice() {
            *imp.effects.borrow_mut() = Arc::new(effects);
            imp.needs_render.set(true);
        }
    }

    pub fn set_show_points(&self, show: bool) {
        self.imp().show_points.set(show);
        self.imp().needs_render.set(true);
    }

    pub fn show_points(&self) -> bool {
        self.imp().show_points.get()
    }

    pub fn set_show_frusta(&self, show: bool) {
        self.imp().show_frusta.set(show);
        self.imp().needs_render.set(true);
    }

    pub fn show_frusta(&self) -> bool {
        self.imp().show_frusta.get()
    }

    pub fn set_show_splats(&self, show: bool) {
        self.imp().show_splats.set(show);
        self.imp().needs_render.set(true);
    }

    pub fn show_splats(&self) -> bool {
        self.imp().show_splats.get()
    }

    pub fn set_splat_view(&self, view: SplatView) {
        let imp = self.imp();
        *imp.splat_view.borrow_mut() = Some(view);
        imp.needs_render.set(true);
    }

    pub fn clear_splat_view(&self) {
        let imp = self.imp();
        imp.splat_view.borrow_mut().take();
        imp.needs_render.set(true);
    }

    #[cfg(debug_assertions)]
    pub fn set_debug_splats(&self, splats: Splats) {
        let imp = self.imp();
        *imp.debug_splats.borrow_mut() = Some(Box::new(splats));
        imp.needs_render.set(true);
    }

    pub fn clear(&self) {
        let imp = self.imp();
        *imp.points.borrow_mut() = Arc::new(Vec::new());
        *imp.frusta.borrow_mut() = Arc::new(Vec::new());
        imp.splat_view.borrow_mut().take();
        imp.debug_splats.borrow_mut().take();
        *imp.camera_path.borrow_mut() = Arc::new(Vec::new());
        imp.needs_render.set(true);
    }

    pub fn burn_device(&self) -> Option<burn_wgpu::WgpuDevice> {
        self.imp().burn_device.borrow().clone()
    }

    pub fn rig(&self) -> CameraRig {
        self.imp().rig.get()
    }

    pub fn set_rig(&self, rig: CameraRig) {
        let imp = self.imp();
        imp.rig.set(rig);
        imp.needs_render.set(true);
    }

    pub fn connect_camera_moved(&self, f: impl Fn() + 'static) {
        *self.imp().camera_moved.borrow_mut() = Some(Box::new(f));
    }

    pub fn grade(&self) -> Grade {
        self.imp().grade.get()
    }

    pub fn set_grade(&self, grade: Grade) {
        let imp = self.imp();
        if imp.grade.get() != grade {
            imp.grade.set(grade);
            imp.needs_render.set(true);
        }
    }

    pub fn set_offscreen_busy(&self, busy: bool) {
        let imp = self.imp();
        imp.offscreen_busy.set(busy);
        if !busy {
            imp.needs_render.set(true);
        }
    }

    pub async fn render_frame(
        &self,
        rig: CameraRig,
        effects: Vec<Active>,
        width: u32,
        height: u32,
    ) -> Result<RgbaFrame, String> {
        let imp = self.imp();
        let (reply, answer) = tokio::sync::oneshot::channel();
        let request = RenderRequest {
            rig,
            width,
            height,
            splats: imp.current_splats(),
            points: Arc::new(Vec::new()),
            frusta: Arc::new(Vec::new()),
            lines: Arc::new(Vec::new()),
            show_overlay: false,
            grade: imp.grade.get(),
            effects: Arc::new(effects),
            bounds: imp.bounds(),
            reply: Some(reply),
        };
        let Some(tx) = imp.request_sender() else {
            return Err("the renderer is not running".to_owned());
        };
        tx.send(request)
            .map_err(|_| "the render thread has stopped".to_owned())?;
        answer
            .await
            .map_err(|_| "the render thread dropped the frame".to_owned())?
    }
}

impl Default for Viewport {
    fn default() -> Self {
        Self::new()
    }
}
