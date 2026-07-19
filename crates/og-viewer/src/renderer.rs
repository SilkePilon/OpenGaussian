use anyhow::Context as _;
use brush_render::camera::Camera;
use brush_render::{Splats, TextureMode, burn_glue::resolve_to_cube_float, render_splats};
use glam::{Mat4, UVec2, Vec3};

use crate::effects::Active;
use crate::effects::image::{ImageFx, ImageFxUniform};
use crate::effects::splat::{SplatContext, apply_splat_effects};
use crate::grade::{Grade, GradeUniform};
use crate::overlay::{FrustumLines, OverlayPipeline, PointVertex};

#[derive(Clone, Debug)]
pub struct RgbaFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy)]
pub struct SceneInput<'a> {
    pub splats: Option<&'a Splats>,
    pub points: &'a [PointVertex],
    pub frusta: &'a [FrustumLines],
    pub lines: &'a [PointVertex],
    pub show_overlay: bool,
    pub grade: Grade,
    /// Effects running at this moment, in lane order.
    pub effects: &'a [Active],
    /// Where the scene sits, so effects can size themselves to it.
    pub splat_context: SplatContext,
}

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const READBACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

pub struct Viewer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    burn_device: burn_wgpu::WgpuDevice,
    overlay: OverlayPipeline,
    splat_blit: SplatBlitPipeline,
    adapter_name: String,
}

async fn pick_adapter(instance: &wgpu::Instance) -> anyhow::Result<wgpu::Adapter> {
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    for a in &adapters {
        tracing::info!(info = ?a.get_info(), "gpu adapter available");
    }

    if let Ok(wanted) = std::env::var("OPENGAUSSIAN_GPU")
        && !wanted.trim().is_empty()
    {
        let wanted_lc = wanted.to_lowercase();
        if let Some(a) = adapters
            .iter()
            .find(|a| a.get_info().name.to_lowercase().contains(&wanted_lc))
        {
            return Ok(a.clone());
        }
        tracing::warn!(
            "OPENGAUSSIAN_GPU={wanted:?} matched no adapter; falling back to automatic choice"
        );
    }

    fn rank(t: wgpu::DeviceType) -> u8 {
        match t {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        }
    }
    if let Some(a) = adapters
        .into_iter()
        .min_by_key(|a| rank(a.get_info().device_type))
    {
        return Ok(a);
    }

    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .context("no compatible GPU adapter")
}

impl Viewer {
    pub async fn new() -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pick_adapter(&instance).await?;
        tracing::info!(info = ?adapter.get_info(), "og-viewer adapter");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("og-viewer+burn"),
                required_features: adapter
                    .features()
                    .difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                trace: wgpu::Trace::Off,
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            })
            .await
            .context("requesting wgpu device")?;

        let burn_device =
            og_train::burn_init_device(adapter.clone(), device.clone(), queue.clone());

        let overlay = OverlayPipeline::new(&device, TARGET_FORMAT);
        let splat_blit = SplatBlitPipeline::new(&device, TARGET_FORMAT);

        let adapter_name = adapter.get_info().name;
        Ok(Self {
            device,
            queue,
            burn_device,
            overlay,
            splat_blit,
            adapter_name,
        })
    }

    pub fn burn_device(&self) -> &burn_wgpu::WgpuDevice {
        &self.burn_device
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub async fn render_splats_rgba(
        &mut self,
        splats: &Splats,
        cam: &Camera,
        w: u32,
        h: u32,
    ) -> anyhow::Result<RgbaFrame> {
        let (img, _aux) = render_splats(
            splats.clone(),
            cam,
            UVec2::new(w, h),
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        let data: Vec<f32> = img
            .into_data_async()
            .await
            .map_err(|e| anyhow::anyhow!("fetching render from GPU: {e:?}"))?
            .into_vec()
            .map_err(|e| anyhow::anyhow!("converting render to f32: {e:?}"))?;
        anyhow::ensure!(
            data.len() == (w as usize) * (h as usize) * 4,
            "unexpected render size: {} for {w}x{h}x4",
            data.len()
        );
        let rgba = data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok(RgbaFrame {
            width: w,
            height: h,
            rgba,
        })
    }

    pub async fn render_overlay_rgba(
        &mut self,
        points: &[PointVertex],
        frusta: &[FrustumLines],
        cam: &Camera,
        w: u32,
        h: u32,
    ) -> anyhow::Result<RgbaFrame> {
        self.render_scene(
            SceneInput {
                splats: None,
                points,
                frusta,
                lines: &[],
                show_overlay: true,
                grade: Grade::default(),
                effects: &[],
                splat_context: SplatContext::default(),
            },
            cam,
            w,
            h,
        )
        .await
    }

    pub async fn render_scene(
        &mut self,
        scene: SceneInput<'_>,
        cam: &Camera,
        w: u32,
        h: u32,
    ) -> anyhow::Result<RgbaFrame> {
        anyhow::ensure!(w > 0 && h > 0, "render size {w}x{h} must be non-zero");

        let bent = scene
            .splats
            .map(|s| apply_splat_effects(s, scene.effects, scene.splat_context));

        let splat_img = match bent.as_ref() {
            Some(splats) => Some(
                render_splats(
                    splats.clone(),
                    cam,
                    UVec2::new(w, h),
                    Vec3::ZERO,
                    None,
                    TextureMode::Float,
                )
                .await
                .0,
            ),
            None => None,
        };
        let grade = scene.grade.uniform();
        let fx = ImageFx::from_active(scene.effects).uniform();

        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("og-viewer target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());

        let blit_bind_group = match &splat_img {
            Some(img) => {
                let prim = resolve_to_cube_float(img.clone());
                let handle = prim
                    .client
                    .get_resource(prim.handle.clone())
                    .map_err(|e| anyhow::anyhow!("fetching splat render buffer: {e:?}"))?;
                Some(self.splat_blit.bind(
                    &self.device,
                    &self.queue,
                    &handle.resource().buffer,
                    w,
                    h,
                    grade,
                    fx,
                ))
            }
            None => None,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("og-viewer composite"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("og-viewer composite pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(grade.background[0]),
                            g: f64::from(grade.background[1]),
                            b: f64::from(grade.background[2]),
                            a: f64::from(grade.background[3]),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            if let Some(bind_group) = &blit_bind_group {
                self.splat_blit.draw(&mut pass, bind_group);
            }
            if scene.show_overlay {
                self.overlay.draw(
                    &self.device,
                    &self.queue,
                    &mut pass,
                    crate::overlay::OverlayScene {
                        points: scene.points,
                        frusta: scene.frusta,
                        lines: scene.lines,
                        view_proj: view_proj(cam),
                        viewport: (w, h),
                    },
                );
            }
        }

        let padded_bpr = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("og-viewer readback"),
            size: u64::from(padded_bpr) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let deadline = std::time::Instant::now() + READBACK_TIMEOUT;
        loop {
            self.device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| anyhow::anyhow!("polling device for readback: {e:?}"))?;
            match rx.try_recv() {
                Ok(res) => {
                    res.context("mapping readback buffer")?;
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    anyhow::bail!("readback callback dropped");
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    anyhow::ensure!(
                        std::time::Instant::now() < deadline,
                        "readback timed out after {READBACK_TIMEOUT:?}"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
            }
        }

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| anyhow::anyhow!("reading mapped readback range: {e:?}"))?;
        let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for row in 0..h as usize {
            let start = row * padded_bpr as usize;
            rgba.extend_from_slice(&mapped[start..start + (w as usize) * 4]);
        }
        drop(mapped);
        staging.unmap();

        Ok(RgbaFrame {
            width: w,
            height: h,
            rgba,
        })
    }
}

fn view_proj(cam: &Camera) -> Mat4 {
    const NEAR: f32 = 0.01;
    const FAR: f32 = 10_000.0;
    let aspect = ((cam.fov_x / 2.0).tan() / (cam.fov_y / 2.0).tan()) as f32;
    let proj = Mat4::perspective_lh(cam.fov_y as f32, aspect, NEAR, FAR);
    let flip_y = Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));
    proj * flip_y * Mat4::from(cam.world_to_local())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlitUniforms {
    img_width: u32,
    img_height: u32,
    pad: [u32; 2],
    grade: GradeUniform,
    fx: ImageFxUniform,
}

struct SplatBlitPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
}

impl SplatBlitPipeline {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("og-viewer splat blit shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("splat_blit.wgsl").into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("og-viewer splat blit uniforms"),
            size: std::mem::size_of::<BlitUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("og-viewer splat blit bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("og-viewer splat blit layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("og-viewer splat blit pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bind_group_layout,
            uniform,
        }
    }

    fn bind(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image_buffer: &wgpu::Buffer,
        w: u32,
        h: u32,
        grade: GradeUniform,
        fx: ImageFxUniform,
    ) -> wgpu::BindGroup {
        let uniforms = BlitUniforms {
            img_width: w,
            img_height: h,
            pad: [0; 2],
            grade,
            fx,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniforms));
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("og-viewer splat blit bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: image_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, bind_group: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
