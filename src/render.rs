use crate::chunk::{ChunkColumn, ChunkSection};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

pub enum WorldEvent {
    Chunk(ChunkColumn),
    Spawn { x: f32, y: f32, z: f32, yaw: f32, pitch: f32 },
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub color: [f32; 3],
    pub shade: f32,
}

impl Vertex {
    const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32,
    ];

    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

fn block_color(block_id: u16) -> [f32; 3] {
    match block_id {
        1 => [0.50, 0.50, 0.52],  // stone
        2 => [0.32, 0.65, 0.24],  // grass
        3 => [0.52, 0.36, 0.23],  // dirt
        4 => [0.45, 0.45, 0.45],  // cobblestone
        5 => [0.64, 0.50, 0.31],  // planks
        7 => [0.20, 0.20, 0.22],  // bedrock
        8 | 9 => [0.18, 0.42, 0.85], // water
        10 | 11 => [0.95, 0.38, 0.10], // lava
        12 => [0.86, 0.81, 0.60], // sand
        13 => [0.55, 0.52, 0.50], // gravel
        17 | 162 => [0.42, 0.30, 0.18], // log
        18 | 161 => [0.20, 0.52, 0.18], // leaves
        20 | 95 | 102 | 160 => [0.75, 0.90, 0.95], // glass
        24 | 179 => [0.82, 0.77, 0.56], // sandstone
        35 => [0.88, 0.88, 0.88], // wool
        45 => [0.62, 0.30, 0.25], // bricks
        49 => [0.12, 0.08, 0.18], // obsidian
        78 | 80 => [0.94, 0.97, 1.00], // snow
        79 | 174 => [0.58, 0.78, 0.98], // ice
        87 => [0.48, 0.20, 0.20], // netherrack
        89 => [0.95, 0.85, 0.45], // glowstone
        98 => [0.48, 0.48, 0.50], // stone bricks
        155 => [0.92, 0.90, 0.86], // quartz
        _ => [0.68, 0.65, 0.72],  // default
    }
}

pub fn mesh_chunk(col: &ChunkColumn) -> Vec<Vertex> {
    let mut verts = Vec::new();
    let base_x = (col.chunk_x * 16) as f32;
    let base_z = (col.chunk_z * 16) as f32;

    let get_block_at = |x: i32, y: i32, z: i32| -> u16 {
        if !(0..256).contains(&y) || !(0..16).contains(&x) || !(0..16).contains(&z) {
            return 0;
        }
        let sec_idx = (y as usize) / 16;
        let ly = (y as usize) % 16;
        match &col.sections[sec_idx] {
            Some(sec) => sec.get_block(x as usize, ly, z as usize),
            None => 0,
        }
    };

    for (sec_idx, sec_opt) in col.sections.iter().enumerate() {
        let Some(sec) = sec_opt else { continue };
        let base_y = (sec_idx * 16) as i32;

        for ly in 0..16 {
            for lz in 0..16 {
                for lx in 0..16 {
                    let state = sec.get_block(lx, ly, lz);
                    if state == 0 {
                        continue;
                    }
                    let id = ChunkSection::block_id(state);
                    let color = block_color(id);
                    let x = lx as i32;
                    let y = base_y + ly as i32;
                    let z = lz as i32;

                    let fx = base_x + lx as f32;
                    let fy = y as f32;
                    let fz = base_z + lz as f32;

                    // +Y (top)
                    if get_block_at(x, y + 1, z) == 0 {
                        push_quad(
                            &mut verts,
                            [fx, fy + 1.0, fz],
                            [fx, fy + 1.0, fz + 1.0],
                            [fx + 1.0, fy + 1.0, fz + 1.0],
                            [fx + 1.0, fy + 1.0, fz],
                            color,
                            1.0,
                        );
                    }
                    // -Y (bottom)
                    if get_block_at(x, y - 1, z) == 0 {
                        push_quad(
                            &mut verts,
                            [fx, fy, fz + 1.0],
                            [fx, fy, fz],
                            [fx + 1.0, fy, fz],
                            [fx + 1.0, fy, fz + 1.0],
                            color,
                            0.55,
                        );
                    }
                    // +X
                    if get_block_at(x + 1, y, z) == 0 {
                        push_quad(
                            &mut verts,
                            [fx + 1.0, fy, fz + 1.0],
                            [fx + 1.0, fy, fz],
                            [fx + 1.0, fy + 1.0, fz],
                            [fx + 1.0, fy + 1.0, fz + 1.0],
                            color,
                            0.8,
                        );
                    }
                    // -X
                    if get_block_at(x - 1, y, z) == 0 {
                        push_quad(
                            &mut verts,
                            [fx, fy, fz],
                            [fx, fy, fz + 1.0],
                            [fx, fy + 1.0, fz + 1.0],
                            [fx, fy + 1.0, fz],
                            color,
                            0.8,
                        );
                    }
                    // +Z
                    if get_block_at(x, y, z + 1) == 0 {
                        push_quad(
                            &mut verts,
                            [fx, fy, fz + 1.0],
                            [fx + 1.0, fy, fz + 1.0],
                            [fx + 1.0, fy + 1.0, fz + 1.0],
                            [fx, fy + 1.0, fz + 1.0],
                            color,
                            0.9,
                        );
                    }
                    // -Z
                    if get_block_at(x, y, z - 1) == 0 {
                        push_quad(
                            &mut verts,
                            [fx + 1.0, fy, fz],
                            [fx, fy, fz],
                            [fx, fy + 1.0, fz],
                            [fx + 1.0, fy + 1.0, fz],
                            color,
                            0.7,
                        );
                    }
                }
            }
        }
    }

    verts
}

#[inline]
fn push_quad(
    verts: &mut Vec<Vertex>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    color: [f32; 3],
    shade: f32,
) {
    verts.push(Vertex { pos: a, color, shade });
    verts.push(Vertex { pos: b, color, shade });
    verts.push(Vertex { pos: c, color, shade });
    verts.push(Vertex { pos: a, color, shade });
    verts.push(Vertex { pos: c, color, shade });
    verts.push(Vertex { pos: d, color, shade });
}

const SHADER_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0)
var<uniform> camera: Camera;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) shade: f32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = camera.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color * in.shade;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"#;

struct ChunkMeshGpu {
    buffer: wgpu::Buffer,
    num_vertices: u32,
}

struct GpuState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    depth_view: wgpu::TextureView,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    meshes: Vec<ChunkMeshGpu>,
}

impl GpuState {
    fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("No compatible GPU adapter found");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor::default(),
            None,
        ))
        .expect("Failed to create GPU device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = Self::create_depth_view(&device, config.width, config.height);

        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera"),
            contents: bytemuck::bytes_of(&CameraUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("world_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            depth_view,
            camera_buffer,
            camera_bind_group,
            meshes: Vec::new(),
        }
    }

    fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = Self::create_depth_view(&self.device, width, height);
    }

    fn upload_chunk(&mut self, col: &ChunkColumn) {
        let verts = mesh_chunk(col);
        if verts.is_empty() {
            return;
        }
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk_mesh"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        self.meshes.push(ChunkMeshGpu {
            buffer,
            num_vertices: verts.len() as u32,
        });
    }

    fn render(&mut self, view_proj: Mat4) {
        self.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&CameraUniform {
                view_proj: view_proj.to_cols_array_2d(),
            }),
        );

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(_) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render_encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.48,
                            g: 0.69,
                            b: 0.98,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            for mesh in &self.meshes {
                pass.set_vertex_buffer(0, mesh.buffer.slice(..));
                pass.draw(0..mesh.num_vertices, 0..1);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
    }
}

struct App {
    rx: Receiver<WorldEvent>,
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,
    keys: HashSet<KeyCode>,
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    last_frame: Instant,
    cursor_locked: bool,
}

impl App {
    fn new(rx: Receiver<WorldEvent>) -> Self {
        Self {
            rx,
            window: None,
            gpu: None,
            keys: HashSet::new(),
            pos: Vec3::new(0.0, 80.0, 0.0),
            yaw: 0.0,
            pitch: 0.0,
            last_frame: Instant::now(),
            cursor_locked: false,
        }
    }

    fn update_camera(&mut self, dt: f32) {
        let forward = Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
        .normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let speed = 20.0 * dt;

        if self.keys.contains(&KeyCode::KeyW) {
            self.pos += forward * speed;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            self.pos -= forward * speed;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            self.pos += right * speed;
        }
        if self.keys.contains(&KeyCode::KeyA) {
            self.pos -= right * speed;
        }
        if self.keys.contains(&KeyCode::Space) {
            self.pos.y += speed;
        }
        if self.keys.contains(&KeyCode::ShiftLeft) {
            self.pos.y -= speed;
        }
    }

    fn view_proj(&self, aspect: f32) -> Mat4 {
        let forward = Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
        .normalize();
        let view = Mat4::look_to_rh(self.pos, forward, Vec3::Y);
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), aspect.max(0.1), 0.1, 500.0);
        proj * view
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("mc-1-12-2-rs (WASD + Space/Shift, Click to look, Esc to release)");
        let window = Arc::new(event_loop.create_window(attrs).unwrap());
        let gpu = GpuState::new(window.clone());
        self.window = Some(window);
        self.gpu = Some(gpu);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                ..
            } => {
                if let Some(w) = &self.window {
                    let _ = w
                        .set_cursor_grab(CursorGrabMode::Confined)
                        .or_else(|_| w.set_cursor_grab(CursorGrabMode::Locked));
                    w.set_cursor_visible(false);
                    self.cursor_locked = true;
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        ..
                    },
                ..
            } => match state {
                ElementState::Pressed => {
                    if code == KeyCode::Escape {
                        if let Some(w) = &self.window {
                            let _ = w.set_cursor_grab(CursorGrabMode::None);
                            w.set_cursor_visible(true);
                            self.cursor_locked = false;
                        }
                    }
                    self.keys.insert(code);
                }
                ElementState::Released => {
                    self.keys.remove(&code);
                }
            },
            WindowEvent::RedrawRequested => {
                while let Ok(ev) = self.rx.try_recv() {
                    match ev {
                        WorldEvent::Chunk(col) => {
                            if let Some(gpu) = &mut self.gpu {
                                gpu.upload_chunk(&col);
                            }
                        }
                        WorldEvent::Spawn { x, y, z, yaw, pitch } => {
                            self.pos = Vec3::new(x, y + 1.62, z);
                            self.yaw = (yaw + 90.0).to_radians();
                            self.pitch = (-pitch).to_radians().clamp(-1.5, 1.5);
                        }
                    }
                }

                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.1);
                self.last_frame = now;
                self.update_camera(dt);

                if let Some(gpu) = &self.gpu {
                    let aspect = gpu.config.width as f32 / gpu.config.height.max(1) as f32;
                    let vp = self.view_proj(aspect);
                    if let Some(gpu) = &mut self.gpu {
                        gpu.render(vp);
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if !self.cursor_locked {
            return;
        }
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            let sens = 0.0025;
            self.yaw += dx as f32 * sens;
            self.pitch = (self.pitch - dy as f32 * sens).clamp(-1.55, 1.55);
        }
    }
}

pub fn run_window(rx: Receiver<WorldEvent>) {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(rx);
    let _ = event_loop.run_app(&mut app);
}
