use crate::chunk::{ChunkColumn, ChunkSection};
use crate::client::ClientCommand;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

pub enum WorldEvent {
    Chunk(ChunkColumn),
    Spawn {
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        pitch: f32,
    },
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub shade: f32,
}

impl Vertex {
    const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x2,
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

// Tile indices in our 16x16 texture atlas (each tile is 16x16 pixels).
const TILE_STONE: u8 = 0;
const TILE_GRASS_TOP: u8 = 1;
const TILE_GRASS_SIDE: u8 = 2;
const TILE_DIRT: u8 = 3;
const TILE_COBBLE: u8 = 4;
const TILE_PLANKS: u8 = 5;
const TILE_BEDROCK: u8 = 6;
const TILE_WATER: u8 = 7;
const TILE_LAVA: u8 = 8;
const TILE_SAND: u8 = 9;
const TILE_GRAVEL: u8 = 10;
const TILE_LOG_SIDE: u8 = 11;
const TILE_LEAVES: u8 = 12;
const TILE_GLASS: u8 = 13;
const TILE_OBSIDIAN: u8 = 14;
const TILE_SNOW: u8 = 15;
const TILE_BRICKS: u8 = 16;
const TILE_DEFAULT: u8 = 17;

fn block_tile(block_id: u16, face_dir: u8) -> u8 {
    // face_dir: 0=+Y, 1=-Y, 2=+X, 3=-X, 4=+Z, 5=-Z
    match block_id {
        1 => TILE_STONE,
        2 => match face_dir {
            0 => TILE_GRASS_TOP,
            1 => TILE_DIRT,
            _ => TILE_GRASS_SIDE,
        },
        3 => TILE_DIRT,
        4 | 98 => TILE_COBBLE,
        5 => TILE_PLANKS,
        7 => TILE_BEDROCK,
        8 | 9 => TILE_WATER,
        10 | 11 => TILE_LAVA,
        12 | 24 | 179 => TILE_SAND,
        13 => TILE_GRAVEL,
        17 | 162 => TILE_LOG_SIDE,
        18 | 161 => TILE_LEAVES,
        20 | 95 | 102 | 160 => TILE_GLASS,
        45 => TILE_BRICKS,
        49 => TILE_OBSIDIAN,
        78 | 80 => TILE_SNOW,
        _ => TILE_DEFAULT,
    }
}

fn tile_uvs(tile: u8) -> ([f32; 2], [f32; 2]) {
    let tx = (tile % 16) as f32 / 16.0;
    let ty = (tile / 16) as f32 / 16.0;
    let step = 1.0 / 16.0;
    let pad = 0.0005;
    ([tx + pad, ty + pad], [tx + step - pad, ty + step - pad])
}

/// Generates a crisp 256x256 RGBA pixel-art texture atlas (16x16 tiles of 16x16 pixels).
fn build_texture_atlas() -> Vec<u8> {
    let mut data = vec![255u8; 256 * 256 * 4];

    let hash = |x: usize, y: usize, seed: u32| -> u32 {
        let mut h = (x as u32)
            .wrapping_mul(374761393)
            .wrapping_add((y as u32).wrapping_mul(668265263))
            .wrapping_add(seed.wrapping_mul(1442695041));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        h ^ (h >> 16)
    };

    let mut set_px = |tile: u8, px: usize, py: usize, r: u8, g: u8, b: u8| {
        let tx = (tile % 16) as usize * 16 + px;
        let ty = (tile / 16) as usize * 16 + py;
        let idx = (ty * 256 + tx) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
    };

    for py in 0..16 {
        for px in 0..16 {
            let n = (hash(px, py, 1) & 31) as i16 - 16;

            // Stone
            let s = (128 + n).clamp(90, 160) as u8;
            set_px(TILE_STONE, px, py, s, s, s);

            // Grass top
            let g = (145 + n).clamp(95, 185) as u8;
            set_px(TILE_GRASS_TOP, px, py, (g as f32 * 0.52) as u8, g, (g as f32 * 0.36) as u8);

            // Dirt
            let d = (115 + n).clamp(80, 150) as u8;
            set_px(TILE_DIRT, px, py, d, (d as f32 * 0.72) as u8, (d as f32 * 0.50) as u8);

            // Grass side
            let grass_line = 3 + (hash(px, 0, 2) % 3) as usize;
            if py < grass_line {
                set_px(TILE_GRASS_SIDE, px, py, (g as f32 * 0.52) as u8, g, (g as f32 * 0.36) as u8);
            } else {
                set_px(TILE_GRASS_SIDE, px, py, d, (d as f32 * 0.72) as u8, (d as f32 * 0.50) as u8);
            }

            // Cobble
            let border = px % 5 == 0 || py % 4 == 0;
            let c = if border { 85 } else { (125 + n).clamp(95, 160) as u8 };
            set_px(TILE_COBBLE, px, py, c, c, c);

            // Planks
            let plank_seam = py % 4 == 0 || (px == 0 && (py / 4) % 2 == 0) || (px == 8 && (py / 4) % 2 == 1);
            let p = if plank_seam { 115 } else { (165 + n / 2).clamp(130, 195) as u8 };
            set_px(TILE_PLANKS, px, py, p, (p as f32 * 0.78) as u8, (p as f32 * 0.48) as u8);

            // Bedrock
            let bd = if (hash(px, py, 3) & 3) == 0 { 35 } else { (65 + n).clamp(40, 95) as u8 };
            set_px(TILE_BEDROCK, px, py, bd, bd, bd);

            // Water
            let w = (190 + n).clamp(150, 230) as u8;
            set_px(TILE_WATER, px, py, 45, 105, w);

            // Lava
            let lv = (220 + n).clamp(180, 255) as u8;
            set_px(TILE_LAVA, px, py, lv, (lv as f32 * 0.45) as u8, 20);

            // Sand
            let sn = (218 + n / 2).clamp(195, 240) as u8;
            set_px(TILE_SAND, px, py, sn, (sn as f32 * 0.94) as u8, (sn as f32 * 0.68) as u8);

            // Gravel
            let gv = (130 + n * 2).clamp(75, 180) as u8;
            set_px(TILE_GRAVEL, px, py, gv, gv, gv);

            // Log side
            let bark = if px % 3 == 0 { 82 } else { (104 + n / 2).clamp(80, 125) as u8 };
            set_px(TILE_LOG_SIDE, px, py, bark, (bark as f32 * 0.74) as u8, (bark as f32 * 0.48) as u8);

            // Leaves
            let lf = if (hash(px, py, 5) & 3) == 0 { 52 } else { (108 + n).clamp(70, 145) as u8 };
            set_px(TILE_LEAVES, px, py, (lf as f32 * 0.42) as u8, lf, (lf as f32 * 0.35) as u8);

            // Glass
            let frame = px == 0 || px == 15 || py == 0 || py == 15 || (px + py == 15 && px > 2 && px < 6);
            if frame {
                set_px(TILE_GLASS, px, py, 210, 235, 245);
            } else {
                set_px(TILE_GLASS, px, py, 165, 205, 225);
            }

            // Obsidian
            let ob = (36 + n / 2).clamp(18, 60) as u8;
            set_px(TILE_OBSIDIAN, px, py, ob, (ob as f32 * 0.65) as u8, ob.saturating_add(20));

            // Snow
            let sw = (240 + n / 3).clamp(225, 255) as u8;
            set_px(TILE_SNOW, px, py, sw, sw, 255);

            // Bricks
            let mortar = py % 4 == 0 || ((px + (py / 4) * 4) % 8 == 0);
            if mortar {
                set_px(TILE_BRICKS, px, py, 185, 180, 175);
            } else {
                let br = (155 + n / 2).clamp(120, 185) as u8;
                set_px(TILE_BRICKS, px, py, br, (br as f32 * 0.48) as u8, (br as f32 * 0.40) as u8);
            }

            // Default
            let df = (170 + n).clamp(135, 205) as u8;
            set_px(TILE_DEFAULT, px, py, df, df, (df as f32 * 0.95) as u8);
        }
    }

    data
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
                    let x = lx as i32;
                    let y = base_y + ly as i32;
                    let z = lz as i32;

                    let fx = base_x + lx as f32;
                    let fy = y as f32;
                    let fz = base_z + lz as f32;

                    // +Y (top)
                    if get_block_at(x, y + 1, z) == 0 {
                        let (uv0, uv1) = tile_uvs(block_tile(id, 0));
                        push_quad(
                            &mut verts,
                            [fx, fy + 1.0, fz],
                            [fx, fy + 1.0, fz + 1.0],
                            [fx + 1.0, fy + 1.0, fz + 1.0],
                            [fx + 1.0, fy + 1.0, fz],
                            uv0,
                            uv1,
                            1.0,
                        );
                    }
                    // -Y (bottom)
                    if get_block_at(x, y - 1, z) == 0 {
                        let (uv0, uv1) = tile_uvs(block_tile(id, 1));
                        push_quad(
                            &mut verts,
                            [fx, fy, fz + 1.0],
                            [fx, fy, fz],
                            [fx + 1.0, fy, fz],
                            [fx + 1.0, fy, fz + 1.0],
                            uv0,
                            uv1,
                            0.55,
                        );
                    }
                    // +X
                    if get_block_at(x + 1, y, z) == 0 {
                        let (uv0, uv1) = tile_uvs(block_tile(id, 2));
                        push_quad(
                            &mut verts,
                            [fx + 1.0, fy, fz + 1.0],
                            [fx + 1.0, fy, fz],
                            [fx + 1.0, fy + 1.0, fz],
                            [fx + 1.0, fy + 1.0, fz + 1.0],
                            uv0,
                            uv1,
                            0.8,
                        );
                    }
                    // -X
                    if get_block_at(x - 1, y, z) == 0 {
                        let (uv0, uv1) = tile_uvs(block_tile(id, 3));
                        push_quad(
                            &mut verts,
                            [fx, fy, fz],
                            [fx, fy, fz + 1.0],
                            [fx, fy + 1.0, fz + 1.0],
                            [fx, fy + 1.0, fz],
                            uv0,
                            uv1,
                            0.8,
                        );
                    }
                    // +Z
                    if get_block_at(x, y, z + 1) == 0 {
                        let (uv0, uv1) = tile_uvs(block_tile(id, 4));
                        push_quad(
                            &mut verts,
                            [fx, fy, fz + 1.0],
                            [fx + 1.0, fy, fz + 1.0],
                            [fx + 1.0, fy + 1.0, fz + 1.0],
                            [fx, fy + 1.0, fz + 1.0],
                            uv0,
                            uv1,
                            0.9,
                        );
                    }
                    // -Z
                    if get_block_at(x, y, z - 1) == 0 {
                        let (uv0, uv1) = tile_uvs(block_tile(id, 5));
                        push_quad(
                            &mut verts,
                            [fx + 1.0, fy, fz],
                            [fx, fy, fz],
                            [fx, fy + 1.0, fz],
                            [fx + 1.0, fy + 1.0, fz],
                            uv0,
                            uv1,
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
#[allow(clippy::too_many_arguments)]
fn push_quad(
    verts: &mut Vec<Vertex>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    shade: f32,
) {
    verts.push(Vertex { pos: a, uv: [uv0[0], uv1[1]], shade });
    verts.push(Vertex { pos: b, uv: [uv1[0], uv1[1]], shade });
    verts.push(Vertex { pos: c, uv: [uv1[0], uv0[1]], shade });
    verts.push(Vertex { pos: a, uv: [uv0[0], uv1[1]], shade });
    verts.push(Vertex { pos: c, uv: [uv1[0], uv0[1]], shade });
    verts.push(Vertex { pos: d, uv: [uv0[0], uv0[1]], shade });
}

const SHADER_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0)
var<uniform> camera: Camera;
@group(0) @binding(1)
var atlas_tex: texture_2d<f32>;
@group(0) @binding(2)
var atlas_samp: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) shade: f32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) shade: f32,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = camera.view_proj * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    out.shade = in.shade;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas_tex, atlas_samp, in.uv);
    return vec4<f32>(tex.rgb * in.shade, 1.0);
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
    meshes: HashMap<(i32, i32), ChunkMeshGpu>,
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

        let atlas_bytes = build_texture_atlas();
        let atlas_size = wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        };
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: atlas_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(256),
            },
            atlas_size,
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&atlas_samp),
                },
            ],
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
            meshes: HashMap::new(),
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
            self.meshes.remove(&(col.chunk_x, col.chunk_z));
            return;
        }
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk_mesh"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        self.meshes.insert(
            (col.chunk_x, col.chunk_z),
            ChunkMeshGpu {
                buffer,
                num_vertices: verts.len() as u32,
            },
        );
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
            for mesh in self.meshes.values() {
                pass.set_vertex_buffer(0, mesh.buffer.slice(..));
                pass.draw(0..mesh.num_vertices, 0..1);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
    }
}

struct WorldMap {
    chunks: HashMap<(i32, i32), ChunkColumn>,
}

impl WorldMap {
    fn new() -> Self {
        Self {
            chunks: HashMap::new(),
        }
    }

    fn get_block(&self, wx: i32, wy: i32, wz: i32) -> u16 {
        if !(0..256).contains(&wy) {
            return 0;
        }
        let cx = wx.div_euclid(16);
        let cz = wz.div_euclid(16);
        let lx = wx.rem_euclid(16) as usize;
        let lz = wz.rem_euclid(16) as usize;
        let sec_idx = (wy as usize) / 16;
        let ly = (wy as usize) % 16;
        let Some(col) = self.chunks.get(&(cx, cz)) else {
            return 0;
        };
        match &col.sections[sec_idx] {
            Some(sec) => ChunkSection::block_id(sec.get_block(lx, ly, lz)),
            None => 0,
        }
    }

    fn is_solid(&self, wx: i32, wy: i32, wz: i32) -> bool {
        let id = self.get_block(wx, wy, wz);
        id != 0 && id != 8 && id != 9 && id != 10 && id != 11
    }

    fn aabb_collides(&self, pos: Vec3) -> bool {
        let hw = 0.3;
        let min_x = (pos.x - hw).floor() as i32;
        let max_x = (pos.x + hw).floor() as i32;
        let min_y = pos.y.floor() as i32;
        let max_y = (pos.y + 1.8).floor() as i32;
        let min_z = (pos.z - hw).floor() as i32;
        let max_z = (pos.z + hw).floor() as i32;

        for y in min_y..=max_y {
            for z in min_z..=max_z {
                for x in min_x..=max_x {
                    if self.is_solid(x, y, z) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

struct App {
    rx: Receiver<WorldEvent>,
    cmd_tx: Sender<ClientCommand>,
    world: WorldMap,
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,
    keys: HashSet<KeyCode>,
    /// Feet position of the player.
    pos: Vec3,
    vel: Vec3,
    on_ground: bool,
    spawned: bool,
    yaw: f32,
    pitch: f32,
    last_frame: Instant,
    last_net_sync: Instant,
    cursor_locked: bool,
}

impl App {
    fn new(rx: Receiver<WorldEvent>, cmd_tx: Sender<ClientCommand>) -> Self {
        let now = Instant::now();
        Self {
            rx,
            cmd_tx,
            world: WorldMap::new(),
            window: None,
            gpu: None,
            keys: HashSet::new(),
            pos: Vec3::new(0.0, 80.0, 0.0),
            vel: Vec3::ZERO,
            on_ground: false,
            spawned: false,
            yaw: 0.0,
            pitch: 0.0,
            last_frame: now,
            last_net_sync: now,
            cursor_locked: false,
        }
    }

    fn step_physics(&mut self, dt: f32) {
        if !self.spawned {
            return;
        }
        let horiz_forward = Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin()).normalize();
        let right = Vec3::new(-horiz_forward.z, 0.0, horiz_forward.x);

        let mut wish = Vec3::ZERO;
        if self.keys.contains(&KeyCode::KeyW) {
            wish += horiz_forward;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            wish -= horiz_forward;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            wish += right;
        }
        if self.keys.contains(&KeyCode::KeyA) {
            wish -= right;
        }
        if wish.length_squared() > 0.0 {
            wish = wish.normalize();
        }

        let speed = if self.keys.contains(&KeyCode::ControlLeft) {
            5.612
        } else {
            4.317
        };
        self.vel.x = wish.x * speed;
        self.vel.z = wish.z * speed;

        if self.on_ground && self.keys.contains(&KeyCode::Space) {
            self.vel.y = 8.5;
            self.on_ground = false;
        }

        // Gravity
        self.vel.y = (self.vel.y - 32.0 * dt).max(-78.4);

        // Move X
        let next_x = Vec3::new(self.pos.x + self.vel.x * dt, self.pos.y, self.pos.z);
        if !self.world.aabb_collides(next_x) {
            self.pos.x = next_x.x;
        } else {
            self.vel.x = 0.0;
        }

        // Move Z
        let next_z = Vec3::new(self.pos.x, self.pos.y, self.pos.z + self.vel.z * dt);
        if !self.world.aabb_collides(next_z) {
            self.pos.z = next_z.z;
        } else {
            self.vel.z = 0.0;
        }

        // Move Y
        let next_y = Vec3::new(self.pos.x, self.pos.y + self.vel.y * dt, self.pos.z);
        if !self.world.aabb_collides(next_y) {
            self.pos.y = next_y.y;
            self.on_ground = false;
        } else {
            if self.vel.y < 0.0 {
                self.on_ground = true;
            }
            self.vel.y = 0.0;
        }
    }

    fn look_dir(&self) -> Vec3 {
        Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
        .normalize()
    }

    fn raycast_and_break(&self) {
        let eye = self.pos + Vec3::new(0.0, 1.62, 0.0);
        let dir = self.look_dir();
        let mut prev_block = (eye.x.floor() as i32, eye.y.floor() as i32, eye.z.floor() as i32);
        for step in 1..=50 {
            let p = eye + dir * (step as f32 * 0.1);
            let bx = p.x.floor() as i32;
            let by = p.y.floor() as i32;
            let bz = p.z.floor() as i32;
            if self.world.is_solid(bx, by, bz) {
                let face = if prev_block.1 > by {
                    1
                } else if prev_block.1 < by {
                    0
                } else if prev_block.2 < bz {
                    2
                } else if prev_block.2 > bz {
                    3
                } else if prev_block.0 < bx {
                    4
                } else {
                    5
                };
                let _ = self.cmd_tx.send(ClientCommand::BreakBlock {
                    x: bx,
                    y: by,
                    z: bz,
                    face,
                });
                break;
            }
            prev_block = (bx, by, bz);
        }
    }

    fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.pos + Vec3::new(0.0, 1.62, 0.0);
        let view = Mat4::look_to_rh(eye, self.look_dir(), Vec3::Y);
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
            .with_title("mc-1-12-2-rs (WASD + Space, Click to look/break, Esc to release)");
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
                button: MouseButton::Left,
                ..
            } => {
                if !self.cursor_locked {
                    if let Some(w) = &self.window {
                        let _ = w
                            .set_cursor_grab(CursorGrabMode::Confined)
                            .or_else(|_| w.set_cursor_grab(CursorGrabMode::Locked));
                        w.set_cursor_visible(false);
                        self.cursor_locked = true;
                    }
                } else {
                    self.raycast_and_break();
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
                            self.world.chunks.insert((col.chunk_x, col.chunk_z), col);
                        }
                        WorldEvent::Spawn { x, y, z, yaw, pitch } => {
                            self.pos = Vec3::new(x, y, z);
                            self.vel = Vec3::ZERO;
                            self.spawned = true;
                            self.yaw = (yaw + 90.0).to_radians();
                            self.pitch = (-pitch).to_radians().clamp(-1.5, 1.5);
                        }
                    }
                }

                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.05);
                self.last_frame = now;
                self.step_physics(dt);

                if self.spawned && now.duration_since(self.last_net_sync).as_millis() >= 50 {
                    self.last_net_sync = now;
                    let mc_yaw = self.yaw.to_degrees() - 90.0;
                    let mc_pitch = -self.pitch.to_degrees();
                    let _ = self.cmd_tx.send(ClientCommand::Move {
                        x: self.pos.x as f64,
                        y: self.pos.y as f64,
                        z: self.pos.z as f64,
                        yaw: mc_yaw,
                        pitch: mc_pitch,
                        on_ground: self.on_ground,
                    });
                }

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

pub fn run_window(rx: Receiver<WorldEvent>, cmd_tx: Sender<ClientCommand>) {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(rx, cmd_tx);
    let _ = event_loop.run_app(&mut app);
}
