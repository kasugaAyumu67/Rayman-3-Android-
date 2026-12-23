//! Native Linux Vulkan NVIDIA DLSS Super Resolution & DLAA via dynamic NGX
//! (`libnvidia-ngx.so.1`) and `wgpu::hal::api::Vulkan` interop.
//!
//! Zero proprietary binaries or headers are bundled in this repository:
//! - `libnvidia-ngx.so.1` is loaded dynamically from the NVIDIA driver at runtime.
//! - `libnvidia-ngx-dlss.so*` is discovered at runtime from `REMASTER_HAVOC_DLSS_DIR`
//!   or standard local SDK/system directories.
//! - On non-Linux systems, non-NVIDIA GPUs, or whenever NGX / the DLSS runtime is
//!   absent, everything degrades silently and cleanly to native 4× MSAA + FXAA.

use egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use crate::settings::DlssMode;

/// NGX Vulkan DLSS requires `STORAGE_BINDING` on its output texture, so DLSS internal
/// linear-HDR prep & upscaled output always stay `Rgba16Float`.
const DLSS_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Halton radical-inverse sequence in base `base` (`index >= 1`).
#[inline]
pub fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Recommended Halton temporal jitter phase length for a given upscaling ratio
/// (per NVIDIA DLSS Programming Guide: `ceil(8 * (out_w / render_w)^2)`).
#[inline]
pub fn jitter_phase_count(render_w: u32, output_w: u32) -> u32 {
    if render_w == 0 || output_w == 0 {
        return 8;
    }
    let ratio = (output_w as f32 / render_w as f32).max(1.0);
    (8.0 * ratio * ratio).ceil().clamp(8.0, 32.0) as u32
}

/// Sub-pixel Halton(2, 3) jitter offset in render pixels (`[-0.5, +0.5)`).
#[inline]
pub fn halton_jitter(frame_index: u32, render_w: u32, output_w: u32) -> [f32; 2] {
    let phases = jitter_phase_count(render_w, output_w);
    let idx = (frame_index % phases) + 1;
    [halton(idx, 2) - 0.5, halton(idx, 3) - 0.5]
}

/// Applies render-pixel jitter `(jx, jy)` to an unjittered WebGPU/DirectX
/// clip-space `view_proj` matrix. Matches NGX `Jitter.Offset.X = jx, Y = jy`.
#[inline]
pub fn apply_projection_jitter(unjittered_vp: Mat4, render_size: (u32, u32), jitter_px: [f32; 2]) -> Mat4 {
    let rw = render_size.0.max(1) as f32;
    let rh = render_size.1.max(1) as f32;
    let tx = -2.0 * jitter_px[0] / rw;
    let ty = 2.0 * jitter_px[1] / rh;
    Mat4::from_translation(Vec3::new(tx, ty, 0.0)) * unjittered_vp
}

/// Recommended negative texture mip LOD bias (`log2(render_w / output_w)`) so
/// textures stay razor-sharp when DLSS renders at sub-native resolution.
#[inline]
pub fn texture_mip_bias(render_size: (u32, u32), output_size: (u32, u32)) -> f32 {
    if render_size.0 == 0 || output_size.0 == 0 || render_size.0 >= output_size.0 {
        return 0.0;
    }
    (render_size.0 as f32 / output_size.0 as f32).log2().clamp(-2.5, 0.0)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MotionUniform {
    curr_jittered_inv_vp: [[f32; 4]; 4],
    curr_unjittered_vp: [[f32; 4]; 4],
    prev_unjittered_vp: [[f32; 4]; 4],
    dims: [f32; 4],
}

struct PrepTargets {
    render_size: (u32, u32),
    output_size: (u32, u32),
    targets_gen: u64,
    linear_hdr_tex: wgpu::Texture,
    linear_hdr_view: wgpu::TextureView,
    motion_tex: wgpu::Texture,
    motion_view: wgpu::TextureView,
    output_tex: wgpu::Texture,
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
    output_view: wgpu::TextureView,
    output_initialized: bool,
    prep_group: wgpu::BindGroup,
}

/// True on Windows when an NVIDIA NGX DLSS runtime (`nvngx_dlss.dll`) is available,
/// allowing `gpu::create_instance` to prefer Vulkan on Windows NVIDIA GPUs for DLSS.
#[cfg(target_os = "windows")]
pub fn windows_ngx_available() -> bool {
    vulkan_ngx::has_ngx_runtime_hint()
}

/// Creates a `wgpu::Device` + `wgpu::Queue`, automatically enabling NVIDIA NGX's
/// required Vulkan device extensions on Linux & Windows NVIDIA GPUs when DLSS is present.
/// Falls back transparently to standard `adapter.request_device(desc)` everywhere else.
pub fn request_device_with_ngx(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), String> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        if let Some(pair) = vulkan_ngx::try_create_device_with_ngx(adapter, desc) {
            return Ok(pair);
        }
    }
    pollster::block_on(adapter.request_device(desc)).map_err(|e| format!("device: {e}"))
}

pub struct DlssPass {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    ngx: Option<vulkan_ngx::NgxRuntime>,
    prep_layout: wgpu::BindGroupLayout,
    prep_pipeline: wgpu::RenderPipeline,
    motion_u: wgpu::Buffer,
    targets: Option<PrepTargets>,
    frame_index: u32,
    prev_unjittered_vp: Option<Mat4>,
    prev_eye: Option<Vec3>,
    prev_forward: Option<Vec3>,
    force_reset: bool,
    last_mode: DlssMode,
}

impl DlssPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dlss motion prep"),
            source: wgpu::ShaderSource::Wgsl(include_str!("motion.wgsl").into()),
        });
        let prep_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dlss prep"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dlss prep"),
            bind_group_layouts: &[Some(&prep_layout)],
            immediate_size: 0,
        });
        let prep_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dlss prep"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_full"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_prep"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: DLSS_HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rg16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        let motion_u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dlss motion u"),
            size: std::mem::size_of::<MotionUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let ngx = vulkan_ngx::NgxRuntime::init(device);

        Self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            ngx,
            prep_layout,
            prep_pipeline,
            motion_u,
            targets: None,
            frame_index: 0,
            prev_unjittered_vp: None,
            prev_eye: None,
            prev_forward: None,
            force_reset: true,
            last_mode: DlssMode::Off,
        }
    }

    /// True if hardware NVIDIA NGX DLSS initialized cleanly on this GPU.
    pub fn available(&self) -> bool {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            self.ngx.as_ref().is_some_and(|n| !n.is_dead())
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            false
        }
    }

    /// Requests a temporal history reset on the next DLSS evaluation (e.g. level switch,
    /// era transition, or mode change).
    pub fn request_reset(&mut self) {
        self.force_reset = true;
        self.prev_unjittered_vp = None;
    }

    /// Optimal internal render dimensions `(w, h)` for `output_size` under `mode`.
    pub fn optimal_render_size(&self, output_size: (u32, u32), mode: DlssMode) -> (u32, u32) {
        if !mode.is_enabled() || !self.available() {
            return (output_size.0.max(1), output_size.1.max(1));
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(ngx) = self.ngx.as_ref() {
            if let Some(opt) = ngx.query_optimal_render_size(output_size, mode) {
                return opt;
            }
        }
        mode.fallback_render_size(output_size)
    }

    /// Advances the Halton jitter sequence and returns `(jitter_px, mip_bias)` for this frame.
    pub fn next_jitter(&mut self, render_size: (u32, u32), output_size: (u32, u32)) -> ([f32; 2], f32) {
        let jitter = halton_jitter(self.frame_index, render_size.0, output_size.0);
        self.frame_index = self.frame_index.wrapping_add(1);
        let bias = texture_mip_bias(render_size, output_size);
        (jitter, bias)
    }

    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        render_size: (u32, u32),
        output_size: (u32, u32),
        scene_hdr_view: &wgpu::TextureView,
        scene_depth_view: &wgpu::TextureView,
        targets_gen: u64,
    ) {
        if self.targets.as_ref().is_some_and(|t| {
            t.render_size == render_size && t.output_size == output_size && t.targets_gen == targets_gen
        }) {
            return;
        }
        let make = |label, size: (u32, u32), format, usage| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0.max(1),
                    height: size.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (linear_hdr_tex, linear_hdr_view) = make(
            "dlss linear hdr",
            render_size,
            DLSS_HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (motion_tex, motion_view) = make(
            "dlss motion vectors",
            render_size,
            wgpu::TextureFormat::Rg16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (output_tex, output_view) = make(
            "dlss output hdr",
            output_size,
            DLSS_HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let prep_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dlss prep"),
            layout: &self.prep_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.motion_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(scene_depth_view) },
            ],
        });
        self.targets = Some(PrepTargets {
            render_size,
            output_size,
            targets_gen,
            linear_hdr_tex,
            linear_hdr_view,
            motion_tex,
            motion_view,
            output_tex,
            output_view,
            output_initialized: false,
            prep_group,
        });
        self.force_reset = true;
    }

    /// Runs linear-HDR + motion-vector preparation followed by hardware NVIDIA NGX DLSS
    /// evaluation. Because `wgpu 30` forbids mixing high-level and raw HAL commands on
    /// the same `CommandEncoder`, this splits `encoder` cleanly into
    /// `[pre_cmd, dlss_raw_cmd]` pushed onto `extra_cmds` and installs a fresh post-DLSS
    /// `CommandEncoder` in `*encoder` — all submitted together in one `vkQueueSubmit`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        extra_cmds: &mut Vec<wgpu::CommandBuffer>,
        mode: DlssMode,
        render_size: (u32, u32),
        output_size: (u32, u32),
        scene_hdr_view: &wgpu::TextureView,
        scene_depth_tex: &wgpu::Texture,
        scene_depth_view: &wgpu::TextureView,
        targets_gen: u64,
        unjittered_vp: Mat4,
        jittered_vp: Mat4,
        eye: Vec3,
        jitter_px: [f32; 2],
        frame_dt_s: f32,
    ) -> Option<&wgpu::TextureView> {
        if !mode.is_enabled() || !self.available() {
            return None;
        }
        if self.last_mode != mode {
            self.last_mode = mode;
            self.force_reset = true;
        }
        self.ensure_targets(device, render_size, output_size, scene_hdr_view, scene_depth_view, targets_gen);

        // Detect camera cut / teleport (> 6u jump or > 50° sudden orientation snap) to trigger clean temporal reset.
        let forward = {
            let inv = unjittered_vp.inverse();
            let p = inv * glam::Vec4::new(0.0, 0.0, 0.5, 1.0);
            ((p.truncate() / p.w.max(1e-5)) - eye).normalize_or(Vec3::X)
        };
        let cut = match (self.prev_eye, self.prev_forward) {
            (Some(pe), Some(pf)) => (eye - pe).length_squared() > 36.0 || pf.dot(forward) < 0.64,
            _ => true,
        };
        let reset = self.force_reset || cut || self.prev_unjittered_vp.is_none();
        let prev_vp = if reset { unjittered_vp } else { self.prev_unjittered_vp.unwrap_or(unjittered_vp) };
        self.prev_unjittered_vp = Some(unjittered_vp);
        self.prev_eye = Some(eye);
        self.prev_forward = Some(forward);
        self.force_reset = false;

        let u = MotionUniform {
            curr_jittered_inv_vp: jittered_vp.inverse().to_cols_array_2d(),
            curr_unjittered_vp: unjittered_vp.to_cols_array_2d(),
            prev_unjittered_vp: prev_vp.to_cols_array_2d(),
            dims: [
                render_size.0 as f32,
                render_size.1 as f32,
                1.0 / render_size.0.max(1) as f32,
                1.0 / render_size.1.max(1) as f32,
            ],
        };
        queue.write_buffer(&self.motion_u, 0, bytemuck::bytes_of(&u));

        let t = self.targets.as_mut().unwrap();
        // Mark newly allocated `output_tex` initialized inside wgpu's TextureInitTracker BEFORE
        // raw Vulkan NGX writes into it; otherwise wgpu sees an "uninitialized" texture on the
        // first post-DLSS frame and inserts a `vkCmdClearColorImage(0)` over NGX's output.
        if !t.output_initialized {
            let _init = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dlss output init"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            t.output_initialized = true;
        }
        let t = self.targets.as_ref().unwrap();
        // 1. Convert gamma-HDR -> linear-HDR and compute exact unjittered pixel motion vectors.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dlss prep"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.linear_hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.motion_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.prep_pipeline);
            pass.set_bind_group(0, &t.prep_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 2. Synchronize wgpu's Vulkan layout tracker before handing textures to NGX.
        encoder.transition_resources(
            std::iter::empty(),
            [
                wgpu::TextureTransition {
                    texture: &t.linear_hdr_tex,
                    selector: None,
                    state: wgpu::TextureUses::RESOURCE,
                },
                wgpu::TextureTransition {
                    texture: &t.motion_tex,
                    selector: None,
                    state: wgpu::TextureUses::RESOURCE,
                },
                wgpu::TextureTransition {
                    texture: scene_depth_tex,
                    selector: None,
                    state: wgpu::TextureUses::RESOURCE,
                },
                wgpu::TextureTransition {
                    texture: &t.output_tex,
                    selector: None,
                    state: wgpu::TextureUses::STORAGE_READ_WRITE,
                },
            ]
            .into_iter(),
        );

        // 3. Split encoder cleanly: finish all pre-DLSS wgpu work, record NGX on a dedicated
        //    raw Vulkan CommandEncoder, and leave `*encoder` ready for post-processing + UI.
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let mut dlss_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dlss ngx raw"),
            });
            let ok = if let Some(ngx) = self.ngx.as_mut() {
                ngx.evaluate(
                    device,
                    &mut dlss_encoder,
                    mode,
                    render_size,
                    output_size,
                    &t.linear_hdr_tex,
                    &t.linear_hdr_view,
                    scene_depth_tex,
                    scene_depth_view,
                    &t.motion_tex,
                    &t.motion_view,
                    &t.output_tex,
                    &t.output_view,
                    jitter_px,
                    (frame_dt_s * 1000.0).clamp(0.1, 250.0),
                    reset,
                )
            } else {
                false
            };
            if ok {
                let pre_encoder = std::mem::replace(
                    encoder,
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("post-dlss frame"),
                    }),
                );
                extra_cmds.push(pre_encoder.finish());
                extra_cmds.push(dlss_encoder.finish());
                return Some(&self.targets.as_ref().unwrap().output_view);
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (extra_cmds, scene_depth_tex, jitter_px, frame_dt_s, reset);
        }
        None
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan_ngx {
    use std::collections::HashSet;
    use std::ffi::{CStr, CString, c_char, c_void};
    #[cfg(target_os = "linux")]
    use std::ffi::c_int;
    use std::mem::size_of;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    use ash::vk::{self, Handle as _};
    use egui_wgpu::wgpu;

    use crate::settings::DlssMode;

    #[cfg(target_os = "linux")]
    type WChar = i32;
    #[cfg(target_os = "windows")]
    type WChar = u16;

    /// Tracks `VkDevice` handles created by `try_create_device_with_ngx` (with NGX's
    /// required Vulkan extensions enabled) so `NgxRuntime::init` never invokes NGX on
    /// a plain fallback `VkDevice` lacking `VK_NVX_binary_import` (which would segfault).
    fn ngx_enabled_devices() -> &'static Mutex<HashSet<u64>> {
        static SET: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
        SET.get_or_init(|| Mutex::new(HashSet::new()))
    }

    #[cfg(target_os = "linux")]
    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "linux")]
    const RTLD_LOCAL: c_int = 0;

    const NGX_SDK_VERSION: u32 = 0x0000_0015;
    const NGX_FEATURE_SUPER_SAMPLING: u32 = 1;
    const NGX_IDENTIFIER_PROJECT_ID: u32 = 1;
    const NGX_ENGINE_CUSTOM: u32 = 0;
    const NGX_RESOURCE_IMAGE_VIEW: u32 = 0;
    const NGX_SUCCESS: i32 = 1;

    const NGX_DLSS_IS_HDR: i32 = 1 << 0;
    const NGX_DLSS_MV_LOW_RES: i32 = 1 << 1;
    const NGX_DLSS_DEPTH_INVERTED: i32 = 1 << 3;
    const NGX_DLSS_AUTO_EXPOSURE: i32 = 1 << 6;

    const PROJECT_ID: &CStr = c"4f81a2c0-7e39-4d5b-b91e-8c62f4a3d109";
    const ENGINE_VERSION: &CStr = c"1.0";

    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[cfg(target_os = "windows")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    // ---- Native Vulkan C ABI for `libnvidia-ngx.so.1` (Linux) & `_nvngx.dll` (Windows) ----

    #[repr(C)]
    struct NvsdkNgxPathListInfo {
        path: *const *const WChar,
        length: u32,
    }
    const _: () = assert!(size_of::<NvsdkNgxPathListInfo>() == 16);

    #[repr(C)]
    struct NvsdkNgxLoggingInfo {
        logging_callback: *const c_void,
        minimum_logging_level: u32,
        disable_other_logging_sinks: bool,
    }
    const _: () = assert!(size_of::<NvsdkNgxLoggingInfo>() == 16);

    #[repr(C)]
    struct NvsdkNgxFeatureCommonInfo {
        path_list_info: NvsdkNgxPathListInfo,
        internal_data: *mut c_void,
        logging_info: NvsdkNgxLoggingInfo,
    }
    const _: () = assert!(size_of::<NvsdkNgxFeatureCommonInfo>() == 40);

    #[repr(C)]
    struct NvsdkNgxProjectIdDescription {
        project_id: *const c_char,
        engine_type: u32,
        engine_version: *const c_char,
    }
    const _: () = assert!(size_of::<NvsdkNgxProjectIdDescription>() == 24);

    #[repr(C)]
    struct NvsdkNgxApplicationIdentifier {
        identifier_type: u32,
        project_desc: NvsdkNgxProjectIdDescription,
    }
    const _: () = assert!(size_of::<NvsdkNgxApplicationIdentifier>() == 32);

    #[repr(C)]
    struct NvsdkNgxFeatureDiscoveryInfo {
        sdk_version: u32,
        feature_id: u32,
        identifier: NvsdkNgxApplicationIdentifier,
        application_data_path: *const WChar,
        feature_info: *const NvsdkNgxFeatureCommonInfo,
    }
    const _: () = assert!(size_of::<NvsdkNgxFeatureDiscoveryInfo>() == 56);

    #[repr(C)]
    struct NvsdkNgxFeatureRequirement {
        feature_supported: i32,
        min_hw_architecture: u32,
        min_os_version: [c_char; 255],
    }
    const _: () = assert!(size_of::<NvsdkNgxFeatureRequirement>() == 264);

    #[repr(C)]
    struct NvsdkNgxImageViewInfoVk {
        image_view: u64,
        image: u64,
        subresource_range: vk::ImageSubresourceRange,
        format: u32,
        width: u32,
        height: u32,
    }
    const _: () = assert!(size_of::<NvsdkNgxImageViewInfoVk>() == 48);

    #[repr(C)]
    struct NvsdkNgxResourceVk {
        image_view_info: NvsdkNgxImageViewInfoVk,
        resource_type: u32,
        read_write: bool,
    }
    const _: () = assert!(size_of::<NvsdkNgxResourceVk>() == 56);

    #[repr(C)]
    struct NvsdkNgxParameter {
        vptr: *const NvsdkNgxParameterVtbl,
    }

    // Itanium C++ ABI (Linux) lays out overloaded virtual methods in declaration order.
    #[cfg(target_os = "linux")]
    #[repr(C)]
    struct NvsdkNgxParameterVtbl {
        set_ull: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, u64),
        set_f: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, f32),
        set_d: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, f64),
        set_ui: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, u32),
        set_i: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, i32),
        set_d3d11: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, *mut c_void),
        set_d3d12: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, *mut c_void),
        set_void_ptr: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, *mut c_void),
        get_ull: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut u64) -> i32,
        get_f: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut f32) -> i32,
        get_d: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut f64) -> i32,
        get_ui: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut u32) -> i32,
        get_i: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut i32) -> i32,
        get_d3d11: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut *mut c_void) -> i32,
        get_d3d12: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut *mut c_void) -> i32,
        get_void_ptr: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut *mut c_void) -> i32,
        reset: unsafe extern "C" fn(*mut NvsdkNgxParameter),
    }

    // Microsoft MSVC C++ ABI (Windows) reverses each overloaded virtual method group
    // (`Set` group reversed, then `Get` group reversed, then `Reset`).
    #[cfg(target_os = "windows")]
    #[repr(C)]
    struct NvsdkNgxParameterVtbl {
        set_void_ptr: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, *mut c_void),
        set_d3d12: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, *mut c_void),
        set_d3d11: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, *mut c_void),
        set_i: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, i32),
        set_ui: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, u32),
        set_d: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, f64),
        set_f: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, f32),
        set_ull: unsafe extern "C" fn(*mut NvsdkNgxParameter, *const c_char, u64),
        get_void_ptr: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut *mut c_void) -> i32,
        get_d3d12: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut *mut c_void) -> i32,
        get_d3d11: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut *mut c_void) -> i32,
        get_i: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut i32) -> i32,
        get_ui: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut u32) -> i32,
        get_d: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut f64) -> i32,
        get_f: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut f32) -> i32,
        get_ull: unsafe extern "C" fn(*const NvsdkNgxParameter, *const c_char, *mut u64) -> i32,
        reset: unsafe extern "C" fn(*mut NvsdkNgxParameter),
    }

    impl NvsdkNgxParameter {
        #[inline]
        unsafe fn vtbl(&self) -> &NvsdkNgxParameterVtbl {
            unsafe { &*self.vptr }
        }
        unsafe fn set_ui(p: *mut Self, name: &CStr, val: u32) {
            unsafe { ((*p).vtbl().set_ui)(p, name.as_ptr(), val) }
        }
        unsafe fn set_i(p: *mut Self, name: &CStr, val: i32) {
            unsafe { ((*p).vtbl().set_i)(p, name.as_ptr(), val) }
        }
        unsafe fn set_f(p: *mut Self, name: &CStr, val: f32) {
            unsafe { ((*p).vtbl().set_f)(p, name.as_ptr(), val) }
        }
        unsafe fn set_ptr(p: *mut Self, name: &CStr, val: *mut c_void) {
            unsafe { ((*p).vtbl().set_void_ptr)(p, name.as_ptr(), val) }
        }
        unsafe fn get_i(p: *const Self, name: &CStr) -> Option<i32> {
            let mut out = 0i32;
            let rc = unsafe { ((*p).vtbl().get_i)(p, name.as_ptr(), &mut out) };
            (rc == NGX_SUCCESS).then_some(out)
        }
        unsafe fn get_ui(p: *const Self, name: &CStr) -> Option<u32> {
            let mut out = 0u32;
            let rc = unsafe { ((*p).vtbl().get_ui)(p, name.as_ptr(), &mut out) };
            (rc == NGX_SUCCESS).then_some(out)
        }
        unsafe fn get_ptr(p: *const Self, name: &CStr) -> Option<*mut c_void> {
            let mut out: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { ((*p).vtbl().get_void_ptr)(p, name.as_ptr(), &mut out) };
            (rc == NGX_SUCCESS && !out.is_null()).then_some(out)
        }
        unsafe fn reset(p: *mut Self) {
            unsafe { ((*p).vtbl().reset)(p) }
        }
    }

    type FnOptimalSettingsCallback = unsafe extern "C" fn(*mut NvsdkNgxParameter) -> i32;

    type FnRequiredExtensions = unsafe extern "C" fn(
        *mut u32,
        *mut *const *const c_char,
        *mut u32,
        *mut *const *const c_char,
    ) -> i32;
    type FnGetFeatureDeviceExtReqs = unsafe extern "C" fn(
        vk::Instance,
        vk::PhysicalDevice,
        *const NvsdkNgxFeatureDiscoveryInfo,
        *mut u32,
        *mut *mut vk::ExtensionProperties,
    ) -> i32;
    type FnGetFeatureRequirements = unsafe extern "C" fn(
        vk::Instance,
        vk::PhysicalDevice,
        *const NvsdkNgxFeatureDiscoveryInfo,
        *mut NvsdkNgxFeatureRequirement,
    ) -> i32;
    type FnInitProjectIdExt = unsafe extern "C" fn(
        *const c_char,
        u32,
        *const c_char,
        *const WChar,
        vk::Instance,
        vk::PhysicalDevice,
        vk::Device,
        *const c_void,
        *const c_void,
        u32,
        *const NvsdkNgxFeatureCommonInfo,
    ) -> i32;
    type FnGetParameters = unsafe extern "C" fn(*mut *mut NvsdkNgxParameter) -> i32;
    type FnDestroyParameters = unsafe extern "C" fn(*mut NvsdkNgxParameter) -> i32;
    type FnCreateFeature1 = unsafe extern "C" fn(
        vk::Device,
        vk::CommandBuffer,
        u32,
        *mut NvsdkNgxParameter,
        *mut *mut c_void,
    ) -> i32;
    type FnEvaluateFeature = unsafe extern "C" fn(
        vk::CommandBuffer,
        *mut c_void,
        *mut NvsdkNgxParameter,
        *const c_void,
    ) -> i32;
    type FnReleaseFeature = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnShutdown1 = unsafe extern "C" fn(vk::Device) -> i32;

    struct NgxFns {
        _lib: *mut c_void,
        required_extensions: FnRequiredExtensions,
        get_device_ext_reqs: Option<FnGetFeatureDeviceExtReqs>,
        get_feature_reqs: Option<FnGetFeatureRequirements>,
        init_project_id_ext: FnInitProjectIdExt,
        get_capability_params: FnGetParameters,
        allocate_params: FnGetParameters,
        destroy_params: FnDestroyParameters,
        create_feature1: FnCreateFeature1,
        evaluate_feature: FnEvaluateFeature,
        release_feature: FnReleaseFeature,
        shutdown1: FnShutdown1,
    }

    unsafe impl Send for NgxFns {}
    unsafe impl Sync for NgxFns {}

    unsafe fn load_sym_raw(lib: *mut c_void, name: &CStr) -> *mut c_void {
        #[cfg(target_os = "linux")]
        {
            unsafe { dlsym(lib, name.as_ptr()) }
        }
        #[cfg(target_os = "windows")]
        {
            unsafe { GetProcAddress(lib, name.as_ptr()) }
        }
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &CStr) -> Result<T, String> {
        let p = unsafe { load_sym_raw(lib, name) };
        if p.is_null() {
            return Err(format!("missing symbol {}", name.to_string_lossy()));
        }
        Ok(unsafe { std::mem::transmute_copy(&p) })
    }

    unsafe fn opt_sym<T: Copy>(lib: *mut c_void, name: &CStr) -> Option<T> {
        let p = unsafe { load_sym_raw(lib, name) };
        if p.is_null() { None } else { Some(unsafe { std::mem::transmute_copy(&p) }) }
    }

    #[cfg(target_os = "windows")]
    fn load_ngx_library() -> Result<*mut c_void, String> {
        let try_load = |name: &str| -> *mut c_void {
            let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
            unsafe { LoadLibraryW(wide.as_ptr()) }
        };
        let mut lib = try_load("_nvngx.dll");
        if !lib.is_null() {
            return Ok(lib);
        }
        let sys32 = PathBuf::from(r"C:\Windows\System32\_nvngx.dll");
        if sys32.is_file() {
            lib = try_load(&sys32.to_string_lossy());
            if !lib.is_null() {
                return Ok(lib);
            }
        }
        let repo = Path::new(r"C:\Windows\System32\DriverStore\FileRepository");
        if let Ok(entries) = std::fs::read_dir(repo) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with("nv"))
                {
                    let cand = p.join("_nvngx.dll");
                    if cand.is_file() {
                        lib = try_load(&cand.to_string_lossy());
                        if !lib.is_null() {
                            return Ok(lib);
                        }
                    }
                }
            }
        }
        Err("could not load _nvngx.dll (NVIDIA RTX driver required)".to_owned())
    }

    #[cfg(target_os = "linux")]
    fn load_ngx_library() -> Result<*mut c_void, String> {
        let lib = unsafe { dlopen(c"libnvidia-ngx.so.1".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if lib.is_null() {
            return Err("could not dlopen libnvidia-ngx.so.1".to_owned());
        }
        Ok(lib)
    }

    impl NgxFns {
        fn load() -> Result<Self, String> {
            let lib = load_ngx_library()?;
            unsafe {
                Ok(Self {
                    _lib: lib,
                    required_extensions: sym(lib, c"NVSDK_NGX_VULKAN_RequiredExtensions")?,
                    get_device_ext_reqs: opt_sym(lib, c"NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements"),
                    get_feature_reqs: opt_sym(lib, c"NVSDK_NGX_VULKAN_GetFeatureRequirements"),
                    init_project_id_ext: sym(lib, c"NVSDK_NGX_VULKAN_Init_ProjectID_Ext")?,
                    get_capability_params: sym(lib, c"NVSDK_NGX_VULKAN_GetCapabilityParameters")?,
                    allocate_params: sym(lib, c"NVSDK_NGX_VULKAN_AllocateParameters")?,
                    destroy_params: sym(lib, c"NVSDK_NGX_VULKAN_DestroyParameters")?,
                    create_feature1: sym(lib, c"NVSDK_NGX_VULKAN_CreateFeature1")?,
                    evaluate_feature: sym(lib, c"NVSDK_NGX_VULKAN_EvaluateFeature")?,
                    release_feature: sym(lib, c"NVSDK_NGX_VULKAN_ReleaseFeature")?,
                    shutdown1: sym(lib, c"NVSDK_NGX_VULKAN_Shutdown1")?,
                })
            }
        }
    }

    static NGX_FNS: OnceLock<Result<NgxFns, String>> = OnceLock::new();
    fn ngx_fns() -> Result<&'static NgxFns, String> {
        NGX_FNS.get_or_init(NgxFns::load).as_ref().map_err(Clone::clone)
    }

    fn to_wchar_nul(s: &str) -> Vec<WChar> {
        #[cfg(target_os = "linux")]
        {
            let mut out: Vec<i32> = s.chars().map(|c| c as i32).collect();
            out.push(0);
            out
        }
        #[cfg(target_os = "windows")]
        {
            s.encode_utf16().chain([0]).collect()
        }
    }

    #[cfg(target_os = "windows")]
    pub fn has_ngx_runtime_hint() -> bool {
        ngx_fns().is_ok() && discover_dlss_dir().is_some()
    }

    fn parse_dlss_runtime_version(name: &str) -> Option<(u32, u32, u32)> {
        #[cfg(target_os = "windows")]
        {
            if name.eq_ignore_ascii_case("nvngx_dlss.dll") {
                return Some((1, 0, 0));
            }
            None
        }
        #[cfg(target_os = "linux")]
        {
            let rest = name.strip_prefix("libnvidia-ngx-dlss.so")?;
            if rest.is_empty() {
                return Some((0, 0, 0));
            }
            let ver = rest.strip_prefix('.')?;
            let mut parts = ver.split('.').map(|p| p.parse::<u32>().ok());
            let major = parts.next()?.unwrap_or(0);
            let minor = parts.next().flatten().unwrap_or(0);
            let patch = parts.next().flatten().unwrap_or(0);
            Some((major, minor, patch))
        }
    }

    fn best_dlss_so_in_dir(dir: &Path) -> Option<(u32, u32, u32)> {
        let entries = std::fs::read_dir(dir).ok()?;
        let mut best: Option<(u32, u32, u32)> = None;
        for e in entries.flatten() {
            let p = e.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if let Some(ver) = parse_dlss_runtime_version(name) {
                    if p.is_file() {
                        best = Some(best.map_or(ver, |cur| cur.max(ver)));
                    }
                }
            }
        }
        best
    }

    fn has_dlss_so(dir: &Path) -> bool {
        best_dlss_so_in_dir(dir).is_some()
    }

    /// Recursively scans `root` up to `max_depth` looking for any directory containing
    /// the platform DLSS runtime (`libnvidia-ngx-dlss.so*` on Linux, `nvngx_dlss.dll` on Windows).
    pub(super) fn scan_for_dlss_dir(root: &Path, max_depth: usize) -> Option<(PathBuf, (u32, u32, u32))> {
        const SKIP_DIRS: &[&str] = &[
            "steam",
            "steamlibrary",
            "trash",
            "flatpak",
            "containers",
            "lutris",
            "heroic",
            "bottles",
            "wine",
            "icons",
            "fonts",
            "applications",
            "mime",
            "gvfs-metadata",
            "tracker",
            "tracker3",
            "baloo",
            "akonadi",
            "kmail2",
            "mozilla",
            "chromium",
            "google-chrome",
            "mesa_shader_cache",
            "mesa_shader_cache_db",
            "glcache",
            "doc",
            "man",
            "locale",
        ];
        fn walk(dir: &Path, depth: usize, max_depth: usize, best: &mut Option<(PathBuf, (u32, u32, u32))>) {
            let Ok(entries) = std::fs::read_dir(dir) else { return };
            let mut subdirs = Vec::new();
            let mut dir_best: Option<(u32, u32, u32)> = None;
            for e in entries.flatten() {
                let Ok(ft) = e.file_type() else { continue };
                let p = e.path();
                let Some(name) = p.file_name().and_then(|n| n.to_str()) else { continue };
                if let Some(ver) = parse_dlss_runtime_version(name) {
                    if ft.is_file() || (ft.is_symlink() && p.is_file()) {
                        dir_best = Some(dir_best.map_or(ver, |cur| cur.max(ver)));
                    }
                } else if depth < max_depth && ft.is_dir() && !name.starts_with('.') {
                    let lower = name.to_ascii_lowercase();
                    if lower == "nvidia-sdk" || !SKIP_DIRS.contains(&lower.as_str()) {
                        subdirs.push(p);
                    }
                }
            }
            if let Some(ver) = dir_best {
                let replace = best.as_ref().is_none_or(|(_, bver)| ver > *bver);
                if replace {
                    *best = Some((dir.to_path_buf(), ver));
                }
            }
            for sub in subdirs {
                walk(&sub, depth + 1, max_depth, best);
            }
        }
        let mut best = None;
        walk(root, 0, max_depth, &mut best);
        best
    }

    fn discover_dlss_dir() -> Option<PathBuf> {
        let mut direct: Vec<PathBuf> = Vec::new();
        if let Ok(env_dir) = std::env::var("REMASTER_HAVOC_DLSS_DIR") {
            if !env_dir.trim().is_empty() {
                direct.push(PathBuf::from(env_dir));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                direct.push(parent.join("ngx"));
                direct.push(parent.to_path_buf());
            }
        }
        if let Some(data_dir) = dirs::data_dir() {
            direct.push(data_dir.join("remaster-havoc").join("ngx"));
        }
        #[cfg(target_os = "linux")]
        {
            direct.push(PathBuf::from("/usr/lib64"));
            direct.push(PathBuf::from("/usr/lib"));
            direct.push(PathBuf::from("/usr/local/lib"));
            direct.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
            direct.push(PathBuf::from("/usr/lib/nvidia"));
            direct.push(PathBuf::from("/usr/lib64/nvidia"));
            direct.push(PathBuf::from("/opt/nvidia"));
        }
        #[cfg(target_os = "windows")]
        {
            if let Some(local) = dirs::data_local_dir() {
                direct.push(local.join("remaster-havoc").join("ngx"));
            }
            direct.push(PathBuf::from(r"C:\Windows\System32"));
            direct.push(PathBuf::from(r"C:\Program Files\NVIDIA Corporation\NGX"));
        }

        if let Some(found) = direct.into_iter().find(|d| has_dlss_so(d)) {
            return Some(found);
        }

        let mut best: Option<(PathBuf, (u32, u32, u32))> = None;
        let mut scan_roots: Vec<PathBuf> = Vec::new();
        #[cfg(target_os = "linux")]
        {
            if let Some(data_dir) = dirs::data_dir() {
                scan_roots.push(data_dir);
            }
            if let Some(cache_dir) = dirs::cache_dir() {
                scan_roots.push(cache_dir);
            }
            scan_roots.push(PathBuf::from("/opt"));
        }
        #[cfg(target_os = "windows")]
        {
            scan_roots.push(PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\dlss\versions"));
            scan_roots.push(PathBuf::from(r"C:\ProgramData\NVIDIA\NGX"));
            scan_roots.push(PathBuf::from(r"C:\Program Files\NVIDIA Corporation\NVIDIA App"));
            if let Ok(entries) = std::fs::read_dir(r"C:\Windows\System32\DriverStore\FileRepository") {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().starts_with("nv"))
                    {
                        if has_dlss_so(&p) {
                            return Some(p);
                        }
                    }
                }
            }
        }
        for root in scan_roots {
            if let Some((dir, ver)) = scan_for_dlss_dir(&root, 4) {
                if best.as_ref().is_none_or(|(_, bver)| ver > *bver) {
                    best = Some((dir, ver));
                }
            }
        }
        best.map(|(dir, _)| dir)
    }

    fn ngx_cache_dir() -> PathBuf {
        dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("remaster-havoc")
            .join("ngx")
    }

    fn intern_ext_name(name: &CStr) -> &'static CStr {
        static INTERNED: std::sync::Mutex<Vec<&'static CStr>> = std::sync::Mutex::new(Vec::new());
        let mut guard = INTERNED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&existing) = guard.iter().find(|&&s| s == name) {
            return existing;
        }
        let leaked: &'static CStr = Box::leak(CString::from(name).into_boxed_c_str());
        guard.push(leaked);
        leaked
    }

    /// PCI vendor ID for NVIDIA GPUs (prevents calling NGX on AMD/Intel/llvmpipe devices).
    const NVIDIA_VENDOR_ID: u32 = 0x10DE;

    /// Queries NGX required Vulkan device extensions and opens the wgpu Vulkan device with them.
    pub fn try_create_device_with_ngx(
        adapter: &wgpu::Adapter,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Option<(wgpu::Device, wgpu::Queue)> {
        if adapter.get_info().vendor != NVIDIA_VENDOR_ID {
            return None;
        }
        let fns = ngx_fns().ok()?;
        let search_dir = discover_dlss_dir()?;
        let hal_adapter = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;

        let raw_inst = hal_adapter.shared_instance().raw_instance().handle();
        let raw_phys = hal_adapter.raw_physical_device();

        let caps = hal_adapter.physical_device_capabilities();
        let mut want_exts: Vec<&'static CStr> = Vec::new();
        let mut push_supported = |name: &CStr| {
            if caps.supports_extension(name) {
                let interned = intern_ext_name(name);
                if !want_exts.contains(&interned) {
                    want_exts.push(interned);
                }
            }
        };

        // Baseline NGX extensions
        let mut icount = 0u32;
        let mut iexts: *const *const c_char = std::ptr::null();
        let mut dcount = 0u32;
        let mut dexts: *const *const c_char = std::ptr::null();
        let rc = unsafe { (fns.required_extensions)(&mut icount, &mut iexts, &mut dcount, &mut dexts) };
        if rc == NGX_SUCCESS && !dexts.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(dexts, dcount as usize) };
            for &ptr in slice {
                if !ptr.is_null() {
                    push_supported(unsafe { CStr::from_ptr(ptr) });
                }
            }
        }

        // Feature-specific DLSS SuperSampling extensions
        if let Some(get_dev_reqs) = fns.get_device_ext_reqs {
            let data_dir = ngx_cache_dir();
            let _ = std::fs::create_dir_all(&data_dir);
            let data_w = to_wchar_nul(&data_dir.to_string_lossy());
            let search_w = to_wchar_nul(&search_dir.to_string_lossy());
            let search_ptrs = [search_w.as_ptr()];
            let common = NvsdkNgxFeatureCommonInfo {
                path_list_info: NvsdkNgxPathListInfo { path: search_ptrs.as_ptr(), length: 1 },
                internal_data: std::ptr::null_mut(),
                logging_info: NvsdkNgxLoggingInfo {
                    logging_callback: std::ptr::null(),
                    minimum_logging_level: 0,
                    disable_other_logging_sinks: true,
                },
            };
            let disc = NvsdkNgxFeatureDiscoveryInfo {
                sdk_version: NGX_SDK_VERSION,
                feature_id: NGX_FEATURE_SUPER_SAMPLING,
                identifier: NvsdkNgxApplicationIdentifier {
                    identifier_type: NGX_IDENTIFIER_PROJECT_ID,
                    project_desc: NvsdkNgxProjectIdDescription {
                        project_id: PROJECT_ID.as_ptr(),
                        engine_type: NGX_ENGINE_CUSTOM,
                        engine_version: ENGINE_VERSION.as_ptr(),
                    },
                },
                application_data_path: data_w.as_ptr(),
                feature_info: &common,
            };
            let mut req_cnt = 0u32;
            let mut req_props: *mut vk::ExtensionProperties = std::ptr::null_mut();
            let rc2 = unsafe { get_dev_reqs(raw_inst, raw_phys, &disc, &mut req_cnt, &mut req_props) };
            if rc2 == NGX_SUCCESS && !req_props.is_null() {
                let slice = unsafe { std::slice::from_raw_parts(req_props, req_cnt as usize) };
                for prop in slice {
                    let cs = unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) };
                    push_supported(cs);
                }
            }
        }

        // Standard NGX Vulkan extensions (harmless if already included)
        for fallback_ext in [
            c"VK_NVX_binary_import",
            c"VK_NVX_image_view_handle",
            c"VK_KHR_push_descriptor",
            c"VK_KHR_buffer_device_address",
        ] {
            push_supported(fallback_ext);
        }

        if want_exts.is_empty() {
            return None;
        }

        let bda_ext = ash::khr::buffer_device_address::NAME;
        let mut bda_feat = vk::PhysicalDeviceBufferDeviceAddressFeaturesKHR::default().buffer_device_address(true);
        let want_bda = want_exts.contains(&bda_ext);

        let open_res = unsafe {
            hal_adapter.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(Box::new(|args| {
                    let had_bda = args.extensions.contains(&bda_ext);
                    for &ext in &want_exts {
                        if !args.extensions.contains(&ext) {
                            args.extensions.push(ext);
                        }
                    }
                    if want_bda && !had_bda {
                        *args.create_info = args.create_info.push_next(&mut bda_feat);
                    }
                })),
            )
        };
        drop(hal_adapter);
        let open_device = match open_res {
            Ok(d) => d,
            Err(e) => {
                log::warn!("DLSS: Vulkan open_with_callback failed ({e:?}); falling back to default device");
                return None;
            }
        };
        match unsafe { adapter.create_device_from_hal(open_device, desc) } {
            Ok((device, queue)) => {
                if let Some(hal_dev) = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() } {
                    let raw = hal_dev.raw_device().handle().as_raw();
                    if let Ok(mut set) = ngx_enabled_devices().lock() {
                        set.insert(raw);
                    }
                }
                log::info!("DLSS: enabled {} Vulkan NGX device extensions", want_exts.len());
                Some((device, queue))
            }
            Err(e) => {
                log::warn!("DLSS: create_device_from_hal failed ({e}); falling back to default device");
                None
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct FeatureKey {
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        perf_quality: i32,
        preset: u32,
    }

    fn preset_param_names() -> [&'static CStr; 6] {
        [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ]
    }

    pub struct NgxRuntime {
        fns: &'static NgxFns,
        ash_dev: ash::Device,
        raw_device: vk::Device,
        cap_params: *mut NvsdkNgxParameter,
        eval_params: *mut NvsdkNgxParameter,
        active_feature: Option<(FeatureKey, *mut c_void)>,
        dead: bool,
        _data_path: Vec<WChar>,
        _search_path: Vec<WChar>,
    }

    impl NgxRuntime {
        pub fn init(device: &wgpu::Device) -> Option<Self> {
            let fns = match ngx_fns() {
                Ok(f) => f,
                Err(e) => {
                    log::info!("DLSS unavailable ({e})");
                    return None;
                }
            };
            let Some(search_dir) = discover_dlss_dir() else {
                log::info!("DLSS unavailable (DLSS runtime library not found; set REMASTER_HAVOC_DLSS_DIR to enable)");
                return None;
            };
            let hal_dev = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }?;
            let inst = hal_dev.shared_instance();
            let raw_inst = inst.raw_instance().handle();
            let raw_phys = hal_dev.raw_physical_device();
            let phys_props = unsafe { inst.raw_instance().get_physical_device_properties(raw_phys) };
            if phys_props.vendor_id != NVIDIA_VENDOR_ID {
                return None;
            }
            let ash_dev = hal_dev.raw_device().clone();
            let raw_dev = ash_dev.handle();
            if !ngx_enabled_devices().lock().is_ok_and(|set| set.contains(&raw_dev.as_raw())) {
                log::info!("DLSS unavailable (VkDevice was not created with NGX Vulkan extensions)");
                return None;
            }
            let gipa = inst.entry().static_fn().get_instance_proc_addr as *const c_void;
            let gdpa = inst.raw_instance().fp_v1_0().get_device_proc_addr as *const c_void;

            let data_dir = ngx_cache_dir();
            if let Err(e) = std::fs::create_dir_all(&data_dir) {
                log::warn!("DLSS: failed to create NGX cache dir {}: {e}", data_dir.display());
                return None;
            }
            let data_w = to_wchar_nul(&data_dir.to_string_lossy());
            let search_w = to_wchar_nul(&search_dir.to_string_lossy());
            let search_ptrs = [search_w.as_ptr()];
            let common = NvsdkNgxFeatureCommonInfo {
                path_list_info: NvsdkNgxPathListInfo { path: search_ptrs.as_ptr(), length: 1 },
                internal_data: std::ptr::null_mut(),
                logging_info: NvsdkNgxLoggingInfo {
                    logging_callback: std::ptr::null(),
                    minimum_logging_level: 0,
                    disable_other_logging_sinks: true,
                },
            };

            if let Some(get_reqs) = fns.get_feature_reqs {
                let disc = NvsdkNgxFeatureDiscoveryInfo {
                    sdk_version: NGX_SDK_VERSION,
                    feature_id: NGX_FEATURE_SUPER_SAMPLING,
                    identifier: NvsdkNgxApplicationIdentifier {
                        identifier_type: NGX_IDENTIFIER_PROJECT_ID,
                        project_desc: NvsdkNgxProjectIdDescription {
                            project_id: PROJECT_ID.as_ptr(),
                            engine_type: NGX_ENGINE_CUSTOM,
                            engine_version: ENGINE_VERSION.as_ptr(),
                        },
                    },
                    application_data_path: data_w.as_ptr(),
                    feature_info: &common,
                };
                let mut req = NvsdkNgxFeatureRequirement {
                    feature_supported: -1,
                    min_hw_architecture: 0,
                    min_os_version: [0; 255],
                };
                let rc = unsafe { get_reqs(raw_inst, raw_phys, &disc, &mut req) };
                log::info!(
                    "DLSS (Vulkan NGX): GetFeatureRequirements rc={rc:#x}, supported={:#x}, min_arch={}",
                    req.feature_supported,
                    req.min_hw_architecture
                );
            }

            let rc_init = unsafe {
                (fns.init_project_id_ext)(
                    PROJECT_ID.as_ptr(),
                    NGX_ENGINE_CUSTOM,
                    ENGINE_VERSION.as_ptr(),
                    data_w.as_ptr(),
                    raw_inst,
                    raw_phys,
                    raw_dev,
                    gipa,
                    gdpa,
                    NGX_SDK_VERSION,
                    &common,
                )
            };
            if rc_init != NGX_SUCCESS {
                log::warn!("DLSS (Vulkan NGX): Init_ProjectID_Ext failed: {rc_init:#x}");
                return None;
            }

            let mut cap_params: *mut NvsdkNgxParameter = std::ptr::null_mut();
            let rc_cap = unsafe { (fns.get_capability_params)(&mut cap_params) };
            let ss_avail = if rc_cap == NGX_SUCCESS && !cap_params.is_null() {
                unsafe { NvsdkNgxParameter::get_i(cap_params, c"SuperSampling.Available") }.unwrap_or(0)
            } else {
                0
            };
            if ss_avail != 1 {
                log::warn!("DLSS (Vulkan NGX): SuperSampling.Available={ss_avail} (rc={rc_cap:#x})");
                unsafe { (fns.shutdown1)(raw_dev) };
                return None;
            }

            let mut eval_params: *mut NvsdkNgxParameter = std::ptr::null_mut();
            let rc_alloc = unsafe { (fns.allocate_params)(&mut eval_params) };
            if rc_alloc != NGX_SUCCESS || eval_params.is_null() {
                log::warn!("DLSS (Vulkan NGX): AllocateParameters failed: {rc_alloc:#x}");
                unsafe { (fns.shutdown1)(raw_dev) };
                return None;
            }

            log::info!("DLSS (Vulkan NGX): initialized cleanly from {}", search_dir.display());
            Some(Self {
                fns,
                ash_dev,
                raw_device: raw_dev,
                cap_params,
                eval_params,
                active_feature: None,
                dead: false,
                _data_path: data_w,
                _search_path: search_w,
            })
        }

        pub fn is_dead(&self) -> bool {
            self.dead
        }

        pub fn query_optimal_render_size(&self, output: (u32, u32), mode: DlssMode) -> Option<(u32, u32)> {
            if self.dead || self.cap_params.is_null() {
                return None;
            }
            if matches!(mode, DlssMode::Dlaa) {
                return Some((output.0.max(1), output.1.max(1)));
            }
            let cb_ptr = unsafe { NvsdkNgxParameter::get_ptr(self.cap_params, c"DLSSOptimalSettingsCallback") }?;
            let cb: FnOptimalSettingsCallback = unsafe { std::mem::transmute(cb_ptr) };
            unsafe {
                NvsdkNgxParameter::set_ui(self.cap_params, c"Width", output.0.max(1));
                NvsdkNgxParameter::set_ui(self.cap_params, c"Height", output.1.max(1));
                NvsdkNgxParameter::set_i(self.cap_params, c"PerfQualityValue", mode.ngx_perf_quality());
                NvsdkNgxParameter::set_i(self.cap_params, c"RTXValue", 0);
                let rc = cb(self.cap_params);
                if rc != NGX_SUCCESS {
                    return None;
                }
                let rw = NvsdkNgxParameter::get_ui(self.cap_params, c"OutWidth")?;
                let rh = NvsdkNgxParameter::get_ui(self.cap_params, c"OutHeight")?;
                if rw >= 32 && rh >= 32 && rw <= output.0.max(32) && rh <= output.1.max(32) {
                    Some((rw, rh))
                } else {
                    None
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn evaluate(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            mode: DlssMode,
            render_size: (u32, u32),
            output_size: (u32, u32),
            color_tex: &wgpu::Texture,
            color_view: &wgpu::TextureView,
            depth_tex: &wgpu::Texture,
            depth_view: &wgpu::TextureView,
            motion_tex: &wgpu::Texture,
            motion_view: &wgpu::TextureView,
            output_tex: &wgpu::Texture,
            output_view: &wgpu::TextureView,
            jitter_px: [f32; 2],
            frame_ms: f32,
            reset: bool,
        ) -> bool {
            if self.dead {
                return false;
            }
            let Some(hal_dev) = (unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }) else {
                return false;
            };
            let ash_dev = hal_dev.raw_device();

            let raw_tex_info = |tex: &wgpu::Texture, view: &wgpu::TextureView| -> Option<(vk::Image, vk::ImageView)> {
                let img = unsafe { tex.as_hal::<wgpu::hal::api::Vulkan>()?.raw_handle() };
                let iv = unsafe { view.as_hal::<wgpu::hal::api::Vulkan>()?.raw_handle() };
                Some((img, iv))
            };
            let Some((color_img, color_iv)) = raw_tex_info(color_tex, color_view) else { return false };
            let Some((depth_img, depth_iv)) = raw_tex_info(depth_tex, depth_view) else { return false };
            let Some((motion_img, motion_iv)) = raw_tex_info(motion_tex, motion_view) else { return false };
            let Some((output_img, output_iv)) = raw_tex_info(output_tex, output_view) else { return false };

            let make_res = |img: vk::Image, iv: vk::ImageView, aspect: vk::ImageAspectFlags, format: vk::Format, sz: (u32, u32), rw: bool| {
                NvsdkNgxResourceVk {
                    image_view_info: NvsdkNgxImageViewInfoVk {
                        image_view: iv.as_raw(),
                        image: img.as_raw(),
                        subresource_range: vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        format: format.as_raw() as u32,
                        width: sz.0,
                        height: sz.1,
                    },
                    resource_type: NGX_RESOURCE_IMAGE_VIEW,
                    read_write: rw,
                }
            };

            let mut color_res = make_res(color_img, color_iv, vk::ImageAspectFlags::COLOR, vk::Format::R16G16B16A16_SFLOAT, render_size, false);
            let mut depth_res = make_res(depth_img, depth_iv, vk::ImageAspectFlags::DEPTH, vk::Format::D32_SFLOAT, render_size, false);
            let mut motion_res = make_res(motion_img, motion_iv, vk::ImageAspectFlags::COLOR, vk::Format::R16G16_SFLOAT, render_size, false);
            let mut output_res = make_res(output_img, output_iv, vk::ImageAspectFlags::COLOR, vk::Format::R16G16B16A16_SFLOAT, output_size, true);

            let env_preset = std::env::var("REMASTER_HAVOC_DLSS_PRESET").ok().and_then(|s| {
                match s.trim().to_ascii_lowercase().as_str() {
                    "default" => Some(0u32),
                    "e" => Some(5),
                    "f" => Some(6),
                    "j" => Some(10),
                    "k" => Some(11),
                    "l" => Some(12),
                    "m" => Some(13),
                    _ => None,
                }
            });
            let want_key = FeatureKey {
                render_w: render_size.0,
                render_h: render_size.1,
                out_w: output_size.0,
                out_h: output_size.1,
                perf_quality: mode.ngx_perf_quality(),
                preset: env_preset.unwrap_or_else(|| mode.ngx_preset()),
            };
            let create_flags = NGX_DLSS_IS_HDR | NGX_DLSS_MV_LOW_RES | NGX_DLSS_DEPTH_INVERTED | NGX_DLSS_AUTO_EXPOSURE;

            let mut success = false;
            unsafe {
                encoder.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal_enc| {
                    let Some(hal_enc) = hal_enc else { return };
                    let cmd = hal_enc.raw_handle();

                    // Pre-NGX barrier: move depth from wgpu's DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    // into SHADER_READ_ONLY_OPTIMAL and make all prior color/depth/MV writes
                    // visible to NGX compute pipelines.
                    let depth_to_srv = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::MEMORY_READ)
                        .old_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(depth_img)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    let mem_pre = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                    ash_dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[mem_pre],
                        &[],
                        &[depth_to_srv],
                    );

                    // Create or reuse NGX SuperSampling feature handle for this mode/resolution.
                    let mut newly_created = false;
                    let handle = match self.active_feature {
                        Some((k, h)) if k == want_key => h,
                        old => {
                            if let Some((_, old_h)) = old {
                                // Drain GPU before releasing stale NGX feature (only happens on resize or mode toggle).
                                let _ = ash_dev.device_wait_idle();
                                (self.fns.release_feature)(old_h);
                                self.active_feature = None;
                            }
                            let p = self.eval_params;
                            NvsdkNgxParameter::reset(p);
                            NvsdkNgxParameter::set_ui(p, c"CreationNodeMask", 1);
                            NvsdkNgxParameter::set_ui(p, c"VisibilityNodeMask", 1);
                            NvsdkNgxParameter::set_ui(p, c"Width", want_key.render_w);
                            NvsdkNgxParameter::set_ui(p, c"Height", want_key.render_h);
                            NvsdkNgxParameter::set_ui(p, c"OutWidth", want_key.out_w);
                            NvsdkNgxParameter::set_ui(p, c"OutHeight", want_key.out_h);
                            NvsdkNgxParameter::set_i(p, c"PerfQualityValue", want_key.perf_quality);
                            NvsdkNgxParameter::set_i(p, c"DLSS.Feature.Create.Flags", create_flags);
                            NvsdkNgxParameter::set_i(p, c"DLSS.Enable.Output.Subrects", 0);
                            if want_key.preset != 0 {
                                for key in preset_param_names() {
                                    NvsdkNgxParameter::set_ui(p, key, want_key.preset);
                                }
                            }
                            let mut h: *mut c_void = std::ptr::null_mut();
                            let rc = (self.fns.create_feature1)(
                                self.raw_device,
                                cmd,
                                NGX_FEATURE_SUPER_SAMPLING,
                                p,
                                &mut h,
                            );
                            if rc != NGX_SUCCESS || h.is_null() {
                                log::error!("DLSS (Vulkan NGX): CreateFeature1 failed ({rc:#x})");
                                self.dead = true;
                                return;
                            }
                            log::info!(
                                "DLSS (Vulkan NGX): active {} ({}x{} -> {}x{}, preset={})",
                                mode.label(),
                                want_key.render_w,
                                want_key.render_h,
                                want_key.out_w,
                                want_key.out_h,
                                want_key.preset,
                            );
                            self.active_feature = Some((want_key, h));
                            newly_created = true;
                            h
                        }
                    };

                    // Evaluate DLSS Super Resolution
                    let p = self.eval_params;
                    NvsdkNgxParameter::reset(p);
                    NvsdkNgxParameter::set_ptr(p, c"Color", (&raw mut color_res).cast());
                    NvsdkNgxParameter::set_ptr(p, c"Output", (&raw mut output_res).cast());
                    NvsdkNgxParameter::set_ptr(p, c"Depth", (&raw mut depth_res).cast());
                    NvsdkNgxParameter::set_ptr(p, c"MotionVectors", (&raw mut motion_res).cast());
                    NvsdkNgxParameter::set_f(p, c"Jitter.Offset.X", jitter_px[0]);
                    NvsdkNgxParameter::set_f(p, c"Jitter.Offset.Y", jitter_px[1]);
                    NvsdkNgxParameter::set_f(p, c"MV.Scale.X", 1.0);
                    NvsdkNgxParameter::set_f(p, c"MV.Scale.Y", 1.0);
                    NvsdkNgxParameter::set_ui(p, c"DLSS.Render.Subrect.Dimensions.Width", render_size.0);
                    NvsdkNgxParameter::set_ui(p, c"DLSS.Render.Subrect.Dimensions.Height", render_size.1);
                    for k in [
                        c"DLSS.Input.Color.Subrect.Base.X",
                        c"DLSS.Input.Color.Subrect.Base.Y",
                        c"DLSS.Input.Depth.Subrect.Base.X",
                        c"DLSS.Input.Depth.Subrect.Base.Y",
                        c"DLSS.Input.MV.Subrect.Base.X",
                        c"DLSS.Input.MV.Subrect.Base.Y",
                        c"DLSS.Output.Subrect.Base.X",
                        c"DLSS.Output.Subrect.Base.Y",
                    ] {
                        NvsdkNgxParameter::set_ui(p, k, 0);
                    }
                    NvsdkNgxParameter::set_f(p, c"DLSS.Pre.Exposure", 1.0);
                    NvsdkNgxParameter::set_f(p, c"DLSS.Exposure.Scale", 1.0);
                    NvsdkNgxParameter::set_i(p, c"Reset", i32::from(reset || newly_created));
                    NvsdkNgxParameter::set_f(p, c"FrameTimeDeltaInMsec", frame_ms);
                    NvsdkNgxParameter::set_f(p, c"Sharpness", 0.0);

                    let rc = (self.fns.evaluate_feature)(cmd, handle, p, std::ptr::null());
                    if rc != NGX_SUCCESS {
                        log::error!("DLSS (Vulkan NGX): EvaluateFeature failed ({rc:#x})");
                        self.dead = true;
                    } else {
                        success = true;
                    }

                    // Post-NGX barrier: flush NGX output writes and restore depth back to
                    // wgpu's expected DEPTH_STENCIL_READ_ONLY_OPTIMAL layout.
                    let depth_back = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::MEMORY_READ)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ)
                        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(depth_img)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    let mem_post = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::SHADER_READ);
                    ash_dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[mem_post],
                        &[],
                        &[depth_back],
                    );
                });
            }
            success
        }
    }

    impl Drop for NgxRuntime {
        fn drop(&mut self) {
            unsafe {
                let _ = self.ash_dev.device_wait_idle();
                if let Some((_, h)) = self.active_feature.take() {
                    (self.fns.release_feature)(h);
                }
                if !self.eval_params.is_null() {
                    (self.fns.destroy_params)(self.eval_params);
                }
                // Note: `cap_params` returned by `GetCapabilityParameters` is owned by NGX
                // and must NOT be passed to `DestroyParameters` (freed inside `Shutdown1`).
                (self.fns.shutdown1)(self.raw_device);
                if let Ok(mut set) = ngx_enabled_devices().lock() {
                    set.remove(&self.raw_device.as_raw());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_jitter_stays_within_half_pixel_and_varies() {
        let mut pts = Vec::new();
        for i in 0..16 {
            let j = halton_jitter(i, 1706, 2560);
            assert!(j[0] >= -0.5 && j[0] < 0.5, "jx out of bounds: {}", j[0]);
            assert!(j[1] >= -0.5 && j[1] < 0.5, "jy out of bounds: {}", j[1]);
            pts.push(j);
        }
        // First 8 samples must all be distinct sub-pixel offsets.
        for a in 0..8 {
            for b in (a + 1)..8 {
                let d = (pts[a][0] - pts[b][0]).hypot(pts[a][1] - pts[b][1]);
                assert!(d > 0.05, "duplicate jitter samples at {a} and {b}");
            }
        }
    }

    #[test]
    fn jitter_phase_count_and_mip_bias_scale_with_ratio() {
        assert_eq!(jitter_phase_count(2560, 2560), 8);
        assert_eq!(jitter_phase_count(1706, 2560), 19);
        assert_eq!(jitter_phase_count(1280, 2560), 32);

        assert_eq!(texture_mip_bias((2560, 1440), (2560, 1440)), 0.0);
        assert!((texture_mip_bias((1280, 720), (2560, 1440)) - (-1.0)).abs() < 1e-4);
        assert!(texture_mip_bias((1706, 960), (2560, 1440)) < -0.5);
    }

    #[test]
    fn motion_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<MotionUniform>(), 64 * 3 + 16);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dlss_scanner_discovers_highest_version_in_nested_sdk_dir() {
        let tmp = std::env::temp_dir().join(format!("r3_dlss_scan_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let old_dir = tmp.join("tool_a").join("ngx-sdk").join("runtime");
        let new_dir = tmp.join("tool_b").join("nvidia-sdk").join("ngx");
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::create_dir_all(&new_dir).unwrap();
        std::fs::write(old_dir.join("libnvidia-ngx-dlss.so.3.7.20"), b"").unwrap();
        std::fs::write(new_dir.join("libnvidia-ngx-dlss.so.310.9.16"), b"").unwrap();
        let found = vulkan_ngx::scan_for_dlss_dir(&tmp, 4);
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(found, Some((new_dir, (310, 9, 16))));
    }
}
