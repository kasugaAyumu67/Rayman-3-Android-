//! Window surface and GPU device.

use std::sync::Arc;

use egui_wgpu::wgpu;
use egui_winit::winit::window::Window;

pub struct Gpu {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
}

pub enum Frame {
    Ready(wgpu::SurfaceTexture),
    /// Nothing to draw into right now (minimised, occluded, timed out).
    Skip,
}

/// Creates a `wgpu::Instance` preferring native modern GPU APIs (Vulkan, DirectX 12,
/// Apple Metal) unless the user explicitly overrides `WGPU_BACKEND`. Avoiding the legacy
/// OpenGL/GLES secondary backend prevents startup crashes on systems without a hardware
/// Vulkan ICD, allowing clean fallback to software Vulkan (`llvmpipe`) or Windows WARP.
pub fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        #[cfg(target_os = "windows")]
        {
            // When an NVIDIA NGX DLSS runtime is present on Windows, prefer Vulkan so
            // hardware NVIDIA DLSS/DLAA works out of the box (still falling back to DX12).
            if crate::render::dlss::windows_ngx_available() {
                desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
            } else {
                desc.backends = wgpu::Backends::PRIMARY;
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            desc.backends = wgpu::Backends::PRIMARY;
        }
    }
    wgpu::Instance::new(desc)
}

/// Requests a high-performance hardware adapter, automatically falling back to a
/// software/fallback adapter (e.g. Mesa `llvmpipe` or Microsoft WARP) if no hardware
/// adapter is available.
pub fn request_adapter(
    instance: &wgpu::Instance,
    compatible_surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, String> {
    let hw = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }));
    match hw {
        Ok(adapter) => Ok(adapter),
        Err(hw_err) => {
            log::warn!("no hardware GPU adapter ({hw_err}); trying software fallback adapter");
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
            .map_err(|fb_err| format!("no suitable GPU (hardware: {hw_err}; fallback: {fb_err})"))
        }
    }
}

/// Enables compact `Rg11b10Ufloat` HDR render targets only when the adapter advertises
/// `RG11B10UFLOAT_RENDERABLE` AND full 4× MSAA + blending + filtering support on the format;
/// otherwise falls back transparently to universal `Rgba16Float`.
pub fn select_hdr_feature(adapter: &wgpu::Adapter) -> wgpu::Features {
    if !adapter.features().contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        return wgpu::Features::empty();
    }
    let flags = adapter.get_texture_format_features(wgpu::TextureFormat::Rg11b10Ufloat).flags;
    let needed = wgpu::TextureFormatFeatureFlags::FILTERABLE
        | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4
        | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE
        | wgpu::TextureFormatFeatureFlags::BLENDABLE;
    if flags.contains(needed) {
        wgpu::Features::RG11B10UFLOAT_RENDERABLE
    } else {
        log::info!("GPU: Rg11b10Ufloat lacks full MSAA4x/blend/filter flags ({flags:?}); using Rgba16Float HDR");
        wgpu::Features::empty()
    }
}

impl Gpu {
    pub fn new(window: Arc<Window>, vsync: bool) -> Result<Self, String> {
        let instance = create_instance();
        let surface = instance.create_surface(window.clone()).map_err(|e| format!("surface: {e}"))?;
        let adapter = request_adapter(&instance, Some(&surface))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let optional_features = select_hdr_feature(&adapter);
        let (device, queue) = crate::render::dlss::request_device_with_ngx(
            &adapter,
            &wgpu::DeviceDescriptor {
                label: Some("remaster-havoc"),
                required_features: optional_features,
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                experimental_features: Default::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: Default::default(),
            },
        )?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        // non-sRGB: the UI and the level renderer both work in gamma space, as the game did
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface reported no supported texture formats".to_string())?;
        // Prefer Opaque so Wayland / macOS compositors never treat swapchain alpha as translucency.
        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
            .or_else(|| caps.alpha_modes.iter().copied().find(|m| *m == wgpu::CompositeAlphaMode::Auto))
            .or_else(|| caps.alpha_modes.first().copied())
            .ok_or_else(|| "surface reported no supported alpha modes".to_string())?;
        let config = wgpu::SurfaceConfiguration {
            // COPY_SRC for screenshots, where the surface allows it
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | (caps.usages & wgpu::TextureUsages::COPY_SRC),
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: present_mode(vsync),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            color_space: wgpu::SurfaceColorSpace::Auto,
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        log::info!("GPU: {adapter_name}, surface {format:?}");
        Ok(Self { surface, device, queue, config })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    pub fn set_vsync(&mut self, vsync: bool) {
        let mode = present_mode(vsync);
        if self.config.present_mode != mode {
            self.config.present_mode = mode;
            self.surface.configure(&self.device, &self.config);
        }
    }

    pub fn acquire(&mut self) -> Frame {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => Frame::Ready(t),
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                // still usable; reconfigure for the next frame
                self.surface.configure(&self.device, &self.config);
                Frame::Ready(t)
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                Frame::Skip
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => Frame::Skip,
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface validation error");
                Frame::Skip
            }
        }
    }
}

fn present_mode(vsync: bool) -> wgpu::PresentMode {
    if vsync { wgpu::PresentMode::AutoVsync } else { wgpu::PresentMode::AutoNoVsync }
}
