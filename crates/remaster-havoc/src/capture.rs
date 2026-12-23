//! Saving a rendered frame to an image file (`--screenshot` BMP or Photo Mode PNG).
//! Reads back the app's own frame from the GPU, so only the app is captured.

use egui_wgpu::wgpu;

struct Readback {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

fn readback_rgb(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Result<Readback, String> {
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        return Err("render surface does not support screenshot readback (COPY_SRC)".into());
    }
    let (w, h) = (texture.width(), texture.height());
    let row = (w * 4).div_ceil(256) * 256; // copy rows are 256-byte aligned
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("screenshot") });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
    let data = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;

    let bgra = matches!(texture.format(), wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        let src = &data[(y * row) as usize..(y * row + w * 4) as usize];
        for px in src.chunks_exact(4) {
            if bgra {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            } else {
                rgb.extend_from_slice(&[px[0], px[1], px[2]]);
            }
        }
    }
    Ok(Readback { width: w, height: h, rgb })
}

/// Copies `texture` (the frame just rendered) and writes it as a 24-bit BMP.
pub fn save_bmp(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    path: &std::path::Path,
) -> Result<(), String> {
    let rb = readback_rgb(device, queue, texture)?;
    let (w, h) = (rb.width, rb.height);
    let out_row = (w * 3).div_ceil(4) * 4;
    let mut bmp = Vec::with_capacity(54 + (out_row * h) as usize);
    let file_size = 54 + out_row * h;
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&file_size.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&(w as i32).to_le_bytes());
    bmp.extend_from_slice(&(h as i32).to_le_bytes()); // bottom-up rows
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 24]);
    for y in (0..h).rev() {
        let row = &rb.rgb[(y * w * 3) as usize..((y + 1) * w * 3) as usize];
        for px in row.chunks_exact(3) {
            bmp.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        bmp.resize(bmp.len() + (out_row - w * 3) as usize, 0);
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, bmp).map_err(|e| e.to_string())
}

/// Copies `texture` (the frame just rendered) and writes a lossless RGB PNG (for Photo Mode).
pub fn save_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    path: &std::path::Path,
) -> Result<(), String> {
    let rb = readback_rgb(device, queue, texture)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), rb.width, rb.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&rb.rgb).map_err(|e| e.to_string())
}
