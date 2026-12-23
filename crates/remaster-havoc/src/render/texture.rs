//! Textures on the GPU. The upload takes any texture format with its mip
//! levels as bytes, so compressed textures (a planned BC7 cache of reworked
//! PNGs) go through the same path as plain RGBA.
//!
//! The game's textures are drawn as stored, in gamma space, like the original
//! renderer did: the format is `Rgba8Unorm`, not the sRGB variant.

use egui_wgpu::wgpu;
use r3_data::gf::Image;

/// A texture ready for upload: its format and every mip level, largest first.
pub struct TextureData {
    pub format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    pub mips: Vec<Vec<u8>>,
    /// How the texture's alpha is used, from its pixels.
    pub alpha: AlphaUse,
    /// Maximum alpha byte across all texels of mip 0 (used to apply
    /// `Rayman3.exe`'s `op=8` `D3DRS_ALPHAREF = 0xC0` discard cleanly).
    pub max_alpha: u8,
}

/// What a texture's alpha channel holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaUse {
    /// Fully opaque.
    None,
    /// Mostly fully transparent or fully opaque pixels: cut-outs (leaves, fences).
    Cutout,
    /// Partly transparent pixels (glass, water, smoke).
    Blend,
}

impl TextureData {
    /// RGBA images; a single level gets a full mip chain made from it.
    pub fn from_images(mut images: Vec<Image>) -> Option<TextureData> {
        let first = images.first()?;
        let (width, height) = (first.width, first.height);
        if width == 0 || height == 0 {
            return None;
        }
        let (alpha, max_alpha) = alpha_use(first);
        let full_chain = 32 - width.max(height).leading_zeros() as usize;
        // a chain whose sizes don't halve correctly is rebuilt from the first level
        let consistent = images.iter().enumerate().all(|(i, m)| m.width == (width >> i).max(1) && m.height == (height >> i).max(1));
        if !consistent {
            images.truncate(1);
        }
        while images.len() < full_chain {
            let next = downsample(images.last().unwrap());
            images.push(next);
        }
        Some(TextureData {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width,
            height,
            mips: images.into_iter().map(|m| m.rgba).collect(),
            alpha,
            max_alpha,
        })
    }

    /// A 1×1 texture of one colour.
    pub fn solid(rgba: [u8; 4]) -> TextureData {
        TextureData { format: wgpu::TextureFormat::Rgba8Unorm, width: 1, height: 1, mips: vec![rgba.to_vec()], alpha: AlphaUse::None, max_alpha: rgba[3] }
    }

    /// The texture's average colour (over its full-size level), for RGBA data.
    pub fn average_color(&self) -> Option<[f32; 3]> {
        let first = self.mips.first()?;
        if self.format != wgpu::TextureFormat::Rgba8Unorm || first.len() < 4 {
            return None;
        }
        let mut sum = [0u64; 3];
        for px in first.chunks_exact(4) {
            for k in 0..3 {
                sum[k] += px[k] as u64;
            }
        }
        let n = (first.len() / 4) as f32 * 255.0;
        Some(sum.map(|s| s as f32 / n))
    }

    pub fn upload(&self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str) -> wgpu::Texture {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            mip_level_count: self.mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let (block_w, block_h) = self.format.block_dimensions();
        let block_size = self.format.block_copy_size(None).unwrap_or(4);
        for (level, bytes) in self.mips.iter().enumerate() {
            let w = (self.width >> level).max(1);
            let h = (self.height >> level).max(1);
            let blocks_x = w.div_ceil(block_w);
            let blocks_y = h.div_ceil(block_h);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(blocks_x * block_size), rows_per_image: Some(blocks_y) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        texture
    }

    /// Exact GPU byte footprint of this texture's full mip chain (works even after `mips` is cleared).
    pub fn gpu_bytes(&self) -> u64 {
        let (block_w, block_h) = self.format.block_dimensions();
        let block_size = self.format.block_copy_size(None).unwrap_or(4) as u64;
        let full_chain = (32 - self.width.max(self.height).max(1).leading_zeros()) as u32;
        let mut total = 0u64;
        for level in 0..full_chain {
            let w = (self.width >> level).max(1);
            let h = (self.height >> level).max(1);
            total += w.div_ceil(block_w) as u64 * h.div_ceil(block_h) as u64 * block_size;
        }
        total
    }
}

/// Halves an image with a 2×2 box filter (an odd last row or column is
/// averaged with what there is).
fn downsample(src: &Image) -> Image {
    let (w, h) = ((src.width / 2).max(1), (src.height / 2).max(1));
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 4];
            let mut n = 0;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = (x * 2 + dx, y * 2 + dy);
                if sx < src.width && sy < src.height {
                    let i = ((sy * src.width + sx) * 4) as usize;
                    for k in 0..4 {
                        sum[k] += src.rgba[i + k] as u32;
                    }
                    n += 1;
                }
            }
            let o = ((y * w + x) * 4) as usize;
            for k in 0..4 {
                rgba[o + k] = ((sum[k] + n / 2) / n) as u8;
            }
        }
    }
    Image { width: w, height: h, rgba }
}

fn alpha_use(image: &Image) -> (AlphaUse, u8) {
    let (mut partial, mut transparent, mut total) = (0usize, 0usize, 0usize);
    let mut max_alpha = 0u8;
    for &a in image.rgba.iter().skip(3).step_by(4) {
        total += 1;
        if a > max_alpha {
            max_alpha = a;
        }
        match a {
            255 => {}
            0..=15 => transparent += 1,
            240..=254 => {}
            _ => partial += 1,
        }
    }
    let use_kind = if partial == 0 && transparent == 0 {
        AlphaUse::None
    } else if partial * 10 < total.max(1) {
        // edges of cut-outs are partly transparent too; mostly hard alpha means cut-out
        AlphaUse::Cutout
    } else {
        AlphaUse::Blend
    };
    (use_kind, max_alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_chain_and_alpha() {
        let mut rgba = vec![255u8; 8 * 4 * 4];
        for px in rgba.chunks_mut(4).take(16) {
            px[3] = 0; // top half cut out
        }
        let t = TextureData::from_images(vec![Image { width: 8, height: 4, rgba }]).unwrap();
        assert_eq!(t.mips.len(), 4); // 8×4, 4×2, 2×1, 1×1
        assert_eq!(t.mips[3].len(), 4);
        assert_eq!(t.alpha, AlphaUse::Cutout);
        let soft = Image { width: 2, height: 2, rgba: [200, 200, 200, 128].repeat(4) };
        assert_eq!(TextureData::from_images(vec![soft]).unwrap().alpha, AlphaUse::Blend);
    }
}
