//! GF textures.
//!
//! Header (little endian): u32 format, i32 width, i32 height, u8 channels,
//! u8 mipmap count (0 = just the base image), u8 run marker.
//!
//! The pixel data is run-length encoded as one stream: a byte equal to the run
//! marker is followed by a value and a count (count copies of value); any other
//! byte is a literal. Decoded, it holds one plane per channel, each plane with
//! all mip levels in a row (largest first). Channels are stored blue, green,
//! red(, alpha) for the 8-bit formats; the 16-bit formats split each pixel into
//! a low-byte and a high-byte plane.
//!
//! Rows are stored bottom-up (OpenGL order). [`decode`] returns them top-down,
//! so texture coordinates from the game's meshes need `v' = 1 - v`.

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GfFormat {
    /// 8-bit B, G, R planes.
    Rgb888,
    /// 8-bit B, G, R, A planes.
    Argb8888,
    /// 16-bit 5:6:5.
    Rgb565,
    /// 16-bit 4:4:4:4 with alpha.
    Argb4444,
}

impl GfFormat {
    fn from_header(format: u32, channels: u8) -> Result<Self> {
        Ok(match (format, channels) {
            (888, 3) => Self::Rgb888,
            (8888, 4) => Self::Argb8888,
            (565, 2) => Self::Rgb565,
            (4444, 2) => Self::Argb4444,
            _ => return Err(Error::Format(format!("unknown GF format {format} with {channels} channels"))),
        })
    }

    pub fn has_alpha(self) -> bool {
        matches!(self, Self::Argb8888 | Self::Argb4444)
    }
}

/// One mip level, RGBA8 (straight alpha), row by row from the top.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct GfTexture {
    pub format: GfFormat,
    /// Mip levels, the full-size image first.
    pub mips: Vec<Image>,
}

impl GfTexture {
    pub fn width(&self) -> u32 {
        self.mips[0].width
    }
    pub fn height(&self) -> u32 {
        self.mips[0].height
    }
}

/// Reads just the header: (format, width, height, mip levels).
pub fn peek(raw: &[u8]) -> Result<(GfFormat, u32, u32, u32)> {
    let h = header(raw)?;
    Ok((h.format, h.width, h.height, h.levels))
}

struct Header {
    format: GfFormat,
    width: u32,
    height: u32,
    channels: usize,
    levels: u32,
    marker: u8,
}

fn header(raw: &[u8]) -> Result<Header> {
    if raw.len() < 15 {
        return Err(Error::Format("GF file too short".into()));
    }
    let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let channels = raw[12];
    let format = GfFormat::from_header(u32_at(0), channels)?;
    let (width, height) = (u32_at(4), u32_at(8));
    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return Err(Error::Format(format!("bad GF size {width}x{height}")));
    }
    Ok(Header { format, width, height, channels: channels as usize, levels: raw[13].max(1) as u32, marker: raw[14] })
}

pub fn decode(raw: &[u8]) -> Result<GfTexture> {
    let h = header(raw)?;
    let sizes: Vec<(u32, u32)> =
        (0..h.levels).map(|m| ((h.width >> m).max(1), (h.height >> m).max(1))).collect();
    let plane_len: usize = sizes.iter().map(|&(w, h)| (w * h) as usize).sum();

    // run-length decode all planes
    let mut planes = vec![0u8; plane_len * h.channels];
    let mut out = 0;
    let mut p = 15;
    while out < planes.len() && p < raw.len() {
        let b = raw[p];
        p += 1;
        if b == h.marker {
            if p + 2 > raw.len() {
                break;
            }
            let (value, count) = (raw[p], raw[p + 1] as usize);
            p += 2;
            let end = (out + count).min(planes.len()); // the last run may overshoot
            planes[out..end].fill(value);
            out = end;
        } else {
            planes[out] = b;
            out += 1;
        }
    }
    // some of the game's files stop short by less than one run: the encoder did not
    // write its final run. Continue the last value for those bytes.
    if out < planes.len() {
        if planes.len() - out > 255 || out == 0 {
            return Err(Error::Format(format!("GF data ends early ({out} of {} bytes)", planes.len())));
        }
        let last = planes[out - 1];
        planes[out..].fill(last);
    }

    let plane = |c: usize| &planes[c * plane_len..(c + 1) * plane_len];
    let mut mips = Vec::with_capacity(sizes.len());
    let mut start = 0;
    for &(w, hgt) in &sizes {
        let n = (w * hgt) as usize;
        let mut rgba = vec![0u8; n * 4];
        for i in 0..n {
            let px = &mut rgba[i * 4..i * 4 + 4];
            let at = start + i;
            match h.format {
                GfFormat::Rgb888 | GfFormat::Argb8888 => {
                    px[0] = plane(2)[at];
                    px[1] = plane(1)[at];
                    px[2] = plane(0)[at];
                    px[3] = if h.channels == 4 { plane(3)[at] } else { 255 };
                }
                GfFormat::Rgb565 => {
                    let v = plane(0)[at] as u16 | (plane(1)[at] as u16) << 8;
                    px[0] = expand(v >> 11, 5);
                    px[1] = expand(v >> 5 & 0x3f, 6);
                    px[2] = expand(v & 0x1f, 5);
                    px[3] = 255;
                }
                GfFormat::Argb4444 => {
                    let v = plane(0)[at] as u16 | (plane(1)[at] as u16) << 8;
                    px[0] = expand(v >> 8 & 0xf, 4);
                    px[1] = expand(v >> 4 & 0xf, 4);
                    px[2] = expand(v & 0xf, 4);
                    px[3] = expand(v >> 12, 4);
                }
            }
        }
        start += n;
        flip_rows(&mut rgba, w as usize * 4);
        mips.push(Image { width: w, height: hgt, rgba });
    }
    Ok(GfTexture { format: h.format, mips })
}

/// Reverses the row order in place (bottom-up to top-down).
fn flip_rows(pixels: &mut [u8], stride: usize) {
    let rows = pixels.len() / stride;
    for y in 0..rows / 2 {
        let (top, bottom) = pixels.split_at_mut((rows - 1 - y) * stride);
        top[y * stride..(y + 1) * stride].swap_with_slice(&mut bottom[..stride]);
    }
}

/// Expands an n-bit channel to 8 bits (replicating the top bits).
fn expand(v: u16, bits: u32) -> u8 {
    let v = v as u32;
    ((v << (8 - bits)) | (v >> (2 * bits).saturating_sub(8))) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes planes the way the game's files are laid out, for round trips.
    fn encode(format: u32, w: u32, h: u32, levels: u8, planes: &[u8], channels: u8) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&format.to_le_bytes());
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(&[channels, levels, 0xee]);
        let mut i = 0;
        while i < planes.len() {
            let run = planes[i..].iter().take(255).take_while(|&&b| b == planes[i]).count();
            if run > 3 || planes[i] == 0xee {
                v.extend_from_slice(&[0xee, planes[i], run as u8]);
                i += run;
            } else {
                v.push(planes[i]);
                i += 1;
            }
        }
        v
    }

    #[test]
    fn rgb888_planes_are_bgr() {
        // 2x1, no mips: B plane, G plane, R plane
        let raw = encode(888, 2, 1, 0, &[10, 11, 20, 21, 30, 31], 3);
        let t = decode(&raw).unwrap();
        assert_eq!(t.mips.len(), 1);
        assert_eq!(t.mips[0].rgba, vec![30, 20, 10, 255, 31, 21, 11, 255]);
    }

    #[test]
    fn mips_follow_each_other_in_a_plane() {
        // 2x2 with 2 levels: 5 pixels per plane
        let planes: Vec<u8> = (0..20).collect();
        let raw = encode(8888, 2, 2, 2, &planes, 4);
        let t = decode(&raw).unwrap();
        assert_eq!(t.mips.len(), 2);
        assert_eq!((t.mips[1].width, t.mips[1].height), (1, 1));
        // pixel 4 of each plane: B=4, G=9, R=14, A=19
        assert_eq!(t.mips[1].rgba, vec![14, 9, 4, 19]);
    }

    #[test]
    fn runs_and_marker_literals() {
        let planes = vec![0xee; 300]; // the marker value itself must go through a run
        let raw = encode(888, 10, 10, 0, &planes, 3);
        let t = decode(&raw).unwrap();
        assert!(t.mips[0].rgba.chunks(4).all(|p| p == [0xee, 0xee, 0xee, 255]));
    }

    #[test]
    fn rows_come_out_top_down() {
        // 1x3, stored bottom row first: B planes 1, 2, 3
        let planes = [1, 2, 3, 0, 0, 0, 0, 0, 0];
        let t = decode(&encode(888, 1, 3, 0, &planes, 3)).unwrap();
        let blue: Vec<u8> = t.mips[0].rgba.chunks(4).map(|p| p[2]).collect();
        assert_eq!(blue, vec![3, 2, 1]);
    }

    #[test]
    fn rgb565_white_and_red() {
        // pixel 0: 0xffff (white), pixel 1: 0xf800 (red); low-byte plane then high-byte plane
        let raw = encode(565, 2, 1, 0, &[0xff, 0x00, 0xff, 0xf8], 2);
        let t = decode(&raw).unwrap();
        assert_eq!(t.mips[0].rgba, vec![255, 255, 255, 255, 255, 0, 0, 255]);
    }
}
