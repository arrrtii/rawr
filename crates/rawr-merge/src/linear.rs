//! Common Linear Rec.2020 preparation and half-float packing utilities.

use crate::MergeError;
use half::f16;
use rawr_color::{Mat3, REC2020_TO_XYZ_D65};
use rawr_core::{CfaPattern, PhotoMetadata};
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;

/// Maximum finite IEEE-754 `f16` value (`65504.0`).
const MAX_FINITE_F16: f32 = 65504.0;

/// Unbounded Linear Rec.2020 floating-point frame used as the common working
/// representation for HDR bracket merging and panorama stitching.
#[derive(Debug, Clone)]
pub struct LinearFrame {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` Linear Rec.2020 `[R, G, B]` pixels.
    pub rgb: Vec<[f32; 3]>,
}

/// Computes Rec.2020 relative luminance (`Y` row of [`REC2020_TO_XYZ_D65`]).
#[inline]
pub fn rec2020_luminance(rgb: [f32; 3]) -> f32 {
    let y = REC2020_TO_XYZ_D65.0[1];
    (y[0] * rgb[0] + y[1] * rgb[1] + y[2] * rgb[2]).max(0.0)
}

impl LinearFrame {
    /// Creates a zero-initialized Linear Rec.2020 frame.
    pub fn zeros(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgb: vec![[0.0; 3]; (width as usize) * (height as usize)],
        }
    }

    /// Converts any [`DecodedImage`] (`RawMosaic` Bayer/X-Trans or `LinearRec2020F16`)
    /// into a demosaiced Linear Rec.2020 [`LinearFrame`] in parallel.
    pub fn from_decoded(image: &DecodedImage) -> Result<Self, MergeError> {
        Self::from_decoded_indexed(image, 0)
    }

    pub(crate) fn from_decoded_indexed(
        image: &DecodedImage,
        frame_index: usize,
    ) -> Result<Self, MergeError> {
        let w = image.width as usize;
        let h = image.height as usize;
        let pixel_count = w * h;

        match &image.pixels {
            DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
                let expected = pixel_count * 4;
                if rgba_f16.len() != expected {
                    return Err(MergeError::InvalidPixelBuffer {
                        index: frame_index,
                        expected,
                        actual: rgba_f16.len(),
                    });
                }

                let rgb: Vec<[f32; 3]> = rgba_f16
                    .par_chunks_exact(4)
                    .map(|px| {
                        [
                            sanitize_channel(f16::from_bits(px[0]).to_f32()),
                            sanitize_channel(f16::from_bits(px[1]).to_f32()),
                            sanitize_channel(f16::from_bits(px[2]).to_f32()),
                        ]
                    })
                    .collect();

                Ok(Self {
                    width: image.width,
                    height: image.height,
                    rgb,
                })
            }
            DecodedPixels::RawMosaic {
                samples,
                cfa,
                black_level,
                white_level,
                wb_coeffs,
                cam_to_rec2020,
            } => {
                if samples.len() != pixel_count {
                    return Err(MergeError::InvalidPixelBuffer {
                        index: frame_index,
                        expected: pixel_count,
                        actual: samples.len(),
                    });
                }
                let rgb = demosaic_raw_to_rec2020(
                    samples,
                    w,
                    h,
                    cfa,
                    *black_level,
                    *white_level,
                    *wb_coeffs,
                    *cam_to_rec2020,
                );
                Ok(Self {
                    width: image.width,
                    height: image.height,
                    rgb,
                })
            }
        }
    }

    /// Packs this Linear Rec.2020 frame into a GPU-ready [`DecodedImage`] using
    /// [`DecodedPixels::LinearRec2020F16`], preserving `> 1.0` HDR highlight headroom.
    pub fn to_decoded(&self, mut metadata: PhotoMetadata) -> DecodedImage {
        let one_f16 = f16::from_f32(1.0).to_bits();
        let mut rgba_f16 = vec![0u16; self.rgb.len() * 4];

        rgba_f16
            .par_chunks_exact_mut(4)
            .zip(self.rgb.par_iter())
            .for_each(|(dst, &[r, g, b])| {
                dst[0] = f16::from_f32(clamp_f16_channel(r)).to_bits();
                dst[1] = f16::from_f32(clamp_f16_channel(g)).to_bits();
                dst[2] = f16::from_f32(clamp_f16_channel(b)).to_bits();
                dst[3] = one_f16;
            });

        metadata.width = self.width;
        metadata.height = self.height;
        metadata.bit_depth = 16;
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();

        DecodedImage {
            width: self.width,
            height: self.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        }
    }

    /// Computes a full-resolution Rec.2020 luminance buffer in parallel.
    pub fn luminance(&self) -> Vec<f32> {
        self.rgb
            .par_iter()
            .map(|&px| rec2020_luminance(px))
            .collect()
    }

    /// Returns the pixel at `(x, y)` without bounds checking beyond slice indexing.
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> [f32; 3] {
        self.rgb[(y as usize) * (self.width as usize) + (x as usize)]
    }

    /// Samples the frame at `(x, y)` using bilinear interpolation.
    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> [f32; 3] {
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let cx = x.clamp(0.0, max_x);
        let cy = y.clamp(0.0, max_y);

        let x0 = cx.floor() as u32;
        let y0 = cy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);

        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;

        let p00 = self.get(x0, y0);
        let p10 = self.get(x1, y0);
        let p01 = self.get(x0, y1);
        let p11 = self.get(x1, y1);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

        [
            p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
            p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
            p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        ]
    }
}

#[inline]
fn sanitize_channel(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
fn clamp_f16_channel(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, MAX_FINITE_F16)
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn demosaic_raw_to_rec2020(
    samples: &[u16],
    w: usize,
    h: usize,
    cfa: &CfaPattern,
    black_level: [f32; 4],
    white_level: [f32; 4],
    wb_coeffs: [f32; 4],
    cam_to_rec2020: Mat3,
) -> Vec<[f32; 3]> {
    if w == 0 || h == 0 {
        return Vec::new();
    }

    // Step 1: Normalize black/white levels and apply camera white balance in mosaic domain
    // so neutral areas are flat across R/G/B prior to spatial interpolation.
    let mut plane = vec![0.0f32; w * h];
    plane
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &samples[y * w..(y + 1) * w];
            for x in 0..w {
                let c = (cfa.color_at(x, y) as usize).min(2);
                let bl = black_level[c];
                let wl = white_level[c].max(bl + 1.0);
                let norm = ((src_row[x] as f32 - bl) / (wl - bl)).max(0.0);
                dst_row[x] = norm * wb_coeffs[c];
            }
        });

    // Step 2: CFA demosaicing -> Camera RGB -> Linear Rec.2020.
    let mut rgb = vec![[0.0f32; 3]; w * h];
    match cfa {
        CfaPattern::Bayer2x2(_) => {
            rgb.par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let cam_rgb = demosaic_bayer_mhc(&plane, w, h, cfa, x, y);
                        let rec = cam_to_rec2020.mul_vec(cam_rgb);
                        *dst = [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)];
                    }
                });
        }
        CfaPattern::XTrans6x6(_) => {
            rgb.par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let cam_rgb = demosaic_xtrans_3x3(&plane, w, h, cfa, x, y);
                        let rec = cam_to_rec2020.mul_vec(cam_rgb);
                        *dst = [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)];
                    }
                });
        }
        CfaPattern::LinearRgb => {
            rgb.par_iter_mut()
                .zip(plane.par_iter())
                .for_each(|(dst, &v)| {
                    let rec = cam_to_rec2020.mul_vec([v, v, v]);
                    *dst = [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)];
                });
        }
    }
    rgb
}

/// Parity-preserving border reflection for Bayer CFA coordinates (`x & 1` / `y & 1` invariant).
#[inline]
fn mirror_coord(mut idx: isize, extent: usize) -> usize {
    if extent <= 1 {
        return 0;
    }
    let period = 2 * (extent as isize - 1);
    idx = idx.abs() % period;
    if idx < extent as isize {
        idx as usize
    } else {
        (period - idx) as usize
    }
}

#[inline]
fn sample_mirrored(plane: &[f32], w: usize, h: usize, x: isize, y: isize) -> f32 {
    let sx = mirror_coord(x, w);
    let sy = mirror_coord(y, h);
    plane[sy * w + sx]
}

/// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear demosaicing for any 2x2 Bayer CFA.
#[inline]
fn demosaic_bayer_mhc(
    plane: &[f32],
    w: usize,
    h: usize,
    cfa: &CfaPattern,
    x: usize,
    y: usize,
) -> [f32; 3] {
    let ix = x as isize;
    let iy = y as isize;
    let s = |dx: isize, dy: isize| sample_mirrored(plane, w, h, ix + dx, iy + dy);

    let c = s(0, 0);
    let t = s(0, -1);
    let b = s(0, 1);
    let l = s(-1, 0);
    let r = s(1, 0);
    let tl = s(-1, -1);
    let tr = s(1, -1);
    let bl = s(-1, 1);
    let br = s(1, 1);
    let t2 = s(0, -2);
    let b2 = s(0, 2);
    let l2 = s(-2, 0);
    let r2 = s(2, 0);

    let color = cfa.color_at(x, y);
    let mut out = [0.0f32; 3];

    if color == 1 {
        // Green site: identify whether horizontal neighbors are Red (0) or Blue (2).
        let h_color = (cfa.color_at(x ^ 1, y) as usize).min(2);
        let v_color = 2 - h_color;
        let horiz =
            (5.0 * c + 4.0 * (l + r) - (tl + tr + bl + br) - (l2 + r2) + 0.5 * (t2 + b2)) * 0.125;
        let vert =
            (5.0 * c + 4.0 * (t + b) - (tl + tr + bl + br) - (t2 + b2) + 0.5 * (l2 + r2)) * 0.125;
        out[1] = c;
        out[h_color] = horiz.max(0.0);
        out[v_color] = vert.max(0.0);
    } else {
        // Red (0) or Blue (2) site.
        let self_c = (color as usize).min(2);
        let opp_c = 2 - self_c;
        let g = (4.0 * c + 2.0 * (t + b + l + r) - (t2 + b2 + l2 + r2)) * 0.125;
        let opp = (6.0 * c + 2.0 * (tl + tr + bl + br) - 1.5 * (t2 + b2 + l2 + r2)) * 0.125;
        out[self_c] = c;
        out[1] = g.max(0.0);
        out[opp_c] = opp.max(0.0);
    }

    out
}

/// Distance-weighted demosaicing for Fujifilm 6x6 X-Trans sensors (3x3 interior,
/// expanding to 5x5 at image corners where a clamped 3x3 may omit a channel).
#[inline]
fn demosaic_xtrans_3x3(
    plane: &[f32],
    w: usize,
    h: usize,
    cfa: &CfaPattern,
    x: usize,
    y: usize,
) -> [f32; 3] {
    let center_c = (cfa.color_at(x, y) as usize).min(2);
    let ix = x as isize;
    let iy = y as isize;

    let accumulate = |radius: isize| -> ([f32; 3], [f32; 3]) {
        let mut sums = [0.0f32; 3];
        let mut weights = [0.0f32; 3];
        for dy in -radius..=radius {
            let sy = (iy + dy).clamp(0, (h as isize) - 1) as usize;
            for dx in -radius..=radius {
                let sx = (ix + dx).clamp(0, (w as isize) - 1) as usize;
                let c = (cfa.color_at(sx, sy) as usize).min(2);
                let d2 = (dx * dx + dy * dy) as f32;
                let w_dist = 1.0 / (d2 + 0.5);
                sums[c] += plane[sy * w + sx] * w_dist;
                weights[c] += w_dist;
            }
        }
        (sums, weights)
    };

    let (mut sums, mut weights) = accumulate(1);
    if weights[0] == 0.0 || weights[1] == 0.0 || weights[2] == 0.0 {
        let (s2, w2) = accumulate(2);
        for c in 0..3 {
            if weights[c] == 0.0 {
                sums[c] = s2[c];
                weights[c] = w2[c];
            }
        }
    }

    let mut out = [
        if weights[0] > 0.0 {
            sums[0] / weights[0]
        } else {
            0.0
        },
        if weights[1] > 0.0 {
            sums[1] / weights[1]
        } else {
            0.0
        },
        if weights[2] > 0.0 {
            sums[2] / weights[2]
        } else {
            0.0
        },
    ];
    out[center_c] = plane[y * w + x];
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_decode::generate_synthetic_bayer_raw;

    #[test]
    fn bayer_and_xtrans_convert_to_linear_rec2020_and_preserve_hdr_headroom() {
        let bayer = generate_synthetic_bayer_raw(96, 64);
        let lin = LinearFrame::from_decoded(&bayer).unwrap();
        assert_eq!(lin.width, 96);
        assert_eq!(lin.height, 64);
        assert_eq!(lin.rgb.len(), 96 * 64);

        // Verify HDR > 1.0 roundtrips cleanly through LinearRec2020F16
        let mut hdr = LinearFrame::zeros(8, 8);
        hdr.rgb[0] = [4.5, 2.25, 1.5];
        let packed = hdr.to_decoded(PhotoMetadata::default());
        let unpacked = LinearFrame::from_decoded(&packed).unwrap();
        assert!((unpacked.rgb[0][0] - 4.5).abs() < 1e-2);
        assert!((unpacked.rgb[0][1] - 2.25).abs() < 1e-2);
        assert!((unpacked.rgb[0][2] - 1.5).abs() < 1e-2);

        // Verify X-Trans 6x6 uniform flat field demosaics accurately
        #[rustfmt::skip]
        let xtrans = CfaPattern::XTrans6x6(vec![
            1, 2, 0, 1, 0, 2,
            0, 1, 1, 2, 1, 1,
            2, 1, 1, 0, 1, 1,
            1, 0, 2, 1, 2, 0,
            2, 1, 1, 0, 1, 1,
            0, 1, 1, 2, 1, 1,
        ]);
        let raw_xtrans = DecodedImage {
            width: 12,
            height: 12,
            pixels: DecodedPixels::RawMosaic {
                samples: vec![8512; 144],
                cfa: xtrans,
                black_level: [512.0; 4],
                white_level: [16512.0; 4],
                wb_coeffs: [1.0; 4],
                cam_to_rec2020: Mat3::IDENTITY,
            },
            metadata: PhotoMetadata::default(),
        };
        let xlin = LinearFrame::from_decoded(&raw_xtrans).unwrap();
        for px in &xlin.rgb {
            for &c in px {
                assert!(
                    (c - 0.5).abs() < 1e-3,
                    "expected 0.5 neutral flat field, got {px:?}"
                );
            }
        }
    }

    #[test]
    fn bayer_mhc_border_reflection_preserves_exact_uniform_color_without_edge_tint() {
        let w = 16usize;
        let h = 16usize;
        let target = [0.80f32, 0.30f32, 0.15f32];
        let black = 512.0f32;
        let white = 16512.0f32;
        let span = white - black;

        for pattern in [
            [0u8, 1, 1, 2], // RGGB
            [1u8, 0, 2, 1], // GRBG
            [1u8, 2, 0, 1], // GBRG
            [2u8, 1, 1, 0], // BGGR
        ] {
            let cfa = CfaPattern::Bayer2x2(pattern);
            let mut samples = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    let c = (cfa.color_at(x, y) as usize).min(2);
                    samples[y * w + x] = (black + target[c] * span).round() as u16;
                }
            }

            let raw = DecodedImage {
                width: w as u32,
                height: h as u32,
                pixels: DecodedPixels::RawMosaic {
                    samples,
                    cfa,
                    black_level: [black; 4],
                    white_level: [white; 4],
                    wb_coeffs: [1.0; 4],
                    cam_to_rec2020: Mat3::IDENTITY,
                },
                metadata: PhotoMetadata::default(),
            };

            let lin = LinearFrame::from_decoded(&raw).unwrap();
            for y in 0..h {
                for x in 0..w {
                    let px = lin.rgb[y * w + x];
                    for c in 0..3 {
                        assert!(
                            (px[c] - target[c]).abs() < 1e-4,
                            "pattern={pattern:?} border/interior mismatch at ({x}, {y}) ch {c}: got {:?}, expected {target:?}",
                            px
                        );
                    }
                }
            }
        }
    }
}
