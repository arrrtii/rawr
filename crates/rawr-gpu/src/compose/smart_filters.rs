use super::blur::{gaussian_blur_rgba_f32, gaussian_blur_rgba16_f32};
use super::cpu_blend::{f32_to_u8, f32_to_u16, sample_bilinear_rgba8, sample_bilinear_rgba16};
use rawr_core::SmartFilter;
use rayon::prelude::*;

// ============================================================================
// Smart Filter Engine
// ============================================================================

/// Applies a non-destructive [`SmartFilter`] in-place to an `RGBA8` layer buffer.
pub fn apply_smart_filter(rgba: &mut [u8], width: u32, height: u32, filter: &SmartFilter) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return;
    }

    match *filter {
        SmartFilter::GaussianBlur { radius_px } => {
            if !radius_px.is_finite() || radius_px <= 0.1 {
                return;
            }
            let blurred = gaussian_blur_rgba_f32(rgba, w, h, radius_px, true);
            rgba.par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(dst, p)| {
                    let a = p[3].clamp(0.0, 1.0);
                    if a > 1e-5 {
                        dst[0] = f32_to_u8(p[0] / a);
                        dst[1] = f32_to_u8(p[1] / a);
                        dst[2] = f32_to_u8(p[2] / a);
                        dst[3] = f32_to_u8(a);
                    } else {
                        dst.copy_from_slice(&[0, 0, 0, 0]);
                    }
                });
        }
        SmartFilter::MotionBlur {
            radius_px,
            angle_deg,
        } => {
            if !radius_px.is_finite() || radius_px <= 0.1 {
                return;
            }
            let src = rgba.to_vec();
            let rad = angle_deg.to_radians();
            let dir_x = rad.cos();
            let dir_y = rad.sin();
            let r = radius_px.clamp(0.5, 256.0);
            let taps = (r.ceil() as i32 * 2 + 1).clamp(3, 65);
            let half = (taps - 1) as f32 * 0.5;
            let inv_w = 1.0 / width as f32;
            let inv_h = 1.0 / height as f32;

            rgba.par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    for x in 0..w {
                        let mut acc = [0.0f32; 4];
                        for t in 0..taps {
                            let off = (t as f32 - half) / half.max(1.0) * r;
                            let su = ((x as f32 + 0.5 + dir_x * off) * inv_w).clamp(0.0, 1.0);
                            let sv = ((y as f32 + 0.5 + dir_y * off) * inv_h).clamp(0.0, 1.0);
                            let s = sample_bilinear_rgba8(&src, width, height, su, sv);
                            acc[0] += s[0] * s[3];
                            acc[1] += s[1] * s[3];
                            acc[2] += s[2] * s[3];
                            acc[3] += s[3];
                        }
                        let inv_t = 1.0 / taps as f32;
                        let a = (acc[3] * inv_t).clamp(0.0, 1.0);
                        let px = x * 4;
                        if a > 1e-5 {
                            out_row[px] = f32_to_u8((acc[0] * inv_t) / a);
                            out_row[px + 1] = f32_to_u8((acc[1] * inv_t) / a);
                            out_row[px + 2] = f32_to_u8((acc[2] * inv_t) / a);
                            out_row[px + 3] = f32_to_u8(a);
                        } else {
                            out_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                });
        }
        SmartFilter::RadialBlur {
            strength,
            center_uv,
        } => {
            if !strength.is_finite() || strength <= 1e-4 {
                return;
            }
            let src = rgba.to_vec();
            let s_clamped = strength.clamp(0.0, 1.0);
            let taps = 17usize;
            let max_zoom = 0.22 * s_clamped;

            rgba.par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let v = (y as f32 + 0.5) / height as f32;
                    let dv = v - center_uv[1];
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / width as f32;
                        let du = u - center_uv[0];
                        let mut acc = [0.0f32; 4];
                        for t in 0..taps {
                            let frac = t as f32 / (taps - 1) as f32;
                            let su = (u - du * (frac * max_zoom)).clamp(0.0, 1.0);
                            let sv = (v - dv * (frac * max_zoom)).clamp(0.0, 1.0);
                            let s = sample_bilinear_rgba8(&src, width, height, su, sv);
                            acc[0] += s[0] * s[3];
                            acc[1] += s[1] * s[3];
                            acc[2] += s[2] * s[3];
                            acc[3] += s[3];
                        }
                        let inv_t = 1.0 / taps as f32;
                        let a = (acc[3] * inv_t).clamp(0.0, 1.0);
                        let px = x * 4;
                        if a > 1e-5 {
                            out_row[px] = f32_to_u8((acc[0] * inv_t) / a);
                            out_row[px + 1] = f32_to_u8((acc[1] * inv_t) / a);
                            out_row[px + 2] = f32_to_u8((acc[2] * inv_t) / a);
                            out_row[px + 3] = f32_to_u8(a);
                        } else {
                            out_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                });
        }
        SmartFilter::HighPass { radius_px } => {
            let r = radius_px.clamp(0.25, 250.0);
            let blurred = gaussian_blur_rgba_f32(rgba, w, h, r, false);
            rgba.par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(px, blur)| {
                    for c in 0..3 {
                        let orig = f32::from(px[c]) / 255.0;
                        px[c] = f32_to_u8(0.5 + (orig - blur[c]));
                    }
                });
        }
        SmartFilter::UnsharpMask {
            amount,
            radius_px,
            threshold,
        } => {
            if !amount.is_finite() || amount.abs() <= 1e-5 || radius_px <= 0.1 {
                return;
            }
            let r = radius_px.clamp(0.25, 250.0);
            let thr = threshold.clamp(0.0, 1.0);
            let blurred = gaussian_blur_rgba_f32(rgba, w, h, r, false);
            rgba.par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(px, blur)| {
                    for c in 0..3 {
                        let orig = f32::from(px[c]) / 255.0;
                        let diff = orig - blur[c];
                        if diff.abs() >= thr {
                            px[c] = f32_to_u8(orig + amount * diff);
                        }
                    }
                });
        }
        SmartFilter::SurfaceBlur {
            radius_px,
            threshold,
        } => {
            if !radius_px.is_finite() || radius_px <= 0.25 {
                return;
            }
            let src = rgba.to_vec();
            let rad_f = radius_px.clamp(1.0, 48.0);
            let step = (rad_f / 6.0).ceil().max(1.0) as i32;
            let k_rad = (rad_f / step as f32).round().clamp(1.0, 6.0) as i32;
            let sigma_s = (rad_f * 0.65).max(0.5);
            let inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
            let sigma_r = threshold.clamp(0.01, 1.0);
            let inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r);
            let wi = w as i32;
            let hi = h as i32;

            rgba.par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let yi = y as i32;
                    for x in 0..w {
                        let xi = x as i32;
                        let c_idx = (y * w + x) * 4;
                        let cr = f32::from(src[c_idx]) / 255.0;
                        let cg = f32::from(src[c_idx + 1]) / 255.0;
                        let cb = f32::from(src[c_idx + 2]) / 255.0;

                        let mut sum = [0.0f32; 3];
                        let mut w_sum = 0.0f32;

                        for ky in -k_rad..=k_rad {
                            let dy = ky * step;
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let dy2 = (dy * dy) as f32;
                            for kx in -k_rad..=k_rad {
                                let dx = kx * step;
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let n_idx = (ny * w + nx) * 4;
                                let nr = f32::from(src[n_idx]) / 255.0;
                                let ng = f32::from(src[n_idx + 1]) / 255.0;
                                let nb = f32::from(src[n_idx + 2]) / 255.0;

                                let dist2 =
                                    (nr - cr).powi(2) + (ng - cg).powi(2) + (nb - cb).powi(2);
                                let sp = (-((dx * dx) as f32 + dy2) * inv_2s2).exp();
                                let rg = (-dist2 * inv_2r2).exp();
                                let wt = sp * rg;
                                sum[0] += nr * wt;
                                sum[1] += ng * wt;
                                sum[2] += nb * wt;
                                w_sum += wt;
                            }
                        }

                        let px = x * 4;
                        let inv_w = 1.0 / w_sum.max(1e-6);
                        out_row[px] = f32_to_u8(sum[0] * inv_w);
                        out_row[px + 1] = f32_to_u8(sum[1] * inv_w);
                        out_row[px + 2] = f32_to_u8(sum[2] * inv_w);
                        out_row[px + 3] = src[c_idx + 3];
                    }
                });
        }
    }
}

/// Applies a non-destructive [`SmartFilter`] natively in 16-bit (`f32` -> `u16`) precision.
pub(super) fn apply_smart_filter_rgba16(
    rgba16: &mut [u16],
    width: u32,
    height: u32,
    filter: &SmartFilter,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba16.len() != w * h * 4 {
        return;
    }

    match *filter {
        SmartFilter::GaussianBlur { radius_px } => {
            if !radius_px.is_finite() || radius_px <= 0.1 {
                return;
            }
            let blurred = gaussian_blur_rgba16_f32(rgba16, w, h, radius_px, true);
            rgba16
                .par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(dst, p)| {
                    let a = p[3].clamp(0.0, 1.0);
                    if a > 1e-5 {
                        dst[0] = f32_to_u16(p[0] / a);
                        dst[1] = f32_to_u16(p[1] / a);
                        dst[2] = f32_to_u16(p[2] / a);
                        dst[3] = f32_to_u16(a);
                    } else {
                        dst.copy_from_slice(&[0, 0, 0, 0]);
                    }
                });
        }
        SmartFilter::MotionBlur {
            radius_px,
            angle_deg,
        } => {
            if !radius_px.is_finite() || radius_px <= 0.1 {
                return;
            }
            let src = rgba16.to_vec();
            let rad = angle_deg.to_radians();
            let dir_x = rad.cos();
            let dir_y = rad.sin();
            let r = radius_px.clamp(0.5, 256.0);
            let taps = (r.ceil() as i32 * 2 + 1).clamp(3, 65);
            let half = (taps - 1) as f32 * 0.5;
            let inv_w = 1.0 / width as f32;
            let inv_h = 1.0 / height as f32;

            rgba16
                .par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    for x in 0..w {
                        let mut acc = [0.0f32; 4];
                        for t in 0..taps {
                            let off = (t as f32 - half) / half.max(1.0) * r;
                            let su = ((x as f32 + 0.5 + dir_x * off) * inv_w).clamp(0.0, 1.0);
                            let sv = ((y as f32 + 0.5 + dir_y * off) * inv_h).clamp(0.0, 1.0);
                            let s = sample_bilinear_rgba16(&src, width, height, su, sv);
                            acc[0] += s[0] * s[3];
                            acc[1] += s[1] * s[3];
                            acc[2] += s[2] * s[3];
                            acc[3] += s[3];
                        }
                        let inv_t = 1.0 / taps as f32;
                        let a = (acc[3] * inv_t).clamp(0.0, 1.0);
                        let px = x * 4;
                        if a > 1e-5 {
                            out_row[px] = f32_to_u16((acc[0] * inv_t) / a);
                            out_row[px + 1] = f32_to_u16((acc[1] * inv_t) / a);
                            out_row[px + 2] = f32_to_u16((acc[2] * inv_t) / a);
                            out_row[px + 3] = f32_to_u16(a);
                        } else {
                            out_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                });
        }
        SmartFilter::RadialBlur {
            strength,
            center_uv,
        } => {
            if !strength.is_finite() || strength <= 1e-4 {
                return;
            }
            let src = rgba16.to_vec();
            let s_clamped = strength.clamp(0.0, 1.0);
            let taps = 17usize;
            let max_zoom = 0.22 * s_clamped;

            rgba16
                .par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let v = (y as f32 + 0.5) / height as f32;
                    let dv = v - center_uv[1];
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / width as f32;
                        let du = u - center_uv[0];
                        let mut acc = [0.0f32; 4];
                        for t in 0..taps {
                            let frac = t as f32 / (taps - 1) as f32;
                            let su = (u - du * (frac * max_zoom)).clamp(0.0, 1.0);
                            let sv = (v - dv * (frac * max_zoom)).clamp(0.0, 1.0);
                            let s = sample_bilinear_rgba16(&src, width, height, su, sv);
                            acc[0] += s[0] * s[3];
                            acc[1] += s[1] * s[3];
                            acc[2] += s[2] * s[3];
                            acc[3] += s[3];
                        }
                        let inv_t = 1.0 / taps as f32;
                        let a = (acc[3] * inv_t).clamp(0.0, 1.0);
                        let px = x * 4;
                        if a > 1e-5 {
                            out_row[px] = f32_to_u16((acc[0] * inv_t) / a);
                            out_row[px + 1] = f32_to_u16((acc[1] * inv_t) / a);
                            out_row[px + 2] = f32_to_u16((acc[2] * inv_t) / a);
                            out_row[px + 3] = f32_to_u16(a);
                        } else {
                            out_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                });
        }
        SmartFilter::HighPass { radius_px } => {
            let r = radius_px.clamp(0.25, 250.0);
            let blurred = gaussian_blur_rgba16_f32(rgba16, w, h, r, false);
            rgba16
                .par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(px, blur)| {
                    for c in 0..3 {
                        let orig = f32::from(px[c]) / 65_535.0;
                        px[c] = f32_to_u16(0.5 + (orig - blur[c]));
                    }
                });
        }
        SmartFilter::UnsharpMask {
            amount,
            radius_px,
            threshold,
        } => {
            if !amount.is_finite() || amount.abs() <= 1e-5 || radius_px <= 0.1 {
                return;
            }
            let r = radius_px.clamp(0.25, 250.0);
            let thr = threshold.clamp(0.0, 1.0);
            let blurred = gaussian_blur_rgba16_f32(rgba16, w, h, r, false);
            rgba16
                .par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(px, blur)| {
                    for c in 0..3 {
                        let orig = f32::from(px[c]) / 65_535.0;
                        let diff = orig - blur[c];
                        if diff.abs() >= thr {
                            px[c] = f32_to_u16(orig + amount * diff);
                        }
                    }
                });
        }
        SmartFilter::SurfaceBlur {
            radius_px,
            threshold,
        } => {
            if !radius_px.is_finite() || radius_px <= 0.25 {
                return;
            }
            let src = rgba16.to_vec();
            let rad_f = radius_px.clamp(1.0, 48.0);
            let step = (rad_f / 6.0).ceil().max(1.0) as i32;
            let k_rad = (rad_f / step as f32).round().clamp(1.0, 6.0) as i32;
            let sigma_s = (rad_f * 0.65).max(0.5);
            let inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
            let sigma_r = threshold.clamp(0.01, 1.0);
            let inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r);
            let wi = w as i32;
            let hi = h as i32;

            rgba16
                .par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let yi = y as i32;
                    for x in 0..w {
                        let xi = x as i32;
                        let c_idx = (y * w + x) * 4;
                        let cr = f32::from(src[c_idx]) / 65_535.0;
                        let cg = f32::from(src[c_idx + 1]) / 65_535.0;
                        let cb = f32::from(src[c_idx + 2]) / 65_535.0;

                        let mut sum = [0.0f32; 3];
                        let mut w_sum = 0.0f32;

                        for ky in -k_rad..=k_rad {
                            let dy = ky * step;
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let dy2 = (dy * dy) as f32;
                            for kx in -k_rad..=k_rad {
                                let dx = kx * step;
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let n_idx = (ny * w + nx) * 4;
                                let nr = f32::from(src[n_idx]) / 65_535.0;
                                let ng = f32::from(src[n_idx + 1]) / 65_535.0;
                                let nb = f32::from(src[n_idx + 2]) / 65_535.0;

                                let dist2 =
                                    (nr - cr).powi(2) + (ng - cg).powi(2) + (nb - cb).powi(2);
                                let sp = (-((dx * dx) as f32 + dy2) * inv_2s2).exp();
                                let rg = (-dist2 * inv_2r2).exp();
                                let wt = sp * rg;
                                sum[0] += nr * wt;
                                sum[1] += ng * wt;
                                sum[2] += nb * wt;
                                w_sum += wt;
                            }
                        }

                        let px = x * 4;
                        let inv_w = 1.0 / w_sum.max(1e-6);
                        out_row[px] = f32_to_u16(sum[0] * inv_w);
                        out_row[px + 1] = f32_to_u16(sum[1] * inv_w);
                        out_row[px + 2] = f32_to_u16(sum[2] * inv_w);
                        out_row[px + 3] = src[c_idx + 3];
                    }
                });
        }
    }
}
