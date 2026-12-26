//! Unified 2D GPU optics displacement & vignetting field (`128 × 128`).
//!
//! Baking any optical profile (Lensfun, embedded RAW DNG/Sony/Fuji/Panasonic/Olympus,
//! or Adobe `.lcp`) onto a smooth `128 × 128` grid lets `shaders/optics_denoise.wgsl`
//! execute every distortion model, TCA model, fisheye projection, tangential warp,
//! decentered optical axis, auto-scaling, and 2D non-radial `GainMap` through one
//! single branchless shader path with `< 0.02 px` error on 6000 px frames.

/// Width of the 2D GPU optics lookup field texture.
pub const OPTICS_FIELD_W: u32 = 128;
/// Height of the 2D GPU optics lookup field texture.
pub const OPTICS_FIELD_H: u32 = 128;

/// Baked 2D optical correction field ready for `Rgba32Float` GPU texture upload.
///
/// Coordinates are stored as **UV delta offsets** relative to undistorted `src_uv`:
/// - `field_a[i] = [du_g, dv_g, du_r, dv_r]`
/// - `field_b[i] = [du_b, dv_b, vig_gain, 0.0]`
///
/// Storing deltas keeps `(0, 0, 0, 0)` as an exact no-op identity and preserves full
/// 32-bit float precision everywhere across the sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct OpticsField {
    pub width: u32,
    pub height: u32,
    pub is_identity: bool,
    pub has_warp: bool,
    pub has_tca: bool,
    pub has_vignette: bool,
    /// `[du_g, dv_g, du_r, dv_r]` in normalized UV units.
    pub field_a: Vec<[f32; 4]>,
    /// `[du_b, dv_b, vig_gain, 0.0]` where `vig_gain == 1.0` is neutral.
    pub field_b: Vec<[f32; 4]>,
}

impl OpticsField {
    /// Returns a neutral identity optics field (`du = dv = 0`, `vig_gain = 1.0`).
    pub fn identity() -> Self {
        let len = (OPTICS_FIELD_W * OPTICS_FIELD_H) as usize;
        Self {
            width: OPTICS_FIELD_W,
            height: OPTICS_FIELD_H,
            is_identity: true,
            has_warp: false,
            has_tca: false,
            has_vignette: false,
            field_a: vec![[0.0, 0.0, 0.0, 0.0]; len],
            field_b: vec![[0.0, 0.0, 1.0, 0.0]; len],
        }
    }

    /// Bakes a `128 × 128` GPU field from a per-point evaluator mapping output UV `(u, v) ∈ [0, 1]^2`
    /// to `(uv_r, uv_g, uv_b, vig_gain)`.
    pub fn bake<F>(mut eval: F) -> Self
    where
        F: FnMut(f64, f64) -> ([f64; 2], [f64; 2], [f64; 2], f64),
    {
        let w = OPTICS_FIELD_W;
        let h = OPTICS_FIELD_H;
        let len = (w * h) as usize;
        let mut field_a = Vec::with_capacity(len);
        let mut field_b = Vec::with_capacity(len);
        let mut has_warp = false;
        let mut has_tca = false;
        let mut has_vignette = false;

        let inv_w = 1.0 / (w - 1) as f64;
        let inv_h = 1.0 / (h - 1) as f64;

        for iy in 0..h {
            let v = iy as f64 * inv_h;
            for ix in 0..w {
                let u = ix as f64 * inv_w;
                let (r_uv, g_uv, b_uv, vig_raw) = eval(u, v);

                let sanitize = |val: f64, fallback: f64| -> f32 {
                    if val.is_finite() {
                        val as f32
                    } else {
                        fallback as f32
                    }
                };

                let du_g = sanitize(g_uv[0] - u, 0.0);
                let dv_g = sanitize(g_uv[1] - v, 0.0);
                let du_r = sanitize(r_uv[0] - u, du_g as f64);
                let dv_r = sanitize(r_uv[1] - v, dv_g as f64);
                let du_b = sanitize(b_uv[0] - u, du_g as f64);
                let dv_b = sanitize(b_uv[1] - v, dv_g as f64);
                let vig = if vig_raw.is_finite() {
                    (vig_raw as f32).clamp(0.25, 4.0)
                } else {
                    1.0
                };

                if du_g.abs() > 1e-5 || dv_g.abs() > 1e-5 {
                    has_warp = true;
                }
                if (du_r - du_g).abs() > 1e-5
                    || (dv_r - dv_g).abs() > 1e-5
                    || (du_b - du_g).abs() > 1e-5
                    || (dv_b - dv_g).abs() > 1e-5
                {
                    has_tca = true;
                }
                if (vig - 1.0).abs() > 1e-4 {
                    has_vignette = true;
                }

                field_a.push([du_g, dv_g, du_r, dv_r]);
                field_b.push([du_b, dv_b, vig, 0.0]);
            }
        }

        let is_identity = !has_warp && !has_tca && !has_vignette;
        Self {
            width: w,
            height: h,
            is_identity,
            has_warp,
            has_tca,
            has_vignette,
            field_a,
            field_b,
        }
    }

    /// Bilinearly samples the baked field at normalized `(u, v) ∈ [0, 1]^2` for CPU tests/inspection.
    /// Returns `(uv_r, uv_g, uv_b, vig_gain)`.
    pub fn sample_uv(&self, u: f32, v: f32) -> ([f32; 2], [f32; 2], [f32; 2], f32) {
        let u_c = u.clamp(0.0, 1.0);
        let v_c = v.clamp(0.0, 1.0);
        let fx = u_c * (self.width - 1) as f32;
        let fy = v_c * (self.height - 1) as f32;
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let idx = |x: u32, y: u32| -> usize { (y * self.width + x) as usize };
        let bilerp4 = |buf: &[[f32; 4]]| -> [f32; 4] {
            let c00 = buf[idx(x0, y0)];
            let c10 = buf[idx(x1, y0)];
            let c01 = buf[idx(x0, y1)];
            let c11 = buf[idx(x1, y1)];
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                let top = c00[k] + (c10[k] - c00[k]) * tx;
                let bot = c01[k] + (c11[k] - c01[k]) * tx;
                out[k] = top + (bot - top) * ty;
            }
            out
        };

        let a = bilerp4(&self.field_a);
        let b = bilerp4(&self.field_b);
        (
            [u_c + a[2], v_c + a[3]],
            [u_c + a[0], v_c + a[1]],
            [u_c + b[0], v_c + b[1]],
            b[2],
        )
    }
}

/// Computes the tightest zoom scale factor `s ∈ [0.65, 3.0]` such that every point
/// along the perimeter of the output frame `[0, 1]^2` (evaluated at `center + (uv - center) / s`)
/// maps cleanly inside the valid source image `[0, 1]^2` without exposing black borders.
///
/// `map_uv(u, v)` maps an undistorted UV coordinate `(u, v)` to its distorted source UV `(u_src, v_src)`.
pub fn compute_auto_scale<F>(map_uv: F) -> f64
where
    F: Fn(f64, f64) -> [f64; 2],
{
    const STEPS: usize = 48;
    const MARGIN: f64 = 1e-4;

    let mut perimeter = Vec::with_capacity(STEPS * 4);
    for i in 0..STEPS {
        let t = i as f64 / STEPS as f64;
        perimeter.push((t, 0.0));
        perimeter.push((1.0, t));
        perimeter.push((1.0 - t, 1.0));
        perimeter.push((0.0, 1.0 - t));
    }

    let fits = |scale: f64| -> bool {
        let inv = 1.0 / scale;
        for &(u, v) in &perimeter {
            let su = 0.5 + (u - 0.5) * inv;
            let sv = 0.5 + (v - 0.5) * inv;
            let [du, dv] = map_uv(su, sv);
            if !du.is_finite()
                || !dv.is_finite()
                || du < -MARGIN
                || du > 1.0 + MARGIN
                || dv < -MARGIN
                || dv > 1.0 + MARGIN
            {
                return false;
            }
        }
        true
    };

    // Binary search for the smallest zoom-in factor `scale` that keeps all borders valid.
    // Lower bound 0.65 prevents runaway zoom-out; upper bound 3.0 handles extreme fisheye defish.
    let mut lo = 0.65_f64;
    let mut hi = 3.0_f64;
    if !fits(hi) {
        return 1.0;
    }
    for _ in 0..22 {
        let mid = 0.5 * (lo + hi);
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    // Add a tiny safety nudge so rounding never leaves a 1-pixel black edge.
    (hi * 1.0005).clamp(0.65, 3.0)
}
