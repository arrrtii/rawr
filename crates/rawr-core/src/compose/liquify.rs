use super::LIQUIFY_GRID_DIM;
use serde::{Deserialize, Serialize};

/// Interactive brush tool for sculpting a non-destructive [`LiquifyMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LiquifyTool {
    #[default]
    Push,
    Bloat,
    Pucker,
    TwirlCw,
    TwirlCcw,
    Reconstruct,
    Freeze,
    Thaw,
}

impl LiquifyTool {
    /// All 8 liquify tools in canonical toolbar order.
    pub const ALL: [Self; 8] = [
        Self::Push,
        Self::Bloat,
        Self::Pucker,
        Self::TwirlCw,
        Self::TwirlCcw,
        Self::Reconstruct,
        Self::Freeze,
        Self::Thaw,
    ];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Push => "Push",
            Self::Bloat => "Bloat",
            Self::Pucker => "Pucker",
            Self::TwirlCw => "Twirl CW",
            Self::TwirlCcw => "Twirl CCW",
            Self::Reconstruct => "Reconstruct",
            Self::Freeze => "Freeze",
            Self::Thaw => "Thaw",
        }
    }
}

/// Non-destructive UV displacement grid and freeze mask for image warping.
///
/// Displacement vectors `(dx, dy)` are stored in inverse-pull convention so sampling
/// `source_uv = dst_uv - sample_displacement(dst_uv)` visually moves pixels in the
/// direction of the brush stroke.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiquifyMesh {
    pub grid_w: u32,
    pub grid_h: u32,
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub freeze: Vec<f32>,
}

impl Default for LiquifyMesh {
    fn default() -> Self {
        let count = LIQUIFY_GRID_DIM * LIQUIFY_GRID_DIM;
        Self {
            grid_w: LIQUIFY_GRID_DIM as u32,
            grid_h: LIQUIFY_GRID_DIM as u32,
            dx: vec![0.0; count],
            dy: vec![0.0; count],
            freeze: vec![0.0; count],
        }
    }
}

impl LiquifyMesh {
    /// Returns `true` when all warp displacement vectors are effectively zero.
    pub fn is_identity(&self) -> bool {
        self.dx.iter().all(|v| v.abs() <= 1e-6) && self.dy.iter().all(|v| v.abs() <= 1e-6)
    }

    /// Resets all displacements and freeze weights back to zero.
    pub fn reset(&mut self) {
        let count = (self.grid_w as usize).saturating_mul(self.grid_h as usize);
        if self.dx.len() != count {
            self.dx.resize(count, 0.0);
        }
        if self.dy.len() != count {
            self.dy.resize(count, 0.0);
        }
        if self.freeze.len() != count {
            self.freeze.resize(count, 0.0);
        }
        self.dx.fill(0.0);
        self.dy.fill(0.0);
        self.freeze.fill(0.0);
    }

    /// Clears only the freeze protection mask while preserving warp displacements.
    pub fn clear_freeze(&mut self) {
        self.freeze.fill(0.0);
    }

    /// Applies an interactive liquify brush stroke to the displacement / freeze grid.
    pub fn apply_stroke(
        &mut self,
        tool: LiquifyTool,
        from_uv: [f32; 2],
        to_uv: [f32; 2],
        radius_uv: f32,
        strength: f32,
    ) {
        self.apply_stroke_with_selection(tool, from_uv, to_uv, radius_uv, strength, None);
    }

    /// Applies an interactive liquify brush stroke to the displacement / freeze grid,
    /// optionally modulated by an R8 selection mask `(alpha_r8, width, height)`.
    pub fn apply_stroke_with_selection(
        &mut self,
        tool: LiquifyTool,
        from_uv: [f32; 2],
        to_uv: [f32; 2],
        radius_uv: f32,
        strength: f32,
        selection: Option<(&[u8], u32, u32)>,
    ) {
        let gw = self.grid_w as usize;
        let gh = self.grid_h as usize;
        let expected = gw.saturating_mul(gh);
        if gw < 2
            || gh < 2
            || self.dx.len() != expected
            || self.dy.len() != expected
            || self.freeze.len() != expected
        {
            return;
        }
        if !radius_uv.is_finite()
            || radius_uv <= 1e-5
            || !strength.is_finite()
            || strength <= 0.0
            || !from_uv[0].is_finite()
            || !from_uv[1].is_finite()
            || !to_uv[0].is_finite()
            || !to_uv[1].is_finite()
        {
            return;
        }

        let valid_selection = selection.filter(|(buf, w, h)| {
            *w > 0 && *h > 0 && buf.len() >= (*w as usize).saturating_mul(*h as usize)
        });

        let strength = strength.clamp(0.0, 1.0);
        let drag = [to_uv[0] - from_uv[0], to_uv[1] - from_uv[1]];
        let inv_w = 1.0 / (gw - 1) as f32;
        let inv_h = 1.0 / (gh - 1) as f32;

        // Restrict iteration to the grid bounding box covering the brush radius.
        let (min_u, max_u, min_v, max_v) = match tool {
            LiquifyTool::Push
            | LiquifyTool::Reconstruct
            | LiquifyTool::Freeze
            | LiquifyTool::Thaw => (
                from_uv[0].min(to_uv[0]) - radius_uv,
                from_uv[0].max(to_uv[0]) + radius_uv,
                from_uv[1].min(to_uv[1]) - radius_uv,
                from_uv[1].max(to_uv[1]) + radius_uv,
            ),
            LiquifyTool::Bloat
            | LiquifyTool::Pucker
            | LiquifyTool::TwirlCw
            | LiquifyTool::TwirlCcw => (
                to_uv[0] - radius_uv,
                to_uv[0] + radius_uv,
                to_uv[1] - radius_uv,
                to_uv[1] + radius_uv,
            ),
        };

        let x_start = ((min_u.clamp(0.0, 1.0)) * (gw - 1) as f32).floor() as usize;
        let x_end = (((max_u.clamp(0.0, 1.0)) * (gw - 1) as f32).ceil() as usize).min(gw - 1);
        let y_start = ((min_v.clamp(0.0, 1.0)) * (gh - 1) as f32).floor() as usize;
        let y_end = (((max_v.clamp(0.0, 1.0)) * (gh - 1) as f32).ceil() as usize).min(gh - 1);

        for gy in y_start..=y_end {
            let v = gy as f32 * inv_h;
            let row_offset = gy * gw;
            for gx in x_start..=x_end {
                let u = gx as f32 * inv_w;
                let idx = row_offset + gx;

                let sel_weight = match valid_selection {
                    Some((buf, sw, sh)) => sample_r8_bilinear(buf, sw, sh, u, v),
                    None => 1.0,
                };
                if sel_weight <= 1e-6 {
                    continue;
                }

                let dist = match tool {
                    LiquifyTool::Push
                    | LiquifyTool::Reconstruct
                    | LiquifyTool::Freeze
                    | LiquifyTool::Thaw => point_segment_distance([u, v], from_uv, to_uv),
                    LiquifyTool::Bloat
                    | LiquifyTool::Pucker
                    | LiquifyTool::TwirlCw
                    | LiquifyTool::TwirlCcw => {
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        (rx * rx + ry * ry).sqrt()
                    }
                };

                if dist >= radius_uv {
                    continue;
                }

                // Smooth C1 cosine bell falloff: 1 at center/segment, 0 at radius_uv.
                let t = (dist / radius_uv).clamp(0.0, 1.0);
                let falloff = 0.5 * (1.0 + (std::f32::consts::PI * t).cos()) * sel_weight;

                match tool {
                    LiquifyTool::Freeze => {
                        self.freeze[idx] = (self.freeze[idx] + falloff * strength).clamp(0.0, 1.0);
                    }
                    LiquifyTool::Thaw => {
                        self.freeze[idx] = (self.freeze[idx] - falloff * strength).clamp(0.0, 1.0);
                    }
                    LiquifyTool::Reconstruct => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let decay = (1.0 - falloff * strength * unfreeze).clamp(0.0, 1.0);
                        self.dx[idx] *= decay;
                        self.dy[idx] *= decay;
                    }
                    LiquifyTool::Push => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let w = falloff * strength * unfreeze;
                        self.dx[idx] = (self.dx[idx] + drag[0] * w).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] + drag[1] * w).clamp(-0.5, 0.5);
                    }
                    LiquifyTool::Bloat => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        let w = falloff * strength * unfreeze * 0.35;
                        self.dx[idx] = (self.dx[idx] + rx * w).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] + ry * w).clamp(-0.5, 0.5);
                    }
                    LiquifyTool::Pucker => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        let w = falloff * strength * unfreeze * 0.35;
                        self.dx[idx] = (self.dx[idx] - rx * w).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] - ry * w).clamp(-0.5, 0.5);
                    }
                    LiquifyTool::TwirlCw | LiquifyTool::TwirlCcw => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        let sign = if matches!(tool, LiquifyTool::TwirlCw) {
                            1.0
                        } else {
                            -1.0
                        };
                        let theta = sign * falloff * strength * unfreeze * 0.5;
                        let cos_t = theta.cos();
                        let sin_t = theta.sin();
                        // Inverse rotation rot(-theta, rel): sample_uv = p - disp = c + rot(-theta, rel)
                        let src_rx = rx * cos_t + ry * sin_t;
                        let src_ry = -rx * sin_t + ry * cos_t;
                        self.dx[idx] = (self.dx[idx] + (rx - src_rx)).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] + (ry - src_ry)).clamp(-0.5, 0.5);
                    }
                }
            }
        }
    }

    /// Bilinearly samples the displacement vector `(dx, dy)` at normalized image UV `(u, v)`,
    /// cleanly clamped at image borders.
    pub fn sample_displacement(&self, u: f32, v: f32) -> [f32; 2] {
        let gw = self.grid_w as usize;
        let gh = self.grid_h as usize;
        let expected = gw.saturating_mul(gh);
        if gw < 2 || gh < 2 || self.dx.len() != expected || self.dy.len() != expected {
            return [0.0, 0.0];
        }

        let u_clamped = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v_clamped = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let fx = u_clamped * (gw - 1) as f32;
        let fy = v_clamped * (gh - 1) as f32;
        let x0 = (fx.floor() as usize).min(gw - 1);
        let y0 = (fy.floor() as usize).min(gh - 1);
        let x1 = (x0 + 1).min(gw - 1);
        let y1 = (y0 + 1).min(gh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let i00 = y0 * gw + x0;
        let i10 = y0 * gw + x1;
        let i01 = y1 * gw + x0;
        let i11 = y1 * gw + x1;

        let dx0 = self.dx[i00] * (1.0 - tx) + self.dx[i10] * tx;
        let dx1 = self.dx[i01] * (1.0 - tx) + self.dx[i11] * tx;
        let dy0 = self.dy[i00] * (1.0 - tx) + self.dy[i10] * tx;
        let dy1 = self.dy[i01] * (1.0 - tx) + self.dy[i11] * tx;

        [dx0 * (1.0 - ty) + dx1 * ty, dy0 * (1.0 - ty) + dy1 * ty]
    }
}

fn sample_r8_bilinear(buf: &[u8], width: u32, height: u32, u: f32, v: f32) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return 1.0;
    }
    let fx = u.clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32;
    let fy = v.clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32;
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let v00 = f32::from(buf[y0 * w + x0]);
    let v10 = f32::from(buf[y0 * w + x1]);
    let v01 = f32::from(buf[y1 * w + x0]);
    let v11 = f32::from(buf[y1 * w + x1]);
    let top = v00 * (1.0 - tx) + v10 * tx;
    let bot = v01 * (1.0 - tx) + v11 * tx;
    ((top * (1.0 - ty) + bot * ty) / 255.0).clamp(0.0, 1.0)
}

fn point_segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-12 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = a[0] + t * abx;
    let cy = a[1] + t * aby;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    (dx * dx + dy * dy).sqrt()
}
