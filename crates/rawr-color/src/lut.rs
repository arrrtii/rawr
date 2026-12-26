//! Standard `.cube` 3D LUT parser (Adobe / DaVinci Resolve / Hald creative looks).
//!
//! Parses any `LUT_3D_SIZE N` `.cube` file and packs it into a GPU-ready
//! `RGBA16F` 3D texture payload (normalized domain `[0, 1]^3`).

use half::f16;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LutError {
    #[error("I/O error reading LUT: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid or unsupported .cube LUT: {0}")]
    Parse(String),
}

/// Maximum number of 3D LUT triplets accepted during `.cube` parsing (`65^3`).
const MAX_LUT_3D_ENTRIES: usize = 65 * 65 * 65;

/// Parsed 3D Look-Up Table ready to upload to a `wgpu::TextureDimension::D3`.
#[derive(Debug, Clone)]
pub struct Lut3D {
    pub title: String,
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Row-major `(b * size * size + g * size + r)` RGB triplets in `[0, 1]`.
    pub data: Vec<[f32; 3]>,
}

impl Lut3D {
    /// Identity 2x2x2 neutral LUT (used when no `.cube` LUT is loaded).
    pub fn identity() -> Self {
        let mut data = Vec::with_capacity(8);
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    data.push([r as f32, g as f32, b as f32]);
                }
            }
        }
        Self {
            title: "Identity".to_owned(),
            size: 2,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data,
        }
    }

    pub fn from_file(path: &Path) -> Result<Self, LutError> {
        let text = std::fs::read_to_string(path)?;
        let mut lut = Self::parse_cube(&text)?;
        if lut.title.is_empty()
            && let Some(stem) = path.file_stem()
        {
            lut.title = stem.to_string_lossy().into_owned();
        }
        Ok(lut)
    }

    pub fn parse_cube(text: &str) -> Result<Self, LutError> {
        let mut title = String::new();
        let mut size: Option<u32> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut data: Vec<[f32; 3]> = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                title = rest.trim().trim_matches('"').to_owned();
            } else if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let n: u32 = rest
                    .trim()
                    .parse()
                    .map_err(|_| LutError::Parse(format!("bad LUT_3D_SIZE: {rest}")))?;
                if !(2..=65).contains(&n) {
                    return Err(LutError::Parse(format!("unsupported LUT size {n}")));
                }
                size = Some(n);
                data.reserve((n * n * n) as usize);
            } else if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                if let Some(v) = parse_vec3(rest)? {
                    domain_min = v;
                }
            } else if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                if let Some(v) = parse_vec3(rest)? {
                    domain_max = v;
                }
            } else if line.starts_with("LUT_1D_SIZE") {
                return Err(LutError::Parse(
                    "1D .cube LUTs are not supported as 3D look tables".to_owned(),
                ));
            } else if let Some(v) = parse_vec3(line)? {
                let cap = size
                    .map(|n| (n * n * n) as usize)
                    .unwrap_or(MAX_LUT_3D_ENTRIES);
                if data.len() >= MAX_LUT_3D_ENTRIES || data.len() >= cap {
                    return Err(LutError::Parse(format!(
                        "too many LUT triplets: exceeds maximum {cap}"
                    )));
                }
                data.push(v);
            }
        }

        let size = size.ok_or_else(|| LutError::Parse("missing LUT_3D_SIZE".to_owned()))?;
        let expected = (size * size * size) as usize;
        if data.len() != expected {
            return Err(LutError::Parse(format!(
                "expected {expected} triplets for size {size}, found {}",
                data.len()
            )));
        }

        Ok(Self {
            title,
            size,
            domain_min,
            domain_max,
            data,
        })
    }

    /// Packs the 3D LUT into `Rgba16Float` raw `u16` bits for `wgpu::Queue::write_texture`.
    pub fn to_rgba16f_bits(&self) -> Vec<u16> {
        let one = f16::from_f32(1.0).to_bits();
        let mut out = Vec::with_capacity(self.data.len() * 4);
        for &[r, g, b] in &self.data {
            out.push(f16::from_f32(r).to_bits());
            out.push(f16::from_f32(g).to_bits());
            out.push(f16::from_f32(b).to_bits());
            out.push(one);
        }
        out
    }

    /// Trilinear CPU lookup (used for verification and software fallback).
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let s = self.size as usize;
        let max_idx = (self.size - 1) as f32;
        let norm = |v: f32, lo: f32, hi: f32| -> f32 {
            ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0) * max_idx
        };
        let rx = norm(rgb[0], self.domain_min[0], self.domain_max[0]);
        let gy = norm(rgb[1], self.domain_min[1], self.domain_max[1]);
        let bz = norm(rgb[2], self.domain_min[2], self.domain_max[2]);

        let r0 = (rx.floor() as usize).min(s - 1);
        let g0 = (gy.floor() as usize).min(s - 1);
        let b0 = (bz.floor() as usize).min(s - 1);
        let r1 = (r0 + 1).min(s - 1);
        let g1 = (g0 + 1).min(s - 1);
        let b1 = (b0 + 1).min(s - 1);

        let fr = rx - r0 as f32;
        let fg = gy - g0 as f32;
        let fb = bz - b0 as f32;

        let at = |r: usize, g: usize, b: usize| self.data[b * s * s + g * s + r];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let c00 = lerp3(at(r0, g0, b0), at(r1, g0, b0), fr);
        let c10 = lerp3(at(r0, g1, b0), at(r1, g1, b0), fr);
        let c01 = lerp3(at(r0, g0, b1), at(r1, g0, b1), fr);
        let c11 = lerp3(at(r0, g1, b1), at(r1, g1, b1), fr);
        let c0 = lerp3(c00, c10, fg);
        let c1 = lerp3(c01, c11, fg);
        lerp3(c0, c1, fb)
    }
}

fn parse_vec3(s: &str) -> Result<Option<[f32; 3]>, LutError> {
    let mut it = s.split_whitespace();
    let (Some(sa), Some(sb), Some(sc)) = (it.next(), it.next(), it.next()) else {
        return Ok(None);
    };
    if it.next().is_some() {
        return Ok(None);
    }
    let (Ok(a), Ok(b), Ok(c)) = (sa.parse::<f32>(), sb.parse::<f32>(), sc.parse::<f32>()) else {
        return Ok(None);
    };
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return Err(LutError::Parse(format!(
            "non-finite float in .cube LUT: {s}"
        )));
    }
    Ok(Some([a, b, c]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_parser_rejects_non_finite_floats() {
        let nan_cube = "\
LUT_3D_SIZE 2
0.0 0.0 0.0
NaN 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        assert!(matches!(
            Lut3D::parse_cube(nan_cube),
            Err(LutError::Parse(_))
        ));

        let inf_domain = "\
LUT_3D_SIZE 2
DOMAIN_MAX inf 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        assert!(matches!(
            Lut3D::parse_cube(inf_domain),
            Err(LutError::Parse(_))
        ));
    }

    #[test]
    fn cube_parser_bails_early_on_excess_triplets() {
        let mut text = String::from("LUT_3D_SIZE 2\n");
        for _ in 0..9 {
            text.push_str("0.5 0.5 0.5\n");
        }
        let err = Lut3D::parse_cube(&text).expect_err("extra triplets must fail early");
        assert!(matches!(err, LutError::Parse(_)));
    }
}
