use super::loader::{check_cancel, loaded_from_decoded};
use super::*;
use rawr_color::{Mat3, SRGB_TO_REC2020};
use rawr_core::{CfaPattern, Orientation, PhotoMetadata};
use rawr_decode::{DecodedImage, DecodedPixels, write_fits_linear};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const BLOCK: usize = 2880;
const CARD: usize = 80;
const BLACK: f32 = 512.0;
const WHITE: f32 = 16_512.0;
const SPAN: f32 = WHITE - BLACK;

static EXT_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct ExtTempDir {
    path: PathBuf,
}

impl ExtTempDir {
    fn new(label: &str) -> Self {
        let id = EXT_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rawr_astro_cal_ext_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: impl AsRef<Path>) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for ExtTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_custom_fits(
    path: &Path,
    bitpix: i8,
    w: u32,
    h: u32,
    planes: Option<u32>,
    extra: &[&str],
    data: &[u8],
) {
    let mut rows = vec![
        "SIMPLE  =                    T".to_string(),
        format!("BITPIX  = {bitpix:>20}"),
        format!("NAXIS   = {:>20}", if planes.is_some() { 3 } else { 2 }),
        format!("NAXIS1  = {w:>20}"),
        format!("NAXIS2  = {h:>20}"),
    ];
    if let Some(n) = planes {
        rows.push(format!("NAXIS3  = {n:>20}"));
    }
    rows.extend(extra.iter().map(|s| s.to_string()));
    rows.push("END".to_string());
    let mut bytes = vec![b' '; (rows.len() * CARD).div_ceil(BLOCK) * BLOCK];
    for (row, card) in rows.iter().zip(bytes.as_chunks_mut::<CARD>().0) {
        card[..row.len()].copy_from_slice(row.as_bytes());
    }
    bytes.extend_from_slice(data);
    bytes.resize(bytes.len().div_ceil(BLOCK) * BLOCK, 0);
    fs::write(path, bytes).unwrap();
}

#[derive(Clone, Copy)]
struct BayerFitsSpec<'a> {
    w: u32,
    h: u32,
    tag: &'a str,
    order: &'a str,
    xoff: i32,
    yoff: i32,
}

fn write_bayer_fits_f32(
    path: &Path,
    spec: BayerFitsSpec<'_>,
    extra: &[&str],
    top_down_samples: &[f32],
) {
    assert_eq!(top_down_samples.len(), (spec.w * spec.h) as usize);
    let mut raw = Vec::with_capacity(top_down_samples.len() * 4);
    for file_y in 0..spec.h as usize {
        let top_y = if spec.order == "BOTTOM-UP" {
            spec.h as usize - 1 - file_y
        } else {
            file_y
        };
        for x in 0..spec.w as usize {
            raw.extend_from_slice(&top_down_samples[top_y * spec.w as usize + x].to_be_bytes());
        }
    }
    let c_pat = format!("BAYERPAT= '{}'", spec.tag);
    let c_ord = format!("ROWORDER= '{}'", spec.order);
    let c_x = format!("XBAYROFF= {}", spec.xoff);
    let c_y = format!("YBAYROFF= {}", spec.yoff);
    let mut cards: Vec<&str> = vec![&c_pat, &c_ord, &c_x, &c_y];
    cards.extend_from_slice(extra);
    write_custom_fits(path, -32, spec.w, spec.h, None, &cards, &raw);
}

fn write_bayer_fits_u16(path: &Path, spec: BayerFitsSpec<'_>, top_down_norm: &[f32]) {
    assert_eq!(top_down_norm.len(), (spec.w * spec.h) as usize);
    let mut raw = Vec::with_capacity(top_down_norm.len() * 2);
    for file_y in 0..spec.h as usize {
        let top_y = if spec.order == "BOTTOM-UP" {
            spec.h as usize - 1 - file_y
        } else {
            file_y
        };
        for x in 0..spec.w as usize {
            let u = (top_down_norm[top_y * spec.w as usize + x] * 65535.0)
                .round()
                .clamp(0.0, 65535.0) as u16;
            let stored = (i32::from(u) - 32768) as i16;
            raw.extend_from_slice(&stored.to_be_bytes());
        }
    }
    let c_pat = format!("BAYERPAT= '{}'", spec.tag);
    let c_ord = format!("ROWORDER= '{}'", spec.order);
    let c_x = format!("XBAYROFF= {}", spec.xoff);
    let c_y = format!("YBAYROFF= {}", spec.yoff);
    write_custom_fits(
        path,
        16,
        spec.w,
        spec.h,
        None,
        &[
            &c_pat,
            &c_ord,
            &c_x,
            &c_y,
            "BSCALE  = 1.0",
            "BZERO   = 32768",
        ],
        &raw,
    );
}

fn write_mono_fits_f32(path: &Path, w: u32, h: u32, order: &str, top_down: &[f32]) {
    assert_eq!(top_down.len(), (w * h) as usize);
    let mut raw = Vec::with_capacity(top_down.len() * 4);
    for file_y in 0..h as usize {
        let top_y = if order == "BOTTOM-UP" {
            h as usize - 1 - file_y
        } else {
            file_y
        };
        for x in 0..w as usize {
            raw.extend_from_slice(&top_down[top_y * w as usize + x].to_be_bytes());
        }
    }
    let c_ord = format!("ROWORDER= '{order}'");
    write_custom_fits(path, -32, w, h, None, &[&c_ord], &raw);
}

fn effective_cfa(base: &CfaPattern, xoff: usize, yoff: usize) -> CfaPattern {
    CfaPattern::Bayer2x2(std::array::from_fn(|i| {
        base.color_at((i % 2) + xoff, (i / 2) + yoff)
    }))
}

fn vignette(x: usize, y: usize, w: usize, h: usize) -> f32 {
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let nx = (x as f32 - cx) / cx.max(1.0);
    let ny = (y as f32 - cy) / cy.max(1.0);
    1.0 - 0.24 * (nx * nx + ny * ny).min(2.0)
}

fn normalized_cfa_vignette(w: usize, h: usize, cfa: &CfaPattern) -> Vec<f32> {
    let mut raw = vec![0.0f32; w * h];
    let mut sums = [0.0f64; 3];
    let mut counts = [0u64; 3];
    for y in 0..h {
        for x in 0..w {
            let g = vignette(x, y, w, h);
            let c = match cfa {
                CfaPattern::LinearRgb => 0,
                _ => (cfa.color_at(x, y) as usize).min(2),
            };
            raw[y * w + x] = g;
            sums[c] += f64::from(g);
            counts[c] += 1;
        }
    }
    let means: [f32; 3] = std::array::from_fn(|c| (sums[c] / counts[c].max(1) as f64) as f32);
    for y in 0..h {
        for x in 0..w {
            let c = match cfa {
                CfaPattern::LinearRgb => 0,
                _ => (cfa.color_at(x, y) as usize).min(2),
            };
            raw[y * w + x] /= means[c];
        }
    }
    raw
}

fn make_raw_with_levels(
    w: u32,
    h: u32,
    cfa: CfaPattern,
    samples: Vec<u16>,
    black: f32,
    white: f32,
) -> DecodedImage {
    DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa: cfa.clone(),
            black_level: [black; 4],
            white_level: [white; 4],
            wb_coeffs: [1.0; 4],
            cam_to_rec2020: Mat3::IDENTITY,
        },
        metadata: PhotoMetadata {
            make: "AstroCam".to_owned(),
            model: "Sensor-14".to_owned(),
            width: w,
            height: h,
            bit_depth: 14,
            is_raw: true,
            orientation: Orientation::Normal,
            cfa_label: cfa.label().to_owned(),
            ..Default::default()
        },
    }
}

fn map_loader(
    frames: &HashMap<PathBuf, DecodedImage>,
) -> impl FnMut(&Path, FrameRole, &AtomicBool) -> Result<LoadedFrame, CalibrationError> + '_ {
    move |path, role, stop| {
        check_cancel(stop)?;
        let img = frames
            .get(path)
            .cloned()
            .ok_or_else(|| CalibrationError::Decode {
                role,
                path: path.to_path_buf(),
                source: DecodeError::UnsupportedFormat(path.display().to_string()),
            })?;
        loaded_from_decoded(img, path, role)
    }
}

fn synth_u16(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> f32) -> Vec<u16> {
    let mut out = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = f(x, y).round().clamp(0.0, 65535.0) as u16;
        }
    }
    out
}

mod bayer;
mod cosmetic;
mod dss_tiff;
mod groups;
