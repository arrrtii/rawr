use super::linear::validate_linear_pixels;
use super::loader::{
    FrameDomain, FrameSignature, LoadedFrame, check_cancel, loaded_from_decoded,
    validate_dimensions,
};
use super::*;
use rawr_color::Mat3;
use rawr_core::{CfaPattern, Orientation, PhotoMetadata};
use rawr_decode::{DecodedImage, DecodedPixels, generate_synthetic_bayer_raw, write_fits_linear};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const FITS_BLOCK_BYTES: usize = 2880;
const FITS_CARD_BYTES: usize = 80;
const BLACK: f32 = 512.0;
const WHITE: f32 = 16_512.0;
const SPAN: f32 = WHITE - BLACK;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rawr_astro_cal_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn xtrans_pattern() -> CfaPattern {
    #[rustfmt::skip]
    let pat = vec![
        1, 2, 0, 1, 0, 2,
        0, 1, 1, 2, 1, 1,
        2, 1, 1, 0, 1, 1,
        1, 0, 2, 1, 2, 0,
        2, 1, 1, 0, 1, 1,
        0, 1, 1, 2, 1, 1,
    ];
    CfaPattern::XTrans6x6(pat)
}

fn base_raw_meta(w: u32, h: u32, cfa: &CfaPattern, orientation: Orientation) -> PhotoMetadata {
    PhotoMetadata {
        make: "AstroCam".to_owned(),
        model: "Sensor-14".to_owned(),
        width: w,
        height: h,
        bit_depth: 14,
        is_raw: true,
        orientation,
        cfa_label: cfa.label().to_owned(),
        ..Default::default()
    }
}

fn make_raw_decoded(
    w: u32,
    h: u32,
    cfa: CfaPattern,
    samples: Vec<u16>,
    wb_coeffs: [f32; 4],
    orientation: Orientation,
) -> DecodedImage {
    let metadata = base_raw_meta(w, h, &cfa, orientation);
    DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level: [BLACK; 4],
            white_level: [WHITE; 4],
            wb_coeffs,
            cam_to_rec2020: Mat3::IDENTITY,
        },
        metadata,
    }
}

fn make_linear_loaded(w: u32, h: u32, rgb: Vec<[f32; 3]>, orientation: Orientation) -> LoadedFrame {
    LoadedFrame::LinearRgb {
        frame: LinearFrame {
            width: w,
            height: h,
            rgb,
        },
        signature: FrameSignature {
            width: w,
            height: h,
            camera_make: String::new(),
            camera_model: String::new(),
            domain: FrameDomain::LinearRgb,
        },
        orientation,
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

/// Deterministic spatial bias pattern around `BLACK`.
fn synthetic_bias_adu(x: usize, y: usize) -> f32 {
    BLACK + 12.0 + ((x * 7 + y * 13) % 17) as f32 - 8.0
}

/// Deterministic dark current with a strong hot pixel at `(8, 8)`.
fn synthetic_dark_current(x: usize, y: usize) -> f32 {
    let glow = 45.0 + 0.5 * (x as f32 + y as f32);
    if x == 8 && y == 8 {
        glow + 4500.0
    } else {
        glow
    }
}

/// Smooth radial vignetting field with strictly positive gain (~0.55..1.0).
fn synthetic_vignette_gain(x: usize, y: usize, w: usize, h: usize) -> f32 {
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let nx = (x as f32 - cx) / cx.max(1.0);
    let ny = (y as f32 - cy) / cy.max(1.0);
    let r2 = (nx * nx + ny * ny).min(2.0);
    1.0 - 0.22 * r2
}

fn channel_normalized_gains(w: usize, h: usize, cfa: &CfaPattern) -> Vec<f32> {
    let mut raw_g = vec![0.0f32; w * h];
    let mut sums = [0.0f64; 3];
    let mut counts = [0u64; 3];
    for y in 0..h {
        for x in 0..w {
            let g = synthetic_vignette_gain(x, y, w, h);
            let c = (cfa.color_at(x, y) as usize).min(2);
            raw_g[y * w + x] = g;
            sums[c] += f64::from(g);
            counts[c] += 1;
        }
    }
    let means: [f32; 3] = std::array::from_fn(|c| (sums[c] / counts[c].max(1) as f64) as f32);
    for y in 0..h {
        for x in 0..w {
            let c = (cfa.color_at(x, y) as usize).min(2);
            raw_g[y * w + x] /= means[c];
        }
    }
    raw_g
}

fn synth_samples(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> f32) -> Vec<u16> {
    let mut out = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = f(x, y).round().clamp(0.0, 65535.0) as u16;
        }
    }
    out
}

#[test]
fn empty_masters_match_uncalibrated_raw_and_preserve_native_orientation() {
    let stop = AtomicBool::new(false);
    let empty_default = Masters::default();
    assert!(empty_default.is_empty());
    assert!(!empty_default.has_dark());
    assert!(!empty_default.has_flat());
    assert!(!empty_default.has_bias());
    assert_eq!(empty_default.dimensions(), None);

    let mut progress_hits = 0usize;
    let empty_built = Masters::build(&[], &[], &[], &stop, |_| progress_hits += 1).unwrap();
    assert!(empty_built.is_empty());
    assert_eq!(progress_hits, 0);

    let mut bayer = generate_synthetic_bayer_raw(64, 64);
    bayer.metadata.orientation = Orientation::Rotate90Cw;
    let reference = LinearFrame::from_decoded(&bayer).unwrap();

    let mut store = HashMap::new();
    let p = PathBuf::from("light.raw");
    store.insert(p.clone(), bayer);

    let (loaded, orientation) = empty_default
        .load_with(&p, &stop, map_loader(&store))
        .unwrap();
    assert_eq!(orientation, Orientation::Rotate90Cw);
    assert_eq!((loaded.width, loaded.height), (64, 64));
    for (a, b) in loaded.rgb.iter().zip(reference.rgb.iter()) {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() < 1e-6,
                "uncalibrated mismatch: {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn raw_bayer_full_calibration_recovers_scene_removes_hot_pixel_before_demosaic_and_no_double_bias()
{
    let stop = AtomicBool::new(false);
    let (w, h) = (24usize, 20usize);
    let target = [0.42f32, 0.28f32, 0.19f32];
    let wb = [1.5f32, 1.0, 1.3, 1.0];
    // Strongly color-tinted flat illumination (different intensity per CFA channel).
    let flat_illum = [9000.0f32, 11_000.0, 6200.0];

    for cfa in [
        CfaPattern::RGGB,
        CfaPattern::BGGR,
        CfaPattern::GRBG,
        CfaPattern::GBRG,
    ] {
        let gains = channel_normalized_gains(w, h, &cfa);
        let mut store = HashMap::new();

        // Two bias frames whose mean equals `synthetic_bias_adu`.
        let bias_paths = vec![PathBuf::from("b1.raw"), PathBuf::from("b2.raw")];
        for (idx, bp) in bias_paths.iter().enumerate() {
            let jitter = if idx == 0 { -2.0 } else { 2.0 };
            let samples = synth_samples(w, h, |x, y| synthetic_bias_adu(x, y) + jitter);
            store.insert(
                bp.clone(),
                make_raw_decoded(
                    w as u32,
                    h as u32,
                    cfa.clone(),
                    samples,
                    wb,
                    Orientation::Normal,
                ),
            );
        }

        // Two dark frames (contain bias + dark current including hot pixel at (8, 8)).
        let dark_paths = vec![PathBuf::from("d1.raw"), PathBuf::from("d2.raw")];
        for (idx, dp) in dark_paths.iter().enumerate() {
            let jitter = if idx == 0 { -3.0 } else { 3.0 };
            let samples = synth_samples(w, h, |x, y| {
                synthetic_bias_adu(x, y) + synthetic_dark_current(x, y) + jitter
            });
            store.insert(
                dp.clone(),
                make_raw_decoded(
                    w as u32,
                    h as u32,
                    cfa.clone(),
                    samples,
                    wb,
                    Orientation::Normal,
                ),
            );
        }

        // Two flat frames (contain bias + tinted vignetted flat illumination).
        let flat_paths = vec![PathBuf::from("f1.raw"), PathBuf::from("f2.raw")];
        for (idx, fp) in flat_paths.iter().enumerate() {
            let jitter = if idx == 0 { -4.0 } else { 4.0 };
            let samples = synth_samples(w, h, |x, y| {
                let c = (cfa.color_at(x, y) as usize).min(2);
                synthetic_bias_adu(x, y) + gains[y * w + x] * flat_illum[c] + jitter
            });
            store.insert(
                fp.clone(),
                make_raw_decoded(
                    w as u32,
                    h as u32,
                    cfa.clone(),
                    samples,
                    wb,
                    Orientation::Normal,
                ),
            );
        }

        // Light frame captured vertically (Rotate270Cw) while darks/flats/bias were Normal.
        let light_path = PathBuf::from("light.raw");
        let light_samples = synth_samples(w, h, |x, y| {
            let c = (cfa.color_at(x, y) as usize).min(2);
            let scene_adu = (target[c] / wb[c]) * SPAN;
            synthetic_bias_adu(x, y) + synthetic_dark_current(x, y) + gains[y * w + x] * scene_adu
        });
        store.insert(
            light_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                light_samples,
                wb,
                Orientation::Rotate270Cw,
            ),
        );

        let mut seen_paths = Vec::new();
        let masters = Masters::build_with(
            &dark_paths,
            &flat_paths,
            &bias_paths,
            &stop,
            |p| seen_paths.push(p.to_path_buf()),
            map_loader(&store),
        )
        .unwrap();
        assert_eq!(seen_paths.len(), 6);
        assert!(masters.has_dark());
        assert!(masters.has_flat());
        assert!(masters.has_bias());
        assert_eq!(masters.dimensions(), Some((w as u32, h as u32)));

        let (cal, orientation) = masters
            .load_with(&light_path, &stop, map_loader(&store))
            .unwrap();
        assert_eq!(orientation, Orientation::Rotate270Cw);
        assert_eq!((cal.width, cal.height), (w as u32, h as u32));

        // Verify EVERY pixel, including the (8, 8) hot pixel and its 5x5 MHC neighbors.
        for y in 0..h {
            for x in 0..w {
                let px = cal.get(x as u32, y as u32);
                for c in 0..3 {
                    assert!(
                        (px[c] - target[c]).abs() < 2e-3,
                        "cfa={:?} at ({x},{y}) ch {c}: got {:?}, expected {target:?}",
                        cfa,
                        px
                    );
                }
            }
        }
    }
}

#[test]
fn raw_calibration_combinations_respect_black_point_and_avoid_double_subtraction() {
    let stop = AtomicBool::new(false);
    let (w, h) = (16usize, 16usize);
    let cfa = CfaPattern::RGGB;
    let wb = [1.0; 4];
    let target = [0.50f32, 0.35f32, 0.25f32];
    let gains = channel_normalized_gains(w, h, &cfa);
    let flat_illum = [8000.0f32, 10_000.0, 7000.0];

    // 1. Flat-only (no dark, no bias): must subtract `black_level` from BOTH flat and light!
    {
        let mut store = HashMap::new();
        let flat_path = PathBuf::from("flat.raw");
        let light_path = PathBuf::from("light.raw");
        let flat_samples = synth_samples(w, h, |x, y| {
            let c = (cfa.color_at(x, y) as usize).min(2);
            BLACK + gains[y * w + x] * flat_illum[c]
        });
        let light_samples = synth_samples(w, h, |x, y| {
            let c = (cfa.color_at(x, y) as usize).min(2);
            BLACK + gains[y * w + x] * target[c] * SPAN
        });
        store.insert(
            flat_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                flat_samples,
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            light_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                light_samples,
                wb,
                Orientation::Normal,
            ),
        );
        let masters =
            Masters::build_with(&[], &[flat_path], &[], &stop, |_| {}, map_loader(&store)).unwrap();
        let (cal, _) = masters
            .load_with(&light_path, &stop, map_loader(&store))
            .unwrap();
        for y in 0..h {
            for x in 0..w {
                let px = cal.get(x as u32, y as u32);
                for c in 0..3 {
                    assert!(
                        (px[c] - target[c]).abs() < 2e-3,
                        "flat-only mismatch at ({x},{y}): {px:?} vs {target:?}"
                    );
                }
            }
        }
    }

    // 2. Dark + Bias (no flat): dark already contains bias -> must NOT double-subtract bias!
    {
        let mut store = HashMap::new();
        let bias_path = PathBuf::from("bias.raw");
        let dark_path = PathBuf::from("dark.raw");
        let light_path = PathBuf::from("light.raw");
        store.insert(
            bias_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_samples(w, h, synthetic_bias_adu),
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            dark_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_samples(w, h, |x, y| {
                    synthetic_bias_adu(x, y) + synthetic_dark_current(x, y)
                }),
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            light_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_samples(w, h, |x, y| {
                    let c = (cfa.color_at(x, y) as usize).min(2);
                    synthetic_bias_adu(x, y) + synthetic_dark_current(x, y) + target[c] * SPAN
                }),
                wb,
                Orientation::Normal,
            ),
        );
        let mut seen = 0usize;
        let masters = Masters::build_with(
            &[dark_path],
            &[],
            &[bias_path],
            &stop,
            |_| seen += 1,
            map_loader(&store),
        )
        .unwrap();
        assert_eq!(seen, 2);
        let (cal, _) = masters
            .load_with(&light_path, &stop, map_loader(&store))
            .unwrap();
        for y in 0..h {
            for x in 0..w {
                let px = cal.get(x as u32, y as u32);
                for c in 0..3 {
                    assert!(
                        (px[c] - target[c]).abs() < 2e-3,
                        "dark+bias double-sub check failed at ({x},{y}): {px:?} vs {target:?}"
                    );
                }
            }
        }
    }

    // 3. Bias + Flat (no dark): flat subtracts bias, light subtracts bias.
    {
        let mut store = HashMap::new();
        let bias_path = PathBuf::from("bias.raw");
        let flat_path = PathBuf::from("flat.raw");
        let light_path = PathBuf::from("light.raw");
        store.insert(
            bias_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_samples(w, h, synthetic_bias_adu),
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            flat_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_samples(w, h, |x, y| {
                    let c = (cfa.color_at(x, y) as usize).min(2);
                    synthetic_bias_adu(x, y) + gains[y * w + x] * flat_illum[c]
                }),
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            light_path.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_samples(w, h, |x, y| {
                    let c = (cfa.color_at(x, y) as usize).min(2);
                    synthetic_bias_adu(x, y) + gains[y * w + x] * target[c] * SPAN
                }),
                wb,
                Orientation::Normal,
            ),
        );
        let masters = Masters::build_with(
            &[],
            &[flat_path],
            &[bias_path],
            &stop,
            |_| {},
            map_loader(&store),
        )
        .unwrap();
        let (cal, _) = masters
            .load_with(&light_path, &stop, map_loader(&store))
            .unwrap();
        for y in 0..h {
            for x in 0..w {
                let px = cal.get(x as u32, y as u32);
                for c in 0..3 {
                    assert!(
                        (px[c] - target[c]).abs() < 2e-3,
                        "bias+flat mismatch at ({x},{y}): {px:?} vs {target:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn raw_xtrans_full_calibration_recovers_scene() {
    let stop = AtomicBool::new(false);
    let (w, h) = (18usize, 18usize);
    let cfa = xtrans_pattern();
    let wb = [1.0; 4];
    let target = [0.60f32, 0.40f32, 0.25f32];
    let gains = channel_normalized_gains(w, h, &cfa);
    let flat_illum = [7500.0f32, 9500.0, 6500.0];

    let mut store = HashMap::new();
    let bias_p = PathBuf::from("xb.raw");
    let dark_p = PathBuf::from("xd.raw");
    let flat_p = PathBuf::from("xf.raw");
    let light_p = PathBuf::from("xl.raw");

    store.insert(
        bias_p.clone(),
        make_raw_decoded(
            w as u32,
            h as u32,
            cfa.clone(),
            synth_samples(w, h, synthetic_bias_adu),
            wb,
            Orientation::Normal,
        ),
    );
    store.insert(
        dark_p.clone(),
        make_raw_decoded(
            w as u32,
            h as u32,
            cfa.clone(),
            synth_samples(w, h, |x, y| {
                synthetic_bias_adu(x, y) + synthetic_dark_current(x, y)
            }),
            wb,
            Orientation::Normal,
        ),
    );
    store.insert(
        flat_p.clone(),
        make_raw_decoded(
            w as u32,
            h as u32,
            cfa.clone(),
            synth_samples(w, h, |x, y| {
                let c = (cfa.color_at(x, y) as usize).min(2);
                synthetic_bias_adu(x, y) + gains[y * w + x] * flat_illum[c]
            }),
            wb,
            Orientation::Normal,
        ),
    );
    store.insert(
        light_p.clone(),
        make_raw_decoded(
            w as u32,
            h as u32,
            cfa.clone(),
            synth_samples(w, h, |x, y| {
                let c = (cfa.color_at(x, y) as usize).min(2);
                synthetic_bias_adu(x, y)
                    + synthetic_dark_current(x, y)
                    + gains[y * w + x] * target[c] * SPAN
            }),
            wb,
            Orientation::Rotate180,
        ),
    );

    let masters = Masters::build_with(
        &[dark_p],
        &[flat_p],
        &[bias_p],
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    let (cal, ori) = masters
        .load_with(&light_p, &stop, map_loader(&store))
        .unwrap();
    assert_eq!(ori, Orientation::Rotate180);
    for y in 0..h {
        for x in 0..w {
            let px = cal.get(x as u32, y as u32);
            for c in 0..3 {
                assert!(
                    (px[c] - target[c]).abs() < 2e-3,
                    "X-Trans mismatch at ({x},{y}) ch {c}: {px:?} vs {target:?}"
                );
            }
        }
    }
}

#[test]
fn streaming_master_accumulation_matches_exact_mean_across_many_frames() {
    let stop = AtomicBool::new(false);
    let (w, h) = (8usize, 8usize);
    let cfa = CfaPattern::RGGB;
    let frame_count = 25usize;

    let mut store = HashMap::new();
    let mut dark_paths = Vec::with_capacity(frame_count);
    let mut expected_dark = vec![0.0f64; w * h];

    for k in 0..frame_count {
        let p = PathBuf::from(format!("dark_{k:02}.raw"));
        let samples = synth_samples(w, h, |x, y| {
            BLACK + 100.0 + ((k * 19 + x * 5 + y * 11) % 97) as f32
        });
        for (acc, &s) in expected_dark.iter_mut().zip(&samples) {
            *acc += f64::from(s);
        }
        store.insert(
            p.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                samples,
                [1.0; 4],
                Orientation::Normal,
            ),
        );
        dark_paths.push(p);
    }
    for v in &mut expected_dark {
        *v /= frame_count as f64;
    }

    // Light frame with constant signal 0.25 above the exact dark mean.
    let light_p = PathBuf::from("light.raw");
    let light_samples = synth_samples(w, h, |x, y| expected_dark[y * w + x] as f32 + 0.25 * SPAN);
    store.insert(
        light_p.clone(),
        make_raw_decoded(
            w as u32,
            h as u32,
            cfa,
            light_samples,
            [1.0; 4],
            Orientation::Normal,
        ),
    );

    let masters =
        Masters::build_with(&dark_paths, &[], &[], &stop, |_| {}, map_loader(&store)).unwrap();
    let (cal, _) = masters
        .load_with(&light_p, &stop, map_loader(&store))
        .unwrap();
    for px in &cal.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - 0.25).abs() < 1e-3,
                "streaming mean drift: got {px:?}"
            );
        }
    }
}

#[test]
fn flat_invalid_handling_rejects_unusable_flats_and_neutralizes_isolated_dead_sites() {
    let stop = AtomicBool::new(false);
    let (w, h) = (12usize, 12usize);
    let cfa = CfaPattern::RGGB;
    let wb = [1.0; 4];

    // Case A: Flat equal to black level (zero net signal) -> InvalidFlat.
    {
        let mut store = HashMap::new();
        let fp = PathBuf::from("zero_flat.raw");
        store.insert(
            fp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                vec![BLACK as u16; w * h],
                wb,
                Orientation::Normal,
            ),
        );
        let err =
            Masters::build_with(&[], &[fp], &[], &stop, |_| {}, map_loader(&store)).unwrap_err();
        assert!(
            matches!(err, CalibrationError::InvalidFlat { .. }),
            "expected InvalidFlat, got {err:?}"
        );
    }

    // Case B: Flat darker than bias -> InvalidFlat.
    {
        let mut store = HashMap::new();
        let bp = PathBuf::from("bias.raw");
        let fp = PathBuf::from("dark_flat.raw");
        store.insert(
            bp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                vec![600u16; w * h],
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            fp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                vec![550u16; w * h],
                wb,
                Orientation::Normal,
            ),
        );
        let err =
            Masters::build_with(&[], &[fp], &[bp], &stop, |_| {}, map_loader(&store)).unwrap_err();
        assert!(
            matches!(err, CalibrationError::InvalidFlat { .. }),
            "{err:?}"
        );
    }

    // Case C: Single dead channel (Blue == black level, R & G bright) -> InvalidFlat("Blue").
    {
        let mut store = HashMap::new();
        let fp = PathBuf::from("no_blue_flat.raw");
        let samples = synth_samples(w, h, |x, y| {
            let c = cfa.color_at(x, y);
            if c == 2 { BLACK } else { BLACK + 5000.0 }
        });
        store.insert(
            fp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                samples,
                wb,
                Orientation::Normal,
            ),
        );
        let err =
            Masters::build_with(&[], &[fp], &[], &stop, |_| {}, map_loader(&store)).unwrap_err();
        assert!(
            matches!(
                err,
                CalibrationError::InvalidFlat {
                    channel: "Blue",
                    ..
                }
            ),
            "expected Blue InvalidFlat, got {err:?}"
        );
        assert!(err.to_string().contains("Blue"));
    }

    // Case C2: >= 50% dark/zero pixels in flat -> InvalidFlat.
    {
        let mut store = HashMap::new();
        let fp = PathBuf::from("half_dark_flat.raw");
        let samples = synth_samples(w, h, |_, y| if y < h / 2 { BLACK } else { BLACK + 5000.0 });
        store.insert(
            fp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                samples,
                wb,
                Orientation::Normal,
            ),
        );
        let err =
            Masters::build_with(&[], &[fp], &[], &stop, |_| {}, map_loader(&store)).unwrap_err();
        assert!(
            matches!(err, CalibrationError::InvalidFlat { .. }),
            "{err:?}"
        );
    }

    // Case D: Valid flat with an isolated dead photosite (0 ADU at (6, 6)) -> neutralized safely,
    // no NaN/Inf/explosion, and remaining pixels keep exact unity gain.
    {
        let mut store = HashMap::new();
        let fp = PathBuf::from("dead_site_flat.raw");
        let lp = PathBuf::from("light.raw");
        let flat_samples = synth_samples(w, h, |x, y| {
            if x == 6 && y == 6 {
                BLACK
            } else {
                BLACK + 6000.0
            }
        });
        let light_samples = synth_samples(w, h, |_, _| BLACK + 0.4 * SPAN);
        store.insert(
            fp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa.clone(),
                flat_samples,
                wb,
                Orientation::Normal,
            ),
        );
        store.insert(
            lp.clone(),
            make_raw_decoded(
                w as u32,
                h as u32,
                cfa,
                light_samples,
                wb,
                Orientation::Normal,
            ),
        );
        let masters =
            Masters::build_with(&[], &[fp], &[], &stop, |_| {}, map_loader(&store)).unwrap();
        let (cal, _) = masters.load_with(&lp, &stop, map_loader(&store)).unwrap();
        for px in &cal.rgb {
            for c in 0..3 {
                assert!(px[c].is_finite(), "non-finite pixel after dead flat site");
                assert!(
                    (px[c] - 0.4).abs() < 1e-3,
                    "dead site distorted output: {px:?}"
                );
            }
        }
    }

    // Case E: Linear-RGB invalid flat (single dead channel) -> InvalidFlat("Green").
    {
        let fp = PathBuf::from("bad_lin_flat.fits");
        let err = Masters::build_with(
            &[],
            std::slice::from_ref(&fp),
            &[],
            &stop,
            |_| {},
            |_, _, _| {
                Ok(make_linear_loaded(
                    4,
                    4,
                    vec![[0.5, 0.0, 0.5]; 16],
                    Orientation::Normal,
                ))
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                CalibrationError::InvalidFlat {
                    channel: "Green",
                    ..
                }
            ),
            "expected Green InvalidFlat, got {err:?}"
        );
    }
}

#[test]
fn mismatched_dimensions_cfa_format_and_metadata_return_actionable_errors() {
    let stop = AtomicBool::new(false);
    let wb = [1.0; 4];
    let ok_dark = make_raw_decoded(
        8,
        8,
        CfaPattern::RGGB,
        vec![600; 64],
        wb,
        Orientation::Normal,
    );

    // 1. Dimension mismatch on light frame.
    let mut store = HashMap::new();
    let dp = PathBuf::from("d.raw");
    let bad_dim_lp = PathBuf::from("bad_dim.raw");
    store.insert(dp.clone(), ok_dark.clone());
    store.insert(
        bad_dim_lp.clone(),
        make_raw_decoded(
            10,
            8,
            CfaPattern::RGGB,
            vec![1000; 80],
            wb,
            Orientation::Normal,
        ),
    );
    let masters = Masters::build_with(
        std::slice::from_ref(&dp),
        &[],
        &[],
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    let err = masters
        .load_with(&bad_dim_lp, &stop, map_loader(&store))
        .unwrap_err();
    assert!(matches!(err, CalibrationError::DimensionMismatch { .. }));
    assert!(err.to_string().contains("10x8"));
    assert!(err.to_string().contains("8x8"));

    // 2. CFA mismatch (RGGB vs BGGR).
    let bad_cfa_lp = PathBuf::from("bad_cfa.raw");
    store.insert(
        bad_cfa_lp.clone(),
        make_raw_decoded(
            8,
            8,
            CfaPattern::BGGR,
            vec![1000; 64],
            wb,
            Orientation::Normal,
        ),
    );
    let err = masters
        .load_with(&bad_cfa_lp, &stop, map_loader(&store))
        .unwrap_err();
    assert!(matches!(err, CalibrationError::CfaMismatch { .. }));
    assert!(err.to_string().contains("BGGR"));

    // 3. Camera model mismatch.
    let bad_cam_lp = PathBuf::from("bad_cam.raw");
    let mut bad_cam = ok_dark.clone();
    bad_cam.metadata.model = "OtherBody".to_owned();
    store.insert(bad_cam_lp.clone(), bad_cam);
    let err = masters
        .load_with(&bad_cam_lp, &stop, map_loader(&store))
        .unwrap_err();
    assert!(matches!(err, CalibrationError::MetadataMismatch { .. }));
    assert!(err.to_string().contains("camera model"));

    // 4. Bit-depth mismatch (12-bit vs 14-bit).
    let bad_bits_lp = PathBuf::from("bad_bits.raw");
    let mut bad_bits = ok_dark.clone();
    bad_bits.metadata.bit_depth = 12;
    store.insert(bad_bits_lp.clone(), bad_bits);
    let err = masters
        .load_with(&bad_bits_lp, &stop, map_loader(&store))
        .unwrap_err();
    assert!(matches!(err, CalibrationError::MetadataMismatch { .. }));
    assert!(err.to_string().contains("bit depth"));

    // 5. Black-level mismatch (512 vs 2048).
    let bad_bl_lp = PathBuf::from("bad_bl.raw");
    let mut bad_bl = ok_dark.clone();
    if let DecodedPixels::RawMosaic { black_level, .. } = &mut bad_bl.pixels {
        *black_level = [2048.0; 4];
    }
    store.insert(bad_bl_lp.clone(), bad_bl);
    let err = masters
        .load_with(&bad_bl_lp, &stop, map_loader(&store))
        .unwrap_err();
    assert!(matches!(err, CalibrationError::MetadataMismatch { .. }));
    assert!(err.to_string().contains("black level"));

    // 6. Format mismatch (RAW mosaic master + Linear RGB light).
    let lin_lp = PathBuf::from("lin.fits");
    let err = masters
        .load_with(&lin_lp, &stop, |_, _, _| {
            Ok(make_linear_loaded(
                8,
                8,
                vec![[0.2; 3]; 64],
                Orientation::Normal,
            ))
        })
        .unwrap_err();
    assert!(matches!(err, CalibrationError::FormatMismatch { .. }));

    // 7. Non-finite pixel rejected cleanly.
    let err = validate_linear_pixels(
        &[[0.1, f32::NAN, 0.2]],
        1,
        FrameRole::Light,
        Path::new("nan.fits"),
    )
    .unwrap_err();
    assert!(matches!(err, CalibrationError::InvalidPixelData { .. }));
}

#[test]
fn size_bound_rejects_zero_and_over_64mp_before_expensive_processing() {
    let stop = AtomicBool::new(false);
    let p = Path::new("huge.raw");
    assert!(matches!(
        validate_dimensions(FrameRole::Light, p, 0, 100),
        Err(CalibrationError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        validate_dimensions(FrameRole::Light, p, 8000, 8000),
        Ok(64_000_000)
    ));
    assert!(matches!(
        validate_dimensions(FrameRole::Light, p, 8001, 8000),
        Err(CalibrationError::ImageTooLarge {
            pixels: 64_008_000,
            max_pixels: MAX_PIXELS,
            ..
        })
    ));
    assert!(matches!(
        validate_dimensions(FrameRole::Dark, p, u32::MAX, 2),
        Err(CalibrationError::ImageTooLarge { .. })
    ));

    // Pre-decode probe on an oversized PNG header (no full pixel payload needed!).
    let dir = TempDir::new("size_probe");
    let png_path = dir.join("oversized.png");
    let mut png_hdr = Vec::with_capacity(24);
    png_hdr.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png_hdr.extend_from_slice(&13u32.to_be_bytes());
    png_hdr.extend_from_slice(b"IHDR");
    png_hdr.extend_from_slice(&9000u32.to_be_bytes());
    png_hdr.extend_from_slice(&8000u32.to_be_bytes());
    fs::write(&png_path, &png_hdr).unwrap();

    let err = Masters::default().load(&png_path, &stop).unwrap_err();
    assert!(
        matches!(
            err,
            CalibrationError::ImageTooLarge {
                width: 9000,
                height: 8000,
                pixels: 72_000_000,
                ..
            }
        ),
        "expected ImageTooLarge from PNG pre-probe, got {err:?}"
    );

    // Pre-decode probe on an oversized FITS header (72 MP, below FITS's 80 MP cap,
    // rejected BEFORE decode_fits_linear allocates).
    let fits_path = dir.join("oversized.fits");
    let mut block = [b' '; FITS_BLOCK_BYTES];
    let cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        "NAXIS1  =                 9000",
        "NAXIS2  =                 8000",
        "END",
    ];
    for (card, text) in block
        .as_chunks_mut::<FITS_CARD_BYTES>()
        .0
        .iter_mut()
        .zip(cards)
    {
        card[..text.len()].copy_from_slice(text.as_bytes());
    }
    fs::write(&fits_path, block).unwrap();
    // The shared FITS reader also checks payload length before decoding.
    File::options()
        .write(true)
        .open(&fits_path)
        .unwrap()
        .set_len(FITS_BLOCK_BYTES as u64 + 72_000_000)
        .unwrap();

    let err = Masters::default().load(&fits_path, &stop).unwrap_err();
    assert!(
        matches!(
            err,
            CalibrationError::ImageTooLarge {
                width: 9000,
                height: 8000,
                pixels: 72_000_000,
                ..
            }
        ),
        "expected ImageTooLarge from FITS pre-probe, got {err:?}"
    );
}

#[test]
fn cancellation_aborts_build_and_load_promptly() {
    // 1. Pre-cancelled build does zero work and fires zero progress callbacks.
    let stop = AtomicBool::new(true);
    let mut hits = 0usize;
    let err = Masters::build(&[], &[], &[], &stop, |_| hits += 1).unwrap_err();
    assert!(matches!(err, CalibrationError::Cancelled));
    assert_eq!(hits, 0);

    // 2. Mid-build cancellation triggered inside progress callback stops before frame 2.
    let stop = AtomicBool::new(false);
    let darks = vec![PathBuf::from("d1.fits"), PathBuf::from("d2.fits")];
    let mut loader_calls = 0usize;
    let err = Masters::build_with(
        &darks,
        &[],
        &[],
        &stop,
        |p| {
            if p == Path::new("d2.fits") {
                stop.store(true, Ordering::Release);
            }
        },
        |_, _, c| {
            loader_calls += 1;
            check_cancel(c)?;
            Ok(make_linear_loaded(
                4,
                4,
                vec![[0.1; 3]; 16],
                Orientation::Normal,
            ))
        },
    )
    .unwrap_err();
    assert!(matches!(err, CalibrationError::Cancelled));
    assert_eq!(loader_calls, 2);

    // 3. Pre-cancelled load.
    let err = Masters::default()
        .load(Path::new("does_not_even_open.fits"), &stop)
        .unwrap_err();
    assert!(matches!(err, CalibrationError::Cancelled));

    // 4. Mid-load cancellation triggered during frame loading.
    let stop = AtomicBool::new(false);
    let err = Masters::default()
        .load_with(Path::new("mid.fits"), &stop, |_, _, c| {
            c.store(true, Ordering::Release);
            Ok(make_linear_loaded(
                4,
                4,
                vec![[0.2; 3]; 16],
                Orientation::Normal,
            ))
        })
        .unwrap_err();
    assert!(matches!(err, CalibrationError::Cancelled));
}

#[test]
fn disk_fits_calibration_roundtrip_and_missing_file_error() {
    let stop = AtomicBool::new(false);
    let dir = TempDir::new("fits_roundtrip");
    let (w, h) = (8u32, 6u32);
    let n = (w * h) as usize;

    let bias_rgb: Vec<[f32; 3]> = (0..n)
        .map(|i| [0.02 + (i % 5) as f32 * 0.002, 0.015, 0.025])
        .collect();
    let dark_curr: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            if i == 11 {
                [0.80, 0.05, 0.05]
            } else {
                [0.01, 0.012, 0.008]
            }
        })
        .collect();
    // Vignetting normalized to channel mean 1.0.
    let raw_vig: Vec<f32> = (0..n)
        .map(|i| synthetic_vignette_gain(i % w as usize, i / w as usize, w as usize, h as usize))
        .collect();
    let vig_mean = raw_vig.iter().copied().map(f64::from).sum::<f64>() as f32 / n as f32;
    let vig: Vec<f32> = raw_vig.iter().map(|&v| v / vig_mean).collect();

    let flat_illum = [0.60f32, 0.45, 0.30];
    // Preserve > 1.0 HDR highlight headroom on FITS light frames too.
    let target = [1.35f32, 0.52, 0.24];

    let bias_p = dir.join("bias.fits");
    let dark_p = dir.join("dark.fits");
    let flat_p = dir.join("flat.fits");
    let light_p = dir.join("light.fits");

    let write_fits = |path: &Path, rgb: &[[f32; 3]]| {
        let mut f = File::create(path).unwrap();
        write_fits_linear(&mut f, w, h, rgb, &stop).unwrap();
    };

    write_fits(&bias_p, &bias_rgb);
    let dark_rgb: Vec<[f32; 3]> = (0..n)
        .map(|i| std::array::from_fn(|c| bias_rgb[i][c] + dark_curr[i][c]))
        .collect();
    write_fits(&dark_p, &dark_rgb);
    let flat_rgb: Vec<[f32; 3]> = (0..n)
        .map(|i| std::array::from_fn(|c| bias_rgb[i][c] + vig[i] * flat_illum[c]))
        .collect();
    write_fits(&flat_p, &flat_rgb);
    let light_rgb: Vec<[f32; 3]> = (0..n)
        .map(|i| std::array::from_fn(|c| dark_rgb[i][c] + vig[i] * target[c]))
        .collect();
    write_fits(&light_p, &light_rgb);

    let mut progress_paths = Vec::new();
    let masters = Masters::build(
        std::slice::from_ref(&dark_p),
        std::slice::from_ref(&flat_p),
        std::slice::from_ref(&bias_p),
        &stop,
        |p| progress_paths.push(p.to_path_buf()),
    )
    .unwrap();
    assert_eq!(progress_paths, vec![bias_p, flat_p, dark_p]);

    let (cal, ori) = masters.load(&light_p, &stop).unwrap();
    assert_eq!(ori, Orientation::Normal);
    assert_eq!((cal.width, cal.height), (w, h));
    for (idx, px) in cal.rgb.iter().enumerate() {
        for c in 0..3 {
            assert!(
                (px[c] - target[c]).abs() < 1e-4,
                "FITS pixel {idx} ch {c}: got {px:?}, expected {target:?}"
            );
        }
    }

    // Missing file returns typed Decode error mentioning path.
    let missing = dir.join("missing.fits");
    let err = masters.load(&missing, &stop).unwrap_err();
    assert!(matches!(
        err,
        CalibrationError::Decode {
            role: FrameRole::Light,
            ..
        }
    ));
    assert!(err.to_string().contains("missing.fits"));
}

/// Writes a minimal uncompressed 8-bit RGB little-endian TIFF with an explicit EXIF orientation.
fn write_minimal_rgb_tiff(path: &Path, width: u32, height: u32, orientation_tag: u16, rgb: &[u8]) {
    assert_eq!(rgb.len(), (width * height * 3) as usize);
    let mut out = Vec::new();
    // TIFF header: little-endian "II", magic 42, IFD offset = 8.
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let entry_count: u16 = 10;
    let ifd_size = 2 + (entry_count as u32) * 12 + 4;
    let bits_offset = 8 + ifd_size;
    let data_offset = bits_offset + 6;
    let strip_bytes = rgb.len() as u32;

    out.extend_from_slice(&entry_count.to_le_bytes());
    let mut push_entry = |tag: u16, ty: u16, count: u32, val: u32| {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };
    push_entry(256, 4, 1, width); // ImageWidth (LONG)
    push_entry(257, 4, 1, height); // ImageLength (LONG)
    push_entry(258, 3, 3, bits_offset); // BitsPerSample (SHORT[3])
    push_entry(259, 3, 1, 1); // Compression = None
    push_entry(262, 3, 1, 2); // PhotometricInterpretation = RGB
    push_entry(273, 4, 1, data_offset); // StripOffsets
    push_entry(274, 3, 1, u32::from(orientation_tag)); // Orientation
    push_entry(277, 3, 1, 3); // SamplesPerPixel = 3
    push_entry(278, 4, 1, height); // RowsPerStrip
    push_entry(279, 4, 1, strip_bytes); // StripByteCounts
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD offset = 0

    // BitsPerSample values: [8, 8, 8].
    for _ in 0..3 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    out.extend_from_slice(rgb);
    fs::write(path, out).unwrap();
}

#[test]
fn disk_standard_tiff_calibration_keeps_native_unrotated_pixels_and_returns_orientation() {
    let stop = AtomicBool::new(false);
    let dir = TempDir::new("tiff_roundtrip");
    let (w, h) = (8u32, 6u32);
    let n = (w * h) as usize;

    let dark_path = dir.join("dark.tif");
    let flat_path = dir.join("flat.tif");
    let light_path = dir.join("light.tif");

    // Uniform sRGB values -> valid linear RGB dark, flat, light; light has EXIF orientation 6 (Rotate90Cw).
    write_minimal_rgb_tiff(&dark_path, w, h, 1, &vec![40u8; n * 3]);
    write_minimal_rgb_tiff(&flat_path, w, h, 1, &vec![200u8; n * 3]);
    write_minimal_rgb_tiff(&light_path, w, h, 6, &vec![180u8; n * 3]);

    let masters = Masters::build(&[dark_path], &[flat_path], &[], &stop, |_| {}).unwrap();
    let (cal, orientation) = masters.load(&light_path, &stop).unwrap();

    // Native unrotated dimensions (8x6, NOT swapped to 6x8) and EXIF orientation preserved.
    assert_eq!((cal.width, cal.height), (w, h));
    assert_eq!(orientation, Orientation::Rotate90Cw);
    for px in &cal.rgb {
        for c in 0..3 {
            assert!(px[c].is_finite() && px[c] > 0.3 && px[c] < 0.6, "{px:?}");
        }
    }
}
