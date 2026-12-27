//! Mathematically calibrated 14-bit synthetic Bayer RGGB RAW generator for testing.

use crate::{DecodedImage, DecodedPixels};
use rawr_color::{Mat3, SRGB_TO_REC2020};
use rawr_core::{CfaPattern, Orientation, PhotoMetadata};
use rayon::prelude::*;
use std::time::Instant;

/// Generates a mathematically calibrated 14-bit synthetic Bayer RGGB RAW test image.
///
/// Includes:
/// - Smooth HDR sunset sky + specular sun highlight (> 1.0 raw headroom for AgX / highlight tests)
/// - 18% middle-gray band and -4 EV to +3 EV dynamic-range step wedge
/// - 12 Macbeth-inspired ColorChecker swatches (including skin tones & deep primaries)
/// - High-frequency radial zone plate for inspecting Bayer demosaic sharpness
pub fn generate_synthetic_bayer_raw(width: u32, height: u32) -> DecodedImage {
    let start = Instant::now();
    // Ensure even dimensions for Bayer 2x2 alignment
    let w = (width & !1).max(64);
    let h = (height & !1).max(64);

    let black = 512.0f32;
    let white = 16383.0f32; // 14-bit sensor ceiling
    let range = white - black;
    // Typical daylight camera WB gains (inverse applied when simulating raw sensor exposure)
    let wb = [2.05f32, 1.0, 1.55, 1.0];

    let swatches: [[f32; 3]; 12] = [
        [0.19, 0.11, 0.08], // dark skin
        [0.54, 0.34, 0.25], // light skin
        [0.14, 0.22, 0.37], // blue sky
        [0.13, 0.19, 0.08], // foliage
        [0.26, 0.21, 0.42], // blue flower
        [0.17, 0.48, 0.42], // bluish green
        [0.64, 0.24, 0.05], // orange
        [0.10, 0.14, 0.46], // purplish blue
        [0.54, 0.11, 0.14], // moderate red
        [0.16, 0.07, 0.20], // purple
        [0.37, 0.51, 0.08], // yellow green
        [0.72, 0.42, 0.04], // orange yellow
    ];

    let mut samples = vec![0u16; (w as usize) * (h as usize)];
    samples
        .par_chunks_exact_mut(w as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let v = y as f32 / h as f32;
            for (x, dst) in row.iter_mut().enumerate() {
                let u = x as f32 / w as f32;

                // Scene linear Rec.2020 radiance before sensor simulation
                let mut scene = if v < 0.52 {
                    // Sunset sky gradient + HDR solar disc + mountain silhouettes
                    let horizon = (v / 0.52).powf(1.4);
                    let mut sky = [
                        0.06 + 1.45 * horizon * horizon,
                        0.12 + 0.62 * horizon,
                        0.38 * (1.0 - horizon * 0.65) + 0.12 * horizon,
                    ];

                    // Bright HDR sun disc for testing AgX highlight roll-off & exposure recovery
                    let dx = (u - 0.72) * (w as f32 / h as f32);
                    let dy = v - 0.28;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let sun = (-dist * dist * 160.0).exp() * 3.8 + (-dist * 10.0).exp() * 0.85;
                    sky[0] += sun * 1.15;
                    sky[1] += sun * 0.88;
                    sky[2] += sun * 0.55;

                    // Layered distant mountain ridges (shadow recovery test!)
                    let ridge1 = 0.41 + 0.055 * (u * 9.0).sin() + 0.025 * (u * 23.0).cos();
                    let ridge2 = 0.46 + 0.035 * (u * 14.0 + 1.3).sin() + 0.015 * (u * 37.0).cos();
                    if v > ridge2 {
                        let shade = 0.012 + 0.018 * (u * 60.0 + v * 40.0).sin().abs();
                        [shade * 0.85, shade * 0.95, shade * 1.15]
                    } else if v > ridge1 {
                        let haze = 0.045 + 0.03 * (1.0 - (v - ridge1) * 12.0).clamp(0.0, 1.0);
                        [haze * 0.9, haze * 0.95, haze * 1.35]
                    } else {
                        sky
                    }
                } else if v < 0.66 {
                    // 12-stop EV dynamic range ramp (-4.5 EV .. +2.5 EV around 0.18 gray)
                    let ev = -4.5 + u * 7.0;
                    let lum = 0.18 * 2.0f32.powf(ev);
                    [lum, lum, lum]
                } else {
                    // Bottom strip: 12 ColorChecker patches on left (0..0.72) + zone plate on right (0.72..1.0)
                    if u < 0.72 {
                        let gx = ((u / 0.72) * 6.0).floor() as usize;
                        let gy = (((v - 0.66) / 0.34) * 2.0).floor() as usize;
                        let cell_u = ((u / 0.72) * 6.0).fract();
                        let cell_v = (((v - 0.66) / 0.34) * 2.0).fract();
                        if cell_u < 0.08 || cell_u > 0.92 || cell_v < 0.10 || cell_v > 0.90 {
                            [0.025, 0.025, 0.025] // dark matte frame
                        } else {
                            let idx = (gy.min(1) * 6 + gx.min(5)).min(11);
                            SRGB_TO_REC2020.mul_vec(swatches[idx])
                        }
                    } else {
                        // Resolution test zone plate (concentric high-frequency rings)
                        let cx = (u - 0.86) * (w as f32 / h as f32);
                        let cy = v - 0.83;
                        let r2 = cx * cx + cy * cy;
                        let ring = 0.5 + 0.5 * (r2 * 2400.0).cos();
                        let val = 0.03 + 0.42 * ring;
                        [val, val, val]
                    }
                };

                // Simulate raw sensor exposure (divide by camera WB so GPU WB restores neutral)
                let c = CfaPattern::RGGB.color_at(x, y) as usize;
                scene[c] = (scene[c] / wb[c]).max(0.0);
                // Sensor clips at 1.0 raw ceiling (black..white)
                let sensor_val = (black + scene[c].clamp(0.0, 1.0) * range).round();
                *dst = sensor_val as u16;
            }
        });

    let metadata = PhotoMetadata {
        path: None,
        display_name: "Synthetic_14bit_Test.RAW".to_owned(),
        make: "RAWR Virtual Lab".to_owned(),
        model: "14-bit Calibration Sensor".to_owned(),
        raw_make: Some("RAWR Virtual Lab".to_owned()),
        raw_model: Some("14-bit Calibration Sensor".to_owned()),
        lens: Some("50mm f/1.4 Reference".to_owned()),
        lens_make: None,
        lens_mount: None,
        lens_spec: Some([50.0, 50.0, 1.4, 1.4]),
        width: w,
        height: h,
        bit_depth: 14,
        iso: Some(100),
        shutter_speed: Some("1/250s".to_owned()),
        aperture: Some(2.8),
        focal_length_mm: Some(50.0),
        focal_length_35mm: Some(50.0),
        subject_distance_m: Some(10.0),
        sensor_crop_factor: Some(1.0),
        is_raw: true,
        embedded_optics: None,
        capture_date: None,
        gps_lat: None,
        gps_lon: None,
        capture_timestamp_unix: None,
        orientation: Orientation::Normal,
        cfa_label: CfaPattern::RGGB.label().to_owned(),
        decoder_backend: "synthetic-bayer-14bit".to_owned(),
        decode_ms: start.elapsed().as_secs_f32() * 1000.0,
    };

    DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa: CfaPattern::RGGB,
            black_level: [black; 4],
            white_level: [white; 4],
            wb_coeffs: wb,
            cam_to_rec2020: Mat3::IDENTITY,
        },
        metadata,
    }
}
