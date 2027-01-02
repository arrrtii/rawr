use super::super::distortion;
use super::super::stars::{Alignment, Report, Star};
use super::geometry::{clip_axis_range, polygon_area};
use super::warp::{BaseAffine, invert_warp_point};
use super::*;
use std::sync::atomic::AtomicBool;

fn identity_alignment() -> Alignment {
    Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 16,
        rms: 0.0,
    }
}

fn shift_warp(w: u32, h: u32, dx: f32, dy: f32) -> Warp {
    Warp {
        transform: Alignment {
            dx,
            dy,
            ..identity_alignment()
        },
        distortion: None,
        original: [w, h],
    }
}

fn rotated_warp(w: u32, h: u32, angle: f32, dx: f32, dy: f32) -> Warp {
    let (s, c) = angle.sin_cos();
    let cx = 0.5 * (w as f32 - 1.0);
    let cy = 0.5 * (h as f32 - 1.0);
    Warp {
        transform: Alignment {
            a: c,
            b: s,
            dx: cx - (c * cx - s * cy) + dx,
            dy: cy - (s * cx + c * cy) + dy,
            matches: 32,
            rms: 0.0,
        },
        distortion: None,
        original: [w, h],
    }
}

fn uniform_frame(w: u32, h: u32, color: [f32; 3]) -> LinearFrame {
    LinearFrame {
        width: w,
        height: h,
        rgb: vec![color; (w as usize) * (h as usize)],
    }
}

/// Evaluates a continuous scene with a close binary star pair separated by
/// 1.5 native pixels (= 3.0 output subpixels):
/// - star 1 at `(10.25, 10.25)` -> 2x output pixel `(21, 21)`
/// - valley at `(10.75, 10.25)` and `(11.25, 10.25)` -> output pixels `(22, 21)`, `(23, 21)`
/// - star 2 at `(11.75, 10.25)` -> 2x output pixel `(24, 21)`
fn binary_pair_scene(x_ref: f64, y_ref: f64) -> [f32; 3] {
    let sigma = 0.28f64;
    let inv_2s2 = 0.5 / (sigma * sigma);
    let s1 = (-((x_ref - 10.25).powi(2) + (y_ref - 10.25).powi(2)) * inv_2s2).exp();
    let s2 = (-((x_ref - 11.75).powi(2) + (y_ref - 10.25).powi(2)) * inv_2s2).exp();
    [
        (0.02 + 2.0 * s1 + 2.0 * s2) as f32,
        (0.02 + 1.6 * s1 + 1.8 * s2) as f32,
        (0.02 + 1.0 * s1 + 2.2 * s2) as f32,
    ]
}

/// Integrates a continuous scene over each native `1x1` sensor pixel shifted by
/// `(dx, dy)` where `warp.map(x_ref, y_ref) = [x_ref + dx, y_ref + dy]`.
fn sample_shifted_scene<F>(w: u32, h: u32, dx: f32, dy: f32, scene: F) -> LinearFrame
where
    F: Fn(f64, f64) -> [f32; 3],
{
    let mut frame = LinearFrame::zeros(w, h);
    for v in 0..h {
        for u in 0..w {
            let mut acc = [0.0f64; 3];
            for sy in 0..4 {
                let oy = (sy as f64 + 0.5) * 0.25 - 0.5;
                let y_ref = f64::from(v) + oy - f64::from(dy);
                for sx in 0..4 {
                    let ox = (sx as f64 + 0.5) * 0.25 - 0.5;
                    let x_ref = f64::from(u) + ox - f64::from(dx);
                    let px = scene(x_ref, y_ref);
                    for c in 0..3 {
                        acc[c] += f64::from(px[c]);
                    }
                }
            }
            frame.rgb[(v as usize) * (w as usize) + (u as usize)] = acc.map(|v| (v / 16.0) as f32);
        }
    }
    frame
}

fn bilinear_upsample_2x(frame: &LinearFrame) -> LinearFrame {
    let (out_w, out_h) = (frame.width * 2, frame.height * 2);
    let mut out = LinearFrame::zeros(out_w, out_h);
    for oy in 0..out_h {
        let ry = 0.5 * (oy as f32 + 0.5) - 0.5;
        for ox in 0..out_w {
            let rx = 0.5 * (ox as f32 + 0.5) - 0.5;
            out.rgb[(oy as usize) * (out_w as usize) + (ox as usize)] =
                frame.sample_bilinear(rx, ry);
        }
    }
    out
}

#[test]
fn subpixel_dithers_preserve_detail_and_outperform_bilinear_and_unit_pixfrac() {
    let stop = AtomicBool::new(false);
    let (w, h) = (24u32, 24u32);
    let dithers = [
        (-0.25f32, -0.25f32),
        (0.25, -0.25),
        (-0.25, 0.25),
        (0.25, 0.25),
    ];
    let frames: Vec<LinearFrame> = dithers
        .iter()
        .map(|&(dx, dy)| sample_shifted_scene(w, h, dx, dy, binary_pair_scene))
        .collect();
    let base = sample_shifted_scene(w, h, 0.0, 0.0, binary_pair_scene);

    let mut d_sharp = Drizzle::new(w, h, 0.5).unwrap();
    let mut d_wide = Drizzle::new(w, h, 1.0).unwrap();
    for (frame, &(dx, dy)) in frames.iter().zip(dithers.iter()) {
        let warp = Some(shift_warp(w, h, dx, dy));
        d_sharp
            .push(frame, warp, 1.0, [0.0; 3], 1.0, &stop)
            .unwrap();
        d_wide.push(frame, warp, 1.0, [0.0; 3], 1.0, &stop).unwrap();
    }

    let (sharp, sharp_holes) = d_sharp.finish(&base, &stop).unwrap();
    let (wide, wide_holes) = d_wide.finish(&base, &stop).unwrap();
    let bilinear = bilinear_upsample_2x(&base);

    assert_eq!((sharp.width, sharp.height), (w * 2, h * 2));
    assert_eq!(sharp_holes, 0);
    assert_eq!(wide_holes, 0);

    // Output subpixel (21, 21) = star 1, (22, 21)/(23, 21) = valley, (24, 21) = star 2.
    let s_p1 = sharp.get(21, 21)[0];
    let s_val = sharp.get(22, 21)[0].max(sharp.get(23, 21)[0]);
    let s_p2 = sharp.get(24, 21)[0];
    let w_p1 = wide.get(21, 21)[0];
    let w_val = wide.get(22, 21)[0].max(wide.get(23, 21)[0]);
    let b_p1 = bilinear.get(21, 21)[0];
    let b_val = bilinear.get(22, 21)[0].max(bilinear.get(23, 21)[0]);

    let sharp_contrast = s_p1.min(s_p2) - s_val;
    let wide_contrast = w_p1 - w_val;
    let bilinear_contrast = b_p1 - b_val;
    assert!(
        sharp_contrast > 0.20,
        "expected resolved binary valley with pixfrac=0.5: p1={s_p1}, val={s_val}, p2={s_p2}"
    );
    assert!(
        s_p1 > w_p1 + 0.15 && sharp_contrast > wide_contrast + 0.15,
        "pixfrac=0.5 should be sharper than pixfrac=1.0: sharp=({s_p1},{s_val}) wide=({w_p1},{w_val})"
    );
    assert!(
        s_p1 > b_p1 + 0.20 && sharp_contrast > bilinear_contrast + 0.15,
        "pixfrac=0.5 should preserve detail better than bilinear upsampling: sharp=({s_p1},{s_val}) bilinear=({b_p1},{b_val})"
    );

    // Verify flux-density conservation over the interior region containing both stars.
    let mut in_flux = 0.0f64;
    for y in 4..20 {
        for x in 4..20 {
            in_flux += f64::from(base.get(x, y)[0]);
        }
    }
    let mut out_flux = 0.0f64;
    for oy in 8..40 {
        for ox in 8..40 {
            out_flux += f64::from(sharp.get(ox, oy)[0]) * 0.25;
        }
    }
    assert!(
        (out_flux - in_flux).abs() / in_flux < 0.02,
        "flux conservation failed: in={in_flux}, out={out_flux}"
    );
}

#[test]
fn flux_density_preserved_for_rgb_mono_and_signed_hdr() {
    let stop = AtomicBool::new(false);
    let (w, h) = (16u32, 12u32);
    let hdr_rgb = [14.25f32, -0.375f32, 0.875f32];
    let f0 = uniform_frame(w, h, hdr_rgb);
    let f1 = uniform_frame(w, h, hdr_rgb);

    let mut drizzle = Drizzle::new(w, h, 0.6).unwrap();
    drizzle.push(&f0, None, 1.0, [0.0; 3], 1.0, &stop).unwrap();
    drizzle
        .push(
            &f1,
            Some(rotated_warp(w, h, 0.31, 0.4, -0.2)),
            1.0,
            [0.0; 3],
            1.5,
            &stop,
        )
        .unwrap();
    let (out, holes) = drizzle.finish(&f0, &stop).unwrap();
    assert_eq!(holes, 0);
    for px in &out.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - hdr_rgb[c]).abs() < 1e-4,
                "signed HDR flux density mismatch in ch {c}: got {px:?}, expected {hdr_rgb:?}"
            );
        }
    }

    // Mono frames stored as equal-channel [v, v, v] must stay bit-exact monochrome.
    let mut mono = LinearFrame::zeros(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = -0.25 + 0.05 * x as f32 + 0.1 * y as f32;
            mono.rgb[(y as usize) * (w as usize) + (x as usize)] = [v; 3];
        }
    }
    let mut m_drizzle = Drizzle::new(w, h, 0.7).unwrap();
    m_drizzle
        .push(&mono, None, 1.25, [-0.1; 3], 1.0, &stop)
        .unwrap();
    m_drizzle
        .push(
            &mono,
            Some(rotated_warp(w, h, -0.42, 0.35, 0.15)),
            0.8,
            [0.05; 3],
            2.0,
            &stop,
        )
        .unwrap();
    let (m_out, m_holes) = m_drizzle.finish(&mono, &stop).unwrap();
    assert_eq!(m_holes, 0);
    for px in &m_out.rgb {
        assert_eq!(px[0].to_bits(), px[1].to_bits());
        assert_eq!(px[1].to_bits(), px[2].to_bits());
    }
}

#[test]
fn uncovered_holes_are_counted_and_filled_from_reference_fallback() {
    let stop = AtomicBool::new(false);
    let (w, h) = (8u32, 6u32);
    let donor_val = [2.0f32, 1.0f32, 0.5f32];
    let base_val = [-0.2f32, 0.3f32, 0.7f32];
    let donor = uniform_frame(w, h, donor_val);
    let base = uniform_frame(w, h, base_val);

    // 1. Subpixel shift (+0.25, +0.25) with pixfrac=0.4 places every 0.8x0.8 output
    //    drop completely inside (even, even) output pixels, leaving 3/4 as holes.
    let mut d_interior = Drizzle::new(w, h, 0.4).unwrap();
    d_interior
        .push(
            &donor,
            Some(shift_warp(w, h, 0.25, 0.25)),
            1.0,
            [0.0; 3],
            1.0,
            &stop,
        )
        .unwrap();
    let (out, holes) = d_interior.finish(&base, &stop).unwrap();
    assert_eq!(holes, 3 * (w as usize) * (h as usize));
    for oy in 0..(h * 2) {
        for ox in 0..(w * 2) {
            let expected = if ox.is_multiple_of(2) && oy.is_multiple_of(2) {
                donor_val
            } else {
                base_val
            };
            let px = out.get(ox, oy);
            for c in 0..3 {
                assert!(
                    (px[c] - expected[c]).abs() < 1e-5,
                    "at ({ox},{oy}) ch {c}: got {px:?}, expected {expected:?}"
                );
            }
        }
    }

    // 2. Large translation leaves border strips uncovered and falls back to base.
    let mut d_border = Drizzle::new(w, h, 1.0).unwrap();
    d_border
        .push(
            &donor,
            Some(shift_warp(w, h, 2.0, 1.0)),
            1.0,
            [0.0; 3],
            1.0,
            &stop,
        )
        .unwrap();
    let (border_out, border_holes) = d_border.finish(&base, &stop).unwrap();
    let covered = (2 * (w as usize - 2)) * (2 * (h as usize - 1));
    assert_eq!(border_holes, (4 * (w as usize) * (h as usize)) - covered);
    assert_eq!(border_out.get(2 * w - 1, 2 * h - 1), base_val);
    assert_eq!(border_out.get(0, 0), donor_val);

    // 3. Non-finite source pixels create localized holes without NaN/Inf leakage.
    let mut bad = uniform_frame(4, 4, [1.0; 3]);
    bad.rgb[5] = [f32::NAN, 1.0, 1.0];
    bad.rgb[10] = [1.0, f32::INFINITY, 1.0];
    let mut bad_base = uniform_frame(4, 4, [0.25, 0.5, 0.75]);
    bad_base.rgb[5] = [f32::NAN; 3];
    let mut d_bad = Drizzle::new(4, 4, 1.0).unwrap();
    d_bad.push(&bad, None, 1.0, [0.0; 3], 1.0, &stop).unwrap();
    let (bad_out, bad_holes) = d_bad.finish(&bad_base, &stop).unwrap();
    assert_eq!(bad_holes, 8);
    assert!(
        bad_out
            .rgb
            .iter()
            .all(|px| px.iter().all(|v| v.is_finite())),
        "non-finite input or base must never produce non-finite output"
    );
}

#[test]
fn photometric_normalization_and_relative_weighting_work_across_scales() {
    let stop = AtomicBool::new(false);
    let (w, h) = (10u32, 8u32);
    let base = uniform_frame(w, h, [0.0; 3]);
    let f0 = uniform_frame(w, h, [0.4, 0.2, 0.8]);
    let f1 = uniform_frame(w, h, [1.0, 0.5, 0.25]);

    // f0 normalized: 2.0 * [0.4, 0.2, 0.8] + [-0.3, 0.1, -0.6] = [0.5, 0.5, 1.0] (w=1)
    // f1 normalized: 0.5 * [1.0, 0.5, 0.25] + [0.8, -0.15, 0.075] = [1.3, 0.1, 0.2] (w=3)
    // Weighted mean: (1*n0 + 3*n1)/4 = [1.1, 0.2, 0.4]
    let mut drizzle = Drizzle::new(w, h, 0.8).unwrap();
    drizzle
        .push(&f0, None, 2.0, [-0.3, 0.1, -0.6], 1.0, &stop)
        .unwrap();
    drizzle
        .push(&f1, None, 0.5, [0.8, -0.15, 0.075], 3.0, &stop)
        .unwrap();
    let (out, holes) = drizzle.finish(&base, &stop).unwrap();
    assert_eq!(holes, 0);
    let expected = [1.1f32, 0.2f32, 0.4f32];
    for px in &out.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - expected[c]).abs() < 1e-5,
                "weighted normalized mismatch ch {c}: got {px:?}, expected {expected:?}"
            );
        }
    }

    // Extreme weight ratio triggers accumulator rescaling without losing coverage
    // in regions covered only by the low-weight frame.
    let mut extreme = Drizzle::new(w, h, 1.0).unwrap();
    extreme
        .push(&f0, None, 1.0, [0.0; 3], 1e-12, &stop)
        .unwrap();
    extreme
        .push(
            &f1,
            Some(shift_warp(w, h, 4.0, 0.0)),
            1.0,
            [0.0; 3],
            1e12,
            &stop,
        )
        .unwrap();
    let (ext_out, ext_holes) = extreme.finish(&base, &stop).unwrap();
    assert_eq!(ext_holes, 0);
    for c in 0..3 {
        assert!((ext_out.get(2, 2)[c] - f1.rgb[0][c]).abs() < 1e-4);
        assert!((ext_out.get(2 * w - 1, 2)[c] - f0.rgb[0][c]).abs() < 1e-4);
    }
}

#[test]
fn rotated_quad_overlap_conserves_exact_area_and_aligns_stars() {
    // 1. Geometric partition-of-unity check for arbitrary rotated square drops.
    let center = [17.37, 13.81];
    for &deg in &[0.0f64, 15.0, 30.0, 45.0, 73.0, 90.0, 137.5] {
        let (s, c) = deg.to_radians().sin_cos();
        for &pixfrac in &[0.4f64, 0.65, 1.0] {
            let r = pixfrac;
            let corners = [[-r, -r], [r, -r], [r, r], [-r, r]];
            let quad =
                corners.map(|[lx, ly]| [center[0] + c * lx - s * ly, center[1] + s * lx + c * ly]);
            let expected_area = (2.0 * r) * (2.0 * r);
            assert!((polygon_area(&quad) - expected_area).abs() < 1e-12);

            let mut sum_area = 0.0f64;
            for oy in 10..20 {
                let (strip_pts, strip_len) = clip_axis_range(&quad, 1, oy as f64, (oy + 1) as f64);
                if strip_len < 3 {
                    continue;
                }
                for ox in 13..23 {
                    let (cell_pts, cell_len) =
                        clip_axis_range(&strip_pts[..strip_len], 0, ox as f64, (ox + 1) as f64);
                    sum_area += polygon_area(&cell_pts[..cell_len]);
                }
            }
            assert!(
                (sum_area - expected_area).abs() < 1e-12,
                "deg={deg} pixfrac={pixfrac}: sum_area={sum_area}, expected={expected_area}"
            );
        }
    }

    // 2. End-to-end multi-angle rotated starfield alignment.
    let stop = AtomicBool::new(false);
    let (w, h) = (32u32, 32u32);
    let star_ref = [19.25f64, 12.75f64];
    let sigma = 0.9f64;
    let render_for_warp = |warp: Warp| -> LinearFrame {
        let affine = BaseAffine::from_warp(warp, w as usize, h as usize).unwrap();
        let mut frame = LinearFrame::zeros(w, h);
        for v in 0..h {
            for u in 0..w {
                let [x_ref, y_ref] = affine.base_inv_orig(f64::from(u), f64::from(v));
                let r2 = (x_ref - star_ref[0]).powi(2) + (y_ref - star_ref[1]).powi(2);
                let g = (-0.5 * r2 / (sigma * sigma)).exp() as f32;
                frame.rgb[(v as usize) * (w as usize) + (u as usize)] = [g, 0.7 * g, 0.4 * g];
            }
        }
        frame
    };

    let base_warp = rotated_warp(w, h, 0.0, 0.0, 0.0);
    let base = render_for_warp(base_warp);
    let angles = [0.0f32, 0.27, -0.51, 0.785, std::f32::consts::FRAC_PI_2];
    let mut drizzle = Drizzle::new(w, h, 0.6).unwrap();
    for (idx, &angle) in angles.iter().enumerate() {
        let dx = if idx.is_multiple_of(2) { 0.25 } else { -0.25 };
        let dy = if idx < 2 { 0.15 } else { -0.2 };
        let warp = rotated_warp(w, h, angle, dx, dy);
        let donor = render_for_warp(warp);
        drizzle
            .push(&donor, Some(warp), 1.0, [0.0; 3], 1.0, &stop)
            .unwrap();
    }
    let (out, holes) = drizzle.finish(&base, &stop).unwrap();
    assert_eq!(holes, 0);

    let (mut sum_w, mut sum_x, mut sum_y) = (0.0f64, 0.0f64, 0.0f64);
    for oy in 16..38 {
        for ox in 30..50 {
            let val = f64::from(out.get(ox, oy)[0]);
            sum_w += val;
            sum_x += val * (ox as f64 + 0.5);
            sum_y += val * (oy as f64 + 0.5);
        }
    }
    let expected_cx = 2.0 * (star_ref[0] + 0.5);
    let expected_cy = 2.0 * (star_ref[1] + 0.5);
    assert!(
        (sum_x / sum_w - expected_cx).hypot(sum_y / sum_w - expected_cy) < 0.08,
        "rotated star centroid drifted: got ({},{}), expected ({expected_cx},{expected_cy})",
        sum_x / sum_w,
        sum_y / sum_w
    );

    // 3. Single 37-degree rotated frame at pixfrac=1.0 conserves integrated flux density.
    let single_warp = rotated_warp(w, h, 37.0f32.to_radians(), 0.2, -0.3);
    let single_donor = render_for_warp(single_warp);
    let mut d_flux = Drizzle::new(w, h, 1.0).unwrap();
    d_flux
        .push(&single_donor, Some(single_warp), 1.0, [0.0; 3], 1.0, &stop)
        .unwrap();
    let (flux_out, _) = d_flux.finish(&base, &stop).unwrap();
    let in_flux: f64 = single_donor.rgb.iter().map(|p| f64::from(p[0])).sum();
    let mut out_flux = 0.0f64;
    for oy in 12..44 {
        for ox in 24..56 {
            out_flux += f64::from(flux_out.get(ox, oy)[0]) * 0.25;
        }
    }
    assert!(
        (out_flux - in_flux).abs() / in_flux < 1e-3,
        "rotated flux conservation failed: in={in_flux}, out={out_flux}"
    );
}

#[test]
fn proxy_scaling_and_distortion_model_invert_accurately() {
    let stop = AtomicBool::new(false);
    let (orig_w, orig_h) = (320u32, 240u32);
    let (proxy_w, proxy_h) = (80u32, 60u32);
    let proxy_scale = 0.25f32;

    // Fit a real radial distortion model in original coordinates with centered rotation.
    let base_align = rotated_warp(orig_w, orig_h, 0.08, 2.0, -1.5).transform;
    let cx = 0.5 * (orig_w as f32 - 1.0);
    let cy = 0.5 * (orig_h as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (orig_w as f32).hypot(orig_h as f32));
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let factor = 1.0 - 0.025 * (u * u + v * v);
        base_align.map(cx + (x - cx) * factor, cy + (y - cy) * factor)
    };

    let mut ref_stars = Vec::new();
    let mut donor_stars = Vec::new();
    for gy in 0..8 {
        for gx in 0..8 {
            let x = 20.0 + (orig_w as f32 - 40.0) * (gx as f32 / 7.0);
            let y = 16.0 + (orig_h as f32 - 32.0) * (gy as f32 / 7.0);
            let [u, v] = truth(x, y);
            ref_stars.push(Star {
                x,
                y,
                flux: 1.0,
                fwhm: 2.0,
                elongation: 1.0,
            });
            if (0.0..orig_w as f32).contains(&u) && (0.0..orig_h as f32).contains(&v) {
                donor_stars.push(Star {
                    x: u,
                    y: v,
                    flux: 1.0,
                    fwhm: 2.0,
                    elongation: 1.0,
                });
            }
        }
    }
    let make_report = |stars| Report {
        width: orig_w,
        height: orig_h,
        stars,
        fwhm: 2.0,
        elongation: 1.0,
        background: 0.01,
        noise: 0.001,
        quality: 0.9,
        streaks: Vec::new(),
    };
    let model = distortion::fit(
        &make_report(ref_stars),
        &make_report(donor_stars),
        base_align,
        &stop,
    )
    .unwrap()
    .expect("expected distortion model fit");

    let warp = Warp {
        transform: base_align,
        distortion: Some(model),
        original: [orig_w, orig_h],
    };

    // 1. Direct round-trip inversion check across the interior original frame.
    let affine = BaseAffine::from_warp(warp, proxy_w as usize, proxy_h as usize).unwrap();
    let mut max_inv_err = 0.0f64;
    for gy in 1..8 {
        let y = (orig_h as f32 - 1.0) * (gy as f32 / 8.0);
        for gx in 1..8 {
            let x = (orig_w as f32 - 1.0) * (gx as f32 / 8.0);
            let [u, v] = warp.map(x, y);
            let [rx, ry] = invert_warp_point(warp, &affine, f64::from(u), f64::from(v));
            max_inv_err = max_inv_err.max((rx - f64::from(x)).hypot(ry - f64::from(y)));
        }
    }
    assert!(
        max_inv_err < 5e-3,
        "inverse distortion round-trip error too large: {max_inv_err}"
    );

    // 2. End-to-end 4x proxy drizzle with distortion vs without distortion.
    let star_orig = [276.0f32, 204.0f32];
    let [star_donor_orig_x, star_donor_orig_y] = warp.map(star_orig[0], star_orig[1]);
    let star_proxy_ref = [
        (star_orig[0] + 0.5) * proxy_scale - 0.5,
        (star_orig[1] + 0.5) * proxy_scale - 0.5,
    ];
    let star_proxy_donor = [
        (star_donor_orig_x + 0.5) * proxy_scale - 0.5,
        (star_donor_orig_y + 0.5) * proxy_scale - 0.5,
    ];

    let render_star = |sx: f32, sy: f32| -> LinearFrame {
        let mut frame = LinearFrame::zeros(proxy_w, proxy_h);
        for y in 0..proxy_h {
            for x in 0..proxy_w {
                let d2 = (x as f32 - sx).powi(2) + (y as f32 - sy).powi(2);
                let val = (-0.5 * d2 / 1.2f32.powi(2)).exp();
                frame.rgb[(y as usize) * (proxy_w as usize) + (x as usize)] = [val; 3];
            }
        }
        frame
    };
    let ref_frame = render_star(star_proxy_ref[0], star_proxy_ref[1]);
    let donor_frame = render_star(star_proxy_donor[0], star_proxy_donor[1]);

    let measure_err = |w_opt: Warp| -> f64 {
        let mut d = Drizzle::new(proxy_w, proxy_h, 0.7).unwrap();
        d.push(&donor_frame, Some(w_opt), 1.0, [0.0; 3], 1.0, &stop)
            .unwrap();
        let (out, _) = d.finish(&ref_frame, &stop).unwrap();
        let expected_ox = 2.0 * (f64::from(star_proxy_ref[0]) + 0.5);
        let expected_oy = 2.0 * (f64::from(star_proxy_ref[1]) + 0.5);
        let (mut sw, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
        let x0 = (expected_ox as u32).saturating_sub(8);
        let x1 = ((expected_ox as u32) + 9).min(proxy_w * 2);
        let y0 = (expected_oy as u32).saturating_sub(8);
        let y1 = ((expected_oy as u32) + 9).min(proxy_h * 2);
        for oy in y0..y1 {
            for ox in x0..x1 {
                let v = f64::from(out.get(ox, oy)[0]);
                sw += v;
                sx += v * (ox as f64 + 0.5);
                sy += v * (oy as f64 + 0.5);
            }
        }
        (sx / sw - expected_ox).hypot(sy / sw - expected_oy)
    };

    let err_with_dist = measure_err(warp);
    let err_no_dist = measure_err(Warp {
        distortion: None,
        ..warp
    });
    assert!(
        err_with_dist < 0.20,
        "distorted proxy star misaligned in 2x output: err={err_with_dist}"
    );
    assert!(
        err_no_dist > 0.80,
        "expected significant error without distortion correction, got {err_no_dist}"
    );
}

#[test]
fn streaming_is_bit_deterministic_across_runs() {
    let stop = AtomicBool::new(false);
    let (w, h) = (36u32, 28u32);
    let f0 = sample_shifted_scene(w, h, 0.0, 0.0, binary_pair_scene);
    let f1 = sample_shifted_scene(w, h, 0.3, -0.2, binary_pair_scene);
    let f2 = sample_shifted_scene(w, h, -0.2, 0.4, binary_pair_scene);
    let w1 = Some(rotated_warp(w, h, 0.19, 0.3, -0.2));
    let w2 = Some(rotated_warp(w, h, -0.37, -0.2, 0.4));

    let run = || {
        let mut d = Drizzle::new(w, h, 0.65).unwrap();
        d.push(&f0, None, 1.0, [0.0; 3], 1.0, &stop).unwrap();
        d.push(&f1, w1, 1.15, [-0.01, 0.02, 0.0], 1.8, &stop)
            .unwrap();
        d.push(&f2, w2, 0.9, [0.005; 3], 0.75, &stop).unwrap();
        d.finish(&f0, &stop).unwrap()
    };

    let (a, holes_a) = run();
    let (b, holes_b) = run();
    assert_eq!(holes_a, holes_b);
    assert_eq!(a.rgb.len(), b.rgb.len());
    assert!(
        a.rgb
            .iter()
            .zip(b.rgb.iter())
            .all(|(pa, pb)| pa.map(f32::to_bits) == pb.map(f32::to_bits)),
        "drizzle output must be bit-for-bit deterministic"
    );
}

#[test]
fn invalid_inputs_oversize_and_cancellation_return_typed_errors() {
    let stop = AtomicBool::new(false);

    assert!(matches!(
        Drizzle::new(0, 10, 0.8),
        Err(Error::InvalidDimensions { .. })
    ));
    assert!(matches!(
        Drizzle::new(10, 0, 0.8),
        Err(Error::InvalidDimensions { .. })
    ));
    assert!(matches!(
        Drizzle::new(4001, 4000, 0.8),
        Err(Error::OutputTooLarge { .. })
    ));
    assert!(matches!(
        Drizzle::new(u32::MAX, 2, 0.8),
        Err(Error::OutputTooLarge { .. })
    ));

    for bad_pixfrac in [
        0.0,
        -0.5,
        0.399,
        1.001,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert_eq!(
            Drizzle::new(8, 8, bad_pixfrac).err(),
            Some(Error::InvalidPixfrac),
            "pixfrac={bad_pixfrac} must be rejected"
        );
    }
    assert!(Drizzle::new(8, 8, 0.4).is_ok());
    assert!(Drizzle::new(8, 8, 1.0).is_ok());

    let frame = uniform_frame(8, 8, [0.5; 3]);
    let mut drizzle = Drizzle::new(8, 8, 0.7).unwrap();

    assert_eq!(
        Drizzle::new(8, 8, 0.7).unwrap().finish(&frame, &stop).err(),
        Some(Error::Empty)
    );

    let wrong_dim = uniform_frame(8, 6, [0.5; 3]);
    assert!(matches!(
        drizzle.push(&wrong_dim, None, 1.0, [0.0; 3], 1.0, &stop),
        Err(Error::DimensionMismatch { .. })
    ));
    let bad_buf = LinearFrame {
        width: 8,
        height: 8,
        rgb: vec![[0.0; 3]; 10],
    };
    assert!(matches!(
        drizzle.push(&bad_buf, None, 1.0, [0.0; 3], 1.0, &stop),
        Err(Error::InvalidPixelBuffer { .. })
    ));

    for (gain, offset, weight) in [
        (0.0, [0.0; 3], 1.0),
        (-1.0, [0.0; 3], 1.0),
        (f32::NAN, [0.0; 3], 1.0),
        (1.0, [0.0, f32::INFINITY, 0.0], 1.0),
        (1.0, [0.0; 3], 0.0),
        (1.0, [0.0; 3], -0.5),
    ] {
        assert_eq!(
            drizzle.push(&frame, None, gain, offset, weight, &stop),
            Err(Error::InvalidPhotometry)
        );
    }

    for bad_warp in [
        Warp {
            transform: identity_alignment(),
            distortion: None,
            original: [0, 8],
        },
        Warp {
            transform: Alignment {
                a: 0.0,
                b: 0.0,
                ..identity_alignment()
            },
            distortion: None,
            original: [8, 8],
        },
        Warp {
            transform: Alignment {
                dx: f32::NAN,
                ..identity_alignment()
            },
            distortion: None,
            original: [8, 8],
        },
    ] {
        assert_eq!(
            drizzle.push(&frame, Some(bad_warp), 1.0, [0.0; 3], 1.0, &stop),
            Err(Error::InvalidWarp)
        );
    }

    let cancel = AtomicBool::new(true);
    assert_eq!(
        drizzle.push(&frame, None, 1.0, [0.0; 3], 1.0, &cancel),
        Err(Error::Cancelled)
    );
    drizzle
        .push(&frame, None, 1.0, [0.0; 3], 1.0, &stop)
        .unwrap();
    assert_eq!(
        drizzle.finish(&frame, &cancel).err(),
        Some(Error::Cancelled)
    );

    let mut d_base_err = Drizzle::new(8, 8, 0.7).unwrap();
    d_base_err
        .push(&frame, None, 1.0, [0.0; 3], 1.0, &stop)
        .unwrap();
    assert!(matches!(
        d_base_err.finish(&wrong_dim, &stop),
        Err(Error::DimensionMismatch { .. })
    ));
}
