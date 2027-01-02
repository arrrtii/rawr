//! Iterative spherical TAN WCS refinement and false/degenerate solution validation.

use super::solver::{InitialCandidate, MatchedStar, RefinedCandidate, SolveContext, mul_2x2};
use super::wcs::{SkyCoord, TanWcs, TangentFrame};
use super::{CatalogError, check_cancel};
use crate::astro::stars::Report;
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

pub(super) enum RefinementOutcome {
    Valid(RefinedCandidate),
    Degenerate(String),
    Rejected,
}

pub(super) fn refine_and_validate(
    ctx: &SolveContext<'_>,
    cand: InitialCandidate,
    cancel: &AtomicBool,
) -> Result<RefinementOutcome, CatalogError> {
    let mut wcs = cand.wcs;
    let final_r = ctx.options.match_radius_px;
    let schedule = [
        ctx.coarse_radius,
        (ctx.coarse_radius * 0.5).max(final_r * 1.5),
        final_r * 1.2,
        final_r,
        final_r,
        final_r,
    ];

    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for (iter, &base_r) in schedule.iter().enumerate() {
        check_cancel(cancel)?;
        let search_r = if iter >= 3 && pairs.len() >= 8 {
            let mut resids: Vec<f64> = pairs.iter().map(|p| p.2).collect();
            let med = median_f64(&mut resids);
            (med * 1.4826 * 3.5).clamp(1.0, base_r)
        } else {
            base_r
        };

        pairs = match_one_to_one(ctx, &wcs, search_r);
        if pairs.len() < 4 {
            return Ok(RefinementOutcome::Rejected);
        }

        let use_affine = iter >= 1 && pairs.len() >= 6;
        let use_huber = iter >= 2 && pairs.len() >= 6;
        let Some((next_wcs, shift_deg)) =
            fit_tan_step(ctx, &wcs, &pairs, cand.mirrored, use_affine, use_huber)
        else {
            return Ok(RefinementOutcome::Degenerate(
                "collinear or rank-deficient matched star geometry".to_owned(),
            ));
        };
        wcs = next_wcs;
        if iter >= 3 && shift_deg < 1.0e-9 {
            break;
        }
    }

    // Final exact match pass at `match_radius_px` on the converged TAN WCS.
    let final_pairs = match_one_to_one(ctx, &wcs, final_r);
    if final_pairs.len() < ctx.options.min_matches {
        return Ok(RefinementOutcome::Rejected);
    }

    Ok(validate_refined(ctx, wcs, &final_pairs))
}

fn match_one_to_one(ctx: &SolveContext<'_>, wcs: &TanWcs, radius: f64) -> Vec<(usize, usize, f64)> {
    let w = f64::from(ctx.report.width);
    let h = f64::from(ctx.report.height);
    let r2_max = radius * radius;

    let mut proposals: Vec<(f64, usize, usize)> = Vec::new();
    for p in ctx.pool {
        let cat_star = &ctx.catalog.stars[p.catalog_index];
        let Some([px, py]) = wcs.sky_to_pixel(cat_star.sky.ra_deg, cat_star.sky.dec_deg) else {
            continue;
        };
        if !(-radius..=w + radius).contains(&px) || !(-radius..=h + radius).contains(&py) {
            continue;
        }
        for (di, det) in ctx.report.stars.iter().enumerate() {
            let dx = f64::from(det.x) - px;
            if dx.abs() > radius {
                continue;
            }
            let dy = f64::from(det.y) - py;
            let d2 = dx * dx + dy * dy;
            if d2 <= r2_max {
                proposals.push((d2, di, p.catalog_index));
            }
        }
    }

    proposals.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut used_det = vec![false; ctx.report.stars.len()];
    let mut used_cat = vec![false; ctx.catalog.stars.len()];
    let mut out = Vec::new();
    for (d2, di, ci) in proposals {
        if !used_det[di] && !used_cat[ci] {
            used_det[di] = true;
            used_cat[ci] = true;
            out.push((di, ci, d2.sqrt()));
        }
    }
    out
}

fn fit_tan_step(
    ctx: &SolveContext<'_>,
    wcs: &TanWcs,
    pairs: &[(usize, usize, f64)],
    mirrored: bool,
    use_affine: bool,
    use_huber: bool,
) -> Option<(TanWcs, f64)> {
    let center = SkyCoord::new(wcs.crval[0], wcs.crval[1]).ok()?;
    let frame = TangentFrame::new(center);

    let mut samples: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(pairs.len());
    for &(di, ci, resid_px) in pairs {
        let det = ctx.report.stars[di];
        let cat = &ctx.catalog.stars[ci];
        let [xi, eta] = frame.project(cat.sky)?;
        let dx = (f64::from(det.x) + 1.0) - wcs.crpix[0];
        let dy = (f64::from(det.y) + 1.0) - wcs.crpix[1];
        samples.push((dx, dy, xi, eta, resid_px));
    }
    if samples.len() < 4 {
        return None;
    }

    let huber_delta = if use_huber {
        let mut r: Vec<f64> = samples.iter().map(|s| s.4).collect();
        (median_f64(&mut r) * 1.4826 * 1.5).max(0.25)
    } else {
        f64::INFINITY
    };

    let (mut w_sum, mut mx, mut my, mut mxi, mut meta) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(dx, dy, xi, eta, resid) in &samples {
        let w = if resid <= huber_delta {
            1.0
        } else {
            huber_delta / resid
        };
        w_sum += w;
        mx += w * dx;
        my += w * dy;
        mxi += w * xi;
        meta += w * eta;
    }
    if w_sum <= 1.0e-12 {
        return None;
    }
    mx /= w_sum;
    my /= w_sum;
    mxi /= w_sum;
    meta /= w_sum;

    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    let (mut sxu, mut syu, mut sxv, mut syv) = (0.0, 0.0, 0.0, 0.0);
    for &(dx, dy, xi, eta, resid) in &samples {
        let w = if resid <= huber_delta {
            1.0
        } else {
            huber_delta / resid
        };
        let x = dx - mx;
        let y = dy - my;
        let u = xi - mxi;
        let v = eta - meta;
        sxx += w * x * x;
        sxy += w * x * y;
        syy += w * y * y;
        sxu += w * x * u;
        syu += w * y * u;
        sxv += w * x * v;
        syv += w * y * v;
    }

    let cd_raw = if use_affine {
        let trace = sxx + syy;
        let det = sxx * syy - sxy * sxy;
        if trace <= 1.0e-9 || det <= 1.0e-6 * trace * trace {
            return None;
        }
        [
            [
                (syy * sxu - sxy * syu) / det,
                (-sxy * sxu + sxx * syu) / det,
            ],
            [
                (syy * sxv - sxy * syv) / det,
                (-sxy * sxv + sxx * syv) / det,
            ],
        ]
    } else {
        let den = sxx + syy;
        if den <= 1.0e-9 {
            return None;
        }
        if mirrored {
            let p = (sxu - syv) / den;
            let q = (syu + sxv) / den;
            [[p, q], [q, -p]]
        } else {
            let p = (sxu + syv) / den;
            let q = (sxv - syu) / den;
            [[p, -q], [q, p]]
        }
    };

    let c0 = mxi - (cd_raw[0][0] * mx + cd_raw[0][1] * my);
    let d0 = meta - (cd_raw[1][0] * mx + cd_raw[1][1] * my);
    let next_center = frame.deproject(c0, d0)?;
    let next_frame = TangentFrame::new(next_center);
    let jac = frame.transport_jacobian(&next_frame, c0, d0);
    let cd = mul_2x2(jac, cd_raw);

    let next_wcs = TanWcs::new(
        wcs.width,
        wcs.height,
        wcs.crpix,
        [next_center.ra_deg, next_center.dec_deg],
        cd,
    )
    .ok()?;
    Some((next_wcs, c0.hypot(d0)))
}

fn validate_refined(
    ctx: &SolveContext<'_>,
    wcs: TanWcs,
    pairs: &[(usize, usize, f64)],
) -> RefinementOutcome {
    if !ctx.options.allow_reflection && wcs.is_mirrored() {
        return RefinementOutcome::Rejected;
    }

    let seed_scale = ctx.seed.scale.deg_per_pixel();
    let solved_scale = wcs.pixel_scale_deg();
    let rel_scale_err = (solved_scale / seed_scale - 1.0).abs();
    if rel_scale_err > ctx.options.scale_tolerance {
        return RefinementOutcome::Rejected;
    }

    let Some(solved_center) = wcs.center_sky() else {
        return RefinementOutcome::Degenerate("failed to project solved image center".to_owned());
    };
    if ctx.seed.center.angular_separation_deg(solved_center) > ctx.search_radius_deg {
        return RefinementOutcome::Rejected;
    }

    if wcs.aspect_ratio() > ctx.options.max_aspect_ratio {
        return RefinementOutcome::Degenerate(format!(
            "solved pixel aspect ratio {:.3} exceeds limit {:.3}",
            wcs.aspect_ratio(),
            ctx.options.max_aspect_ratio
        ));
    }
    if wcs.skew_deg() > ctx.options.max_skew_deg {
        return RefinementOutcome::Degenerate(format!(
            "solved axis skew {:.2} deg exceeds limit {:.2} deg",
            wcs.skew_deg(),
            ctx.options.max_skew_deg
        ));
    }

    let (minor_std, major_std) = spatial_spread(ctx.report, pairs);
    let min_dim = f64::from(ctx.report.width.min(ctx.report.height));
    if major_std < 0.05 * min_dim || minor_std < 0.08 * major_std {
        return RefinementOutcome::Degenerate(
            "matched stars are collinear or poorly distributed across the sensor".to_owned(),
        );
    }

    // False-alarm coincidence threshold (Poisson expected matches in search disks).
    let w = f64::from(ctx.report.width);
    let h = f64::from(ctx.report.height);
    let cat_in_fov = ctx
        .pool
        .iter()
        .filter(|p| {
            let s = &ctx.catalog.stars[p.catalog_index];
            wcs.sky_to_pixel(s.sky.ra_deg, s.sky.dec_deg)
                .is_some_and(|[x, y]| (0.0..w).contains(&x) && (0.0..h).contains(&y))
        })
        .count();
    let r = ctx.options.match_radius_px;
    let expected_chance =
        (ctx.report.stars.len() * cat_in_fov) as f64 * PI * r * r / (w * h).max(1.0);
    let min_significant = (expected_chance + 5.5 * expected_chance.sqrt()).ceil() as usize;
    let required = ctx.options.min_matches.max(min_significant);
    if pairs.len() < required {
        return RefinementOutcome::Rejected;
    }

    let mut matches = Vec::with_capacity(pairs.len());
    let mut sum_px2 = 0.0;
    let mut sum_arcsec2 = 0.0;
    let mut score = 0.0;
    for &(di, ci, _) in pairs {
        let det = ctx.report.stars[di];
        let cat = &ctx.catalog.stars[ci];
        let pixel = [f64::from(det.x), f64::from(det.y)];
        let Some(predicted_pixel) = wcs.sky_to_pixel(cat.sky.ra_deg, cat.sky.dec_deg) else {
            return RefinementOutcome::Rejected;
        };
        let Some(det_sky) = wcs.pixel_to_sky(pixel[0], pixel[1]) else {
            return RefinementOutcome::Rejected;
        };
        let residual_px = (pixel[0] - predicted_pixel[0]).hypot(pixel[1] - predicted_pixel[1]);
        let residual_arcsec = det_sky.angular_separation_deg(cat.sky) * 3600.0;
        sum_px2 += residual_px * residual_px;
        sum_arcsec2 += residual_arcsec * residual_arcsec;
        score += (1.0 - (residual_px / r).powi(2)).max(0.0);
        matches.push(MatchedStar {
            detected_index: di,
            catalog_index: ci,
            source_id: cat.source_id,
            name: cat.name.clone(),
            pixel,
            predicted_pixel,
            sky: cat.sky,
            residual_px,
            residual_arcsec,
            phot_g_mean_mag: cat.phot_g_mean_mag,
            bp_rp: cat.bp_rp(),
            reference_rgb: cat.reference_rgb,
        });
    }

    let rms_px = (sum_px2 / matches.len() as f64).sqrt();
    let rms_arcsec = (sum_arcsec2 / matches.len() as f64).sqrt();
    if rms_px > ctx.options.max_rms_px {
        return RefinementOutcome::Rejected;
    }

    // Look-elsewhere Poisson false-alarm gate across the 4-DOF similarity search space.
    // Accounts for both fitted degrees of freedom (3 stars for 6-DOF affine, 2 for 4-DOF)
    // and the actual achieved residual disk radius `r_eff`.
    let n_det = ctx.report.stars.len().max(matches.len());
    let n_cat = cat_in_fov.max(matches.len());
    let dof_stars = if matches.len() >= 6 { 3 } else { 2 };
    let confirming = matches.len().saturating_sub(dof_stars);
    if confirming < 2 {
        return RefinementOutcome::Rejected;
    }
    let r_eff = (2.0 * rms_px).clamp(0.5, r);
    let pair_product = (n_det * n_cat) as f64;
    let lambda_eff = (pair_product * PI * r_eff * r_eff / (w * h).max(1.0)).max(1.0e-12);
    let log_fp = 2.0 * pair_product.ln() + (confirming as f64) * lambda_eff.ln()
        - lambda_eff
        - ln_factorial(confirming);
    if log_fp >= -11.5 {
        return RefinementOutcome::Rejected;
    }

    RefinementOutcome::Valid(RefinedCandidate {
        score,
        wcs,
        rms_px,
        rms_arcsec,
        matches,
    })
}

fn ln_factorial(n: usize) -> f64 {
    let mut sum = 0.0;
    for k in 2..=n {
        sum += (k as f64).ln();
    }
    sum
}

fn spatial_spread(report: &Report, pairs: &[(usize, usize, f64)]) -> (f64, f64) {
    let n = pairs.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for &(di, _, _) in pairs {
        mx += f64::from(report.stars[di].x);
        my += f64::from(report.stars[di].y);
    }
    mx /= n;
    my /= n;
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for &(di, _, _) in pairs {
        let dx = f64::from(report.stars[di].x) - mx;
        let dy = f64::from(report.stars[di].y) - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    cxx /= n;
    cxy /= n;
    cyy /= n;
    let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
    let minor = ((cxx + cyy - disc) * 0.5).max(0.0).sqrt();
    let major = ((cxx + cyy + disc) * 0.5).max(0.0).sqrt();
    (minor, major)
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}
