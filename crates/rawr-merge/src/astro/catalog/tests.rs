use super::*;
use crate::astro::stars::{self, Report, Star};
use crate::{LinearFrame, rec2020_luminance};
use rawr_color::REC2020_TO_SRGB;
use std::sync::atomic::AtomicBool;

static NOT_CANCELLED: AtomicBool = AtomicBool::new(false);
const STOP: &AtomicBool = &NOT_CANCELLED;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

fn make_true_wcs(
    width: u32,
    height: u32,
    center: SkyCoord,
    scale_arcsec: f64,
    rotation_deg: f64,
    mirrored: bool,
) -> TanWcs {
    let s = scale_arcsec / 3600.0;
    let (sin_t, cos_t) = rotation_deg.to_radians().sin_cos();
    let cd = if mirrored {
        [[s * cos_t, -s * sin_t], [-s * sin_t, -s * cos_t]]
    } else {
        [[-s * cos_t, s * sin_t], [-s * sin_t, -s * cos_t]]
    };
    TanWcs::new(
        width,
        height,
        [
            (f64::from(width) + 1.0) * 0.5,
            (f64::from(height) + 1.0) * 0.5,
        ],
        [center.ra_deg, center.dec_deg],
        cd,
    )
    .unwrap()
}

fn render_gaussian_star(
    frame: &mut LinearFrame,
    cx: f64,
    cy: f64,
    sigma: f64,
    peak_rgb: [f32; 3],
    clamp_cap: Option<f32>,
) {
    let w = frame.width as i32;
    let h = frame.height as i32;
    let rad = (sigma * 5.0).ceil() as i32;
    let x0 = (cx.floor() as i32 - rad).max(0);
    let x1 = (cx.ceil() as i32 + rad).min(w - 1);
    let y0 = (cy.floor() as i32 - rad).max(0);
    let y1 = (cy.ceil() as i32 + rad).min(h - 1);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for y in y0..=y1 {
        let dy = f64::from(y) - cy;
        let row = (y as usize) * (frame.width as usize);
        for x in x0..=x1 {
            let dx = f64::from(x) - cx;
            let w_g = (-(dx * dx + dy * dy) * inv_2s2).exp() as f32;
            let px = &mut frame.rgb[row + x as usize];
            for c in 0..3 {
                let mut v = px[c] + peak_rgb[c] * w_g;
                if let Some(cap) = clamp_cap {
                    v = v.min(cap);
                }
                px[c] = v;
            }
        }
    }
}

fn make_sky_frame(width: u32, height: u32, bg: [f32; 3], noise: f32, seed: u64) -> LinearFrame {
    let mut frame = LinearFrame::zeros(width, height);
    let mut rng = Lcg::new(seed);
    for px in &mut frame.rgb {
        for c in 0..3 {
            let n = (rng.signed() + rng.signed() + rng.signed()) as f32 * (noise / 1.5);
            px[c] = (bg[c] + n).max(0.0);
        }
    }
    frame
}

fn generate_well_spaced_pixels(
    width: u32,
    height: u32,
    count: usize,
    margin: f64,
    min_sep: f64,
    seed: u64,
) -> Vec<[f64; 2]> {
    let mut rng = Lcg::new(seed);
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(count);
    let mut attempts = 0usize;
    while pts.len() < count && attempts < count * 80 {
        attempts += 1;
        let x = margin + rng.next_f64() * (f64::from(width) - 2.0 * margin);
        let y = margin + rng.next_f64() * (f64::from(height) - 2.0 * margin);
        if pts.iter().all(|p| (p[0] - x).hypot(p[1] - y) >= min_sep) {
            pts.push([x, y]);
        }
    }
    pts
}

// ---------------------------------------------------------------------------
// 1. Gaia CSV parsing, validation, and resource limits
// ---------------------------------------------------------------------------

#[test]
fn csv_parses_gaia_extract_with_bom_comments_names_and_reference_rgb() {
    let data = "\u{FEFF}# Local offline Gaia DR3 extract\r\n\
        source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,object_name,ref_r,ref_g,ref_b\r\n\
        1001,360.0,12.5,6.20,6.60,5.78,\"Alpha Test, Star\",1.00,1.00,1.00\r\n\
        1002,0.25,-45.75,8.40,,,\"Quoted \"\"Alias\"\"\",,,\r\n\
        \r\n\
        1003,180.5,89.9,9.10,9.50,8.20,,1.20,1.00,0.65\r\n";

    let cat = parse_csv_str(data, &CatalogLimits::default(), None, STOP).unwrap();
    assert_eq!(cat.stars.len(), 3);
    assert_eq!(cat.stats.rows_scanned, 3);
    assert_eq!(cat.stats.stars_with_bp_rp, 2);
    assert_eq!(cat.stats.stars_with_reference_rgb, 2);
    assert_eq!(cat.stats.stars_with_name, 2);

    assert_eq!(cat.stars[0].source_id, 1001);
    assert_eq!(cat.stars[0].sky.ra_deg, 0.0);
    assert_eq!(cat.stars[0].name.as_deref(), Some("Alpha Test, Star"));
    assert!((cat.stars[0].bp_rp().unwrap() - 0.82).abs() < 1e-12);
    assert_eq!(cat.stars[0].reference_rgb, Some([1.0, 1.0, 1.0]));

    assert_eq!(cat.stars[1].name.as_deref(), Some("Quoted \"Alias\""));
    assert_eq!(cat.stars[1].bp_rp(), None);
    assert_eq!(cat.stars[1].reference_rgb, None);
}

#[test]
fn csv_streaming_cone_and_magnitude_filter_and_file_loading() {
    let csv = "source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag\n\
        1,359.95,0.05,7.0,7.4,6.6\n\
        2,0.05,-0.05,8.0,8.5,7.5\n\
        3,0.02,0.02,15.5,16.0,15.0\n\
        4,10.0,0.0,6.5,7.0,6.0\n";

    let filter = CatalogFilter {
        center: Some(SkyCoord::new(0.0, 0.0).unwrap()),
        max_radius_deg: Some(0.5),
        max_g_mag: Some(12.0),
    };
    let cat = parse_csv_str(csv, &CatalogLimits::default(), Some(&filter), STOP).unwrap();
    assert_eq!(cat.stars.len(), 2);
    assert_eq!(cat.stats.stars_filtered_out, 2);
    assert_eq!(cat.stars[0].source_id, 1);
    assert_eq!(cat.stars[1].source_id, 2);

    // Exercise `load_csv_file` and upfront file-byte cap on a temporary file.
    let tmp_path = std::env::temp_dir().join("rawr_astro_catalog_test_extract.csv");
    std::fs::write(&tmp_path, csv).unwrap();
    let loaded = load_csv_file(&tmp_path, &CatalogLimits::default(), Some(&filter), STOP).unwrap();
    assert_eq!(loaded.stars.len(), 2);

    let tiny_limits = CatalogLimits {
        max_bytes: 32,
        ..CatalogLimits::default()
    };
    let err = load_csv_file(&tmp_path, &tiny_limits, None, STOP).unwrap_err();
    let _ = std::fs::remove_file(&tmp_path);
    assert!(matches!(
        err,
        CatalogError::ResourceLimit {
            kind: ResourceLimitKind::FileBytes,
            ..
        }
    ));
}

#[test]
fn csv_rejects_malformed_bounds_limits_and_cancellation() {
    let limits = CatalogLimits::default();

    // Missing required column.
    let err = parse_csv_str("source_id,ra,dec\n1,10,20\n", &limits, None, STOP).unwrap_err();
    assert!(matches!(
        err,
        CatalogError::MissingColumn {
            column: "phot_g_mean_mag"
        }
    ));

    // Incomplete RGB triplet header.
    let err = parse_csv_str(
        "source_id,ra,dec,phot_g_mean_mag,ref_r,ref_g\n1,10,20,8,1,1\n",
        &limits,
        None,
        STOP,
    )
    .unwrap_err();
    assert!(matches!(err, CatalogError::IncompleteColorColumns { .. }));

    // Partial RGB row.
    let err = parse_csv_str(
        "source_id,ra,dec,phot_g_mean_mag,ref_r,ref_g,ref_b\n1,10,20,8,1.0,,0.8\n",
        &limits,
        None,
        STOP,
    )
    .unwrap_err();
    assert!(matches!(err, CatalogError::MalformedRow { line: 2, .. }));

    // Out-of-bounds RA, Dec, NaN mag, non-positive ref RGB.
    for bad in [
        "source_id,ra,dec,phot_g_mean_mag\n1,-0.1,0,8\n",
        "source_id,ra,dec,phot_g_mean_mag\n1,360.1,0,8\n",
        "source_id,ra,dec,phot_g_mean_mag\n1,10,91.0,8\n",
        "source_id,ra,dec,phot_g_mean_mag\n1,10,0,NaN\n",
        "source_id,ra,dec,phot_g_mean_mag\n1,10,0,99.0\n",
        "source_id,ra,dec,phot_g_mean_mag,ref_r,ref_g,ref_b\n1,10,0,8,0.0,1.0,1.0\n",
    ] {
        let e = parse_csv_str(bad, &limits, None, STOP).unwrap_err();
        assert!(matches!(e, CatalogError::MalformedRow { .. }), "got {e:?}");
    }

    // Empty catalog.
    let err = parse_csv_str("source_id,ra,dec,phot_g_mean_mag\n", &limits, None, STOP).unwrap_err();
    assert!(matches!(err, CatalogError::EmptyCatalog));

    // Line-length, row-count, and star-count caps.
    let long_name = "A".repeat(120);
    let csv = format!("source_id,ra,dec,phot_g_mean_mag,name\n1,1,1,8,{long_name}\n2,2,2,8,B\n");
    let line_cap = CatalogLimits {
        max_line_bytes: 80,
        ..limits
    };
    assert!(matches!(
        parse_csv_str(&csv, &line_cap, None, STOP),
        Err(CatalogError::ResourceLimit {
            kind: ResourceLimitKind::LineBytes,
            ..
        })
    ));

    let row_cap = CatalogLimits {
        max_rows: 1,
        ..limits
    };
    assert!(matches!(
        parse_csv_str(&csv, &row_cap, None, STOP),
        Err(CatalogError::ResourceLimit {
            kind: ResourceLimitKind::Rows,
            ..
        })
    ));

    let star_cap = CatalogLimits {
        max_stars: 1,
        ..limits
    };
    assert!(matches!(
        parse_csv_str(&csv, &star_cap, None, STOP),
        Err(CatalogError::ResourceLimit {
            kind: ResourceLimitKind::Stars,
            ..
        })
    ));

    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        parse_csv_str(&csv, &limits, None, &cancelled),
        Err(CatalogError::Cancelled)
    ));
}

// ---------------------------------------------------------------------------
// 2. FITS TAN WCS exactness (Calabretta & Greisen 2002) and conventions
// ---------------------------------------------------------------------------

#[test]
fn tan_wcs_matches_calabretta_greisen_paper_ii_and_roundtrips_across_wrap_and_poles() {
    // Verify against Calabretta & Greisen (2002) Paper II Eq. (2), (12), (13), (54)
    // with LONPOLE = 180 deg at an oblique tangent point.
    let center = SkyCoord::new(30.0, 45.0).unwrap();
    let wcs = make_true_wcs(1000, 800, center, 36.0, 0.0, false); // 0.01 deg/px

    // Top-down North-up East-left: moving right (+dx) goes West (-xi), down (+dy) goes South (-eta).
    assert!(!wcs.is_mirrored());
    assert!(wcs.cd_determinant() > 0.0);
    assert!(
        (wcs.position_angle_deg() - 0.0).abs() < 1e-12
            || (wcs.position_angle_deg() - 360.0).abs() < 1e-12
    );
    assert!((wcs.pixel_scale_arcsec() - 36.0).abs() < 1e-10);

    let cx = (1000.0 - 1.0) * 0.5;
    let cy = (800.0 - 1.0) * 0.5;
    // Reference pixel CRPIX maps identically to CRVAL.
    let at_crpix = wcs.fits_pixel_to_sky(wcs.crpix[0], wcs.crpix[1]).unwrap();
    assert!(at_crpix.angular_separation_deg(center) < 1e-12);

    // Move 100 px left (-100 => +1.0 deg East) and 200 px up (-200 => +2.0 deg North).
    let sky = wcs.pixel_to_sky(cx - 100.0, cy - 200.0).unwrap();
    let xi_deg: f64 = 1.0;
    let eta_deg: f64 = 2.0;
    let r_deg = xi_deg.hypot(eta_deg);
    let theta = (180.0 / (std::f64::consts::PI * r_deg)).atan(); // Paper II Eq. (55)
    let phi = xi_deg.atan2(-eta_deg); // Paper II Eq. (14): x = R sin(phi), y = -R cos(phi)
    let phi_p = std::f64::consts::PI; // LONPOLE = 180 deg
    let d0 = center.dec_deg.to_radians();
    let a0 = center.ra_deg.to_radians();
    let sin_d = theta.sin() * d0.sin() + theta.cos() * d0.cos() * (phi - phi_p).cos();
    let dec_ref = sin_d.asin().to_degrees();
    let ra_ref = (a0
        + (-theta.cos() * (phi - phi_p).sin())
            .atan2(theta.sin() * d0.cos() - theta.cos() * d0.sin() * (phi - phi_p).cos()))
    .to_degrees()
    .rem_euclid(360.0);
    assert!(
        (sky.ra_deg - ra_ref).abs() < 1e-11,
        "ra {} vs {}",
        sky.ra_deg,
        ra_ref
    );
    assert!(
        (sky.dec_deg - dec_ref).abs() < 1e-11,
        "dec {} vs {}",
        sky.dec_deg,
        dec_ref
    );

    // Exact roundtrip across RA 0/360 wrap, near North & South poles, and mirrored parity.
    for (ra0, dec0, rot, mirrored) in [
        (359.95, 10.0, 27.0, false),
        (0.05, -15.0, 143.0, true),
        (120.0, 89.4, 71.0, false),
        (240.0, -89.4, 212.0, true),
    ] {
        let w = make_true_wcs(
            600,
            400,
            SkyCoord::new(ra0, dec0).unwrap(),
            18.0,
            rot,
            mirrored,
        );
        assert_eq!(w.is_mirrored(), mirrored);
        let bu = w.to_bottom_up();
        for &(x, y) in &[(12.3, 45.6), (299.5, 199.5), (580.2, 375.8)] {
            let s = w.pixel_to_sky(x, y).unwrap();
            let [rx, ry] = w.sky_to_pixel(s.ra_deg, s.dec_deg).unwrap();
            assert!((rx - x).abs() < 1e-9 && (ry - y).abs() < 1e-9);
            // Bottom-up convention maps row (height - 1 - y) to the exact same sky point.
            let s_bu = bu.pixel_to_sky(x, 399.0 - y).unwrap();
            assert!(s.angular_separation_deg(s_bu) < 1e-11);
        }
        // Opposite hemisphere point returns None.
        let antipode_ra = (ra0 + 180.0) % 360.0;
        let antipode_dec = -dec0;
        assert!(w.sky_to_pixel(antipode_ra, antipode_dec).is_none());
    }
}

// ---------------------------------------------------------------------------
// 3. Astrometry solver verification (wrap, reflection, rotation, noise, rejects)
// ---------------------------------------------------------------------------

#[test]
fn astrometry_end_to_end_from_linear_frame_inspection_with_overlays() {
    let width = 384u32;
    let height = 288u32;
    let true_center = SkyCoord::new(83.82, -5.39).unwrap();
    let true_wcs = make_true_wcs(width, height, true_center, 24.0, 0.0, false);

    let pts = generate_well_spaced_pixels(width, height, 32, 22.0, 26.0, 42);
    let mut frame = make_sky_frame(width, height, [0.01; 3], 0.0008, 7);
    let mut cat_stars = Vec::new();
    for (i, &[x, y]) in pts.iter().enumerate() {
        let peak = 0.25 + 0.55 * (1.0 - (i as f32 / pts.len() as f32));
        render_gaussian_star(&mut frame, x, y, 1.35, [peak; 3], None);
        let sky = true_wcs.pixel_to_sky(x, y).unwrap();
        cat_stars.push(CatalogStar {
            source_id: 500_000 + i as u64,
            sky,
            phot_g_mean_mag: 7.0 + i as f64 * 0.12,
            phot_bp_mean_mag: Some(7.4 + i as f64 * 0.12),
            phot_rp_mean_mag: Some(6.6 + i as f64 * 0.12),
            name: if i == 2 {
                Some("Theta1 Ori".to_owned())
            } else {
                None
            },
            reference_rgb: None,
        });
    }
    let catalog = Catalog::from_stars(cat_stars).unwrap();
    let report = stars::inspect(&frame, STOP).unwrap();
    assert!(report.stars.len() >= 25);

    // Seed with slight pointing & scale offset using arcsec/pixel.
    let seed = SolveSeed {
        center: SkyCoord::new(83.95, -5.28).unwrap(),
        scale: PixelScale::from_arcsec_per_pixel(25.2).unwrap(),
    };
    let sol = solve_astrometry(&report, &catalog, &seed, &SolveOptions::default(), STOP).unwrap();
    assert!(sol.matched_count >= 25, "matches={}", sol.matched_count);
    assert!(sol.rms_px < 0.25, "rms_px={}", sol.rms_px);
    assert!(!sol.mirrored);
    assert!((sol.pixel_scale_arcsec - 24.0).abs() < 0.05);
    assert!(
        sol.wcs
            .center_sky()
            .unwrap()
            .angular_separation_deg(true_center)
            < 0.003
    );

    // Named catalog star must be prioritized first in matched overlay labels.
    assert!(!sol.matched_labels.is_empty());
    assert_eq!(sol.matched_labels[0].label, "Theta1 Ori");
    assert!(sol.matched_labels[0].has_catalog_name);
    let named_overlays = solver::project_catalog_overlays(&sol.wcs, &catalog, true, 16);
    assert_eq!(named_overlays.len(), 1);
    assert_eq!(named_overlays[0].label, "Theta1 Ori");
}

#[test]
fn astrometry_handles_wide_field_rotation_offset_scale_error_and_ra_wrap() {
    let width = 640u32;
    let height = 480u32;
    // Straddles RA = 0 / 360 meridian with a 10-degree wide field and 137 deg rotation!
    let true_center = SkyCoord::new(359.85, 14.20).unwrap();
    let true_scale_deg = 0.015; // 54 arcsec/px -> ~9.6 x 7.2 deg FOV
    let true_wcs = make_true_wcs(
        width,
        height,
        true_center,
        true_scale_deg * 3600.0,
        137.0,
        false,
    );

    let pts = generate_well_spaced_pixels(width, height, 45, 24.0, 32.0, 901);
    let mut det_stars = Vec::new();
    let mut cat_stars = Vec::new();
    let mut has_below_360 = false;
    let mut has_above_0 = false;

    for (i, &[x, y]) in pts.iter().enumerate() {
        let sky = true_wcs.pixel_to_sky(x, y).unwrap();
        if sky.ra_deg > 350.0 {
            has_below_360 = true;
        }
        if sky.ra_deg < 10.0 {
            has_above_0 = true;
        }
        det_stars.push(Star {
            x: x as f32,
            y: y as f32,
            flux: 500.0 - i as f32 * 8.0,
            fwhm: 2.8,
            elongation: 1.0,
        });
        cat_stars.push(CatalogStar {
            source_id: 100 + i as u64,
            sky,
            phot_g_mean_mag: 6.0 + i as f64 * 0.1,
            phot_bp_mean_mag: None,
            phot_rp_mean_mag: None,
            name: None,
            reference_rgb: None,
        });
    }
    assert!(
        has_below_360 && has_above_0,
        "test field must straddle RA 0/360"
    );

    let report = Report {
        width,
        height,
        stars: det_stars,
        fwhm: 2.8,
        elongation: 1.0,
        background: 0.01,
        noise: 0.001,
        quality: 0.95,
        streaks: Vec::new(),
    };
    let catalog = Catalog::from_stars(cat_stars).unwrap();

    // Seed on the OTHER side of the RA 0/360 seam (~1.6 deg off center) and +11% scale error,
    // using `PixelScale::from_deg_per_pixel`.
    let seed = SolveSeed {
        center: SkyCoord::new(1.25, 13.40).unwrap(),
        scale: PixelScale::from_deg_per_pixel(true_scale_deg * 1.11).unwrap(),
    };
    let sol = solve_astrometry(&report, &catalog, &seed, &SolveOptions::default(), STOP).unwrap();
    assert_eq!(sol.matched_count, 45);
    assert!(
        sol.rms_px < 0.02,
        "wide-field reprojection rms_px={}",
        sol.rms_px
    );
    assert!(!sol.mirrored);
    for &(x, y) in &[(0.0, 0.0), (639.0, 479.0), (320.0, 240.0)] {
        let a = true_wcs.pixel_to_sky(x, y).unwrap();
        let b = sol.pixel_to_sky(x, y).unwrap();
        assert!(
            a.angular_separation_deg(b) < 1e-4,
            "corner ({x},{y}) error {} deg",
            a.angular_separation_deg(b)
        );
    }
}

#[test]
fn astrometry_handles_reflected_handedness_near_pole_and_noisy_outliers() {
    let width = 512u32;
    let height = 384u32;
    let true_center = SkyCoord::new(210.0, 88.6).unwrap();
    let true_wcs = make_true_wcs(width, height, true_center, 18.0, 68.0, true);

    let pts = generate_well_spaced_pixels(width, height, 42, 20.0, 28.0, 314);
    let mut rng = Lcg::new(2718);
    let mut det_stars = Vec::new();
    let mut cat_stars = Vec::new();

    for (i, &[x, y]) in pts.iter().enumerate() {
        let sky = true_wcs.pixel_to_sky(x, y).unwrap();
        cat_stars.push(CatalogStar {
            source_id: 2000 + i as u64,
            sky,
            phot_g_mean_mag: 6.5 + i as f64 * 0.09,
            phot_bp_mean_mag: None,
            phot_rp_mean_mag: None,
            name: None,
            reference_rgb: None,
        });
        // Drop 25% of catalog stars from detections, add subpixel centroid jitter to the rest.
        if i % 4 != 0 {
            let jx = x + rng.signed() * 0.40;
            let jy = y + rng.signed() * 0.40;
            det_stars.push(Star {
                x: jx as f32,
                y: jy as f32,
                flux: 400.0 - (i as f32 * 5.0) + rng.signed() as f32 * 40.0,
                fwhm: 2.5,
                elongation: 1.0,
            });
        }
    }
    // Inject 12 spurious uncataloged detections.
    for k in 0..12 {
        det_stars.push(Star {
            x: (30.0 + rng.next_f64() * 450.0) as f32,
            y: (30.0 + rng.next_f64() * 320.0) as f32,
            flux: 320.0 - k as f32 * 10.0,
            fwhm: 2.5,
            elongation: 1.0,
        });
    }
    det_stars.sort_unstable_by(|a, b| b.flux.total_cmp(&a.flux));

    let report = Report {
        width,
        height,
        stars: det_stars,
        fwhm: 2.5,
        elongation: 1.0,
        background: 0.01,
        noise: 0.001,
        quality: 0.9,
        streaks: Vec::new(),
    };
    let catalog = Catalog::from_stars(cat_stars).unwrap();
    let seed = SolveSeed {
        center: SkyCoord::new(206.0, 88.45).unwrap(),
        scale: PixelScale::from_arcsec_per_pixel(17.1).unwrap(),
    };

    // With reflection disabled, mirrored field must be rejected.
    let no_mirror = SolveOptions {
        allow_reflection: false,
        ..SolveOptions::default()
    };
    assert!(solve_astrometry(&report, &catalog, &seed, &no_mirror, STOP).is_err());

    // With reflection enabled, near-pole mirrored noisy field solves accurately.
    let sol = solve_astrometry(&report, &catalog, &seed, &SolveOptions::default(), STOP).unwrap();
    assert!(sol.mirrored);
    assert!(sol.wcs.cd_determinant() < 0.0);
    assert!(sol.matched_count >= 28, "matches={}", sol.matched_count);
    assert!(sol.rms_px < 0.65, "rms_px={}", sol.rms_px);
    assert!(
        sol.wcs
            .center_sky()
            .unwrap()
            .angular_separation_deg(true_center)
            < 0.01
    );
}

#[test]
fn astrometry_rejects_unrelated_wrong_scale_collinear_symmetric_dense_random_and_cancel() {
    let width = 400u32;
    let height = 300u32;
    let center = SkyCoord::new(120.0, 25.0).unwrap();
    let true_wcs = make_true_wcs(width, height, center, 20.0, 15.0, false);

    let pts = generate_well_spaced_pixels(width, height, 24, 20.0, 25.0, 55);
    let make_report = |coords: &[[f64; 2]]| Report {
        width,
        height,
        stars: coords
            .iter()
            .enumerate()
            .map(|(i, &[x, y])| Star {
                x: x as f32,
                y: y as f32,
                flux: 100.0 - i as f32,
                fwhm: 2.4,
                elongation: 1.0,
            })
            .collect(),
        fwhm: 2.4,
        elongation: 1.0,
        background: 0.01,
        noise: 0.001,
        quality: 0.9,
        streaks: Vec::new(),
    };
    let catalog = Catalog::from_stars(
        pts.iter()
            .enumerate()
            .map(|(i, &[x, y])| CatalogStar {
                source_id: i as u64 + 1,
                sky: true_wcs.pixel_to_sky(x, y).unwrap(),
                phot_g_mean_mag: 8.0 + i as f64 * 0.1,
                phot_bp_mean_mag: None,
                phot_rp_mean_mag: None,
                name: None,
                reference_rgb: None,
            })
            .collect(),
    )
    .unwrap();
    let report = make_report(&pts);

    // 1. Unrelated sky region.
    let wrong_sky = SolveSeed {
        center: SkyCoord::new(10.0, -40.0).unwrap(),
        scale: PixelScale::from_arcsec_per_pixel(20.0).unwrap(),
    };
    assert!(matches!(
        solve_astrometry(
            &report,
            &catalog,
            &wrong_sky,
            &SolveOptions::default(),
            STOP
        ),
        Err(CatalogError::InsufficientStars { .. } | CatalogError::NoSolution { .. })
    ));

    // 2. Wrong pixel scale (off by 2x).
    let wrong_scale = SolveSeed {
        center,
        scale: PixelScale::from_arcsec_per_pixel(40.0).unwrap(),
    };
    assert!(matches!(
        solve_astrometry(
            &report,
            &catalog,
            &wrong_scale,
            &SolveOptions::default(),
            STOP
        ),
        Err(CatalogError::NoSolution { .. } | CatalogError::DegenerateSolution { .. })
    ));

    // 3. Collinear stars must be rejected as degenerate / unsolved.
    let line_pts: Vec<[f64; 2]> = (0..8)
        .map(|i| [40.0 + i as f64 * 40.0, 50.0 + i as f64 * 25.0])
        .collect();
    let line_cat = Catalog::from_stars(
        line_pts
            .iter()
            .enumerate()
            .map(|(i, &[x, y])| CatalogStar {
                source_id: i as u64 + 1,
                sky: true_wcs.pixel_to_sky(x, y).unwrap(),
                phot_g_mean_mag: 8.0 + i as f64 * 0.1,
                phot_bp_mean_mag: None,
                phot_rp_mean_mag: None,
                name: None,
                reference_rgb: None,
            })
            .collect(),
    )
    .unwrap();
    let good_seed = SolveSeed {
        center,
        scale: PixelScale::from_arcsec_per_pixel(20.0).unwrap(),
    };
    let line_err = solve_astrometry(
        &make_report(&line_pts),
        &line_cat,
        &good_seed,
        &SolveOptions::default(),
        STOP,
    )
    .unwrap_err();
    assert!(
        matches!(
            line_err,
            CatalogError::DegenerateSolution { .. } | CatalogError::NoSolution { .. }
        ),
        "got {line_err:?}"
    );

    // 4. Symmetric 4-star square must be rejected as ambiguous.
    let sq = [[120.0, 70.0], [280.0, 70.0], [280.0, 230.0], [120.0, 230.0]];
    let sq_cat = Catalog::from_stars(
        sq.iter()
            .enumerate()
            .map(|(i, &[x, y])| CatalogStar {
                source_id: i as u64 + 1,
                sky: true_wcs.pixel_to_sky(x, y).unwrap(),
                phot_g_mean_mag: 8.0,
                phot_bp_mean_mag: None,
                phot_rp_mean_mag: None,
                name: None,
                reference_rgb: None,
            })
            .collect(),
    )
    .unwrap();
    let sq_opts = SolveOptions {
        min_matches: 4,
        ..SolveOptions::default()
    };
    let sq_err =
        solve_astrometry(&make_report(&sq), &sq_cat, &good_seed, &sq_opts, STOP).unwrap_err();
    assert!(
        matches!(sq_err, CatalogError::AmbiguousSolution { .. }),
        "expected AmbiguousSolution for symmetric square, got {sq_err:?}"
    );

    // 5. Dense random chance-coincidence field must be rejected.
    let mut rng_a = Lcg::new(111);
    let mut rng_b = Lcg::new(999);
    let dense_det: Vec<[f64; 2]> = (0..320)
        .map(|_| {
            [
                rng_a.next_f64() * 398.0 + 1.0,
                rng_a.next_f64() * 298.0 + 1.0,
            ]
        })
        .collect();
    let dense_cat = Catalog::from_stars(
        (0..320)
            .map(|i| {
                let x = rng_b.next_f64() * 398.0 + 1.0;
                let y = rng_b.next_f64() * 298.0 + 1.0;
                CatalogStar {
                    source_id: i as u64 + 1,
                    sky: true_wcs.pixel_to_sky(x, y).unwrap(),
                    phot_g_mean_mag: 7.0 + i as f64 * 0.02,
                    phot_bp_mean_mag: None,
                    phot_rp_mean_mag: None,
                    name: None,
                    reference_rgb: None,
                }
            })
            .collect(),
    )
    .unwrap();
    assert!(
        solve_astrometry(
            &make_report(&dense_det),
            &dense_cat,
            &good_seed,
            &SolveOptions::default(),
            STOP
        )
        .is_err()
    );

    // 6. Cancellation and invalid inputs.
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        solve_astrometry(
            &report,
            &catalog,
            &good_seed,
            &SolveOptions::default(),
            &cancelled
        ),
        Err(CatalogError::Cancelled)
    ));
    let mut bad_report = report.clone();
    bad_report.stars[0].x = f32::NAN;
    assert!(matches!(
        solve_astrometry(
            &bad_report,
            &catalog,
            &good_seed,
            &SolveOptions::default(),
            STOP
        ),
        Err(CatalogError::InvalidInput { .. })
    ));
}

// ---------------------------------------------------------------------------
// 4. Photometry and scene-linear Rec.2020 stellar color calibration
// ---------------------------------------------------------------------------

#[test]
fn bp_rp_temperature_and_planck_rec2020_model_are_smooth_and_g2v_neutral() {
    let t_blue = estimate_teff_from_bp_rp(0.0).unwrap();
    let t_sun = estimate_teff_from_bp_rp(color::SOLAR_G2V_BP_RP).unwrap();
    let t_red = estimate_teff_from_bp_rp(1.8).unwrap();
    assert!(t_blue > 9500.0 && t_sun > 5500.0 && t_sun < 5900.0 && t_red < 4100.0);
    assert!(estimate_teff_from_bp_rp(f64::NAN).is_none());

    // Planckian locus produces strictly positive Linear Rec.2020 across [1700K, 25000K].
    for t in (1700..=25000).step_by(300) {
        let [x, y] = planck_xy_from_teff(f64::from(t)).unwrap();
        assert!(x > 0.24 && x < 0.60 && y > 0.24 && y < 0.44);
    }

    // Solar G2V white reference maps BP-RP = 0.82 to neutral [1, 1, 1].
    let g2v =
        reference_rec2020_from_bp_rp(color::SOLAR_G2V_BP_RP, WhiteReference::G2vSolar).unwrap();
    assert!(
        (g2v[0] - 1.0).abs() < 1e-5 && (g2v[1] - 1.0).abs() < 1e-5 && (g2v[2] - 1.0).abs() < 1e-5
    );

    let hot = reference_rec2020_from_bp_rp(0.0, WhiteReference::G2vSolar).unwrap();
    let cool = reference_rec2020_from_bp_rp(1.6, WhiteReference::G2vSolar).unwrap();
    assert!(
        hot[2] > 1.2 && hot[0] < 0.9,
        "hot star should be blue: {hot:?}"
    );
    assert!(
        cool[0] > 1.15 && cool[2] < 0.7,
        "cool star should be red: {cool:?}"
    );
}

#[test]
fn color_calibration_recovers_rec2020_gains_rejects_saturated_blended_and_outliers() {
    let width = 512u32;
    let height = 384u32;
    let true_center = SkyCoord::new(200.0, 32.0).unwrap();
    let true_wcs = make_true_wcs(width, height, true_center, 18.0, 22.0, false);

    // True multiplicative gains needed to correct a tinted camera in scene-linear Rec.2020.
    let target_gains = [1.42f32, 1.0f32, 0.74f32];
    let sky_bg = [0.026f32, 0.014f32, 0.021f32];
    let mut frame = make_sky_frame(width, height, sky_bg, 0.0005, 888);

    let pts = generate_well_spaced_pixels(width, height, 32, 26.0, 38.0, 777);
    let mut cat_stars = Vec::new();
    let mut rng = Lcg::new(12345);

    for (i, &[x, y]) in pts.iter().enumerate() {
        let bp_rp = -0.1 + 1.9 * (i as f64 / (pts.len() - 1) as f64);
        let g_mag = 7.0 + i as f64 * 0.1;
        let bp_mag = g_mag + 0.5 * bp_rp;
        let rp_mag = g_mag - 0.5 * bp_rp;
        let ref_rgb = reference_rec2020_from_bp_rp(bp_rp, WhiteReference::G2vSolar).unwrap();

        // Raw sensor star before calibration = ref_rgb / target_gains.
        let mut raw_color = [
            ref_rgb[0] / target_gains[0],
            ref_rgb[1] / target_gains[1],
            ref_rgb[2] / target_gains[2],
        ];
        let mut scale = 0.25f32 + 0.20 * (rng.next_f64() as f32);
        let mut cap = None;

        match i {
            // Two threshold-saturated bright stars (peak > 0.95).
            0 | 1 => {
                scale = 1.6;
                cap = Some(1.0);
            }
            // Flat-top clipped star below 0.90 threshold (tests geometric >=5-pixel plateau detector!).
            2 => {
                scale = 1.8;
                cap = Some(0.55);
            }
            // Unresolved blended double star (4 px apart -> merged elongated PSF).
            3 => {
                render_gaussian_star(&mut frame, x + 4.0, y, 1.3, [0.45, 0.10, 0.05], None);
            }
            // Two severe color outliers (e.g., heavily reddened or wrong catalog color).
            4 | 5 => {
                raw_color[0] *= 2.4;
                raw_color[2] *= 0.35;
            }
            // Resolved crowded neighbor (8.5 px apart: cleanly detected by `stars::inspect`
            // as a separate source yet inside `aperture_radius + neighbor_margin_px`).
            6 => {
                let comp_g = raw_color[1] * scale * 0.9;
                render_gaussian_star(
                    &mut frame,
                    x + 8.5,
                    y,
                    1.3,
                    [comp_g * 1.4, comp_g, comp_g * 0.5],
                    None,
                );
            }
            _ => {}
        }

        let peak_rgb = raw_color.map(|c| c * scale);
        render_gaussian_star(&mut frame, x, y, 1.4, peak_rgb, cap);

        let sky = true_wcs.pixel_to_sky(x, y).unwrap();
        let ref_srgb = REC2020_TO_SRGB.mul_vec(ref_rgb);
        let ref_srgb_positive = ref_srgb.iter().all(|&v| v > 0.0).then_some(ref_srgb);

        cat_stars.push(CatalogStar {
            source_id: 9000 + i as u64,
            sky,
            phot_g_mean_mag: g_mag,
            phot_bp_mean_mag: Some(bp_mag),
            phot_rp_mean_mag: Some(rp_mag),
            name: None,
            reference_rgb: ref_srgb_positive,
        });
    }

    let catalog = Catalog::from_stars(cat_stars).unwrap();
    let report = stars::inspect(&frame, STOP).unwrap();
    let seed = SolveSeed {
        center: SkyCoord::new(200.1, 32.1).unwrap(),
        scale: PixelScale::from_arcsec_per_pixel(18.5).unwrap(),
    };
    let sol = solve_astrometry(&report, &catalog, &seed, &SolveOptions::default(), STOP).unwrap();

    // 1. Force Gaia BP-RP broadband approximation.
    let bp_rp_opts = ColorCalibrationOptions {
        reference_mode: ColorReferenceMode::GaiaBpRpApproximation,
        ..ColorCalibrationOptions::default()
    };
    let cal = calibrate_color(&frame, &report, &sol, &bp_rp_opts, STOP).unwrap();
    assert_eq!(cal.color_space, ColorSpace::LinearRec2020);
    assert_eq!(cal.method, CalibrationMethod::GaiaBpRpApproximation);
    assert!(!cal.is_full_spcc);
    assert!(!cal.method.is_full_spcc());
    assert!(
        cal.photometry.rejected_saturated >= 3,
        "{:?}",
        cal.photometry
    );
    assert!(
        cal.photometry.rejected_elongated >= 1,
        "{:?}",
        cal.photometry
    );
    assert!(cal.photometry.rejected_crowded >= 1, "{:?}", cal.photometry);
    assert!(
        cal.stars_rejected_outliers >= 2,
        "outliers={}",
        cal.stars_rejected_outliers
    );
    assert!(cal.stars_used >= 18, "stars_used={}", cal.stars_used);

    for c in 0..3 {
        let rel = (cal.rgb_gains[c] / target_gains[c] - 1.0).abs();
        assert!(
            rel < 0.03,
            "channel {c} gain {:.4} vs target {:.4}",
            cal.rgb_gains[c],
            target_gains[c]
        );
    }

    // 2. Explicit reference RGB mode with Linear sRGB -> Linear Rec.2020 conversion
    //    and PreserveLuminance normalization.
    let explicit_opts = ColorCalibrationOptions {
        reference_mode: ColorReferenceMode::ExplicitReferenceRgb,
        reference_rgb_space: ReferenceRgbSpace::LinearSrgb,
        normalization: GainNormalization::PreserveLuminance,
        ..ColorCalibrationOptions::default()
    };
    let cal_explicit = calibrate_color(&frame, &report, &sol, &explicit_opts, STOP).unwrap();
    assert_eq!(cal_explicit.method, CalibrationMethod::ExplicitReferenceRgb);
    assert!(!cal_explicit.is_full_spcc);
    assert!((rec2020_luminance(cal_explicit.rgb_gains) - 1.0).abs() < 1e-4);
    let r_over_g = cal_explicit.rgb_gains[0] / cal_explicit.rgb_gains[1];
    let b_over_g = cal_explicit.rgb_gains[2] / cal_explicit.rgb_gains[1];
    assert!((r_over_g - target_gains[0]).abs() < 0.05);
    assert!((b_over_g - target_gains[2]).abs() < 0.05);

    // 3. Apply calibration + background neutralization and verify neutral sky background.
    let mut corrected = frame.clone();
    apply_color_calibration(&mut corrected, &cal, true, STOP).unwrap();
    let new_bg = [
        cal.background_rgb[0] * cal.rgb_gains[0] + cal.background_offset[0],
        cal.background_rgb[1] * cal.rgb_gains[1] + cal.background_offset[1],
        cal.background_rgb[2] * cal.rgb_gains[2] + cal.background_offset[2],
    ];
    assert!((new_bg[0] - new_bg[1]).abs() < 1e-5 && (new_bg[2] - new_bg[1]).abs() < 1e-5);

    // 4. Failure cases: all stars saturated and cancellation.
    let strict_sat = ColorCalibrationOptions {
        photometry: PhotometryOptions {
            saturation_threshold: Some(0.05),
            ..PhotometryOptions::default()
        },
        ..bp_rp_opts
    };
    assert!(matches!(
        calibrate_color(&frame, &report, &sol, &strict_sat, STOP),
        Err(CatalogError::InsufficientStars { .. })
    ));

    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        calibrate_color(&frame, &report, &sol, &bp_rp_opts, &cancelled),
        Err(CatalogError::Cancelled)
    ));
    assert!(matches!(
        apply_color_calibration(&mut corrected, &cal, true, &cancelled),
        Err(CatalogError::Cancelled)
    ));
}
