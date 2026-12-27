use super::*;
use rawr_core::{
    DngFixVignetteRadial, DngGainMap, DngWarpRectilinear, DngWarpRectilinearPlane,
    PanasonicEmbeddedOptics, SonyEmbeddedOptics,
};

#[test]
fn loads_full_bundled_lensfun_database_with_cameras_lenses_and_mounts() {
    let db = LensDatabase::with_builtin_profiles();
    assert!(
        db.camera_count() >= 500,
        "expected full camera catalog, got {}",
        db.camera_count()
    );
    assert!(
        db.lens_count() >= 1000,
        "expected full lens catalog, got {}",
        db.lens_count()
    );
    assert!(
        db.mount_count() >= 30,
        "expected full mount catalog, got {}",
        db.mount_count()
    );
    assert!(!db.camera_entries().is_empty());
    assert!(!db.lens_entries().is_empty());
}

#[test]
fn cross_sensor_camera_lens_combinations_scale_crop_factor_accurately() {
    let db = LensDatabase::with_builtin_profiles();
    let settings = OpticsSettings::default();

    // Full-frame Canon EF lens mounted on a Full-Frame Canon EOS 5D Mark IV (1.0x crop)
    let q_ff = OpticsQuery {
        camera_make: Some("Canon"),
        camera_model: Some("Canon EOS 5D Mark IV"),
        lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
        focal_mm: Some(24.0),
        aperture: Some(2.8),
        distance_m: Some(10.0),
        is_raw: true,
        ..Default::default()
    };
    let res_ff = db.resolve_full(&q_ff, 6000, 4000, &settings);
    assert!(res_ff.info.matched);
    assert_eq!(res_ff.info.source, ProfileSourceUsed::Lensfun);
    assert!((res_ff.info.effective_crop - 1.0).abs() < 0.05);
    assert!(!res_ff.field.is_identity);

    // Same full-frame lens mounted on an APS-C Canon EOS 90D (1.6x crop)
    let q_apsc = OpticsQuery {
        camera_make: Some("Canon"),
        camera_model: Some("Canon EOS 90D"),
        lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
        focal_mm: Some(24.0),
        aperture: Some(2.8),
        distance_m: Some(10.0),
        is_raw: true,
        ..Default::default()
    };
    let res_apsc = db.resolve_full(&q_apsc, 6000, 4000, &settings);
    assert!(res_apsc.info.matched);
    assert!(res_apsc.info.effective_crop > 1.5);

    // Corner vignetting compensation on APS-C (central sweet spot) should be milder than Full-Frame!
    let (_, _, _, vig_ff_corner) = res_ff.field.sample_uv(0.0, 0.0);
    let (_, _, _, vig_apsc_corner) = res_apsc.field.sample_uv(0.0, 0.0);
    assert!(
        vig_ff_corner >= vig_apsc_corner - 0.02,
        "FF corner vignette gain ({vig_ff_corner}) should be >= APS-C ({vig_apsc_corner})"
    );
}

#[test]
fn brand_new_unknown_camera_uses_exif_crop_factor_and_matches_lenses() {
    let db = LensDatabase::with_builtin_profiles();
    let settings = OpticsSettings::default();

    let query = OpticsQuery {
        camera_make: Some("Sony"),
        camera_model: Some("ILCE-Future-2030"),
        lens_model: Some("FE 24-70mm F2.8 GM"),
        focal_mm: Some(24.0),
        aperture: Some(2.8),
        sensor_crop_factor: Some(1.5), // e.g., inferred from FocalLengthIn35mmFilm = 36mm
        is_raw: true,
        ..Default::default()
    };
    let res = db.resolve_full(&query, 6000, 4000, &settings);
    assert!(
        res.info.matched,
        "unknown future body should still match lens"
    );
    assert!((res.info.effective_crop - 1.5).abs() < 0.05);
}

#[test]
fn portrait_and_landscape_produce_symmetric_radial_corrections() {
    let db = LensDatabase::with_builtin_profiles();
    let settings = OpticsSettings {
        auto_scale: false,
        ..Default::default()
    };
    let query = OpticsQuery {
        camera_make: Some("Canon"),
        camera_model: Some("Canon EOS 5D Mark IV"),
        lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
        focal_mm: Some(24.0),
        aperture: Some(2.8),
        is_raw: true,
        ..Default::default()
    };
    let land = db.resolve_full(&query, 6000, 4000, &settings);
    let port = db.resolve_full(&query, 4000, 6000, &settings);

    let (_, _, _, vig_land) = land.field.sample_uv(0.0, 0.0);
    let (_, _, _, vig_port) = port.field.sample_uv(0.0, 0.0);
    assert!(
        (vig_land - vig_port).abs() < 1e-3,
        "corner vignette gain must match in landscape ({vig_land}) and portrait ({vig_port})"
    );
}

#[test]
fn auto_scale_keeps_all_perimeter_coordinates_in_bounds() {
    let db = LensDatabase::with_builtin_profiles();
    let settings = OpticsSettings {
        auto_scale: true,
        ..Default::default()
    };
    let query = OpticsQuery {
        camera_make: Some("Canon"),
        camera_model: Some("Canon EOS 5D Mark IV"),
        lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
        focal_mm: Some(70.0), // pincushion end where corners would otherwise go out of bounds
        aperture: Some(2.8),
        is_raw: true,
        ..Default::default()
    };
    let res = db.resolve_full(&query, 6000, 4000, &settings);
    assert!(res.info.matched);
    for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.0)] {
        let (_, g, _, _) = res.field.sample_uv(u, v);
        assert!(
            g[0] >= -0.002 && g[0] <= 1.002 && g[1] >= -0.002 && g[1] <= 1.002,
            "auto-scaled green UV out of bounds at ({u},{v}): {g:?}"
        );
    }
}

#[test]
fn non_raw_auto_skips_double_correction_unless_forced() {
    let db = LensDatabase::with_builtin_profiles();
    let query = OpticsQuery {
        camera_make: Some("Canon"),
        camera_model: Some("Canon EOS 5D Mark IV"),
        lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
        focal_mm: Some(24.0),
        aperture: Some(2.8),
        is_raw: false, // JPEG already corrected in-camera
        ..Default::default()
    };
    let auto_res = db.resolve_full(&query, 6000, 4000, &OpticsSettings::default());
    assert!(!auto_res.info.matched);
    assert!(auto_res.info.skipped_non_raw_auto);
    assert!(auto_res.field.is_identity);

    let forced = OpticsSettings {
        profile_source: LensProfileSource::Lensfun,
        ..Default::default()
    };
    let forced_res = db.resolve_full(&query, 6000, 4000, &forced);
    assert!(forced_res.info.matched);
    assert!(!forced_res.field.is_identity);
}

#[test]
fn evaluates_dng_sony_and_panasonic_embedded_optics_fields() {
    let db = LensDatabase::with_builtin_profiles();
    let settings = OpticsSettings {
        auto_scale: false,
        ..Default::default()
    };

    // 1. DNG WarpRectilinear (3 planes = distortion + TCA) + FixVignetteRadial + GainMap
    let dng_emb = EmbeddedOpticsData {
        label: "DNG OpcodeList3".to_owned(),
        dng_warp_rectilinear: Some(DngWarpRectilinear {
            planes: vec![
                DngWarpRectilinearPlane {
                    kr: [1.0, -0.04, 0.005, 0.0, 0.0, 0.0],
                    kr_all: None,
                    kt: [0.0, 0.0],
                },
                DngWarpRectilinearPlane {
                    kr: [1.0, -0.042, 0.005, 0.0, 0.0, 0.0],
                    kr_all: None,
                    kt: [0.0, 0.0],
                },
                DngWarpRectilinearPlane {
                    kr: [1.0, -0.044, 0.005, 0.0, 0.0, 0.0],
                    kr_all: None,
                    kt: [0.0, 0.0],
                },
            ],
            center: [0.5, 0.5],
            reciprocal: false,
        }),
        dng_vignette_radial: Some(DngFixVignetteRadial {
            k: [0.45, 0.1, 0.0, 0.0, 0.0],
            center: [0.5, 0.5],
        }),
        dng_gain_map: Some(DngGainMap {
            cols: 2,
            rows: 2,
            region: [0.0, 0.0, 1.0, 1.0],
            gains: vec![1.1, 1.0, 1.0, 1.1],
        }),
        ..Default::default()
    };
    let q_dng = OpticsQuery {
        is_raw: true,
        embedded: Some(&dng_emb),
        ..Default::default()
    };
    let res_dng = db.resolve_full(&q_dng, 4000, 3000, &settings);
    assert_eq!(res_dng.info.source, ProfileSourceUsed::EmbeddedRaw);
    assert!(res_dng.field.has_warp);
    assert!(res_dng.field.has_tca);
    assert!(res_dng.field.has_vignette);
    let (r, g, b, vig) = res_dng.field.sample_uv(0.0, 0.0);
    assert!((r[0] - g[0]).abs() > 1e-4);
    assert!((b[0] - g[0]).abs() > 1e-4);
    assert!(vig > 1.4);

    // 2. Sony 16-knot embedded LUTs
    let sony_emb = EmbeddedOpticsData {
        label: "Sony ARW".to_owned(),
        sony: Some(SonyEmbeddedOptics {
            distortion_knots: Some(vec![
                0.0, -40.0, -90.0, -150.0, -220.0, -300.0, -390.0, -490.0, -600.0, -720.0, -850.0,
                -980.0, -1100.0, -1220.0, -1350.0, -1500.0,
            ]),
            vignette_knots: Some(vec![
                0.0, 50.0, 120.0, 200.0, 320.0, 480.0, 680.0, 920.0, 1200.0, 1520.0, 1880.0,
                2280.0, 2700.0, 3150.0, 3600.0, 4096.0,
            ]),
            ca_red_knots: None,
            ca_blue_knots: None,
        }),
        ..Default::default()
    };
    let res_sony = db.resolve_full(
        &OpticsQuery {
            is_raw: true,
            embedded: Some(&sony_emb),
            ..Default::default()
        },
        6000,
        4000,
        &settings,
    );
    assert!(res_sony.field.has_warp);
    assert!(res_sony.field.has_vignette);

    // 3. Panasonic RW2 0x0119
    let pana_emb = EmbeddedOpticsData {
        label: "Panasonic RW2".to_owned(),
        panasonic: Some(PanasonicEmbeddedOptics {
            scale: 1.02,
            a: -0.05,
            b: 0.01,
            c: 0.0,
        }),
        ..Default::default()
    };
    let res_pana = db.resolve_full(
        &OpticsQuery {
            is_raw: true,
            embedded: Some(&pana_emb),
            ..Default::default()
        },
        5184,
        3888,
        &settings,
    );
    assert!(res_pana.field.has_warp);
}

#[test]
fn parses_and_evaluates_adobe_lcp_profile() {
    let sample_lcp = r#"
    <x:xmpmeta xmlns:x="adobe:ns:meta/">
      <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
        <rdf:Description xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
          <stCamera:CameraProfiles>
            <rdf:Seq>
              <rdf:li stCamera:Make="Canon" stCamera:Model="Canon EOS R5"
                      stCamera:Lens="RF 28-70mm F2 L USM"
                      stCamera:FocalLength="28.0" stCamera:ApertureValue="2.0"
                      stCamera:FocusDistance="10.0" stCamera:SensorFormatFactor="1.0">
                <stCamera:PerspectiveModel stCamera:FocalLengthX="0.78" stCamera:FocalLengthY="0.78"
                    stCamera:ImageXCenter="0.5" stCamera:ImageYCenter="0.5"
                    stCamera:RadialDistortParam1="-0.12" stCamera:RadialDistortParam2="0.03"
                    stCamera:RadialDistortParam3="0.0"/>
                <stCamera:VignetteModel stCamera:FocalLengthX="0.78" stCamera:FocalLengthY="0.78"
                    stCamera:VignetteModelParam1="-0.85" stCamera:VignetteModelParam2="0.25"
                    stCamera:VignetteModelParam3="0.0"/>
              </rdf:li>
            </rdf:Seq>
          </stCamera:CameraProfiles>
        </rdf:Description>
      </rdf:RDF>
    </x:xmpmeta>
    "#;

    let prof = LcpProfile::parse_xml(sample_lcp).expect("LCP XML should parse");
    assert_eq!(prof.lens_name, "RF 28-70mm F2 L USM");
    assert_eq!(prof.entries.len(), 1);
    let field = prof.bake_field(
        28.0,
        2.0,
        10.0,
        1.0,
        6000,
        4000,
        &OpticsSettings {
            auto_scale: false,
            ..Default::default()
        },
    );
    assert!(field.has_warp);
    assert!(field.has_vignette);
    let (_, _, _, vig_corner) = field.sample_uv(0.0, 0.0);
    assert!(vig_corner > 1.15);
}

#[test]
fn identity_geometry_maps_uv_unchanged() {
    let m = geometry_inverse_homography(&GeometrySettings::default(), 1.5);
    assert!((m[0][0] - 1.0).abs() < 1e-5);
    assert!((m[1][1] - 1.0).abs() < 1e-5);
    assert!((m[0][2]).abs() < 1e-5);
    assert!((m[1][2]).abs() < 1e-5);
}
