use super::*;
use rawr_core::{AiMaskSource, BrushDab, EditRecipe, MatteBackgroundSample, SubjectEdges};

const FACE: [f32; 4] = [0.25, 0.125, 0.75, 0.625];
const MOVED: [f32; 4] = [0.34375, 0.1875, 0.84375, 0.6875];

fn brushes() -> LocalMask {
    let dabs = (0..=50)
        .map(|i| BrushDab {
            pos: [(176.5 + i as f32 * 0.25) / 256., 185.5 / 256.],
            radius: 0.012,
            feather: 0.65,
            flow: 0.35,
        })
        .collect();
    LocalMask {
        sub_masks: vec![SubMask::Brush {
            op: MaskCombineOp::Subtract,
            dabs,
            auto_mask: true,
        }],
        ..Default::default()
    }
}

fn texture(x: u32, y: u32) -> image::Rgba<u8> {
    let hash = (x.wrapping_mul(2654435761) ^ y.wrapping_mul(387680003)).wrapping_mul(3134451);
    let value = 20 + (hash >> 25) as u8;
    image::Rgba([value, value, value, 255])
}

fn frames() -> (RgbaImage, RgbaImage) {
    let source = RgbaImage::from_fn(256, 256, texture);
    let target = RgbaImage::from_fn(256, 256, |x, y| {
        // A two-pixel local shift below the chin in addition to head movement.
        texture(
            x.saturating_sub(if y >= 182 { 26 } else { 24 }),
            y.saturating_sub(16),
        )
    });
    (source, target)
}

#[test]
fn moving_hair_gap_follows_local_texture_and_keeps_dab_properties() {
    let (source, target) = frames();
    let mut group = vec![brushes()];
    let guide = Guide::new(&mut group, FACE, Vec2::splat(256.)).unwrap();
    assert!(guide.anchors.len() < guide.count / 4);
    let motion = guide
        .fit(&source, &target, MOVED, &AtomicBool::new(false))
        .unwrap();
    motion.project(&mut group).unwrap();
    let SubMask::Brush {
        dabs,
        auto_mask: true,
        op: MaskCombineOp::Subtract,
    } = &group[0].sub_masks[0]
    else {
        panic!()
    };
    assert_eq!(dabs.len(), 51);
    for (i, dab) in dabs.iter().enumerate() {
        let expected = vec2(176.5 + i as f32 * 0.25 + 26., 185.5 + 16.);
        assert!(
            (Vec2::from(dab.pos) * 256. - expected).length() < 0.75,
            "{dab:?} {expected:?}"
        );
        assert_eq!((dab.feather, dab.flow), (0.65, 0.35));
        assert!((dab.radius - 0.012).abs() < 0.0001);
    }
}

#[test]
fn pose_rotation_and_frame_aspect_rescale_the_brush_in_physical_pixels() {
    check_rotation(0.);
    check_rotation(22.);
}

fn check_rotation(distinctive: f32) {
    let texture = |p: Vec2| {
        let luma = (120.
            + distinctive * (p.x * 0.036 - p.y * 0.052).sin()
            + 55. * (p.x * 0.21 + p.y * 0.16).sin()
            + 43. * (p.y * 0.325 - p.x * 0.12).cos()) as u8;
        image::Rgba([luma, luma, luma, 255])
    };
    let pixel = |x: u32, y: u32| vec2(x as f32 + 0.5, y as f32 + 0.5);
    let source = RgbaImage::from_fn(256, 256, |x, y| texture(pixel(x, y)));
    let center = vec2(128., 96.);
    let moved = vec2(160., 110.);
    let size = vec2(320., 272.);
    let rotate = |p: Vec2, angle: f32| {
        let (s, c) = angle.sin_cos();
        vec2(p.x * c - p.y * s, p.x * s + p.y * c)
    };
    let target = RgbaImage::from_fn(320, 272, |x, y| {
        let p = rotate(pixel(x, y) - moved, -0.045) / 1.2 + center;
        texture(p)
    });
    let min = (moved - Vec2::splat(76.8)) / size;
    let max = (moved + Vec2::splat(76.8)) / size;
    let mut group = vec![brushes()];
    let guide = Guide::new(&mut group, FACE, Vec2::splat(256.)).unwrap();
    let motion = guide.fit(
        &source,
        &target,
        [min.x, min.y, max.x, max.y],
        &AtomicBool::new(false),
    );
    if distinctive == 0. && motion.is_none() {
        // A periodic patch permits several strong fits. Declining a placement
        // is safe. Accepting one a full period from the actual position isn't.
        return;
    }
    let motion = motion.unwrap();
    motion.project(&mut group).unwrap();
    let SubMask::Brush { dabs, .. } = &group[0].sub_masks[0] else {
        panic!()
    };
    let expected = rotate(vec2(176.5, 185.5) - center, 0.045) * 1.2 + moved;
    assert!((Vec2::from(dabs[0].pos) * size - expected).length() < 1.);
    assert!((dabs[0].radius * size.y - 0.012 * 256. * 1.2).abs() < 0.1);
}

#[test]
fn blank_ambiguous_occluded_and_cancelled_matches_are_skipped() {
    let mut group = vec![brushes()];
    let guide = Guide::new(&mut group, FACE, Vec2::splat(256.)).unwrap();
    let (source, mut target) = frames();
    assert!(
        guide
            .fit(&source, &target, MOVED, &AtomicBool::new(true))
            .is_none()
    );
    for (x, y, p) in target.enumerate_pixels_mut() {
        if y >= 182 {
            *p = texture(x + 381, y + 93);
        }
    }
    let cancel = AtomicBool::new(false);
    assert!(guide.fit(&source, &target, MOVED, &cancel).is_none());
    let blank = RgbaImage::from_pixel(256, 256, image::Rgba([128, 128, 128, 255]));
    assert!(guide.fit(&blank, &blank, FACE, &cancel).is_none());
    let stripes = RgbaImage::from_fn(256, 256, |_, y| texture(55, y));
    assert!(guide.fit(&stripes, &stripes, FACE, &cancel).is_none());
    let matches = Matches(vec![Some(vec![None]), None]);
    assert!(!matches.permits(0, 0));
    assert!(matches.permits(1, 0));
}

#[test]
fn mismatched_brush_cannot_be_forced_and_unsupported_people_stay_out_of_review() {
    let (a, b) = frames();
    let image = |frame: RgbaImage| Image {
        w: frame.width(),
        h: frame.height(),
        pixels: frame
            .into_raw()
            .iter()
            .map(|&v| u16::from(v) * 257)
            .collect(),
    };
    let face = |index, face_box_uv| DetectedPerson {
        index,
        face_box_uv,
        confidence: 1.,
        thumb_w: 0,
        thumb_h: 0,
        thumb_rgba8: Vec::new(),
    };
    let mut groups = vec![vec![brushes()], vec![brushes()]];
    let near_corner = [0.01, 0.01, 0.10, 0.1];
    let source = Reference::new(
        &image(a),
        &[face(0, FACE), face(1, near_corner)],
        &mut groups,
    )
    .unwrap()
    .unwrap();
    assert!(groups[1].is_empty());
    let target = image(b);
    let cancel = AtomicBool::new(false);
    let matches = source.track(&target, &[face(0, MOVED)], &cancel).unwrap();
    assert!(matches.permits(0, 0));
    assert!(matches.confidence(0, 0).unwrap() > 0.8);
    // A standalone brush cannot be attached to a whole group by a manual selection.
    let grouped = source
        .track(&target, &[face(0, MOVED), face(1, near_corner)], &cancel)
        .unwrap();
    assert!(!grouped.permits(0, 0));
    assert!(!grouped.permits(0, 1));
    let cancelled = source.track(&target, &[face(0, MOVED)], &AtomicBool::new(true));
    assert!(cancelled.is_err());
}

#[test]
fn only_opted_in_single_person_subjects_track_refine_strokes_and_matte_hints() {
    let (source, target) = frames();
    let painted = brushes();
    let SubMask::Brush { dabs, .. } = &painted.sub_masks[0] else {
        panic!()
    };
    let mut edges = SubjectEdges::default();
    edges.settings.strokes.push(dabs[0]);
    edges
        .settings
        .background_samples
        .push(MatteBackgroundSample {
            point: dabs[5].pos,
            radius: 0.02,
        });
    let mask = LocalMask {
        sub_masks: vec![SubMask::Raster {
            source: Some(AiMaskSource::Target {
                target_id: "subject".into(),
            }),
            width: 2,
            height: 2,
            alpha_r8: vec![255; 4],
            label: String::new(),
            op: MaskCombineOp::Add,
            depth_selection: None,
            subject_edges: Some(Box::new(edges)),
        }],
        ..Default::default()
    };
    let recipe = EditRecipe {
        masks: vec![mask],
        ..Default::default()
    };
    use super::super::templates;
    assert!(templates(&recipe, 1, false)[0].is_empty());
    assert!(templates(&recipe, 2, true).iter().all(Vec::is_empty));
    let mut groups = templates(&recipe, 1, true);
    let guide = Guide::new(&mut groups[0], FACE, Vec2::splat(256.)).unwrap();
    assert!(guide.single_only);
    let motion = guide
        .fit(&source, &target, MOVED, &AtomicBool::new(false))
        .unwrap();
    motion.project(&mut groups[0]).unwrap();
    let settings = &groups[0][0].sub_masks[0].subject_edges().unwrap().settings;
    assert!((settings.strokes[0].pos[0] - dabs[0].pos[0] - 26. / 256.).abs() < 0.003);
    assert!((settings.background_samples[0].point[0] - dabs[5].pos[0] - 26. / 256.).abs() < 0.003);
}
