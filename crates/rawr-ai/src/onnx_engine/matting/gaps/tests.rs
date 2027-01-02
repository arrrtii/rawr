use super::*;
use rawr_core::{AiMaskSource, MaskCombineOp, SubjectEdges};

const W: usize = 128;
const BACKDROP: Rgb = [80, 60, 34];
const SKIN: Rgb = [74, 51, 42];
const HAIR: Rgb = [65, 38, 21];

fn photo() -> Vec<u16> {
    (0..W * W)
        .flat_map(|i| {
            let (x, y) = (i % W, i / W);
            let gap = (42..88).contains(&x) && (40..86).contains(&y);
            let rgb = if gap && x == 64 {
                HAIR
            } else if gap || x < 20 {
                BACKDROP
            } else {
                SKIN
            };
            let [r, g, b] = rgb.map(|c| u16::from(c) * 257);
            [r, g, b, 65535]
        })
        .collect()
}

fn source(samples: Vec<MatteBackgroundSample>) -> SubMask {
    let mut edges = SubjectEdges::default();
    edges.settings.background_samples = samples;
    SubMask::Raster {
        label: "Subject".into(),
        width: W as u32,
        height: W as u32,
        alpha_r8: vec![255; W * W],
        op: MaskCombineOp::Add,
        source: Some(AiMaskSource::Target {
            target_id: "subject".into(),
        }),
        depth_selection: None,
        subject_edges: Some(Box::new(edges)),
    }
}

fn working(rgba: &[u16]) -> WorkingImage<'_> {
    WorkingImage {
        rgba,
        source_size: (W, W),
        w: W,
        h: W,
        map: vec![255; W * W],
    }
}

#[test]
fn automatic_anchors_require_a_surrounded_patch_and_independent_background_evidence() {
    let rgba = photo();
    let mut img = working(&rgba);
    for row in &mut img.map.as_chunks_mut::<W>().0[40..86] {
        row[42..88].fill(UNKNOWN);
    }
    let cancel = AtomicBool::new(false);
    let sub = source(vec![]);
    let gap = 64 * W + 52;
    let hair = 64 * W + 64;
    assert!(img.seed_gaps(&sub, &cancel).unwrap().is_none());
    for row in img.map.as_chunks_mut::<W>().0 {
        row[..20].fill(0);
    }
    let enclosed = img.map.clone();
    img.map[gap] = 255;
    assert!(
        img.seed_gaps(&sub, &cancel).unwrap().is_none(),
        "shared foreground colour"
    );
    img.map.clone_from(&enclosed);
    for row in &mut img.map.as_chunks_mut::<W>().0[40..86] {
        row[20..42].fill(UNKNOWN);
    }
    assert!(
        img.seed_gaps(&sub, &cancel).unwrap().is_none(),
        "open contour"
    );
    img.map = enclosed;
    let detail = img.seed_gaps(&sub, &cancel).unwrap().unwrap();
    assert_eq!(img.map[gap], 0);
    assert_eq!(img.map[hair], UNKNOWN);
    assert!(detail[hair] > 60);
    assert_eq!(img.map[64 * W + 96], 255);
    assert_eq!(detail[gap], 0);
}

#[test]
fn local_sample_can_open_a_solid_mask_and_preserve_an_isolated_strand() {
    let rgba = photo();
    let mut image = working(&rgba);
    let sample = MatteBackgroundSample {
        point: [58. / 128., 0.5],
        radius: 0.19,
    };
    let cancel = AtomicBool::new(false);
    let detail = image
        .seed_gaps(&source(vec![sample]), &cancel)
        .unwrap()
        .unwrap();
    for row in 55..75 {
        let i = row * W;
        assert_eq!(image.map[i + 55], 0);
        assert_eq!(image.map[i + 64], UNKNOWN, "hair needs fractional coverage");
        assert!(detail[i + 64] > 60);
        assert_eq!(image.map[i + 71], 0);
        assert_eq!(image.map[i + 87], 255, "same colour outside radius");
        assert_eq!(image.map[i + 39], 255, "nearby skin");
        assert_eq!(detail[i + 55], 0);
    }
    assert!(image.map.iter().all(|&a| matches!(a, 0 | UNKNOWN | 255)));
    assert!(image.map.contains(&UNKNOWN));
}

#[test]
fn correction_restores_removed_samples_and_preserves_every_unmarked_pixel() {
    let (w, h) = (1200, 100);
    let point = |x| MatteBackgroundSample {
        point: [x, 0.5],
        radius: 0.1,
    };
    let mut sub = source(vec![point(0.1)]);
    let SubMask::Raster {
        subject_edges: Some(edges),
        ..
    } = &mut sub
    else {
        unreachable!()
    };
    edges.matte = Some(
        rawr_core::SubjectMatte::new(w as u32, h as u32, vec![196; w * h])
            .unwrap()
            .with_samples(&[point(0.3)]),
    );
    let correction = Correction::new(&sub, w, h, &AtomicBool::new(false))
        .unwrap()
        .unwrap();
    assert!(correction.touches(0, 0, w, h));
    assert!(!correction.touches(688, 0, w, h));
    let mut result = vec![0; w * h];
    correction.apply(&mut result);
    for (i, &v) in result.iter().enumerate() {
        let x = i % w;
        let y = i / w;
        let d2 = x.abs_diff(120).min(x.abs_diff(360)).pow(2) + y.abs_diff(50).pow(2);
        if d2 >= 100 {
            assert_eq!(v, 196);
        }
        if d2 <= 75 {
            assert_eq!(v, 0);
        }
    }
    let SubMask::Raster {
        subject_edges: Some(edges),
        ..
    } = &mut sub
    else {
        unreachable!()
    };
    edges.matte = Some(
        rawr_core::SubjectMatte::new(w as u32, h as u32, result.clone())
            .unwrap()
            .with_samples(&[point(0.1)]),
    );
    let repeat = Correction::new(&sub, w, h, &AtomicBool::new(false))
        .unwrap()
        .unwrap();
    let mut second = vec![0; w * h];
    repeat.apply(&mut second);
    assert!(
        result == second,
        "repeated matting must not build up opacity in the feather"
    );
}

#[test]
fn invalid_samples_are_inert_and_border_samples_are_bounded_and_cancellable() {
    let rgba = photo();
    let mut image = working(&rgba);
    let cancel = AtomicBool::new(false);
    let bad = MatteBackgroundSample {
        point: [f32::NAN, -1.],
        radius: 1.,
    };
    assert!(
        image
            .seed_gaps(&source(vec![bad]), &cancel)
            .unwrap()
            .is_none()
    );
    assert!(image.map.iter().all(|&a| a == 255));
    let sub = source(vec![MatteBackgroundSample {
        point: [1., 1.],
        radius: 0.1,
    }]);
    assert!(matches!(
        image.seed_gaps(&sub, &AtomicBool::new(true)),
        Err(AiError::Cancelled)
    ));
    image.seed_gaps(&sub, &cancel).unwrap();
    assert_eq!(image.map.last(), Some(&0));
}
