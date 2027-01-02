use super::*;
use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, pos2};
use rawr_core::{
    AiMaskSource, BrushDab, LocalMask, MaskCombineOp, SubMask, SubjectEdges, SubjectSettings,
};

struct StrokeTest {
    ctx: Context,
    canvas: Canvas,
    recipe: EditRecipe,
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

impl StrokeTest {
    fn new(radius: f32, dabs: Vec<BrushDab>) -> Self {
        Self::with_component(
            Tool::MaskBrush {
                mask_idx: 0,
                radius,
                feather: 0.5,
                flow: 0.85,
            },
            SubMask::Brush {
                dabs,
                auto_mask: false,
                op: MaskCombineOp::Add,
            },
        )
    }

    fn refine(target: &str, edges: Option<SubjectEdges>, size: u32) -> Self {
        Self::with_component(
            Tool::RefineEdge {
                mask_idx: 0,
                radius: 0.04,
                feather: 0.5,
                flow: 0.85,
            },
            SubMask::Raster {
                label: target.into(),
                width: size,
                height: size,
                alpha_r8: (0..size * size)
                    .map(|p| if p % size < size / 2 { 0 } else { 255 })
                    .collect(),
                op: MaskCombineOp::Add,
                source: Some(AiMaskSource::Target {
                    target_id: target.into(),
                }),
                depth_selection: None,
                subject_edges: edges.map(Box::new),
            },
        )
    }

    fn with_component(tool: Tool, component: SubMask) -> Self {
        let mut recipe = EditRecipe::default();
        recipe.masks.push(LocalMask {
            sub_masks: vec![component],
            ..Default::default()
        });
        let mut test = Self {
            ctx: Context::default(),
            canvas: Canvas {
                tool,
                ..Default::default()
            },
            recipe,
        };
        test.frame(vec![]);
        test
    }

    fn frame(&mut self, events: Vec<Event>) -> SliderResult {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1240., 912.))),
            events,
            ..Default::default()
        };
        let mut edit = SliderResult::default();
        self.ctx
            .run_ui(input, |ui| {
                edit = self.canvas.show(
                    ui,
                    (1920, 1280),
                    &PhotoMetadata::default(),
                    &mut self.recipe,
                    0,
                );
            })
            .textures_delta
            .clear();
        edit
    }

    fn dabs(&self) -> &[BrushDab] {
        let sub = &self.recipe.masks[0].sub_masks[0];
        match sub {
            SubMask::Brush { dabs, .. } => dabs,
            _ => {
                &sub.subject_edges()
                    .expect("expected refine brush")
                    .settings
                    .strokes
            }
        }
    }

    fn image(&self) -> ImageRect {
        ImageRect::new(
            Rect::from_min_size(Pos2::ZERO, vec2(1240., 912.)),
            self.canvas.pan,
            self.canvas.last_image_size,
            self.canvas.zoom,
            self.ctx.pixels_per_point(),
        )
    }
}

/// Compare the pointer position, stored stroke size and completed GPU updates.
#[test]
#[ignore = "hardware-dependent brush timings"]
fn measure_slow_brush_tracking() {
    measure_tracking(false);
}

#[test]
#[ignore = "hardware-dependent brush timings"]
fn measure_refine_brush_tracking() {
    measure_tracking(true);
}

fn measure_tracking(refine: bool) {
    use rawr_gpu::{HeadlessGpu, OverlayOptions};
    let mut gpu = HeadlessGpu::new().unwrap();
    let img = rawr_decode::generate_synthetic_bayer_raw(1920, 1280);
    let overlay = OverlayOptions {
        selected_mask_overlay: Some(0),
        ..Default::default()
    };
    let dabs = (0..4096)
        .map(|i| {
            let x = i % 200;
            BrushDab {
                pos: [
                    0.075 + x.min(200 - x) as f32 * 0.0085,
                    0.06 + (i / 100 % 23) as f32 * 0.04,
                ],
                radius: 0.04,
                feather: 0.5,
                flow: 0.85,
            }
        })
        .collect();
    let mut test = if refine {
        let edges = SubjectEdges {
            settings: SubjectSettings {
                strokes: dabs,
                ..Default::default()
            },
            ..Default::default()
        };
        StrokeTest::refine("subject", Some(edges), 1024)
    } else {
        StrokeTest::new(0.04, dabs)
    };
    gpu.pipeline
        .load_decoded_image(&gpu.device, &gpu.queue, &img, &test.recipe, overlay);
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let start = pos2(220., 420.);
    test.frame(vec![Event::PointerMoved(start), button(start, true)]);
    let mut times = Vec::new();
    let mut max_lag = 0.0_f32;
    for x in 1..=800 {
        let pos = start + vec2(x as f32, 0.);
        let edit = test.frame(vec![Event::PointerMoved(pos)]);
        max_lag = max_lag.max(pos.distance(test.image().point(test.dabs().last().unwrap().pos)));
        if edit.changed {
            let time = std::time::Instant::now();
            gpu.pipeline
                .update_develop(&gpu.device, &gpu.queue, &test.recipe, overlay);
            gpu.pipeline.poll_histogram(&gpu.device, true);
            times.push(time.elapsed());
        }
    }
    let end = start + vec2(800., 0.);
    assert!(test.frame(vec![button(end, false)]).committed);
    assert_eq!(times.len(), 800);
    assert!(max_lag < 0.001);
    assert_eq!(gpu.pipeline.raster_mask_upload_count(), u64::from(refine));
    times.sort();
    println!(
        "{}: {}/800 updates, {} new dabs, max lag {max_lag:.4} px, median {:?}, p95 {:?}",
        gpu.pipeline.adapter_label(),
        times.len(),
        test.dabs().len() - 4096,
        times[times.len() / 2],
        times[times.len() * 95 / 100]
    );
}

#[test]
fn brush_paints_immediately_and_tracks_subpixel_motion_until_release() {
    let mut test = StrokeTest::new(0.12, vec![]);
    let start = pos2(427., 302.);
    let press = test.frame(vec![Event::PointerMoved(start), button(start, true)]);
    assert!(press.changed && !press.committed);
    assert_eq!(test.dabs().len(), 1);
    let initial = test.dabs()[0];
    assert_eq!(initial.pos, test.image().uv(start));
    assert_eq!(initial.flow, 0.85);
    for i in 1..=64 {
        let p = start + vec2(i as f32 * 0.25, 0.);
        let edit = test.frame(vec![Event::PointerMoved(p)]);
        assert!(edit.changed && !edit.committed);
        assert_eq!(test.dabs().len(), 2);
        assert_eq!(test.dabs()[0], initial);
        assert_eq!(test.dabs()[1].pos, test.image().uv(p));
    }
    let before = test.dabs().to_vec();
    let idle = test.frame(vec![Event::PointerMoved(start + vec2(16., 0.))]);
    assert!(!idle.changed && !idle.committed);
    assert_eq!(test.dabs(), before);
    let end = start + vec2(16.125, 0.25);
    let release = test.frame(vec![
        button(end, false),
        Event::PointerMoved(pos2(800., 500.)),
    ]);
    assert!(release.changed && release.committed);
    assert_eq!(test.dabs().last().unwrap().pos, test.image().uv(end));
    let idle = test.frame(vec![]);
    assert!(!idle.changed && !idle.committed);
}

#[test]
fn brush_follows_batched_bends_and_stops_at_the_button_up_position() {
    let mut test = StrokeTest::new(0.04, vec![]);
    let start = pos2(210., 220.);
    let bend = pos2(313., 220.);
    let turn = pos2(313., 333.);
    let end = pos2(253., 333.);
    test.frame(vec![Event::PointerMoved(start), button(start, true)]);
    let result = test.frame(vec![
        Event::PointerMoved(bend),
        Event::PointerMoved(turn),
        button(end, false),
        Event::PointerMoved(pos2(690., 400.)),
    ]);
    assert!(result.changed && result.committed);
    let image = test.image();
    for p in [start, bend, turn, end] {
        assert!(
            test.dabs().iter().any(|d| d.pos == image.uv(p)),
            "missed {p:?}"
        );
    }
    for d in test.dabs() {
        let p = image.point(d.pos);
        assert!(
            (p.y - start.y).abs() < 0.001
                || (p.x - bend.x).abs() < 0.001
                || (p.y - end.y).abs() < 0.001
        );
    }
    assert_eq!(test.dabs().last().unwrap().pos, image.uv(end));
}

#[test]
fn brush_density_and_flow_do_not_depend_on_mouse_polling_rate() {
    let mut test = StrokeTest::new(0.04, vec![]);
    let mut fast = StrokeTest::new(0.04, vec![]);
    let start = pos2(220., 420.);
    let end = start + vec2(800., 0.);
    for t in [&mut test, &mut fast] {
        t.frame(vec![Event::PointerMoved(start), button(start, true)]);
    }
    for i in 0..100 {
        let events = (1..=8)
            .map(|k| Event::PointerMoved(start + vec2((i * 8 + k) as f32, 0.)))
            .collect();
        assert!(test.frame(events).changed);
        let last = test.dabs().last().unwrap();
        assert_eq!(
            last.pos,
            test.image().uv(start + vec2(((i + 1) * 8) as f32, 0.))
        );
        if i > 0 {
            assert_eq!(last.flow, 0.85);
        }
    }
    assert!(test.frame(vec![button(end, false)]).committed);
    assert!(fast.frame(vec![button(end, false)]).committed);
    let expected = 1 + (800. / (0.32 * 0.04 * test.image().0.height())).ceil() as usize;
    assert_eq!(test.dabs().len(), expected);
    assert_eq!(fast.dabs().len(), expected);
    for (a, b) in test.dabs().iter().zip(fast.dabs()) {
        assert!((a.flow - b.flow).abs() < 0.0001, "{a:?} {b:?}");
        assert!(
            test.image()
                .point(a.pos)
                .distance(test.image().point(b.pos))
                < 0.001
        );
    }
}

#[test]
fn single_click_stamps_once_and_the_next_press_starts_a_new_stroke() {
    let mut test = StrokeTest::new(0.08, vec![]);
    let start = pos2(220., 350.);
    let end = pos2(810., 350.);
    let click = test.frame(vec![
        Event::PointerMoved(start),
        button(start, true),
        button(start, false),
    ]);
    assert!(click.changed && click.committed);
    assert_eq!(test.dabs().len(), 1);
    let dot = test.dabs()[0];
    assert_eq!(dot.pos, test.image().uv(start));
    assert_eq!(dot.flow, 0.85);
    let press = test.frame(vec![Event::PointerMoved(end), button(end, true)]);
    assert!(press.changed && !press.committed);
    let release = test.frame(vec![button(end, false)]);
    assert!(!release.changed && release.committed);
    assert_eq!(test.dabs().len(), 2);
    assert_eq!(test.dabs()[0], dot);
    assert_eq!(test.dabs()[1].pos, test.image().uv(end));
}

#[test]
fn brush_ignores_tool_pill_and_space_panning() {
    let mut test = StrokeTest::new(0.08, vec![]);
    check_panning(&mut test);
    let mut refine = StrokeTest::refine("subject", None, 16);
    check_panning(&mut refine);
}

fn check_panning(test: &mut StrokeTest) {
    let original = test.recipe.clone();
    let pill = pos2(620., 28.);
    test.frame(vec![Event::PointerMoved(pill), button(pill, true)]);
    let pos = pos2(620., 310.);
    test.frame(vec![Event::PointerMoved(pos)]);
    test.frame(vec![button(pos, false)]);
    assert_eq!(test.recipe, original);
    let space = Event::Key {
        key: egui::Key::Space,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    test.frame(vec![space, Event::PointerMoved(pos), button(pos, true)]);
    let end = pos2(770., 440.);
    test.frame(vec![Event::PointerMoved(end)]);
    test.frame(vec![button(end, false)]);
    assert!(!test.canvas.fit);
    assert_eq!(test.recipe, original);
}

#[test]
fn brush_spacing_boundaries_do_not_duplicate_dabs_or_jump_in_flow() {
    // At this zoom, the normal spacing for this radius is exactly ten points.
    let mut test = StrokeTest::new(0.0390625, vec![]);
    let start = pos2(220., 350.);
    test.frame(vec![Event::PointerMoved(start), button(start, true)]);
    for step in 1..=20 {
        let p = start + vec2(step as f32 * 10., 0.);
        for offset in [-0.01, 0., 0.01] {
            let at = p + vec2(offset, 0.);
            let edit = test.frame(vec![Event::PointerMoved(at)]);
            assert!(edit.changed);
            let dabs = test.dabs();
            let mass: f32 = dabs.iter().map(|d| d.flow).sum();
            assert!((mass - (1. + step as f32 + offset / 10.) * 0.85).abs() < 0.0001);
            assert_eq!(dabs.len(), step + 1 + usize::from(offset > 0.));
            assert_eq!(dabs.last().unwrap().pos, test.image().uv(at));
        }
    }
}

#[test]
fn brush_losing_focus_ends_the_stroke_without_a_bridge_on_return() {
    let mut test = StrokeTest::new(0.04, vec![]);
    check_lost_focus(&mut test);
    let mut refine = StrokeTest::refine("background", Some(SubjectEdges::default()), 16);
    check_lost_focus(&mut refine);
}

fn check_lost_focus(test: &mut StrokeTest) {
    let start = pos2(220., 350.);
    test.frame(vec![Event::PointerMoved(start), button(start, true)]);
    let stopped = test.frame(vec![Event::WindowFocused(false)]);
    assert!(stopped.committed);
    let far = pos2(820., 460.);
    let hover = test.frame(vec![
        Event::WindowFocused(true),
        Event::PointerMoved(far),
        button(far, false),
    ]);
    assert!(!hover.changed && !hover.committed);
    assert_eq!(test.dabs().len(), 1);
    assert_eq!(test.dabs()[0].pos, test.image().uv(start));
}

#[test]
fn matting_sample_toggles_the_clicked_point_and_never_paints_a_stroke() {
    let mut test = StrokeTest::refine("subject", None, 16);
    test.canvas.tool = Tool::MatteBackground {
        mask_idx: 0,
        radius: 0.045,
    };
    let pos = pos2(520., 361.);
    for placed in [true, false] {
        test.frame(vec![Event::PointerMoved(pos), button(pos, true)]);
        let edit = test.frame(vec![button(pos, false)]);
        assert!(edit.changed && edit.committed);
        let edges = test.recipe.masks[0].sub_masks[0].subject_edges().unwrap();
        assert_eq!(edges.settings.recovery, 0.);
        assert!(edges.settings.strokes.is_empty() && edges.matte.is_none());
        let samples = &edges.settings.background_samples;
        assert_eq!(samples.len(), usize::from(placed));
        if placed {
            assert_eq!(samples[0].point, test.image().uv(pos));
            assert_eq!(samples[0].radius, 0.045);
        }
    }

    let mut depth = StrokeTest::refine("depth", None, 16);
    depth.canvas.tool = test.canvas.tool;
    let original = depth.recipe.clone();
    depth.frame(vec![Event::PointerMoved(pos), button(pos, true)]);
    let edit = depth.frame(vec![button(pos, false)]);
    assert!(!edit.changed && !edit.committed);
    assert_eq!(depth.recipe, original);
}

#[test]
fn refine_edge_preserves_the_base_and_tracks_the_tip_until_release() {
    for edges in [None, Some(SubjectEdges::default())] {
        let recovery = edges.as_ref().map_or(0., |e| e.settings.recovery);
        let mut test = StrokeTest::refine("subject", edges, 16);
        let mut expected = test.recipe.clone();
        let start = pos2(280., 320.);
        let press = test.frame(vec![Event::PointerMoved(start), button(start, true)]);
        assert!(press.changed && !press.committed);
        assert_eq!(test.dabs().len(), 1);
        for i in 1..=144 {
            let point = start + vec2(i as f32 * 0.125, 0.);
            let edit = test.frame(vec![Event::PointerMoved(point)]);
            assert!(edit.changed && !edit.committed);
            let tip = test.dabs().last().unwrap();
            assert_eq!(tip.pos, test.image().uv(point));
            assert_eq!(tip.flow, 0.85);
        }
        let end = pos2(500., 432.);
        let release = test.frame(vec![button(end, false), Event::PointerMoved(start)]);
        assert!(release.changed && release.committed);
        assert_eq!(test.dabs().last().unwrap().pos, test.image().uv(end));
        assert!(!test.frame(vec![]).committed);
        let SubMask::Raster { subject_edges, .. } = &mut expected.masks[0].sub_masks[0] else {
            unreachable!()
        };
        *subject_edges = Some(Box::new(SubjectEdges {
            settings: SubjectSettings {
                recovery,
                strokes: test.dabs().to_vec(),
                ..Default::default()
            },
            ..Default::default()
        }));
        assert_eq!(test.recipe, expected);
    }
}

#[test]
fn refine_edge_never_edits_depth_or_a_regular_brush() {
    let mut test = StrokeTest::refine("depth", None, 16);
    test.recipe.masks[0].sub_masks.push(SubMask::Brush {
        dabs: Vec::new(),
        op: MaskCombineOp::Add,
        auto_mask: false,
    });
    let original = test.recipe.clone();
    for sub in 0..2 {
        assert!(
            super::brush::BrushStroke::begin(&mut test.recipe, test.canvas.tool, sub, [0.3, 0.4])
                .is_none()
        );
    }
    assert_eq!(test.recipe, original);
}
