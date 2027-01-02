use super::slider::parse_slider_input;
use super::*;
use egui::{Context, Event, Modifiers, PointerButton, RawInput};
use rawr_gpu::GpuHistogram;

fn widget_shapes(paint: impl FnMut(&mut Ui)) -> Vec<egui::epaint::ClippedShape> {
    let ctx = Context::default();
    theme::apply_darkroom_theme(&ctx);
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(256.0, 96.0))),
            ..Default::default()
        },
        paint,
    );
    output.textures_delta.clear();
    output.shapes
}

fn slider_shapes(mut value: f32, style: TrackStyle) -> Vec<egui::epaint::ClippedShape> {
    widget_shapes(|ui| {
        darkroom_slider(
            ui,
            "Exposure",
            &mut value,
            -5.0..=5.0,
            1.25,
            2,
            " EV",
            style,
        );
    })
}

#[test]
fn neutral_slider_fill_runs_from_the_actual_default_to_the_needle() {
    // On the 128-point track, the nonzero default of 1.25 maps to x = 156.
    for (value, x) in [(-2.5, 108.0_f32), (1.25, 156.0), (5.0, 204.0)] {
        let shapes = slider_shapes(value, TrackStyle::Neutral);
        let fill = shapes.iter().find_map(|s| match &s.shape {
            Shape::Rect(r) if r.fill == Color32::from_rgba_unmultiplied(224, 138, 60, 120) => {
                Some(r.rect.intersect(s.clip_rect))
            }
            _ => None,
        });
        if value == 1.25 {
            assert!(fill.is_none());
        } else {
            let bar = fill.unwrap();
            assert_eq!((bar.left(), bar.right()), (x.min(156.0), x.max(156.0)));
        }
        assert!(shapes.iter().any(|s| matches!(&s.shape, Shape::Rect(r)
            if r.rect.center() == Pos2::new(x, 10.0) && r.rect.size() == Vec2::new(3.0, 11.0))));
        assert!(shapes.iter().any(|s| matches!(&s.shape, Shape::Text(t)
            if t.galley.text() == "Exposure" && t.pos.x == 2.0)));
        let text = if value == 1.25 {
            theme::TEXT_MUTED
        } else {
            theme::ACCENT_COPPER_TEXT
        };
        assert!(shapes.iter().any(|s| matches!(&s.shape, Shape::Text(t)
            if t.pos.x > 212.0 && t.fallback_color == text)));
    }
}

#[test]
fn slider_gradient_stays_inside_the_rounded_trough() {
    let shapes = slider_shapes(0.0, TrackStyle::Gradient(Color32::BLUE, Color32::RED));
    let track = Rect::from_center_size(Pos2::new(140.0, 10.0), Vec2::new(128.0, 7.0));
    let bounds = egui::epaint::RoundedRect::new(track, 4.0);
    let mesh = shapes
        .iter()
        .find_map(|s| match &s.shape {
            Shape::Mesh(mesh) => Some(mesh),
            _ => None,
        })
        .unwrap();
    assert!(mesh.is_valid());
    assert!(
        mesh.vertices
            .iter()
            .all(|v| bounds.clamp_pos(v.pos) == v.pos)
    );
    assert!(
        mesh.vertices
            .iter()
            .any(|v| v.pos.x < track.left() + 1.0 && v.color.b() > v.color.r())
    );
    assert!(
        mesh.vertices
            .iter()
            .any(|v| v.pos.x > track.right() - 1.0 && v.color.r() > v.color.b())
    );
}

#[test]
fn clipping_leds_distinguish_clipped_pixels_from_the_overlay_toggle() {
    for (mut overlay, clipped_pct) in [(false, 0.2), (true, 0.2), (true, 0.1)] {
        let hist = GpuHistogram {
            shadow_clip_pct: clipped_pct,
            highlight_clip_pct: clipped_pct,
            ..Default::default()
        };
        let mut rect = Rect::NOTHING;
        let shapes = widget_shapes(|ui| {
            rect = histogram_widget(ui, &hist, &mut overlay, 96.0).rect;
        });
        for (center, color) in [
            (
                rect.left_top() + Vec2::splat(10.0),
                Color32::from_rgb(56, 189, 248),
            ),
            (
                rect.right_top() + Vec2::new(-10.0, 10.0),
                Color32::from_rgb(248, 113, 113),
            ),
        ] {
            let hit_area = Rect::from_center_size(center, Vec2::splat(20.0));
            let mut circles = shapes.iter().filter_map(|s| match &s.shape {
                Shape::Circle(c) if c.center == center => Some(c),
                _ => None,
            });
            assert!(
                circles
                    .clone()
                    .all(|c| hit_area.contains_rect(c.visual_bounding_rect()))
            );
            assert_eq!(circles.clone().any(|c| c.fill == color), clipped_pct > 0.1);
            assert_eq!(circles.any(|c| !c.stroke.is_empty()), overlay);
        }
    }
}

fn slider_frame(ctx: &Context, value: &mut f32, x: f32, pressed: Option<bool>) -> SliderResult {
    let pos = Pos2::new(x, 10.0);
    let mut input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(256.0, 60.0))),
        events: vec![Event::PointerMoved(pos)],
        ..Default::default()
    };
    if let Some(pressed) = pressed {
        input.events.push(Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
    }
    let mut result = SliderResult::default();
    ctx.run_ui(input, |ui| {
        result = darkroom_slider(
            ui,
            "Exposure",
            value,
            -5.0..=5.0,
            0.0,
            2,
            " EV",
            TrackStyle::Neutral,
        );
        assert_eq!(ui.min_rect().height(), 20.0);
    })
    .textures_delta
    .clear();
    result
}

#[test]
fn slider_snaps_during_drag_and_commits_on_release() {
    let ctx = Context::default();
    let mut value = -4.0;
    slider_frame(&ctx, &mut value, 89.0, None);
    slider_frame(&ctx, &mut value, 89.0, Some(true));
    // The 128-point track is centered at x = 140. One point away should snap.
    let drag = slider_frame(&ctx, &mut value, 141.0, None);
    assert!(drag.changed && !drag.committed);
    assert_eq!(value, 0.0);
    let release = slider_frame(&ctx, &mut value, 141.0, Some(false));
    assert!(!release.changed && release.committed);
}

#[test]
fn slider_double_click_resets_label_and_track() {
    for x in [45.0, 170.0] {
        let ctx = Context::default();
        let mut value = 1.0;
        slider_frame(&ctx, &mut value, x, None);
        slider_frame(&ctx, &mut value, x, Some(true));
        let click = slider_frame(&ctx, &mut value, x, Some(false));
        assert_eq!(click.changed, x == 170.0);
        assert_eq!(click.committed, click.changed);
        slider_frame(&ctx, &mut value, x, Some(true));
        let reset = slider_frame(&ctx, &mut value, x, Some(false));
        assert!(reset.changed && reset.committed);
        assert_eq!(value, 0.0);
    }
}

#[test]
fn slider_value_click_allows_manual_keyboard_entry() {
    assert_eq!(parse_slider_input(" -1.25 EV ", " EV"), Some(-1.25));
    assert_eq!(parse_slider_input("+2,50", ""), Some(2.5));
    assert_eq!(parse_slider_input("abc", ""), None);

    let ctx = Context::default();
    let mut value = 1.0;
    // Click the right-hand value readout (x = 230.0) to open inline TextEdit.
    slider_frame(&ctx, &mut value, 230.0, None);
    slider_frame(&ctx, &mut value, 230.0, Some(true));
    let open = slider_frame(&ctx, &mut value, 230.0, Some(false));
    assert!(!open.changed);

    // Type "-1.75" and press Enter on the next frame.
    let mut result = SliderResult::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(256.0, 60.0))),
        events: vec![
            Event::Text("-1.75".to_owned()),
            Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
        ],
        ..Default::default()
    };
    ctx.run_ui(input, |ui| {
        result = darkroom_slider(
            ui,
            "Exposure",
            &mut value,
            -5.0..=5.0,
            0.0,
            2,
            " EV",
            TrackStyle::Neutral,
        );
    })
    .textures_delta
    .clear();

    assert!(result.changed && result.committed);
    assert!((value - (-1.75)).abs() < 1e-4);
}

#[test]
fn label_drag_scrubs_relative_to_the_initial_value() {
    let ctx = Context::default();
    let mut value = 1.;
    slider_frame(&ctx, &mut value, 14., None);
    slider_frame(&ctx, &mut value, 14., Some(true));
    let drag = slider_frame(&ctx, &mut value, 34., None);
    assert!(drag.changed && !drag.committed && value > 1.);
    assert!(slider_frame(&ctx, &mut value, 34., Some(false)).committed);
}
