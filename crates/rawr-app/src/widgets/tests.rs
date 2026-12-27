use super::slider::parse_slider_input;
use super::*;
use egui::{Context, Event, Modifiers, PointerButton, RawInput};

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
