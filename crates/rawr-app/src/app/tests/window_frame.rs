use super::{RawrApp, test_app};
use crate::theme;
use egui::{
    Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, ResizeDirection,
    ViewportCommand, ViewportEvent, ViewportId, pos2, vec2,
};

fn frame(
    app: &mut RawrApp,
    ctx: &Context,
    events: Vec<Event>,
    maximized: bool,
    closing: bool,
) -> Vec<ViewportCommand> {
    let mut input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
        events,
        ..Default::default()
    };
    let viewport = input.viewports.get_mut(&ViewportId::ROOT).unwrap();
    viewport.maximized = Some(maximized);
    if closing {
        viewport.events.push(ViewportEvent::Close);
    }
    let mut output = ctx.run_ui(input, |ui| app.frame(ui));
    output.textures_delta.clear();
    output
        .viewport_output
        .remove(&ViewportId::ROOT)
        .unwrap()
        .commands
}

fn button(pos: Pos2, pressed: bool) -> Vec<Event> {
    vec![
        Event::PointerMoved(pos),
        Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        },
    ]
}

fn click(app: &mut RawrApp, ctx: &Context, pos: Pos2, maximized: bool) -> Vec<ViewportCommand> {
    frame(app, ctx, button(pos, true), maximized, false);
    frame(app, ctx, button(pos, false), maximized, false)
}

#[test]
fn caption_buttons_use_native_commands_and_preserve_failed_edits() {
    use ViewportCommand::*;
    test_app("caption", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        for _ in 0..2 {
            frame(app, &ctx, vec![], false, false);
        }
        let minimize = pos2(1175., 18.);
        let maximize = pos2(1217., 18.);
        let close = pos2(1259., 18.);
        assert!(click(app, &ctx, minimize, false).contains(&Minimized(true)));
        assert!(click(app, &ctx, maximize, false).contains(&Maximized(true)));
        assert!(click(app, &ctx, maximize, true).contains(&Maximized(false)));
        app.selected = Some(folder.join("unsaved.raw"));
        app.sidecar_load_error = Some("damaged sidecar".into());
        app.recipe.exposure = 1.25;
        assert!(click(app, &ctx, close, false).contains(&Close));
        assert!(frame(app, &ctx, vec![], false, true).contains(&CancelClose));
        assert!(app.has_unsaved_sidecar_edits());
        assert!(app.error.is_some());
        assert_eq!(app.recipe.exposure, 1.25);
    });
}

#[test]
fn caption_handles_drag_double_click_and_hidden_header() {
    use ViewportCommand::*;
    test_app("drag_header", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        frame(app, &ctx, vec![], false, false);
        let gap = pos2(940., 18.);
        click(app, &ctx, gap, false);
        assert!(click(app, &ctx, gap, false).contains(&Maximized(true)));
        frame(app, &ctx, button(gap, true), false, false);
        let moved = gap + vec2(18., 0.);
        assert!(
            frame(app, &ctx, vec![Event::PointerMoved(moved)], false, false).contains(&StartDrag)
        );
        frame(app, &ctx, button(moved, false), false, false);
        app.show_top_bar = false;
        frame(
            app,
            &ctx,
            vec![Event::PointerMoved(pos2(500., 55.))],
            false,
            false,
        );
        frame(
            app,
            &ctx,
            vec![Event::PointerMoved(pos2(1217., 1.))],
            false,
            false,
        );
        frame(
            app,
            &ctx,
            vec![Event::PointerMoved(pos2(1217., 18.))],
            false,
            false,
        );
        assert!(click(app, &ctx, pos2(1217., 18.), false).contains(&Maximized(true)));
        assert!(!app.show_top_bar);
    });
}

#[test]
fn resize_edges_and_corners_only_capture_presses_when_restored() {
    use ResizeDirection::*;
    use ViewportCommand::*;
    test_app("resize_window", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        for _ in 0..2 {
            frame(app, &ctx, vec![], false, false);
        }
        for (pos, dir) in [
            (pos2(1., 410.), West),
            (pos2(1279., 410.), East),
            (pos2(500., 1.), North),
            (pos2(500., 799.), South),
            (pos2(1., 1.), NorthWest),
            (pos2(1279., 1.), NorthEast),
            (pos2(1., 799.), SouthWest),
            (pos2(1279., 799.), SouthEast),
        ] {
            let commands = frame(app, &ctx, button(pos, true), false, false);
            assert!(commands.contains(&BeginResize(dir)), "{dir:?} {commands:?}");
            assert!(!frame(app, &ctx, button(pos, false), false, false).contains(&Close));
        }
        frame(app, &ctx, vec![], true, false);
        let commands = frame(app, &ctx, button(pos2(1., 410.), true), true, false);
        assert!(!commands.contains(&BeginResize(West)));
    });
}
