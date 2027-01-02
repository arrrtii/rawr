use super::*;
use crate::app::{
    astro::{Preview, Review, panel::tests::report},
    tests::test_app,
};
use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, vec2};

#[test]
fn comet_marks_bracket_included_lights_even_when_reference_is_outside_range() {
    test_app("astro_comet_picks", |app, root| {
        let paths = (0..6).map(|i| root.join(format!("{i}.fits"))).collect();
        let mut s = Session::new(app, paths);
        s.recipe.roles[1] = Role::Dark;
        let cfg = &mut s.recipe.stack;
        cfg.mode = Mode::Deep;
        cfg.reference = 0;
        cfg.first = 1;
        cfg.enabled[5] = false;
        s.arm(Pick::First);
        assert_eq!(s.source, 0);
        s.mark_source(Pick::First, [0.2, 0.3]);
        assert!(s.track_from_marks().is_none());
        s.arm(Pick::Last);
        assert_eq!(s.source, 4);
        s.mark_source(Pick::Last, [f32::NAN, 0.4]);
        assert!(s.track_from_marks().is_none());
        s.mark_source(Pick::Last, [0.3, 0.4]);
        let track = s.track_from_marks().unwrap();
        assert_eq!(track.frames, [0, 4]);
        assert_eq!(track.points, [[0.2, 0.3], [0.3, 0.4]]);
        s.recipe.stack.comet = Some(track);
        s.comet_marks = [None; 2];
        s.sync_specialists(0);
        assert_eq!(s.track_from_marks(), Some(track));
        assert_eq!(s.source_for(Pick::Target), None);
        s.recipe.stack.enabled[5] = true;
        s.sync_specialists(0);
        assert!(!s.recipe.stack.tracking());
        assert_eq!(s.comet_marks, [Some((0, [0.2, 0.3])), None]);
        s.recipe.stack.last = 1;
        assert!(endpoints(&s.recipe).is_none());
        assert_eq!(s.source_for(Pick::Last), None);
    });
}

// Warm up layout before sending pointer input, including a separate release frame.
fn click(ctx: &Context, mut show: impl FnMut(&mut Ui) -> Pos2) {
    let mut pos = Pos2::ZERO;
    for pressed in [None, Some(true), Some(false)] {
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(320., 600.))),
            ..Default::default()
        };
        if let Some(pressed) = pressed {
            input.events.push(Event::PointerMoved(pos));
            input.events.push(Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            });
        }
        ctx.run_ui(input, |ui| {
            ui.set_width(280.);
            pos = show(ui);
        })
        .textures_delta
        .clear();
    }
}

#[test]
fn source_clicks_ignore_stale_previews_and_return_to_inspection_after_one_mark() {
    test_app("astro_source_clicks", |app, root| {
        let mut s = Session::new(app, vec![root.join("a.fits"), root.join("b.fits")]);
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.reference = 1;
        s.view = View::Source;
        s.source = 0;
        s.shown = Some(s.target());
        let ctx = Context::default();
        s.preview = Some(Preview {
            walking_angle: None,
            histogram: None,
            texture: ctx.load_texture(
                "light",
                egui::ColorImage::filled([8, 8], egui::Color32::BLACK),
                Default::default(),
            ),
            used: 1,
            rejected: 0,
            holes: 0,
            fits: vec![],
            weights: vec![],
            detail: None,
        });
        s.blink = true;
        s.detail = Some([0.3; 2]);
        s.sampling = true;
        s.arm(Pick::Target);
        assert_eq!(s.source, 1);
        assert!(!s.blink && !s.sampling && s.detail.is_none());
        let click_source = |s: &mut Session| {
            click(&ctx, |ui| {
                // A square source in a 280 × 200 canvas starts at x = 40.
                let pos = ui.next_widget_position() + vec2(90., 150.);
                s.canvas(ui, 200.);
                pos
            })
        };
        click_source(&mut s);
        assert_eq!(s.recipe.photometry.target, None);
        s.shown = Some(s.target());
        click_source(&mut s);
        assert_eq!(s.recipe.photometry.target, Some([0.25, 0.75]));
        assert!(s.pick.is_none() && s.detail.is_none());
        click_source(&mut s);
        assert_eq!(s.detail, Some([0.25, 0.75]));
        s.arm(Pick::Comparison);
        s.inspect_tab = true;
        s.sync_specialists(1);
        assert_eq!(s.pick, None);
        s.recipe.stack.reference = 0;
        s.sync_specialists(1);
        assert_eq!(s.recipe.photometry.target, None);
    });
}

#[test]
fn source_exports_use_included_lights_and_idle_worker_even_after_failed_result() {
    test_app("astro_source_exports", |app, root| {
        let mut s = Session::new(
            app,
            (0..4).map(|i| root.join(format!("{i}.fits"))).collect(),
        );
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.reference = 0;
        s.recipe.roles[1] = Role::Flat;
        s.review = Some(Review {
            reports: vec![
                Some(report(100, 100)),
                None,
                Some(report(100, 100)),
                Some(report(100, 100)),
            ],
            mono: vec![false; 4],
            tan: vec![true, false, true, false],
            warnings: vec![String::new(); 4],
        });
        let save = |s: &mut Session, kind: Output| {
            let ctx = Context::default();
            let mut action = Action::Idle;
            click(&ctx, |ui| {
                if kind == Output::Mosaic {
                    s.mosaic_controls(ui, &mut action);
                } else {
                    s.photometry_controls(ui, &mut action);
                }
                ui.min_rect().left_bottom() + vec2(5., -6.)
            });
            matches!(action, Action::Save(output) if output == kind)
        };
        assert!(!save(&mut s, Output::Mosaic));
        s.recipe.stack.enabled[3] = false;
        s.failed = Some(s.target());
        assert!(save(&mut s, Output::Mosaic));
        s.running = Some(s.target());
        assert!(!save(&mut s, Output::Mosaic));
        s.running = None;
        s.view = View::Source;
        s.recipe.photometry.target = Some([0.2; 2]);
        assert!(!save(&mut s, Output::Photometry));
        s.recipe.photometry.comparison = Some([0.21; 2]);
        assert!(!save(&mut s, Output::Photometry));
        s.recipe.photometry.comparison = Some([0.7; 2]);
        assert!(save(&mut s, Output::Photometry));
        s.solving = true;
        assert!(!save(&mut s, Output::Photometry));
        s.solving = false;
        s.saving = Some(Output::Setup);
        assert!(!save(&mut s, Output::Mosaic));
    });
}
