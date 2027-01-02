use super::*;
use crate::app::{astro::Review, tests::test_app};
use egui::{
    Context, Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, Vec2, vec2,
};
use rawr_merge::astro::stars::Report;
use std::sync::Arc;

pub(super) fn report(width: u32, height: u32) -> Arc<Report> {
    Arc::new(Report {
        width,
        height,
        stars: Vec::new(),
        fwhm: 2.,
        elongation: 1.,
        background: 0.,
        noise: 0.,
        quality: 1.,
        streaks: Vec::new(),
    })
}

#[test]
fn narrow_setup_keeps_shared_calibration_and_unavailable_maps_return_to_result() {
    test_app("astro_panel_modes", |app, root| {
        let ctx = Context::default();
        let mut session = Session::new(
            app,
            vec![root.join("sky.fits"), root.join("flat-dark.fits")],
        );
        session.recipe.roles[1] = Role::FlatDark;
        session.recipe.groups[1] = 0;
        ctx.run_ui(Default::default(), |ui| {
            ui.set_width(300.);
            session.setup(ui, &mut Action::Idle);
        })
        .textures_delta
        .clear();
        assert_eq!(session.recipe.groups, [1, 0]);

        for (width, mode, robust, view) in [
            (300., Mode::Deep, false, View::High),
            (720., Mode::Landscape, false, View::Low),
            (1024., Mode::Trails, true, View::Coverage),
        ] {
            session.recipe.stack.mode = mode;
            session.recipe.stack.robust = robust;
            session.view = view;
            session.blink = true;
            session.sampling = true;
            ctx.run_ui(Default::default(), |ui| {
                ui.set_width(width);
                session.workspace(ui, &mut Action::Idle);
            })
            .textures_delta
            .clear();
            assert_eq!(session.view, View::Result);
            assert!(!session.blink && !session.sampling);
        }
    });
}

fn render(ctx: &Context, s: &mut Session, size: Vec2, events: Vec<Event>) -> (Action, FullOutput) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        events,
        ..Default::default()
    };
    let mut action = Action::Idle;
    let mut output = ctx.run_ui(input, |ui| {
        action = s.panel(ui);
    });
    output.textures_delta.clear();
    (action, output)
}

fn visible(output: &FullOutput, label: &str) -> (Pos2, Rect) {
    output
        .shapes
        .iter()
        .find_map(|s| {
            let Shape::Text(t) = &s.shape else {
                return None;
            };
            let center = t.galley.rect.center() + t.pos.to_vec2();
            (t.galley.text() == tr(label) && s.clip_rect.contains(center))
                .then_some((center, s.clip_rect))
        })
        .unwrap_or_else(|| panic!("missing visible control {label}"))
}

fn click(ctx: &Context, s: &mut Session, size: Vec2, label: &str) -> Action {
    let (_, output) = render(ctx, s, size, vec![]);
    let (pos, _) = visible(&output, label);
    let button = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    render(ctx, s, size, vec![Event::PointerMoved(pos), button(true)]);
    render(ctx, s, size, vec![button(false)]).0
}

#[test]
fn setup_routes_file_actions_and_requires_a_light_without_discarding_inputs() {
    test_app("astro_file_actions", |app, root| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut s = Session::new(app, vec![]);
        let size = vec2(1280., 720.);
        assert!(matches!(
            click(&ctx, &mut s, size, "Add from Library"),
            Action::FromLibrary
        ));
        assert!(matches!(
            click(&ctx, &mut s, size, "Add lights…"),
            Action::Add(Role::Light)
        ));
        s.add(vec![root.join("flat.fits")], Role::Flat);
        assert!(matches!(
            click(&ctx, &mut s, size, "Inspect frames"),
            Action::Idle
        ));
        s.add(vec![root.join("light.fits")], Role::Light);
        assert_eq!(s.recipe.stack.reference, 1);
        assert!(matches!(
            click(&ctx, &mut s, size, "Inspect frames"),
            Action::Inspect
        ));
        let paths = s.paths.clone();
        assert!(matches!(
            click(&ctx, &mut s, size, "Clear list"),
            Action::Clear
        ));
        assert_eq!(s.paths, paths);
    });
}

#[test]
fn review_uses_full_desktop_and_keeps_tools_reachable_after_resizing() {
    test_app("astro_responsive_page", |app, root| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut s = Session::new(app, vec![root.join("first.fits"), root.join("last.fits")]);
        s.review = Some(Review {
            reports: vec![Some(report(640, 480)); 2],
            mono: vec![false; 2],
            tan: vec![false; 2],
            warnings: vec![String::new(); 2],
        });
        let desktop = vec2(2560., 1440.);
        let tablet = vec2(920., 640.);
        let phone = vec2(360., 540.);
        for size in [desktop, tablet, phone, desktop] {
            render(&ctx, &mut s, size, vec![]);
            let (_, output) = render(&ctx, &mut s, size, vec![]);
            let (_, canvas) = visible(&output, "Preparing preview…");
            if size == desktop {
                assert!(
                    canvas.width() > 1600. && canvas.height() > 1120.,
                    "{canvas:?}"
                );
                assert!(visible(&output, "Blink").0.x < canvas.left());
                assert!(visible(&output, "Stacking").0.x > canvas.right());
            } else {
                assert!(
                    canvas.width() > 300. && canvas.height() > 160.,
                    "{canvas:?}"
                );
                click(&ctx, &mut s, size, "Frames");
                assert!(s.inspect_tab);
                let (_, output) = render(&ctx, &mut s, size, vec![]);
                visible(&output, "Blink");
                click(&ctx, &mut s, size, "Adjust");
                assert!(!s.inspect_tab);
                let (_, output) = render(&ctx, &mut s, size, vec![]);
                visible(&output, "Stacking");
                if size == phone {
                    click(&ctx, &mut s, size, "Canvas");
                } else {
                    visible(&output, "Preparing preview…");
                }
            }
        }
        s.solving = true;
        assert!(matches!(
            click(&ctx, &mut s, desktop, "Cancel solve"),
            Action::CancelSolve
        ));
        s.solving = false;
        s.saving = Some(Output::Setup);
        assert!(matches!(click(&ctx, &mut s, desktop, "Stop"), Action::Stop));
    });
}
