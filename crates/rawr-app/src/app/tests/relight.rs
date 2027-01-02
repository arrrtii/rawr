use super::{RawrApp, test_app};
use crate::develop_panel::{ActiveCanvasTool, DevelopTab, RelightAction};
use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};
use rawr_ai::{AiMaskTarget, GeneratedMask};
use rawr_catalog::load_sidecar;
use rawr_core::{LightStyle, VirtualLight};
use rawr_decode::generate_synthetic_bayer_raw;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn frame(ctx: &Context, app: &mut RawrApp, events: Vec<Event>) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1920., 1280.))),
        events,
        ..Default::default()
    };
    ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn first_light(app: &RawrApp) -> VirtualLight {
    app.recipe.relight.as_ref().unwrap().lights[0]
}

fn click_control(ctx: &Context, app: &mut RawrApp, label: &str) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1920., 1280.))),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| app.frame(ui));
    output.textures_delta.clear();
    let pos = output
        .shapes
        .iter()
        .find_map(|s| {
            let egui::Shape::Text(t) = &s.shape else {
                return None;
            };
            let text_rect = t.galley.rect.translate(t.pos.to_vec2());
            (t.galley.text() == label
                && s.clip_rect.contains(text_rect.center())
                && text_rect.center().x > 1450.)
                .then_some(text_rect.center())
        })
        .unwrap_or_else(|| panic!("missing visible control {label}"));
    frame(ctx, app, vec![Event::PointerMoved(pos), button(pos, true)]);
    frame(ctx, app, vec![button(pos, false)]);
}

#[test]
fn relight_inspector_adds_selects_and_removes_independent_emitters() {
    test_app("relight_inspector", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        app.develop_state.active_tab = DevelopTab::Edit;
        app.develop_state.solo_mode = true;
        app.develop_state.active_solo_section = "RELIGHT";
        app.apply_lens_blur_depth(GeneratedMask {
            target: AiMaskTarget::Depth,
            width: 2,
            height: 1,
            alpha_r8: vec![30, 200],
            engine_label: "Test".to_owned(),
            elapsed_ms: 1.,
        });
        frame(&ctx, app, vec![]);
        click_control(&ctx, app, "Window");
        assert_eq!(first_light(app).style, LightStyle::Window);
        assert!(
            app.recipe
                .relight
                .as_ref()
                .unwrap()
                .depth
                .shares_storage(&app.lens_blur_depth.as_ref().unwrap().1)
        );
        click_control(&ctx, app, "Add light");
        assert_eq!(app.canvas.tool, ActiveCanvasTool::Relight(1));
        click_control(&ctx, app, "Rim");
        let lights = &app.recipe.relight.as_ref().unwrap().lights;
        assert_eq!(lights[0].style, LightStyle::Window);
        assert_eq!(lights[1].style, LightStyle::Rim);
        assert_ne!(lights[0].position, lights[1].position);
        click_control(&ctx, app, "Remove");
        assert_eq!(app.canvas.tool, ActiveCanvasTool::Relight(0));
        click_control(&ctx, app, "Remove");
        assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);
        assert!(app.recipe.relight.is_none());
        assert!(app.pending_ai.is_none());
    });
}

#[test]
fn relight_uses_existing_depth_and_commits_one_step_per_drag() {
    test_app("relight_drag", |app, folder| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        let photo = folder.join("studio.jpg");
        std::fs::write(&photo, []).unwrap();
        app.selected = Some(photo.clone());
        app.apply_generated_ai_mask(
            GeneratedMask {
                target: AiMaskTarget::Depth,
                width: 2,
                height: 2,
                alpha_r8: vec![30, 200, 150, 128],
                engine_label: "Test".to_owned(),
                elapsed_ms: 1.,
            },
            None,
        );
        app.develop_state.active_tab = DevelopTab::Edit;
        app.start_relight(RelightAction::Start(LightStyle::Softbox), &ctx);
        assert!(app.pending_ai.is_none());
        assert_eq!(app.canvas.tool, ActiveCanvasTool::Relight(0));
        let original = app.recipe.clone();
        let depth = &original.relight.as_ref().unwrap().depth;
        assert_eq!(depth.pixels(), [30, 200, 150, 128]);
        let count = app.history_labels.len();
        frame(&ctx, app, vec![]);
        let start = pos2(550., 410.);
        frame(
            &ctx,
            app,
            vec![Event::PointerMoved(start), button(start, true)],
        );
        let mut last = first_light(app).position;
        for i in 1..=12 {
            let pos = start + vec2(i as f32 * 0.125, 0.);
            frame(&ctx, app, vec![Event::PointerMoved(pos)]);
            let current = first_light(app).position;
            assert!(current[0] > last[0]);
            assert!(
                app.recipe
                    .relight
                    .as_ref()
                    .unwrap()
                    .depth
                    .shares_storage(depth)
            );
            last = current;
        }
        assert_eq!(app.history_labels.len(), count);
        assert_eq!(app.sidecar.active_recipe(), &original);
        let end = pos2(905., 560.);
        frame(
            &ctx,
            app,
            vec![
                Event::PointerMoved(end),
                button(end, false),
                Event::PointerMoved(start),
            ],
        );
        assert_eq!(app.history_labels.len(), count + 1);
        let moved = app.recipe.clone();
        let light = first_light(app);
        assert!(light.position[0] > last[0]);
        let handle = end + egui::Vec2::angled(light.direction_deg.to_radians()) * 48.;
        let aim = end - vec2(0., 40.);
        frame(
            &ctx,
            app,
            vec![Event::PointerMoved(handle), button(handle, true)],
        );
        frame(
            &ctx,
            app,
            vec![Event::PointerMoved(aim), button(aim, false)],
        );
        assert!((first_light(app).direction_deg + 90.).abs() < 0.01);
        assert_eq!(first_light(app).position, light.position);
        assert_eq!(app.history_labels.len(), count + 2);
        assert!(app.pending_ai.is_none());
        app.persist_sidecar_if_dirty().unwrap();
        let edited = app.recipe.clone();
        assert_eq!(load_sidecar(&photo).active_recipe(), &edited);
        app.undo_redo(false);
        assert_eq!(app.recipe, moved);
        app.undo_redo(false);
        assert_eq!(app.recipe, original);
        app.undo_redo(true);
        assert_eq!(app.recipe, moved);
    });
}

#[test]
fn relight_generates_once_and_discards_stale_depth_after_geometry_change() {
    test_app("relight_async", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(128, 128)));
        for stale in [true, false] {
            app.start_relight(RelightAction::Start(LightStyle::Window), &ctx);
            assert!(app.pending_ai.is_some());
            if stale {
                app.recipe.geometry.flip_h = true;
            }
            let deadline = Instant::now() + Duration::from_secs(60);
            while app.pending_ai.is_some() && Instant::now() < deadline {
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(app.pending_ai.is_none());
            assert_eq!(app.recipe.relight.is_none(), stale);
        }
        assert_eq!(first_light(app), VirtualLight::preset(LightStyle::Window));
    });
}
