use super::*;
use crate::{library_view::WorkspaceMode, theme};
use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect, Shape, vec2};

impl RawrApp {
    // Use generated FITS lights only, with no user catalog or photo dependencies.
    pub(in crate::app) fn capture_astro_page(
        &mut self,
        ctx: &Context,
        dir: &Path,
        mut render: impl FnMut(&mut RawrApp, &str, usize),
    ) {
        let paths = lights(dir);
        self.selected = Some(paths[0].clone());
        self.selected_paths = paths.into_iter().collect();
        self.open_astro(ctx);
        render(self, "astro-files.png", 4);
        inspect(self, ctx);
        render(self, "astro-edit.png", 5);
        self.astro.session.as_mut().unwrap().view = View::Mask(1);
        wait(self.astro.session.as_mut().unwrap(), ctx);
        render(self, "astro-nebula.png", 5);
    }
}

fn inspect(app: &mut RawrApp, ctx: &Context) {
    let mut s = app.astro.session.take().unwrap();
    s.recipe.stack.mode = Mode::Deep;
    s.recipe.stack.align = false;
    s.start(app, ctx, None);
    wait(&mut s, ctx);
    assert!(s.current(), "{:?}", s.error);
    app.astro.session = Some(s);
}

fn frame(app: &mut RawrApp, ctx: &Context, events: Vec<Event>) -> egui::FullOutput {
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1848., 672.))),
            events,
            ..Default::default()
        },
        |ui| app.frame(ui),
    );
    output.textures_delta.clear();
    output
}

fn key(app: &mut RawrApp, ctx: &Context, key: Key, cmd: bool) {
    let modifiers = Modifiers {
        command: cmd,
        ..Default::default()
    };
    frame(
        app,
        ctx,
        [true, false]
            .into_iter()
            .map(|pressed| Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            })
            .collect(),
    );
}

#[test]
fn full_page_keeps_nebula_preview_visible_and_session_independent_of_library() {
    test_app("astro_workspace", |app, root| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let inputs = lights(root);
        app.selected = Some(inputs[0].clone());
        app.selected_paths = inputs.iter().cloned().collect();
        app.open_astro(&ctx);
        assert!(WorkspaceMode::PRIMARY.contains(&app.mode));
        assert_eq!(app.mode, WorkspaceMode::Astro);
        assert!(!app.any_modal_open());
        frame(app, &ctx, vec![]);
        inspect(app, &ctx);
        let s = app.astro.session.as_mut().unwrap();
        s.view = View::Mask(1);
        s.recipe.settings.nebula_ev = 0.6;
        wait(s, &ctx);
        let texture = s.preview.as_ref().unwrap().texture.id();
        for _ in 0..3 {
            frame(app, &ctx, vec![]);
        }
        let out = frame(app, &ctx, vec![]);
        let image = out
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Mesh(m) if m.texture_id == texture => {
                    Some(s.clip_rect.intersect(m.calc_bounds()))
                }
                _ => None,
            })
            .expect("visible Astro image");
        assert!(image.height() > 350. && image.width() > 510., "{image:?}");
        for (label, left) in [("Blink", true), ("Stacking", false)] {
            assert!(
                out.shapes.iter().any(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == tr(label) => {
                        let p = t.galley.rect.center() + t.pos.to_vec2();
                        s.clip_rect.contains(p)
                            && if left {
                                p.x < image.left()
                            } else {
                                p.x > image.right()
                            }
                    }
                    _ => false,
                }),
                "{label}"
            );
        }
        key(app, &ctx, Key::G, false);
        assert_eq!(app.mode, WorkspaceMode::Library);
        app.selected_paths.clear();
        app.set_active_photo_with_selection(None, Default::default(), &ctx);
        app.bump_scope_session();
        app.set_mode(WorkspaceMode::Astro, &ctx);
        let s = app.astro.session.as_ref().unwrap();
        assert_eq!(s.paths, inputs);
        assert_eq!(s.recipe.settings.nebula_ev, 0.6);
        assert_eq!(s.preview.as_ref().unwrap().texture.id(), texture);
        assert!(s.current());
        assert!(!app.has_conflicting_photo_jobs());
        key(app, &ctx, Key::ArrowRight, false);
        assert_eq!(app.astro.session.as_ref().unwrap().source, 1);
        assert!(app.selected.is_none());
        key(app, &ctx, Key::E, true);
        assert!(app.astro.dialog_open());
        assert!(!app.export.open);
        key(app, &ctx, Key::Escape, false);
        assert!(!app.any_modal_open());
    });
}

fn locate(output: &egui::FullOutput, title: &str) -> Option<Pos2> {
    // The export chooser and the toolbar can display the same action.
    // Click the topmost label, as a user would.
    output.shapes.iter().rev().find_map(|s| {
        let Shape::Text(t) = &s.shape else {
            return None;
        };
        let p = t.galley.rect.center() + t.pos.to_vec2();
        (t.galley.text() == tr(title) && s.clip_rect.contains(p)).then_some(p)
    })
}

fn click(app: &mut RawrApp, ctx: &Context, title: &str) {
    frame(app, ctx, vec![]);
    let pos = locate(&frame(app, ctx, vec![]), title).unwrap_or_else(|| panic!("Missing {title}"));
    for pressed in [true, false] {
        frame(
            app,
            ctx,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
    }
}

#[test]
fn astro_tab_exposes_specialist_tools_and_exports_only_the_current_sequence() {
    test_app("astro_actions", |app, root| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let inputs = lights(root);
        app.selected = Some(inputs[0].clone());
        app.selected_paths = inputs.iter().cloned().collect();
        click(app, &ctx, "Astro");
        assert_eq!(app.mode, WorkspaceMode::Astro);
        click(app, &ctx, "Deep Sky");
        click(app, &ctx, "Inspect frames");
        let s = app.astro.session.as_mut().unwrap();
        assert!(s.job.is_some());
        wait(s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        click(app, &ctx, "Tools");
        let output = frame(app, &ctx, vec![]);
        for title in [
            "Plate solving",
            "Comet tracking",
            "Aperture photometry",
            "WCS mosaic",
        ] {
            assert!(locate(&output, title).is_some(), "missing {title}");
        }
        click(app, &ctx, "Edit");
        let output = frame(app, &ctx, vec![]);
        for title in [
            "Sky",
            "Detail restoration",
            "Separation",
            "Save star layers",
        ] {
            assert!(locate(&output, title).is_some(), "missing {title}");
        }
        assert!(app.astro.confirm_exit());
        app.astro.dismiss();
        key(app, &ctx, Key::S, true);
        let s = app.astro.session.as_mut().unwrap();
        assert_eq!(s.saving, Some(Output::Setup));
        let path = wait(s, &ctx).unwrap().path;
        assert!(path.is_file() && !s.dirty());
        assert!(!app.astro.confirm_exit());
        key(app, &ctx, Key::E, true);
        assert!(app.astro.dialog_open());
        click(app, &ctx, "Save linear master");
        assert!(!app.astro.dialog_open());
        let s = app.astro.session.as_mut().unwrap();
        assert_eq!(s.saving, Some(Output::Master));
        let master = wait(s, &ctx).unwrap().path;
        assert!(master.ends_with("sky0_Master_Astro.fits"));
        assert!(!app.export.open);
    });
}

#[test]
fn moved_frames_invalidate_old_scan_but_retain_recipe_and_failures_stay_dirty() {
    test_app("astro_relocation", |app, root| {
        let ctx = Context::default();
        let inputs = lights(root);
        app.selected_paths = inputs.iter().cloned().collect();
        app.open_astro(&ctx);
        inspect(app, &ctx);
        let s = app.astro.session.as_mut().unwrap();
        let cancel = s.job.as_ref().unwrap().flag();
        s.recipe.settings.nebula_ev = 0.75;
        let new = root.join("renamed.fits");
        fs::rename(&inputs[0], &new).unwrap();
        app.remap_relocated_paths(
            vec![(inputs[0].clone(), new.clone())],
            None,
            &Default::default(),
            &ctx,
        );
        let s = app.astro.session.as_ref().unwrap();
        assert_eq!(s.paths[0], new);
        assert_eq!(s.names[0], "renamed.fits");
        assert!(s.review.is_none() && s.preview.is_none() && cancel.load(Ordering::Acquire));
        assert_eq!(s.recipe.settings.nebula_ev, 0.75);
        inspect(app, &ctx);
        let s = app.astro.session.as_mut().unwrap();
        let setup = save(s, &ctx, Output::Setup);
        let original = fs::read(&setup).unwrap();
        assert!(!s.dirty());
        s.recipe.settings.stars_ev = 1.;
        wait(s, &ctx);
        fs::write(&new, b"changed-after-inspection").unwrap();
        s.save(Output::Setup);
        assert_eq!(s.saving, Some(Output::Setup));
        assert!(wait(s, &ctx).is_none());
        assert!(s.error.is_some() && s.dirty());
        assert_eq!(original, fs::read(&setup).unwrap());
        assert!(app.astro.confirm_exit());
    });
}
