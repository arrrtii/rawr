use super::*;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{Pos2, Rect, Vec2};
use rawr_catalog::{Album, ThumbnailCache};
use rawr_core::builtin_presets;

#[test]
fn import_dialog_layouts_cleanly_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let cache_root =
        std::env::temp_dir().join(format!("rawr_import_ui_test_{}", std::process::id()));
    let cache = ThumbnailCache::new(&cache_root);
    let mut thumbs = ThumbnailTextureStore::new();
    let presets = builtin_presets();
    let albums = vec![Album {
        id: 1,
        name: "Japan Trip".to_owned(),
        photo_count: 12,
    }];

    let mut state = ImportDialogState::new();
    state.open_with_defaults(Some(PathBuf::from("C:/Photos/Library")));
    state.options.source_dir = PathBuf::from("D:/DCIM/100MSDCF");
    state.rename_enabled = true;
    state.candidates = vec![
        IngestCandidate {
            path: PathBuf::from("D:/DCIM/100MSDCF/DSC0001.ARW"),
            file_name: "DSC0001.ARW".to_owned(),
            file_size: 48_500_000,
            capture_date: "2026-12-25".to_owned(),
            camera_model: Some("Sony A7RV".to_owned()),
            is_duplicate: false,
            selected: true,
        },
        IngestCandidate {
            path: PathBuf::from("D:/DCIM/100MSDCF/DSC0002.ARW"),
            file_name: "DSC0002.ARW".to_owned(),
            file_size: 51_200_000,
            capture_date: "2026-12-25".to_owned(),
            camera_model: Some("Sony A7RV".to_owned()),
            is_duplicate: true,
            selected: false,
        },
    ];

    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
        ..Default::default()
    };

    let mut output = ctx.run_ui(raw_input, |ui| {
        let ctx = ui.ctx().clone();
        state.show(&ctx, &presets, &albums, &mut thumbs, &cache);
    });
    assert!(!output.shapes.is_empty());
    output.textures_delta.clear();
    assert!(state.poll(&ctx).is_none());

    let _ = std::fs::remove_dir_all(&cache_root);
}

#[test]
fn import_dialog_blocks_close_button_while_ingest_running() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let cache_root = std::env::temp_dir().join(format!(
        "rawr_import_running_close_test_{}",
        std::process::id()
    ));
    let cache = ThumbnailCache::new(&cache_root);
    let mut thumbs = ThumbnailTextureStore::new();
    let presets = builtin_presets();
    let albums = Vec::new();

    let mut state = ImportDialogState::new();
    state.open_with_defaults(Some(PathBuf::from("C:/Photos/Library")));
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    state.is_running = true;
    state.completion_emitted = false;
    state.done_rx = Some(done_rx);
    if let Ok(mut p) = state.progress.lock() {
        *p = IngestProgress {
            total: 2,
            completed: 1,
            current_file: "DSC0001.ARW".to_owned(),
            finished: false,
            ..Default::default()
        };
    }

    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let mut run_frame =
        |state: &mut ImportDialogState, events: Vec<egui::Event>, time: f64| -> Option<Pos2> {
            fn collect_title_and_diagonals(
                shape: &egui::epaint::Shape,
                title_rect: &mut Option<Rect>,
                diagonals: &mut Vec<[Pos2; 2]>,
            ) {
                match shape {
                    egui::epaint::Shape::Text(t) if t.galley.text() == "Import Photos" => {
                        *title_rect = Some(t.visual_bounding_rect());
                    }
                    egui::epaint::Shape::LineSegment { points, .. }
                        if (points[0].x - points[1].x).abs() > 1.0
                            && (points[0].y - points[1].y).abs() > 1.0 =>
                    {
                        diagonals.push(*points);
                    }
                    egui::epaint::Shape::Vec(children) => {
                        for child in children {
                            collect_title_and_diagonals(child, title_rect, diagonals);
                        }
                    }
                    _ => {}
                }
            }

            let raw_input = egui::RawInput {
                screen_rect: Some(screen),
                time: Some(time),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw_input, |ui| {
                let ctx = ui.ctx().clone();
                state.show(&ctx, &presets, &albums, &mut thumbs, &cache);
            });
            let mut title_rect = None;
            let mut diagonals = Vec::new();
            for clipped in &out.shapes {
                collect_title_and_diagonals(&clipped.shape, &mut title_rect, &mut diagonals);
            }
            out.textures_delta.clear();

            let title = title_rect?;
            diagonals.into_iter().find_map(|[a, b]| {
                let mid = Pos2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
                if mid.x > title.right() && (mid.y - title.center().y).abs() <= 12.0 {
                    Some(mid)
                } else {
                    None
                }
            })
        };

    // Initial frames so egui resolves the centered "Import Photos" window rect.
    let _ = run_frame(&mut state, Vec::new(), 1.0);
    let close_btn_pos = run_frame(&mut state, Vec::new(), 1.1)
        .expect("Import Photos window titlebar close button should be painted");
    assert!(state.open);
    assert!(state.is_running());

    type FrameRunner<'a> =
        &'a mut dyn FnMut(&mut ImportDialogState, Vec<egui::Event>, f64) -> Option<Pos2>;
    let click_at = |state: &mut ImportDialogState, pos: Pos2, t0: f64, run: FrameRunner<'_>| {
        run(
            state,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            t0,
        );
        run(
            state,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            t0 + 0.05,
        );
    };

    // While running == true, clicking the titlebar X button must NOT close the dialog.
    click_at(&mut state, close_btn_pos, 1.2, &mut run_frame);
    assert!(
        state.open,
        "Import dialog must stay open when titlebar X is clicked during active ingest"
    );
    assert!(state.is_running());

    // Once the ingest finishes and poll() consumes `done_rx`, clicking titlebar X closes it.
    let final_progress = IngestProgress {
        total: 2,
        completed: 2,
        finished: true,
        ..Default::default()
    };
    done_tx
        .send((final_progress, super::ImportView::default()))
        .unwrap();
    assert!(state.poll(&ctx).is_some());
    assert!(!state.is_running());
    click_at(&mut state, close_btn_pos, 1.4, &mut run_frame);
    assert!(
        !state.open,
        "Import dialog should close via titlebar X once ingest is no longer running"
    );

    let _ = std::fs::remove_dir_all(&cache_root);
}
