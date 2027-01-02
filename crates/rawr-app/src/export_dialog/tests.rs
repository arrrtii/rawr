use super::queue::{MAX_FINISHED_BATCH_HISTORY, prune_finished_batches_locked};
use super::ui::make_user_preset_id;
use super::ui_sections::sharpening_label;
use super::worker::{resolve_export_metadata, run_export_queue_worker_with};
use super::*;
use crate::i18n::tr;
use crate::theme;
use egui::Vec2;
use rawr_color::OutputColorSpace;
use rawr_core::PhotoMetadata;
use rawr_export::{
    ExportFormat, OutputSharpening, ResizeMode, WatermarkMode, delete_export_preset,
    save_export_preset,
};
use rawr_optics::LensDatabase;
use std::path::Path;

#[test]
fn sharpening_target_is_a_display_and_not_a_blend_mode() {
    for (locale, target, blend) in [
        ("zh-Hans", "屏幕", "滤色"),
        ("zh-Hant", "螢幕", "濾色"),
        ("de", "Bildschirm", "Negativ multiplizieren"),
    ] {
        crate::i18n::select(Some(locale));
        assert_eq!(sharpening_label(OutputSharpening::Screen), target);
        assert_eq!(tr("Screen"), blend);
    }
}

#[test]
fn apply_preset_preserves_output_dir_and_user_preset_save_delete_roundtrip() {
    let temp_dir = std::env::temp_dir().join(format!(
        "rawr_export_dialog_presets_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();

    let mut dlg = ExportDialogState::new();
    dlg.presets_dir = temp_dir.clone();
    dlg.reload_presets();

    let user_out_dir = temp_dir.join("my_exports");
    dlg.settings.output_dir = user_out_dir.clone();

    // Applying a built-in preset updates format/color_space/resize/watermark while preserving output_dir.
    assert!(dlg.apply_preset_by_id("builtin_client_proof_2560"));
    assert_eq!(
        dlg.active_preset_id.as_deref(),
        Some("builtin_client_proof_2560")
    );
    assert_eq!(dlg.settings.format, ExportFormat::Jpeg);
    assert_eq!(dlg.settings.color_space, OutputColorSpace::DisplayP3);
    assert_eq!(dlg.settings.resize, ResizeMode::LongEdge(2560));
    assert_eq!(dlg.settings.watermark.mode, WatermarkMode::Text);
    assert_eq!(dlg.settings.watermark.text, "\u{00A9} Proof");
    assert_eq!(dlg.settings.output_dir, user_out_dir);

    // Unknown preset returns false without altering state.
    assert!(!dlg.apply_preset_by_id("does_not_exist"));
    assert_eq!(dlg.settings.output_dir, user_out_dir);

    // Save a custom user preset, reload, apply, and verify persistence & output_dir preservation.
    let mut custom_settings = dlg.settings.clone();
    custom_settings.format = ExportFormat::WebP;
    custom_settings.color_space = OutputColorSpace::Rec2020;
    custom_settings.resize = ResizeMode::MaxBounds {
        width: 1920,
        height: 1080,
    };
    custom_settings.watermark.mode = WatermarkMode::None;
    custom_settings.output_dir = PathBuf::from("other_folder_should_not_override");

    let custom_preset = ExportPreset {
        id: make_user_preset_id("Portfolio WebP"),
        name: "Portfolio WebP".to_owned(),
        built_in: false,
        settings: custom_settings,
    };
    save_export_preset(&dlg.presets_dir, &custom_preset).unwrap();
    dlg.reload_presets();

    let loaded = dlg
        .export_presets
        .iter()
        .find(|p| p.id == custom_preset.id)
        .expect("saved user preset should be loaded");
    assert!(!loaded.built_in);
    assert_eq!(loaded.name, "Portfolio WebP");

    assert!(dlg.apply_preset_by_id(&custom_preset.id));
    assert_eq!(dlg.settings.format, ExportFormat::WebP);
    assert_eq!(dlg.settings.color_space, OutputColorSpace::Rec2020);
    assert_eq!(
        dlg.settings.resize,
        ResizeMode::MaxBounds {
            width: 1920,
            height: 1080,
        }
    );
    assert_eq!(dlg.settings.watermark.mode, WatermarkMode::None);
    assert_eq!(dlg.settings.output_dir, user_out_dir);

    // Delete the user preset and verify reload removes it and clears active_preset_id.
    assert!(delete_export_preset(&dlg.presets_dir, &custom_preset.id).unwrap());
    dlg.reload_presets();
    assert!(dlg.active_preset_id.is_none());
    assert!(!dlg.export_presets.iter().any(|p| p.id == custom_preset.id));

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn resolve_export_metadata_builds_and_enriches_preserving_sidecar_fields() {
    let decoded_meta = PhotoMetadata {
        make: "SONY".to_owned(),
        model: "ILCE-7RM5".to_owned(),
        lens: Some("FE 35mm F1.4 GM".to_owned()),
        iso: Some(400),
        aperture: Some(2.0),
        focal_length_mm: Some(35.0),
        shutter_speed: Some("1/500s".to_owned()),
        capture_date: Some("2025-08-14".to_owned()),
        ..Default::default()
    };

    // When job.metadata is None, build best-effort EXIF metadata from decoded.metadata.
    let built = resolve_export_metadata(None, &decoded_meta, None, true);
    assert_eq!(built.make.as_deref(), Some("SONY"));
    assert_eq!(built.model.as_deref(), Some("ILCE-7RM5"));
    assert_eq!(built.lens.as_deref(), Some("FE 35mm F1.4 GM"));
    assert_eq!(built.iso, Some(400));
    assert_eq!(built.aperture, Some(2.0));
    assert_eq!(built.focal_length_mm, Some(35.0));
    assert_eq!(built.shutter_speed.as_deref(), Some("1/500s"));
    assert_eq!(built.capture_date.as_deref(), Some("2025-08-14"));
    assert!(built.source_exif_raw.is_none());

    // When job.metadata is Some, enrich missing camera EXIF fields while preserving sidecar data.
    let sidecar_meta = ExportSourceMetadata {
        model: Some("Custom Body".to_owned()),
        title: Some("Golden Hour".to_owned()),
        caption: Some("Sunset over the ridge".to_owned()),
        keywords: vec!["landscape".to_owned(), "sunset".to_owned()],
        rating: 5,
        ..Default::default()
    };
    let enriched = resolve_export_metadata(Some(sidecar_meta), &decoded_meta, None, true);
    assert_eq!(enriched.make.as_deref(), Some("SONY"));
    assert_eq!(enriched.model.as_deref(), Some("Custom Body"));
    assert_eq!(enriched.lens.as_deref(), Some("FE 35mm F1.4 GM"));
    assert_eq!(enriched.iso, Some(400));
    assert_eq!(enriched.aperture, Some(2.0));
    assert_eq!(enriched.focal_length_mm, Some(35.0));
    assert_eq!(enriched.shutter_speed.as_deref(), Some("1/500s"));
    assert_eq!(enriched.capture_date.as_deref(), Some("2025-08-14"));
    assert_eq!(enriched.title.as_deref(), Some("Golden Hour"));
    assert_eq!(enriched.caption.as_deref(), Some("Sunset over the ridge"));
    assert_eq!(
        enriched.keywords,
        vec!["landscape".to_owned(), "sunset".to_owned()]
    );
    assert_eq!(enriched.rating, 5);
}

#[test]
fn export_dialog_scoped_and_watermarks_layout_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut dlg = ExportDialogState::new();
    dlg.open = true;
    dlg.scope = ExportScope::Selected;
    dlg.settings.watermark.mode = WatermarkMode::Text;

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 800.0),
        )),
        ..Default::default()
    };

    fn collect_texts(
        shapes: &[egui::epaint::ClippedShape],
        out: &mut Vec<(String, egui::Rect, egui::Rect)>,
    ) {
        fn walk(
            s: &egui::epaint::Shape,
            clip: egui::Rect,
            out: &mut Vec<(String, egui::Rect, egui::Rect)>,
        ) {
            match s {
                egui::epaint::Shape::Text(t) => {
                    out.push((t.galley.text().to_owned(), t.visual_bounding_rect(), clip))
                }
                egui::epaint::Shape::Vec(v) => {
                    for child in v {
                        walk(child, clip, out);
                    }
                }
                _ => {}
            }
        }
        for cs in shapes {
            walk(&cs.shape, cs.clip_rect, out);
        }
    }

    let mut texts = Vec::new();
    for frame in 0..3 {
        let mut input = raw_input.clone();
        input.time = Some(1.0 + frame as f64 * 0.2);
        let mut out_text = ctx.run_ui(input, |ui| {
            let ctx = ui.ctx().clone();
            assert!(
                dlg.show_export_window_scoped(&ctx, "DSC0001.ARW", 4, 20)
                    .is_none()
            );
        });
        out_text.textures_delta.clear();
        if frame == 2 {
            collect_texts(&out_text.shapes, &mut texts);
            assert!(!out_text.shapes.is_empty());
        }
    }
    let mut saw_close = false;
    let mut saw_export = false;
    for (txt, rect, clip) in &texts {
        if txt == "Close" {
            saw_close = clip.intersects(*rect);
        }
        if txt.trim() == "Export" {
            saw_export = clip.intersects(*rect);
        }
    }
    assert!(saw_close, "Close button must be visible inside clip rect");
    assert!(saw_export, "Export button must be visible inside clip rect");

    dlg.settings.watermark.mode = WatermarkMode::Image;
    let mut out_img = ctx.run_ui(raw_input.clone(), |ui| {
        let ctx = ui.ctx().clone();
        assert!(
            dlg.show_export_window_scoped(&ctx, "DSC0001.ARW", 4, 20)
                .is_none()
        );
    });
    assert!(!out_img.shapes.is_empty());
    out_img.textures_delta.clear();

    // Verify AVIF, HDR AVIF 10-bit, Linear DNG 1.4, and 16-bit PSD labels/hints render cleanly.
    for (fmt, expected_substr) in [
        (ExportFormat::Avif, "AVIF Quality"),
        (ExportFormat::AvifHdr10, "HDR AVIF Quality"),
        (
            ExportFormat::AvifHdr10,
            "10-bit PQ Rec.2100 HDR AVIF (BT.2020 / SMPTE ST-2084)",
        ),
        (ExportFormat::WebP, "WebP Quality"),
        (ExportFormat::JpegHdrGainMap, "HDR JPEG Quality"),
        (
            ExportFormat::DngLinear,
            "16-bit uncompressed Linear Rec.2020 DNG 1.4",
        ),
        (
            ExportFormat::Psd16,
            "16-bit RGB PSD document with embedded ICC & XMP",
        ),
    ] {
        dlg.settings.format = fmt;
        dlg.settings.watermark.mode = WatermarkMode::None;
        let mut out_fmt = ctx.run_ui(raw_input.clone(), |ui| {
            let ctx = ui.ctx().clone();
            assert!(
                dlg.show_export_window_scoped(&ctx, "DSC0001.ARW", 4, 20)
                    .is_none()
            );
        });
        let mut fmt_texts = Vec::new();
        collect_texts(&out_fmt.shapes, &mut fmt_texts);
        out_fmt.textures_delta.clear();
        assert!(
            fmt_texts
                .iter()
                .any(|(t, _, _)| t.contains(expected_substr)),
            "format {fmt:?} should display '{expected_substr}'"
        );
    }
}

fn dummy_job(name: &str) -> ExportJobTarget {
    ExportJobTarget {
        source_name: name.to_owned(),
        path: None,
        in_memory: None,
        ai_cache_paths: Vec::new(),
        planned_output_path: None,
        preflight_error: None,
        recipe: EditRecipe::default(),
        metadata: None,
    }
}

fn collect_text_shapes(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, egui::Rect)> {
    fn walk(s: &egui::epaint::Shape, out: &mut Vec<(String, egui::Rect)>) {
        match s {
            egui::epaint::Shape::Text(t) => {
                out.push((t.galley.text().to_owned(), t.visual_bounding_rect()));
            }
            egui::epaint::Shape::Vec(v) => {
                for child in v {
                    walk(child, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for cs in shapes {
        walk(&cs.shape, &mut out);
    }
    out
}

#[test]
fn multi_batch_fifo_queue_transitions_queued_running_completed() {
    let ctx = egui::Context::default();
    let lens_db = Arc::new(LensDatabase::default());
    let mut dlg = ExportDialogState::new();
    dlg.settings.format = ExportFormat::Jpeg;
    dlg.settings.color_space = OutputColorSpace::DisplayP3;

    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<String>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));

    let should_spawn = dlg
        .enqueue_batch_internal(
            vec![dummy_job("IMG_0001.CR3"), dummy_job("IMG_0002.CR3")],
            Arc::clone(&lens_db),
            ctx.clone(),
        )
        .expect("batch 1 should enqueue");
    assert!(should_spawn, "first batch should spawn the worker");

    let queue = Arc::clone(&dlg.queue);
    let progress = Arc::clone(&dlg.progress);
    let worker_entered_tx = entered_tx.clone();
    let worker_release_rx = Arc::clone(&release_rx);
    let handle = std::thread::spawn(move || {
        run_export_queue_worker_with(
            queue,
            progress,
            |_lens_db, _settings, _include_compose, _idx, job| {
                let _ = worker_entered_tx.send(job.source_name.clone());
                let _ = worker_release_rx
                    .lock()
                    .expect("release rx lock")
                    .recv_timeout(std::time::Duration::from_secs(5));
                Ok(format!("out_{}", job.source_name))
            },
        );
    });

    // Wait until worker starts processing the first file of batch 1.
    let first_started = entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("worker should start first file");
    assert_eq!(first_started, "IMG_0001.CR3");
    assert!(dlg.is_running());
    assert_eq!(dlg.active_and_queued_counts(), (2, 1));

    // Enqueue batch 2 while batch 1 is actively running.
    dlg.settings.format = ExportFormat::Avif;
    let should_spawn_second = dlg
        .enqueue_batch_internal(
            vec![
                dummy_job("IMG_0003.CR3"),
                dummy_job("IMG_0004.CR3"),
                dummy_job("IMG_0005.CR3"),
            ],
            Arc::clone(&lens_db),
            ctx.clone(),
        )
        .expect("batch 2 should enqueue while batch 1 is running");
    assert!(
        !should_spawn_second,
        "second batch should reuse the running worker"
    );

    let statuses = dlg.batch_statuses();
    assert_eq!(statuses.len(), 2);
    assert_eq!(statuses[0].state, ExportBatchState::Running);
    assert_eq!(statuses[1].state, ExportBatchState::Queued);
    assert_eq!(dlg.active_and_queued_counts(), (5, 2));
    assert!(dlg.has_background_activity_or_notice());

    // Release all 5 files across both batches in FIFO order.
    release_tx.send(()).unwrap();
    let mut order = vec![first_started];
    for _ in 0..4 {
        let name = entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("next queued job should start");
        order.push(name);
        release_tx.send(()).unwrap();
    }
    handle.join().expect("worker thread should exit cleanly");

    assert_eq!(
        order,
        vec![
            "IMG_0001.CR3",
            "IMG_0002.CR3",
            "IMG_0003.CR3",
            "IMG_0004.CR3",
            "IMG_0005.CR3",
        ]
    );
    assert!(!dlg.is_running());
    assert_eq!(dlg.active_and_queued_counts(), (0, 0));

    let final_statuses = dlg.batch_statuses();
    assert_eq!(final_statuses.len(), 2);
    assert_eq!(final_statuses[0].state, ExportBatchState::Completed);
    assert_eq!(final_statuses[0].succeeded, 2);
    assert_eq!(final_statuses[1].state, ExportBatchState::Completed);
    assert_eq!(final_statuses[1].succeeded, 3);
    assert!(dlg.has_background_activity_or_notice());

    // Opening and dismissing the queue popover acknowledges the completion notice.
    dlg.set_queue_popover_open(true);
    assert!(dlg.queue_popover_open());
    assert!(dlg.has_background_activity_or_notice());
    dlg.set_queue_popover_open(false);
    assert!(!dlg.queue_popover_open());
    assert!(!dlg.has_background_activity_or_notice());
}

#[test]
fn cancel_queued_and_running_batches_without_disturbing_others() {
    let ctx = egui::Context::default();
    let lens_db = Arc::new(LensDatabase::default());
    let mut dlg = ExportDialogState::new();

    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<String>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));

    assert_eq!(
        dlg.enqueue_batch_internal(
            vec![dummy_job("A_1.ARW"), dummy_job("A_2.ARW")],
            Arc::clone(&lens_db),
            ctx.clone(),
        ),
        Some(true)
    );

    let queue = Arc::clone(&dlg.queue);
    let progress = Arc::clone(&dlg.progress);
    let worker_release_rx = Arc::clone(&release_rx);
    let handle = std::thread::spawn(move || {
        run_export_queue_worker_with(
            queue,
            progress,
            |_lens_db, _settings, _include_compose, _idx, job| {
                let _ = entered_tx.send(job.source_name.clone());
                let _ = worker_release_rx
                    .lock()
                    .expect("release rx lock")
                    .recv_timeout(std::time::Duration::from_secs(5));
                Ok(format!("out_{}", job.source_name))
            },
        );
    });

    assert_eq!(
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("batch 1 job 1 should start"),
        "A_1.ARW"
    );

    // Queue batch 2 and batch 3 while batch 1 is running.
    assert_eq!(
        dlg.enqueue_batch_internal(
            vec![dummy_job("B_1.ARW"), dummy_job("B_2.ARW")],
            Arc::clone(&lens_db),
            ctx.clone(),
        ),
        Some(false)
    );
    assert_eq!(
        dlg.enqueue_batch_internal(
            vec![dummy_job("C_1.ARW")],
            Arc::clone(&lens_db),
            ctx.clone(),
        ),
        Some(false)
    );

    let ids: Vec<u64> = dlg.batch_statuses().iter().map(|b| b.id).collect();
    assert_eq!(ids.len(), 3);
    let (b1_id, b2_id, b3_id) = (ids[0], ids[1], ids[2]);

    // Cancelling queued batch 2 marks it Cancelled immediately without disturbing batch 1 or 3.
    dlg.cancel_batch(b2_id);
    let mid_statuses = dlg.batch_statuses();
    assert_eq!(mid_statuses[0].state, ExportBatchState::Running);
    assert_eq!(mid_statuses[1].state, ExportBatchState::Cancelled);
    assert_eq!(mid_statuses[2].state, ExportBatchState::Queued);

    // Cancel running batch 1; release A_1.ARW so batch 1 stops before A_2.ARW and advances to C_1.ARW.
    dlg.cancel_batch(b1_id);
    release_tx.send(()).unwrap();

    let next_job = entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("worker should advance directly to batch 3");
    assert_eq!(next_job, "C_1.ARW");
    release_tx.send(()).unwrap();

    handle.join().expect("worker should exit cleanly");

    let final_statuses = dlg.batch_statuses();
    let b1 = final_statuses.iter().find(|b| b.id == b1_id).unwrap();
    let b2 = final_statuses.iter().find(|b| b.id == b2_id).unwrap();
    let b3 = final_statuses.iter().find(|b| b.id == b3_id).unwrap();
    assert_eq!(b1.state, ExportBatchState::Cancelled);
    assert_eq!(b1.succeeded, 1);
    assert_eq!(b2.state, ExportBatchState::Cancelled);
    assert_eq!(b2.completed, 0);
    assert_eq!(b3.state, ExportBatchState::Completed);
    assert_eq!(b3.succeeded, 1);
}

#[test]
fn clear_finished_batches_keeps_active_and_prunes_history_to_cap() {
    let mut dlg = ExportDialogState::new();
    {
        let mut q = dlg.queue.lock().unwrap();
        for i in 1..=23u64 {
            q.batches.push(ExportBatchStatus {
                id: i,
                label: format!("Batch {i} - JPEG"),
                output_dir: PathBuf::from("exports"),
                format_label: "JPEG (sRGB)".to_owned(),
                total: 1,
                completed: 1,
                succeeded: 1,
                current_file: format!("IMG_{i:04}.jpg"),
                errors: Vec::new(),
                state: if i % 3 == 0 {
                    ExportBatchState::Cancelled
                } else {
                    ExportBatchState::Completed
                },
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
        }
        q.batches.push(ExportBatchStatus {
            id: 100,
            label: "Active - AVIF".to_owned(),
            output_dir: PathBuf::from("exports"),
            format_label: "AVIF (Display P3)".to_owned(),
            total: 4,
            completed: 1,
            succeeded: 1,
            current_file: "DSC_0100.ARW".to_owned(),
            errors: Vec::new(),
            state: ExportBatchState::Running,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        });
        q.batches.push(ExportBatchStatus {
            id: 101,
            label: "Queued - TIFF".to_owned(),
            output_dir: PathBuf::from("exports"),
            format_label: "TIFF 16-bit (ProPhoto)".to_owned(),
            total: 2,
            completed: 0,
            succeeded: 0,
            current_file: String::new(),
            errors: Vec::new(),
            state: ExportBatchState::Queued,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        });
        q.worker_active = true;
        q.has_unacknowledged_notice = true;
        prune_finished_batches_locked(&mut q, MAX_FINISHED_BATCH_HISTORY);
    }

    let pruned = dlg.batch_statuses();
    let finished_count = pruned.iter().filter(|b| b.state.is_finished()).count();
    assert_eq!(finished_count, MAX_FINISHED_BATCH_HISTORY);
    assert!(pruned.iter().any(|b| b.id == 100));
    assert!(pruned.iter().any(|b| b.id == 101));

    // Clear finished removes completed/cancelled batches while keeping running & queued ones.
    dlg.clear_finished_batches();
    let remaining = dlg.batch_statuses();
    assert_eq!(remaining.len(), 2);
    assert_eq!(remaining[0].id, 100);
    assert_eq!(remaining[0].state, ExportBatchState::Running);
    assert_eq!(remaining[1].id, 101);
    assert_eq!(remaining[1].state, ExportBatchState::Queued);
    assert!(dlg.is_running());

    // Once active batches finish and are cleared, notice and running state both clear.
    {
        let mut q = dlg.queue.lock().unwrap();
        for b in &mut q.batches {
            b.state = ExportBatchState::Completed;
        }
        q.worker_active = false;
        q.has_unacknowledged_notice = true;
    }
    dlg.clear_finished_batches();
    assert!(dlg.batch_statuses().is_empty());
    assert!(!dlg.is_running());
    assert!(!dlg.has_background_activity_or_notice());
}

#[test]
fn top_bar_pill_queue_panel_and_running_dialog_render_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut dlg = ExportDialogState::new();
    dlg.open = true;
    dlg.set_queue_popover_open(true);
    {
        let mut q = dlg.queue.lock().unwrap();
        q.worker_active = true;
        q.batches.push(ExportBatchStatus {
            id: 1,
            label: "10 photos - JPEG (Display P3)".to_owned(),
            output_dir: PathBuf::from("exports/client"),
            format_label: "JPEG (Display P3)".to_owned(),
            total: 10,
            completed: 2,
            succeeded: 2,
            current_file: "IMG_0994.CR3".to_owned(),
            errors: Vec::new(),
            state: ExportBatchState::Running,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        });
        q.batches.push(ExportBatchStatus {
            id: 2,
            label: "3 photos - AVIF (sRGB)".to_owned(),
            output_dir: PathBuf::from("exports/web"),
            format_label: "AVIF (sRGB)".to_owned(),
            total: 3,
            completed: 0,
            succeeded: 0,
            current_file: String::new(),
            errors: Vec::new(),
            state: ExportBatchState::Queued,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        });
        q.batches.push(ExportBatchStatus {
            id: 3,
            label: "IMG_0010.ARW - PNG".to_owned(),
            output_dir: PathBuf::from("exports/done"),
            format_label: "PNG (sRGB)".to_owned(),
            total: 1,
            completed: 1,
            succeeded: 0,
            current_file: "IMG_0010.ARW".to_owned(),
            errors: vec!["IMG_0010.ARW: decode failed".to_owned()],
            state: ExportBatchState::CompletedWithErrors,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        });
    }
    {
        let mut p = dlg.progress.lock().unwrap();
        *p = ExportProgress::new(10);
        p.completed = 2;
        p.current_file = "IMG_0994.CR3".to_owned();
    }

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 800.0),
        )),
        ..Default::default()
    };

    let mut pill_texts = Vec::new();
    let mut all_texts = Vec::new();
    for frame in 0..3 {
        let mut input = raw_input.clone();
        input.time = Some(1.0 + frame as f64 * 0.2);
        let mut out = ctx.run_ui(input, |ui| {
            let ctx = ui.ctx().clone();
            egui::Panel::top("test_top_bar")
                .exact_size(34.0)
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        dlg.render_top_bar_pill(ui);
                    });
                });
            dlg.show_queue_panel(&ctx);
            let _ = dlg.show_export_window_scoped(&ctx, "IMG_0994.CR3", 3, 12);
        });
        out.textures_delta.clear();
        if frame == 2 {
            all_texts = collect_text_shapes(&out.shapes);
            pill_texts = all_texts
                .iter()
                .filter(|(_, rect)| rect.bottom() <= 34.0)
                .map(|(txt, _)| txt.clone())
                .collect();
        }
    }

    assert!(
        pill_texts.iter().any(|t| t == "Export 2/10 (20%) Q+1"),
        "top-bar pill should show ASCII active+queued summary, got: {pill_texts:?}"
    );
    for txt in &pill_texts {
        assert!(txt.is_ascii(), "pill text must be ASCII-only: {txt:?}");
    }

    for expected in [
        "Export Queue",
        "Clear Finished",
        "New Export...",
        "Open Folder",
        "Cancel",
        "Queue Export",
        "Hide to Background",
        "Cancel Active",
    ] {
        assert!(
            all_texts.iter().any(|(t, _)| t.trim() == expected),
            "expected '{expected}' in rendered UI texts"
        );
    }

    // Verify completed and error pill summaries are strictly ASCII.
    {
        let mut q = dlg.queue.lock().unwrap();
        q.worker_active = false;
        q.batches.clear();
        q.batches.push(ExportBatchStatus {
            id: 10,
            label: "5 photos - JPEG (sRGB)".to_owned(),
            output_dir: PathBuf::from("exports"),
            format_label: "JPEG (sRGB)".to_owned(),
            total: 5,
            completed: 5,
            succeeded: 5,
            current_file: "IMG_0005.jpg".to_owned(),
            errors: Vec::new(),
            state: ExportBatchState::Completed,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        });
    }
    dlg.open = false;
    dlg.set_queue_popover_open(false);
    let mut out_done = ctx.run_ui(raw_input.clone(), |ui| {
        egui::Panel::top("test_top_bar_done")
            .exact_size(34.0)
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    dlg.render_top_bar_pill(ui);
                });
            });
    });
    out_done.textures_delta.clear();
    let done_texts = collect_text_shapes(&out_done.shapes);
    assert!(
        done_texts.iter().any(|(t, _)| t == "Exported 5"),
        "completed pill should show 'Exported 5', got: {done_texts:?}"
    );

    {
        let mut q = dlg.queue.lock().unwrap();
        q.batches[0].state = ExportBatchState::CompletedWithErrors;
        q.batches[0].succeeded = 3;
        q.batches[0].errors = vec!["err1".to_owned(), "err2".to_owned()];
    }
    let mut out_err = ctx.run_ui(raw_input, |ui| {
        egui::Panel::top("test_top_bar_err")
            .exact_size(34.0)
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    dlg.render_top_bar_pill(ui);
                });
            });
    });
    out_err.textures_delta.clear();
    let err_texts = collect_text_shapes(&out_err.shapes);
    assert!(
        err_texts.iter().any(|(t, _)| t == "Export 2 err"),
        "error pill should show 'Export 2 err', got: {err_texts:?}"
    );
}

#[test]
fn composite_rawrcomp_onto_rgba16_srgb_scales_and_applies_layers_at_full_res() {
    use rawr_core::{CanvasCropSpec, ComposeDocument, ComposeLayer, ComposeLayerKind, SmartFilter};

    let dlg = ExportDialogState::new();
    assert!(
        dlg.include_compose_layers,
        "include_compose_layers should default to true"
    );

    // Use a 4096x8 strip so max(w, h) / 2048.0 == 2.0 while staying fast in debug builds.
    let (w, h) = (4096u32, 8u32);
    let mut rgba16 = vec![0u16; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let v = if x < w / 2 { 20u16 * 257 } else { 220u16 * 257 };
            rgba16[idx] = v;
            rgba16[idx + 1] = v;
            rgba16[idx + 2] = v;
            rgba16[idx + 3] = u16::MAX;
        }
    }

    // 1. Default identity document returns the original 16-bit buffer untouched.
    let default_doc = ComposeDocument::default();
    let (id_w, id_h, id_buf) =
        try_composite_rawrcomp_onto_rgba16_srgb(w, h, rgba16.clone(), &default_doc, None)
            .expect("default doc should succeed");
    assert_eq!((id_w, id_h), (w, h));
    assert_eq!(id_buf, rgba16);

    // 2. Non-default document with pixel-unit GaussianBlur (radius 2.0 -> scaled to 4.0)
    //    and a 50% red SolidFill overlay layer.
    let mut doc = ComposeDocument::default();
    doc.layers[0]
        .filters
        .push(SmartFilter::GaussianBlur { radius_px: 2.0 });
    let mut red_layer = ComposeLayer::smart_raw_base();
    red_layer.id = "red_fill".to_owned();
    red_layer.name = "Red Tint".to_owned();
    red_layer.opacity = 0.5;
    red_layer.kind = ComposeLayerKind::SolidFill {
        color_rgba: [1.0, 0.0, 0.0, 1.0],
    };
    doc.layers.push(red_layer);

    let (out_w, out_h, out_rgba16) =
        try_composite_rawrcomp_onto_rgba16_srgb(w, h, rgba16.clone(), &doc, None)
            .expect("valid compose doc should succeed");
    assert_eq!((out_w, out_h), (w, h));
    assert_eq!(out_rgba16.len(), (w * h * 4) as usize);

    // Verify red SolidFill composited cleanly into 16-bit output on the dark left region.
    let dark_idx = ((4 * w + 100) * 4) as usize;
    assert!(
        out_rgba16[dark_idx] > out_rgba16[dark_idx + 1] + 20_000,
        "red channel should be boosted by 50% red SolidFill: r={}, g={}",
        out_rgba16[dark_idx],
        out_rgba16[dark_idx + 1]
    );

    // Verify resolution scaling (scale = 2.0) widened the GaussianBlur spread across x = 2048
    // compared to unscaled radius_px = 2.0.
    let base_rgba8: Vec<u8> = rgba16.iter().map(|&v| (v >> 8) as u8).collect();
    let unscaled = rawr_gpu::ComposeRenderer::new().render_document(&doc, &base_rgba8, w, h, None);
    let probe_idx = ((4 * w + (w / 2 - 4)) * 4) as usize;
    let scaled_g8 = (out_rgba16[probe_idx + 1] >> 8) as u8;
    let unscaled_g8 = unscaled.rgba8[probe_idx + 1];
    assert!(
        scaled_g8 > unscaled_g8,
        "2x resolution scaling should spread GaussianBlur wider across step edge: scaled_g8={scaled_g8}, unscaled_g8={unscaled_g8}"
    );

    // 3. CanvasCropSpec updates output width/height cleanly.
    doc.canvas = CanvasCropSpec {
        crop_uv: Some([0.25, 0.0, 0.75, 1.0]),
        ..Default::default()
    };
    let (crop_w, crop_h, crop_rgba16) =
        try_composite_rawrcomp_onto_rgba16_srgb(w, h, rgba16, &doc, None)
            .expect("cropped compose doc should succeed");
    assert_eq!((crop_w, crop_h), (2048, 8));
    assert_eq!(crop_rgba16.len(), (2048 * 8 * 4) as usize);
}

#[test]
fn export_dialog_preset_error_display_and_strip_all_skips_exif_extraction() {
    let mut dlg = ExportDialogState::new();
    assert!(dlg.last_preset_error.is_none());
    dlg.last_preset_error = Some("Failed to save export preset: disk full".to_owned());
    dlg.open = true;

    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 800.0),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw_input, |ui| {
        let ctx = ui.ctx().clone();
        let _ = dlg.show_export_window_scoped(&ctx, "IMG_0001.ARW", 1, 1);
    });
    assert!(!out.shapes.is_empty());
    out.textures_delta.clear();

    // When embed_exif is false (StripAll), resolve_export_metadata leaves source_exif_raw None.
    let decoded_meta = PhotoMetadata::default();
    let meta = resolve_export_metadata(
        None,
        &decoded_meta,
        Some(Path::new("nonexistent_sample.dng")),
        false,
    );
    assert!(meta.source_exif_raw.is_none());
}

#[test]
fn start_export_batch_with_settings_uses_snapshotted_settings_after_mutation() {
    let ctx = egui::Context::default();
    let lens_db = Arc::new(LensDatabase::default());
    let mut dlg = ExportDialogState::new();
    dlg.settings.format = ExportFormat::Jpeg;
    dlg.settings.color_space = OutputColorSpace::Srgb;
    dlg.settings.output_dir = PathBuf::from("exports/initial");
    dlg.include_compose_layers = true;

    // Start a controlled worker on batch 1 so calling the public
    // `start_export_batch_with_settings` enqueues onto the active queue without
    // needing a physical GPU in headless unit tests.
    let (entered_tx, entered_rx) =
        std::sync::mpsc::channel::<(String, ExportFormat, OutputColorSpace, PathBuf, bool)>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));

    assert_eq!(
        dlg.enqueue_batch_internal(
            vec![dummy_job("FIRST_0001.ARW")],
            Arc::clone(&lens_db),
            ctx.clone(),
        ),
        Some(true)
    );

    let queue = Arc::clone(&dlg.queue);
    let progress = Arc::clone(&dlg.progress);
    let worker_release_rx = Arc::clone(&release_rx);
    let handle = std::thread::spawn(move || {
        run_export_queue_worker_with(
            queue,
            progress,
            |_lens_db, settings, include_compose_layers, _idx, job| {
                let _ = entered_tx.send((
                    job.source_name.clone(),
                    settings.format,
                    settings.color_space,
                    settings.output_dir.clone(),
                    include_compose_layers,
                ));
                let _ = worker_release_rx
                    .lock()
                    .expect("release rx lock")
                    .recv_timeout(std::time::Duration::from_secs(5));
                Ok(format!("out_{}", job.source_name))
            },
        );
    });

    let first = entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("batch 1 should enter worker");
    assert_eq!(first.0, "FIRST_0001.ARW");

    // Snapshot custom settings, then mutate `dlg.settings` and `dlg.include_compose_layers`
    // BEFORE enqueuing via `start_export_batch_with_settings`.
    let mut snapshotted = dlg.settings.clone();
    snapshotted.format = ExportFormat::Tiff16;
    snapshotted.color_space = OutputColorSpace::ProPhotoRgb;
    snapshotted.output_dir = PathBuf::from("exports/snapshotted");
    let snapshotted_compose = false;

    dlg.settings.format = ExportFormat::WebP;
    dlg.settings.color_space = OutputColorSpace::DisplayP3;
    dlg.settings.output_dir = PathBuf::from("exports/mutated_later");
    dlg.include_compose_layers = true;

    dlg.start_export_batch_with_settings(
        vec![dummy_job("SNAP_0002.ARW")],
        snapshotted.clone(),
        snapshotted_compose,
        None,
        Arc::clone(&lens_db),
        ctx.clone(),
    );

    let statuses = dlg.batch_statuses();
    assert_eq!(statuses.len(), 2);
    assert_eq!(statuses[1].output_dir, PathBuf::from("exports/snapshotted"));
    assert_eq!(statuses[1].format_label, "TIFF 16-bit (ProPhoto)");

    // Release batch 1 and verify the worker executes batch 2 with the snapshotted settings.
    release_tx.send(()).unwrap();
    let second = entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("batch 2 should enter worker");
    release_tx.send(()).unwrap();
    handle.join().expect("worker should exit cleanly");

    assert_eq!(second.0, "SNAP_0002.ARW");
    assert_eq!(second.1, ExportFormat::Tiff16);
    assert_eq!(second.2, OutputColorSpace::ProPhotoRgb);
    assert_eq!(second.3, PathBuf::from("exports/snapshotted"));
    assert!(!second.4);

    // Empty job batch on idle state marks progress finished without starting a worker.
    dlg.start_export_batch_with_settings(Vec::new(), snapshotted, false, None, lens_db, ctx);
    assert!(!dlg.is_running());
    assert!(dlg.progress_snapshot().finished);
}
