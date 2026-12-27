use super::{is_matching_shadow, test_app};
use crate::app::types::AI_MASK_DIM;
use crate::app::{RawrApp, detect_nvidia_gpu};
use crate::develop_panel::DevelopTab;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::{Color32, Context, Event, Modifiers, Pos2, RawInput, Rect, Shape, pos2, vec2};
use rawr_ai::ModelTier;
use rawr_catalog::{CatalogService, FolderOrganization};
use rawr_color::OutputColorSpace;
use rawr_core::{ColorLabel, PickFlag};
use rawr_decode::generate_synthetic_bayer_raw;
use rawr_gpu::{CompareMode, RawrGpuPipeline};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn localized_workspace_switcher_fits_the_minimum_window() {
    test_app("localized_layout", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        crate::i18n::install_fonts(&ctx, "en");
        for language in &crate::i18n::LANGUAGES {
            let code = language.code;
            crate::i18n::select(Some(code));
            for width in [860.0, 1440.0] {
                let screen = Rect::from_min_size(Pos2::ZERO, vec2(width, 560.0));
                let mut output = ctx.run_ui(
                    RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| app.top_bar(ui),
                );
                output.textures_delta.clear();
                let mut labels = Vec::new();
                for clipped in output.shapes {
                    if let Shape::Text(text) = clipped.shape {
                        let rect = text.galley.rect.translate(text.pos.to_vec2());
                        let label = text.galley.text();
                        assert!(
                            screen.expand(1.0).contains_rect(rect),
                            "{code} {width} {label} {rect:?}"
                        );
                        for (previous, other) in &labels {
                            assert!(
                                !rect.shrink(1.0).intersects(*previous),
                                "{code} {width} {label} overlaps {other}"
                            );
                        }
                        labels.push((rect, label.to_owned()));
                    }
                }
                assert!(
                    labels.iter().any(|(_, s)| s == tr(app.mode.label())),
                    "{code} {width} {labels:?}"
                );
                assert!(
                    labels.iter().any(|(_, s)| s == &code.to_uppercase()),
                    "{code} picker missing"
                );
            }
        }
    });
}

#[test]
fn workspaces_fit_laptop_and_desktop_widths() {
    test_app("layout", |app, _| {
        let mut image = generate_synthetic_bayer_raw(96, 64);
        image.metadata.display_name = "long filename ".repeat(20);
        app.decoded = Some(Arc::new(image));
        for size in [vec2(1024., 700.), vec2(1440., 900.)] {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            // Keep the live map layout, but avoid network writes racing test cleanup.
            let tile = ctx.load_texture(
                "map tile",
                egui::ColorImage::filled([1, 1], theme::BG_CANVAS),
                Default::default(),
            );
            for z in 1..=2 {
                for x in 0..1 << z {
                    for y in 0..1 << z {
                        app.map_state
                            .osm_tile_textures
                            .insert((z, x, y), tile.clone());
                    }
                }
            }
            for mode in WorkspaceMode::ALL {
                app.mode = mode;
                let tabs: &[DevelopTab] = if mode == WorkspaceMode::Develop {
                    &[
                        DevelopTab::Edit,
                        DevelopTab::Masks,
                        DevelopTab::Heal,
                        DevelopTab::Presets,
                        DevelopTab::History,
                    ]
                } else {
                    &[DevelopTab::Edit]
                };
                for &tab in tabs {
                    app.develop_state.active_tab = tab;
                    let frame = || RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                        ..Default::default()
                    };
                    ctx.run_ui(frame(), |ui| app.frame(ui))
                        .textures_delta
                        .clear();
                    let mut output = ctx.run_ui(frame(), |ui| app.frame(ui));
                    output.textures_delta.clear();
                    let mut top_labels = HashMap::new();
                    let mut text_rects: Vec<(Rect, String, Color32)> = Vec::new();
                    for shape in output.shapes {
                        if let Shape::Text(text) = shape.shape {
                            let rect = text.galley.rect.translate(text.pos.to_vec2());
                            if !shape.clip_rect.intersects(rect) {
                                continue;
                            }
                            let label = text.galley.text();
                            if label.is_empty() {
                                continue;
                            }
                            for (other, title, color) in &text_rects {
                                // Only the matching one-point HUD shadow may overlap its text.
                                if mode == WorkspaceMode::Develop
                                    && is_matching_shadow(rect, label, *other, title, *color)
                                {
                                    continue;
                                }
                                // Map attribution pill renders as a foreground HUD badge over
                                // background graticule degree labels (`... deg`) at narrow widths.
                                let is_map_hud_over_graticule = mode == WorkspaceMode::Map
                                    && ((label == "\u{a9} OpenStreetMap contributors"
                                        && title.ends_with(" deg"))
                                        || (title == "\u{a9} OpenStreetMap contributors"
                                            && label.ends_with(" deg")));
                                if is_map_hud_over_graticule {
                                    continue;
                                }
                                assert!(
                                    !rect.shrink(1.).intersects(other.shrink(1.)),
                                    "Overlapping labels {label} and {title} at {rect:?} and {other:?} ({mode:?} {tab:?} {size:?})"
                                );
                            }
                            text_rects.push((rect, label.to_owned(), text.fallback_color));
                            if rect.center().y < 34.0 {
                                assert!(rect.top() >= 0.0 && rect.bottom() <= 34.0);
                                assert!(top_labels.insert(label.to_owned(), rect).is_none());
                            }
                            assert!(
                                rect.left() >= shape.clip_rect.left() - 1.
                                    && rect.right() <= shape.clip_rect.right() + 1.,
                                "{mode:?} {tab:?} {size:?} {:?} at {rect:?} clip {:?}",
                                text.galley.text(),
                                shape.clip_rect
                            );
                        }
                    }
                    let mut right = 0.0;
                    #[cfg(not(target_os = "macos"))]
                    let left_labels: &[&str] = &["RAWr", "File", "View", "Proof", "More", "Export"];
                    #[cfg(target_os = "macos")]
                    let left_labels: &[&str] = &["RAWr"];
                    for label in left_labels
                        .iter()
                        .copied()
                        .chain(WorkspaceMode::ALL.map(WorkspaceMode::label))
                    {
                        let rect = top_labels
                            .get(label)
                            .unwrap_or_else(|| panic!("missing {label} at {size:?}"));
                        assert!(rect.left() > right, "out-of-order {label} at {size:?}");
                        right = rect.right();
                    }
                    // Outer margin plus the final button's half-gap to the divider.
                    assert!(
                        (right - (size.x - 16.0)).abs() < 1.0,
                        "workspace switcher not right aligned at {size:?}: {right}"
                    );
                }
            }
        }
    });
}

#[test]
#[ignore]
fn capture_offscreen_screenshots() {
    use rawr_gpu::wgpu;
    let out_dir = PathBuf::from(std::env::var("RAWR_SHOTS_DIR").unwrap_or_else(|_| {
        std::env::temp_dir()
            .join("rawr_shots")
            .to_string_lossy()
            .into_owned()
    }));
    let demo_dir = PathBuf::from(std::env::var("RAWR_DEMO_DIR").unwrap_or_else(|_| {
        out_dir
            .parent()
            .unwrap_or(Path::new("."))
            .join("demo_shoot")
            .to_string_lossy()
            .into_owned()
    }));
    std::fs::create_dir_all(&out_dir).unwrap();

    let width: u32 = 1440;
    let height: u32 = 900;
    let wgpu_cfg = egui_wgpu::WgpuConfiguration::default();
    let instance = pollster::block_on(wgpu_cfg.wgpu_setup.new_instance());
    let render_state = pollster::block_on(egui_wgpu::RenderState::create(
        &wgpu_cfg,
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    ))
    .expect("headless RenderState");

    let info = render_state.adapter.get_info();
    let is_nvidia = detect_nvidia_gpu(info.vendor, &info.name);
    let adapter_label = format!("{} ({:?})", info.name, info.backend);
    let pipeline = RawrGpuPipeline::new(
        &render_state.device,
        render_state.target_format,
        adapter_label,
    );
    render_state
        .renderer
        .write()
        .callback_resources
        .insert(pipeline);

    let ctx = Context::default();
    theme::apply_darkroom_theme(&ctx);

    let cache_dir = out_dir.join("_cache");
    let work_demo = out_dir.join("_demo_work");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let _ = std::fs::remove_dir_all(&work_demo);
    std::fs::create_dir_all(&work_demo).unwrap();
    for entry in std::fs::read_dir(&demo_dir)
        .expect("missing demo_shoot dir")
        .flatten()
    {
        let src = entry.path();
        if src.is_file() {
            let dst = work_demo.join(entry.file_name());
            std::fs::copy(&src, &dst).unwrap();
        }
    }

    let catalog = CatalogService::new(&cache_dir).unwrap();
    let mut app = RawrApp::with_catalog(catalog, Some(render_state.clone()));
    app.presets_dir = out_dir.join("_presets");
    app.reload_presets();
    app.develop_state.is_nvidia_gpu = is_nvidia;
    if is_nvidia {
        app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
    }

    let target_tex = render_state
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_screenshot_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: render_state.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut sim_time = 1.0_f64;
    let mut render_and_save = |app: &mut RawrApp, file_name: &str, warmup_frames: usize| {
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        for _ in 0..warmup_frames {
            sim_time += 0.15;
            let raw_input = RawInput {
                time: Some(sim_time),
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    vec2(width as f32, height as f32),
                )),
                ..Default::default()
            };
            let mut full_output = ctx.run_ui(raw_input, |ui| app.frame(ui));
            let tris = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

            // Ensure GPU histogram finishes so the histogram graph is populated
            {
                let mut renderer = render_state.renderer.write();
                if let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() {
                    p.poll_histogram(&render_state.device, true);
                }
                for (id, deltas) in &full_output.textures_delta.set {
                    for delta in deltas {
                        renderer.update_texture(
                            &render_state.device,
                            &render_state.queue,
                            *id,
                            delta,
                        );
                    }
                }
            }

            let mut encoder =
                render_state
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rawr_shot_encoder"),
                    });
            let extra_cmds = {
                let mut renderer = render_state.renderer.write();
                renderer.update_buffers(
                    &render_state.device,
                    &render_state.queue,
                    &mut encoder,
                    &tris,
                    &screen,
                )
            };
            {
                let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rawr_shot_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.067,
                                g: 0.067,
                                b: 0.075,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let mut rpass = rpass.forget_lifetime();
                let renderer = render_state.renderer.read();
                renderer.render(&mut rpass, &tris, &screen);
            }
            let mut submits = extra_cmds;
            submits.push(encoder.finish());
            render_state.queue.submit(submits);

            {
                let mut renderer = render_state.renderer.write();
                for id in &full_output.textures_delta.free {
                    renderer.free_texture(id);
                }
            }
            full_output.textures_delta.clear();
        }

        // Copy offscreen target texture -> CPU PNG
        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = render_state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_shot_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut copy_enc =
            render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rawr_shot_copy"),
                });
        copy_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        render_state.queue.submit(Some(copy_enc.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let ready_c = Arc::clone(&ready);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    ready_c.store(true, Ordering::Release);
                }
            });
        let _ = render_state.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        assert!(ready.load(Ordering::Acquire), "screenshot map failed");

        let view = staging.slice(..).get_mapped_range().unwrap();
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        let is_bgra = matches!(
            render_state.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        for y in 0..height as usize {
            let row =
                &view[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
            let (pixels, _) = row.as_chunks::<4>();
            if is_bgra {
                for &[b, g, r, _] in pixels {
                    rgba.extend_from_slice(&[r, g, b, 255]);
                }
            } else {
                for &[r, g, b, _] in pixels {
                    rgba.extend_from_slice(&[r, g, b, 255]);
                }
            }
        }
        drop(view);
        staging.unmap();

        let path = out_dir.join(file_name);
        image::RgbaImage::from_raw(width, height, rgba)
            .unwrap()
            .save(&path)
            .unwrap();
        println!("CAPTURED: {}", path.display());
    };

    // Load isolated copy of demo folder + hero sunset photo
    let hero = work_demo.join("DSC00412_Alpine_Sunset.png");
    assert!(hero.is_file(), "missing demo hero at {:?}", hero);
    app.open(hero.clone(), &ctx);

    // Wait for background decode of hero & thumbnails
    for _ in 0..40 {
        app.poll(&ctx);
        if app.decoded.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(app.decoded.is_some(), "hero photo failed to decode");
    // Warm up thumbnails for filmstrip + library grid
    for entry in &app.entries {
        let _ = app
            .catalog
            .thumbnail_cache()
            .get_or_generate(&entry.path, 384);
        app.thumbs
            .get_or_request(&entry.path, app.catalog.thumbnail_cache(), &ctx);
    }
    std::thread::sleep(Duration::from_millis(300));
    app.thumbs.poll_uploads(&ctx);
    app.render_image(true);

    // Apply an expressive golden-hour grade in distinct history steps so the
    // Left Develop Panel's History & Snapshots sections show a rich studio workflow
    app.sidecar.curation.rating = 5;
    app.sidecar.curation.flag = PickFlag::Picked;
    app.sidecar.curation.color_label = ColorLabel::Red;
    app.recipe.temperature = 28.0;
    app.recipe.tint = 8.0;
    app.commit_with_label("Temp +28, Tint +8");
    app.recipe.exposure = 0.45;
    app.commit();
    app.recipe.contrast = 26.0;
    app.commit();
    app.recipe.highlights = -35.0;
    app.commit();
    app.recipe.shadows = 38.0;
    app.commit();
    app.recipe.clarity = 22.0;
    app.recipe.vibrance = 30.0;
    app.commit_with_label("Clarity +22, Vibrance +30");
    app.recipe.effects.vignette_amount = -18.0;
    app.commit();
    app.sidecar
        .add_snapshot("Golden Hour Master", 1_700_000_000);
    app.persist();
    app.refresh();
    app.render_image(false);

    // 1. Develop View (3-pane studio darkroom layout: Left Navigator/Presets/Snapshots/History,
    //    Center Canvas, Right Histogram/Tool Strip/Basic panel, Bottom Filmstrip Header)
    render_and_save(&mut app, "01_develop_view.png", 4);

    // 2. Develop View - Before / After Split Curtain
    app.canvas.compare = CompareMode::Split;
    render_and_save(&mut app, "02_develop_split.png", 2);
    app.canvas.compare = CompareMode::After;

    // 3. Develop View - Masks Tab + AI Sky Mask Overlay + NVIDIA CUDA ONNX Models Drawer
    app.develop_state.active_tab = DevelopTab::Masks;
    app.develop_state.open_onnx_drawer_once = true;
    let readback = {
        render_state
            .renderer
            .read()
            .callback_resources
            .get::<RawrGpuPipeline>()
            .and_then(|p| p.readback_after_rgba16_srgb(&render_state.device, &render_state.queue))
    };
    if let Some((w, h, rgba16)) = readback {
        let sky_mask = rawr_ai::generate_semantic_mask_with_models(
            &rgba16,
            w,
            h,
            rawr_ai::AiMaskTarget::Sky,
            AI_MASK_DIM,
            &app.develop_state.model_manager,
        );
        app.recipe.masks.push(rawr_core::LocalMask {
            id: "mask_ai_sky".to_owned(),
            name: "AI Sky".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![sky_mask.into_submask(rawr_core::MaskCombineOp::Add)],
            sub_mask_inverted: Vec::new(),
            raster_feather: 0.0,
            raster_expand: 0.0,
            auto_group: None,
            ai_stale: false,
            base_adjustments: None,
            adjustments: rawr_core::LocalAdjustments {
                exposure: -0.45,
                temperature: 14.0,
                saturation: 18.0,
                ..Default::default()
            },
        });
        app.develop_state.selected_mask = Some(0);
        app.overlays.selected_mask_overlay = Some(0);
        app.render_image(false);
    }
    render_and_save(&mut app, "03_masks_nvidia_onnx.png", 4);
    app.overlays.selected_mask_overlay = None;
    app.develop_state.active_tab = DevelopTab::Edit;
    app.render_image(false);

    // 4. Library DAM View (Portfolio Picks album, Smart Albums, 2-photo stack,
    //    2 selected photos showing multi-select ribbon, and Keywords & Metadata inspector)
    app.mode = WorkspaceMode::Library;
    let album_id = app.catalog.create_album("Portfolio Picks").unwrap();
    let all_paths: Vec<PathBuf> = app.entries.iter().map(|e| e.path.clone()).collect();
    if all_paths.len() >= 2 {
        let _ = app.catalog.add_photos_to_album(album_id, &all_paths[..2]);
    }
    if all_paths.len() >= 4 {
        let _ = app.catalog.stack_photos(&all_paths[2..4]);
    }
    app.curate(Some(&hero), |c| {
        c.title = Some("Alpine Sunset Glow".to_owned());
        c.caption = Some("Golden hour ridge light captured in the high Alps.".to_owned());
        c.keywords = vec![
            "landscape".to_owned(),
            "sunset".to_owned(),
            "alpine".to_owned(),
        ];
    })
    .unwrap();
    app.refresh();
    app.selected_paths.clear();
    for p in app.entries.iter().take(2) {
        app.selected_paths.insert(p.path.clone());
    }
    app.show_metadata_panel = true;
    app.status_banner = None;
    for _ in 0..3 {
        app.thumbs.poll_uploads(&ctx);
        std::thread::sleep(Duration::from_millis(80));
    }
    render_and_save(&mut app, "04_library_grid.png", 4);

    // 5. Export Photos Dialog with Text Watermark enabled over Develop View
    app.show_metadata_panel = false;
    app.selected_paths.clear();
    app.selected_paths.insert(hero.clone());
    app.mode = WorkspaceMode::Develop;
    app.export.settings.color_space = OutputColorSpace::DisplayP3;
    app.export.settings.filename_template = "{orig}_{date}_{seq:04}".to_owned();
    app.export.settings.watermark.mode = rawr_export::WatermarkMode::Text;
    app.export.settings.watermark.text = "\u{a9} rawr Studio".to_owned();
    app.open_export(false);
    render_and_save(&mut app, "05_export_dialog.png", 6);
    app.export.open = false;

    // 6. Import Photos Wizard over Library with demo shoot scanned into candidates
    app.mode = WorkspaceMode::Library;
    app.import_dialog
        .open_with_defaults(Some(out_dir.join("_imported_dest")));
    app.import_dialog.options.organization = FolderOrganization::ByDateYmd;
    app.import_dialog.options.target_album_id = Some(album_id);
    app.import_dialog.keywords_input = "alpine, golden hour, portfolio".to_owned();
    app.import_dialog.selected_preset_id = app.develop_state.presets.first().map(|p| p.id.clone());
    app.import_dialog.start_scan(work_demo.clone(), ctx.clone());
    for _ in 0..60 {
        app.poll(&ctx);
        if !app.import_dialog.scanning && !app.import_dialog.candidates.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    for c in &app.import_dialog.candidates {
        let _ = app.catalog.thumbnail_cache().get_or_generate(&c.path, 384);
        app.thumbs
            .get_or_request(&c.path, app.catalog.thumbnail_cache(), &ctx);
    }
    std::thread::sleep(Duration::from_millis(150));
    app.thumbs.poll_uploads(&ctx);
    render_and_save(&mut app, "06_import_wizard.png", 5);
    app.import_dialog.open = false;

    // 7. Survey Mode comparing 4 shots side-by-side
    app.survey_paths = all_paths.into_iter().take(4).collect();
    app.set_mode(WorkspaceMode::Survey, &ctx);
    for _ in 0..3 {
        app.thumbs.poll_uploads(&ctx);
        std::thread::sleep(Duration::from_millis(60));
    }
    render_and_save(&mut app, "07_survey_mode.png", 4);

    let _ = std::fs::remove_dir_all(&cache_dir);
    let _ = std::fs::remove_dir_all(&work_demo);
    let _ = std::fs::remove_dir_all(out_dir.join("_presets"));
}

#[test]
fn panel_edge_disclosure_chevrons_render_and_restore_hidden_panels() {
    test_app("panel_edge_toggles", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 48)));
        app.mode = WorkspaceMode::Develop;
        app.show_left_panel = false;
        app.show_right_panel = false;
        app.show_filmstrip = false;
        app.show_top_bar = false;

        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0));
        let base_input = || RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        };

        // Warm-up frame so egui lays out edge chevron Areas cleanly.
        ctx.run_ui(base_input(), |ui| app.frame(ui))
            .textures_delta
            .clear();
        let mut out = ctx.run_ui(base_input(), |ui| app.frame(ui));
        out.textures_delta.clear();

        // Vector chevron polygons have 3 vertices near each screen edge (no missing-glyph text).
        let mut left_center = None;
        let mut right_center = None;
        let mut bottom_center = None;
        let mut top_center = None;
        for shape in out.shapes {
            if let Shape::Path(path) = shape.shape
                && path.closed
                && path.points.len() == 3
            {
                let cx = path.points.iter().map(|p| p.x).sum::<f32>() / 3.0;
                let cy = path.points.iter().map(|p| p.y).sum::<f32>() / 3.0;
                let center = pos2(cx, cy);
                if cx < 40.0 && (cy - screen.center().y).abs() < 60.0 {
                    left_center = Some(center);
                } else if cx > screen.right() - 40.0 && (cy - screen.center().y).abs() < 60.0 {
                    right_center = Some(center);
                } else if cy > screen.bottom() - 40.0 && (cx - screen.center().x).abs() < 60.0 {
                    bottom_center = Some(center);
                } else if cy < 40.0 && (cx - screen.center().x).abs() < 60.0 {
                    top_center = Some(center);
                }
            }
        }
        let left_pos = left_center.expect("expected left vector chevron when hidden");
        let right_pos = right_center.expect("expected right vector chevron when hidden");
        let bottom_pos = bottom_center.expect("expected bottom vector chevron when hidden");
        let top_pos = top_center.expect("expected top vector chevron when hidden");

        // Click helper for an egui widget at `pos`.
        let click_at = |app: &mut RawrApp, pos: Pos2| {
            let mut down = base_input();
            down.events.push(Event::PointerMoved(pos));
            down.events.push(Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            });
            ctx.run_ui(down, |ui| app.frame(ui)).textures_delta.clear();

            let mut up = base_input();
            up.events.push(Event::PointerMoved(pos));
            up.events.push(Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            });
            ctx.run_ui(up, |ui| app.frame(ui)).textures_delta.clear();
        };

        click_at(app, left_pos);
        assert!(
            app.show_left_panel,
            "left chevron should restore left panel"
        );

        click_at(app, right_pos);
        assert!(
            app.show_right_panel,
            "right chevron should restore right panel"
        );

        click_at(app, bottom_pos);
        assert!(
            app.show_filmstrip,
            "bottom chevron should restore filmstrip"
        );

        click_at(app, top_pos);
        assert!(app.show_top_bar, "top chevron should restore top bar");
    });
}

#[test]
fn background_export_pill_and_queue_popover_fit_at_laptop_and_desktop_widths() {
    test_app("export_top_bar_pill_layout", |app, _folder| {
        let image = generate_synthetic_bayer_raw(96, 64);
        app.decoded = Some(Arc::new(image));
        app.export.set_queue_popover_open(true);
        assert!(app.export.has_background_activity_or_notice());

        for size in [vec2(1024., 700.), vec2(1440., 900.)] {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let frame = || RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            ctx.run_ui(frame(), |ui| app.frame(ui))
                .textures_delta
                .clear();
            let mut output = ctx.run_ui(frame(), |ui| app.frame(ui));
            output.textures_delta.clear();

            let mut top_rects: Vec<(Rect, String)> = Vec::new();
            let mut saw_pill = false;
            let mut saw_popover = false;
            for shape in output.shapes {
                if let Shape::Text(text) = shape.shape {
                    let rect = text.galley.rect.translate(text.pos.to_vec2());
                    if !shape.clip_rect.intersects(rect) {
                        continue;
                    }
                    let label = text.galley.text();
                    if rect.center().y < 34.0 {
                        if label == "Export Queue" {
                            saw_pill = true;
                        }
                        for (other, other_label) in &top_rects {
                            assert!(
                                !rect.shrink(1.0).intersects(other.shrink(1.0)),
                                "Top bar label overlap: {label:?} and {other_label:?} at {size:?}"
                            );
                        }
                        top_rects.push((rect, label.to_owned()));
                    } else if label == "Export Queue" {
                        saw_popover = true;
                    }
                }
            }
            assert!(saw_pill, "expected top-bar export pill at {size:?}");
            assert!(
                saw_popover,
                "expected floating Export Queue popover at {size:?}"
            );
        }
    });
}
