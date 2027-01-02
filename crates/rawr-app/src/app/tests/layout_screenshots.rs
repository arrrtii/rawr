use super::test_app;
use crate::app::types::AI_MASK_DIM;
use crate::app::{RawrApp, detect_nvidia_gpu};
use crate::develop_panel::DevelopTab;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::epaint::ClippedShape;
use egui::{Color32, Context, Event, Modifiers, Pos2, RawInput, Rect, Shape, vec2};
use rawr_ai::ModelTier;
use rawr_catalog::{CatalogService, FolderOrganization};
use rawr_color::OutputColorSpace;
use rawr_core::{ColorLabel, PickFlag};
use rawr_decode::generate_synthetic_bayer_raw;
use rawr_gpu::{CompareMode, RawrGpuPipeline};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const TOP_HEIGHT: f32 = if cfg!(target_os = "macos") { 38. } else { 36. };

fn assert_top_bar(shapes: &[ClippedShape], width: f32, mode: WorkspaceMode) {
    let code = crate::i18n::current().code;
    let bounds = Rect::from_min_size(Pos2::ZERO, vec2(width, TOP_HEIGHT));
    let mut labels = Vec::new();
    let mut active = None;
    let mut dot = None;
    let mut switcher = None;
    let mut background = None;
    #[cfg(not(target_os = "macos"))]
    let mut export = None;
    for shape in shapes {
        match &shape.shape {
            Shape::Text(text) => {
                let rect = text.galley.rect.translate(text.pos.to_vec2());
                if rect.center().y >= TOP_HEIGHT {
                    continue;
                }
                let label = text.galley.text();
                assert!(
                    bounds.contains_rect(rect)
                        && shape.clip_rect.contains_rect(rect)
                        && !text.galley.elided,
                    "{code} {width} {mode:?} clipped {label:?} at {rect:?}, clip {:?}",
                    shape.clip_rect,
                );
                labels.push((rect, label));
            }
            Shape::Rect(r) if r.rect.center().y < TOP_HEIGHT => {
                if r.fill == theme::BG_TOPBAR {
                    background = Some(r.rect);
                } else if r.fill == Color32::from_rgb(28, 30, 34) {
                    switcher = Some(r.rect);
                } else if r.fill == Color32::from_rgb(44, 47, 54) {
                    active = Some(r.rect);
                }
                #[cfg(not(target_os = "macos"))]
                if r.fill == theme::ACCENT_COPPER && r.rect.height() == 26. {
                    export = Some(r.rect);
                }
            }
            Shape::Circle(c) if c.center.y < TOP_HEIGHT && c.fill == theme::ACCENT_COPPER => {
                assert_eq!(c.radius, 2.5);
                assert!(dot.replace(c.center).is_none());
            }
            _ => {}
        }
    }
    assert_eq!(background, Some(bounds), "{code} {width} {mode:?}");
    labels.sort_by(|a, b| a.0.left().total_cmp(&b.0.left()));
    for pair in labels.windows(2) {
        assert!(
            pair[0].0.right() <= pair[1].0.left(),
            "{code} {width} {mode:?} overlap {pair:?}"
        );
    }
    let mut expected = Vec::new();
    if cfg!(target_os = "macos") || width >= 940. {
        expected.push("RAWr");
    }
    #[cfg(target_os = "macos")]
    expected.push(tr("Workspace"));
    #[cfg(not(target_os = "macos"))]
    expected.extend(["File", "View", "Proof", "More"].map(tr));
    expected.extend(["Library", "Develop", "Compose", "Astro"].map(tr));
    let studio = match mode {
        WorkspaceMode::Library
        | WorkspaceMode::Develop
        | WorkspaceMode::Compose
        | WorkspaceMode::Astro => "Studio",
        _ => mode.label(),
    };
    expected.push(tr(studio));
    #[cfg(not(target_os = "macos"))]
    expected.push(tr("Export"));
    let actual = labels
        .iter()
        .map(|(_, label)| *label)
        .filter(|&label| label != tr("Export Queue"))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected, "{code} {width} {mode:?}");
    let find = |name| {
        labels
            .iter()
            .find(|(_, label)| *label == tr(name))
            .unwrap()
            .0
    };
    let switcher = switcher.expect("workspace switcher");
    for name in ["Library", "Develop", "Compose", "Astro", studio] {
        assert!(switcher.contains_rect(find(name)));
    }
    let active = active.expect("elevated active workspace");
    let dot = dot.expect("copper workspace indicator");
    let label = find(mode.label());
    assert!(active.contains_rect(label) && active.contains(dot) && dot.x < label.left());
    #[cfg(not(target_os = "macos"))]
    {
        let export = export.expect("copper Export action");
        assert!(export.contains_rect(find("Export")));
        let controls_left = width - crate::app::window_frame::controls_width(width);
        assert!(
            (export.right() - (controls_left - 10.)).abs() < 1.,
            "{code} {width} {mode:?} Export at {export:?}, controls start at {controls_left}"
        );
        assert!(switcher.right() < export.left());
    }
    #[cfg(target_os = "macos")]
    assert!(find("RAWr").left() >= 78. + 22.);
}

#[test]
fn localized_workspace_switcher_fits_the_minimum_window() {
    test_app("localized_layout", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        for language in &crate::i18n::LANGUAGES {
            crate::i18n::select(Some(language.code));
            crate::i18n::install_fonts(&ctx, language.code);
            ctx.run_ui(Default::default(), |ui| {
                let font = crate::i18n::top_bar_font(ui, 12.);
                assert!(matches!(font.family, egui::FontFamily::Name(_)));
                ui.fonts_mut(|fonts| {
                    for label in [
                        "RAWr 0123456789",
                        tr("Export"),
                        tr("Export..."),
                        tr("Import Photos..."),
                        tr("  Import Photos...  "),
                        tr("Auto Tone"),
                        &tr_format!("Batch AI Denoise ({0})", 1),
                        &tr_format!("Publish ({0})", 1),
                        tr("Publish All"),
                        &tr_format!("{0} selected", 1),
                    ] {
                        for ch in label.chars() {
                            assert!(
                                fonts.has_glyph(&font, ch),
                                "missing bold glyph {ch} in {label}"
                            );
                        }
                    }
                });
            })
            .textures_delta
            .clear();
            for width in [860., 1024., 1440.] {
                for mode in WorkspaceMode::ALL {
                    app.mode = mode;
                    for activity in [false, true] {
                        app.export.set_queue_popover_open(activity);
                        let mut output = ctx.run_ui(
                            RawInput {
                                screen_rect: Some(Rect::from_min_size(
                                    Pos2::ZERO,
                                    vec2(width, 560.),
                                )),
                                ..Default::default()
                            },
                            |ui| app.top_bar(ui),
                        );
                        output.textures_delta.clear();
                        assert_top_bar(&output.shapes, width, mode);
                    }
                }
            }
        }
        crate::i18n::select(Some("en"));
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
                    assert_top_bar(&output.shapes, size.x, mode);
                    let mut text_rects: Vec<(Rect, String)> = Vec::new();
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
                            for (other, title) in &text_rects {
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
                            text_rects.push((rect, label.to_owned()));
                            assert!(
                                rect.left() >= shape.clip_rect.left() - 1.
                                    && rect.right() <= shape.clip_rect.right() + 1.,
                                "{mode:?} {tab:?} {size:?} {:?} at {rect:?} clip {:?}",
                                text.galley.text(),
                                shape.clip_rect
                            );
                        }
                    }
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

    let astro = std::env::var_os("RAWR_SHOTS_ASTRO").is_some();
    let (width, height) = if std::env::var_os("RAWR_SHOTS_LAPTOP").is_some() {
        (1024, 700)
    } else if astro {
        (1848, 672)
    } else {
        (1440, 900)
    };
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
    crate::i18n::install_fonts(&ctx, "en");

    let cache_dir = out_dir.join("_cache");
    let work_demo = out_dir.join("_demo_work");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let _ = std::fs::remove_dir_all(&work_demo);
    std::fs::create_dir_all(&work_demo).unwrap();
    for entry in (!astro)
        .then(|| std::fs::read_dir(&demo_dir).expect("missing demo_shoot dir"))
        .into_iter()
        .flatten()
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
        let sample_pos = Pos2::new(width as f32 * 0.43, height as f32 * 0.4);
        for frame in 0..warmup_frames {
            sim_time += 0.15;
            let raw_input = RawInput {
                time: Some(sim_time),
                events: match file_name {
                    "11_develop_eyedropper.png" | "12_compose_eyedropper.png" => {
                        vec![Event::PointerMoved(sample_pos)]
                    }
                    "13_color_picker.png" if frame < 2 => vec![Event::PointerButton {
                        pos: sample_pos,
                        button: egui::PointerButton::Secondary,
                        pressed: frame == 0,
                        modifiers: Modifiers::NONE,
                    }],
                    "13_color_picker.png" => Vec::new(),
                    _ => vec![Event::PointerGone],
                },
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

    if astro {
        app.capture_astro_page(&ctx, &work_demo, render_and_save);
        return;
    }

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
    app.canvas.tool = crate::develop_panel::ActiveCanvasTool::WbEyedropper;
    render_and_save(&mut app, "11_develop_eyedropper.png", 4);
    app.canvas.tool = crate::develop_panel::ActiveCanvasTool::PanZoom;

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
    if app.entries.len() >= 3 {
        let selection = app.selected_paths.clone();
        app.selected_paths = app.entries.iter().take(3).map(|p| p.path.clone()).collect();
        app.start_bursts(&ctx);
        let deadline = Instant::now() + Duration::from_secs(60);
        while !app.bursts.ready() && Instant::now() < deadline {
            render_and_save(&mut app, "09_bursts.png", 3);
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(app.bursts.ready());
        render_and_save(&mut app, "09_bursts.png", 3);
        app.bursts = Default::default();
        app.copy_paste_dialog
            .open_sync(app.clipboard_mask, 2, tr("selected photos").into());
        let deadline = Instant::now() + Duration::from_secs(90);
        while !app.sync_review.as_ref().is_some_and(|r| r.ready()) && Instant::now() < deadline {
            render_and_save(&mut app, "10_sync.png", 3);
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(app.sync_review.as_ref().is_some_and(|r| r.ready()));
        render_and_save(&mut app, "10_sync.png", 3);
        app.copy_paste_dialog.open = false;
        app.sync_review = None;
        app.selected_paths = selection;
    }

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

    app.set_mode(WorkspaceMode::Compose, &ctx);
    render_and_save(&mut app, "08_compose_view.png", 4);
    app.compose.active_tool = crate::compose_view::ComposeTool::Eyedropper;
    render_and_save(&mut app, "12_compose_eyedropper.png", 3);
    render_and_save(&mut app, "13_color_picker.png", 5);

    let _ = std::fs::remove_dir_all(&cache_dir);
    let _ = std::fs::remove_dir_all(&work_demo);
    let _ = std::fs::remove_dir_all(out_dir.join("_presets"));
}

fn frame_with_input(app: &mut RawrApp, ctx: &Context, events: Vec<Event>) -> Vec<ClippedShape> {
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            events,
            ..Default::default()
        },
        |ui| app.frame(ui),
    );
    output.textures_delta.clear();
    output.shapes
}

fn click_at(app: &mut RawrApp, ctx: &Context, pos: Pos2) {
    for pressed in [true, false] {
        frame_with_input(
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
fn library_photo_click_keeps_grid_position_and_keyboard_navigation_still_follows() {
    test_app("grid_click", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        for i in 0..48 {
            std::fs::write(folder.join(format!("photo_{i:02}.jpg")), []).unwrap();
        }
        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Library;
        app.library_view_state.restore_scroll = Some(580.);
        frame_with_input(app, &ctx, vec![]);
        let shapes = frame_with_input(app, &ctx, vec![]);
        let offset = app.library_view_state.grid_scroll;
        assert!(offset > 0.);
        let (name, pos) = shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text().starts_with("photo_") => {
                    let pos = t.pos + vec2(20., 60.);
                    s.clip_rect.contains(pos).then_some((t.galley.text(), pos))
                }
                _ => None,
            })
            .expect("visible thumbnail near the top of the grid");
        let clicked = folder.join(name);
        assert_ne!(app.selected.as_ref(), Some(&clicked));
        click_at(app, &ctx, pos);
        frame_with_input(app, &ctx, vec![]);
        assert_eq!(app.selected.as_ref(), Some(&clicked));
        assert_eq!(app.library_view_state.grid_scroll, offset);

        app.step(true, &ctx);
        frame_with_input(app, &ctx, vec![]);
        assert_ne!(app.library_view_state.grid_scroll, offset);
    });
}

#[test]
fn develop_tools_switch_tabs_and_keep_the_canvas_tool() {
    use crate::develop_panel::ActiveCanvasTool;

    test_app("develop_tools", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        app.mode = WorkspaceMode::Develop;
        frame_with_input(app, &ctx, vec![]);
        let shapes = frame_with_input(app, &ctx, vec![]);
        let strip = shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Rect(r)
                    if r.rect.top() > TOP_HEIGHT
                        && r.corner_radius == egui::CornerRadius::same(7)
                        && r.fill == Color32::from_rgb(28, 30, 34) =>
                {
                    Some(r.rect)
                }
                _ => None,
            })
            .expect("tool strip");
        let tool = |index: usize| {
            strip.left_center() + vec2(strip.width() * (index as f32 + 0.5) / 6., 0.)
        };
        click_at(app, &ctx, tool(1));
        assert_eq!(app.develop_state.active_tab, DevelopTab::Heal);
        assert!(matches!(app.canvas.tool, ActiveCanvasTool::SpotHeal { .. }));
        click_at(app, &ctx, tool(3));
        assert_eq!(app.develop_state.active_tab, DevelopTab::Masks);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::MaskLinear(0));
        assert_eq!(app.overlays.selected_mask_overlay, Some(0));
        let shapes = frame_with_input(app, &ctx, vec![]);
        assert!(shapes.iter().any(|s| matches!(&s.shape, Shape::Circle(c)
            if c.fill == theme::ACCENT_COPPER && c.center.distance(tool(3)) < 0.1)));
        let edit = shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == tr("Edit") && t.pos.x > strip.left() => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                _ => None,
            })
            .expect("Edit tab");
        click_at(app, &ctx, edit);
        assert_eq!(app.develop_state.active_tab, DevelopTab::Edit);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);
        assert_eq!(app.overlays.selected_mask_overlay, None);
    });
}

#[test]
fn basic_fits_above_the_filmstrip_at_laptop_height() {
    test_app("basic_filmstrip", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        app.mode = WorkspaceMode::Develop;
        // Keep the filmstrip visible with an empty, filtered catalog.
        app.filter.min_rating = 1;
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024., 700.))),
                ..Default::default()
            },
            |ui| app.frame(ui),
        );
        output.textures_delta.clear();
        let label = |name| {
            output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == tr(name) && t.pos.x > 650. => {
                        let rect = t.galley.rect.translate(t.pos.to_vec2());
                        assert!(
                            s.clip_rect.contains_rect(rect),
                            "{name} at {rect:?}, clip {:?}",
                            s.clip_rect
                        );
                        Some(rect)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing {name}"))
        };
        let footer = label("Reset");
        assert!(footer.bottom() <= 700. - 120.);
        assert!(label("Histogram").bottom() < label("Basic").top());
        assert!(label("Saturation").bottom() < footer.top());
    });
}

#[test]
fn f5_restores_top_bar_and_vector_toggles_restore_and_save_each_panel() {
    test_app("panel_icons", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.config_dir = Some(folder.to_owned());
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 48)));
        app.mode = WorkspaceMode::Develop;
        app.show_left_panel = false;
        app.show_right_panel = false;
        app.show_filmstrip = false;
        app.show_top_bar = false;

        frame_with_input(app, &ctx, vec![]);
        let viewport = app.last_viewport_rect.unwrap();
        assert_eq!(viewport, ctx.content_rect().shrink(1.), "no edge rails");

        frame_with_input(
            app,
            &ctx,
            vec![Event::Key {
                key: egui::Key::F5,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(app.show_top_bar);
        let mut icons = frame_with_input(app, &ctx, vec![])
            .into_iter()
            .filter_map(|s| match s.shape {
                Shape::Rect(r) if r.rect.top() < TOP_HEIGHT && r.rect.size() == vec2(16., 14.) => {
                    Some(r.rect.center())
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        icons.sort_by(|a, b| a.x.total_cmp(&b.x));
        assert_eq!(icons.len(), 3);
        click_at(app, &ctx, icons[0]);
        assert!(app.show_left_panel && !app.show_filmstrip && !app.show_right_panel);
        click_at(app, &ctx, icons[1]);
        assert!(app.show_left_panel && app.show_filmstrip && !app.show_right_panel);
        click_at(app, &ctx, icons[2]);
        assert!(app.show_left_panel && app.show_filmstrip && app.show_right_panel);
        let prefs = rawr_platform::AppPreferences::load(folder);
        assert!(prefs.show_left_panel && prefs.show_filmstrip && prefs.show_right_panel);
        for pos in icons {
            click_at(app, &ctx, pos);
        }
        let prefs = rawr_platform::AppPreferences::load(folder);
        assert!(!prefs.show_left_panel && !prefs.show_filmstrip && !prefs.show_right_panel);
    });
}

#[test]
fn studio_opens_secondary_workspaces_and_keeps_the_selection_visible() {
    test_app("studio_menu", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.mode = WorkspaceMode::Develop;
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 48)));
        let position = |shapes: &[ClippedShape], label: &str| {
            shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == label => {
                        Some(t.pos + t.galley.rect.center().to_vec2())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing {label}"))
        };
        let shapes = frame_with_input(app, &ctx, vec![]);
        click_at(app, &ctx, position(&shapes, "Studio"));
        let menu = frame_with_input(app, &ctx, vec![]);
        for label in [
            "Compare",
            "C",
            "Survey",
            "N",
            "People",
            "Map",
            "Print",
            "Book",
            "Slideshow",
        ] {
            assert!(position(&menu, label).y > TOP_HEIGHT);
        }
        click_at(app, &ctx, position(&menu, "Compare"));
        assert_eq!(app.mode, WorkspaceMode::Compare);
        let shapes = frame_with_input(app, &ctx, vec![]);
        assert_top_bar(&shapes, 1280., app.mode);
        click_at(app, &ctx, position(&shapes, "Library"));
        assert_eq!(app.mode, WorkspaceMode::Library);
    });
}

#[test]
#[cfg(not(target_os = "macos"))]
fn export_action_is_disabled_until_a_photo_is_available() {
    test_app("export_action", |app, _| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let shapes = frame_with_input(app, &ctx, vec![]);
        let pos = shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.pos.y < TOP_HEIGHT && t.galley.text() == "Export" => {
                    Some(t.pos + t.galley.rect.center().to_vec2())
                }
                _ => None,
            })
            .expect("Export action");
        click_at(app, &ctx, pos);
        assert!(!app.export.open);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 48)));
        // egui resolves pointer hits against the previous frame's enabled widgets.
        let enabled = frame_with_input(app, &ctx, vec![Event::PointerGone]);
        assert!(enabled.iter().any(|s| {
            matches!(&s.shape, Shape::Rect(r) if r.rect.contains(pos) && r.fill == theme::ACCENT_COPPER)
        }));
        let shapes = frame_with_input(app, &ctx, vec![Event::PointerMoved(pos)]);
        assert!(shapes.iter().any(|s| {
            matches!(&s.shape, Shape::Rect(r) if r.rect.contains(pos) && r.fill == theme::ACCENT_COPPER_HOVER)
        }));
        click_at(app, &ctx, pos);
        assert!(app.export.open);
    });
}

#[test]
fn develop_hud_proof_and_speed_edit_pills_stack_with_clearance() {
    test_app("develop_pills", |app, _| {
        app.mode = WorkspaceMode::Develop;
        let mut image = generate_synthetic_bayer_raw(96, 64);
        image.metadata.display_name = "long filename ".repeat(20);
        app.decoded = Some(Arc::new(image));
        app.canvas.hud = true;
        app.soft_proof_target = crate::app::types::SoftProofTarget::CustomIcc("studio.icc".into());
        app.soft_proof_simulate_paper_ink = true;
        app.gamut_warning = true;
        app.speed_edit.toast_text = Some("Exposure +0.30 EV".into());
        app.speed_edit.toast_until = Some(Instant::now() + Duration::from_secs(60));

        for size in [vec2(1024., 700.), vec2(1440., 900.)] {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.frame(ui));
            output.textures_delta.clear();
            let viewport = app.last_viewport_rect.unwrap();
            let mut pills = output
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Rect(r)
                        if r.fill == Color32::from_rgba_unmultiplied(18, 19, 22, 224) =>
                    {
                        Some(r)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            pills.sort_by(|a, b| a.rect.top().total_cmp(&b.rect.top()));
            assert_eq!(pills.len(), 3);
            assert!(pills.iter().all(|p| viewport.contains_rect(p.rect)));
            assert!(
                pills
                    .windows(2)
                    .all(|p| p[0].rect.bottom() < p[1].rect.top())
            );
            assert_eq!(pills[0].stroke.color, theme::ACCENT_COPPER);
            assert_eq!(pills[1].stroke.color, theme::ACCENT_COPPER);
            assert_eq!(pills[2].stroke.color, theme::BORDER_HAIRLINE);
            assert_eq!(pills[2].rect.center().x, viewport.center().x);
        }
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
                    if rect.center().y < TOP_HEIGHT {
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
