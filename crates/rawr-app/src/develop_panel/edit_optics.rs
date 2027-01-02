//! Edit tab optics sections: Lens Blur (AI depth-of-field bokeh) and
//! Lens Corrections (Lensfun / embedded RAW / Adobe `.lcp` profiles and manual overrides).

use super::sections::{draw_inline_pill, studio_section, subsection_label};
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, Ui};
use rawr_core::{EditRecipe, LensProfileSource};
use rawr_optics::{LensDatabase, OpticsMatchInfo, ProfileSourceUsed};
use std::path::Path;

pub(super) fn render_lens_blur_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // 6b. LENS BLUR
    let lens_blur_open =
        recipe.lens_blur.enabled || *active_tool == ActiveCanvasTool::LensBlurFocusPicker;
    if studio_section(
        ui,
        state,
        "LENS_BLUR",
        tr("Lens Blur"),
        lens_blur_open,
        Some(recipe.lens_blur != Default::default()),
        |ui, state| {
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut recipe.lens_blur.enabled, tr("Enable Lens Blur"))
                    .changed()
                {
                    out.changed = true;
                    out.committed = true;
                }
                if state.has_lens_blur_depth {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        draw_inline_pill(
                            ui,
                            tr("AI Depth Ready"),
                            Color32::from_rgb(24, 96, 52),
                            Color32::from_rgb(134, 239, 172),
                        );
                    });
                }
            });

            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                let busy = state.ai_busy_label.is_some();
                let depth_btn = egui::Button::new(
                    egui::RichText::new(tr("Generate AI Depth"))
                        .size(10.5)
                        .color(if !state.has_lens_blur_depth {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        }),
                )
                .small()
                .fill(if !state.has_lens_blur_depth {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add_enabled(!busy, depth_btn)
                    .on_hover_text(tr(
                        "Estimate local AI depth map for optical depth-of-field blur",
                    ))
                    .clicked()
                {
                    out.generate_lens_blur_depth = true;
                }

                let focus_active = *active_tool == ActiveCanvasTool::LensBlurFocusPicker;
                let focus_btn =
                    egui::Button::new(egui::RichText::new(tr("Focus Point")).size(10.5).color(
                        if focus_active {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        },
                    ))
                    .small()
                    .fill(if focus_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                if ui
                    .add(focus_btn)
                    .on_hover_text(tr(
                        "Click the subject on canvas to place the in-focus depth plane",
                    ))
                    .clicked()
                {
                    *active_tool = if focus_active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::LensBlurFocusPicker
                    };
                }
            });

            ui.add_space(3.0);
            let r = widgets::darkroom_slider(
                ui,
                tr("Blur Amount"),
                &mut recipe.lens_blur.blur_amount,
                0.0..=100.0,
                45.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            let mut focal_depth_pct = recipe.lens_blur.focal_depth * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Focal Depth"),
                &mut focal_depth_pct,
                0.0..=100.0,
                50.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                recipe.lens_blur.focal_depth = (focal_depth_pct * 0.01).clamp(0.0, 1.0);
            }
            out.apply_slider(r);

            let mut focal_range_pct = recipe.lens_blur.focal_range * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Focal Range"),
                &mut focal_range_pct,
                2.0..=50.0,
                15.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                recipe.lens_blur.focal_range = (focal_range_pct * 0.01).clamp(0.02, 0.50);
            }
            out.apply_slider(r);

            let r = widgets::darkroom_slider(
                ui,
                tr("Bokeh Boost"),
                &mut recipe.lens_blur.bokeh_boost,
                0.0..=100.0,
                35.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            let mut blades = recipe.lens_blur.blade_count.clamp(5, 9) as f32;
            let r = widgets::darkroom_slider(
                ui,
                tr("Aperture Blades"),
                &mut blades,
                5.0..=9.0,
                7.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            if r.changed {
                recipe.lens_blur.blade_count = blades.round().clamp(5.0, 9.0) as u8;
            }
            out.apply_slider(r);

            if ui
                .checkbox(&mut recipe.lens_blur.visualize_depth, tr("Visualize Depth"))
                .changed()
            {
                out.changed = true;
                out.committed = true;
            }
        },
    ) {
        recipe.lens_blur = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_lens_corrections_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    lens_db: &LensDatabase,
    optics_info: &OpticsMatchInfo,
    out: &mut DevelopPanelOutput,
) {
    // 7. LENS CORRECTIONS
    if studio_section(
        ui,
        state,
        "LENS_CORRECTIONS",
        tr("Lens Corrections"),
        false,
        Some(recipe.optics != Default::default()),
        |ui, state| {
            ui.horizontal(|ui| {
                if ui
                    .checkbox(
                        &mut recipe.optics.enable_lens_profile,
                        tr("Enable Lens Profile"),
                    )
                    .changed()
                {
                    out.changed = true;
                    out.committed = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !recipe.optics.enable_lens_profile {
                        draw_inline_pill(ui, tr("Off"), theme::BG_CONTROL, theme::TEXT_MUTED);
                    } else if optics_info.matched {
                        let (bg, fg) = match optics_info.source {
                            ProfileSourceUsed::EmbeddedRaw => (
                                Color32::from_rgb(20, 78, 102),
                                Color32::from_rgb(125, 211, 252),
                            ),
                            ProfileSourceUsed::AdobeLcp => (
                                Color32::from_rgb(76, 42, 110),
                                Color32::from_rgb(216, 180, 254),
                            ),
                            _ => (
                                Color32::from_rgb(24, 96, 52),
                                Color32::from_rgb(134, 239, 172),
                            ),
                        };
                        draw_inline_pill(ui, tr(optics_info.source.label()), bg, fg);
                    } else if optics_info.skipped_non_raw_auto {
                        ui.scope(|ui| {
                            draw_inline_pill(
                                ui,
                                tr("JPEG/RGB (Auto Off)"),
                                Color32::from_rgb(92, 68, 22),
                                Color32::from_rgb(253, 224, 71),
                            );
                        })
                        .response
                        .on_hover_text(
                            tr("Standard images usually already have in-camera lens corrections baked in. Choose a Profile Source below to force correction."),
                        );
                    } else {
                        draw_inline_pill(ui, tr("No Match"), theme::BG_CONTROL, theme::TEXT_MUTED);
                    }
                });
            });

            // Detected camera + lens profile readout
            if recipe.optics.enable_lens_profile && optics_info.matched {
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(7, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&optics_info.camera_label)
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                            if optics_info.effective_crop > 0.1 {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            egui::RichText::new(tr_format!(
                                                "{0}x crop",
                                                format_args!("{:.2}", optics_info.effective_crop)
                                            ))
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                        );
                                    },
                                );
                            }
                        });
                        ui.label(
                            egui::RichText::new(&optics_info.lens_label)
                                .size(11.0)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                    });
                ui.add_space(3.0);
            }

            // Profile source selector
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("Source"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                egui::ComboBox::from_id_salt("rawr_optics_source_combo")
                    .width((ui.available_width() - 4.0).max(160.0))
                    .selected_text(tr(recipe.optics.profile_source.label()))
                    .show_ui(ui, |ui| {
                        for src in LensProfileSource::ALL {
                            if ui
                                .selectable_value(
                                    &mut recipe.optics.profile_source,
                                    src,
                                    tr(src.label()),
                                )
                                .changed()
                            {
                                out.changed = true;
                                out.committed = true;
                            }
                        }
                    });
            });

            // Component toggles (Distortion, TCA, Vignette, Auto-Scale, optional Defish)
            ui.add_enabled_ui(recipe.optics.enable_lens_profile, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(&mut recipe.optics.correct_distortion, tr("Distortion"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if ui
                        .checkbox(&mut recipe.optics.correct_tca, tr("CA"))
                        .on_hover_text(tr("Correct Transverse Chromatic Aberration (R/B channel alignment)"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if ui
                        .checkbox(&mut recipe.optics.correct_vignette, tr("Vignette"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if ui
                        .checkbox(&mut recipe.optics.auto_scale, tr("Auto-Scale"))
                        .on_hover_text(tr("Automatically crop away blank edges introduced by distortion correction"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if optics_info.is_fisheye
                        && ui
                            .checkbox(&mut recipe.optics.defish_projection, tr("Defish"))
                            .on_hover_text(tr("Reproject fisheye optics into rectilinear geometry"))
                            .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });

            // Custom Adobe .lcp row when selected or active
            if recipe.optics.profile_source == LensProfileSource::CustomLcp
                || recipe.optics.custom_lcp_path.is_some()
            {
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new(tr("Load .lcp...")).small())
                        .on_hover_text(tr(
                            "Load a user-supplied Adobe Lens Correction Profile (.lcp)",
                        ))
                        .clicked()
                    {
                        out.load_lcp_file_requested = true;
                    }
                    if let Some(p) = &recipe.optics.custom_lcp_path {
                        let fname = Path::new(p)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| p.clone());
                        ui.label(
                            egui::RichText::new(fname)
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        if ui.add(egui::Button::new("x").small()).clicked() {
                            out.clear_lcp_file_requested = true;
                        }
                    }
                });
            }

            // Expandable Manual Camera & Lens Override Picker (covers adapted / vintage / unknown combos)
            let has_override =
                recipe.optics.camera_override.is_some() || recipe.optics.lens_override.is_some();
            ui.horizontal(|ui| {
                let toggle_label = if state.show_manual_profile_picker {
                    tr("v Camera / Lens Override")
                } else if has_override {
                    tr("> Camera / Lens Override (Active)")
                } else {
                    tr("> Choose Camera / Lens Manually...")
                };
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(toggle_label).size(10.5).color(
                            if has_override {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::TEXT_MUTED
                            },
                        ))
                        .frame(false),
                    )
                    .clicked()
                {
                    state.show_manual_profile_picker = !state.show_manual_profile_picker;
                }
                if has_override
                    && ui
                        .add(egui::Button::new(tr("Reset Auto")).small())
                        .clicked()
                {
                    recipe.optics.camera_override = None;
                    recipe.optics.lens_override = None;
                    out.changed = true;
                    out.committed = true;
                }
            });

            if state.show_manual_profile_picker {
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        // Camera search + selector
                        ui.label(
                            egui::RichText::new(tr("Camera Body"))
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut state.lens_camera_search)
                                .hint_text(tr("Filter cameras (e.g. Sony A7, Canon R5, X-T5)..."))
                                .desired_width(f32::INFINITY),
                        );
                        let cam_query = state.lens_camera_search.trim().to_ascii_lowercase();
                        let selected_cam_label = recipe
                            .optics
                            .camera_override
                            .as_deref()
                            .and_then(|k| lens_db.camera_entries().iter().find(|c| c.key == k))
                            .map(|c| format!("{} ({:.2}x)", c.display_name, c.crop_factor))
                            .unwrap_or_else(|| tr("Auto (EXIF)").to_owned());
                        egui::ComboBox::from_id_salt("rawr_manual_camera_combo")
                            .width(ui.available_width())
                            .selected_text(selected_cam_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_value(
                                        &mut recipe.optics.camera_override,
                                        None,
                                        tr("Auto (EXIF)"),
                                    )
                                    .changed()
                                {
                                    out.changed = true;
                                    out.committed = true;
                                }
                                let mut shown = 0usize;
                                for cam in lens_db.camera_entries() {
                                    if !cam_query.is_empty()
                                        && !cam
                                            .display_name
                                            .to_ascii_lowercase()
                                            .contains(&cam_query)
                                    {
                                        continue;
                                    }
                                    let label =
                                        format!("{} ({:.2}x)", cam.display_name, cam.crop_factor);
                                    if ui
                                        .selectable_value(
                                            &mut recipe.optics.camera_override,
                                            Some(cam.key.clone()),
                                            label,
                                        )
                                        .changed()
                                    {
                                        out.changed = true;
                                        out.committed = true;
                                    }
                                    shown += 1;
                                    if shown >= 40 {
                                        break;
                                    }
                                }
                            });

                        ui.add_space(4.0);

                        // Lens search + selector
                        ui.label(
                            egui::RichText::new(tr("Lens Model"))
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut state.lens_model_search)
                                .hint_text(tr("Filter lenses (e.g. 24-70, Sigma 35, XF 23)..."))
                                .desired_width(f32::INFINITY),
                        );
                        let lens_query = state.lens_model_search.trim().to_ascii_lowercase();
                        let selected_lens_label = recipe
                            .optics
                            .lens_override
                            .as_deref()
                            .and_then(|k| lens_db.lens_entries().iter().find(|l| l.key == k))
                            .map(|l| l.display_name.clone())
                            .unwrap_or_else(|| tr("Auto (EXIF)").to_owned());
                        egui::ComboBox::from_id_salt("rawr_manual_lens_combo")
                            .width(ui.available_width())
                            .selected_text(selected_lens_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_value(
                                        &mut recipe.optics.lens_override,
                                        None,
                                        tr("Auto (EXIF)"),
                                    )
                                    .changed()
                                {
                                    out.changed = true;
                                    out.committed = true;
                                }
                                let mut shown = 0usize;
                                for lens in lens_db.lens_entries() {
                                    if !lens_query.is_empty()
                                        && !lens
                                            .display_name
                                            .to_ascii_lowercase()
                                            .contains(&lens_query)
                                    {
                                        continue;
                                    }
                                    let label = if let Some(m) = lens.mounts.first() {
                                        format!("{} [{}]", lens.display_name, m)
                                    } else {
                                        lens.display_name.clone()
                                    };
                                    if ui
                                        .selectable_value(
                                            &mut recipe.optics.lens_override,
                                            Some(lens.key.clone()),
                                            label,
                                        )
                                        .changed()
                                    {
                                        out.changed = true;
                                        out.committed = true;
                                    }
                                    shown += 1;
                                    if shown >= 40 {
                                        break;
                                    }
                                }
                            });
                    });
            }

            ui.add_space(3.0);
            subsection_label(ui, tr("MANUAL FINE-TUNE"));

            for (label, field, lo, hi) in [
                (
                    tr("Distortion"),
                    &mut recipe.optics.distortion,
                    -100.0,
                    100.0,
                ),
                (
                    tr("Vignette Fix"),
                    &mut recipe.optics.vignette_fix,
                    -100.0,
                    100.0,
                ),
                (tr("TCA Red"), &mut recipe.optics.ca_red, -100.0, 100.0),
                (tr("TCA Blue"), &mut recipe.optics.ca_blue, -100.0, 100.0),
                (
                    tr("Defringe Purple"),
                    &mut recipe.optics.defringe_purple,
                    0.0,
                    100.0,
                ),
                (
                    tr("Defringe Green"),
                    &mut recipe.optics.defringe_green,
                    0.0,
                    100.0,
                ),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    lo..=hi,
                    0.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }

            ui.add_space(4.0);
            ui.separator();
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        !state.lensfun_updating,
                        egui::Button::new(if state.lensfun_updating {
                            tr("Updating DB...")
                        } else {
                            tr("Update Lensfun DB")
                        })
                        .small(),
                    )
                    .on_hover_text(
                        tr("Download the latest community Lensfun camera/lens XML database from GitHub"),
                    )
                    .clicked()
                {
                    out.update_lensfun_db_requested = true;
                }
                if ui
                    .add(egui::Button::new(tr("Import XML / .lcp...")).small())
                    .on_hover_text(
                        tr("Import a custom Lensfun .xml or Adobe .lcp lens profile into rawr"),
                    )
                    .clicked()
                {
                    out.load_lensfun_dir_requested = true;
                }
            });
            let lcp_suffix = if lens_db.lcp_count() > 0 {
                format!(" | {} .lcp", lens_db.lcp_count())
            } else {
                String::new()
            };
            ui.label(
                egui::RichText::new(tr_format!(
                    "Database: {0} cameras | {1} lenses{2} (Lensfun CC-BY-SA-3.0)",
                    lens_db.camera_count(),
                    lens_db.lens_count(),
                    lcp_suffix
                ))
                .size(9.5)
                .color(theme::TEXT_MUTED),
            );
        },
    ) {
        recipe.optics = Default::default();
        out.changed = true;
        out.committed = true;
    }
}
