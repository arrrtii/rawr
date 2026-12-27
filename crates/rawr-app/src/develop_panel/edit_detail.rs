//! Edit tab Section 6 (`Detail`: Sharpening, Denoise, AI / Deep Denoise model
//! selector, AI Super Resolution 2x, and cached AI enhancement layer cards).

use super::sections::{draw_inline_pill, studio_section};
use super::state::{DevelopPanelOutput, DevelopPanelState, DevelopTab};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, Stroke, Ui};
use rawr_ai::{AiModelKind, DenoiseModelId, ModelManager};
use rawr_core::{EditRecipe, SidecarDocument};

pub(super) fn render_detail_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    sidecar: &SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    // 6. DETAIL
    if studio_section(
        ui,
        state,
        "DETAIL",
        tr("Detail"),
        false,
        Some(recipe.detail != Default::default()),
        |ui, state| {
            let specs: [(&str, f32, f32); 4] = [
                (tr("Sharpen Amount"), 0.0, 150.0),
                (tr("Sharpen Masking"), 0.0, 100.0),
                (tr("Luminance Denoise"), 0.0, 100.0),
                (tr("Chroma Denoise"), 0.0, 100.0),
            ];
            let fields: [&mut f32; 4] = [
                &mut recipe.detail.sharpen_amount,
                &mut recipe.detail.sharpen_masking,
                &mut recipe.detail.denoise_luma,
                &mut recipe.detail.denoise_chroma,
            ];
            for ((label, lo, hi), field) in specs.into_iter().zip(fields) {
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

            render_ai_denoise_controls(ui, state, out);
            render_ai_denoise_layer_card(ui, sidecar, out);
            render_super_res_layer_card(ui, sidecar, out);
            render_onnx_models_shortcut(ui, state);
        },
    ) {
        recipe.detail = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

fn render_ai_denoise_controls(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    out: &mut DevelopPanelOutput,
) {
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);
    state.ensure_model_status_cache();
    let selected_denoise = state.selected_denoise_model;
    let selected_spec = ModelManager::denoise_spec(selected_denoise);
    let resolved_denoise_spec = if ModelManager::onnx_feature_enabled() {
        state
            .cached_resolved_denoise_id(selected_denoise, state.active_photo_is_bayer)
            .and_then(ModelManager::denoise_spec)
    } else {
        None
    };
    let selected_is_missing =
        selected_spec.is_some() && !state.cached_is_denoise_installed(selected_denoise);
    let selected_needs_bayer = selected_spec
        .as_ref()
        .is_some_and(|s| s.requires_bayer && !state.active_photo_is_bayer);
    let active_dl = state.active_download;
    let this_denoise_dl = active_dl.filter(|dl| {
        selected_spec.is_some() && dl.denoise_model == Some(selected_denoise)
            || (selected_denoise == DenoiseModelId::Auto && dl.kind == AiModelKind::NeuralDenoise)
    });

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("AI / DEEP DENOISE"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let (pill_text, pill_bg, pill_fg) = if selected_is_missing {
                (
                    tr("Not Installed").to_owned(),
                    Color32::from_rgb(120, 68, 18),
                    Color32::from_rgb(253, 224, 71),
                )
            } else if selected_needs_bayer {
                (
                    tr("Bayer RAW Only").to_owned(),
                    Color32::from_rgb(120, 68, 18),
                    Color32::from_rgb(253, 224, 71),
                )
            } else if let Some(spec) = &resolved_denoise_spec {
                (
                    format!("{} (ONNX)", tr(spec.id.label())),
                    Color32::from_rgb(24, 96, 52),
                    Color32::from_rgb(134, 239, 172),
                )
            } else {
                (
                    tr("Built-in NLM").to_owned(),
                    theme::BG_CONTROL,
                    theme::TEXT_MUTED,
                )
            };
            draw_inline_pill(ui, &pill_text, pill_bg, pill_fg);
        });
    });

    // Denoise Model selector dropdown
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("Model"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let combo_w = (ui.available_width() - 4.0).max(160.0);
        let auto_resolved_id =
            state.cached_resolved_denoise_id(DenoiseModelId::Auto, state.active_photo_is_bayer);
        let denoise_installed: Vec<(DenoiseModelId, bool)> = DenoiseModelId::ALL_OPTIONS
            .iter()
            .map(|&id| (id, state.cached_is_denoise_installed(id)))
            .collect();
        egui::ComboBox::from_id_salt("rawr_denoise_model_selector")
            .width(combo_w)
            .selected_text(tr(state.selected_denoise_model.label()))
            .show_ui(ui, |ui| {
                for &(id, is_installed) in &denoise_installed {
                    let suffix = match id {
                        DenoiseModelId::Auto => {
                            if let Some(resolved_id) = auto_resolved_id {
                                format!("-> {}", tr(resolved_id.label()))
                            } else {
                                tr("-> Built-in NLM").to_owned()
                            }
                        }
                        DenoiseModelId::BuiltinNlm => tr("Offline").to_owned(),
                        other => {
                            let badge = tr(other.badge());
                            if is_installed {
                                tr_format!("{0} | Ready", badge)
                            } else if let Some(spec) = ModelManager::denoise_spec(other) {
                                format!("{} | ~{} MB", badge, spec.approx_size_mb)
                            } else {
                                badge.to_owned()
                            }
                        }
                    };
                    let label = format!("{}   [{}]", tr(id.label()), suffix);
                    let resp = ui.selectable_value(
                        &mut state.selected_denoise_model,
                        id,
                        egui::RichText::new(label).size(11.0),
                    );
                    if let Some(spec) = ModelManager::denoise_spec(id) {
                        resp.on_hover_text(tr_format!(
                            "{0}\nLicense: {1} | ~{2} MB",
                            tr(&spec.description),
                            spec.license,
                            spec.approx_size_mb
                        ));
                    }
                }
            });
    });

    // Inline download progress or quick install/manage bar for the chosen denoise model
    if let Some(dl) = this_denoise_dl {
        let approx_mb = dl
            .denoise_model
            .and_then(ModelManager::denoise_spec)
            .map(|s| s.approx_size_mb as f64)
            .unwrap_or(21.0)
            .max(1.0);
        let dl_mb = dl.bytes_downloaded as f64 / (1024.0 * 1024.0);
        let (frac, bar_text) = match dl.total_bytes.filter(|&t| t > 0) {
            Some(total) => {
                let total_mb = total as f64 / (1024.0 * 1024.0);
                (
                    (dl.bytes_downloaded as f32 / total as f32).clamp(0.0, 1.0),
                    format!("{dl_mb:.1} / {total_mb:.1} MB"),
                )
            }
            None => (
                ((dl_mb / approx_mb) as f32).clamp(0.0, 0.99),
                format!("{dl_mb:.1} MB"),
            ),
        };
        ui.horizontal(|ui| {
            ui.add(
                egui::ProgressBar::new(frac)
                    .text(bar_text)
                    .desired_width((ui.available_width() - 62.0).max(80.0))
                    .desired_height(16.0),
            );
            if ui.add(egui::Button::new(tr("Cancel")).small()).clicked() {
                out.cancel_ai_download = true;
            }
        });
    } else if let Some(spec) = &selected_spec {
        let installed = state.cached_is_denoise_installed(spec.id);
        let can_edit = active_dl.is_none();
        ui.horizontal_wrapped(|ui| {
            if installed {
                let size_txt = state
                    .cached_denoise_size_bytes(spec.id)
                    .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| format!("~{} MB", spec.approx_size_mb));
                ui.label(
                    egui::RichText::new(format!("{} | {}", spec.license, size_txt))
                        .size(9.5)
                        .color(theme::TEXT_MUTED),
                );
                if ui
                    .add_enabled(
                        can_edit,
                        egui::Button::new(egui::RichText::new(tr("Replace...")).size(9.5)).small(),
                    )
                    .clicked()
                {
                    out.import_denoise_model = Some(spec.id);
                    state.invalidate_model_status_cache();
                }
                if ui
                    .add_enabled(
                        can_edit,
                        egui::Button::new(egui::RichText::new(tr("Delete")).size(9.5)).small(),
                    )
                    .clicked()
                {
                    out.delete_denoise_model = Some(spec.id);
                    state.invalidate_model_status_cache();
                }
            } else {
                if ui
                    .add_enabled(
                        can_edit,
                        egui::Button::new(
                            egui::RichText::new(tr_format!(
                                "Download {0} (~{1} MB)",
                                tr(spec.id.label()),
                                spec.approx_size_mb
                            ))
                            .size(10.0)
                            .color(Color32::WHITE),
                        )
                        .small()
                        .fill(theme::ACCENT_INDIGO),
                    )
                    .on_hover_text(tr(&spec.description))
                    .clicked()
                {
                    out.download_denoise_model = Some(spec.id);
                }
                if ui
                    .add_enabled(
                        can_edit,
                        egui::Button::new(egui::RichText::new(tr("Import...")).size(10.0)).small(),
                    )
                    .on_hover_text(tr(
                        "Import an existing local .onnx file for this denoise model",
                    ))
                    .clicked()
                {
                    out.import_denoise_model = Some(spec.id);
                    state.invalidate_model_status_cache();
                }
            }
        });
        if selected_needs_bayer {
            ui.label(
            egui::RichText::new(
                tr("This photo is already demosaiced or X-Trans - pick Auto, TreeNet RAW Standard, or Okeinla Linear."),
            )
            .size(9.5)
            .color(Color32::from_rgb(253, 224, 71)),
        );
        }
    } else if selected_denoise == DenoiseModelId::Auto && active_dl.is_none() {
        let recommended = if state.active_photo_is_bayer {
            DenoiseModelId::RawNindBayer
        } else {
            DenoiseModelId::RawForgeTreeNet
        };
        if !state.cached_is_denoise_installed(recommended)
            && let Some(rec_spec) = ModelManager::denoise_spec(recommended)
        {
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(tr_format!(
                                "Recommended: Download {0} (~{1} MB) ->",
                                tr(recommended.label()),
                                rec_spec.approx_size_mb
                            ))
                            .size(10.0)
                            .color(Color32::from_rgb(165, 180, 252)),
                        )
                        .frame(false),
                    )
                    .on_hover_text(tr(&rec_spec.description))
                    .clicked()
                {
                    out.download_denoise_model = Some(recommended);
                }
            });
        }
    }

    let mut strength_pct = state.ai_denoise_strength * 100.0;
    let r = widgets::darkroom_slider(
        ui,
        tr("AI Denoise Strength"),
        &mut strength_pct,
        0.0..=100.0,
        55.0,
        0,
        "%",
        TrackStyle::Neutral,
    );
    if r.changed {
        state.ai_denoise_strength = (strength_pct * 0.01).clamp(0.0, 1.0);
    }
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        let busy = state.ai_busy_label.is_some();
        let can_run_denoise = !busy && !selected_is_missing && !selected_needs_bayer;
        let denoise_tooltip = if selected_is_missing {
            tr("Download or import the selected model first (or switch Model to Auto / Built-in NLM)").to_owned()
        } else if selected_needs_bayer {
            tr("Selected model requires an un-demosaiced Bayer RAW photo - switch to TreeNet RAW or Okeinla Linear").to_owned()
        } else if let Some(spec) = &resolved_denoise_spec {
            tr_format!(
                "Runs ONNX {0} neural denoising on the active RAW image while preserving all edits",
                spec.name
            )
        } else {
            tr("Runs edge-preserving offline Built-in NLM denoising on the active RAW image while preserving all edits").to_owned()
        };
        if ui
            .add_enabled(
                can_run_denoise,
                egui::Button::new(
                    egui::RichText::new(tr("Run AI Denoise"))
                        .size(11.0)
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO),
            )
            .on_hover_text(denoise_tooltip)
            .clicked()
        {
            out.run_ai_denoise = Some(state.ai_denoise_strength);
        }
        if ui
            .add_enabled(
                !busy,
                egui::Button::new(egui::RichText::new(tr("AI Super Resolution (2x)")).size(11.0)),
            )
            .on_hover_text(
                tr("Upscale the active photo 2x using local AI Super Resolution (Real-ESRGAN ONNX / Lanczos3 fallback)"),
            )
            .clicked()
        {
            out.run_super_resolution = true;
        }
        if let Some(status) = &state.ai_busy_label {
            ui.spinner();
            ui.add(
                egui::Label::new(
                    egui::RichText::new(status)
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                )
                .truncate(),
            );
            if state.ai_can_cancel
                && ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(tr("Cancel"))
                                .size(10.5)
                                .color(Color32::from_rgb(248, 113, 113)),
                        )
                        .fill(theme::BG_CONTROL),
                    )
                    .on_hover_text(tr("Cancel the in-progress AI Denoise job"))
                    .clicked()
            {
                out.cancel_ai_job = true;
            }
        }
    });
}

fn render_ai_denoise_layer_card(
    ui: &mut Ui,
    sidecar: &SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    if sidecar.ai_enhance.denoise_cache_file.is_some() {
        ui.add_space(4.0);
        let mut enabled = sidecar.ai_enhance.denoise_enabled;
        let model_name = sidecar
            .ai_enhance
            .denoise_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(tr("Cached"));
        let cached_pct = (sidecar.ai_enhance.denoise_strength * 100.0)
            .round()
            .clamp(0.0, 100.0) as i32;
        let layer_label = tr_format!(
            "AI Denoise Layer ({0} | {1}%)",
            crate::i18n::engine_label(model_name),
            cached_pct
        );
        let frame_stroke = if enabled {
            Stroke::new(1.0, Color32::from_rgb(34, 132, 74))
        } else {
            Stroke::new(1.0, theme::BORDER_HAIRLINE)
        };
        let label_color = if enabled {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(7, 5))
        .stroke(frame_stroke)
        .show(ui, |ui| {
            if ui
                .checkbox(
                    &mut enabled,
                    egui::RichText::new(layer_label)
                        .size(10.5)
                        .color(label_color),
                )
                .on_hover_text(tr("Toggle non-destructive cached AI Denoise layer on/off"))
                .changed()
            {
                out.toggle_ai_denoise_layer = Some(enabled);
            }
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(tr("Save .DNG..."))
                                .size(10.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .small(),
                    )
                    .on_hover_text(
                        tr("Export this AI-enhanced linear RAW image as a standard 16-bit Linear DNG"),
                    )
                    .clicked()
                {
                    out.save_enhanced_dng_requested = true;
                }
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(tr("Clear"))
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        )
                        .small(),
                    )
                    .on_hover_text(
                        tr("Remove cached AI Denoise layer and revert to original RAW"),
                    )
                    .clicked()
                {
                    out.clear_ai_denoise_layer = true;
                }
            });
        });
    }
}

fn render_super_res_layer_card(
    ui: &mut Ui,
    sidecar: &SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    if sidecar.ai_enhance.super_res_cache_file.is_some() {
        ui.add_space(4.0);
        let mut enabled = sidecar.ai_enhance.super_res_enabled;
        let status_badge = if enabled {
            tr("Super-Res 2x Active")
        } else {
            tr("Super-Res 2x (Bypassed)")
        };
        let frame_stroke = if enabled {
            Stroke::new(1.0, Color32::from_rgb(34, 132, 74))
        } else {
            Stroke::new(1.0, theme::BORDER_HAIRLINE)
        };
        let label_color = if enabled {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(7, 5))
        .stroke(frame_stroke)
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(status_badge)
                    .size(10.5)
                    .strong()
                    .color(label_color),
            );
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                if ui
                    .checkbox(
                        &mut enabled,
                        egui::RichText::new(tr("Enabled"))
                            .size(10.5)
                            .color(label_color),
                    )
                    .on_hover_text(
                        tr("Toggle non-destructive cached AI Super-Resolution 2x layer on/off"),
                    )
                    .changed()
                {
                    out.toggle_ai_super_res_layer = Some(enabled);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(tr("Clear"))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .small(),
                        )
                        .on_hover_text(
                            tr("Remove cached AI Super-Resolution 2x layer and revert to original resolution"),
                        )
                        .clicked()
                    {
                        out.clear_ai_super_res_layer = true;
                    }
                });
            });
        });
    }
}

fn render_onnx_models_shortcut(ui: &mut Ui, state: &mut DevelopPanelState) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let hint_label = tr("Manage all ONNX models (Masks / Depth / SR) ->");
        if ui
            .add(
                egui::Button::new(
                    egui::RichText::new(hint_label)
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                )
                .frame(false),
            )
            .on_hover_text(
                tr("Open Masks -> ONNX Models to manage segmentation, depth, remove, and super-resolution weights"),
            )
            .clicked()
        {
            state.active_tab = DevelopTab::Masks;
            state.open_onnx_drawer_once = true;
        }
    });
}
