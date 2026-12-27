//! Collapsible ONNX Models manager drawer inside the Masks tab: Standard vs
//! NVIDIA CUDA tier switcher, batch mask downloads, individual weight management,
//! and optional Generative Fill packs.

use super::sections::draw_inline_pill;
use super::state::{DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Stroke, Ui, Vec2};
use rawr_ai::{AiModelKind, GenerativeFillModelId, HostHardwareSpec, ModelManager, ModelTier};

fn model_tier_description(tier: ModelTier) -> String {
    let models = ModelManager::catalog_for_tier(tier);
    let mut sizes = models.iter().map(|model| model.approx_size_mb);
    let Some(first) = sizes.next() else {
        return tr(tier.label()).to_owned();
    };
    let (min, max) = sizes.fold((first, first), |(min, max), size| {
        (min.min(size), max.max(size))
    });
    match tier {
        ModelTier::Standard => tr_format!(
            "Compact FP16/FP32 models (~{0}-{1} MB) for fast GPU/CPU inference",
            min,
            max
        ),
        ModelTier::NvidiaCuda => tr_format!(
            "Higher-accuracy FP16/FP32 studio models (~{0}-{1} MB) optimized for NVIDIA CUDA / TensorRT-RTX / DirectML",
            min,
            max
        ),
    }
}

pub(super) fn render_onnx_models_drawer(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    out: &mut DevelopPanelOutput,
) {
    state.ensure_model_status_cache();
    let installed_count = state.cached_ready_capability_count();
    let drawer_title = if state.active_download.is_some() {
        tr("ONNX Models (Downloading...)").to_owned()
    } else if installed_count > 0 {
        tr_format!(
            "ONNX Models ({0}/{1} Ready)",
            installed_count,
            AiModelKind::ALL.len()
        )
    } else {
        tr("ONNX Models").to_owned()
    };
    let mut header = egui::CollapsingHeader::new(
        egui::RichText::new(drawer_title)
            .size(10.5)
            .color(theme::TEXT_MUTED),
    )
    .id_salt("rawr_onnx_models_drawer")
    .default_open(false);
    if state.open_onnx_drawer_once {
        header = header.open(Some(true));
        state.open_onnx_drawer_once = false;
    }
    header.show_unindented(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        // Segmented tier toggle: Standard (Compact) | NVIDIA CUDA (HQ / FP16) + compact Refresh
        egui::Frame::new()
            .fill(theme::BG_CANVAS)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(2))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                let total_w = ui.available_width();
                let gap = 3.0;
                let refresh_w = 42.0;
                let tier_total_w = (total_w - refresh_w - gap * 2.0).max(120.0);
                let left_w = (tier_total_w * 0.44).max(60.0);
                let right_w = (tier_total_w - left_w).max(60.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                    for (tier, btn_w) in [
                        (ModelTier::Standard, left_w),
                        (ModelTier::NvidiaCuda, right_w),
                    ] {
                        let selected = state.model_manager.preferred_tier == tier;
                        let btn = egui::Button::new(
                            egui::RichText::new(tr(tier.label()))
                                .size(10.0)
                                .color(if selected {
                                    Color32::WHITE
                                } else {
                                    theme::TEXT_MUTED
                                }),
                        )
                        .corner_radius(CornerRadius::same(4))
                        .fill(if selected {
                            theme::ACCENT_INDIGO
                        } else {
                            Color32::TRANSPARENT
                        })
                        .stroke(Stroke::NONE);
                        if ui
                            .add_sized([btn_w, 20.0], btn)
                            .on_hover_ui(|ui| {
                                ui.label(model_tier_description(tier));
                            })
                            .clicked()
                        {
                            state.model_manager.preferred_tier = tier;
                        }
                    }
                    if ui
                        .add_sized(
                            [refresh_w, 20.0],
                            egui::Button::new(
                                egui::RichText::new(tr("Scan"))
                                    .size(9.5)
                                    .color(theme::TEXT_MUTED),
                            )
                            .corner_radius(CornerRadius::same(4))
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        )
                        .on_hover_text(tr("Rescan local models directory on disk"))
                        .clicked()
                    {
                        state.invalidate_model_status_cache();
                        state.ensure_model_status_cache();
                    }
                });
            });

        if state.is_nvidia_gpu {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(6.0, 12.0), egui::Sense::hover());
                ui.painter().circle_filled(
                    dot_rect.center(),
                    3.0,
                    Color32::from_rgb(134, 239, 172),
                );
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(tr("NVIDIA GPU detected - HQ / FP16 tier ready"))
                            .size(9.5)
                            .color(Color32::from_rgb(134, 239, 172)),
                    )
                    .truncate(),
                );
            });
        }

        let active_tier = state.model_manager.preferred_tier;
        let onnx_enabled = ModelManager::onnx_feature_enabled();
        let active_dl = state.active_download;
        let missing_mask_specs: Vec<_> = ModelManager::catalog_for_tier(active_tier)
            .into_iter()
            .filter(|spec| {
                !matches!(
                    spec.kind,
                    AiModelKind::NeuralDenoise
                        | AiModelKind::SuperResolution
                        | AiModelKind::ObjectRemove
                ) && !state.cached_is_installed_for_tier(spec.kind, active_tier)
            })
            .collect();
        if !missing_mask_specs.is_empty() {
            let missing_count = missing_mask_specs.len();
            let missing_mb: u32 = missing_mask_specs.iter().map(|s| s.approx_size_mb).sum();
            let can_dl_all = active_dl.is_none();
            let dl_all_btn = egui::Button::new(
                egui::RichText::new(tr_format!("Download All Mask Models ({0} missing, ~{1} MB)", missing_count, missing_mb))
                .size(10.0)
                .color(if can_dl_all {
                    Color32::WHITE
                } else {
                    theme::TEXT_MUTED
                }),
            )
            .corner_radius(CornerRadius::same(4))
            .fill(if can_dl_all {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            });
            let hover_names: Vec<&str> =
                missing_mask_specs.iter().map(|s| s.name.as_str()).collect();
            if ui
                .add_enabled_ui(can_dl_all, |ui| {
                    ui.add_sized([ui.available_width(), 20.0], dl_all_btn)
                })
                .inner
                .on_hover_text(tr_format!("Download all missing AI mask models for {0} tier:\n{1}", tr(active_tier.label()), hover_names.join("\n")))
                .clicked()
            {
                out.download_all_mask_models = Some(active_tier);
            }
        }
        let mut invalidate_after_list = false;
        egui::ScrollArea::vertical()
            .id_salt("rawr_onnx_models_list_scroll")
            .max_height(260.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for spec in ModelManager::catalog_for_tier(active_tier) {
                    let installed = state.cached_is_installed_for_tier(spec.kind, active_tier);
                    let other_installed = !installed
                        && state.cached_is_installed_for_tier(spec.kind, active_tier.other());
                    let installed_size =
                        state.cached_installed_size_for_tier(spec.kind, active_tier);
                    let size_label = match installed_size {
                        Some(bytes) => format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0)),
                        None => format!("~{} MB", spec.approx_size_mb),
                    };
                    let this_dl =
                        active_dl.filter(|dl| dl.kind == spec.kind && dl.tier == active_tier);

                    ui.push_id(("onnx_model_card", active_tier as u8, spec.kind as u8), |ui| {
                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(6, 1))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.spacing_mut().button_padding.y = 1.0;
                                // Row 1: Model name + ONNX status badge
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [(ui.available_width() - 124.0).max(64.0), 14.0],
                                        egui::Label::new(
                                            egui::RichText::new(&spec.name).strong().size(10.5),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(format!(
                                        "{}\n{}",
                                        spec.filename, tr(&spec.description)
                                    ));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let (label, bg, fg) = if installed && onnx_enabled {
                                                (
                                                    tr("ONNX GPU Ready"),
                                                    Color32::from_rgb(24, 96, 52),
                                                    Color32::from_rgb(134, 239, 172),
                                                )
                                            } else if installed {
                                                (
                                                    tr("Installed"),
                                                    Color32::from_rgb(24, 96, 52),
                                                    Color32::from_rgb(134, 239, 172),
                                                )
                                            } else if other_installed {
                                                let fallback_lbl = match active_tier.other() {
                                                    ModelTier::Standard => tr("Standard Ready"),
                                                    ModelTier::NvidiaCuda => tr("CUDA HQ Ready"),
                                                };
                                                (
                                                    fallback_lbl,
                                                    theme::ACCENT_INDIGO.gamma_multiply(0.28),
                                                    Color32::from_rgb(199, 210, 254),
                                                )
                                            } else {
                                                (
                                                    tr("Built-in Fallback"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            };
                                            draw_inline_pill(ui, label, bg, fg);
                                        },
                                    );
                                });

                                // Row 2: Live download progress bar, or compact License/Size + actions on one row
                                if let Some(dl) = this_dl {
                                    let dl_mb = dl.bytes_downloaded as f64 / (1024.0 * 1024.0);
                                    let (frac, bar_text) = match dl.total_bytes.filter(|&t| t > 0) {
                                        Some(total) => {
                                            let total_mb = total as f64 / (1024.0 * 1024.0);
                                            (
                                                (dl.bytes_downloaded as f32 / total as f32)
                                                    .clamp(0.0, 1.0),
                                                format!("{dl_mb:.1} / {total_mb:.1} MB"),
                                            )
                                        }
                                        None => {
                                            let approx = (spec.approx_size_mb as f64).max(1.0);
                                            (
                                                ((dl_mb / approx) as f32).clamp(0.0, 0.99),
                                                format!("{dl_mb:.1} MB"),
                                            )
                                        }
                                    };
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::ProgressBar::new(frac)
                                                .text(bar_text)
                                                .desired_width(
                                                    (ui.available_width() - 62.0).max(80.0),
                                                )
                                                .desired_height(16.0),
                                        );
                                        if ui.add(egui::Button::new(tr("Cancel")).small()).clicked() {
                                            out.cancel_ai_download = true;
                                        }
                                    });
                                } else {
                                    ui.horizontal(|ui| {
                                        let meta_w = (ui.available_width() - 134.0).max(52.0);
                                        ui.add_sized(
                                            [meta_w, 16.0],
                                            egui::Label::new(
                                                egui::RichText::new(format!(
                                                    "{} | {}",
                                                    spec.license, size_label
                                                ))
                                                .size(9.5)
                                                .color(theme::TEXT_MUTED),
                                            )
                                            .truncate(),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 3.0;
                                                if installed {
                                                    let can_edit = active_dl.is_none();
                                                    if ui
                                                        .add_enabled(
                                                            can_edit,
                                                            egui::Button::new(
                                                                egui::RichText::new(tr("Delete"))
                                                                    .size(9.5),
                                                            )
                                                            .small(),
                                                        )
                                                        .on_hover_text(
                                                            tr("Delete local .onnx weights and revert to fallback"),
                                                        )
                                                        .clicked()
                                                    {
                                                        out.delete_ai_model =
                                                            Some((spec.kind, active_tier));
                                                        invalidate_after_list = true;
                                                    }
                                                    if ui
                                                        .add_enabled(
                                                            can_edit,
                                                            egui::Button::new(
                                                                egui::RichText::new(tr("Replace..."))
                                                                    .size(9.5),
                                                            )
                                                            .small(),
                                                        )
                                                        .on_hover_text(
                                                            tr("Replace with a local .onnx weight file"),
                                                        )
                                                        .clicked()
                                                    {
                                                        out.import_ai_model =
                                                            Some((spec.kind, active_tier));
                                                        invalidate_after_list = true;
                                                    }
                                                } else {
                                                    let can_dl = active_dl.is_none();
                                                    if ui
                                                        .add_enabled(
                                                            can_dl,
                                                            egui::Button::new(
                                                                egui::RichText::new(tr("Import..."))
                                                                    .size(9.5),
                                                            )
                                                            .small(),
                                                        )
                                                        .on_hover_text(
                                                            tr("Import an existing local .onnx model file"),
                                                        )
                                                        .clicked()
                                                    {
                                                        out.import_ai_model =
                                                            Some((spec.kind, active_tier));
                                                        invalidate_after_list = true;
                                                    }
                                                    let dl_btn = egui::Button::new(
                                                        egui::RichText::new(tr("Download"))
                                                            .size(9.5)
                                                            .color(if can_dl {
                                                                Color32::WHITE
                                                            } else {
                                                                theme::TEXT_MUTED
                                                            }),
                                                    )
                                                    .small()
                                                    .fill(if can_dl {
                                                        theme::ACCENT_INDIGO
                                                    } else {
                                                        theme::BG_CONTROL
                                                    });
                                                    if ui
                                                        .add_enabled(can_dl, dl_btn)
                                                        .on_hover_text(tr_format!("Download {0} (~{1} MB) from Hugging Face", spec.name, spec.approx_size_mb))
                                                        .clicked()
                                                    {
                                                        out.download_ai_model =
                                                            Some((spec.kind, active_tier));
                                                    }
                                                }
                                            },
                                        );
                                    });
                                }
                            });
                    });
                }

                // Optional Generative Fill packs (Default ONNX + Optional HQ FLUX.1 Fill GGUF)
                ui.add_space(4.0);
                let host_profile = HostHardwareSpec::detect().generative_fill_profile();
                ui.label(
                    egui::RichText::new(tr("Generative Fill (Compose · Optional Downloads)"))
                        .strong()
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.label(
                    egui::RichText::new(&host_profile.summary)
                        .size(9.5)
                        .color(Color32::from_rgb(199, 210, 254)),
                );
                for gf_spec in ModelManager::generative_fill_catalog() {
                    let installed = state.cached_is_gen_fill_installed(gf_spec.id);
                    let size_label = state
                        .cached_gen_fill_size_bytes(gf_spec.id)
                        .map(|b| format!("{:.2} GB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
                        .unwrap_or_else(|| {
                            format!("~{:.1} GB", gf_spec.approx_size_mb as f64 / 1024.0)
                        });
                    ui.push_id(("gen_fill_model", gf_spec.id), |ui| {
                        egui::Frame::new()
                            .fill(theme::BG_CANVAS)
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(6, 5))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [(ui.available_width() - 96.0).max(64.0), 14.0],
                                        egui::Label::new(
                                            egui::RichText::new(&gf_spec.name).strong().size(10.0),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(tr(&gf_spec.description));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let (lbl, bg, fg) = if installed {
                                                (
                                                    tr("Installed"),
                                                    Color32::from_rgb(24, 96, 52),
                                                    Color32::from_rgb(134, 239, 172),
                                                )
                                            } else if gf_spec.id == host_profile.recommended_model {
                                                (
                                                    tr("Recommended"),
                                                    theme::ACCENT_INDIGO.gamma_multiply(0.32),
                                                    Color32::from_rgb(199, 210, 254),
                                                )
                                            } else if gf_spec.id
                                                == GenerativeFillModelId::OnnxRealisticVisionV51
                                            {
                                                (
                                                    tr("Default Opt-in"),
                                                    theme::ACCENT_INDIGO.gamma_multiply(0.24),
                                                    Color32::from_rgb(199, 210, 254),
                                                )
                                            } else if !host_profile.hq_supported {
                                                (
                                                    tr("Needs 8+ GB VRAM"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            } else if host_profile.hq_offload_to_cpu {
                                                (
                                                    tr("Optional · Low-VRAM"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            } else {
                                                (
                                                    tr("Optional HQ"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            };
                                            draw_inline_pill(ui, lbl, bg, fg);
                                        },
                                    );
                                });
                                ui.horizontal(|ui| {
                                    let meta_w = (ui.available_width() - 88.0).max(52.0);
                                    ui.add_sized(
                                        [meta_w, 16.0],
                                        egui::Label::new(
                                            egui::RichText::new(format!(
                                                "{} | {}",
                                                gf_spec.license, size_label
                                            ))
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                        )
                                        .truncate(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let can_act = active_dl.is_none();
                                            if installed {
                                                if ui
                                                    .add_enabled(
                                                        can_act,
                                                        egui::Button::new(
                                                            egui::RichText::new(tr("Delete"))
                                                                .size(9.5),
                                                        )
                                                        .small(),
                                                    )
                                                    .clicked()
                                                {
                                                    out.delete_gen_fill_model = Some(gf_spec.id);
                                                    invalidate_after_list = true;
                                                }
                                            } else {
                                                let dl_btn = egui::Button::new(
                                                    egui::RichText::new(tr("Download"))
                                                        .size(9.5)
                                                        .color(if can_act {
                                                            Color32::WHITE
                                                        } else {
                                                            theme::TEXT_MUTED
                                                        }),
                                                )
                                                .small()
                                                .fill(if can_act {
                                                    theme::ACCENT_INDIGO
                                                } else {
                                                    theme::BG_CONTROL
                                                });
                                                if ui
                                                    .add_enabled(can_act, dl_btn)
                                                    .on_hover_text(tr(&gf_spec.description))
                                                    .clicked()
                                                {
                                                    out.download_gen_fill_model = Some(gf_spec.id);
                                                }
                                            }
                                        },
                                    );
                                });
                            });
                    });
                }
            });
        if invalidate_after_list {
            state.invalidate_model_status_cache();
        }
    });
}
