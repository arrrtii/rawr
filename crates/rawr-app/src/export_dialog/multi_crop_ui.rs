//! Intelligent Multi-Crop studio panel controls inside the Export dialog:
//! positioning mode bar, multi-photo switcher, fine per-ratio framing controls, and
//! editable linked aspect-ratio list with quick-add presets and custom ratios.

use super::ExportDialogState;
use super::multi_crop_preview::MultiCropScopePreview;
use super::ui::section_label;
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Color32, CornerRadius, Margin, RichText, ScrollArea, Sense, Stroke, vec2};
use rawr_export::{
    MULTI_CROP_MAX_ZOOM, MULTI_CROP_MIN_ZOOM, MultiCropAnchorMode, MultiCropOverride,
    format_aspect_label, format_aspect_tag, resolve_variant_crop_uv,
};

const VARIANT_PALETTE: [Color32; 6] = [
    Color32::from_rgb(99, 102, 241), // Indigo
    Color32::from_rgb(245, 158, 11), // Amber
    Color32::from_rgb(16, 185, 129), // Emerald
    Color32::from_rgb(244, 63, 94),  // Rose
    Color32::from_rgb(6, 182, 212),  // Cyan
    Color32::from_rgb(168, 85, 247), // Violet
];

const QUICK_ADD_RATIOS: [(&str, &str, f32, f32); 5] = [
    ("3:2", "3x2", 3.0, 2.0),
    ("2:3", "2x3", 2.0, 3.0),
    ("4:3", "4x3", 4.0, 3.0),
    ("5:4", "5x4", 5.0, 4.0),
    ("21:9", "21x9", 21.0, 9.0),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum MultiCropDragMode {
    #[default]
    Auto,
    FocalPoint,
    SelectedCrop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ActiveCanvasDrag {
    Focal,
    Crop { variant_id: u64 },
}

/// UI-local state for the Multi-Crop section of the Export dialog.
pub(crate) struct MultiCropUiState {
    pub(crate) selected_variant_id: Option<u64>,
    pub(crate) preview_index: usize,
    pub(super) drag_mode: MultiCropDragMode,
    pub(super) active_drag: Option<ActiveCanvasDrag>,
    show_custom_add: bool,
    custom_w: f32,
    custom_h: f32,
    custom_label: String,
    custom_suffix: String,
}

impl Default for MultiCropUiState {
    fn default() -> Self {
        Self {
            selected_variant_id: Some(1),
            preview_index: 0,
            drag_mode: MultiCropDragMode::Auto,
            active_drag: None,
            show_custom_add: false,
            custom_w: 3.0,
            custom_h: 1.0,
            custom_label: String::new(),
            custom_suffix: String::new(),
        }
    }
}

impl MultiCropUiState {
    pub(crate) fn clamp_preview_index(&mut self, total: usize) {
        if total == 0 {
            self.preview_index = 0;
        } else if self.preview_index >= total {
            self.preview_index = total - 1;
        }
    }
}

pub(super) fn variant_color(index: usize) -> Color32 {
    VARIANT_PALETTE[index % VARIANT_PALETTE.len()]
}

impl ExportDialogState {
    pub(super) fn render_multi_crop_panel(
        &mut self,
        ui: &mut egui::Ui,
        preview: Option<&MultiCropScopePreview>,
    ) {
        section_label(ui, tr("INTELLIGENT MULTI-CROP"));

        let total_photos = preview.map_or(0, |p| p.total_photos);
        self.multi_crop_ui.clamp_preview_index(total_photos);
        let photo_key_owned = preview
            .and_then(|p| p.current.as_ref())
            .map(|item| item.photo_key.clone());
        let photo_key = photo_key_owned.as_deref();
        let photo_name = preview
            .and_then(|p| p.current.as_ref())
            .map(|item| item.display_name.as_str())
            .unwrap_or("");

        self.ensure_selected_variant_valid();

        self.render_anchor_mode_bar(ui, photo_key);
        ui.add_space(6.0);

        if total_photos > 1 {
            self.render_preview_photo_switcher(ui, total_photos, photo_name);
            ui.add_space(6.0);
        }

        self.render_framing_canvas(ui, photo_key);
        ui.add_space(6.0);
        self.render_cropped_preview_strip(ui, photo_key);
        ui.add_space(8.0);

        self.render_selected_variant_controls(ui, photo_key, total_photos);
        ui.add_space(8.0);

        self.render_variants_editor(ui, photo_key);
    }

    fn ensure_selected_variant_valid(&mut self) {
        let valid = self.multi_crop_ui.selected_variant_id.is_some_and(|id| {
            self.multi_crop
                .variants
                .iter()
                .any(|v| v.id == id && v.enabled)
        });
        if !valid {
            self.multi_crop_ui.selected_variant_id = self
                .multi_crop
                .variants
                .iter()
                .find(|v| v.enabled)
                .or_else(|| self.multi_crop.variants.first())
                .map(|v| v.id);
        }
    }

    fn render_anchor_mode_bar(&mut self, ui: &mut egui::Ui, photo_key: Option<&str>) {
        let smart_focal = photo_key
            .and_then(|k| self.multi_crop_preview.smart_focal_for(k))
            .copied();
        let has_manual_focal = self.multi_crop.photo_focal_override(photo_key).is_some()
            || (self.multi_crop.anchor_mode == MultiCropAnchorMode::LinkedFocal
                && ((self.multi_crop.linked_focal_uv[0] - 0.5).abs() > 1e-3
                    || (self.multi_crop.linked_focal_uv[1] - 0.5).abs() > 1e-3));

        ui.horizontal_wrapped(|ui| {
            for mode in MultiCropAnchorMode::ALL {
                let selected = self.multi_crop.anchor_mode == mode;
                if ui
                    .add(egui::Button::selectable(selected, tr(mode.label())))
                    .clicked()
                {
                    self.multi_crop.anchor_mode = mode;
                }
            }

            if has_manual_focal
                && ui
                    .small_button(tr("Reset Focal"))
                    .on_hover_text(tr("Restore automatic focal point for this photo"))
                    .clicked()
            {
                self.multi_crop.clear_focal_for_photo(photo_key);
            } else if self.multi_crop.anchor_mode == MultiCropAnchorMode::SmartSubject
                && ui
                    .small_button(tr("Re-detect"))
                    .on_hover_text(tr("Re-run offline subject detection for this preview"))
                    .clicked()
            {
                self.multi_crop.clear_focal_for_photo(photo_key);
                self.multi_crop_preview.invalidate_current();
            }
        });

        ui.horizontal(|ui| {
            let status_text = if self.multi_crop_preview.is_loading() {
                tr("Analyzing subject...").to_owned()
            } else if self.multi_crop.photo_focal_override(photo_key).is_some() {
                tr("Manual focal point active for this photo").to_owned()
            } else {
                match self.multi_crop.anchor_mode {
                    MultiCropAnchorMode::SmartSubject => match smart_focal {
                        Some(f) if f.has_face => {
                            tr("Portrait detected - headroom protected").to_owned()
                        }
                        Some(f) if f.confidence > 0.05 => {
                            tr("Subject detected - linked ratios framed automatically").to_owned()
                        }
                        _ => tr("No dominant subject - centered linked framing").to_owned(),
                    },
                    MultiCropAnchorMode::LinkedFocal => {
                        tr("Drag crosshair to move all linked crops together").to_owned()
                    }
                    MultiCropAnchorMode::Center => {
                        tr("Centered linked framing (override any ratio below)").to_owned()
                    }
                }
            };
            ui.label(
                RichText::new(status_text)
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        });
    }

    fn render_preview_photo_switcher(
        &mut self,
        ui: &mut egui::Ui,
        total_photos: usize,
        photo_name: &str,
    ) {
        let idx = self.multi_crop_ui.preview_index;
        ui.horizontal(|ui| {
            if ui
                .add_enabled(idx > 0, egui::Button::new("<").small())
                .clicked()
            {
                self.multi_crop_ui.preview_index = idx.saturating_sub(1);
            }
            ui.label(
                RichText::new(format!("{} / {}", idx + 1, total_photos))
                    .monospace()
                    .size(11.0)
                    .color(theme::TEXT_PRIMARY),
            );
            if ui
                .add_enabled(idx + 1 < total_photos, egui::Button::new(">").small())
                .clicked()
            {
                self.multi_crop_ui.preview_index = (idx + 1).min(total_photos - 1);
            }
            ui.add(
                egui::Label::new(
                    RichText::new(photo_name)
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                )
                .truncate(),
            )
            .on_hover_text(photo_name);
        });
    }

    fn render_selected_variant_controls(
        &mut self,
        ui: &mut egui::Ui,
        photo_key: Option<&str>,
        total_photos: usize,
    ) {
        let Some(selected_id) = self.multi_crop_ui.selected_variant_id else {
            return;
        };
        let Some(variant) = self
            .multi_crop
            .variants
            .iter()
            .find(|v| v.id == selected_id)
            .cloned()
        else {
            return;
        };

        let preview_dims = photo_key.and_then(|k| self.multi_crop_preview.preview_dims_for(k));
        let (src_w, src_h) = preview_dims.map_or((3000, 2000), |(w, h, _)| (w.max(1), h.max(1)));
        let smart_focal = photo_key
            .and_then(|k| self.multi_crop_preview.smart_focal_for(k))
            .copied();

        let resolved_uv = resolve_variant_crop_uv(
            src_w,
            src_h,
            &self.multi_crop,
            photo_key,
            &variant,
            smart_focal.as_ref(),
        );
        let existing_ov = self
            .multi_crop
            .effective_variant_override(photo_key, &variant);
        let mut cx_pct = (0.5 * (resolved_uv[0] + resolved_uv[2]) * 100.0).clamp(0.0, 100.0);
        let mut cy_pct = (0.5 * (resolved_uv[1] + resolved_uv[3]) * 100.0).clamp(0.0, 100.0);
        let mut zoom = existing_ov.map_or(MULTI_CROP_MIN_ZOOM, |o| o.zoom);

        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(8, 6))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let state_tag = if existing_ov.is_some() {
                        tr("Manual")
                    } else {
                        tr("Linked")
                    };
                    ui.label(
                        RichText::new(tr_format!(
                            "Framing: {0} ({1})",
                            variant.display_label(),
                            state_tag
                        ))
                        .strong()
                        .size(11.0)
                        .color(theme::TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if existing_ov.is_some()
                            && ui
                                .small_button(tr("Relink"))
                                .on_hover_text(tr("Return this aspect ratio to linked focal framing"))
                                .clicked()
                        {
                            self.multi_crop.relink_variant(photo_key, selected_id);
                        }
                        if total_photos > 1
                            && let Some(ov) = existing_ov
                            && ui
                                .small_button(tr("Apply to All"))
                                .on_hover_text(tr(
                                    "Apply this manual framing override across all photos in the export",
                                ))
                                .clicked()
                        {
                            self.multi_crop.apply_variant_override_to_all(selected_id, ov);
                        }
                    });
                });
                ui.add_space(4.0);
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("X").size(10.5).color(theme::TEXT_MUTED));
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut cx_pct)
                                .range(0.0..=100.0)
                                .speed(0.5)
                                .fixed_decimals(0)
                                .suffix("%"),
                        )
                        .changed();
                    ui.label(RichText::new("Y").size(10.5).color(theme::TEXT_MUTED));
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut cy_pct)
                                .range(0.0..=100.0)
                                .speed(0.5)
                                .fixed_decimals(0)
                                .suffix("%"),
                        )
                        .changed();
                    ui.label(RichText::new(tr("Zoom")).size(10.5).color(theme::TEXT_MUTED));
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut zoom)
                                .range(MULTI_CROP_MIN_ZOOM..=MULTI_CROP_MAX_ZOOM)
                                .speed(0.02)
                                .fixed_decimals(2)
                                .suffix("x"),
                        )
                        .changed();
                });
                if changed {
                    self.multi_crop.set_variant_override_for_photo(
                        photo_key,
                        selected_id,
                        MultiCropOverride {
                            center_uv: [cx_pct / 100.0, cy_pct / 100.0],
                            zoom,
                        },
                    );
                }
            });
    }

    fn render_variants_editor(&mut self, ui: &mut egui::Ui, photo_key: Option<&str>) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("ASPECT RATIOS"))
                    .size(10.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .small_button(tr("Reset"))
                    .on_hover_text(tr("Restore default aspect ratios and clear overrides"))
                    .clicked()
                {
                    self.multi_crop.reset_defaults();
                    self.multi_crop_ui.selected_variant_id =
                        self.multi_crop.variants.first().map(|v| v.id);
                }
                if ui
                    .small_button(tr("+ Custom"))
                    .on_hover_text(tr("Add a custom width:height aspect ratio"))
                    .clicked()
                {
                    self.multi_crop_ui.show_custom_add = !self.multi_crop_ui.show_custom_add;
                }
            });
        });
        ui.add_space(3.0);

        let variant_count = self.multi_crop.variants.len();
        let mut remove_id: Option<u64> = None;
        let mut relink_id: Option<u64> = None;
        let mut select_id: Option<u64> = None;

        ScrollArea::vertical()
            .id_salt("rawr_multi_crop_variants_scroll")
            .max_height(155.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for idx in 0..variant_count {
                    let id = self.multi_crop.variants[idx].id;
                    let is_selected = self.multi_crop_ui.selected_variant_id == Some(id);
                    let is_overridden = self
                        .multi_crop
                        .effective_variant_override(photo_key, &self.multi_crop.variants[idx])
                        .is_some();
                    let accent = variant_color(idx);

                    ui.push_id(("mc_row", id), |ui| {
                        ui.horizontal(|ui| {
                            let (dot_rect, _) =
                                ui.allocate_exact_size(vec2(8.0, 18.0), Sense::hover());
                            ui.painter().circle_filled(dot_rect.center(), 3.5, accent);

                            let variant = &mut self.multi_crop.variants[idx];
                            ui.checkbox(&mut variant.enabled, "");

                            if ui
                                .add(egui::Button::selectable(
                                    is_selected,
                                    RichText::new(variant.display_label()).size(11.0),
                                ))
                                .clicked()
                            {
                                select_id = Some(id);
                            }

                            let old_w = variant.aspect_w;
                            let old_h = variant.aspect_h;
                            let old_default_label = format_aspect_label(old_w, old_h);
                            let old_default_suffix = format_aspect_tag(old_w, old_h);

                            let mut aspect_changed = false;
                            aspect_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut variant.aspect_w)
                                        .range(0.1..=100.0)
                                        .speed(0.1)
                                        .fixed_decimals(0),
                                )
                                .changed();
                            ui.label(RichText::new(":").size(10.5).color(theme::TEXT_MUTED));
                            aspect_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut variant.aspect_h)
                                        .range(0.1..=100.0)
                                        .speed(0.1)
                                        .fixed_decimals(0),
                                )
                                .changed();

                            if aspect_changed {
                                if variant.label.trim() == old_default_label {
                                    variant.label =
                                        format_aspect_label(variant.aspect_w, variant.aspect_h);
                                }
                                if variant.suffix.trim() == old_default_suffix {
                                    variant.suffix =
                                        format_aspect_tag(variant.aspect_w, variant.aspect_h);
                                }
                                select_id = Some(id);
                            }

                            if ui
                                .small_button(tr("Flip"))
                                .on_hover_text(tr("Swap width and height"))
                                .clicked()
                            {
                                variant.flip_orientation();
                                select_id = Some(id);
                            }

                            ui.add(
                                egui::TextEdit::singleline(&mut variant.suffix)
                                    .hint_text(tr("tag"))
                                    .desired_width(54.0),
                            )
                            .on_hover_text(tr("Filename suffix tag for this ratio"));

                            if is_overridden
                                && ui
                                    .small_button(tr("Linked"))
                                    .on_hover_text(tr(
                                        "Reset manual override back to linked framing",
                                    ))
                                    .clicked()
                            {
                                relink_id = Some(id);
                            }

                            if variant_count > 1
                                && ui
                                    .small_button("x")
                                    .on_hover_text(tr("Remove this aspect ratio"))
                                    .clicked()
                            {
                                remove_id = Some(id);
                            }
                        });
                    });
                }
            });

        if let Some(id) = select_id {
            self.multi_crop_ui.selected_variant_id = Some(id);
        }
        if let Some(id) = relink_id {
            self.multi_crop.relink_variant(photo_key, id);
        }
        if let Some(id) = remove_id {
            self.multi_crop.remove_variant(id);
            self.ensure_selected_variant_valid();
        }

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(tr("Add:"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            for (label, suffix, w, h) in QUICK_ADD_RATIOS {
                if ui.small_button(format!("+ {label}")).clicked() {
                    let id = self.multi_crop.add_variant(label, suffix, w, h);
                    self.multi_crop_ui.selected_variant_id = Some(id);
                }
            }
        });

        if self.multi_crop_ui.show_custom_add {
            ui.add_space(4.0);
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(6, 5))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.multi_crop_ui.custom_w)
                                .range(0.1..=1000.0)
                                .speed(0.1),
                        );
                        ui.label(":");
                        ui.add(
                            egui::DragValue::new(&mut self.multi_crop_ui.custom_h)
                                .range(0.1..=1000.0)
                                .speed(0.1),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut self.multi_crop_ui.custom_label)
                                .hint_text(tr("Label"))
                                .desired_width(72.0),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut self.multi_crop_ui.custom_suffix)
                                .hint_text(tr("Suffix"))
                                .desired_width(58.0),
                        );
                        if ui.small_button(tr("Add")).clicked() {
                            let w = self.multi_crop_ui.custom_w;
                            let h = self.multi_crop_ui.custom_h;
                            let label = if self.multi_crop_ui.custom_label.trim().is_empty() {
                                format_aspect_label(w, h)
                            } else {
                                self.multi_crop_ui.custom_label.trim().to_owned()
                            };
                            let suffix = if self.multi_crop_ui.custom_suffix.trim().is_empty() {
                                format_aspect_tag(w, h)
                            } else {
                                self.multi_crop_ui.custom_suffix.trim().to_owned()
                            };
                            let id = self.multi_crop.add_variant(label, suffix, w, h);
                            self.multi_crop_ui.selected_variant_id = Some(id);
                            self.multi_crop_ui.custom_label.clear();
                            self.multi_crop_ui.custom_suffix.clear();
                            self.multi_crop_ui.show_custom_add = false;
                        }
                    });
                });
        }
    }
}
