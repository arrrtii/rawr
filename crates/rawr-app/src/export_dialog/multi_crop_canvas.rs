//! Interactive framing preview canvas, simultaneous UV-cropped thumbnail strip, and vector
//! overlay painters for Intelligent Multi-Crop inside the Export dialog.

use super::ExportDialogState;
use super::multi_crop_ui::{ActiveCanvasDrag, MultiCropDragMode, variant_color};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, ScrollArea, Sense, Stroke,
    StrokeKind, Vec2, pos2, vec2,
};
use rawr_export::{
    MULTI_CROP_MIN_ZOOM, MultiCropAnchorMode, MultiCropOverride, MultiCropVariant,
    SmartFocalAnalysis, crop_uv_to_px, resolve_linked_focal_uv, resolve_variant_crop_uv,
};

impl ExportDialogState {
    pub(super) fn render_framing_canvas(&mut self, ui: &mut egui::Ui, photo_key: Option<&str>) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Canvas Drag:"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            for (mode, label) in [
                (MultiCropDragMode::Auto, tr("Auto")),
                (MultiCropDragMode::FocalPoint, tr("Move Focal")),
                (MultiCropDragMode::SelectedCrop, tr("Pan Crop")),
            ] {
                if ui
                    .add(egui::Button::selectable(
                        self.multi_crop_ui.drag_mode == mode,
                        RichText::new(label).size(10.5),
                    ))
                    .clicked()
                {
                    self.multi_crop_ui.drag_mode = mode;
                }
            }
        });
        ui.add_space(3.0);

        let canvas_w = ui.available_width().clamp(260.0, 420.0);
        let canvas_h = 204.0;
        let (outer_rect, response) =
            ui.allocate_exact_size(vec2(canvas_w, canvas_h), Sense::click_and_drag());

        let painter = ui.painter_at(outer_rect);
        painter.rect_filled(outer_rect, CornerRadius::same(6), theme::BG_CANVAS);
        painter.rect_stroke(
            outer_rect,
            CornerRadius::same(6),
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Inside,
        );

        let inner_rect = outer_rect.shrink(8.0);
        let preview_dims = photo_key.and_then(|k| self.multi_crop_preview.preview_dims_for(k));
        let (src_w, src_h) = preview_dims.map_or((3000, 2000), |(w, h, _)| (w.max(1), h.max(1)));
        let img_rect = fit_aspect_rect(inner_rect, src_w as f32 / src_h as f32);

        if let Some(tex) = photo_key.and_then(|k| self.multi_crop_preview.preview_texture_for(k)) {
            painter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.rect_filled(img_rect, CornerRadius::same(3), Color32::from_gray(38));
            let placeholder = if self.multi_crop_preview.is_loading() {
                tr("Loading preview...")
            } else {
                tr("Framing preview")
            };
            painter.text(
                img_rect.center(),
                Align2::CENTER_CENTER,
                placeholder,
                FontId::proportional(11.5),
                theme::TEXT_MUTED,
            );
        }

        let smart_focal = photo_key
            .and_then(|k| self.multi_crop_preview.smart_focal_for(k))
            .copied();
        let focal_uv = resolve_linked_focal_uv(&self.multi_crop, photo_key, smart_focal.as_ref());
        let focal_pos = uv_to_screen(img_rect, focal_uv);

        self.handle_canvas_interaction(
            &response,
            img_rect,
            (src_w, src_h),
            photo_key,
            smart_focal.as_ref(),
            focal_pos,
        );

        let focal_uv = resolve_linked_focal_uv(&self.multi_crop, photo_key, smart_focal.as_ref());
        let focal_pos = uv_to_screen(img_rect, focal_uv);

        if self.multi_crop.anchor_mode == MultiCropAnchorMode::SmartSubject
            && self.multi_crop.photo_focal_override(photo_key).is_none()
            && let Some(analysis) = smart_focal
            && let Some(box_uv) = analysis.subject_box_uv
        {
            let sub_rect = uv_box_to_screen(img_rect, box_uv);
            let sub_color = if analysis.has_face {
                Color32::from_rgba_unmultiplied(251, 191, 36, 175)
            } else {
                Color32::from_rgba_unmultiplied(56, 189, 248, 165)
            };
            painter.rect_stroke(
                sub_rect,
                CornerRadius::same(2),
                Stroke::new(1.0, sub_color),
                StrokeKind::Inside,
            );
        }

        let selected_id = self.multi_crop_ui.selected_variant_id;
        let enabled_variants: Vec<(usize, MultiCropVariant)> = self
            .multi_crop
            .variants
            .iter()
            .enumerate()
            .filter(|(_, v)| v.enabled)
            .map(|(i, v)| (i, v.clone()))
            .collect();

        if let Some((_, active_var)) = enabled_variants
            .iter()
            .find(|(_, v)| Some(v.id) == selected_id)
        {
            let crop_uv = resolve_variant_crop_uv(
                src_w,
                src_h,
                &self.multi_crop,
                photo_key,
                active_var,
                smart_focal.as_ref(),
            );
            let crop_rect = uv_box_to_screen(img_rect, crop_uv);
            paint_outer_scrim(&painter, img_rect, crop_rect);
        }

        for (color_idx, variant) in &enabled_variants {
            if Some(variant.id) == selected_id {
                continue;
            }
            let crop_uv = resolve_variant_crop_uv(
                src_w,
                src_h,
                &self.multi_crop,
                photo_key,
                variant,
                smart_focal.as_ref(),
            );
            let crop_rect = uv_box_to_screen(img_rect, crop_uv);
            let base = variant_color(*color_idx);
            let muted = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 150);
            painter.rect_stroke(
                crop_rect,
                CornerRadius::ZERO,
                Stroke::new(1.25, muted),
                StrokeKind::Inside,
            );
        }

        if let Some((color_idx, active_var)) = enabled_variants
            .iter()
            .find(|(_, v)| Some(v.id) == selected_id)
        {
            let crop_uv = resolve_variant_crop_uv(
                src_w,
                src_h,
                &self.multi_crop,
                photo_key,
                active_var,
                smart_focal.as_ref(),
            );
            let crop_rect = uv_box_to_screen(img_rect, crop_uv);
            let color = variant_color(*color_idx);
            paint_rule_of_thirds(&painter, crop_rect);
            painter.rect_stroke(
                crop_rect,
                CornerRadius::ZERO,
                Stroke::new(2.0, color),
                StrokeKind::Inside,
            );
            let is_overridden = self
                .multi_crop
                .effective_variant_override(photo_key, active_var)
                .is_some();
            let badge = if is_overridden {
                format!("{} - {}", active_var.display_label(), tr("Manual"))
            } else {
                format!("{} - {}", active_var.display_label(), tr("Linked"))
            };
            paint_crop_label_pill(
                &painter,
                crop_rect.left_top() + vec2(4.0, 4.0),
                &badge,
                color,
            );
        }

        paint_focal_crosshair(
            &painter,
            focal_pos,
            self.multi_crop.photo_focal_override(photo_key).is_some()
                || self.multi_crop.anchor_mode == MultiCropAnchorMode::LinkedFocal,
        );
    }

    fn handle_canvas_interaction(
        &mut self,
        response: &egui::Response,
        img_rect: Rect,
        src_dims: (u32, u32),
        photo_key: Option<&str>,
        smart_focal: Option<&SmartFocalAnalysis>,
        focal_pos: Pos2,
    ) {
        if img_rect.width() <= 2.0 || img_rect.height() <= 2.0 {
            return;
        }
        if response.drag_started()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let near_focal = pos.distance(focal_pos) <= 13.0;
            let drag = match self.multi_crop_ui.drag_mode {
                MultiCropDragMode::FocalPoint => Some(ActiveCanvasDrag::Focal),
                MultiCropDragMode::SelectedCrop => self
                    .multi_crop_ui
                    .selected_variant_id
                    .map(|variant_id| ActiveCanvasDrag::Crop { variant_id }),
                MultiCropDragMode::Auto => {
                    if near_focal {
                        Some(ActiveCanvasDrag::Focal)
                    } else if let Some(variant_id) = self.multi_crop_ui.selected_variant_id {
                        Some(ActiveCanvasDrag::Crop { variant_id })
                    } else {
                        Some(ActiveCanvasDrag::Focal)
                    }
                }
            };
            self.multi_crop_ui.active_drag = drag;
        }

        if response.dragged() {
            match self.multi_crop_ui.active_drag {
                Some(ActiveCanvasDrag::Focal) => {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let uv = screen_to_uv(img_rect, pos);
                        self.multi_crop.set_focal_for_photo(photo_key, uv);
                    }
                }
                Some(ActiveCanvasDrag::Crop { variant_id }) => {
                    let delta = response.drag_delta();
                    if delta.length_sq() > 1e-4
                        && let Some(variant) = self
                            .multi_crop
                            .variants
                            .iter()
                            .find(|v| v.id == variant_id)
                            .cloned()
                    {
                        let current_uv = resolve_variant_crop_uv(
                            src_dims.0,
                            src_dims.1,
                            &self.multi_crop,
                            photo_key,
                            &variant,
                            smart_focal,
                        );
                        let cur_zoom = self
                            .multi_crop
                            .effective_variant_override(photo_key, &variant)
                            .map_or(MULTI_CROP_MIN_ZOOM, |o| o.zoom);
                        let cx = 0.5 * (current_uv[0] + current_uv[2]) + delta.x / img_rect.width();
                        let cy =
                            0.5 * (current_uv[1] + current_uv[3]) + delta.y / img_rect.height();
                        self.multi_crop.set_variant_override_for_photo(
                            photo_key,
                            variant_id,
                            MultiCropOverride {
                                center_uv: [cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)],
                                zoom: cur_zoom,
                            },
                        );
                    }
                }
                None => {}
            }
        }

        if response.drag_stopped() {
            self.multi_crop_ui.active_drag = None;
        }

        if response.clicked()
            && self.multi_crop_ui.drag_mode == MultiCropDragMode::FocalPoint
            && let Some(pos) = response.interact_pointer_pos()
            && img_rect.contains(pos)
        {
            self.multi_crop
                .set_focal_for_photo(photo_key, screen_to_uv(img_rect, pos));
        }
    }

    pub(super) fn render_cropped_preview_strip(
        &mut self,
        ui: &mut egui::Ui,
        photo_key: Option<&str>,
    ) {
        let preview_dims = photo_key.and_then(|k| self.multi_crop_preview.preview_dims_for(k));
        let (src_w, src_h, exact_dims) = preview_dims
            .map_or((3000, 2000, false), |(w, h, exact)| {
                (w.max(1), h.max(1), exact)
            });
        let tex_id = photo_key
            .and_then(|k| self.multi_crop_preview.preview_texture_for(k))
            .map(egui::TextureHandle::id);
        let smart_focal = photo_key
            .and_then(|k| self.multi_crop_preview.smart_focal_for(k))
            .copied();

        let enabled: Vec<(usize, MultiCropVariant)> = self
            .multi_crop
            .variants
            .iter()
            .enumerate()
            .filter(|(_, v)| v.enabled)
            .map(|(i, v)| (i, v.clone()))
            .collect();

        if enabled.is_empty() {
            ui.label(
                RichText::new(tr(
                    "Enable at least one aspect ratio below to preview framing.",
                ))
                .size(11.0)
                .color(Color32::from_rgb(234, 179, 8)),
            );
            return;
        }

        ScrollArea::horizontal()
            .id_salt("rawr_multi_crop_preview_strip")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (color_idx, variant) in enabled {
                        let is_selected =
                            self.multi_crop_ui.selected_variant_id == Some(variant.id);
                        let crop_uv = resolve_variant_crop_uv(
                            src_w,
                            src_h,
                            &self.multi_crop,
                            photo_key,
                            &variant,
                            smart_focal.as_ref(),
                        );
                        let crop_px = crop_uv_to_px(src_w, src_h, crop_uv);
                        let (out_w, out_h) = self
                            .settings
                            .resize
                            .target_dimensions(crop_px.width, crop_px.height);
                        let is_overridden = self
                            .multi_crop
                            .effective_variant_override(photo_key, &variant)
                            .is_some();

                        let accent = variant_color(color_idx);
                        let border = if is_selected {
                            Stroke::new(1.5, accent)
                        } else {
                            Stroke::new(1.0, theme::BORDER_HAIRLINE)
                        };

                        let card = egui::Frame::new()
                            .fill(if is_selected {
                                theme::BG_SURFACE_HOVER
                            } else {
                                theme::BG_SURFACE
                            })
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(Margin::same(5))
                            .stroke(border)
                            .show(ui, |ui| {
                                ui.set_width(78.0);
                                let thumb_box = ui.allocate_space(vec2(68.0, 48.0)).1;
                                let fitted = fit_aspect_rect(thumb_box, variant.aspect_ratio());
                                let p = ui.painter();
                                p.rect_filled(thumb_box, CornerRadius::same(2), theme::BG_CANVAS);
                                if let Some(id) = tex_id {
                                    p.image(
                                        id,
                                        fitted,
                                        Rect::from_min_max(
                                            pos2(crop_uv[0], crop_uv[1]),
                                            pos2(crop_uv[2], crop_uv[3]),
                                        ),
                                        Color32::WHITE,
                                    );
                                } else {
                                    p.rect_filled(
                                        fitted,
                                        CornerRadius::ZERO,
                                        Color32::from_gray(52),
                                    );
                                }
                                p.rect_stroke(
                                    fitted,
                                    CornerRadius::ZERO,
                                    Stroke::new(1.0, accent),
                                    StrokeKind::Inside,
                                );

                                ui.add_space(3.0);
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(variant.display_label())
                                                .strong()
                                                .size(10.5)
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .truncate(),
                                    );
                                    if is_overridden {
                                        ui.label(
                                            RichText::new("*").strong().size(10.5).color(accent),
                                        )
                                        .on_hover_text(tr("Manual framing override"));
                                    }
                                });
                                let dims_label = if exact_dims {
                                    format!("{out_w}x{out_h}")
                                } else {
                                    variant.effective_suffix()
                                };
                                ui.label(
                                    RichText::new(dims_label)
                                        .monospace()
                                        .size(9.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            });

                        let click_resp = ui.interact(
                            card.response.rect,
                            ui.scope_id().with(("mc_tile", variant.id)),
                            Sense::click(),
                        );
                        if click_resp.clicked() {
                            self.multi_crop_ui.selected_variant_id = Some(variant.id);
                        }
                    }
                });
            });
    }
}

fn fit_aspect_rect(bounds: Rect, aspect: f32) -> Rect {
    let aspect = if aspect.is_finite() && aspect > 0.05 {
        aspect
    } else {
        1.0
    };
    let bw = bounds.width().max(1.0);
    let bh = bounds.height().max(1.0);
    let (w, h) = if bw / bh > aspect {
        (bh * aspect, bh)
    } else {
        (bw, bw / aspect)
    };
    Rect::from_center_size(bounds.center(), vec2(w.max(1.0), h.max(1.0)))
}

fn uv_to_screen(img_rect: Rect, uv: [f32; 2]) -> Pos2 {
    pos2(
        img_rect.left() + uv[0].clamp(0.0, 1.0) * img_rect.width(),
        img_rect.top() + uv[1].clamp(0.0, 1.0) * img_rect.height(),
    )
}

fn screen_to_uv(img_rect: Rect, pos: Pos2) -> [f32; 2] {
    [
        ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
        ((pos.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
    ]
}

fn uv_box_to_screen(img_rect: Rect, uv: [f32; 4]) -> Rect {
    Rect::from_min_max(
        uv_to_screen(img_rect, [uv[0], uv[1]]),
        uv_to_screen(img_rect, [uv[2], uv[3]]),
    )
}

fn paint_outer_scrim(painter: &egui::Painter, outer: Rect, hole: Rect) {
    let scrim = Color32::from_rgba_unmultiplied(0, 0, 0, 115);
    if hole.top() > outer.top() {
        painter.rect_filled(
            Rect::from_min_max(outer.min, pos2(outer.right(), hole.top())),
            CornerRadius::ZERO,
            scrim,
        );
    }
    if hole.bottom() < outer.bottom() {
        painter.rect_filled(
            Rect::from_min_max(pos2(outer.left(), hole.bottom()), outer.max),
            CornerRadius::ZERO,
            scrim,
        );
    }
    if hole.left() > outer.left() {
        painter.rect_filled(
            Rect::from_min_max(
                pos2(outer.left(), hole.top()),
                pos2(hole.left(), hole.bottom()),
            ),
            CornerRadius::ZERO,
            scrim,
        );
    }
    if hole.right() < outer.right() {
        painter.rect_filled(
            Rect::from_min_max(
                pos2(hole.right(), hole.top()),
                pos2(outer.right(), hole.bottom()),
            ),
            CornerRadius::ZERO,
            scrim,
        );
    }
}

fn paint_rule_of_thirds(painter: &egui::Painter, rect: Rect) {
    let guide = Stroke::new(0.75, Color32::from_rgba_unmultiplied(255, 255, 255, 75));
    for frac in [1.0 / 3.0, 2.0 / 3.0] {
        let x = rect.left() + rect.width() * frac;
        let y = rect.top() + rect.height() * frac;
        painter.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], guide);
        painter.line_segment([pos2(rect.left(), y), pos2(rect.right(), y)], guide);
    }
}

fn paint_crop_label_pill(painter: &egui::Painter, top_left: Pos2, text: &str, accent: Color32) {
    let galley =
        painter.layout_no_wrap(text.to_owned(), FontId::proportional(10.0), Color32::WHITE);
    let pad = Vec2::new(5.0, 2.0);
    let pill = Rect::from_min_size(top_left, galley.size() + pad * 2.0);
    painter.rect_filled(
        pill,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 210),
    );
    painter.galley(top_left + pad, galley, Color32::WHITE);
}

fn paint_focal_crosshair(painter: &egui::Painter, center: Pos2, manual: bool) {
    let ring_color = if manual {
        Color32::from_rgb(250, 204, 21)
    } else {
        Color32::from_rgb(56, 189, 248)
    };
    painter.circle_filled(center, 7.5, Color32::from_rgba_unmultiplied(0, 0, 0, 120));
    painter.circle_stroke(center, 7.5, Stroke::new(1.5, ring_color));
    painter.circle_filled(center, 2.2, Color32::WHITE);
    let arm = 4.0;
    let tick = Stroke::new(1.2, Color32::WHITE);
    painter.line_segment(
        [
            pos2(center.x - 10.5, center.y),
            pos2(center.x - arm, center.y),
        ],
        tick,
    );
    painter.line_segment(
        [
            pos2(center.x + arm, center.y),
            pos2(center.x + 10.5, center.y),
        ],
        tick,
    );
    painter.line_segment(
        [
            pos2(center.x, center.y - 10.5),
            pos2(center.x, center.y - arm),
        ],
        tick,
    );
    painter.line_segment(
        [
            pos2(center.x, center.y + arm),
            pos2(center.x, center.y + 10.5),
        ],
        tick,
    );
}
