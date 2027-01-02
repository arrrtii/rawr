use super::{Context, Pair, Session, Stage, label};
use crate::i18n::tr;
use egui::{Color32, Id, Pos2, Rect, Sense, Stroke, Ui, pos2, vec2};

pub(super) enum Action {
    None,
    Close,
    Reset,
    Analyze,
    Detail([f32; 2]),
    Save,
}

impl Session {
    pub(super) fn panel(&mut self, ctx: &Context) -> Action {
        let mut action = Action::None;
        let modal = egui::Modal::new(Id::unique("smart_raw_fusion")).show(ctx, |ui| {
            let area = ctx.content_rect().size() - vec2(54., 72.);
            let reviewing = matches!(self.stage, Stage::Review | Stage::Saving);
            ui.set_width(area.x.clamp(270., if reviewing { 980. } else { 620. }));
            ui.horizontal_wrapped(|ui| {
                ui.heading(tr("Smart RAW Fusion"));
                match self.stage {
                    Stage::Setup => {
                        let count = self.included.iter().filter(|v| **v).count();
                        if ui
                            .add_enabled(
                                count >= 2,
                                egui::Button::new(tr_format!("Analyze {0} photos", count)),
                            )
                            .clicked()
                        {
                            action = Action::Analyze;
                        }
                    }
                    Stage::Review => {
                        if ui.button(tr("Save Linear DNG")).clicked() {
                            action = Action::Save;
                        }
                        if ui.button(tr("Adjust settings")).clicked() {
                            action = Action::Reset;
                        }
                    }
                    Stage::Running | Stage::Saving => {
                        ui.spinner();
                        ui.label(if reviewing {
                            tr("Writing Linear DNG…")
                        } else {
                            tr("Aligning and fusing…")
                        });
                    }
                }
                if ui.button(tr("Cancel")).clicked() {
                    action = Action::Close;
                }
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height((area.y - 56.).max(130.))
                .show(ui, |ui| {
                    ui.label(tr_format!("Base · {0}", label(&self.paths[0])))
                        .on_hover_text(self.paths[0].display().to_string());
                    if let Some(message) = &self.error {
                        ui.colored_label(ui.visuals().error_fg_color, message);
                    }
                    match self.stage {
                        Stage::Setup => self.settings(ui),
                        Stage::Running => {
                            if let Some((n, total, name)) = &self.progress {
                                ui.label(tr_format!("Photo {0} of {1} · {2}", n, total, name));
                                ui.add(
                                    egui::ProgressBar::new((*n - 1) as f32 / *total as f32)
                                        .animate(true),
                                );
                            }
                        }
                        Stage::Review | Stage::Saving => {
                            if let Some(point) = self.review(ui, area.y)
                                && matches!(action, Action::None)
                            {
                                action = Action::Detail(point);
                            }
                        }
                    }
                    if !self.reports.is_empty() {
                        ui.separator();
                        ui.strong(tr("Frame analysis"));
                        for (name, result) in &self.reports {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(name);
                                ui.weak(result);
                            });
                        }
                    }
                });
        });
        if matches!(self.stage, Stage::Running | Stage::Saving) || self.detail_pending {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
        if modal.should_close() {
            Action::Close
        } else {
            action
        }
    }

    fn settings(&mut self, ui: &mut Ui) {
        ui.label(tr("Choose photos from the same handheld burst. The active photo sets framing and keeps moving subjects in place."));
        ui.small(tr("RAWr combines the originals before Develop and Compose edits. Saving creates a new 16-bit Linear DNG next to the base photo."));
        ui.add_space(6.);
        ui.add(egui::Slider::new(&mut self.options.motion_protection,0.0..=1.0)
            .text(tr("Motion protection")).fixed_decimals(2))
            .on_hover_text(tr("Higher values favor the base when detail changes. Lower values average more of the burst to reduce noise."));
        ui.checkbox(
            &mut self.options.recover_highlights,
            tr("Recover clipped highlights from darker photos"),
        );
        ui.separator();
        ui.strong(tr("Additional photos"));
        for (path, included) in self.paths.iter().zip(&mut self.included).skip(1) {
            ui.checkbox(included, label(path))
                .on_hover_text(path.display().to_string());
        }
    }

    fn review(&mut self, ui: &mut Ui, height: f32) -> Option<[f32; 2]> {
        let photo = self.preview.as_ref()?;
        let detail = self.detail.as_ref()?;
        let active = matches!(self.stage, Stage::Review) && !self.detail_pending;
        let mut changed = None;
        ui.horizontal_wrapped(|ui| {
            ui.strong(tr_format!("{0} photos combined", self.accepted + 1));
            if let Some(path) = &self.output {
                ui.label(label(path))
                    .on_hover_text(path.display().to_string());
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Base"));
            ui.add(egui::Slider::new(&mut self.split, 0.0..=1.0).show_value(false));
            ui.label(tr("Fused"));
            ui.weak(tr("Click the photo to inspect detail."));
            if self.detail_pending {
                ui.spinner();
            }
        });
        let width = ui.available_width();
        let size = photo.before.resolution_vec2();
        let limit = vec2(width, (height - 402.).clamp(170., 465.));
        let scaled = size * (limit / size).min_elem();
        let (row, _) = ui.allocate_exact_size(vec2(width, scaled.y), Sense::hover());
        let rect = Rect::from_center_size(row.center(), scaled);
        let response = ui.interact(
            rect,
            ui.scope_id().with("fusion_comparison"),
            Sense::click_and_drag(),
        );
        if active && let Some(point) = response.interact_pointer_pos() {
            let uv = (rect.clamp(point) - rect.min) / rect.size();
            if response.clicked() {
                changed = Some([uv.x, uv.y]);
            }
            if response.dragged() {
                self.split = uv.x;
            }
        }
        let unit = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
        let x = rect.left() + self.split * rect.width();
        let painter = ui.painter();
        painter.image(photo.before.id(), rect, unit, Color32::WHITE);
        painter
            .with_clip_rect(Rect::from_min_max(pos2(x, rect.top()), rect.max))
            .image(photo.after.id(), rect, unit, Color32::WHITE);
        painter.vline(x, rect.y_range(), Stroke::new(1.0, Color32::WHITE));
        let marker = rect.min + vec2(self.center[0], self.center[1]) * rect.size();
        painter.circle_stroke(marker, 6., Stroke::new(3., Color32::BLACK));
        painter.circle_stroke(marker, 6., Stroke::new(1., Color32::WHITE));
        detail_pair(ui, detail);
        ui.small(tr("AgX preview. The DNG keeps the base dimensions and scales exposure uniformly if highlights exceed white."));
        changed
    }
}

fn detail_pair(ui: &mut Ui, pair: &Pair) {
    let edge = ((ui.available_width() - ui.spacing().item_spacing.x) * 0.5).clamp(1., 300.);
    ui.horizontal(|ui| {
        for (texture, text) in [
            (&pair.before, tr("Base detail")),
            (&pair.after, tr("Fused detail")),
        ] {
            ui.vertical(|ui| {
                ui.set_width(edge);
                ui.small(text);
                ui.add(egui::Image::new(texture).fit_to_exact_size(vec2(edge, edge)));
            });
        }
    });
}
