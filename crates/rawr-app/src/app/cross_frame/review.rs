use super::{Message, Request, Row, Source, Tool, filename};
use crate::i18n::tr;
use egui::{Color32, Context, Id, Pos2, Rect, Sense, Stroke, TextureHandle, Ui, pos2, vec2};
use std::path::Path;

pub(super) enum Action {
    None,
    Close,
    Start(Request),
}

pub(super) struct Review {
    tool: Tool,
    base_label: String,
    image: Option<TextureHandle>,
    pub(super) busy: Option<String>,
    rows: Vec<Row>,
    current: usize,
    engine: String,
    warnings: Vec<String>,
    region: Option<Rect>,
    before: bool,
}

fn from_uv(rect: Rect, uv: Rect) -> Rect {
    Rect::from_min_max(
        rect.min + uv.min.to_vec2() * rect.size(),
        rect.min + uv.max.to_vec2() * rect.size(),
    )
}

fn coords(r: Rect) -> [f32; 4] {
    [r.min.x, r.min.y, r.max.x, r.max.y]
}

impl Review {
    pub(super) fn new(tool: Tool, base: &Path, frames: usize, automatic: bool) -> Self {
        Self {
            tool,
            base_label: if automatic {
                tr_format!("Base {0} · {1} nearby frames", filename(base), frames - 1)
            } else {
                tr_format!("Base {0} · {1} selected", filename(base), frames)
            },
            image: None,
            busy: Some(tr("Preparing preview…").into()),
            rows: Vec::new(),
            current: 0,
            engine: String::new(),
            warnings: Vec::new(),
            region: None,
            before: false,
        }
    }

    pub(super) fn receive(&mut self, message: Message) {
        match message {
            Message::Progress(msg) => self.busy = Some(msg),
            Message::Warning(msg) => self.warnings.push(msg),
            Message::Base(tex) => {
                self.image = Some(tex);
                if self.tool.draws_region() {
                    self.busy = None;
                }
            }
            Message::Reconstructed(generated, label) => {
                if let Some(row) = self.rows.first_mut() {
                    row.selected = row.options.len();
                    row.options.push(generated);
                }
                self.engine = label;
                self.busy = None;
                self.before = false;
            }
            Message::Review(rows, label) => {
                self.rows = rows;
                self.engine = label;
                self.busy = None;
                self.current = 0;
                self.before = false;
            }
            Message::Failed(_) | Message::Layers(_) => unreachable!(),
        }
    }

    fn preview(&mut self, ui: &mut Ui, height: f32) {
        let Some(image) = &self.image else { return };
        let sz = image.resolution_vec2();
        let available = vec2(ui.available_width(), height);
        let (outer, _) = ui.allocate_exact_size(available, Sense::hover());
        let bounds = Rect::from_center_size(outer.center(), sz * (available / sz).min_elem());
        let response = ui.interact(
            bounds,
            ui.scope_id().with("patch_photo"),
            Sense::click_and_drag(),
        );
        let unit = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
        ui.painter().image(image.id(), bounds, unit, Color32::WHITE);
        let accent = ui.visuals().selection.stroke.color;
        if self.tool.draws_region()
            && self.busy.is_none()
            && response.dragged()
            && let Some(start) = ui.input(|i| i.pointer.press_origin())
            && let Some(end) = response.interact_pointer_pos()
        {
            let uv = |p| ((bounds.clamp(p) - bounds.min) / bounds.size()).to_pos2();
            self.region = Some(Rect::from_two_pos(uv(start), uv(end)));
            self.rows.clear();
            self.engine.clear();
            self.warnings.clear();
        }
        for (i, row) in self.rows.iter().enumerate() {
            let rect = from_uv(bounds, row.rect);
            if !self.before && row.selected != 0 {
                ui.painter().image(
                    row.options[row.selected].texture.id(),
                    rect,
                    unit,
                    Color32::WHITE,
                );
            }
            if self.tool == Tool::Detail && !self.before {
                ui.painter().rect_stroke(
                    rect,
                    2,
                    Stroke::new(1., accent.gamma_multiply(0.75)),
                    egui::StrokeKind::Outside,
                );
            }
            if self.tool == Tool::Group {
                if response.clicked()
                    && response
                        .interact_pointer_pos()
                        .is_some_and(|p| rect.contains(p))
                {
                    self.current = i;
                }
                if !self.before {
                    let stroke = if i == self.current {
                        Stroke::new(2., accent)
                    } else {
                        Stroke::new(1., Color32::WHITE)
                    };
                    ui.painter()
                        .rect_stroke(rect, 3, stroke, egui::StrokeKind::Outside);
                    ui.painter().text(
                        rect.left_top(),
                        egui::Align2::LEFT_BOTTOM,
                        (i + 1).to_string(),
                        egui::FontId::proportional(14.),
                        stroke.color,
                    );
                }
            }
        }
        if let Some(region) = self.region
            && self.rows.is_empty()
        {
            let rect = from_uv(bounds, region);
            ui.painter()
                .rect_filled(rect, 1, accent.gamma_multiply(0.16));
            ui.painter()
                .rect_stroke(rect, 1, Stroke::new(1.5, accent), egui::StrokeKind::Outside);
        }
    }

    fn detail_comparison(&self, ui: &mut Ui) {
        if self.tool != Tool::Detail {
            return;
        }
        let Some(row) = self.rows.first() else {
            return;
        };
        if row.options.len() < 2 {
            return;
        }
        let base = &row.options[0];
        let picked = &row.options[row.selected];
        ui.horizontal_wrapped(|ui| {
            let card = |ui: &mut Ui,
                        heading: String,
                        choice: &super::OptionView,
                        subtitle: String| {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.set_width(168.);
                        ui.add(egui::Label::new(egui::RichText::new(&heading).strong()).truncate())
                            .on_hover_text(&heading);
                        ui.add(
                            egui::Image::new(&choice.texture)
                                .fit_to_exact_size(vec2(156., 104.))
                                .maintain_aspect_ratio(true),
                        );
                        ui.small(subtitle);
                    });
                });
            };
            let base_sharp = base
                .detail
                .map_or(0, |d| (d.sharpness * 100.).round() as u32);
            card(
                ui,
                tr("Base detail").to_owned(),
                base,
                tr_format!("Sharpness {0}", base_sharp),
            );
            let (sel_heading, sel_sub) = if row.selected == 0 {
                (
                    tr("Selected · Original").to_owned(),
                    tr("No change").to_owned(),
                )
            } else {
                let d = picked.detail;
                let rank = d.and_then(|v| v.rank).unwrap_or(row.selected);
                let gain = d
                    .and_then(|v| v.sharpness_ratio)
                    .map_or(0, |r| ((r - 1.0).max(0.0) * 100.).round() as u32);
                let sim = d
                    .and_then(|v| v.similarity)
                    .map_or(0, |s| (s * 100.).round() as u32);
                (
                    tr_format!("#{0} · {1}", rank, &picked.label),
                    tr_format!("+{0}% sharper · {1}% match", gain, sim),
                )
            };
            card(ui, sel_heading, picked, sel_sub);
        });
    }

    fn choices(&mut self, ui: &mut Ui) {
        if self.rows.is_empty() {
            return;
        }
        if self.tool == Tool::Group {
            ui.horizontal_wrapped(|ui| {
                for (i, row) in self.rows.iter().enumerate() {
                    let label = if row.selected == 0 {
                        format!("{}", i + 1)
                    } else {
                        format!("{} ·", i + 1)
                    };
                    ui.selectable_value(&mut self.current, i, label);
                }
                ui.label(tr(
                    "Select a face, then choose its frame. Estimates can miss blinks or smiles.",
                ));
            });
        }
        let row = &mut self.rows[self.current];
        egui::ScrollArea::horizontal()
            .id_salt(("burst_options", self.current))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (i, choice) in row.options.iter().enumerate() {
                        ui.vertical(|ui| {
                            ui.set_width(120.);
                            let label: String = if i == 0 {
                                if i == row.recommended && self.tool == Tool::Group {
                                    tr("Suggested").to_owned()
                                } else {
                                    tr("Original").to_owned()
                                }
                            } else if self.tool == Tool::Detail {
                                let rank = choice.detail.and_then(|d| d.rank).unwrap_or(i);
                                if i == row.recommended {
                                    tr_format!("#{0} · {1}", rank, tr("Suggested"))
                                } else {
                                    tr_format!("#{0}", rank)
                                }
                            } else if i == row.recommended {
                                tr("Suggested").to_owned()
                            } else {
                                tr("Use frame").to_owned()
                            };
                            let image = egui::Image::new(&choice.texture)
                                .fit_to_exact_size(vec2(104., 86.))
                                .maintain_aspect_ratio(true);
                            let response =
                                ui.add(egui::Button::image(image).selected(i == row.selected));
                            let name = ui.selectable_label(i == row.selected, label);
                            if response.clicked() || name.clicked() {
                                row.selected = i;
                                self.before = false;
                            }
                            ui.add(egui::Label::new(&choice.label).truncate())
                                .on_hover_text(&choice.label);
                            if let Some(e) = choice.expression {
                                ui.small(tr_format!(
                                    "Eyes {0} · Smile {1}",
                                    (e.eyes * 100.).round() as u32,
                                    (e.smile * 100.).round() as u32
                                ));
                                ui.small(tr_format!(
                                    "Sharpness {0}",
                                    (e.sharpness * 100.).round() as u32
                                ));
                            }
                            if let Some(d) = choice.detail {
                                if let (Some(ratio), Some(sim)) = (d.sharpness_ratio, d.similarity)
                                {
                                    let gain = ((ratio - 1.0).max(0.0) * 100.).round() as u32;
                                    ui.small(tr_format!(
                                        "+{0}% · {1}% match",
                                        gain,
                                        (sim * 100.).round() as u32
                                    ));
                                }
                                ui.small(tr_format!(
                                    "Sharpness {0}",
                                    (d.sharpness * 100.).round() as u32
                                ));
                            }
                        });
                    }
                });
            });
    }

    fn controls(&mut self, ui: &mut Ui) -> Action {
        let mut action = Action::None;
        if self.tool.draws_region() && self.rows.is_empty() {
            let max_area = if self.tool == Tool::Detail { 0.5 } else { 0.6 };
            let area = self
                .region
                .filter(|r| r.width().min(r.height()) >= 0.01 && r.area() <= max_area);
            if self.region.is_some() && area.is_none() {
                ui.label(if self.tool == Tool::Detail {
                    tr("Draw a box around the soft detail (1% to 50% of the frame).")
                } else {
                    tr("Draw a box at least 1% wide and tall, covering up to 60% of the frame.")
                });
            }
            let button_text = if self.tool == Tool::Detail {
                tr("Find sharper detail")
            } else {
                tr("Find background")
            };
            if ui
                .add_enabled(area.is_some(), egui::Button::new(button_text))
                .clicked()
                && let Some(rect) = area
            {
                self.busy = Some(
                    if self.tool == Tool::Detail {
                        tr("Analyzing sharpness and alignment…")
                    } else {
                        tr("Aligning frames…")
                    }
                    .into(),
                );
                action = Action::Start(Request::Search(coords(rect)));
            }
        } else if !self.rows.is_empty() {
            let chosen: Vec<_> = self
                .rows
                .iter()
                .enumerate()
                .filter(|(_, r)| r.selected != 0)
                .map(|(i, r)| (i, r.options[r.selected].source))
                .collect();
            if self.tool == Tool::Remove && self.rows[0].options.len() == 1 {
                ui.label(tr("No reliable background found. Reconstruct with Generative Fill or offline inpainting."));
                if ui.button(tr("Reconstruct")).clicked() {
                    self.busy = Some(tr("Reconstructing background…").into());
                    action = Action::Start(Request::Reconstruct(coords(self.rows[0].rect)));
                }
            } else if self.tool == Tool::Detail && self.rows[0].options.len() == 1 {
                ui.label(tr(
                    "No sharper matching frame found. Drag a different box or try another burst.",
                ));
            } else {
                if ui
                    .add_enabled(
                        !chosen.is_empty(),
                        egui::Button::new(tr_format!("Add to Compose ({0})", chosen.len())),
                    )
                    .clicked()
                {
                    self.busy = Some(tr("Preparing layers…").into());
                    action = Action::Start(Request::Apply(chosen));
                }
                if self.tool == Tool::Group && ui.button(tr("Use suggestions")).clicked() {
                    for row in &mut self.rows {
                        row.selected = row.recommended;
                    }
                }
                ui.checkbox(&mut self.before, tr("Show original"));
                if self.tool == Tool::Remove
                    && !self.rows[0]
                        .options
                        .iter()
                        .any(|o| matches!(o.source, Source::Reconstruction))
                    && ui.button(tr("No suitable frame? Reconstruct")).clicked()
                {
                    self.busy = Some(tr("Reconstructing background…").into());
                    action = Action::Start(Request::Reconstruct(coords(self.rows[0].rect)));
                }
            }
        }
        action
    }

    pub(super) fn show(&mut self, ctx: &Context) -> Action {
        let mut action = Action::None;
        let modal = egui::Modal::new(Id::unique("burst_composition")).show(ctx, |ui| {
            let available = ctx.content_rect().size() - vec2(56., 76.);
            ui.set_width(available.x.clamp(300., 1060.));
            ui.horizontal_wrapped(|ui| {
                ui.heading(self.tool.title());
                ui.label(&self.base_label);
                if ui.button(tr("Cancel")).clicked() { action = Action::Close; }
            });
            egui::ScrollArea::vertical().max_height((available.y-45.).max(130.)).show(ui, |ui| {
                ui.label(match self.tool {
                    Tool::Group => tr("Review the developed base and the proposed face layers before adding them to Compose."),
                    Tool::Remove => tr("Drag a box around the object with a small margin. RAWr checks selected photos, or nearby captures if you selected only one."),
                    Tool::Detail => tr("Drag a box around a soft detail such as an eye. RAWr ranks sharper aligned frames and rejects motion or changed expression."),
                });
                let preview_h = if self.tool == Tool::Detail && !self.rows.is_empty() {
                    (available.y - 440.).clamp(150., 460.)
                } else {
                    (available.y - 352.).clamp(170., 610.)
                };
                self.preview(ui, preview_h);
                if let Some(progress) = &self.busy {
                    ui.horizontal(|ui| { ui.spinner(); ui.label(progress); });
                    ctx.request_repaint_after(std::time::Duration::from_millis(150));
                    return;
                }
                if !self.engine.is_empty() {
                    ui.small(&self.engine);
                }
                self.detail_comparison(ui);
                self.choices(ui);
                ui.horizontal_wrapped(|ui| {
                    let next = self.controls(ui);
                    if !matches!(next, Action::None) { action = next; }
                });
                if let Some(warning) = self.warnings.first() {
                    ui.colored_label(ui.visuals().warn_fg_color, warning)
                        .on_hover_text(self.warnings.join("\n"));
                }
            });
        });
        if modal.should_close() {
            Action::Close
        } else {
            action
        }
    }
}
