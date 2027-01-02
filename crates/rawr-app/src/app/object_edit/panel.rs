use super::{Action, Kind, Pick, Session, selection};
use crate::i18n::tr;
use egui::{Color32, Context, Id, Pos2, Rect, Sense, Ui, Vec2, pos2, vec2};
use rawr_ai::{AiMaskTarget as Target, PeopleMaskPart as Part};

const WIDTH: f32 = 265.0;

fn popover(bounds: Rect, point: Pos2, dock: bool, height: f32) -> Rect {
    let w = WIDTH.min(bounds.width());
    let h = height.min(bounds.height());
    let x = if dock {
        bounds.right() - w
    } else if point.x + w + 20.0 < bounds.right() {
        point.x + 20.0
    } else {
        point.x - w - 20.0
    };
    let y = if dock { bounds.top() } else { point.y - 32.0 };
    Rect::from_min_size(
        pos2(
            x.clamp(bounds.left(), (bounds.right() - w).max(bounds.left())),
            y.clamp(bounds.top(), (bounds.bottom() - h).max(bounds.top())),
        ),
        vec2(w, h),
    )
}

impl Session {
    pub(super) fn show(&mut self, ctx: &Context, batch: bool) -> Action {
        let mut action = Action::Edit;
        let modal = egui::Modal::new(Id::unique("object-edit")).show(ctx, |ui| {
            let size = (ctx.content_rect().size() - vec2(64., 72.))
                .min(vec2(1540., 1100.))
                .max(vec2(300., 280.));
            ui.set_width(size.x);
            let top = ui.cursor().min.y;
            ui.horizontal_wrapped(|ui| {
                ui.strong(tr("Edit Object"));
                let prev = self.request.selection.kind;
                egui::ComboBox::from_id_salt("object-kind")
                    .selected_text(tr(prev.label()))
                    .show_ui(ui, |ui| {
                        for kind in Kind::choices() {
                            ui.selectable_value(
                                &mut self.request.selection.kind,
                                kind,
                                tr(kind.label()),
                            );
                        }
                    });
                if prev != self.request.selection.kind {
                    self.request.selection.points.truncate(1);
                    self.pick = Pick::Select;
                }
                ui.separator();
                ui.selectable_value(&mut self.pick, Pick::Select, tr("Select"));
                ui.add_enabled_ui(!self.request.selection.points.is_empty(), |ui| {
                    ui.selectable_value(&mut self.pick, Pick::Include, tr("+ Include"));
                    ui.selectable_value(&mut self.pick, Pick::Exclude, tr("− Exclude"));
                    if ui
                        .add_enabled(
                            self.request.selection.points.len() > 1,
                            egui::Button::new(tr("Undo point")),
                        )
                        .clicked()
                    {
                        self.request.selection.points.pop();
                    }
                });
                if ui
                    .checkbox(&mut self.replace, tr("Replace Color"))
                    .changed()
                {
                    self.set_replacement();
                    self.pick = Pick::Select;
                    self.request.overlay = !self.replace;
                }
                ui.checkbox(&mut self.request.overlay, tr("Mask"));
                ui.checkbox(&mut self.compare, tr("Before"));
                ui.checkbox(&mut self.docked, tr("Dock controls"));
            });
            ui.separator();
            let height = (size.y - (ui.cursor().min.y - top) - 65.).max(120.);
            self.canvas(ui, vec2(size.x, height));
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                if ui.button(tr("Cancel")).clicked() {
                    action = Action::Cancel
                }
                ui.add_enabled_ui(
                    !self.pending && self.mask.is_some() && self.error.is_none(),
                    |ui| {
                        if ui.button(tr("Create editable mask")).clicked() {
                            action = Action::Apply
                        }
                        if self.detected == Kind::Landscape(Target::LandscapeArchitecture)
                            && ui
                                .button(tr("Apply & guide perspective…"))
                                .on_hover_text(tr("Open Guided Upright for the whole photo."))
                                .clicked()
                        {
                            action = Action::Perspective;
                        }
                        if batch && ui.button(tr("Apply here & review selection…")).clicked() {
                            action = Action::Review
                        }
                    },
                );
                if self.pending {
                    ui.spinner();
                    ui.weak(tr(if self.original.is_none() {
                        "Preparing photo…"
                    } else if self.mask.is_none() {
                        "Selecting…"
                    } else {
                        "Updating…"
                    }));
                } else if let Some(e) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, e);
                } else {
                    ui.weak(tr(match self.pick {
                        Pick::Target | Pick::Source => "Click a color in the original photo.",
                        Pick::Include | Pick::Exclude => {
                            "Refine the object with additional points."
                        }
                        Pick::Select => "Click an object. Shift adds a point, Alt removes one.",
                    }));
                }
            });
        });
        if modal.should_close() {
            Action::Cancel
        } else {
            action
        }
    }

    fn canvas(&mut self, ui: &mut Ui, size: Vec2) {
        let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
        ui.painter().rect_filled(outer, 3, Color32::from_gray(17));
        let Some((frame, base)) = &self.original else {
            return;
        };
        let picking = matches!(self.pick, Pick::Target | Pick::Source);
        let texture = if self.compare || picking {
            base
        } else {
            self.preview.as_ref().unwrap_or(base)
        };
        let visible = !self.request.selection.points.is_empty() && !picking;
        let dock = self.docked && size.x > 480.;
        let mut region = outer;
        if visible && dock {
            region.max.x -= WIDTH + 10.
        }
        let dims = texture.resolution_vec2();
        let scale = (region.width() / dims.x).min(region.height() / dims.y);
        let rect = Rect::from_center_size(region.center(), dims * scale);
        ui.painter().image(
            texture.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );
        let mut panel = None;
        if visible {
            let at = |uv: [f32; 2]| rect.min + rect.size() * Vec2::from(uv);
            if !self.compare {
                for point in &self.request.selection.points {
                    let p = at(point.uv);
                    ui.painter().circle_filled(p, 5., Color32::BLACK);
                    ui.painter().circle_filled(
                        p,
                        3.5,
                        if point.positive {
                            Color32::LIGHT_GREEN
                        } else {
                            Color32::LIGHT_RED
                        },
                    );
                }
            }
            panel = Some(popover(
                outer.shrink(5.),
                at(self.request.selection.points[0].uv),
                dock,
                if self.replace { 410. } else { 210. },
            ));
        }
        let response = ui.interact(rect, ui.scope_id().with("object-pick"), Sense::click());
        if let Some(p) = response
            .hover_pos()
            .or_else(|| response.interact_pointer_pos())
            && rect.contains(p)
            && !panel.is_some_and(|r| r.contains(p))
        {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            let uv: [f32; 2] = ((p - rect.min) / rect.size()).into();
            if picking {
                let [r, g, b] = selection::sample(frame, uv);
                response.clone().on_hover_ui_at_pointer(|ui| {
                    let (chip, _) = ui.allocate_exact_size(Vec2::splat(22.), Sense::hover());
                    ui.painter()
                        .rect_filled(chip, 2, Color32::from_rgb(r, g, b));
                    ui.monospace(format!("#{r:02X}{g:02X}{b:02X}"));
                });
            }
            if response.clicked() {
                let mode = ui.input(|i| {
                    if i.modifiers.alt {
                        Pick::Exclude
                    } else if i.modifiers.shift {
                        Pick::Include
                    } else {
                        self.pick
                    }
                });
                self.click(uv, mode);
            }
        }
        if let Some(bounds) = panel {
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("object-card")
                    .max_rect(bounds)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            egui::Frame::popup(child.style()).show(&mut child, |ui| {
                ui.set_width((bounds.width() - 20.).max(120.));
                egui::ScrollArea::vertical()
                    .max_height((bounds.height() - 20.).max(40.))
                    .auto_shrink([false, true])
                    .show(ui, |ui| self.controls(ui));
            });
        }
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let label = if self.detected == Kind::Auto {
                self.request.selection.kind
            } else {
                self.detected
            };
            ui.strong(tr(label.label()));
            if ui.small_button(tr("Reset")).clicked() {
                self.request.adjustments = Default::default();
                self.request.edge = 0.0;
                self.set_replacement();
            }
        });
        let old = self.request.adjustments.clone();
        let a = &mut self.request.adjustments;
        ui.spacing_mut().slider_width = 104.;
        if let Some(c) = &mut a.replacement {
            ui.horizontal(|ui| {
                ui.label(tr("From"));
                ui.color_edit_button_srgb(&mut c.source);
                if ui.small_button(tr("Pick")).clicked() {
                    self.pick = Pick::Source;
                }
                ui.label(tr("To"));
                ui.color_edit_button_srgb(&mut c.target);
                if ui.small_button(tr("Pick")).clicked() {
                    self.pick = Pick::Target;
                }
            });
            let [r, g, b] = c.target;
            ui.monospace(format!("#{r:02X}{g:02X}{b:02X}"));
            ui.add(egui::Slider::new(&mut c.amount, 0..=100).text(tr("Amount")));
            ui.add(egui::Slider::new(&mut c.range, 0..=100).text(tr("Range")))
                .on_hover_text(tr("At 100 the whole mask changes color."));
            self.reference.show(ui, &mut c.target);
            ui.separator();
        }
        ui.add(
            egui::Slider::new(&mut a.exposure, -4.0..=4.0)
                .fixed_decimals(2)
                .text(tr("Exposure")),
        );
        let mut signed = |label: &'static str, value: &mut f32| {
            ui.add(
                egui::Slider::new(value, -100.0..=100.0)
                    .fixed_decimals(0)
                    .text(tr(label)),
            );
        };
        match self.detected {
            Kind::Person(Part::FaceSkin) => {
                signed("Warmth", &mut a.temperature);
                signed("Shadows", &mut a.shadows);
                ui.add(
                    egui::Slider::new(&mut a.skin_smooth, 0.0..=100.0)
                        .fixed_decimals(0)
                        .text(tr("Skin Smooth")),
                );
            }
            Kind::Person(Part::Eyes) => {
                signed("Iris detail", &mut a.texture);
                signed("Whites", &mut a.whites);
                signed("Sharpness", &mut a.sharpness);
            }
            Kind::Person(Part::Hair) => {
                signed("Detail", &mut a.texture);
                signed("Shine", &mut a.highlights);
                let mut edge = self.request.edge * 100.;
                if ui
                    .add(
                        egui::Slider::new(&mut edge, -100.0..=100.0)
                            .fixed_decimals(0)
                            .text(tr("Hair edge")),
                    )
                    .on_hover_text(tr(
                        "Grow or shrink the hair mask. Check flyaways in the mask overlay.",
                    ))
                    .changed()
                {
                    self.request.edge = edge * 0.01;
                    self.request.overlay = true;
                }
            }
            Kind::Person(Part::Clothes) => {
                signed("Fabric texture", &mut a.texture);
                signed("Contrast", &mut a.contrast);
                let mut soften = -a.clarity;
                if ui
                    .add(
                        egui::Slider::new(&mut soften, 0.0..=100.0)
                            .fixed_decimals(0)
                            .text(tr("Soften folds")),
                    )
                    .changed()
                {
                    a.clarity = -soften;
                }
            }
            Kind::Landscape(Target::LandscapeWater) => {
                signed("Reflections", &mut a.highlights);
                signed("Color shift", &mut a.hue_shift);
                let mut smooth = -a.texture;
                if ui
                    .add(
                        egui::Slider::new(&mut smooth, 0.0..=100.0)
                            .fixed_decimals(0)
                            .text(tr("Smoothness")),
                    )
                    .changed()
                {
                    a.texture = -smooth;
                }
            }
            Kind::Landscape(Target::LandscapeArchitecture) => {
                signed("Reflections", &mut a.highlights);
                signed("Clarity", &mut a.clarity);
                signed("Shadows", &mut a.shadows);
            }
            Kind::Landscape(Target::Sky) => {
                signed("Highlights", &mut a.highlights);
                signed("Dehaze", &mut a.dehaze);
                signed("Warmth", &mut a.temperature);
            }
            Kind::Landscape(_) => {
                signed("Texture", &mut a.texture);
                signed("Dehaze", &mut a.dehaze);
                signed("Contrast", &mut a.contrast);
            }
            _ => {
                signed("Texture", &mut a.texture);
                signed("Shadows", &mut a.shadows);
                signed("Contrast", &mut a.contrast);
            }
        }
        ui.add(
            egui::Slider::new(&mut a.saturation, -100.0..=100.0)
                .fixed_decimals(0)
                .text(tr("Saturation")),
        );
        if *a != old {
            self.request.overlay = false;
            self.compare = false;
        }
    }
}

#[test]
fn popup_is_kept_on_screen_and_away_from_clicked_detail() {
    let bounds = Rect::from_min_size(pos2(32., 22.), vec2(1024., 520.));
    for p in [bounds.left_top(), bounds.right_bottom(), bounds.center()] {
        let r = popover(bounds, p, false, 600.);
        assert!(bounds.contains_rect(r) && !r.contains(p));
    }
}
