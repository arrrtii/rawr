use super::{Action, Category, Effect, Mode, Request, Review};
use crate::{i18n::tr, theme};
use egui::{Color32, Context, Id, Pos2, Rect, Sense, Stroke, TextureHandle, Ui, Vec2, pos2, vec2};
use rawr_core::EditRecipe;

fn swatch(ui: &mut Ui, rgb: [u16; 3]) {
    let [r, g, b] = rgb.map(|c| (c >> 8) as u8);
    let (chip, _) = ui.allocate_exact_size(Vec2::splat(14.), Sense::hover());
    ui.painter()
        .rect_filled(chip, 2, Color32::from_rgb(r, g, b));
    ui.monospace(format!("#{r:02X}{g:02X}{b:02X}"))
        .on_hover_text(tr_format!(
            "16-bit sRGB · {0} / {1} / {2}",
            rgb[0],
            rgb[1],
            rgb[2]
        ));
}

fn paint_pair(
    ui: &Ui,
    rect: Rect,
    uv: Rect,
    after: &TextureHandle,
    other: Option<&TextureHandle>,
    split: f32,
) {
    let painter = ui.painter_at(rect);
    painter.image(after.id(), rect, uv, Color32::WHITE);
    if let Some(other) = other {
        let x = rect.left() + rect.width() * split;
        painter
            .with_clip_rect(rect.with_max_x(x))
            .image(other.id(), rect, uv, Color32::WHITE);
        painter.vline(x, rect.y_range(), Stroke::new(1., Color32::WHITE));
    }
}

// Clip the photo within the loupe instead of stretching edge texels.
fn loupe(ui: &mut Ui, photo: &TextureHandle, alt: Option<&TextureHandle>, uv: [f32; 2], zoom: f32) {
    let (bounds, _) = ui.allocate_exact_size(vec2(ui.available_width(), 130.), Sense::hover());
    let size = photo.resolution_vec2() * zoom / ui.ctx().pixels_per_point();
    let image = Rect::from_min_size(bounds.center() - size * Vec2::from(uv), size);
    let crop = image.intersect(bounds);
    let to_uv = |p: Pos2| ((p - image.min) / size).to_pos2();
    ui.painter().rect_filled(bounds, 2, theme::BG_CANVAS);
    let split = (bounds.center().x - crop.left()) / crop.width();
    paint_pair(
        ui,
        crop,
        Rect::from_min_max(to_uv(crop.min), to_uv(crop.max)),
        photo,
        alt,
        split,
    );
    let painter = ui.painter_at(bounds);
    painter.circle_stroke(bounds.center(), 5., Stroke::new(2., Color32::BLACK));
    painter.circle_stroke(bounds.center(), 5., Stroke::new(1., Color32::WHITE));
}

impl Review {
    pub(super) fn panel(&mut self, ctx: &Context, r: &EditRecipe) -> Action {
        let mut action = Action::None;
        let modal = egui::Modal::new(Id::unique("develop-inspection")).show(ctx, |ui| {
            let size = ctx.content_rect().size() - vec2(60., 136.);
            ui.set_width(size.x.clamp(420., 1320.));
            self.header(ui, &mut action);
            ui.separator();
            if let Some(err) = &self.error {
                ui.colored_label(ui.visuals().error_fg_color, err);
            }
            if self.photo.is_none() {
                if self.busy {
                    ui.label(tr("Rendering the photo…"));
                }
                return;
            }
            let h = size.y.clamp(245., 810.);
            ui.horizontal_top(|ui| {
                let rail = (ui.available_width() * 0.32).clamp(210., 298.);
                let w = (ui.available_width() - rail - ui.spacing().item_spacing.x).max(100.);
                let layout = egui::Layout::top_down(egui::Align::Min);
                let focus = ui
                    .allocate_ui_with_layout(vec2(w, h), layout, |ui| {
                        ui.set_width(w);
                        let focus = self.canvas(ui, h - 46.);
                        self.caption(ui);
                        focus
                    })
                    .inner;
                ui.allocate_ui_with_layout(vec2(rail, h), layout, |ui| {
                    ui.set_width(rail);
                    self.sidebar(ui, h, focus, r, &mut action);
                });
            });
        });
        if modal.should_close() {
            Action::Close
        } else {
            action
        }
    }

    fn header(&mut self, ui: &mut Ui, action: &mut Action) {
        ui.horizontal_wrapped(|ui| {
            if self.compose.is_some() {
                ui.strong(tr("Pixel Inspector"));
                ui.weak(tr("Compose layers"));
            } else {
                for mode in [Mode::Inspect, Mode::Compare, Mode::Guard] {
                    if ui
                        .selectable_label(self.mode == mode, mode.title())
                        .clicked()
                        && mode != self.mode
                    {
                        self.mode = mode;
                        self.refresh();
                    }
                }
            }
            ui.separator();
            let button = egui::Button::selectable(self.native, tr("Full size"));
            if ui
                .add_enabled(!self.busy, button)
                .on_hover_text(tr(
                    "Use the full image for close inspection. This takes more memory.",
                ))
                .clicked()
            {
                *action = Action::Resize;
            }
            if ui.button(tr("Close")).clicked() {
                *action = Action::Close;
            }
            if self.busy {
                ui.spinner();
            }
        });
    }

    fn sidebar(
        &mut self,
        ui: &mut Ui,
        h: f32,
        focus: [f32; 2],
        r: &EditRecipe,
        action: &mut Action,
    ) {
        ui.horizontal(|ui| {
            for n in [1, 2, 3, 4] {
                ui.selectable_value(&mut self.zoom, n as f32, format!("{}%", n * 100));
            }
        });
        if let Some(tex) = &self.photo {
            loupe(ui, tex, self.alternative.as_ref(), focus, self.zoom);
        }
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt(("pixel-controls", self.mode as u8))
            .max_height((h - 170.).max(60.))
            .show(ui, |ui| match self.mode {
                Mode::Inspect => self.inspector(ui, r, action),
                Mode::Guard => self.warnings(ui, r, action),
                Mode::Compare => self.categories(ui),
            });
    }

    fn caption(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if let Some(photo) = &self.photo {
                let [w, h] = photo.resolution();
                let kind = if self.native {
                    tr("Full size")
                } else {
                    tr("Preview")
                };
                ui.weak(tr_format!("{0} · {1} × {2}", kind, w, h));
            }
            if self.alternative.is_some() {
                ui.label(if self.mode == Mode::Guard {
                    tr("Restored")
                } else {
                    tr("Without")
                });
                ui.add(egui::Slider::new(&mut self.split, 0.0..=1.0).show_value(false));
                ui.label(tr("Current"));
            }
        });
    }

    fn canvas(&mut self, ui: &mut Ui, h: f32) -> [f32; 2] {
        let Some(photo) = &self.photo else {
            return self.point;
        };
        let size = photo.resolution_vec2();
        let (outer, _) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::hover());
        let rect = Rect::from_center_size(outer.center(), size * (outer.size() / size).min_elem());
        let response = ui
            .interact(
                rect,
                ui.scope_id().with("review-pick"),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(egui::CursorIcon::Crosshair);
        ui.painter().rect_filled(outer, 2, theme::BG_CANVAS);
        paint_pair(
            ui,
            rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            photo,
            self.alternative.as_ref(),
            self.split,
        );
        let point_at = |pos: Pos2| {
            let p = (rect.clamp(pos) - rect.min) / rect.size();
            [p.x, p.y]
        };
        let hover = response.hover_pos().map(point_at);
        let mut picked = None;
        if (response.clicked() || response.drag_stopped())
            && let Some(pos) = response.interact_pointer_pos()
        {
            picked = Some(point_at(pos));
        }
        let step = ui.input(|i| {
            use egui::Key::*;
            let axis = |a, b| i.key_pressed(a) as i32 - i.key_pressed(b) as i32;
            vec2(
                axis(ArrowRight, ArrowLeft) as f32,
                axis(ArrowDown, ArrowUp) as f32,
            )
        });
        if step != Vec2::ZERO {
            picked = Some(
                (Vec2::from(self.point) + step / (size - Vec2::splat(1.)).max(Vec2::splat(1.)))
                    .clamp(Vec2::ZERO, Vec2::splat(1.))
                    .into(),
            );
        }
        if let Some(p) = picked {
            self.point = p;
            if self.mode == Mode::Inspect {
                self.refresh();
            }
        }
        let marker = rect.min + Vec2::from(self.point) * rect.size();
        ui.painter()
            .circle_stroke(marker, 6., Stroke::new(3., Color32::BLACK));
        ui.painter()
            .circle_stroke(marker, 6., Stroke::new(1.5, theme::ACCENT_COPPER));
        if step != Vec2::ZERO {
            self.point
        } else {
            hover.unwrap_or(self.point)
        }
    }

    fn categories(&mut self, ui: &mut Ui) {
        ui.strong(tr("Compare one group"));
        ui.weak(tr(
            "Move over the image to magnify it. Click to keep the loupe in place.",
        ));
        for category in Category::ALL {
            if ui
                .selectable_value(&mut self.category, category, category.label())
                .changed()
            {
                self.refresh();
            }
        }
        ui.weak(tr("Lighting includes mapped and virtual lights. Retouching includes healing and portrait masks."));
    }

    fn inspector(&mut self, ui: &mut Ui, r: &EditRecipe, action: &mut Action) {
        if let Some(rgb) = self.rgb {
            ui.horizontal(|ui| {
                ui.label(tr("Current"));
                swatch(ui, rgb);
            });
        }
        ui.weak(tr(
            "Click a point or use the arrow keys. Choose an edit to see the result without it.",
        ));
        let mut choose = None;
        if let Some(effect) = self.selected
            && ui.button(tr("Go to adjustment")).clicked()
        {
            *action = Action::Jump(effect);
        }
        if self.values.is_empty() && !self.busy && self.error.is_none() {
            ui.label(tr("No measured edits at this point."));
        }
        for item in &self.values {
            ui.separator();
            let title = if let Effect::Layer(i) = item.effect {
                tr_format!("Layer {0} · {1}", i + 1, &self.layers[i])
            } else {
                item.effect.title(r)
            };
            if ui
                .selectable_label(self.selected == Some(item.effect), title)
                .clicked()
            {
                choose = Some(item.effect);
            }
            ui.horizontal(|ui| {
                swatch(ui, item.without);
                ui.weak(tr_format!(
                    "Change {0}%",
                    format!("{:.2}", item.delta as f32 / 655.35)
                ))
                .on_hover_text(tr(
                    "Largest absolute change in any sRGB channel, with only this edit bypassed.",
                ));
            });
        }
        if let Some(effect) = choose {
            self.selected = Some(effect);
            self.request(Request::Variant(effect));
        }
    }

    fn warnings(&mut self, ui: &mut Ui, r: &EditRecipe, action: &mut Action) {
        ui.weak(tr("Check for lost texture or unusually bright eyes and teeth. Review each suggestion at full size."));
        if self.findings.is_empty() {
            if !self.busy && self.error.is_none() {
                ui.label(
                    if r.masks.iter().any(|m| super::guard::screen(m).is_some()) {
                        tr("No strong warning signs at this resolution.")
                    } else {
                        tr("No eligible smoothing, eye or teeth adjustments.")
                    },
                );
            }
            return;
        }
        let mut choose = None;
        for (i, item) in self.findings.iter().enumerate() {
            let effect = Effect::Mask(item.index);
            if ui
                .selectable_label(self.selected == Some(effect), item.label())
                .clicked()
            {
                choose = Some(i);
            }
            ui.weak(effect.title(r));
        }
        if let Some(i) = choose {
            self.select_warning(i);
        }
        let Some(Effect::Mask(i)) = self.selected else {
            return;
        };
        ui.separator();
        ui.label(tr("Reduce this mask’s adjustments"));
        if ui
            .add(egui::Slider::new(&mut self.recovery, 1..=100).suffix("%"))
            .changed()
        {
            self.request(Request::Variant(Effect::Restore(i, self.recovery)));
        }
        if ui
            .add_enabled(
                !self.busy && self.alternative.is_some(),
                egui::Button::new(tr("Apply to this mask")),
            )
            .clicked()
        {
            *action = Action::Apply(i, self.recovery);
        }
        if ui.button(tr("Edit mask manually")).clicked() {
            *action = Action::Jump(Effect::Mask(i));
        }
    }
}
