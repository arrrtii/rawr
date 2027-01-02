use super::super::ui_develop_view::fit_rect_aspect;
use super::{MAX_SOURCES, Map, Pin, Point, View};
use crate::{
    i18n::tr,
    theme,
    widgets::{TrackStyle, darkroom_slider},
};
use egui::{
    Align2, Button, Color32, Context, CursorIcon, FontId, Id, PointerButton, Pos2, Rect, Sense,
    Stroke, TextureHandle, Ui, Vec2, pos2, vec2,
};

pub(super) enum Action {
    None,
    Apply,
    Close,
}

#[derive(Default)]
pub(super) struct Panel {
    pub(super) image: Option<TextureHandle>,
    // Keep pin coordinates stable when a lower-resolution drag preview arrives.
    pub(super) aspect: Vec2,
    pub(super) map: Map,
    dragging: Option<Handle>,
}

#[derive(Clone, Copy)]
enum Handle {
    Source(usize),
    Shadow(usize),
}

fn point(bounds: Rect, uv: Point) -> Pos2 {
    bounds.min + Vec2::from(uv) * bounds.size()
}

fn coords(bounds: Rect, p: Pos2) -> Point {
    ((bounds.clamp(p) - bounds.min) / bounds.size()).into()
}

fn sliders(ui: &mut Ui, pin: &mut Pin, view: &mut View, has_slot: bool) {
    ui.add_space(5.);
    if ui
        .checkbox(&mut pin.neutralize, tr("Neutralize sampled color"))
        .changed()
    {
        *view = View::Adjusted;
    }
    let shadow = pin.shadow.is_some();
    let default = Pin::new(pin.uv);
    let exposure_label = if shadow { tr("Lift") } else { tr("Exposure") };
    let exposure_range = if shadow { 0.0..=4. } else { -4.0..=4. };
    for (label, value, range, reset, suffix, decimals) in [
        (
            exposure_label,
            &mut pin.exposure,
            exposure_range,
            if shadow { 1. } else { 0. },
            " EV",
            2,
        ),
        (tr("Temp"), &mut pin.temperature, -100.0..=100., 0., "", 0),
        (tr("Tint"), &mut pin.tint, -100.0..=100., 0., "", 0),
        (
            tr("Reach"),
            &mut pin.reach,
            0.0..=100.,
            default.reach,
            "%",
            0,
        ),
        (
            tr("Spill"),
            &mut pin.spill,
            0.0..=100.,
            default.spill,
            "%",
            0,
        ),
    ] {
        let is_area = suffix == "%";
        let result = darkroom_slider(
            ui,
            label,
            value,
            range,
            reset,
            decimals,
            suffix,
            TrackStyle::Neutral,
        );
        if result.changed && (!is_area || *view == View::Original) {
            *view = View::Adjusted;
        }
    }
    ui.weak(tr(
        "Reach sets the radius. Spill includes less similar colors and tones.",
    ));
    ui.separator();
    let mut shift = shadow;
    if ui
        .add_enabled(
            shadow || has_slot,
            egui::Checkbox::new(&mut shift, tr("Shift shadow")),
        )
        .changed()
    {
        pin.shadow = shift.then(|| {
            let [x, y] = pin.uv;
            [if x < 0.5 { x + 0.18 } else { x - 0.18 }, y]
        });
        if shift && pin.exposure <= 0. {
            pin.exposure = 1.;
        }
        *view = View::Adjusted;
    }
    if shift {
        ui.weak(tr("Drag the blue handle to place a darkened copy. Lift brightens the original shadow and controls the new shadow."));
    }
    if ui.small_button(tr("Reset source")).clicked() {
        *pin = default;
        *view = View::Coverage;
    }
}

impl Panel {
    fn select_or_add(&mut self, bounds: Rect, pos: Pos2, free: usize) -> Option<Handle> {
        for (i, pin) in self.map.pins.iter().enumerate().rev() {
            if let Some(to) = pin.shadow
                && point(bounds, to).distance(pos) <= 12.
            {
                self.map.active = i;
                return Some(Handle::Shadow(i));
            }
            if point(bounds, pin.uv).distance(pos) <= 13. {
                self.map.active = i;
                return Some(Handle::Source(i));
            }
        }
        let count = self.map.pins.len();
        if count >= MAX_SOURCES || self.map.mask_count() >= free {
            return None;
        }
        self.map.active = count;
        self.map.pins.push(Pin::new(coords(bounds, pos)));
        self.map.view = View::Coverage;
        Some(Handle::Source(count))
    }

    fn move_handle(&mut self, handle: Handle, uv: Point) {
        match handle {
            Handle::Source(index) => self.map.pins[index].uv = uv,
            Handle::Shadow(index) => self.map.pins[index].shadow = Some(uv),
        }
    }

    fn canvas(&mut self, ui: &mut Ui, size: Vec2, free: usize) {
        let Some(image) = &self.image else { return };
        let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
        let bounds = fit_rect_aspect(outer, self.aspect);
        ui.painter().rect_filled(outer, 3., theme::BG_CANVAS);
        ui.painter().image(
            image.id(),
            bounds,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );
        let response = ui
            .interact(
                bounds,
                ui.scope_id().with("pin_canvas"),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(CursorIcon::Crosshair);
        if response.clicked_by(PointerButton::Primary)
            && let Some(p) = response.interact_pointer_pos()
        {
            self.select_or_add(bounds, p, free);
        }
        if response.drag_started_by(PointerButton::Primary)
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            self.dragging = self.select_or_add(bounds, p, free);
        }
        if let Some(handle) = self.dragging {
            if let Some(p) = response.interact_pointer_pos() {
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                self.move_handle(handle, coords(bounds, p));
            }
            if !response.dragged_by(PointerButton::Primary) {
                self.dragging = None;
            }
        }
        let painter = ui.painter_at(outer);
        for (i, pin) in self.map.pins.iter().enumerate() {
            let p = point(bounds, pin.uv);
            if let Some(to) = pin.shadow {
                let to = point(bounds, to);
                painter.line_segment([p, to], Stroke::new(3., Color32::BLACK));
                painter.line_segment([p, to], Stroke::new(1., Color32::WHITE));
                painter.circle_filled(to, 8., Color32::from_rgb(44, 131, 229));
                painter.circle_stroke(to, 8., Stroke::new(1.5, Color32::WHITE));
            }
            let color = if i == self.map.active {
                theme::appearance(ui).accent()
            } else {
                Color32::WHITE
            };
            painter.circle_filled(p, 10., Color32::BLACK);
            painter.circle_stroke(p, 10., Stroke::new(2., color));
            painter.text(
                p,
                Align2::CENTER_CENTER,
                (i + 1).to_string(),
                FontId::proportional(12.),
                color,
            );
        }
    }

    fn source_controls(&mut self, ui: &mut Ui, free: usize) {
        if self.map.pins.is_empty() {
            ui.label(tr("Click a patch lit by the first light, then click another patch to separate the two. Drag a numbered pin to resample."));
            ui.weak(tr("Use a neutral surface for white balance. Avoid clipped highlights and saturated objects."));
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Source"));
            for index in 0..self.map.pins.len() {
                ui.selectable_value(&mut self.map.active, index, (index + 1).to_string());
            }
            if ui.small_button(tr("Remove")).clicked() {
                self.map.pins.remove(self.map.active);
                self.map.active = self.map.active.saturating_sub(1);
                self.dragging = None;
            }
        });
        let index = self.map.active;
        let has_slot = self.map.mask_count() < free;
        let has_room = has_slot && self.map.pins.len() < MAX_SOURCES;
        if let Some(pin) = self.map.pins.get_mut(index) {
            let view = &mut self.map.view;
            ui.push_id(("light_source", index), |ui| {
                sliders(ui, pin, view, has_slot)
            });
            if has_room {
                ui.separator();
                ui.label(tr("Click to add another source. Drag a pin to resample."));
            }
        }
    }

    pub(super) fn show(&mut self, ctx: &Context, free: usize, applying: bool) -> Action {
        let mut action = Action::None;
        let modal = egui::Modal::new(Id::unique("light_mapping")).show(ctx, |ui| {
            let size = ctx.content_rect().size() - vec2(56., 76.);
            let width = size.x.clamp(270., 1160.);
            let height = (size.y - 100.).clamp(150., 690.);
            ui.set_width(width);
            ui.horizontal_wrapped(|ui| {
                ui.heading(tr("Light Mapping"));
                if ui.button(tr("Cancel")).clicked() {
                    action = Action::Close;
                }
                if self.image.is_none() || applying {
                    ui.spinner();
                    ui.label(if applying {
                        tr("Creating masks…")
                    } else {
                        tr("Preparing preview…")
                    });
                } else if ui
                    .add_enabled(
                        !self.map.pins.is_empty(),
                        Button::new(tr("Create editable masks")),
                    )
                    .clicked()
                {
                    action = Action::Apply;
                }
            });
            if self.image.is_none() || applying {
                return;
            }
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.map.view, View::Original, tr("Original"));
                ui.selectable_value(&mut self.map.view, View::Adjusted, tr("Adjusted"));
                ui.selectable_value(&mut self.map.view, View::Coverage, tr("Selected mask"));
            });
            ui.separator();
            if width >= 700. {
                ui.horizontal_top(|ui| {
                    let w = width - 295. - ui.spacing().item_spacing.x;
                    self.canvas(ui, vec2(w, height), free);
                    ui.vertical(|ui| {
                        ui.set_width(295.);
                        egui::ScrollArea::vertical()
                            .max_height(height)
                            .show(ui, |ui| self.source_controls(ui, free));
                    });
                });
            } else {
                egui::ScrollArea::vertical()
                    .max_height(height)
                    .show(ui, |ui| {
                        self.canvas(ui, vec2(ui.available_width(), height * 0.55), free);
                        self.source_controls(ui, free);
                    });
            }
            ui.weak(tr(
                "Reduced preview estimates the adjustment. Fine-tune the result in Masks.",
            ));
        });
        if modal.should_close() {
            Action::Close
        } else {
            action
        }
    }
}
