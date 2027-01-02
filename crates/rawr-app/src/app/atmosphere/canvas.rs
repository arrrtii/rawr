//! Interactive canvas and handle overlays (Fog Start pin + Sun ray origin)
//! for Depth-Aware Atmosphere.

use super::super::ui_develop_view::fit_rect_aspect;
use super::filters::sample_relight_distance;
use super::settings::{Point, Settings, View};
use crate::{i18n::tr, theme};
use egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontId, PointerButton, Pos2, Rect, Sense, Stroke,
    TextureHandle, Ui, Vec2, pos2, vec2,
};
use rawr_core::RelightDepth;
use std::f32::consts::TAU;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DragHandle {
    FogStart,
    Sun,
}

fn to_screen(bounds: Rect, uv: Point) -> Pos2 {
    bounds.min + Vec2::from(uv) * bounds.size()
}

fn to_uv(bounds: Rect, pos: Pos2) -> Point {
    let clamped = bounds.clamp(pos);
    let size = bounds.size();
    [
        ((clamped.x - bounds.min.x) / size.x.max(1.0)).clamp(0.0, 1.0),
        ((clamped.y - bounds.min.y) / size.y.max(1.0)).clamp(0.0, 1.0),
    ]
}

fn pick_handle(
    settings: &Settings,
    place_sun: bool,
    bounds: Rect,
    pos: Pos2,
    shift: bool,
) -> DragHandle {
    let show_sun = settings.uses_sun() || place_sun;
    if show_sun && to_screen(bounds, settings.sun_uv).distance(pos) <= 15.0 {
        return DragHandle::Sun;
    }
    if to_screen(bounds, settings.fog_start_uv).distance(pos) <= 15.0 {
        return DragHandle::FogStart;
    }
    if place_sun || shift {
        DragHandle::Sun
    } else {
        DragHandle::FogStart
    }
}

fn update_fog_pin(settings: &mut Settings, uv: Point, depth: Option<&RelightDepth>) {
    settings.fog_start_uv = uv;
    if let Some(map) = depth {
        settings.fog_start_depth = sample_relight_distance(map, uv);
    }
    if settings.view == View::Original {
        settings.view = View::Atmosphere;
    }
}

fn update_sun_pin(settings: &mut Settings, uv: Point) {
    settings.sun_uv = uv;
    if !settings.uses_sun() {
        settings.rays_intensity = 55.0;
    }
    if settings.view == View::Original {
        settings.view = View::Atmosphere;
    }
}

pub(super) struct CanvasState<'a> {
    pub(super) image: &'a TextureHandle,
    pub(super) aspect: Vec2,
    pub(super) depth: Option<&'a RelightDepth>,
    pub(super) settings: &'a mut Settings,
    pub(super) place_sun: &'a mut bool,
    pub(super) dragging: &'a mut Option<DragHandle>,
}

pub(super) fn show_canvas(ui: &mut Ui, size: Vec2, state: CanvasState<'_>) {
    let CanvasState {
        image,
        aspect,
        depth,
        settings,
        place_sun,
        dragging,
    } = state;

    let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
    let bounds = fit_rect_aspect(outer, aspect);
    ui.painter().rect_filled(outer, 3.0, theme::BG_CANVAS);
    ui.painter().image(
        image.id(),
        bounds,
        Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
        Color32::WHITE,
    );

    let response = ui
        .interact(
            bounds,
            ui.scope_id().with("atmosphere_canvas"),
            Sense::click_and_drag(),
        )
        .on_hover_cursor(CursorIcon::Crosshair);
    let shift = ui.input(|i| i.modifiers.shift);

    if response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let handle = pick_handle(settings, *place_sun, bounds, pos, shift);
        let uv = to_uv(bounds, pos);
        match handle {
            DragHandle::FogStart => update_fog_pin(settings, uv, depth),
            DragHandle::Sun => {
                update_sun_pin(settings, uv);
                *place_sun = false;
            }
        }
    }
    if response.drag_started_by(PointerButton::Primary)
        && let Some(pos) = ui.input(|i| i.pointer.press_origin())
    {
        let handle = pick_handle(settings, *place_sun, bounds, pos, shift);
        *dragging = Some(handle);
        let uv = to_uv(bounds, pos);
        match handle {
            DragHandle::FogStart => update_fog_pin(settings, uv, depth),
            DragHandle::Sun => update_sun_pin(settings, uv),
        }
    }
    if let Some(handle) = *dragging {
        if let Some(pos) = response.interact_pointer_pos() {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            let uv = to_uv(bounds, pos);
            match handle {
                DragHandle::FogStart => update_fog_pin(settings, uv, depth),
                DragHandle::Sun => update_sun_pin(settings, uv),
            }
        }
        if !response.dragged_by(PointerButton::Primary) {
            *dragging = None;
            *place_sun = false;
        }
    } else if let Some(hover) = response.hover_pos() {
        let near_sun = (settings.uses_sun() || *place_sun)
            && to_screen(bounds, settings.sun_uv).distance(hover) <= 15.0;
        let near_fog = to_screen(bounds, settings.fog_start_uv).distance(hover) <= 15.0;
        if near_sun || near_fog {
            ui.ctx().set_cursor_icon(CursorIcon::Grab);
        }
    }

    let painter = ui.painter_at(outer);
    paint_fog_pin(&painter, bounds, settings, *dragging);
    if settings.uses_sun() || *place_sun {
        paint_sun_handle(&painter, bounds, settings.sun_uv, *dragging);
    }
}

fn paint_fog_pin(
    painter: &egui::Painter,
    bounds: Rect,
    settings: &Settings,
    dragging: Option<DragHandle>,
) {
    let center = to_screen(bounds, settings.fog_start_uv);
    let active = dragging == Some(DragHandle::FogStart);
    let accent = Color32::from_rgb(56, 214, 224);
    let r = if active { 11.0 } else { 9.5 };
    painter.circle_filled(center, r, Color32::from_black_alpha(180));
    painter.circle_stroke(center, r, Stroke::new(2.0, accent));
    painter.circle_filled(center, 2.5, accent);

    let badge = format!("{}%", (settings.fog_start_depth * 100.0).round() as i32);
    let label_pos = pos2(center.x, (center.y - r - 10.0).max(bounds.top() + 9.0));
    let galley = painter.layout_no_wrap(badge, FontId::proportional(11.0), Color32::WHITE);
    let pill = Rect::from_center_size(label_pos, galley.size() + vec2(8.0, 3.0));
    painter.rect_filled(pill, CornerRadius::same(3), Color32::from_black_alpha(185));
    painter.galley(pill.min + vec2(4.0, 1.5), galley, Color32::WHITE);
}

fn paint_sun_handle(
    painter: &egui::Painter,
    bounds: Rect,
    sun_uv: Point,
    dragging: Option<DragHandle>,
) {
    let center = to_screen(bounds, sun_uv);
    let active = dragging == Some(DragHandle::Sun);
    let gold = Color32::from_rgb(255, 206, 86);
    let core_r = if active { 9.5 } else { 8.0 };

    painter.circle_stroke(
        center,
        core_r + 8.0,
        Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 210, 96, 120)),
    );
    for i in 0..8 {
        let ang = (i as f32 / 8.0) * TAU;
        let dir = vec2(ang.cos(), ang.sin());
        let a = center + dir * (core_r + 3.0);
        let b = center + dir * (core_r + 8.0);
        painter.line_segment([a, b], Stroke::new(2.5, Color32::from_black_alpha(160)));
        painter.line_segment([a, b], Stroke::new(1.4, gold));
    }
    painter.circle_filled(center, core_r, Color32::from_black_alpha(180));
    painter.circle_stroke(center, core_r, Stroke::new(2.0, gold));
    painter.circle_filled(center, core_r * 0.45, gold);
    painter.text(
        pos2(
            center.x,
            (center.y + core_r + 14.0).min(bounds.bottom() - 8.0),
        ),
        Align2::CENTER_CENTER,
        tr("Sun"),
        FontId::proportional(11.0),
        gold,
    );
}
