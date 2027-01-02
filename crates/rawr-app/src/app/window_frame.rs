//! Main-window controls on desktops without the macOS titlebar overlay.
use crate::{i18n::tr, theme};
use egui::{
    Color32, CursorIcon, Id, Order, Rect, ResizeDirection, Sense, Stroke, StrokeKind, Ui,
    ViewportCommand, pos2, vec2,
};

pub(super) const HEIGHT: f32 = 36.;
pub(super) fn controls_width(screen_width: f32) -> f32 {
    if screen_width < 1000. {
        3. * 34.
    } else {
        3. * 42.
    }
}

pub(super) fn show(ui: &mut Ui, header_visible: bool, busy: bool) {
    let ctx = ui.ctx();
    let screen = ctx.content_rect();
    let (maximized, fullscreen) = ctx.input(|i| {
        let viewport = i.viewport();
        (
            viewport.maximized.unwrap_or(false),
            viewport.fullscreen.unwrap_or(false),
        )
    });
    if fullscreen {
        return;
    }

    // Keep F5 / Shift+Tab photo-only. Reaching the top edge reveals a floating
    // grip and the three window actions without reserving any canvas space.
    let floating = !header_visible || busy;
    let width = controls_width(screen.width());
    let button_width = width / 3.;
    let size = vec2(width + if floating { button_width } else { 0. }, HEIGHT);
    let rect = Rect::from_min_size(screen.right_top() - vec2(size.x, 0.), size);
    let id = Id::unique("main_window_controls");
    // The titlebar actions remain available above blocking dialogs such as Quick Start.
    let area = egui::Area::new(id)
        .order(Order::Foreground)
        .fixed_pos(rect.min)
        .default_size(size)
        .movable(false)
        .fade_in(false)
        .sense(Sense::hover());
    if floating && !busy {
        let visible = ctx.memory(|m| m.areas().visible_last_frame(&area.layer()));
        let reveal = ctx
            .input(|i| i.pointer.hover_pos())
            .is_some_and(|p| p.y <= screen.top() + 6. || (visible && rect.contains(p)));
        if !reveal {
            if !maximized {
                resize_edges(ui, screen);
            }
            return;
        }
    }
    ctx.move_to_top(area.layer());
    area.show(ctx, |ui| {
        ui.set_min_size(size);
        if floating {
            ui.painter().rect_filled(rect, 5, theme::BG_TOPBAR);
            let grip = rect.with_max_x(rect.left() + button_width);
            for dx in [-4., 0., 4.] {
                for dy in [-2., 2.] {
                    ui.painter()
                        .circle_filled(grip.center() + vec2(dx, dy), 1., theme::TEXT_MUTED);
                }
            }
            super::ui_topbar_menus::window_drag(ui.interact(
                grip,
                id.with("grip"),
                Sense::CLICK | Sense::DRAG,
            ));
        }
        caption_buttons(ui, rect, button_width, maximized);
        // Register these last on the same layer so a resize in the top-right
        // corner cannot activate Close.
        if !maximized {
            resize_edges(ui, screen);
        }
    });
}

fn caption_buttons(ui: &Ui, rect: Rect, button_width: f32, maximized: bool) {
    for (index, (label, action)) in [
        (tr("Minimize"), ViewportCommand::Minimized(true)),
        (
            if maximized {
                tr("Restore")
            } else {
                tr("Maximize")
            },
            ViewportCommand::Maximized(!maximized),
        ),
        // eframe delivers this as a normal close request on the next frame.
        // The same save and cancellation checks run as for Alt+F4.
        (tr("Close"), ViewportCommand::Close),
    ]
    .into_iter()
    .enumerate()
    {
        let left = rect.right() - (3 - index) as f32 * button_width;
        let button = rect.with_min_x(left).with_max_x(left + button_width);
        let response = ui.interact(button, ui.make_persistent_id(index), Sense::click());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
        if response.hovered() || response.has_focus() {
            let fill = if action == ViewportCommand::Close {
                Color32::from_rgb(195, 43, 55)
            } else {
                theme::BG_SURFACE_HOVER
            };
            ui.painter().rect_filled(button, 0, fill);
        }
        paint_symbol(ui, button, &action);
        if response.on_hover_text(label).clicked() {
            ui.ctx().send_viewport_cmd(action);
        }
    }
}

fn paint_symbol(ui: &Ui, button: Rect, action: &ViewportCommand) {
    let painter = ui.painter();
    let stroke = Stroke::new(1.3, theme::TEXT_PRIMARY);
    let rect = Rect::from_center_size(button.center(), vec2(11., 11.));
    match action {
        ViewportCommand::Minimized(_) => {
            painter.hline(rect.x_range(), rect.center().y, stroke);
        }
        ViewportCommand::Maximized(true) => {
            painter.rect_stroke(rect, 1, stroke, StrokeKind::Inside);
        }
        ViewportCommand::Maximized(false) => {
            let front = rect
                .with_max_x(rect.right() - 3.)
                .with_min_y(rect.top() + 3.);
            painter.rect_stroke(front, 1, stroke, StrokeKind::Inside);
            painter.add(egui::Shape::line(
                vec![
                    pos2(rect.left() + 3., front.top()),
                    pos2(rect.left() + 3., rect.top()),
                    rect.right_top(),
                    pos2(rect.right(), rect.bottom() - 3.),
                    pos2(front.right(), rect.bottom() - 3.),
                ],
                stroke,
            ));
        }
        ViewportCommand::Close => {
            painter.line_segment([rect.left_top(), rect.right_bottom()], stroke);
            painter.line_segment([rect.right_top(), rect.left_bottom()], stroke);
        }
        _ => unreachable!("window caption action"),
    }
}

fn resize_edges(ui: &Ui, screen: Rect) {
    use CursorIcon::{ResizeHorizontal, ResizeNeSw, ResizeNwSe, ResizeVertical};
    use ResizeDirection::*;
    let [l, t, r, b] = [screen.left(), screen.top(), screen.right(), screen.bottom()];
    let edge = 4.;
    let corner = 9.;
    let rect = |x, y, x2, y2| Rect::from_min_max(pos2(x, y), pos2(x2, y2));
    for (direction, cursor, bounds) in [
        (
            West,
            ResizeHorizontal,
            rect(l, t + corner, l + edge, b - corner),
        ),
        (
            East,
            ResizeHorizontal,
            rect(r - edge, t + corner, r, b - corner),
        ),
        (
            North,
            ResizeVertical,
            rect(l + corner, t, r - corner, t + edge),
        ),
        (
            South,
            ResizeVertical,
            rect(l + corner, b - edge, r - corner, b),
        ),
        (NorthWest, ResizeNwSe, rect(l, t, l + corner, t + corner)),
        (NorthEast, ResizeNeSw, rect(r - corner, t, r, t + corner)),
        (SouthWest, ResizeNeSw, rect(l, b - corner, l + corner, b)),
        (SouthEast, ResizeNwSe, rect(r - corner, b - corner, r, b)),
    ] {
        let response = ui
            .interact(
                bounds,
                Id::unique(("resize_window", direction as u8)),
                Sense::CLICK | Sense::DRAG,
            )
            .on_hover_cursor(cursor);
        if response.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_pressed()) {
            ui.ctx()
                .send_viewport_cmd(ViewportCommand::BeginResize(direction));
        }
    }
}
