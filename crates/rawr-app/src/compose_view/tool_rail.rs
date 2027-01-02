use super::tool_icons::paint_tool_icon;
use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Color32, CornerRadius, Painter, Pos2, Rect, Response, ScrollArea, Sense, Shape, Stroke,
    StrokeKind, Ui, vec2,
};

const ACTIVE_ICON_INK: Color32 = Color32::from_rgb(22, 18, 14);
const IDLE_ICON_INK: Color32 = Color32::from_rgb(210, 213, 220);

/// Insert at the drop slot without losing any of the original tools.
fn reorder(order: &mut [ComposeTool; 19], from: ComposeTool, to: usize) {
    if let Some(i) = order.iter().position(|&t| t == from) {
        if i < to {
            order[i..=to].rotate_left(1);
        } else {
            order[to..=i].rotate_right(1);
        }
    }
}

impl ComposeWorkspaceState {
    pub(super) fn render_left_tool_rail(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if !self.compact_tools {
                ui.strong(tr("Tools"));
            }
            if ui
                .small_button(if self.compact_tools { ">>" } else { "<<" })
                .on_hover_text(tr("Toggle tool names"))
                .clicked()
            {
                self.compact_tools = !self.compact_tools;
            }
        });
        // Keep the tools within reach when a laptop also has the filmstrip open.
        // Taller translated rows can still grow, and the rail remains scrollable.
        let compact = ui.available_height() < 615.;
        ScrollArea::vertical()
            .id_salt("rawr_compose_tool_rail_scroll")
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = if compact { 1. } else { 2. };
                ui.spacing_mut().interact_size.y = if compact { 18. } else { 24. };
                for (slot, tool) in self.tool_order.into_iter().enumerate() {
                    if matches!(slot, 3 | 7 | 11 | 15) {
                        paint_rail_divider(ui);
                    }
                    let tip = format!("{} ({})", tr(tool.label()), tool.shortcut());
                    let active = (self.active_tool == tool)
                        .then_some((theme::appearance(ui).accent(), ACTIVE_ICON_INK));
                    let response = rail_button(
                        ui,
                        if self.compact_tools {
                            ""
                        } else {
                            tr(tool.rail_label())
                        },
                        tool.shortcut(),
                        &tip,
                        active,
                        |painter, center, ink| paint_tool_icon(painter, center, tool, ink, 1.18),
                    );
                    response.dnd_set_drag_payload(tool);
                    if response.dnd_hover_payload::<ComposeTool>().is_some() {
                        ui.painter().hline(
                            response.rect.x_range(),
                            response.rect.top(),
                            Stroke::new(2., theme::appearance(ui).accent()),
                        );
                    }
                    if let Some(source) = response.dnd_release_payload::<ComposeTool>() {
                        reorder(&mut self.tool_order, *source, slot);
                    }
                    if response.clicked() {
                        self.held_tool = None;
                        self.active_tool = tool;
                    }
                    response.context_menu(|ui| {
                        if ui.button(tr("Reset tool order")).clicked() {
                            self.tool_order = ComposeTool::ALL;
                            ui.close();
                        }
                    });
                }

                paint_rail_divider(ui);
                for (name, quick) in [("Layer Mask", false), ("Quick Mask", true)] {
                    let active = if quick {
                        self.quick_mask_mode
                    } else {
                        self.edit_mask_mode
                    };
                    if rail_button(
                        ui,
                        if self.compact_tools { "" } else { tr(name) },
                        "",
                        tr(name),
                        active.then_some((theme::appearance(ui).accent(), ACTIVE_ICON_INK)),
                        |p, c, ink| {
                            let rect = egui::Rect::from_center_size(c, vec2(16., 13.));
                            p.rect_stroke(
                                rect,
                                1.,
                                Stroke::new(1.3, ink),
                                egui::StrokeKind::Inside,
                            );
                            if quick {
                                p.circle_filled(c, 4., ink);
                            } else {
                                p.circle_stroke(c, 4., Stroke::new(1.2, ink));
                            }
                        },
                    )
                    .clicked()
                    {
                        self.edit_mask_mode = !quick && !active;
                        self.quick_mask_mode = quick && !active;
                        self.quick_mask_dirty = true;
                    }
                }
                self.render_rail_colors(ui);
            });
    }

    fn render_rail_colors(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            ui.spacing_mut().interact_size.x = 30.;
            super::eyedropper::edit_paint_color(ui, &mut self.fg_color)
                .on_hover_text(tr("Foreground Color"));
            super::eyedropper::edit_paint_color(ui, &mut self.bg_color)
                .on_hover_text(tr("Background Color"));
            if rail_button(ui, "", "X", tr("Swap FG/BG (X)"), None, paint_swap_icon).clicked() {
                std::mem::swap(&mut self.fg_color, &mut self.bg_color);
            }
            if rail_button(
                ui,
                "",
                "D",
                tr("Reset Black/White (D)"),
                None,
                paint_default_bw_icon,
            )
            .clicked()
            {
                self.fg_color = [0.0, 0.0, 0.0, 1.0];
                self.bg_color = [1.0, 1.0, 1.0, 1.0];
            }
        });
    }
}

fn paint_rail_divider(ui: &mut Ui) {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 3.));
    ui.painter().hline(
        rect.shrink2(vec2(5., 0.)).x_range(),
        rect.center().y,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
    );
}

fn rail_button(
    ui: &mut Ui,
    label: &str,
    shortcut: &str,
    tip: &str,
    active: Option<(Color32, Color32)>,
    paint: impl FnOnce(&Painter, Pos2, Color32),
) -> Response {
    let compact = label.is_empty();
    let width = if compact { 36. } else { ui.available_width() };
    // Translated names may take a second line. Keep the key and icon in their own columns.
    let name = ui.painter().layout(
        label.to_owned(),
        egui::FontId::proportional(11.5),
        Color32::PLACEHOLDER,
        (width - 30. - if shortcut.is_empty() { 6. } else { 23. }).max(1.),
    );
    let height = if compact {
        ui.spacing().interact_size.y
    } else {
        (name.size().y + 4.).max(ui.spacing().interact_size.y)
    };
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), active.is_some(), tip)
    });

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let hovered = response.hovered() || response.has_focus();
        let (fill, ink) = active.unwrap_or(if hovered {
            (theme::BG_SURFACE_HOVER, Color32::WHITE)
        } else {
            (Color32::TRANSPARENT, IDLE_ICON_INK)
        });
        if fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, CornerRadius::same(5), fill);
        }
        let left = rect.left_center();
        paint(
            painter,
            left + vec2(if compact { 10. } else { 14. }, 0.),
            ink,
        );
        if !compact {
            painter.galley(left + vec2(30., -name.size().y * 0.5), name, ink);
        }
        if !shortcut.is_empty() {
            painter.text(
                rect.right_center() - vec2(if compact { 5. } else { 8. }, 0.),
                egui::Align2::RIGHT_CENTER,
                shortcut,
                egui::FontId::monospace(10.5),
                if active.is_some() {
                    ink
                } else {
                    theme::TEXT_MUTED
                },
            );
        }
    }
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tip)
}

fn paint_swap_icon(painter: &Painter, center: Pos2, ink: Color32) {
    let p = |x: f32, y: f32| center + vec2(x, y);
    let stroke = Stroke::new(1.2, ink);
    // Double-headed right-angle swap arrow.
    painter.add(Shape::line(
        vec![p(-3.5, -2.8), p(2.8, -2.8), p(2.8, 3.5)],
        stroke,
    ));
    painter.add(Shape::line(
        vec![p(-1.5, -4.6), p(-3.7, -2.8), p(-1.5, -1.0)],
        stroke,
    ));
    painter.add(Shape::line(
        vec![p(1.0, 1.5), p(2.8, 3.7), p(4.6, 1.5)],
        stroke,
    ));
}

fn paint_default_bw_icon(painter: &Painter, center: Pos2, ink: Color32) {
    let back = Rect::from_min_size(center + vec2(-0.8, -0.8), vec2(5.6, 5.6));
    let front = Rect::from_min_size(center + vec2(-4.8, -4.8), vec2(5.6, 5.6));
    painter.rect_filled(back, CornerRadius::same(1), Color32::WHITE);
    painter.rect_stroke(
        back,
        CornerRadius::same(1),
        Stroke::new(0.9, ink),
        StrokeKind::Inside,
    );
    painter.rect_filled(front, CornerRadius::same(1), Color32::from_gray(18));
    painter.rect_stroke(
        front,
        CornerRadius::same(1),
        Stroke::new(1.0, ink),
        StrokeKind::Inside,
    );
}

#[test]
fn dragging_tools_never_loses_shortcuts() {
    let mut order = ComposeTool::ALL;
    for t in ComposeTool::ALL {
        reorder(&mut order, t, 0);
        assert_eq!(order[0], t);
        reorder(&mut order, t, 18);
        assert_eq!(order[18], t);
        assert!(ComposeTool::ALL.iter().all(|tool| order.contains(tool)));
    }
}
