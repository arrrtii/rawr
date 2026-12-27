use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Sense, Shape, Stroke, Ui, Vec2};
use rawr_core::{ColorLabel, PhotoCuration, PickFlag};
use std::f32::consts::TAU;

/// Compact inline curation bar with Pick (`P`) / Unflag / Reject (`X`) toggle buttons,
/// 5 clickable vector stars, and 6 clickable color label dots.
/// Returns `true` if `curation` was modified.
pub fn curation_bar(ui: &mut Ui, curation: &mut PhotoCuration) -> bool {
    let mut modified = false;

    egui::Frame::new()
        .fill(theme::BG_CANVAS)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(6, 4))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;

                // Pick (P) / Unflag / Reject (X)
                let picked = curation.flag == PickFlag::Picked;
                let unflagged = curation.flag == PickFlag::Unflagged;
                let rejected = curation.flag == PickFlag::Rejected;

                let pick_btn =
                    egui::Button::new(egui::RichText::new("P").size(10.5).strong().color(
                        if picked {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        },
                    ))
                    .small()
                    .min_size(Vec2::new(20.0, 18.0))
                    .fill(if picked {
                        Color32::from_rgb(34, 155, 80)
                    } else {
                        theme::BG_SURFACE
                    });
                if ui.add(pick_btn).on_hover_text(tr("Pick (P)")).clicked() {
                    curation.flag = if picked {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Picked
                    };
                    modified = true;
                }

                let unflag_btn =
                    egui::Button::new(egui::RichText::new("U").size(10.5).color(if unflagged {
                        theme::TEXT_PRIMARY
                    } else {
                        theme::TEXT_MUTED
                    }))
                    .small()
                    .min_size(Vec2::new(18.0, 18.0))
                    .fill(if unflagged {
                        theme::BG_SURFACE_HOVER
                    } else {
                        theme::BG_SURFACE
                    });
                if ui.add(unflag_btn).on_hover_text(tr("Unflag (U)")).clicked() && !unflagged {
                    curation.flag = PickFlag::Unflagged;
                    modified = true;
                }

                let reject_btn =
                    egui::Button::new(egui::RichText::new("X").size(10.5).strong().color(
                        if rejected {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        },
                    ))
                    .small()
                    .min_size(Vec2::new(20.0, 18.0))
                    .fill(if rejected {
                        Color32::from_rgb(205, 56, 56)
                    } else {
                        theme::BG_SURFACE
                    });
                if ui.add(reject_btn).on_hover_text(tr("Reject (X)")).clicked() {
                    curation.flag = if rejected {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Rejected
                    };
                    modified = true;
                }

                ui.add_space(4.0);

                // 5 clickable vector stars
                for star in 1u8..=5u8 {
                    let lit = curation.rating >= star;
                    let (srect, sresp) =
                        ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::click());
                    if sresp.clicked() {
                        curation.rating = if curation.rating == star { 0 } else { star };
                        modified = true;
                    }
                    if ui.is_rect_visible(srect) {
                        let col = if lit {
                            Color32::from_rgb(245, 190, 48)
                        } else if sresp.hovered() {
                            Color32::from_rgb(190, 165, 96)
                        } else {
                            Color32::from_rgb(76, 76, 86)
                        };
                        paint_five_point_star(ui.painter(), srect.center(), 5.8, col, lit);
                    }
                    sresp.on_hover_text(tr_format!(
                        "Rate {0} star(s) (click active star to clear)",
                        star
                    ));
                }

                // Right-aligned 6 clickable color label dots
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for &label in ColorLabel::ALL.iter().rev() {
                        let selected = curation.color_label == label;
                        let (drect, dresp) =
                            ui.allocate_exact_size(Vec2::new(13.0, 16.0), Sense::click());
                        if dresp.clicked() && !selected {
                            curation.color_label = label;
                            modified = true;
                        }
                        if ui.is_rect_visible(drect) {
                            let painter = ui.painter();
                            let c = drect.center();
                            let [r, g, b] = label.rgb();
                            let dot_col = Color32::from_rgb(r, g, b);
                            if label == ColorLabel::None {
                                painter.circle_stroke(c, 4.0, Stroke::new(1.1, dot_col));
                                painter.line_segment(
                                    [
                                        Pos2::new(c.x - 2.6, c.y + 2.6),
                                        Pos2::new(c.x + 2.6, c.y - 2.6),
                                    ],
                                    Stroke::new(1.0, dot_col),
                                );
                            } else {
                                painter.circle_filled(c, 4.2, dot_col);
                            }
                            if selected {
                                painter.circle_stroke(c, 5.7, Stroke::new(1.2, Color32::WHITE));
                            } else if dresp.hovered() {
                                painter.circle_stroke(
                                    c,
                                    5.5,
                                    Stroke::new(1.0, Color32::from_white_alpha(130)),
                                );
                            }
                        }
                        let tip = label.to_xmp_str().map(tr).unwrap_or(tr("No Color Label"));
                        dresp.on_hover_text(tip);
                    }
                });
            });
        });

    modified
}

pub fn paint_five_point_star(
    painter: &egui::Painter,
    center: Pos2,
    outer_r: f32,
    color: Color32,
    filled: bool,
) {
    let inner_r = outer_r * 0.44;
    let mut pts = Vec::with_capacity(10);
    for i in 0..10 {
        let angle = -std::f32::consts::FRAC_PI_2 + (i as f32) * (TAU / 10.0);
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        pts.push(Pos2::new(
            center.x + angle.cos() * r,
            center.y + angle.sin() * r,
        ));
    }
    if filled {
        // Fan triangles from center so concave 5-point star fills cleanly without convex-hull issues
        for i in 0..10 {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % 10];
            painter.add(Shape::convex_polygon(
                vec![center, p0, p1],
                color,
                Stroke::NONE,
            ));
        }
    } else {
        let mut closed = pts;
        closed.push(closed[0]);
        painter.add(Shape::line(closed, Stroke::new(1.1, color)));
    }
}
