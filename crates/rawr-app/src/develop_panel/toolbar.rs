//! Top canvas tool strip, vector inspector icons, Develop sub-tab switcher,
//! HDR headroom bar, and pinned bottom action footer.

use super::MAX_LOCAL_MASKS;
use super::cards;
use super::masks_tab::{NewMask, create_mask};
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState, DevelopTab};
use crate::i18n::tr;
use crate::theme;
use crate::widgets;
use egui::{Color32, CornerRadius, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use rawr_core::EditRecipe;
use rawr_gpu::OverlayOptions;

const TRACK: Color32 = Color32::from_rgb(28, 30, 34);

#[derive(Clone, Copy)]
pub(super) enum InspectorIcon {
    Crop,
    Heal,
    Eye,
    Linear,
    Radial,
    Brush,
    Dropper,
    Profiles,
}

pub(super) fn icon_button(
    ui: &mut Ui,
    rect: Rect,
    id: egui::Id,
    icon: InspectorIcon,
    active: bool,
    tip: &str,
) -> egui::Response {
    let resp = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let painter = ui.painter();
    let center = rect.center();
    let color = if active {
        let radius = (rect.height() * 0.5).min(11.0);
        painter.circle_filled(center, radius, theme::appearance(ui).accent());
        Color32::from_rgb(22, 18, 14)
    } else if resp.hovered() || resp.has_focus() {
        theme::TEXT_PRIMARY
    } else {
        Color32::from_gray(164)
    };
    let stroke = Stroke::new(1.2, color);
    let p = |x, y| center + Vec2::new(x, y);
    let line = |points: &[(f32, f32)]| {
        painter.add(egui::Shape::line(
            points.iter().map(|&(x, y)| p(x, y)).collect(),
            stroke,
        ));
    };
    match icon {
        InspectorIcon::Crop => {
            line(&[(-5., -8.), (-5., 5.), (8., 5.)]);
            line(&[(-8., -5.), (5., -5.), (5., 8.)]);
        }
        InspectorIcon::Heal => {
            painter.circle_stroke(p(-1.5, 1.5), 5., stroke);
            line(&[
                (-3., -6.),
                (0., -7.),
                (3., -6.5),
                (5.5, -4.5),
                (7., -1.),
                (7., 2.),
            ]);
            line(&[(4., -0.5), (7., 2.5), (9., -1.)]);
        }
        InspectorIcon::Eye => {
            line(&[
                (-8., 0.),
                (-5., -3.),
                (-2., -4.5),
                (2., -4.5),
                (5., -3.),
                (8., 0.),
                (5., 3.),
                (2., 4.5),
                (-2., 4.5),
                (-5., 3.),
                (-8., 0.),
            ]);
            painter.circle_stroke(center, 2.5, stroke);
        }
        InspectorIcon::Linear => {
            painter.rect_stroke(
                Rect::from_center_size(center, Vec2::new(15., 13.)),
                1,
                stroke,
                StrokeKind::Inside,
            );
            for (y, alpha) in [(-3., 1.), (0., 0.72), (3., 0.45)] {
                painter.line_segment(
                    [p(-5., y), p(5., y)],
                    Stroke::new(1.2, color.gamma_multiply(alpha)),
                );
            }
        }
        InspectorIcon::Radial => {
            painter.add(egui::Shape::ellipse_stroke(
                center,
                Vec2::new(7.5, 5.),
                stroke,
            ));
            painter.circle_filled(center, 1., color);
        }
        InspectorIcon::Brush => {
            line(&[(-4., 2.), (5., -7.), (7., -7.), (7., -5.), (-1., 4.)]);
            line(&[
                (-1., 4.),
                (-2., 6.),
                (-4., 7.),
                (-8., 7.),
                (-6., 5.),
                (-5., 2.),
                (-4., 2.),
                (-1., 4.),
            ]);
            line(&[(-2., 0.), (1., 2.)]);
        }
        InspectorIcon::Dropper => {
            line(&[
                (-1., -3.),
                (-6., 2.),
                (-6., 4.),
                (-7., 7.),
                (-4., 6.),
                (-2., 6.),
                (3., 1.),
            ]);
            line(&[(-2., -4.), (4., 2.)]);
            line(&[
                (0., -3.),
                (4., -7.),
                (6., -7.),
                (7., -6.),
                (7., -4.),
                (3., 0.),
            ]);
        }
        InspectorIcon::Profiles => {
            for x in [-3.5, 3.5] {
                for y in [-3.5, 3.5] {
                    painter.rect_stroke(
                        Rect::from_center_size(p(x, y), Vec2::splat(5.)),
                        0,
                        stroke,
                        StrokeKind::Inside,
                    );
                }
            }
        }
    }
    resp.on_hover_text(tip)
}

pub(super) fn render_tool_strip(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    use InspectorIcon::*;
    let (id, toolbar) = ui.allocate_space(Vec2::new(ui.available_width(), 28.0));
    ui.painter().rect(
        toolbar,
        CornerRadius::same(7),
        TRACK,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    let tools = [
        (
            Crop,
            tr("Crop Overlay (R)"),
            *active_tool == ActiveCanvasTool::Crop,
        ),
        (
            Heal,
            tr("Spot Heal / Clone (Q)"),
            matches!(active_tool, ActiveCanvasTool::SpotHeal { .. }),
        ),
        (
            Eye,
            tr("Red-Eye Removal"),
            matches!(active_tool, ActiveCanvasTool::RedEye { .. }),
        ),
        (
            Linear,
            tr("Linear Gradient Mask"),
            matches!(active_tool, ActiveCanvasTool::MaskLinear(_)),
        ),
        (
            Radial,
            tr("Radial Gradient Mask"),
            matches!(active_tool, ActiveCanvasTool::MaskRadial(_)),
        ),
        (
            Brush,
            tr("Mask Brush (K)"),
            matches!(active_tool, ActiveCanvasTool::MaskBrush { .. }),
        ),
    ];
    let cell = toolbar.width() / tools.len() as f32;
    for (index, (icon, tip, active)) in tools.into_iter().enumerate() {
        let left = toolbar.left() + index as f32 * cell;
        let rect = toolbar.with_min_x(left).with_max_x(left + cell);
        let full = !active
            && matches!(icon, Linear | Radial | Brush)
            && recipe.masks.len() >= MAX_LOCAL_MASKS;
        let tip = if full {
            tr("Mask limit reached. Edit or remove an existing mask.")
        } else {
            tip
        };
        if !icon_button(ui, rect, id.with(index), icon, active, tip).clicked() {
            continue;
        }
        if active {
            *active_tool = ActiveCanvasTool::PanZoom;
            continue;
        }
        match icon {
            Crop => {
                state.active_tab = DevelopTab::Edit;
                *active_tool = ActiveCanvasTool::Crop;
                if state.solo_mode {
                    state.active_solo_section = "TRANSFORM";
                }
            }
            Heal => {
                state.active_tab = DevelopTab::Heal;
                *active_tool = ActiveCanvasTool::SpotHeal {
                    is_heal: state.spot_is_heal,
                    radius: state.spot_radius,
                    feather: state.spot_feather,
                };
            }
            Eye => {
                state.active_tab = DevelopTab::Heal;
                *active_tool = ActiveCanvasTool::RedEye {
                    radius: state.red_eye_radius,
                };
            }
            Linear | Radial | Brush => {
                state.active_tab = DevelopTab::Masks;
                let kind = match icon {
                    Linear => NewMask::Linear,
                    Radial => NewMask::Radial,
                    _ => NewMask::Brush,
                };
                create_mask(kind, state, recipe, overlays, active_tool, out);
            }
            Dropper | Profiles => unreachable!("Basic panel icons"),
        }
    }

    ui.add_space(5.0);
    render_subtab_bar(ui, state, recipe, overlays, out);
}

fn render_subtab_bar(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    // Status badges above the tabs may change the auto ID between press and release.
    let id = egui::Id::unique("develop_subtabs");
    let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), 24.0));
    ui.painter().rect(
        row,
        CornerRadius::same(6),
        TRACK,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    let row = row.shrink(2.0);
    let split = row.right() - 38.0;
    let tabs = [
        (DevelopTab::Edit, tr("Edit"), 0),
        (DevelopTab::Masks, tr("Masks"), recipe.masks.len()),
        (DevelopTab::Heal, tr("Heal"), recipe.spots.len()),
        (DevelopTab::Presets, tr("Presets"), 0),
        (DevelopTab::History, tr("History"), 0),
    ];
    let cell = (split - row.left()) / tabs.len() as f32;
    for (index, (tab, label, count)) in tabs.into_iter().enumerate() {
        let left = row.left() + cell * index as f32;
        let rect = row.with_min_x(left).with_max_x(left + cell);
        let counted = format!("{label} ({count})");
        let text = if count > 0 && cell >= 53.0 {
            &counted
        } else {
            label
        };
        let style = if state.active_tab == tab {
            Pill::Tab
        } else {
            Pill::Idle
        };
        let resp = pill_button(ui, rect, id.with(index), text, style);
        if resp.clicked() {
            state.active_tab = tab;
        }
        if count > 0 {
            resp.on_hover_text(counted);
        }
    }
    if quiet_button(
        ui,
        row.with_min_x(split),
        id.with("hdr"),
        "HDR",
        recipe.hdr_edit,
    )
    .on_hover_text(tr("Enable HDR editing headroom (+4 EV)"))
    .clicked()
    {
        recipe.hdr_edit = !recipe.hdr_edit;
        if !recipe.hdr_edit {
            overlays.show_hdr_visualization = false;
            out.overlays_changed = true;
        }
        out.changed = true;
        out.committed = true;
    }
    if recipe.hdr_edit {
        let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 22.0));
        if quiet_button(
            ui,
            row.with_max_x(row.left() + 58.),
            id.with("viz"),
            tr("HDR Viz"),
            overlays.show_hdr_visualization,
        )
        .on_hover_text(tr(
            "Color-code HDR headroom stops (+1 Cyan, +2 Green, +3 Yellow, +4 Red)",
        ))
        .clicked()
        {
            overlays.show_hdr_visualization = !overlays.show_hdr_visualization;
            out.overlays_changed = true;
        }
        if quiet_button(
            ui,
            row.with_min_x(row.left() + 58.)
                .with_max_x(row.left() + 118.),
            id.with("xdr"),
            tr("XDR Win"),
            state.edr_window_open,
        )
        .on_hover_text(tr_format!(
            "Toggle native 10-bit/16-bit float EDR/HDR window ({0})",
            state.edr_info_label
        ))
        .clicked()
        {
            out.toggle_edr_window = true;
        }
        ui.painter()
            .with_clip_rect(row.with_min_x(row.left() + 120.))
            .text(
                row.right_center() - Vec2::new(6., 0.),
                egui::Align2::RIGHT_CENTER,
                &state.edr_info_label,
                egui::FontId::monospace(9.5),
                if state.edr_supported {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_MUTED
                },
            );
    }
}

enum Pill {
    Idle,
    Tab,
    Toggle,
    Action,
}

pub(super) fn quiet_button(
    ui: &Ui,
    rect: Rect,
    id: egui::Id,
    label: &str,
    active: bool,
) -> egui::Response {
    pill_button(
        ui,
        rect,
        id,
        label,
        if active { Pill::Toggle } else { Pill::Idle },
    )
}

pub(super) fn auto_button(ui: &Ui, rect: Rect, id: egui::Id) -> egui::Response {
    pill_button(ui, rect, id, tr("Auto"), Pill::Action)
}

fn pill_button(ui: &Ui, rect: Rect, id: egui::Id, label: &str, style: Pill) -> egui::Response {
    let resp = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let highlighted = resp.hovered() || resp.has_focus();
    let (fill, color, stroke) = match style {
        Pill::Tab => (theme::BG_CARD_ELEVATED, Color32::WHITE, Stroke::NONE),
        Pill::Toggle => (
            theme::ACCENT_COPPER_SOFT,
            theme::appearance(ui).accent(),
            Stroke::new(1.0, theme::appearance(ui).accent()),
        ),
        Pill::Action => (
            if highlighted {
                theme::ACCENT_COPPER_SOFT
            } else {
                Color32::TRANSPARENT
            },
            theme::appearance(ui).accent(),
            Stroke::NONE,
        ),
        Pill::Idle if highlighted => (theme::BG_SURFACE_HOVER, theme::TEXT_PRIMARY, Stroke::NONE),
        Pill::Idle => (Color32::TRANSPARENT, theme::TEXT_MUTED, Stroke::NONE),
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(4),
        fill,
        stroke,
        StrokeKind::Inside,
    );
    if widgets::paint_label(
        ui.painter(),
        rect.shrink(1.0),
        egui::Align2::CENTER_CENTER,
        label,
        10.5,
        color,
    ) {
        resp.on_hover_text(label)
    } else {
        resp
    }
}

pub(super) fn render_develop_footer(
    ui: &mut Ui,
    recipe: &EditRecipe,
    has_clipboard: bool,
    out: &mut DevelopPanelOutput,
) {
    cards::footer(ui, |ui| {
        let width = (ui.available_width() - ui.spacing().item_spacing.x * 2.0) / 3.0;
        out.paste_settings |= cards::footer_button(ui, width, tr("Paste"), has_clipboard, false)
            .on_hover_text(tr("Paste Settings (Ctrl+Shift+V)"))
            .clicked();
        out.open_sync_folder_dialog |= cards::footer_button(ui, width, tr("Sync..."), true, false)
            .on_hover_text(tr("Sync Selective Settings (Ctrl+Shift+S)"))
            .clicked();
        out.reset_all_requested |=
            cards::footer_button(ui, width, tr("Reset"), !recipe.is_neutral(), true)
                .on_hover_text(tr("Reset All Develop Settings (Ctrl+Shift+R)"))
                .clicked();
    });
}
