//! Neutral charcoal surfaces keep the photograph the focus of the darkroom.

use egui::{Color32, CornerRadius, Margin, Shadow, Stroke, Style, Visuals};

pub const BG_CANVAS: Color32 = Color32::from_rgb(51, 51, 51);
pub const BG_PANEL: Color32 = Color32::from_rgb(43, 43, 43);
pub const BG_SURFACE: Color32 = Color32::from_rgb(36, 36, 36);
pub const BG_CONTROL: Color32 = Color32::from_rgb(61, 61, 61);
pub const BG_SURFACE_HOVER: Color32 = Color32::from_rgb(75, 75, 75);
pub const BG_TOPBAR: Color32 = Color32::from_rgb(30, 30, 30);
pub const BG_SECTION_HEADER: Color32 = Color32::from_rgb(36, 36, 36);
pub const BG_DEEP: Color32 = Color32::from_rgb(26, 26, 26);
pub const BORDER_HAIRLINE: Color32 = Color32::from_rgb(28, 28, 28);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(58, 58, 58);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(214, 214, 214);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(152, 152, 152);
pub const BG_SELECTED_ROW: Color32 = Color32::from_rgb(208, 208, 208);
pub const TEXT_ON_SELECTED: Color32 = Color32::from_rgb(24, 24, 24);
pub const SLIDE_MAT_IDLE: Color32 = Color32::from_rgb(78, 78, 78);
pub const SLIDE_MAT_ACTIVE: Color32 = Color32::from_rgb(202, 202, 202);

// Preserve the original accent names for callers using the new slate palette.
pub const ACCENT_INDIGO: Color32 = Color32::from_rgb(92, 96, 106);
pub const ACCENT_INDIGO_HOVER: Color32 = Color32::from_rgb(228, 228, 232);

pub fn apply_darkroom_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_DEEP;
    visuals.faint_bg_color = Color32::from_rgb(38, 38, 38);
    visuals.selection.bg_fill = BG_SELECTED_ROW;
    visuals.selection.stroke = Stroke::new(1.0, TEXT_ON_SELECTED);

    let widget = |fill, foreground| egui::style::WidgetVisuals {
        bg_fill: fill,
        weak_bg_fill: fill,
        bg_stroke: Stroke::new(1.0, BORDER_HAIRLINE),
        corner_radius: CornerRadius::same(2),
        fg_stroke: Stroke::new(1.0, foreground),
        expansion: 0.0,
    };
    visuals.widgets.noninteractive = widget(BG_PANEL, TEXT_PRIMARY);
    visuals.widgets.inactive = widget(BG_CONTROL, TEXT_PRIMARY);
    visuals.widgets.hovered = widget(BG_SURFACE_HOVER, Color32::WHITE);
    visuals.widgets.active = widget(Color32::from_rgb(96, 96, 96), Color32::WHITE);
    visuals.widgets.open = visuals.widgets.active;

    visuals.window_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    visuals.window_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.window_corner_radius = CornerRadius::same(4);
    visuals.menu_corner_radius = CornerRadius::same(2);

    let mut style = Style {
        visuals,
        ..Default::default()
    };
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(7.0, 3.0);
    style.spacing.window_margin = Margin::same(8);
    style.spacing.slider_width = 180.0;

    ctx.set_global_style(style);
}
