//! Optically neutral canvas surrounded by dark rails, raised cards and copper accents.

use egui::{Color32, CornerRadius, Margin, Shadow, Stroke, Style, Visuals};

pub const BG_CANVAS: Color32 = Color32::from_rgb(39, 39, 39);
pub const BG_TOPBAR: Color32 = Color32::from_rgb(22, 22, 23);
pub const BG_PANEL: Color32 = Color32::from_rgb(29, 29, 30);
pub const BG_CARD: Color32 = Color32::from_rgb(37, 37, 38);
pub const BG_CARD_ELEVATED: Color32 = Color32::from_rgb(47, 47, 48);
pub const BG_SURFACE: Color32 = BG_CARD;
pub const BG_SECTION_HEADER: Color32 = BG_CARD;
pub const BG_CONTROL: Color32 = BG_CARD_ELEVATED;
pub const BG_SURFACE_HOVER: Color32 = Color32::from_rgb(57, 57, 59);
pub const BG_DEEP: Color32 = Color32::from_rgb(20, 20, 21);
pub const BORDER_HAIRLINE: Color32 = Color32::from_rgb(50, 50, 51);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(66, 66, 68);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(230, 231, 234);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(166, 166, 169);

pub const ACCENT_COPPER: Color32 = Color32::from_rgb(224, 138, 60);
pub const ACCENT_COPPER_HOVER: Color32 = Color32::from_rgb(240, 162, 88);
pub const ACCENT_COPPER_SOFT: Color32 = Color32::from_rgb(48, 37, 29);
pub const ACCENT_COPPER_TEXT: Color32 = Color32::from_rgb(243, 212, 180);
pub const BG_SELECTED_ROW: Color32 = ACCENT_COPPER_SOFT;
pub const TEXT_ON_SELECTED: Color32 = Color32::from_rgb(246, 231, 216);
pub const TEXT_ON_COPPER: Color32 = Color32::from_rgb(22, 18, 14);

// Keep existing accent callers on the same palette as the custom widgets.
pub const ACCENT_INDIGO: Color32 = ACCENT_COPPER;
pub const ACCENT_INDIGO_HOVER: Color32 = ACCENT_COPPER_HOVER;

pub fn apply_darkroom_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_DEEP;
    visuals.faint_bg_color = BG_CARD;
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.hyperlink_color = ACCENT_COPPER_HOVER;
    visuals.text_cursor.stroke.color = ACCENT_COPPER_HOVER;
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
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.active = widget(BG_SELECTED_ROW, TEXT_ON_SELECTED);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_COPPER.gamma_multiply(0.55));
    visuals.widgets.open = visuals.widgets.active;

    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_black_alpha(112),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 12,
        ..visuals.window_shadow
    };
    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.window_corner_radius = CornerRadius::same(4);
    visuals.menu_corner_radius = CornerRadius::same(3);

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

#[derive(Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub(crate) struct Appearance {
    pub matte: u8,
    pub accent: u8,
    pub density: i8,
}

impl Appearance {
    pub fn canvas(self) -> Color32 {
        match self.matte {
            1 => Color32::from_gray(24),
            2 => Color32::from_gray(50),
            3 => Color32::from_gray(86),
            4 => Color32::from_gray(166),
            _ => BG_CANVAS,
        }
    }
    pub fn accent(self) -> Color32 {
        match self.accent {
            1 => Color32::from_gray(213),
            2 => Color32::from_rgb(231, 215, 115),
            _ => ACCENT_COPPER,
        }
    }
    pub fn apply(self, ui: &mut egui::Ui) {
        ui.data_mut(|d| d.insert_temp(egui::Id::unique("appearance"), self));
        let style = ui.style_mut();
        style.spacing.item_spacing.y = 4. + 2. * self.density.clamp(-1, 1) as f32;
        let selection = self.accent().gamma_multiply(0.24);
        style.visuals.selection.bg_fill = selection;
        style.visuals.widgets.active.bg_fill = selection;
        style.visuals.widgets.active.bg_stroke.color = self.accent();
    }
}

pub fn appearance(ui: &egui::Ui) -> Appearance {
    ui.data(|d| d.get_temp(egui::Id::unique("appearance")))
        .unwrap_or_default()
}
