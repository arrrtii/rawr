use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::{Color32, FontId, Galley, Rect, Response, Sense, Stroke, StrokeKind, Ui, pos2, vec2};
use std::sync::Arc;

pub(super) const GAP: f32 = 8.0;
const DOT_SPACE: f32 = 10.0;
const CHEVRON_SPACE: f32 = 13.0;
const INSET: f32 = 2.0;

pub(super) enum Panel {
    Left,
    Filmstrip,
    Right,
}

impl Panel {
    pub(super) fn toggle(self, ui: &mut Ui, visible: bool) -> Response {
        let label = match self {
            Self::Left => tr("Left Panel (F7)"),
            Self::Filmstrip => tr("Filmstrip (F6)"),
            Self::Right => tr("Right Panel (F8)"),
        };
        let (rect, response) = ui.allocate_exact_size(vec2(26., 26.), Sense::click());
        response.widget_info(|| {
            egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), visible, label)
        });
        let painter = ui.painter();
        let hover = response.hovered() || response.has_focus();
        if hover {
            painter.rect_filled(rect.shrink(1.), 5, theme::BG_SURFACE_HOVER);
        }
        let ink = if visible {
            theme::TEXT_PRIMARY
        } else if hover {
            Color32::WHITE
        } else {
            theme::TEXT_MUTED
        };
        let outline = Rect::from_center_size(rect.center(), vec2(16., 14.));
        painter.rect_stroke(outline, 3, Stroke::new(1.2, ink), StrokeKind::Inside);
        let mut pane = outline.shrink(2.5);
        match self {
            Self::Left => pane.max.x = pane.left() + 3.5,
            Self::Filmstrip => pane.min.y = pane.bottom() - 3.,
            Self::Right => pane.min.x = pane.right() - 3.5,
        }
        painter.rect_filled(
            pane,
            1,
            if visible {
                theme::appearance(ui).accent()
            } else {
                ink
            },
        );
        response.on_hover_text(label)
    }
}

/// Measure the exact localized galleys we paint, including the current Studio selection.
pub(super) struct BarLayout {
    labels: [Arc<Galley>; WorkspaceMode::PRIMARY.len() + 1],
    mode: WorkspaceMode,
    padding: f32,
    #[cfg(not(target_os = "macos"))]
    menus: [Arc<Galley>; 4],
    #[cfg(not(target_os = "macos"))]
    export: Arc<Galley>,
}

impl BarLayout {
    pub(super) fn fit(ui: &Ui, mode: WorkspaceMode, activity: bool) -> Self {
        let studio = if WorkspaceMode::PRIMARY.contains(&mode) {
            "Studio"
        } else {
            mode.label()
        };
        let [library, develop, compose, astro] = WorkspaceMode::PRIMARY.map(WorkspaceMode::label);
        let labels = [library, develop, compose, astro, studio];
        let galley = |key, size| {
            ui.painter().layout_no_wrap(
                tr(key).to_owned(),
                FontId::proportional(size),
                Color32::PLACEHOLDER,
            )
        };
        let measure = |size: f32, padding| Self {
            labels: labels.map(|key| galley(key, size)),
            mode,
            padding,
            #[cfg(not(target_os = "macos"))]
            menus: ["File", "View", "Proof", "More"].map(|key| galley(key, size.min(11.5))),
            #[cfg(not(target_os = "macos"))]
            export: ui.painter().layout_no_wrap(
                tr("Export").to_owned(),
                crate::i18n::top_bar_font(ui, size.min(12.0)),
                Color32::from_rgb(22, 18, 14),
            ),
        };

        // Reduce padding first. Only the longest translations need smaller type at 860pt.
        let available = ui.available_width() - if activity { 6.0 + 22.0 } else { 0.0 };
        let mut bar = measure(13., 12.);
        for (size, padding) in [
            (13., 8.),
            (12., 6.),
            (11., 4.),
            (10., 4.),
            (9., 3.),
            (9., 2.),
        ] {
            #[cfg(not(target_os = "macos"))]
            let menu_width: f32 = bar.menus.iter().map(|g| bar.menu_width(g)).sum();
            #[cfg(target_os = "macos")]
            let menu_width = 0.0;
            if menu_width + bar.required_width() <= available {
                break;
            }
            bar = measure(size, padding);
        }
        bar
    }

    fn is_active(&self, index: usize) -> bool {
        match WorkspaceMode::PRIMARY.get(index) {
            Some(&mode) => mode == self.mode,
            None => !WorkspaceMode::PRIMARY.contains(&self.mode),
        }
    }

    fn segment_width(&self, index: usize) -> f32 {
        self.labels[index].size().x.ceil()
            + 2. * self.padding
            + if self.is_active(index) { DOT_SPACE } else { 0. }
            + if index == WorkspaceMode::PRIMARY.len() {
                CHEVRON_SPACE
            } else {
                0.
            }
    }

    pub(super) fn switcher_width(&self) -> f32 {
        2. * INSET
            + (0..self.labels.len())
                .map(|i| self.segment_width(i))
                .sum::<f32>()
    }

    pub(super) fn required_width(&self) -> f32 {
        let width = GAP + self.switcher_width() + GAP;
        #[cfg(not(target_os = "macos"))]
        let width = width + self.export_width();
        width
    }

    #[cfg(not(target_os = "macos"))]
    fn menu_width(&self, label: &Galley) -> f32 {
        label.size().x.ceil() + 2.0 * self.padding.min(6.)
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn menu_trigger(&self, ui: &mut Ui, index: usize) -> Response {
        let label = &self.menus[index];
        let (rect, response) =
            ui.allocate_exact_size(vec2(self.menu_width(label), 26.), Sense::click());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), label.text())
        });
        let ink = if response.hovered() || response.has_focus() {
            ui.painter().rect_filled(rect, 5, theme::BG_SURFACE_HOVER);
            Color32::WHITE
        } else {
            Color32::from_rgb(174, 178, 187)
        };
        ui.painter()
            .galley(rect.center() - label.size() * 0.5, label.clone(), ink);
        response
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn export_width(&self) -> f32 {
        self.export.size().x.ceil() + 24.
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn export_button(&self, ui: &mut Ui, enabled: bool) -> Response {
        ui.add_enabled_ui(enabled, |ui| {
            let (rect, response) =
                ui.allocate_exact_size(vec2(self.export_width(), 26.), Sense::click());
            response.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), self.export.text())
            });
            let fill = if response.hovered() || response.has_focus() {
                theme::ACCENT_COPPER_HOVER
            } else {
                theme::appearance(ui).accent()
            };
            ui.painter().rect_filled(rect, 6, fill);
            ui.painter().galley(
                rect.center() - self.export.size() * 0.5,
                self.export.clone(),
                Color32::BLACK,
            );
            response
        })
        .inner
        .on_hover_text("Ctrl/Cmd E")
    }

    pub(super) fn workspace_switcher(&self, ui: &mut Ui) -> Option<WorkspaceMode> {
        let (switcher, _) =
            ui.allocate_exact_size(vec2(self.switcher_width(), 28.), Sense::hover());
        ui.painter().rect(
            switcher,
            7,
            Color32::from_rgb(28, 30, 34),
            Stroke::new(1., theme::BORDER_HAIRLINE),
            StrokeKind::Inside,
        );
        let mut left = switcher.left() + INSET;
        let mut selection = None;
        for (i, label) in self.labels.iter().enumerate() {
            let active = self.is_active(i);
            let rect = Rect::from_min_size(
                pos2(left, switcher.top() + INSET),
                vec2(self.segment_width(i), 24.),
            );
            left = rect.right();
            let id = ui.make_persistent_id(("workspace", i));
            let response = ui.interact(rect, id, Sense::click());
            response.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::Role::Button,
                    ui.is_enabled(),
                    active,
                    label.text(),
                )
            });
            let hover = response.hovered() || response.has_focus();
            let ink = if active || hover {
                Color32::WHITE
            } else {
                Color32::from_rgb(174, 178, 187)
            };
            let painter = ui.painter();
            let mut x = rect.left() + self.padding;
            let y = rect.center().y;
            if active {
                painter.rect_filled(rect, 5, Color32::from_rgb(44, 47, 54));
                painter.circle_filled(pos2(x + 2.5, y), 2.5, theme::appearance(ui).accent());
                x += DOT_SPACE;
            } else if hover {
                painter.rect_filled(rect, 5, theme::BG_CARD_ELEVATED);
            }
            painter.galley(pos2(x, y - label.size().y * 0.5), label.clone(), ink);
            if let Some(&mode) = WorkspaceMode::PRIMARY.get(i) {
                if response.clicked() {
                    selection = Some(mode);
                }
                match mode {
                    WorkspaceMode::Library => {
                        response.on_hover_text("G");
                    }
                    WorkspaceMode::Develop => {
                        response.on_hover_text("D");
                    }
                    _ => {}
                }
            } else {
                let cx = rect.right() - self.padding - 3.5;
                painter.add(egui::Shape::line(
                    vec![
                        pos2(cx - 3., y - 1.5),
                        pos2(cx, y + 1.5),
                        pos2(cx + 3., y - 1.5),
                    ],
                    Stroke::new(1.3, ink),
                ));
                egui::Popup::menu(&response).show(|ui| {
                    for mode in WorkspaceMode::ALL
                        .into_iter()
                        .filter(|m| !WorkspaceMode::PRIMARY.contains(m))
                    {
                        let selected = self.mode == mode;
                        let item = egui::Button::selectable(selected, tr(mode.label()));
                        let item = match mode {
                            WorkspaceMode::Compare => item.shortcut_text("C"),
                            WorkspaceMode::Survey => item.shortcut_text("N"),
                            _ => item,
                        };
                        if ui.add(item).clicked() {
                            selection = Some(mode);
                            ui.close();
                        }
                    }
                });
            }
        }
        selection
    }
}

pub(super) fn bar_space(ui: &mut Ui, width: f32) {
    if width > 0.0 {
        let (id, gap) = ui.allocate_space(vec2(width, ui.available_height()));
        let rect = ui
            .clip_rect()
            .with_min_x(gap.left())
            .with_max_x(gap.right());
        super::window_drag(ui.interact(rect, id, Sense::CLICK | Sense::DRAG));
    }
}
