//! Studio Keyboard Shortcuts Cheat Sheet Modal.

use crate::app::SpeedEditParam;
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Ui, Vec2};

/// State for the centered Keyboard Shortcuts overlay modal (`?`).
#[derive(Debug, Default)]
pub struct ShortcutsOverlayState {
    pub open: bool,
}

struct ShortcutRow {
    keys: &'static str,
    action: &'static str,
}

struct ShortcutGroup {
    title: &'static str,
    rows: &'static [ShortcutRow],
}

const DEVELOP_GROUP: &str = "DEVELOP TOOLS & SPEED EDIT";

const SHORTCUT_GROUPS: &[ShortcutGroup] = &[
    ShortcutGroup {
        title: "MODULES & VIEWS",
        rows: &[
            ShortcutRow {
                keys: "G",
                action: "Library Grid View",
            },
            ShortcutRow {
                keys: "D",
                action: "Develop Module",
            },
            ShortcutRow {
                keys: "C",
                action: "Compare View (Select vs Candidate)",
            },
            ShortcutRow {
                keys: "N",
                action: "Survey View (Multi-Photo Compare)",
            },
            ShortcutRow {
                keys: "Shift+E",
                action: "Edit Object",
            },
            ShortcutRow {
                keys: "Shift+I",
                action: "Pixel Inspector",
            },
            ShortcutRow {
                keys: "Shift+Y",
                action: "Adaptive Before / After",
            },
            ShortcutRow {
                keys: "Y",
                action: "Before / After Split Toggle",
            },
            ShortcutRow {
                keys: "\\",
                action: "Before / After Full Toggle",
            },
            ShortcutRow {
                keys: "Shift+R",
                action: "Toggle Split Reference View (Develop)",
            },
            ShortcutRow {
                keys: "F11",
                action: "Toggle Secondary Monitor Display",
            },
            ShortcutRow {
                keys: "L",
                action: "Lights Out (Normal / Dim / Blackout)",
            },
            ShortcutRow {
                keys: "?",
                action: "Toggle Keyboard Shortcuts Sheet",
            },
        ],
    },
    ShortcutGroup {
        title: "PANELS & FOCUS",
        rows: &[
            ShortcutRow {
                keys: "Tab",
                action: "Toggle Left & Right Side Panels",
            },
            ShortcutRow {
                keys: "Shift+Tab",
                action: "Toggle All Panels (Solo Canvas)",
            },
            ShortcutRow {
                keys: "F5",
                action: "Toggle Top Module Bar",
            },
            ShortcutRow {
                keys: "F6",
                action: "Toggle Bottom Filmstrip",
            },
            ShortcutRow {
                keys: "F7",
                action: "Toggle Left Panel",
            },
            ShortcutRow {
                keys: "F8",
                action: "Toggle Right Inspector Panel",
            },
        ],
    },
    ShortcutGroup {
        title: "CULLING & RATING",
        rows: &[
            ShortcutRow {
                keys: "Alt+Left / Right",
                action: "Library history back / forward",
            },
            ShortcutRow {
                keys: "Hold Space",
                action: "Preview hovered Library photo",
            },
            ShortcutRow {
                keys: "P",
                action: "Pick and advance in burst review",
            },
            ShortcutRow {
                keys: "Ctrl+Wheel",
                action: "Resize filmstrip thumbnails",
            },
            ShortcutRow {
                keys: "P",
                action: "Flag as Pick",
            },
            ShortcutRow {
                keys: "X",
                action: "Flag as Reject",
            },
            ShortcutRow {
                keys: "U",
                action: "Clear Pick / Reject Flag",
            },
            ShortcutRow {
                keys: "0-5",
                action: "Set Star Rating (0 to 5 Stars)",
            },
            ShortcutRow {
                keys: "6-9",
                action: "Set Color Label (Red / Yellow / Green / Blue)",
            },
            ShortcutRow {
                keys: "Shift+X/0-5",
                action: "Flag or Rate & Auto-Advance",
            },
            ShortcutRow {
                keys: "<- / ->",
                action: "Previous / Next Photo",
            },
        ],
    },
    ShortcutGroup {
        title: DEVELOP_GROUP,
        rows: &[
            ShortcutRow {
                keys: "Space+Drag",
                action: "Pan without leaving the current tool",
            },
            ShortcutRow {
                keys: "Alt+Reset",
                action: "Hold to preview a section reset",
            },
            ShortcutRow {
                keys: "Shift+Drag",
                action: "Fine adjustment on a slider label",
            },
            ShortcutRow {
                keys: "Right click",
                action: "Copy, paste, reset or pin a slider",
            },
            ShortcutRow {
                keys: "R",
                action: "Crop & Straighten Tool",
            },
            ShortcutRow {
                keys: "Shift+O",
                action: "Cycle Crop Guide",
            },
            ShortcutRow {
                keys: "W",
                action: "WB Eyedropper",
            },
            ShortcutRow {
                keys: "Q",
                action: "Spot Heal / Clone Tool",
            },
            ShortcutRow {
                keys: "K",
                action: "Adjustment Brush Mask",
            },
            ShortcutRow {
                keys: "M",
                action: "Linear Gradient Mask",
            },
            ShortcutRow {
                keys: "Shift+M",
                action: "Radial Gradient Mask",
            },
            ShortcutRow {
                keys: "V",
                action: "Toggle Black & White Conversion",
            },
            ShortcutRow {
                keys: "Shift+P",
                action: "Focus peaking",
            },
            ShortcutRow {
                keys: "Shift+U",
                action: "Auto Tone",
            },
            ShortcutRow {
                keys: "Z / Space",
                action: "Toggle Fit / 1:1 Loupe Zoom",
            },
            ShortcutRow {
                keys: "O",
                action: "Toggle Selected Mask Overlay",
            },
            ShortcutRow {
                keys: "J",
                action: "Toggle Shadow & Highlight Clipping",
            },
            ShortcutRow {
                keys: "A",
                action: "Visualize Sensor Dust Spots",
            },
        ],
    },
    ShortcutGroup {
        title: "IMPORT, EXPORT & BATCH",
        rows: &[
            ShortcutRow {
                keys: "Ctrl+Shift+I",
                action: "Import Photos Dialog",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+E",
                action: "Export Selected / Current Photo",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+C",
                action: "Copy Develop Settings...",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+V",
                action: "Paste Develop Settings",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+S",
                action: "Sync Develop Settings",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+R",
                action: "Reset All Develop Settings",
            },
            ShortcutRow {
                keys: "Ctrl+'",
                action: "Create Virtual Copy",
            },
            ShortcutRow {
                keys: "Ctrl+G",
                action: "Group Selected Photos into Stack",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+G",
                action: "Unstack Selected Photos",
            },
            ShortcutRow {
                keys: "F2",
                action: "Batch Rename Selected Photos",
            },
            ShortcutRow {
                keys: "Ctrl+A",
                action: "Select All Visible Photos",
            },
            ShortcutRow {
                keys: "Ctrl+D",
                action: "Deselect All Photos",
            },
        ],
    },
    ShortcutGroup {
        title: "COMPOSE STUDIO",
        rows: &[
            ShortcutRow {
                keys: "Hold tool key",
                action: "Temporarily switch tools",
            },
            ShortcutRow {
                keys: "Drag tool",
                action: "Reorder tools in the rail",
            },
            ShortcutRow {
                keys: "V",
                action: "Move / Transform",
            },
            ShortcutRow {
                keys: "M",
                action: "Marquee Selection",
            },
            ShortcutRow {
                keys: "L",
                action: "Lasso Selection",
            },
            ShortcutRow {
                keys: "W",
                action: "Magic Wand",
            },
            ShortcutRow {
                keys: "Q",
                action: "Liquify",
            },
            ShortcutRow {
                keys: "B",
                action: "Paint Brush",
            },
            ShortcutRow {
                keys: "E",
                action: "Eraser",
            },
            ShortcutRow {
                keys: "S",
                action: "Clone Stamp",
            },
            ShortcutRow {
                keys: "J",
                action: "Healing Brush",
            },
            ShortcutRow {
                keys: "O",
                action: "Dodge / Burn / Smudge",
            },
            ShortcutRow {
                keys: "P",
                action: "Patch / Move",
            },
            ShortcutRow {
                keys: "G",
                action: "Gradient",
            },
            ShortcutRow {
                keys: "K",
                action: "Paint Bucket",
            },
            ShortcutRow {
                keys: "N",
                action: "Pen Path",
            },
            ShortcutRow {
                keys: "T",
                action: "Text",
            },
            ShortcutRow {
                keys: "U",
                action: "Vector Shape",
            },
            ShortcutRow {
                keys: "C",
                action: "Crop",
            },
            ShortcutRow {
                keys: "I",
                action: "Eyedropper",
            },
            ShortcutRow {
                keys: "X",
                action: "Swap FG / BG Color",
            },
            ShortcutRow {
                keys: "D",
                action: "Default B/W Colors",
            },
            ShortcutRow {
                keys: "Delete",
                action: "Clear selection/layer to transparent",
            },
            ShortcutRow {
                keys: "Ctrl+D",
                action: "Deselect",
            },
            ShortcutRow {
                keys: "Ctrl+J",
                action: "Layer via Copy",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+J",
                action: "Layer via Cut",
            },
            ShortcutRow {
                keys: "Ctrl+Alt+Shift+E",
                action: "Stamp Visible",
            },
            ShortcutRow {
                keys: "Ctrl+S",
                action: "Save .rawrcomp",
            },
            ShortcutRow {
                keys: "Ctrl+Z",
                action: "Undo",
            },
            ShortcutRow {
                keys: "Ctrl+Shift+Z",
                action: "Redo",
            },
        ],
    },
];

impl ShortcutsOverlayState {
    /// Renders the centered, opaque Keyboard Shortcuts cheat sheet modal when `self.open` is true.
    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }

        let mut open = self.open;
        let mut close = ctx.input(|i| i.key_pressed(egui::Key::Escape));

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 220.0).clamp(260.0, 580.0);

        egui::Window::new(tr("Keyboard Shortcuts"))
            .id(egui::Id::unique("rawr_shortcuts_overlay_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(720.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(692.0);
                ui.set_max_width(700.0);

                ScrollArea::vertical()
                    .id_salt("rawr_shortcuts_overlay_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // Two-column balanced layout of shortcut groups:
                        // Left column: Modules & Views, Panels & Focus, Culling & Rating
                        // Right column: Develop Tools & Speed Edit, Import, Export & Batch
                        // Full-width bottom card: Compose Studio (two balanced sub-columns)
                        ui.columns(2, |cols| {
                            cols[0].spacing_mut().item_spacing.y = 8.0;
                            render_shortcut_group(&mut cols[0], &SHORTCUT_GROUPS[0]);
                            render_shortcut_group(&mut cols[0], &SHORTCUT_GROUPS[1]);
                            render_shortcut_group(&mut cols[0], &SHORTCUT_GROUPS[2]);

                            cols[1].spacing_mut().item_spacing.y = 8.0;
                            render_shortcut_group(&mut cols[1], &SHORTCUT_GROUPS[3]);
                            render_shortcut_group(&mut cols[1], &SHORTCUT_GROUPS[4]);
                        });

                        ui.add_space(8.0);
                        render_shortcut_group_two_col(ui, &SHORTCUT_GROUPS[5]);
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr("Press ? or Esc to close"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let close_btn = egui::Button::new(
                            RichText::new(tr("  Close  "))
                                .size(11.5)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add(close_btn).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
    }
}

fn render_shortcut_group(ui: &mut Ui, group: &ShortcutGroup) {
    egui::Frame::new()
        .fill(Color32::from_rgb(20, 20, 23))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(tr(group.title))
                    .size(10.5)
                    .strong()
                    .color(theme::ACCENT_INDIGO_HOVER),
            );
            ui.add_space(5.0);

            egui::Grid::new(("rawr_shortcuts_grid", group.title))
                .num_columns(2)
                .spacing([10.0, 5.0])
                .min_col_width(96.0)
                .max_col_width((ui.available_width() - 112.).max(96.))
                .show(ui, |ui| {
                    let mut draw = |keys: &str, action: &str| {
                        draw_keycap_badge(ui, keys);
                        ui.label(RichText::new(action).size(11.5).color(theme::TEXT_PRIMARY));
                        ui.end_row();
                    };
                    for row in group.rows {
                        draw(row.keys, tr(row.action));
                    }
                    // Use the live bindings so a translated list can't put an action under the wrong key.
                    if group.title == DEVELOP_GROUP {
                        for param in SpeedEditParam::ALL {
                            draw(
                                &tr_format!("{0} + Scroll", param.key().name()),
                                param.label(),
                            );
                        }
                    }
                });
        });
}

fn render_shortcut_group_two_col(ui: &mut Ui, group: &ShortcutGroup) {
    let mid = group.rows.len().div_ceil(2);
    let (left_rows, right_rows) = group.rows.split_at(mid);

    egui::Frame::new()
        .fill(Color32::from_rgb(20, 20, 23))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(tr(group.title))
                    .size(10.5)
                    .strong()
                    .color(theme::ACCENT_INDIGO_HOVER),
            );
            ui.add_space(5.0);

            ui.columns(2, |cols| {
                egui::Grid::new(("rawr_shortcuts_grid_left", group.title))
                    .num_columns(2)
                    .spacing([10.0, 5.0])
                    .min_col_width(116.0)
                    .max_col_width((cols[0].available_width() - 132.).max(116.))
                    .show(&mut cols[0], |ui| {
                        for row in left_rows {
                            draw_keycap_badge(ui, row.keys);
                            ui.label(
                                RichText::new(tr(row.action))
                                    .size(11.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.end_row();
                        }
                    });

                egui::Grid::new(("rawr_shortcuts_grid_right", group.title))
                    .num_columns(2)
                    .spacing([10.0, 5.0])
                    .min_col_width(116.0)
                    .max_col_width((cols[1].available_width() - 132.).max(116.))
                    .show(&mut cols[1], |ui| {
                        for row in right_rows {
                            draw_keycap_badge(ui, row.keys);
                            ui.label(
                                RichText::new(tr(row.action))
                                    .size(11.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.end_row();
                        }
                    });
            });
        });
}

fn draw_keycap_badge(ui: &mut Ui, keys: &str) {
    #[cfg(target_os = "macos")]
    let keys = keys.replace("Ctrl+", "Cmd+");
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 2))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.label(
                RichText::new(keys)
                    .monospace()
                    .strong()
                    .size(10.5)
                    .color(theme::TEXT_PRIMARY),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcuts_overlay_renders_cleanly_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut overlay = ShortcutsOverlayState { open: true };

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        let mut output = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            overlay.show(&ctx);
        });

        assert!(overlay.open);
        assert!(!output.shapes.is_empty());
        output.textures_delta.clear();
    }

    #[test]
    fn shortcuts_overlay_noop_when_closed() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut overlay = ShortcutsOverlayState::default();
        assert!(!overlay.open);

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        let mut output = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            overlay.show(&ctx);
        });

        assert!(!overlay.open);
        output.textures_delta.clear();
    }

    #[test]
    fn shortcuts_overlay_compose_studio_section_ascii_and_clean() {
        let compose = SHORTCUT_GROUPS
            .iter()
            .find(|g| g.title == "COMPOSE STUDIO")
            .expect("COMPOSE STUDIO group must exist");
        assert!(compose.rows.len() >= 25);

        for group in SHORTCUT_GROUPS {
            assert!(group.title.is_ascii(), "non-ASCII title: {}", group.title);
            for row in group.rows {
                assert!(row.keys.is_ascii(), "non-ASCII keys: {}", row.keys);
                assert!(row.action.is_ascii(), "non-ASCII action: {}", row.action);
            }
        }
    }
}
