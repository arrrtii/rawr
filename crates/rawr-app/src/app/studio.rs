use super::RawrApp;
use crate::{compose_view::ComposeTool, i18n::tr, library_view::WorkspaceMode, theme::Appearance};
use egui::{Context, Ui, containers::panel::PanelState};
use rawr_catalog::CatalogFilter;
use rawr_platform::AppPreferences;
use serde::{Deserialize, Serialize};

const PANELS: [&str; 5] = [
    "rawr_folder_sidebar",
    "rawr_library_metadata",
    "rawr_develop_left",
    "develop",
    "rawr_compose_inspector",
];

#[derive(Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Layout {
    mode: WorkspaceMode,
    left: bool,
    right: bool,
    film: bool,
    metadata: bool,
    second: bool,
    floating: bool,
    compact: bool,
    widths: [u16; 5],
    strip: u16,
}

#[derive(Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Settings {
    pub floating: bool,
    compact: bool,
    appearance: Appearance,
    order: String,
    groups: std::collections::BTreeSet<String>,
    pins: std::collections::BTreeSet<String>,
    restore: bool,
    last: Option<Layout>,
    layouts: Vec<(String, Layout)>,
    pub filters: Vec<(String, CatalogFilter)>,
    strip: u16,
    widths: [u16; 5],
}

#[derive(Default)]
pub(super) struct Studio {
    pub settings: Settings,
    stored: Settings,
    layout_name: String,
    load_widths: bool,
    preview_defaults: bool,
}

fn validated_order(order: &str) -> [ComposeTool; 19] {
    let mut result = ComposeTool::ALL;
    if order.len() == result.len() && result.iter().all(|t| order.contains(t.shortcut())) {
        result.sort_by_key(|t| order.find(t.shortcut()));
    }
    result
}

impl RawrApp {
    fn layout(&self) -> Layout {
        Layout {
            mode: self.mode,
            left: self.show_left_panel,
            right: self.show_right_panel,
            film: self.show_filmstrip,
            metadata: self.show_metadata_panel,
            second: self.secondary_window_open,
            floating: self.studio.settings.floating,
            compact: self.compose.compact_tools,
            widths: self.studio.settings.widths,
            strip: self.studio.settings.strip,
        }
    }

    fn use_layout(&mut self, layout: Layout, ctx: &Context) {
        self.set_mode(layout.mode, ctx);
        if self.mode != layout.mode {
            return;
        }
        self.show_left_panel = layout.left;
        self.show_right_panel = layout.right;
        self.show_filmstrip = layout.film;
        self.show_metadata_panel = layout.metadata;
        self.secondary_window_open = layout.second;
        self.studio.settings.floating = layout.floating;
        self.compose.compact_tools = layout.compact;
        self.studio.settings.widths = layout.widths;
        self.studio.settings.strip = layout.strip;
        self.studio.load_widths = true;
    }

    pub(super) fn restore_studio(&mut self, restore: bool, ctx: &Context) {
        let Some(settings) = self
            .prefs
            .studio
            .clone()
            .and_then(|v| serde_json::from_value::<Settings>(v).ok())
        else {
            return;
        };
        self.develop_state.pinned_groups = settings.groups.clone();
        ctx.data_mut(|d| {
            d.insert_temp(egui::Id::unique("pinned_sliders"), settings.pins.clone());
            for label in &settings.pins {
                d.insert_temp(egui::Id::unique(("slider_pin", label.as_str())), true);
            }
        });
        self.compose.tool_order = validated_order(&settings.order);
        self.compose.compact_tools = settings.compact;
        self.studio.load_widths = true;
        self.studio.stored = settings.clone();
        self.studio.settings = settings;
        if restore
            && self.studio.settings.restore
            && let Some(l) = self.studio.settings.last.clone()
        {
            self.use_layout(l, ctx);
        }
    }

    pub(super) fn save_studio(&mut self, prefs: &mut AppPreferences) {
        let last = self.studio.settings.restore.then(|| self.layout());
        let s = &mut self.studio.settings;
        s.last = last;
        s.groups.clone_from(&self.develop_state.pinned_groups);
        s.compact = self.compose.compact_tools;
        if self.compose.tool_order == ComposeTool::ALL {
            s.order.clear();
        } else {
            s.order = self
                .compose
                .tool_order
                .iter()
                .map(|t| t.shortcut())
                .collect();
        }
        if self.studio.stored != *s
            && let Ok(value) = serde_json::to_value(&*s)
        {
            prefs.studio = Some(value);
            self.studio.stored = s.clone();
        }
    }

    pub(super) fn studio_frame(&mut self, ui: &mut Ui) {
        let s = &mut self.studio.settings;
        let look = if std::mem::take(&mut self.studio.preview_defaults) {
            Appearance::default()
        } else {
            s.appearance
        };
        look.apply(ui);
        if let Some(pins) = ui.data(|d| d.get_temp(egui::Id::unique("pinned_sliders"))) {
            s.pins = pins;
        }
        for (name, width) in PANELS.into_iter().zip(&mut s.widths) {
            let id = ui.scope_id().with(name);
            if self.studio.load_widths && *width > 0 {
                let state = PanelState {
                    outer_rect: egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(f32::from(*width), ui.available_height()),
                    ),
                };
                ui.data_mut(|d| d.insert_persisted(id, state));
            } else if let Some(state) = PanelState::load(ui.ctx(), id) {
                *width = state.size().x.round() as u16;
            }
        }
        let strip_id = egui::Id::unique("strip_size");
        if self.studio.load_widths {
            ui.data_mut(|d| {
                d.insert_temp(
                    strip_id,
                    if s.strip == 0 {
                        84.0_f32
                    } else {
                        f32::from(s.strip).clamp(60., 176.)
                    },
                )
            });
        } else if let Some(size) = ui.data(|d| d.get_temp::<f32>(strip_id)) {
            s.strip = size.round() as u16;
        }
        self.studio.load_widths = false;
    }

    pub(super) fn workspace_menu(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.set_min_width(210.);
        #[cfg(target_os = "macos")]
        self.automatic_update_setting(ui);
        if self.batch_history.available() && ui.button(self.batch_history.label()).clicked() {
            self.undo_batch();
            ui.close();
        }
        for (title, mode, left, right, film) in [
            ("Culling", WorkspaceMode::Library, false, true, true),
            ("Editing", WorkspaceMode::Develop, true, true, true),
            ("Retouching", WorkspaceMode::Compose, true, true, true),
            ("Presentation", WorkspaceMode::Develop, false, false, false),
        ] {
            if ui.button(tr(title)).clicked() {
                self.use_layout(
                    Layout {
                        mode,
                        left,
                        right,
                        film,
                        metadata: mode == WorkspaceMode::Library,
                        second: false,
                        floating: false,
                        ..self.layout()
                    },
                    &ctx,
                );
                ui.close();
            }
        }
        let mut remove = None;
        for i in 0..self.studio.settings.layouts.len() {
            ui.horizontal(|ui| {
                let (name, layout) = &self.studio.settings.layouts[i];
                if ui.button(name).clicked() {
                    self.use_layout(layout.clone(), &ctx);
                    ui.close();
                }
                if ui.small_button(tr("Remove")).clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            self.studio.settings.layouts.remove(i);
        }
        ui.separator();
        ui.checkbox(&mut self.studio.settings.floating, tr("Float inspector"));
        ui.checkbox(&mut self.show_left_panel, tr("Left panel"));
        ui.checkbox(&mut self.show_right_panel, tr("Right panel"));
        ui.checkbox(&mut self.show_filmstrip, tr("Filmstrip"));
        ui.checkbox(&mut self.secondary_window_open, tr("Secondary display"));
        ui.checkbox(
            &mut self.studio.settings.restore,
            tr("Restore workspace at startup"),
        );
        ui.menu_button(tr("Appearance"), |ui| self.appearance_menu(ui));
        ui.separator();
        ui.add(
            egui::TextEdit::singleline(&mut self.studio.layout_name)
                .hint_text(tr("Workspace name"))
                .char_limit(48),
        );
        let name = self.studio.layout_name.trim();
        let valid =
            !name.is_empty() && !self.studio.settings.layouts.iter().any(|(n, _)| n == name);
        if ui
            .add_enabled(valid, egui::Button::new(tr("Save workspace")))
            .clicked()
        {
            let layout = self.layout();
            self.studio.settings.layouts.push((name.to_owned(), layout));
            self.studio.layout_name.clear();
            ui.close();
        }
    }

    pub(super) fn appearance_menu(&mut self, ui: &mut Ui) {
        let s = &mut self.studio.settings.appearance;
        ui.label(tr("Selection color"));
        ui.horizontal(|ui| {
            for (idx, label) in [(0, "Copper"), (1, "Silver"), (2, "Gold")] {
                ui.selectable_value(&mut s.accent, idx, tr(label));
            }
        });
        ui.label(tr("Canvas"));
        ui.horizontal(|ui| {
            for matte in [1, 0, 2, 3, 4] {
                let color = Appearance { matte, ..*s }.canvas();
                let stroke = if s.matte == matte {
                    egui::Stroke::new(2., s.accent())
                } else {
                    egui::Stroke::NONE
                };
                if ui
                    .add(
                        egui::Button::new("")
                            .min_size(egui::vec2(34., 24.))
                            .fill(color)
                            .stroke(stroke),
                    )
                    .clicked()
                {
                    s.matte = matte;
                }
            }
        });
        ui.label(tr("Spacing"));
        ui.horizontal(|ui| {
            for (idx, label) in [(-1, "Tight"), (0, "Normal"), (1, "Roomy")] {
                ui.selectable_value(&mut s.density, idx, tr(label));
            }
        });
        let mut labels = !self.compose.compact_tools;
        if ui.checkbox(&mut labels, tr("Show tool names")).changed() {
            self.compose.compact_tools = !labels;
        }
        if ui
            .button(tr("Hold for defaults"))
            .is_pointer_button_down_on()
        {
            self.studio.preview_defaults = true;
            ui.ctx().request_repaint();
        }
        if ui.button(tr("Restore defaults")).clicked() {
            *s = Appearance::default();
            self.compose.compact_tools = false;
        }
    }

    pub(super) fn activity_line(&self, ui: &mut Ui) {
        let label = if self.pending_bulk_edit.is_some() {
            "Updating photos"
        } else if self.pending_focus_cull.is_some() {
            "Analyzing focus"
        } else if self.pending_preview_build.is_some() || self.pending_smart_preview_build.is_some()
        {
            "Building previews"
        } else if self.pending_batch_denoise.is_some() {
            "Batch denoise"
        } else if self.pending_face_scan.is_some() || self.pending_people_scan.is_some() {
            "Scanning faces"
        } else {
            return;
        };
        egui::Panel::bottom("studio_activity")
            .exact_size(22.)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(12.));
                    ui.small(tr(label));
                });
            });
    }
}

#[cfg(test)]
#[test]
fn invalid_tool_layout_cannot_hide_a_tool() {
    let mut tools = ComposeTool::ALL;
    assert_eq!(validated_order(&"B".repeat(19)), tools);
    tools.reverse();
    let reversed: String = tools.iter().map(|t| t.shortcut()).collect();
    assert_eq!(validated_order(&reversed), tools);
}
