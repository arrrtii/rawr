use super::{COLOR_CONFLICT, section_label};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::paint_five_point_star;
use egui::{Align, Align2, Color32, RichText, ScrollArea, Sense, Stroke, Vec2};
use rawr_catalog::{SmartCollection, SmartCollectionRule};
use rawr_core::{ColorLabel, PickFlag};

const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_STAR_OFF: Color32 = Color32::from_rgb(76, 76, 86);
const COLOR_PICKED: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_REJECTED: Color32 = Color32::from_rgb(239, 68, 68);

/// Action emitted when the user creates or updates a Smart Collection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmartCollectionDialogAction {
    Create {
        name: String,
        rule: SmartCollectionRule,
    },
    Update {
        id: i64,
        name: String,
        rule: SmartCollectionRule,
    },
}

/// Modal state for creating and editing dynamic rule-based Smart Collections.
pub struct SmartCollectionDialogState {
    pub open: bool,
    pub editing_id: Option<i64>,
    pub name: String,
    pub rule: SmartCollectionRule,
    pub camera_input: String,
    pub lens_input: String,
    pub keyword_input: String,
    pub min_iso_enabled: bool,
    pub min_iso: u32,
    pub max_iso_enabled: bool,
    pub max_iso: u32,
}

impl Default for SmartCollectionDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl SmartCollectionDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            editing_id: None,
            name: String::new(),
            rule: SmartCollectionRule::default(),
            camera_input: String::new(),
            lens_input: String::new(),
            keyword_input: String::new(),
            min_iso_enabled: false,
            min_iso: 100,
            max_iso_enabled: false,
            max_iso: 6400,
        }
    }

    pub fn open_new(&mut self) {
        self.editing_id = None;
        self.name.clear();
        self.rule = SmartCollectionRule::default();
        self.camera_input.clear();
        self.lens_input.clear();
        self.keyword_input.clear();
        self.min_iso_enabled = false;
        self.min_iso = 100;
        self.max_iso_enabled = false;
        self.max_iso = 6400;
        self.open = true;
    }

    pub fn open_edit(&mut self, sc: &SmartCollection) {
        self.editing_id = Some(sc.id);
        self.name = sc.name.clone();
        self.rule = sc.rule.clone();
        self.camera_input = sc.rule.camera_contains.clone().unwrap_or_default();
        self.lens_input = sc.rule.lens_contains.clone().unwrap_or_default();
        self.keyword_input = sc.rule.keyword.clone().unwrap_or_default();
        self.min_iso_enabled = sc.rule.min_iso.is_some();
        self.min_iso = sc.rule.min_iso.unwrap_or(100);
        self.max_iso_enabled = sc.rule.max_iso.is_some();
        self.max_iso = sc.rule.max_iso.unwrap_or(6400);
        self.open = true;
    }

    fn build_rule(&self) -> SmartCollectionRule {
        let mut rule = self.rule.clone();
        rule.camera_contains = clean_opt(&self.camera_input);
        rule.lens_contains = clean_opt(&self.lens_input);
        rule.keyword = clean_opt(&self.keyword_input);
        rule.min_iso = self.min_iso_enabled.then_some(self.min_iso);
        rule.max_iso = self.max_iso_enabled.then_some(self.max_iso);
        rule
    }

    /// Renders the Create / Edit Smart Album modal window.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<SmartCollectionDialogAction> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut action: Option<SmartCollectionDialogAction> = None;

        let title = if self.editing_id.is_some() {
            tr("Edit Smart Album")
        } else {
            tr("New Smart Album")
        };

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 260.0).clamp(220.0, 520.0);

        egui::Window::new(title)
            .id(egui::Id::unique("rawr_smart_collection_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(490.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(464.0);
                ui.set_max_width(470.0);

                ScrollArea::vertical()
                    .id_salt("rawr_smart_collection_body_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        section_label(ui, tr("COLLECTION DETAILS"));
                        egui::Grid::new("rawr_smart_collection_name_grid")
                            .num_columns(2)
                            .spacing([14.0, 8.0])
                            .min_col_width(120.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(tr("Collection Name")).color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.name)
                                        .hint_text(tr("e.g. 5-Star Portraits"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();
                            });

                        ui.add_space(10.0);
                        section_label(ui, tr("CURATION RULES"));
                        egui::Grid::new("rawr_smart_collection_curation_grid")
                            .num_columns(2)
                            .spacing([14.0, 8.0])
                            .min_col_width(120.0)
                            .show(ui, |ui| {
                                // Min Rating (0-5 stars)
                                ui.label(RichText::new(tr("Min Rating")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    for star in 1u8..=5 {
                                        let lit = self.rule.min_rating >= star;
                                        let (rect, resp) = ui
                                            .allocate_exact_size(Vec2::splat(18.0), Sense::click());
                                        paint_five_point_star(
                                            ui.painter(),
                                            rect.center(),
                                            6.5,
                                            if lit { COLOR_STAR_ON } else { COLOR_STAR_OFF },
                                            lit,
                                        );
                                        if resp
                                            .on_hover_text(tr_format!(
                                                "Minimum {0} star(s) (click active to clear)",
                                                star
                                            ))
                                            .clicked()
                                        {
                                            self.rule.min_rating = if self.rule.min_rating == star {
                                                0
                                            } else {
                                                star
                                            };
                                        }
                                    }
                                    ui.add_space(6.0);
                                    let rating_label = if self.rule.min_rating == 0 {
                                        tr("Any").to_owned()
                                    } else {
                                        format!("{} +", self.rule.min_rating)
                                    };
                                    ui.label(
                                        RichText::new(rating_label)
                                            .monospace()
                                            .size(11.0)
                                            .color(theme::TEXT_MUTED),
                                    );
                                    if self.rule.min_rating > 0
                                        && ui
                                            .small_button("×")
                                            .on_hover_text(tr("Clear minimum rating"))
                                            .clicked()
                                    {
                                        self.rule.min_rating = 0;
                                    }
                                });
                                ui.end_row();

                                // Pick Flag filter
                                ui.label(RichText::new(tr("Pick Flag")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    for (flag_opt, label, tint) in [
                                        (None, tr("Any"), theme::TEXT_PRIMARY),
                                        (Some(PickFlag::Picked), tr("Picked"), COLOR_PICKED),
                                        (
                                            Some(PickFlag::Unflagged),
                                            tr("Unflagged"),
                                            theme::TEXT_PRIMARY,
                                        ),
                                        (Some(PickFlag::Rejected), tr("Rejected"), COLOR_REJECTED),
                                    ] {
                                        let selected = self.rule.flag == flag_opt;
                                        let text = if selected {
                                            RichText::new(label).strong().color(tint)
                                        } else {
                                            RichText::new(label).color(theme::TEXT_MUTED)
                                        };
                                        if ui
                                            .add(egui::Button::selectable(selected, text))
                                            .clicked()
                                        {
                                            self.rule.flag = flag_opt;
                                        }
                                    }
                                });
                                ui.end_row();

                                // Color Label filter (Any + 5 painted swatches)
                                ui.label(RichText::new(tr("Color Label")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    let any_selected = self.rule.color_label.is_none();
                                    if ui
                                        .add(egui::Button::selectable(any_selected, tr("Any")))
                                        .clicked()
                                    {
                                        self.rule.color_label = None;
                                    }
                                    for label in [
                                        ColorLabel::Red,
                                        ColorLabel::Yellow,
                                        ColorLabel::Green,
                                        ColorLabel::Blue,
                                        ColorLabel::Purple,
                                    ] {
                                        let selected = self.rule.color_label == Some(label);
                                        let (rect, resp) = ui
                                            .allocate_exact_size(Vec2::splat(20.0), Sense::click());
                                        let [r, g, b] = label.rgb();
                                        ui.painter().circle_filled(
                                            rect.center(),
                                            6.0,
                                            Color32::from_rgb(r, g, b),
                                        );
                                        if selected {
                                            ui.painter().circle_stroke(
                                                rect.center(),
                                                8.2,
                                                Stroke::new(1.6, Color32::WHITE),
                                            );
                                        }
                                        let tip = label.to_xmp_str().map(tr).unwrap_or(tr("Color"));
                                        if resp.on_hover_text(tip).clicked() {
                                            self.rule.color_label =
                                                if selected { None } else { Some(label) };
                                        }
                                    }
                                });
                                ui.end_row();

                                ui.label("");
                                ui.checkbox(
                                    &mut self.rule.edited_only,
                                    tr("Edited Only (has non-neutral adjustments)"),
                                );
                                ui.end_row();
                            });

                        ui.add_space(10.0);
                        section_label(ui, tr("METADATA & EXIF RULES"));
                        egui::Grid::new("rawr_smart_collection_meta_grid")
                            .num_columns(2)
                            .spacing([14.0, 8.0])
                            .min_col_width(120.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(tr("Camera contains")).color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.camera_input)
                                        .hint_text(tr("e.g. Sony, A7R, Fuji"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();

                                ui.label(
                                    RichText::new(tr("Lens contains")).color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.lens_input)
                                        .hint_text(tr("e.g. 35mm, 24-70"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();

                                ui.label(RichText::new(tr("Keyword")).color(theme::TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.keyword_input)
                                        .hint_text(tr("e.g. portfolio, landscape"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();

                                ui.label(RichText::new(tr("ISO Range")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut self.min_iso_enabled, tr("Min ISO"));
                                    ui.add_enabled(
                                        self.min_iso_enabled,
                                        egui::DragValue::new(&mut self.min_iso)
                                            .range(25..=409_600)
                                            .speed(50.0),
                                    );
                                    ui.add_space(10.0);
                                    ui.checkbox(&mut self.max_iso_enabled, tr("Max ISO"));
                                    ui.add_enabled(
                                        self.max_iso_enabled,
                                        egui::DragValue::new(&mut self.max_iso)
                                            .range(25..=409_600)
                                            .speed(50.0),
                                    );
                                });
                                ui.end_row();
                            });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let trimmed_name = self.name.trim().to_owned();
                let iso_invalid =
                    self.min_iso_enabled && self.max_iso_enabled && self.min_iso > self.max_iso;
                let can_save = !trimmed_name.is_empty() && !iso_invalid;
                let primary_label = if self.editing_id.is_some() {
                    tr("  Save Changes  ")
                } else {
                    tr("  Create Smart Album  ")
                };

                ui.horizontal(|ui| {
                    if iso_invalid {
                        ui.label(
                            RichText::new(tr("Min ISO must be <= Max ISO."))
                                .size(11.0)
                                .color(COLOR_CONFLICT),
                        );
                    } else if trimmed_name.is_empty() {
                        ui.label(
                            RichText::new(tr("Enter a name for this Smart Album."))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(primary_label).strong().color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_save, btn).clicked() {
                            let built_rule = self.build_rule();
                            self.rule = built_rule.clone();
                            let name = trimmed_name.clone();
                            action = Some(match self.editing_id {
                                Some(id) => SmartCollectionDialogAction::Update {
                                    id,
                                    name,
                                    rule: built_rule,
                                },
                                None => SmartCollectionDialogAction::Create {
                                    name,
                                    rule: built_rule,
                                },
                            });
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        action
    }
}

fn clean_opt(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}
