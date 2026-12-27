use super::image_ops::fit_rect_preserving_aspect;
use super::map_canvas::render_map_canvas;
use super::{ModulesAction, UV_FULL};
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, Ui, vec2,
};
use rawr_catalog::{CatalogEntry, ThumbnailCache};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Interactive pan/zoom, live OSM tile cache, reverse geocoding, and manual GPS
/// coordinate state for the Map module.
#[derive(Clone)]
pub struct MapViewState {
    pub center_lat: f64,
    pub center_lon: f64,
    pub zoom: f32,
    pub lat_input: String,
    pub lon_input: String,
    pub last_selected: Option<PathBuf>,
    pub use_live_osm_tiles: bool,
    pub osm_tile_textures: HashMap<(u8, u32, u32), egui::TextureHandle>,
    pub reverse_geocode_busy: bool,
    pub last_geocode_place: Option<String>,
}

impl std::fmt::Debug for MapViewState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapViewState")
            .field("center_lat", &self.center_lat)
            .field("center_lon", &self.center_lon)
            .field("zoom", &self.zoom)
            .field("lat_input", &self.lat_input)
            .field("lon_input", &self.lon_input)
            .field("last_selected", &self.last_selected)
            .field("use_live_osm_tiles", &self.use_live_osm_tiles)
            .field("osm_tile_textures_count", &self.osm_tile_textures.len())
            .field("reverse_geocode_busy", &self.reverse_geocode_busy)
            .field("last_geocode_place", &self.last_geocode_place)
            .finish()
    }
}

impl Default for MapViewState {
    fn default() -> Self {
        Self {
            center_lat: 20.0,
            center_lon: 0.0,
            zoom: 1.0,
            lat_input: String::new(),
            lon_input: String::new(),
            last_selected: None,
            use_live_osm_tiles: true,
            osm_tile_textures: HashMap::new(),
            reverse_geocode_busy: false,
            last_geocode_place: None,
        }
    }
}

/// Renders the Map module with interactive pan/zoom world canvas, pin clustering,
/// manual GPS editor, and GPX tracklog import trigger.
pub fn render_map_view(
    ui: &mut Ui,
    state: &mut MapViewState,
    entries: &[CatalogEntry],
    selected: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    let selected_entry = selected.and_then(|p| entries.iter().find(|e| e.path == p));
    let selected_owned = selected.map(Path::to_path_buf);
    if state.last_selected != selected_owned {
        state.last_selected = selected_owned;
        state.last_geocode_place = None;
        if let Some(entry) = selected_entry {
            state.lat_input = entry.gps_lat.map(|v| format!("{v:.6}")).unwrap_or_default();
            state.lon_input = entry.gps_lon.map(|v| format!("{v:.6}")).unwrap_or_default();
        } else {
            state.lat_input.clear();
            state.lon_input.clear();
        }
    }

    let geotagged: Vec<&CatalogEntry> = entries
        .iter()
        .filter(|e| e.gps_lat.is_some() && e.gps_lon.is_some())
        .collect();

    // ── Top Bar ──────────────────────────────────────────────────────────────
    egui::Panel::top("rawr_map_header")
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::symmetric(14, 9))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("MAP"))
                        .strong()
                        .size(12.5)
                        .color(Color32::WHITE),
                );
                ui.separator();

                let gpx_btn = egui::Button::new(
                    RichText::new(tr("Load GPX Tracklog..."))
                        .size(12.0)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add(gpx_btn).clicked() {
                    action.import_gpx = true;
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new(tr_format!("{0} / {1} geotagged", geotagged.len(), entries.len()))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );

                ui.separator();
                ui.checkbox(&mut state.use_live_osm_tiles, tr("Live Map Tiles (OSM)"))
                    .on_hover_text(
                        tr("Stream OpenStreetMap Web Mercator street/city tiles with instant offline vector fallback"),
                    );

                let max_zoom = if state.use_live_osm_tiles {
                    65_536.0
                } else {
                    64.0
                };
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(tr("Fit World")).clicked() {
                        state.center_lat = 20.0;
                        state.center_lon = 0.0;
                        state.zoom = 1.0;
                    }
                    if ui.button(tr("Zoom -")).clicked() {
                        state.zoom = (state.zoom / 1.5).clamp(1.0, max_zoom);
                    }
                    if ui.button(tr("Zoom +")).clicked() {
                        state.zoom = (state.zoom * 1.5).clamp(1.0, max_zoom);
                    }
                    ui.label(
                        RichText::new(format!("{:.1}x", state.zoom))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });
        });

    // ── Right Sidebar (256px) ────────────────────────────────────────────────
    egui::Panel::right("rawr_map_sidebar")
        .exact_size(256.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(12))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.label(
                RichText::new(tr("SELECTED PHOTO GPS"))
                    .size(11.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);

            if let Some(entry) = selected_entry {
                let (thumb_rect, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 120.0), Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(thumb_rect, CornerRadius::same(6), theme::BG_CANVAS);
                if let Some(tex) = thumbs.get_or_request(&entry.path, cache, &ctx) {
                    let fit = fit_rect_preserving_aspect(thumb_rect.shrink(2.0), tex.resolution_vec2());
                    painter.image(tex.id(), fit, UV_FULL, Color32::WHITE);
                } else {
                    painter.text(
                        thumb_rect.center(),
                        Align2::CENTER_CENTER,
                        tr("Loading preview..."),
                        FontId::proportional(11.0),
                        theme::TEXT_MUTED,
                    );
                }
                painter.rect_stroke(
                    thumb_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );

                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(&entry.file_name)
                            .size(12.0)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    )
                    .truncate(),
                );
                ui.add_space(6.0);

                ui.label(RichText::new(tr("Latitude (-90..90)")).size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    egui::TextEdit::singleline(&mut state.lat_input)
                        .desired_width(ui.available_width())
                        .hint_text("e.g. 35.6762"),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new(tr("Longitude (-180..180)"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut state.lon_input)
                        .desired_width(ui.available_width())
                        .hint_text("e.g. 139.6503"),
                );
                ui.add_space(6.0);

                let parsed_lat = state.lat_input.trim().parse::<f64>().ok().filter(|v| {
                    v.is_finite() && (-90.0..=90.0).contains(v)
                });
                let parsed_lon = state.lon_input.trim().parse::<f64>().ok().filter(|v| {
                    v.is_finite() && (-180.0..=180.0).contains(v)
                });
                let valid_coords = parsed_lat.is_some() && parsed_lon.is_some();

                ui.horizontal(|ui| {
                    let set_btn = egui::Button::new(
                        RichText::new(tr("Set GPS"))
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if valid_coords {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                    if ui.add_enabled(valid_coords, set_btn).clicked()
                        && let (Some(lat), Some(lon)) = (parsed_lat, parsed_lon)
                    {
                        action.set_photo_gps = Some((entry.path.clone(), Some(lat), Some(lon)));
                        state.center_lat = lat;
                        state.center_lon = lon;
                        state.zoom = state.zoom.max(4.0);
                    }

                    let has_gps = entry.gps_lat.is_some() || entry.gps_lon.is_some();
                    if ui
                        .add_enabled(has_gps, egui::Button::new(tr("Clear GPS")))
                        .clicked()
                    {
                        action.set_photo_gps = Some((entry.path.clone(), None, None));
                        state.lat_input.clear();
                        state.lon_input.clear();
                        state.last_geocode_place = None;
                    }
                });

                if let (Some(lat), Some(lon)) = (entry.gps_lat, entry.gps_lon) {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let lookup_btn = egui::Button::new(
                            RichText::new(if state.reverse_geocode_busy {
                                tr("Looking up...")
                            } else {
                                tr("Lookup Place Name")
                            })
                            .size(11.0)
                            .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                        if ui
                            .add_enabled(!state.reverse_geocode_busy, lookup_btn)
                            .on_hover_text(
                                tr("Reverse-geocode these GPS coordinates via OpenStreetMap Nominatim"),
                            )
                            .clicked()
                        {
                            action.reverse_geocode_photo = Some((entry.path.clone(), lat, lon));
                        }
                        if state.reverse_geocode_busy {
                            ui.spinner();
                        }
                    });

                    if let Some(place) = &state.last_geocode_place {
                        ui.add_space(4.0);
                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(5))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .inner_margin(Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(place)
                                            .size(10.5)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .wrap(),
                                );
                            });
                    }
                }
            } else {
                ui.label(
                    RichText::new(tr("Select a photo to view or assign GPS coordinates."))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );
            }

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(8.0);

            ui.label(
                RichText::new(tr_format!("GEOTAGGED PHOTOS ({0})", geotagged.len()))
                    .size(11.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);

            if geotagged.is_empty() {
                ui.label(
                    RichText::new(
                        tr("No geotagged photos in this folder. Load a GPX tracklog or enter coordinates above."),
                    )
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
                );
            } else {
                let row_height = 46.0;
                ScrollArea::vertical()
                    .id_salt("rawr_map_geotagged_list")
                    .auto_shrink([false, false])
                    .show_rows(ui, row_height, geotagged.len(), |ui, row_range| {
                        for entry in &geotagged[row_range] {
                            let (Some(lat), Some(lon)) = (entry.gps_lat, entry.gps_lon) else {
                                continue;
                            };
                            let is_sel = selected == Some(entry.path.as_path());
                            let fill = if is_sel {
                                theme::ACCENT_INDIGO.gamma_multiply(0.28)
                            } else {
                                theme::BG_SURFACE
                            };
                            let stroke = if is_sel {
                                Stroke::new(1.0, theme::ACCENT_INDIGO)
                            } else {
                                Stroke::new(1.0, theme::BORDER_HAIRLINE)
                            };
                            let resp = egui::Frame::new()
                                .fill(fill)
                                .corner_radius(CornerRadius::same(5))
                                .stroke(stroke)
                                .inner_margin(Margin::symmetric(8, 5))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&entry.file_name)
                                                .size(11.5)
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .truncate(),
                                    );
                                    ui.label(
                                        RichText::new(format!("{lat:.4}, {lon:.4}"))
                                            .monospace()
                                            .size(10.0)
                                            .color(theme::TEXT_MUTED),
                                    );
                                })
                                .response
                                .interact(Sense::click());
                            if resp.clicked() {
                                state.center_lat = lat;
                                state.center_lon = lon;
                                state.zoom = state.zoom.max(4.0);
                                action.select_photo = Some(entry.path.clone());
                            }
                        }
                    });
            }
        });

    // ── Center Interactive Map Canvas ────────────────────────────────────────
    action.merge(render_map_canvas(
        ui, state, &geotagged, selected, thumbs, cache,
    ));

    action
}
