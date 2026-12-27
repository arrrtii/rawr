use super::image_ops::{fit_rect_preserving_aspect, truncate_label};
use super::map_geo::{WORLD_CONTINENTS, triangulate_simple_polygon};
use super::{MapViewState, ModulesAction, UV_FULL};
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
    Ui, pos2, vec2,
};
use rawr_catalog::{
    CatalogEntry, ThumbnailCache, clamp_tile_coords, lat_lon_to_tile_f64, tile_to_lat_lon,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(super) const MAX_OSM_TILE_REQUESTS_PER_FRAME: usize = 36;

pub(super) fn render_map_canvas(
    ui: &mut Ui,
    state: &mut MapViewState,
    geotagged: &[&CatalogEntry],
    selected: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    // ── Center Interactive Map Canvas ────────────────────────────────────────
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::ZERO),
        )
        .show(ui, |ui| {
            let available = ui.available_size();
            let (rect, response) =
                ui.allocate_exact_size(available.max(vec2(160.0, 120.0)), Sense::click_and_drag());

            let max_zoom = if state.use_live_osm_tiles {
                65_536.0
            } else {
                64.0
            };
            state.zoom = state.zoom.clamp(1.0, max_zoom);
            let base_px_per_deg = ((rect.width() / 360.0).min(rect.height() / 180.0)).max(0.5);
            let base_world_px = f64::from(base_px_per_deg) * 360.0;

            let mercator_params = |zoom: f32| -> (u8, f64) {
                let world_px = (base_world_px * f64::from(zoom)).max(256.0);
                let z = (world_px / 256.0).log2().floor().clamp(0.0, 18.0) as u8;
                let tile_px = world_px / 2.0_f64.powi(i32::from(z));
                (z, tile_px)
            };

            // Drag to pan
            if response.dragged() {
                let delta = response.drag_delta();
                if state.use_live_osm_tiles {
                    let (z, tile_px) = mercator_params(state.zoom);
                    let n = 2.0_f64.powi(i32::from(z));
                    let (cx, cy) = lat_lon_to_tile_f64(state.center_lat, state.center_lon, z);
                    let next_cx = cx - f64::from(delta.x) / tile_px;
                    let next_cy = (cy - f64::from(delta.y) / tile_px).clamp(0.0, n);
                    let (lat, lon) = tile_to_lat_lon(next_cx, next_cy, z);
                    state.center_lat = lat.clamp(-85.0, 85.0);
                    state.center_lon = lon.clamp(-180.0, 180.0);
                } else {
                    let px_per_deg = f64::from(base_px_per_deg * state.zoom);
                    state.center_lon =
                        (state.center_lon - f64::from(delta.x) / px_per_deg).clamp(-180.0, 180.0);
                    state.center_lat =
                        (state.center_lat + f64::from(delta.y) / px_per_deg).clamp(-85.0, 85.0);
                }
            }

            // Scroll to zoom around pointer
            if response.hovered() {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll_y.abs() > 0.1 {
                    let old_zoom = state.zoom;
                    let factor = (1.0 + scroll_y * 0.0025).clamp(0.75, 1.35);
                    let new_zoom = (old_zoom * factor).clamp(1.0, max_zoom);
                    if let Some(pointer) = response.hover_pos() {
                        let dx = f64::from(pointer.x - rect.center().x);
                        let dy = f64::from(pointer.y - rect.center().y);
                        if state.use_live_osm_tiles {
                            let (old_z, old_tpx) = mercator_params(old_zoom);
                            let (old_cx, old_cy) =
                                lat_lon_to_tile_f64(state.center_lat, state.center_lon, old_z);
                            let (ptr_lat, ptr_lon) = tile_to_lat_lon(
                                old_cx + dx / old_tpx,
                                old_cy + dy / old_tpx,
                                old_z,
                            );
                            let (new_z, new_tpx) = mercator_params(new_zoom);
                            let n = 2.0_f64.powi(i32::from(new_z));
                            let (ptr_tx, ptr_ty) = lat_lon_to_tile_f64(ptr_lat, ptr_lon, new_z);
                            let (new_lat, new_lon) = tile_to_lat_lon(
                                ptr_tx - dx / new_tpx,
                                (ptr_ty - dy / new_tpx).clamp(0.0, n),
                                new_z,
                            );
                            state.center_lat = new_lat.clamp(-85.0, 85.0);
                            state.center_lon = new_lon.clamp(-180.0, 180.0);
                        } else {
                            let old_ppd = f64::from(base_px_per_deg * old_zoom);
                            let new_ppd = f64::from(base_px_per_deg * new_zoom);
                            let ptr_lon = state.center_lon + dx / old_ppd;
                            let ptr_lat = state.center_lat - dy / old_ppd;
                            state.center_lon = (ptr_lon - dx / new_ppd).clamp(-180.0, 180.0);
                            state.center_lat = (ptr_lat + dy / new_ppd).clamp(-85.0, 85.0);
                        }
                    }
                    state.zoom = new_zoom;
                }
            }

            // Double-click to zoom into pointer location
            if response.double_clicked()
                && let Some(pointer) = response.interact_pointer_pos()
            {
                let dx = f64::from(pointer.x - rect.center().x);
                let dy = f64::from(pointer.y - rect.center().y);
                if state.use_live_osm_tiles {
                    let (z, tile_px) = mercator_params(state.zoom);
                    let (cx, cy) = lat_lon_to_tile_f64(state.center_lat, state.center_lon, z);
                    let (lat, lon) = tile_to_lat_lon(cx + dx / tile_px, cy + dy / tile_px, z);
                    state.center_lat = lat.clamp(-85.0, 85.0);
                    state.center_lon = lon.clamp(-180.0, 180.0);
                } else {
                    let ppd = f64::from(base_px_per_deg * state.zoom);
                    state.center_lon = (state.center_lon + dx / ppd).clamp(-180.0, 180.0);
                    state.center_lat = (state.center_lat - dy / ppd).clamp(-85.0, 85.0);
                }
                state.zoom = (state.zoom * 2.0).clamp(1.0, max_zoom);
            }

            let px_per_deg = base_px_per_deg * state.zoom;
            let (merc_z, merc_tile_px) = mercator_params(state.zoom);
            let (merc_center_tx, merc_center_ty) =
                lat_lon_to_tile_f64(state.center_lat, state.center_lon, merc_z);
            let use_mercator = state.use_live_osm_tiles;

            let project = |lat: f64, lon: f64| -> Pos2 {
                if use_mercator {
                    let (tx, ty) = lat_lon_to_tile_f64(lat, lon, merc_z);
                    let x = rect.center().x + ((tx - merc_center_tx) * merc_tile_px) as f32;
                    let y = rect.center().y + ((ty - merc_center_ty) * merc_tile_px) as f32;
                    pos2(x, y)
                } else {
                    let x = rect.center().x + ((lon - state.center_lon) as f32) * px_per_deg;
                    let y = rect.center().y - ((lat - state.center_lat) as f32) * px_per_deg;
                    pos2(x, y)
                }
            };

            let painter = ui.painter_at(rect);

            // Deep darkroom ocean backdrop
            painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(14, 16, 21));

            // Graticule gridlines (adaptive step based on zoom)
            let step_deg: i32 = if state.zoom >= 16.0 {
                2
            } else if state.zoom >= 6.0 {
                10
            } else if state.zoom >= 2.5 {
                15
            } else {
                30
            };
            let grid_stroke = Stroke::new(0.75, Color32::from_rgba_unmultiplied(72, 82, 102, 55));
            let axis_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(96, 110, 136, 95));

            let mut lon = -180;
            while lon <= 180 {
                let p0 = project(85.0, f64::from(lon));
                let p1 = project(-85.0, f64::from(lon));
                if p0.x >= rect.left() - 2.0 && p0.x <= rect.right() + 2.0 {
                    painter
                        .line_segment([p0, p1], if lon == 0 { axis_stroke } else { grid_stroke });
                    if lon % (step_deg * 2) == 0
                        && !(use_mercator && p0.x + 3.0 > rect.right() - 196.0)
                    {
                        painter.text(
                            pos2(p0.x + 3.0, rect.bottom() - 14.0),
                            Align2::LEFT_BOTTOM,
                            tr_format!("{0} deg", lon),
                            FontId::monospace(9.5),
                            Color32::from_rgba_unmultiplied(128, 138, 158, 130),
                        );
                    }
                }
                lon += step_deg;
            }

            let mut lat = -60;
            while lat <= 80 {
                let p0 = project(f64::from(lat), -180.0);
                let p1 = project(f64::from(lat), 180.0);
                if p0.y >= rect.top() - 2.0 && p0.y <= rect.bottom() + 2.0 {
                    painter
                        .line_segment([p0, p1], if lat == 0 { axis_stroke } else { grid_stroke });
                    if lat % (step_deg * 2) == 0 {
                        painter.text(
                            pos2(rect.left() + 6.0, p0.y - 2.0),
                            Align2::LEFT_BOTTOM,
                            tr_format!("{0} deg", lat),
                            FontId::monospace(9.5),
                            Color32::from_rgba_unmultiplied(128, 138, 158, 130),
                        );
                    }
                }
                lat += step_deg;
            }

            // Determine visible OSM tile coverage first so we can skip ear-clipping the
            // offline WORLD_CONTINENTS fallback polygons whenever every visible tile is ready.
            let mut loaded_osm_tiles: Vec<(egui::TextureId, Rect)> = Vec::new();
            let mut missing_tiles: Vec<(f64, (u8, u32, u32))> = Vec::new();
            if use_mercator {
                let half_w_tiles = f64::from(rect.width()) * 0.5 / merc_tile_px;
                let half_h_tiles = f64::from(rect.height()) * 0.5 / merc_tile_px;
                let min_ix = (merc_center_tx - half_w_tiles).floor() as i64;
                let max_ix = (merc_center_tx + half_w_tiles).floor() as i64;
                let min_iy = (merc_center_ty - half_h_tiles).floor() as i64;
                let max_iy = (merc_center_ty + half_h_tiles).floor() as i64;

                let mut queued_missing: HashSet<(u8, u32, u32)> = HashSet::new();
                for iy in min_iy..=max_iy {
                    for ix in min_ix..=max_ix {
                        let Some((tx, ty)) = clamp_tile_coords(ix, iy, merc_z) else {
                            continue;
                        };
                        let key = (merc_z, tx, ty);
                        if let Some(handle) = state.osm_tile_textures.get(&key) {
                            let x0 = rect.center().x
                                + ((ix as f64 - merc_center_tx) * merc_tile_px) as f32;
                            let y0 = rect.center().y
                                + ((iy as f64 - merc_center_ty) * merc_tile_px) as f32;
                            let x1 = rect.center().x
                                + (((ix + 1) as f64 - merc_center_tx) * merc_tile_px) as f32;
                            let y1 = rect.center().y
                                + (((iy + 1) as f64 - merc_center_ty) * merc_tile_px) as f32;
                            let tile_rect = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
                            loaded_osm_tiles.push((handle.id(), tile_rect));
                        } else if queued_missing.insert(key) {
                            let dx = (ix as f64 + 0.5) - merc_center_tx;
                            let dy = (iy as f64 + 0.5) - merc_center_ty;
                            missing_tiles.push((dx * dx + dy * dy, key));
                        }
                    }
                }

                if !missing_tiles.is_empty() {
                    missing_tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for (_, key) in missing_tiles.iter().take(MAX_OSM_TILE_REQUESTS_PER_FRAME) {
                        action.request_osm_tiles.push(*key);
                    }
                }
            }

            let all_visible_tiles_loaded =
                use_mercator && !loaded_osm_tiles.is_empty() && missing_tiles.is_empty();

            // Stylized dark-slate continent polygons (triangulated fill + crisp coastline outline).
            // Skipped when all visible OSM tiles are loaded and cover the viewport completely.
            if !all_visible_tiles_loaded {
                let land_fill = Color32::from_rgb(31, 35, 44);
                let land_stroke = Stroke::new(1.15, Color32::from_rgb(66, 74, 92));
                for poly in WORLD_CONTINENTS {
                    let screen_pts: Vec<Pos2> = poly
                        .iter()
                        .map(|&(lon_d, lat_d)| project(lat_d, lon_d))
                        .collect();
                    if let Some(mesh) = triangulate_simple_polygon(&screen_pts, land_fill) {
                        painter.add(Shape::mesh(mesh));
                    }
                    painter.add(Shape::closed_line(screen_pts, land_stroke));
                }
            }

            // Paint loaded OpenStreetMap Web Mercator tiles seamlessly over the vector fallback.
            if !loaded_osm_tiles.is_empty() {
                let tile_tint = Color32::from_gray(236);
                for (tex_id, tile_rect) in loaded_osm_tiles {
                    painter.image(tex_id, tile_rect, UV_FULL, tile_tint);
                }
            }

            // Cluster geotagged photo pins within 20px screen distance using an O(N) spatial grid.
            struct PinCluster<'a> {
                center: Pos2,
                avg_lat: f64,
                avg_lon: f64,
                items: Vec<&'a CatalogEntry>,
            }
            let mut clusters: Vec<PinCluster<'_>> = Vec::new();
            const CLUSTER_RADIUS_PX: f32 = 20.0;
            let mut spatial_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();

            for entry in geotagged {
                let (Some(lat), Some(lon)) = (entry.gps_lat, entry.gps_lon) else {
                    continue;
                };
                let p = project(lat, lon);
                if !rect.expand(36.0).contains(p) {
                    continue;
                }
                let gx = (p.x / CLUSTER_RADIUS_PX).floor() as i32;
                let gy = (p.y / CLUSTER_RADIUS_PX).floor() as i32;

                let mut found_cluster: Option<usize> = None;
                'cell_search: for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = spatial_grid.get(&(gx + dx, gy + dy)) {
                            for &cid in bucket {
                                if clusters[cid].center.distance(p) <= CLUSTER_RADIUS_PX {
                                    found_cluster = Some(cid);
                                    break 'cell_search;
                                }
                            }
                        }
                    }
                }

                if let Some(cid) = found_cluster {
                    let existing = &mut clusters[cid];
                    let n = existing.items.len() as f64;
                    existing.avg_lat = (existing.avg_lat * n + lat) / (n + 1.0);
                    existing.avg_lon = (existing.avg_lon * n + lon) / (n + 1.0);
                    existing.center = project(existing.avg_lat, existing.avg_lon);
                    existing.items.push(entry);
                } else {
                    let cid = clusters.len();
                    clusters.push(PinCluster {
                        center: p,
                        avg_lat: lat,
                        avg_lon: lon,
                        items: vec![entry],
                    });
                    spatial_grid.entry((gx, gy)).or_default().push(cid);
                }
            }

            // Render pins & handle hover/click
            let hover_pos = response.hover_pos();
            let click_pos = if response.clicked() {
                response.interact_pointer_pos()
            } else {
                None
            };
            let mut hovered_cluster: Option<usize> = None;

            for (idx, cluster) in clusters.iter().enumerate() {
                let count = cluster.items.len();
                let contains_selected = selected
                    .is_some_and(|sel| cluster.items.iter().any(|e| e.path.as_path() == sel));
                let radius = if count > 1 {
                    13.0
                } else if contains_selected {
                    9.5
                } else {
                    7.5
                };

                let is_hovered =
                    hover_pos.is_some_and(|hp| hp.distance(cluster.center) <= radius + 4.0);
                if is_hovered {
                    hovered_cluster = Some(idx);
                }

                // Soft shadow ring + bright indigo pin badge
                painter.circle_filled(
                    cluster.center + vec2(0.0, 2.0),
                    radius + 1.0,
                    Color32::from_black_alpha(120),
                );
                let fill = if contains_selected || is_hovered {
                    theme::ACCENT_INDIGO_HOVER
                } else {
                    theme::ACCENT_INDIGO
                };
                painter.circle_filled(cluster.center, radius, fill);
                painter.circle_stroke(
                    cluster.center,
                    radius,
                    Stroke::new(if contains_selected { 2.0 } else { 1.4 }, Color32::WHITE),
                );

                if count > 1 {
                    painter.text(
                        cluster.center,
                        Align2::CENTER_CENTER,
                        format!("{count}"),
                        FontId::proportional(10.5),
                        Color32::WHITE,
                    );
                } else {
                    painter.circle_filled(cluster.center, 2.4, Color32::WHITE);
                }

                if let Some(cp) = click_pos
                    && cp.distance(cluster.center) <= radius + 5.0
                {
                    if count == 1 || state.zoom >= max_zoom * 0.5 {
                        action.select_photo = Some(cluster.items[0].path.clone());
                    } else {
                        state.center_lat = cluster.avg_lat;
                        state.center_lon = cluster.avg_lon;
                        state.zoom = (state.zoom * 2.2).clamp(1.0, max_zoom);
                    }
                }
            }

            // Hover thumbnail tooltip for hovered pin / cluster
            if let Some(idx) = hovered_cluster {
                let cluster = &clusters[idx];
                let first = cluster.items[0];
                let tip_w = 172.0;
                let tip_h = 136.0;
                let mut tip_min = cluster.center + vec2(14.0, -tip_h * 0.5);
                tip_min.x = tip_min.x.clamp(
                    rect.left() + 8.0,
                    (rect.right() - tip_w - 8.0).max(rect.left() + 8.0),
                );
                tip_min.y = tip_min.y.clamp(
                    rect.top() + 8.0,
                    (rect.bottom() - tip_h - 8.0).max(rect.top() + 8.0),
                );
                let tip_rect = Rect::from_min_size(tip_min, vec2(tip_w, tip_h));

                painter.rect(
                    tip_rect,
                    CornerRadius::same(7),
                    Color32::from_rgba_unmultiplied(20, 20, 24, 240),
                    Stroke::new(1.0, theme::ACCENT_INDIGO),
                    StrokeKind::Inside,
                );
                let img_rect = Rect::from_min_max(
                    pos2(tip_rect.left() + 6.0, tip_rect.top() + 6.0),
                    pos2(tip_rect.right() - 6.0, tip_rect.bottom() - 36.0),
                );
                painter.rect_filled(img_rect, CornerRadius::same(4), theme::BG_SURFACE);
                if let Some(tex) = thumbs.get_or_request(&first.path, cache, &ctx) {
                    let fit = fit_rect_preserving_aspect(img_rect, tex.resolution_vec2());
                    painter.image(tex.id(), fit, UV_FULL, Color32::WHITE);
                } else {
                    painter.text(
                        img_rect.center(),
                        Align2::CENTER_CENTER,
                        tr("Preview..."),
                        FontId::proportional(10.0),
                        theme::TEXT_MUTED,
                    );
                }

                let title = if cluster.items.len() > 1 {
                    tr_format!("{0} (+{1} more)", first.file_name, cluster.items.len() - 1)
                } else {
                    first.file_name.clone()
                };
                painter.text(
                    pos2(tip_rect.left() + 8.0, tip_rect.bottom() - 24.0),
                    Align2::LEFT_CENTER,
                    truncate_label(&title, 22),
                    FontId::proportional(10.5),
                    Color32::WHITE,
                );
                painter.text(
                    pos2(tip_rect.left() + 8.0, tip_rect.bottom() - 10.0),
                    Align2::LEFT_CENTER,
                    format!("{:.4}, {:.4}", cluster.avg_lat, cluster.avg_lon),
                    FontId::monospace(9.5),
                    theme::TEXT_MUTED,
                );
            }

            // Top-right subtle HUD readout (clear of left latitude & bottom longitude graticule labels)
            let hud_w = 236.0;
            let hud_rect = Rect::from_min_size(
                pos2(
                    (rect.right() - hud_w - 10.0).max(rect.left() + 10.0),
                    rect.top() + 10.0,
                ),
                vec2(hud_w, 24.0),
            );
            painter.rect_filled(
                hud_rect,
                CornerRadius::same(5),
                Color32::from_black_alpha(165),
            );
            painter.text(
                hud_rect.left_center() + vec2(8.0, 0.0),
                Align2::LEFT_CENTER,
                tr_format!(
                    "Center: {0}, {1}  |  {2}x",
                    format_args!("{:.2}", state.center_lat),
                    format_args!("{:.2}", state.center_lon),
                    format_args!("{:.1}", state.zoom)
                ),
                FontId::monospace(10.0),
                theme::TEXT_MUTED,
            );

            if use_mercator {
                let attr_w = 172.0;
                let attr_rect = Rect::from_min_size(
                    pos2(
                        (rect.right() - attr_w - 8.0).max(rect.left() + 8.0),
                        (rect.bottom() - 24.0).max(rect.top() + 8.0),
                    ),
                    vec2(attr_w, 18.0),
                );
                painter.rect_filled(
                    attr_rect,
                    CornerRadius::same(4),
                    Color32::from_black_alpha(165),
                );
                painter.text(
                    attr_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("© OpenStreetMap contributors"),
                    FontId::proportional(9.5),
                    theme::TEXT_MUTED,
                );
            }
        });

    action
}
