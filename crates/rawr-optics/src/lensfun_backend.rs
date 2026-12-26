//! Pure-Rust Lensfun database engine: full camera/mount/lens catalog (~1,050+ cameras,
//! ~1,550+ lenses, ~50+ mounts), cross-sensor crop-factor scaling, 4D calibration
//! interpolation, fisheye-to-rectilinear projection conversion, and 2D GPU field baking.

use crate::field::{OpticsField, compute_auto_scale};
use crate::{CameraEntry, LensEntry, OpticsQuery};
use lensfun::calib::{
    CalibDistortion, CalibTca, CalibVignetting, DistortionModel, TcaModel, VignettingModel,
};
use lensfun::mod_coord::{dist_poly3, dist_poly5, dist_ptlens, geometry};
use lensfun::mod_subpix::{tca_linear, tca_poly3_forward};
use lensfun::{Camera, Database, Lens, LensType};
use rawr_core::OpticsSettings;
use std::collections::HashMap;
use std::path::Path;
use tracing::warn;

/// Resolved Lensfun camera + lens match ready for UI display and field baking.
#[derive(Debug, Clone)]
pub struct LensfunMatch<'a> {
    pub camera: Option<&'a Camera>,
    pub lens: &'a Lens,
    pub effective_crop: f32,
    pub camera_label: String,
    pub lens_label: String,
    pub is_fisheye: bool,
    pub has_distortion: bool,
    pub has_tca: bool,
    pub has_vignette: bool,
}

/// Wrapper around the pure-Rust `lensfun::Database` with deduplicated overlays
/// and cached sorted lists for UI camera/lens pickers.
#[derive(Debug)]
pub struct LensfunBackend {
    db: Database,
    camera_entries: Vec<CameraEntry>,
    lens_entries: Vec<LensEntry>,
}

impl Default for LensfunBackend {
    fn default() -> Self {
        Self::load_bundled()
    }
}

impl LensfunBackend {
    /// Loads the complete bundled official Lensfun XML database (zero filesystem I/O).
    pub fn load_bundled() -> Self {
        let db = Database::load_bundled().unwrap_or_else(|e| {
            warn!("Failed to load bundled Lensfun DB: {e}");
            Database::new()
        });
        Self::from_db(db)
    }

    /// Creates an empty Lensfun backend (useful for isolated unit tests).
    pub fn empty() -> Self {
        Self::from_db(Database::new())
    }

    fn from_db(mut db: Database) -> Self {
        deduplicate_database(&mut db);
        let (camera_entries, lens_entries) = build_catalog_entries(&db);
        Self {
            db,
            camera_entries,
            lens_entries,
        }
    }

    /// Overlays all `.xml` Lensfun files found in `dir` onto the database.
    /// Individual malformed files are logged and skipped rather than failing the whole load.
    pub fn load_xml_dir(&mut self, dir: &Path) -> usize {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut files: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("xml"))
            })
            .collect();
        files.sort();

        let before = self.db.lenses.len();
        let mut loaded_files = 0usize;
        for file in files {
            match self.db.load_file(&file) {
                Ok(()) => loaded_files += 1,
                Err(e) => warn!("Skipping Lensfun XML {:?}: {e}", file),
            }
        }
        if loaded_files > 0 {
            deduplicate_database(&mut self.db);
            let (cams, lenses) = build_catalog_entries(&self.db);
            self.camera_entries = cams;
            self.lens_entries = lenses;
        }
        self.db
            .lenses
            .len()
            .saturating_sub(before)
            .max(loaded_files)
    }

    /// Loads a single Lensfun `.xml` file from disk and merges it into the database.
    pub fn load_xml_file(&mut self, path: &Path) -> std::io::Result<usize> {
        let xml = std::fs::read_to_string(path)?;
        Ok(self.load_xml_str(&xml))
    }

    /// Parses Lensfun XML text and merges discovered mounts, cameras, and lenses.
    pub fn load_xml_str(&mut self, xml: &str) -> usize {
        let before = self.db.lenses.len();
        if let Err(e) = self.db.load_str(xml) {
            warn!("Lensfun XML parse warning: {e}");
            return 0;
        }
        deduplicate_database(&mut self.db);
        let (cams, lenses) = build_catalog_entries(&self.db);
        self.camera_entries = cams;
        self.lens_entries = lenses;
        self.db.lenses.len().saturating_sub(before)
    }

    pub fn camera_count(&self) -> usize {
        self.db.cameras.len()
    }

    pub fn lens_count(&self) -> usize {
        self.db.lenses.len()
    }

    pub fn mount_count(&self) -> usize {
        self.db.mounts.len()
    }

    pub fn camera_entries(&self) -> &[CameraEntry] {
        &self.camera_entries
    }

    pub fn lens_entries(&self) -> &[LensEntry] {
        &self.lens_entries
    }

    /// Matches a camera + lens combination against the full Lensfun database,
    /// handling mount compatibility, cross-sensor crop factors, APS-C crop mode,
    /// fixed-lens compacts, third-party mounts, unknown brand-new bodies, and manual overrides.
    pub fn match_combo<'a>(
        &'a self,
        query: &OpticsQuery<'_>,
        settings: &OpticsSettings,
    ) -> Option<LensfunMatch<'a>> {
        // 1. Resolve camera (manual override first, then EXIF fuzzy match with vendor aliases).
        let camera = if let Some(override_key) = settings.camera_override.as_deref() {
            self.find_camera_by_key(override_key)
        } else {
            self.match_camera(query)
        };

        // 2. Determine effective crop factor for this frame.
        let mut effective_crop = if settings.camera_override.is_some() {
            camera.map(|c| c.crop_factor).unwrap_or(1.0)
        } else if let Some(cam) = camera {
            // Detect in-camera crop mode (e.g., full-frame body shooting APS-C crop).
            if let Some(sensor_cf) = query.sensor_crop_factor
                && sensor_cf > cam.crop_factor * 1.15
                && sensor_cf <= 8.0
            {
                sensor_cf
            } else {
                cam.crop_factor
            }
        } else {
            query
                .sensor_crop_factor
                .filter(|&c| (0.4..=10.0).contains(&c))
                .unwrap_or(0.0)
        };

        // 3. Resolve lens (manual override -> camera+mount match -> compact fixed lens -> adapted fallback).
        let lens = if let Some(override_key) = settings.lens_override.as_deref() {
            self.find_lens_by_key(override_key)
        } else {
            self.match_lens(camera, effective_crop, query)
        }?;

        if effective_crop <= 0.1 {
            effective_crop = if lens.crop_factor > 0.1 {
                lens.crop_factor
            } else {
                1.0
            };
        }

        let camera_label = if let Some(cam) = camera {
            format_maker_model(&cam.maker, &cam.model)
        } else if let Some(m) = query.camera_model.or(query.raw_model) {
            format_maker_model(query.camera_make.unwrap_or(""), m)
        } else {
            format!("Generic ({effective_crop:.2}× crop)")
        };

        let lens_label = format_maker_model(&lens.maker, &lens.model);
        let is_fisheye = is_non_rectilinear(lens.lens_type);

        Some(LensfunMatch {
            camera,
            lens,
            effective_crop,
            camera_label,
            lens_label,
            is_fisheye,
            has_distortion: !lens.calib_distortion.is_empty() || is_fisheye,
            has_tca: !lens.calib_tca.is_empty(),
            has_vignette: !lens.calib_vignetting.is_empty(),
        })
    }

    fn find_camera_by_key(&self, key: &str) -> Option<&Camera> {
        let (maker, model) = key.split_once('|')?;
        self.db
            .cameras
            .iter()
            .find(|c| c.maker == maker && c.model == model)
    }

    fn find_lens_by_key(&self, key: &str) -> Option<&Lens> {
        let (maker, model) = key.split_once('|')?;
        self.db
            .lenses
            .iter()
            .find(|l| l.maker == maker && l.model == model)
    }

    fn match_camera(&self, query: &OpticsQuery<'_>) -> Option<&Camera> {
        let mut attempts: Vec<(Option<String>, String)> = Vec::new();

        let push_pair = |attempts: &mut Vec<(Option<String>, String)>,
                         make: Option<&str>,
                         model: Option<&str>| {
            let Some(md) = model.map(str::trim).filter(|s| !s.is_empty()) else {
                return;
            };
            let mk = make.map(str::trim).filter(|s| !s.is_empty());
            attempts.push((mk.map(str::to_owned), md.to_owned()));
            // Also try vendor alias normalizations (e.g. OM Digital Solutions -> Olympus / OM System)
            if let Some(m) = mk {
                for alias in vendor_make_aliases(m) {
                    attempts.push((Some((*alias).to_owned()), md.to_owned()));
                }
                // Strip leading make word from model if duplicated (e.g. "Canon EOS R5" -> "EOS R5")
                if let Some(stripped) = strip_leading_brand(m, md) {
                    attempts.push((mk.map(str::to_owned), stripped.clone()));
                    for alias in vendor_make_aliases(m) {
                        attempts.push((Some((*alias).to_owned()), stripped.clone()));
                    }
                }
            }
            // Fallback: model-only match
            attempts.push((None, md.to_owned()));
        };

        push_pair(&mut attempts, query.raw_make, query.raw_model);
        push_pair(&mut attempts, query.camera_make, query.camera_model);

        for (mk, md) in &attempts {
            let hits = self.db.find_cameras(mk.as_deref(), md);
            if let Some(&best) = hits.first() {
                return Some(best);
            }
        }
        None
    }

    fn match_lens(
        &self,
        camera: Option<&Camera>,
        effective_crop: f32,
        query: &OpticsQuery<'_>,
    ) -> Option<&Lens> {
        let candidates = build_lens_query_candidates(query);

        // 1. Primary pass: camera-constrained Lensfun search (respects mount <compat> & crop bucket).
        if let Some(cam) = camera {
            for cand in &candidates {
                let hits = self.db.find_lenses(Some(cam), cand);
                if let Some(best) = pick_best_lens_hit(&hits, effective_crop, query) {
                    return Some(best);
                }
            }

            // 2. Fixed-lens / compact camera fallback: if camera uses a dedicated fixed mount
            // and EXIF lens string was missing or generic, match the fixed lens directly.
            if let Some(fixed) = self.find_fixed_lens_for_camera(cam, query) {
                return Some(fixed);
            }
        }

        // 3. Cross-mount / adapted / unknown-body pass: search all mounts and filter by crop compatibility.
        for cand in &candidates {
            let hits = self.db.find_lenses(None, cand);
            if let Some(best) = pick_best_lens_hit(&hits, effective_crop, query) {
                return Some(best);
            }
        }

        // 4. Final relaxed normalized substring fallback (covers minor EXIF naming quirks).
        for cand in &candidates {
            if let Some(best) = self.fallback_normalized_lens_match(cand, camera, effective_crop) {
                return Some(best);
            }
        }

        None
    }

    fn find_fixed_lens_for_camera(&self, cam: &Camera, query: &OpticsQuery<'_>) -> Option<&Lens> {
        let mount_lower = cam.mount.to_ascii_lowercase();
        let is_fixed_mount = mount_lower.contains("compact")
            || mount_lower.contains("fixed")
            || mount_lower == cam.model.to_ascii_lowercase()
            || !self
                .db
                .mounts
                .iter()
                .any(|m| m.name == cam.mount && !m.compat.is_empty());

        if !is_fixed_mount {
            return None;
        }

        let matching: Vec<&Lens> = self
            .db
            .lenses
            .iter()
            .filter(|l| l.mounts.iter().any(|m| m == &cam.mount))
            .collect();

        if matching.len() == 1 {
            return Some(matching[0]);
        }

        // If multiple lenses share a generic "compact" mount, match against camera model string.
        let cam_needle = normalize_alnum(&cam.model);
        matching
            .into_iter()
            .filter(|l| {
                let ln = normalize_alnum(&l.model);
                ln.contains(&cam_needle)
                    || query
                        .focal_mm
                        .is_some_and(|f| f >= l.focal_min * 0.95 && f <= l.focal_max * 1.05)
            })
            .max_by_key(|l| calibration_richness(l))
    }

    fn fallback_normalized_lens_match(
        &self,
        candidate: &str,
        camera: Option<&Camera>,
        effective_crop: f32,
    ) -> Option<&Lens> {
        let needle = normalize_alnum(candidate);
        if needle.len() < 4 {
            return None;
        }
        let compat_mounts: Vec<&str> = match camera {
            Some(cam) => {
                let mut v = vec![cam.mount.as_str()];
                if let Some(m) = self.db.mounts.iter().find(|m| m.name == cam.mount) {
                    v.extend(m.compat.iter().map(String::as_str));
                }
                v
            }
            None => Vec::new(),
        };

        self.db
            .lenses
            .iter()
            .filter_map(|l| {
                if effective_crop > 0.1 && l.crop_factor > effective_crop * 1.08 {
                    return None;
                }
                let model_n = normalize_alnum(&l.model);
                let full_n = normalize_alnum(&format!("{} {}", l.maker, l.model));
                let text_score = if model_n == needle || full_n == needle {
                    1000usize
                } else if needle.len() >= 8
                    && (needle.contains(&model_n) || model_n.contains(&needle))
                {
                    model_n.len().min(needle.len()) * 4
                } else {
                    return None;
                };
                let mount_bonus = if !compat_mounts.is_empty()
                    && l.mounts
                        .iter()
                        .any(|lm| compat_mounts.iter().any(|cm| cm == lm))
                {
                    200
                } else {
                    0
                };
                Some((text_score + mount_bonus + calibration_richness(l), l))
            })
            .max_by_key(|(score, _)| *score)
            .map(|(_, l)| l)
    }
}

/// Bakes a matched Lensfun profile into a unified `128 × 128` GPU [`OpticsField`].
///
/// Uses upstream Lensfun's exact coordinate normalization (`norm_scale` with `effective_crop`,
/// `rescale_*` with `lens.crop_factor` & `lens.aspect_ratio`), chains
/// `AutoScale -> Optional Defish -> Distortion -> TCA -> Vignetting(at distorted sensor coords)`,
/// and handles both landscape and portrait images identically.
pub fn bake_lensfun_field(
    matched: &LensfunMatch<'_>,
    focal_mm: Option<f32>,
    aperture: Option<f32>,
    distance_m: Option<f32>,
    width: u32,
    height: u32,
    settings: &OpticsSettings,
) -> OpticsField {
    if width < 2 || height < 2 {
        return OpticsField::identity();
    }

    let lens = matched.lens;
    let default_focal = if lens.focal_min > 0.1 {
        lens.focal_min
    } else {
        50.0
    };
    let focal = focal_mm
        .filter(|f| f.is_finite() && *f > 0.1)
        .unwrap_or(default_focal);
    let default_ap = if lens.aperture_min > 0.5 {
        lens.aperture_min
    } else {
        4.0
    };
    let ap = aperture
        .filter(|a| a.is_finite() && *a > 0.5)
        .unwrap_or(default_ap);
    let dist = distance_m
        .filter(|d| d.is_finite() && *d > 0.05 && *d < 10_000.0)
        .unwrap_or(10.0);

    let interp_dist = lens.interpolate_distortion(focal);
    let real_focal = interp_dist
        .and_then(|d| d.real_focal)
        .filter(|f| f.is_finite() && *f > 0.1)
        .unwrap_or(focal) as f64;

    let lens_crop = if lens.crop_factor > 0.1 {
        lens.crop_factor
    } else {
        1.0
    };
    let lens_aspect = if lens.aspect_ratio > 0.1 {
        lens.aspect_ratio
    } else {
        1.5
    };
    let effective_crop = matched.effective_crop.max(0.25) as f64;

    let dist_model = if settings.correct_distortion {
        interp_dist
            .map(|lcd| rescale_distortion(&lcd, lens_aspect, lens_crop, real_focal))
            .filter(|m| !matches!(m, DistortionModel::None))
    } else {
        None
    };

    let tca_model = if settings.correct_tca {
        lens.interpolate_tca(focal)
            .map(|lctca| rescale_tca(&lctca, lens_aspect, lens_crop, real_focal))
            .filter(|m| !matches!(m, TcaModel::None))
    } else {
        None
    };

    let vig_model = if settings.correct_vignette {
        lens.interpolate_vignetting(focal, ap, dist)
            .map(|lcv| rescale_vignetting(&lcv, lens_crop, real_focal))
            .filter(|m| !matches!(m, VignettingModel::None))
    } else {
        None
    };

    let do_defish = settings.defish_projection && is_non_rectilinear(lens.lens_type);

    if dist_model.is_none() && tca_model.is_none() && vig_model.is_none() && !do_defish {
        return OpticsField::identity();
    }

    // Upstream Lensfun pixel <-> normalized coordinate mapping (libs/lensfun/modifier.cpp:61-88).
    let w_m1 = (width - 1) as f64;
    let h_m1 = (height - 1) as f64;
    let diag_35 = 36.0_f64.hypot(24.0);
    let norm_scale = diag_35 / effective_crop / (width as f64).hypot(height as f64) / real_focal;
    let norm_unscale = 1.0 / norm_scale;

    let min_dim = w_m1.min(h_m1);
    let center_x = (w_m1 * 0.5 + min_dim * 0.5 * lens.center_x as f64) * norm_scale;
    let center_y = (h_m1 * 0.5 + min_dim * 0.5 * lens.center_y as f64) * norm_scale;

    let uv_to_norm = |u: f64, v: f64| -> (f32, f32) {
        let px = u * w_m1;
        let py = v * h_m1;
        (
            (px * norm_scale - center_x) as f32,
            (py * norm_scale - center_y) as f32,
        )
    };

    let norm_to_uv = |nx: f32, ny: f32| -> [f64; 2] {
        let px = (nx as f64 + center_x) * norm_unscale;
        let py = (ny as f64 + center_y) * norm_unscale;
        [px / w_m1, py / h_m1]
    };

    let eval_green_norm = |u: f64, v: f64| -> (f32, f32) {
        let (mut nx, mut ny) = uv_to_norm(u, v);
        if do_defish {
            (nx, ny) = apply_defish_pull(lens.lens_type, nx, ny);
        }
        if let Some(dm) = dist_model {
            (nx, ny) = apply_distortion_pull(dm, nx, ny);
        }
        (nx, ny)
    };

    let auto_scale = if settings.auto_scale && (dist_model.is_some() || do_defish) {
        compute_auto_scale(|u, v| {
            let (gx, gy) = eval_green_norm(u, v);
            norm_to_uv(gx, gy)
        })
    } else {
        1.0
    };
    let inv_scale = 1.0 / auto_scale;

    OpticsField::bake(|u, v| {
        let su = 0.5 + (u - 0.5) * inv_scale;
        let sv = 0.5 + (v - 0.5) * inv_scale;

        let (gx, gy) = eval_green_norm(su, sv);
        let g_uv = norm_to_uv(gx, gy);

        // TCA runs after geometric distortion (in distorted sensor coordinates, matching
        // upstream `lfModifier::ApplySubpixelGeometryDistortion`).
        let (r_uv, b_uv) = match tca_model {
            Some(TcaModel::Linear { kr, kb }) => {
                let (rx, ry, bx, by) = tca_linear(gx, gy, kr, kb);
                (norm_to_uv(rx, ry), norm_to_uv(bx, by))
            }
            Some(TcaModel::Poly3 { red, blue }) => {
                let (rx, ry, bx, by) = tca_poly3_forward(gx, gy, red, blue);
                (norm_to_uv(rx, ry), norm_to_uv(bx, by))
            }
            _ => (g_uv, g_uv),
        };

        // Vignetting is evaluated at the distorted sensor coordinate (where physical light fell).
        let vig_gain = match vig_model {
            Some(VignettingModel::Pa { k1, k2, k3 }) => {
                let r2 = (gx as f64) * (gx as f64) + (gy as f64) * (gy as f64);
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                let atten = 1.0 + k1 as f64 * r2 + k2 as f64 * r4 + k3 as f64 * r6;
                if atten > 0.15 { 1.0 / atten } else { 4.0 }
            }
            _ => 1.0,
        };

        (r_uv, g_uv, b_uv, vig_gain)
    })
}

fn apply_distortion_pull(model: DistortionModel, x: f32, y: f32) -> (f32, f32) {
    match model {
        DistortionModel::None => (x, y),
        DistortionModel::Poly3 { k1 } => dist_poly3(x, y, k1),
        DistortionModel::Poly5 { k1, k2 } => dist_poly5(x, y, k1, k2),
        DistortionModel::Ptlens { a, b, c } => dist_ptlens(x, y, a, b, c),
    }
}

/// Pull-mapping projection conversion: given a desired **rectilinear** normalized
/// coordinate `(x, y)`, returns the corresponding coordinate in the source lens projection.
fn apply_defish_pull(lens_type: LensType, x: f32, y: f32) -> (f32, f32) {
    match lens_type {
        LensType::FisheyeEquidistant => geometry::rect_fisheye(x, y),
        LensType::FisheyeOrthographic => {
            let (lon, lat) = geometry::rect_erect(x, y);
            geometry::erect_orthographic(lon, lat)
        }
        LensType::FisheyeStereographic => {
            let (lon, lat) = geometry::rect_erect(x, y);
            geometry::erect_stereographic(lon, lat)
        }
        LensType::FisheyeEquisolid => {
            let (lon, lat) = geometry::rect_erect(x, y);
            geometry::erect_equisolid(lon, lat)
        }
        LensType::FisheyeThoby => {
            let (lon, lat) = geometry::rect_erect(x, y);
            geometry::erect_thoby(lon, lat)
        }
        LensType::Panoramic => geometry::rect_panoramic(x, y),
        LensType::Equirectangular => geometry::rect_erect(x, y),
        LensType::Rectilinear | LensType::Unknown => (x, y),
    }
}

fn is_non_rectilinear(t: LensType) -> bool {
    !matches!(t, LensType::Rectilinear | LensType::Unknown)
}

/// Exact upstream Lensfun `rescale_polynomial_coefficients` for distortion.
fn rescale_distortion(
    lcd: &CalibDistortion,
    aspect_ratio: f32,
    crop: f32,
    real_focal: f64,
) -> DistortionModel {
    let hugin_scale_in_mm =
        36.0_f64.hypot(24.0) / crop as f64 / (aspect_ratio as f64).hypot(1.0) / 2.0;
    let hs = real_focal / hugin_scale_in_mm;
    match lcd.model {
        DistortionModel::None => DistortionModel::None,
        DistortionModel::Poly3 { k1 } => {
            let d = 1.0 - k1 as f64;
            if d.abs() < 1e-6 {
                return DistortionModel::None;
            }
            DistortionModel::Poly3 {
                k1: (k1 as f64 * hs.powi(2) / d.powi(3)) as f32,
            }
        }
        DistortionModel::Poly5 { k1, k2 } => DistortionModel::Poly5 {
            k1: (k1 as f64 * hs.powi(2)) as f32,
            k2: (k2 as f64 * hs.powi(4)) as f32,
        },
        DistortionModel::Ptlens { a, b, c } => {
            let d = 1.0 - a as f64 - b as f64 - c as f64;
            if d.abs() < 1e-6 {
                return DistortionModel::None;
            }
            DistortionModel::Ptlens {
                a: (a as f64 * hs.powi(3) / d.powi(4)) as f32,
                b: (b as f64 * hs.powi(2) / d.powi(3)) as f32,
                c: (c as f64 * hs / d.powi(2)) as f32,
            }
        }
    }
}

/// Exact upstream Lensfun `rescale_polynomial_coefficients` for TCA (forward/pull direction).
fn rescale_tca(lctca: &CalibTca, aspect_ratio: f32, crop: f32, real_focal: f64) -> TcaModel {
    let hugin_scale_in_mm =
        36.0_f64.hypot(24.0) / crop as f64 / (aspect_ratio as f64).hypot(1.0) / 2.0;
    let hs = real_focal / hugin_scale_in_mm;
    match lctca.model {
        TcaModel::None => TcaModel::None,
        TcaModel::Linear { kr, kb } => TcaModel::Linear { kr, kb },
        TcaModel::Poly3 { red, blue } => TcaModel::Poly3 {
            red: [
                red[0],
                (red[1] as f64 * hs) as f32,
                (red[2] as f64 * hs.powi(2)) as f32,
            ],
            blue: [
                blue[0],
                (blue[1] as f64 * hs) as f32,
                (blue[2] as f64 * hs.powi(2)) as f32,
            ],
        },
    }
}

/// Exact upstream Lensfun `rescale_polynomial_coefficients` for `pa` vignetting.
fn rescale_vignetting(lcv: &CalibVignetting, crop: f32, real_focal: f64) -> VignettingModel {
    let hugin_scale_in_mm = 36.0_f64.hypot(24.0) / crop as f64 / 2.0;
    let hs = real_focal / hugin_scale_in_mm;
    match lcv.model {
        VignettingModel::None => VignettingModel::None,
        VignettingModel::Pa { k1, k2, k3 } => VignettingModel::Pa {
            k1: (k1 as f64 * hs.powi(2)) as f32,
            k2: (k2 as f64 * hs.powi(4)) as f32,
            k3: (k3 as f64 * hs.powi(6)) as f32,
        },
    }
}

fn build_lens_query_candidates(query: &OpticsQuery<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |s: String| {
        let trimmed = s.trim().to_owned();
        if !trimmed.is_empty()
            && !out
                .iter()
                .any(|x: &String| x.eq_ignore_ascii_case(&trimmed))
        {
            out.push(trimmed);
        }
    };

    if let Some(lm) = query.lens_model.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(lm.to_owned());
        if let Some(mk) = query.lens_make.map(str::trim).filter(|s| !s.is_empty()) {
            if !lm
                .to_ascii_lowercase()
                .starts_with(&mk.to_ascii_lowercase())
            {
                push_unique(format!("{mk} {lm}"));
            } else if let Some(stripped) = strip_leading_brand(mk, lm) {
                push_unique(stripped);
            }
        }
        // Normalize "F2.8" -> "f/2.8" and "RF24-70mm" -> "RF 24-70mm"
        let norm_f = normalize_lens_syntax(lm);
        push_unique(norm_f);
    }

    out
}

fn normalize_lens_syntax(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if (c == 'F' || c == 'f')
            && i + 1 < chars.len()
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || chars[i - 1].is_whitespace())
        {
            out.push_str("f/");
        } else {
            out.push(c);
        }
    }
    out
}

fn pick_best_lens_hit<'a>(
    hits: &[&'a Lens],
    effective_crop: f32,
    query: &OpticsQuery<'_>,
) -> Option<&'a Lens> {
    if hits.is_empty() {
        return None;
    }
    // `hits` is already sorted by Lensfun match score descending. Rerank near-ties
    // using lens_spec focal/aperture range, mount match, crop compatibility, and calibration richness.
    let top_n = hits.len().min(8);
    hits[..top_n]
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            effective_crop <= 0.1 || l.crop_factor <= 0.1 || l.crop_factor <= effective_crop * 1.08
        })
        .max_by_key(|(rank, l)| {
            let mut bonus: i32 = (16 - (*rank as i32) * 2).max(0);
            if let Some(mount) = query.lens_mount {
                let mn = normalize_alnum(mount);
                if l.mounts
                    .iter()
                    .any(|m| normalize_alnum(m) == mn || normalize_alnum(m).contains(&mn))
                {
                    bonus += 10;
                }
            }
            if let Some([fmin, fmax, apmin, _]) = query.lens_spec {
                if fmin > 0.0 && l.focal_min > 0.0 && (l.focal_min - fmin).abs() / fmin < 0.04 {
                    bonus += 6;
                }
                if fmax > 0.0 && l.focal_max > 0.0 && (l.focal_max - fmax).abs() / fmax < 0.04 {
                    bonus += 6;
                }
                if apmin > 0.0
                    && l.aperture_min > 0.0
                    && (l.aperture_min - apmin).abs() / apmin < 0.08
                {
                    bonus += 4;
                }
            }
            bonus + calibration_richness(l) as i32
        })
        .map(|(_, &l)| l)
}

fn calibration_richness(l: &Lens) -> usize {
    usize::from(!l.calib_distortion.is_empty()) * 2
        + usize::from(!l.calib_tca.is_empty())
        + usize::from(!l.calib_vignetting.is_empty())
}

fn vendor_make_aliases(make: &str) -> &'static [&'static str] {
    let lower = make.to_ascii_lowercase();
    if lower.contains("om digital") || lower.contains("om system") {
        &["OM System", "Olympus"]
    } else if lower.contains("olympus") {
        &["Olympus", "OM System"]
    } else if lower.contains("nikon") {
        &["Nikon"]
    } else if lower.contains("canon") {
        &["Canon"]
    } else if lower.contains("sony") {
        &["Sony"]
    } else if lower.contains("fuji") {
        &["Fujifilm"]
    } else if lower.contains("panasonic") || lower.contains("lumix") {
        &["Panasonic"]
    } else if lower.contains("ricoh") || lower.contains("pentax") {
        &["Pentax", "Ricoh"]
    } else if lower.contains("leica") {
        &["Leica"]
    } else if lower.contains("hasselblad") {
        &["Hasselblad"]
    } else if lower.contains("sigma") {
        &["Sigma"]
    } else {
        &[]
    }
}

fn strip_leading_brand(make: &str, model: &str) -> Option<String> {
    let first = make.split_whitespace().next()?;
    let lower_m = model.to_ascii_lowercase();
    let lower_f = first.to_ascii_lowercase();
    if lower_f.len() >= 2 && lower_m.starts_with(&lower_f) {
        let rest = model[first.len()..].trim_start_matches([' ', '-', '_']);
        if !rest.is_empty() {
            return Some(rest.to_owned());
        }
    }
    None
}

fn format_maker_model(maker: &str, model: &str) -> String {
    let mk = maker.trim();
    let md = model.trim();
    if mk.is_empty() {
        return md.to_owned();
    }
    if md.is_empty() {
        return mk.to_owned();
    }
    let first = mk.split_whitespace().next().unwrap_or(mk);
    if md
        .to_ascii_lowercase()
        .starts_with(&first.to_ascii_lowercase())
    {
        md.to_owned()
    } else {
        format!("{mk} {md}")
    }
}

fn normalize_alnum(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Deduplicates mounts, cameras, and lenses keeping the *latest* entry (so user updates
/// overlaid after bundled XMLs override bundled definitions cleanly).
fn deduplicate_database(db: &mut Database) {
    let mut mount_map: HashMap<String, usize> = HashMap::new();
    let mut mounts = Vec::with_capacity(db.mounts.len());
    for m in std::mem::take(&mut db.mounts) {
        let key = m.name.to_ascii_lowercase();
        if let Some(&idx) = mount_map.get(&key) {
            mounts[idx] = m;
        } else {
            mount_map.insert(key, mounts.len());
            mounts.push(m);
        }
    }
    db.mounts = mounts;

    let mut cam_map: HashMap<(String, String, String), usize> = HashMap::new();
    let mut cameras = Vec::with_capacity(db.cameras.len());
    for c in std::mem::take(&mut db.cameras) {
        let key = (
            c.maker.to_ascii_lowercase(),
            c.model.to_ascii_lowercase(),
            c.variant.clone().unwrap_or_default().to_ascii_lowercase(),
        );
        if let Some(&idx) = cam_map.get(&key) {
            cameras[idx] = c;
        } else {
            cam_map.insert(key, cameras.len());
            cameras.push(c);
        }
    }
    db.cameras = cameras;

    let mut lens_map: HashMap<(String, String), usize> = HashMap::new();
    let mut lenses = Vec::with_capacity(db.lenses.len());
    for l in std::mem::take(&mut db.lenses) {
        let key = (l.maker.to_ascii_lowercase(), l.model.to_ascii_lowercase());
        if let Some(&idx) = lens_map.get(&key) {
            // Keep whichever has newer overlay or richer calibration if identical key repeats.
            if calibration_richness(&l) >= calibration_richness(&lenses[idx]) {
                lenses[idx] = l;
            }
        } else {
            lens_map.insert(key, lenses.len());
            lenses.push(l);
        }
    }
    db.lenses = lenses;
}

fn build_catalog_entries(db: &Database) -> (Vec<CameraEntry>, Vec<LensEntry>) {
    let mut cameras: Vec<CameraEntry> = db
        .cameras
        .iter()
        .filter(|c| !c.model.is_empty())
        .map(|c| CameraEntry {
            key: format!("{}|{}", c.maker, c.model),
            display_name: format_maker_model(&c.maker, &c.model),
            maker: c.maker.clone(),
            model: c.model.clone(),
            mount: c.mount.clone(),
            crop_factor: c.crop_factor,
        })
        .collect();
    cameras.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
    });
    cameras.dedup_by(|a, b| a.key == b.key);

    let mut lenses: Vec<LensEntry> = db
        .lenses
        .iter()
        .filter(|l| !l.model.is_empty())
        .map(|l| LensEntry {
            key: format!("{}|{}", l.maker, l.model),
            display_name: format_maker_model(&l.maker, &l.model),
            maker: l.maker.clone(),
            model: l.model.clone(),
            mounts: l.mounts.clone(),
            crop_factor: l.crop_factor,
            focal_min: l.focal_min,
            focal_max: l.focal_max,
            is_fisheye: is_non_rectilinear(l.lens_type),
        })
        .collect();
    lenses.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
    });
    lenses.dedup_by(|a, b| a.key == b.key);

    (cameras, lenses)
}
