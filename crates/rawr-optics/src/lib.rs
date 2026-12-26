//! Pure-Rust multi-source optical lens correction engine and perspective/Upright
//! homography solver for `rawr`.
//!
//! Combines four layers to cover virtually all camera × lens combinations:
//! 1. **Full Lensfun v2 Database** (~1,050+ cameras, ~1,550+ lenses, ~50+ mounts with
//!    adapter `<compat>`, cross-sensor crop-factor scaling, 4D calibration interpolation,
//!    `PTLens`/`Poly3`/`Poly5` distortion, `Linear`/`Poly3` TCA, `PA` vignetting, and
//!    fisheye-to-rectilinear projections — powered by pure-Rust `lensfun`).
//! 2. **Embedded RAW Manufacturer Metadata** (DNG `OpcodeList2/3`: `WarpRectilinear`,
//!    `WarpRectilinear2`, `WarpFisheye`, `FixVignetteRadial`, `GainMap`; Sony `.ARW`
//!    16-knot tables; Fujifilm `.RAF` knots; Panasonic `.RW2` `0x0119`; Olympus `.ORF`).
//! 3. **User-Supplied Adobe `.lcp` Profiles** (`PerspectiveModel`, radial & tangential
//!    distortion, per-channel chromatic models, `VignetteModel`, crop scaling).
//! 4. **Manual Camera/Lens Overrides & Analytical Sliders** (supports vintage/unchipped
//!    lenses, unknown newly released camera bodies via EXIF crop inference, and live
//!    real-time slider scrubbing).
//!
//! All profile sources bake into a single `128 × 128` 2D GPU [`OpticsField`] so
//! `shaders/optics_denoise.wgsl` executes every optical model with one branchless path.

pub mod embedded;
pub mod field;
pub mod lcp;
pub mod lensfun_backend;
pub mod updater;
pub mod upright;

pub use field::{OPTICS_FIELD_H, OPTICS_FIELD_W, OpticsField};
pub use lcp::LcpProfile;
pub use updater::{
    LENSFUN_UPSTREAM_TAR_GZ_URL, LensfunUpdateSummary, discover_system_lensfun_dirs,
    download_lensfun_database, extract_lensfun_xmls_from_tar_gz,
};
pub use upright::{UprightLine, UprightSolution, detect_auto_upright, solve_guided_upright};

use embedded::bake_embedded_field;
use lensfun_backend::{LensfunBackend, bake_lensfun_field};
use rawr_core::{
    EmbeddedOpticsData, GeometrySettings, LensProfileSource, OpticsSettings, PhotoMetadata,
};
use std::path::{Path, PathBuf};
use tracing::warn;

/// Catalog summary entry for a camera body in the UI picker.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraEntry {
    /// Canonical override key `"Maker|Model"`.
    pub key: String,
    pub display_name: String,
    pub maker: String,
    pub model: String,
    pub mount: String,
    pub crop_factor: f32,
}

/// Catalog summary entry for a lens in the UI picker.
#[derive(Debug, Clone, PartialEq)]
pub struct LensEntry {
    /// Canonical override key `"Maker|Model"`.
    pub key: String,
    pub display_name: String,
    pub maker: String,
    pub model: String,
    pub mounts: Vec<String>,
    pub crop_factor: f32,
    pub focal_min: f32,
    pub focal_max: f32,
    pub is_fisheye: bool,
}

/// Which backend actually produced the active optical correction for a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProfileSourceUsed {
    #[default]
    None,
    Lensfun,
    EmbeddedRaw,
    AdobeLcp,
}

impl ProfileSourceUsed {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "No Profile",
            Self::Lensfun => "Lensfun DB",
            Self::EmbeddedRaw => "Embedded RAW",
            Self::AdobeLcp => "Adobe .lcp",
        }
    }
}

/// Metadata query passed when resolving lens corrections for a photo.
#[derive(Debug, Clone, Default)]
pub struct OpticsQuery<'a> {
    pub camera_make: Option<&'a str>,
    pub camera_model: Option<&'a str>,
    pub raw_make: Option<&'a str>,
    pub raw_model: Option<&'a str>,
    pub lens_make: Option<&'a str>,
    pub lens_model: Option<&'a str>,
    pub lens_mount: Option<&'a str>,
    pub lens_spec: Option<[f32; 4]>,
    pub focal_mm: Option<f32>,
    pub aperture: Option<f32>,
    pub distance_m: Option<f32>,
    pub sensor_crop_factor: Option<f32>,
    pub is_raw: bool,
    pub embedded: Option<&'a EmbeddedOpticsData>,
}

impl<'a> OpticsQuery<'a> {
    /// Builds a full [`OpticsQuery`] directly from [`PhotoMetadata`].
    pub fn from_metadata(meta: &'a PhotoMetadata) -> Self {
        Self {
            camera_make: (!meta.make.is_empty()).then_some(meta.make.as_str()),
            camera_model: (!meta.model.is_empty()).then_some(meta.model.as_str()),
            raw_make: meta.raw_make.as_deref(),
            raw_model: meta.raw_model.as_deref(),
            lens_make: meta.lens_make.as_deref(),
            lens_model: meta.lens.as_deref(),
            lens_mount: meta.lens_mount.as_deref(),
            lens_spec: meta.lens_spec,
            focal_mm: meta.focal_length_mm,
            aperture: meta.aperture,
            distance_m: meta.subject_distance_m,
            sensor_crop_factor: meta.sensor_crop_factor.or_else(|| {
                match (meta.focal_length_35mm, meta.focal_length_mm) {
                    (Some(f35), Some(f)) if f > 0.5 && f35 > 0.5 => {
                        let cf = f35 / f;
                        (0.4..=10.0).contains(&cf).then_some(cf)
                    }
                    _ => None,
                }
            }),
            is_raw: meta.is_raw,
            embedded: meta.embedded_optics.as_ref().filter(|e| !e.is_empty()),
        }
    }
}

/// Human-readable summary of how lens correction matched for a given photo (used by UI).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OpticsMatchInfo {
    pub matched: bool,
    pub source: ProfileSourceUsed,
    pub camera_label: String,
    pub lens_label: String,
    pub effective_crop: f32,
    pub is_fisheye: bool,
    pub has_distortion: bool,
    pub has_tca: bool,
    pub has_vignette: bool,
    /// `true` if the image is a pre-processed JPEG/PNG/WebP where automatic profile
    /// correction was skipped unless explicitly overridden (prevents double-correction).
    pub skipped_non_raw_auto: bool,
}

/// Manual analytical optical overrides layered in WGSL on top of the baked profile field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedOptics {
    /// Manual radial distortion `[a, b, c, d]` where `r_src = r * (a*r^3 + b*r^2 + c*r + d)`.
    pub distortion_abcd: [f32; 4],
    /// Manual radial vignetting `[k1, k2, k3, 0.0]`, dividing brightness by `1 + k1*r^2 + ...`.
    pub vignette_k123: [f32; 4],
    /// Manual TCA & axial defringe `[red_scale, blue_scale, defringe_purple, defringe_green]`.
    pub tca_defringe: [f32; 4],
    pub matched_profile: bool,
}

impl Default for ResolvedOptics {
    fn default() -> Self {
        Self {
            distortion_abcd: [0.0, 0.0, 0.0, 1.0],
            vignette_k123: [0.0; 4],
            tca_defringe: [1.0, 1.0, 0.0, 0.0],
            matched_profile: false,
        }
    }
}

/// Complete resolved optical state ready for GPU upload and UI diagnostics.
#[derive(Debug, Clone)]
pub struct OpticsResolution {
    pub info: OpticsMatchInfo,
    pub field: OpticsField,
    pub manual: ResolvedOptics,
}

/// Pure-Rust multi-source lens database (bundled Lensfun + user/system XML overlays + user `.lcp`).
#[derive(Debug)]
pub struct LensDatabase {
    lensfun: LensfunBackend,
    lcp_profiles: Vec<LcpProfile>,
    revision: u64,
}

impl Default for LensDatabase {
    fn default() -> Self {
        Self::with_builtin_profiles()
    }
}

impl LensDatabase {
    /// Loads the complete bundled official Lensfun database (~1,050+ cameras, ~1,550+ lenses).
    pub fn with_builtin_profiles() -> Self {
        Self {
            lensfun: LensfunBackend::load_bundled(),
            lcp_profiles: Vec::new(),
            revision: 1,
        }
    }

    /// Loads bundled Lensfun profiles, then overlays system Lensfun dirs and user
    /// profiles from `profiles_dir/lensfun/` (`.xml`) and `profiles_dir/lcp/` (`.lcp`).
    pub fn load_with_user_dirs(profiles_dir: Option<&Path>) -> Self {
        let mut db = Self::with_builtin_profiles();
        for sys_dir in discover_system_lensfun_dirs() {
            db.load_lensfun_dir(&sys_dir);
        }
        if let Some(root) = profiles_dir {
            let lf_dir = root.join("lensfun");
            if lf_dir.is_dir() {
                db.load_lensfun_dir(&lf_dir);
            }
            let lcp_dir = root.join("lcp");
            if lcp_dir.is_dir() {
                db.load_lcp_dir(&lcp_dir);
            }
        }
        db
    }

    /// Monotonic counter incremented whenever profiles are loaded/updated (for GPU cache invalidation).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Parses standard open-source Lensfun XML files (`.xml`) from disk.
    pub fn load_lensfun_xml_file(&mut self, path: &Path) -> std::io::Result<usize> {
        let added = self.lensfun.load_xml_file(path)?;
        self.revision = self.revision.wrapping_add(1);
        Ok(added)
    }

    /// Loads all Lensfun `.xml` files in `dir` as overlays.
    pub fn load_lensfun_dir(&mut self, dir: &Path) -> usize {
        let added = self.lensfun.load_xml_dir(dir);
        if added > 0 {
            self.revision = self.revision.wrapping_add(1);
        }
        added
    }

    /// Parses Lensfun XML text and merges discovered entries.
    pub fn load_lensfun_xml(&mut self, xml: &str) -> usize {
        let added = self.lensfun.load_xml_str(xml);
        if added > 0 {
            self.revision = self.revision.wrapping_add(1);
        }
        added
    }

    /// Loads a user-supplied Adobe `.lcp` Lens Correction Profile file.
    pub fn load_lcp_file(&mut self, path: &Path) -> Result<String, String> {
        let prof = LcpProfile::load_file(path)?;
        let label = prof.lens_name.clone();
        self.lcp_profiles
            .retain(|p| p.source_path.as_deref() != Some(path));
        self.lcp_profiles.push(prof);
        self.revision = self.revision.wrapping_add(1);
        Ok(label)
    }

    /// Loads all `.lcp` profiles from a directory.
    pub fn load_lcp_dir(&mut self, dir: &Path) -> usize {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut count = 0usize;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("lcp"))
            {
                match self.load_lcp_file(&p) {
                    Ok(_) => count += 1,
                    Err(e) => warn!("Skipping LCP file {:?}: {e}", p),
                }
            }
        }
        count
    }

    pub fn len(&self) -> usize {
        self.lensfun.lens_count()
    }

    pub fn is_empty(&self) -> bool {
        self.lensfun.lens_count() == 0
    }

    pub fn camera_count(&self) -> usize {
        self.lensfun.camera_count()
    }

    pub fn lens_count(&self) -> usize {
        self.lensfun.lens_count()
    }

    pub fn mount_count(&self) -> usize {
        self.lensfun.mount_count()
    }

    pub fn lcp_count(&self) -> usize {
        self.lcp_profiles.len()
    }

    pub fn camera_entries(&self) -> &[CameraEntry] {
        self.lensfun.camera_entries()
    }

    pub fn lens_entries(&self) -> &[LensEntry] {
        self.lensfun.lens_entries()
    }

    /// Returns whether any Lensfun profile matches `lens_model` (quick helper).
    pub fn has_lens_match(&self, lens_model: &str) -> bool {
        let query = OpticsQuery {
            lens_model: Some(lens_model),
            is_raw: true,
            ..Default::default()
        };
        self.lensfun
            .match_combo(&query, &OpticsSettings::default())
            .is_some()
    }

    /// Lightweight metadata-only match check for UI readouts without baking the 2D field.
    pub fn inspect_match(
        &self,
        query: &OpticsQuery<'_>,
        settings: &OpticsSettings,
    ) -> OpticsMatchInfo {
        let has_manual_override = settings.camera_override.is_some()
            || settings.lens_override.is_some()
            || settings.custom_lcp_path.is_some()
            || settings.profile_source != LensProfileSource::Auto;

        // Avoid double-correcting out-of-camera JPEGs/PNGs/WebPs in Auto mode unless the user
        // explicitly picks a source or manual override.
        if !query.is_raw
            && settings.profile_source == LensProfileSource::Auto
            && !has_manual_override
        {
            return OpticsMatchInfo {
                skipped_non_raw_auto: true,
                ..Default::default()
            };
        }

        if let Some(info) = self.inspect_selected_source(query, settings) {
            return info;
        }
        OpticsMatchInfo::default()
    }

    /// Full optical resolution: matches camera + lens across all sources, bakes the
    /// `128 × 128` 2D GPU [`OpticsField`], and computes analytical manual overrides.
    pub fn resolve_full(
        &self,
        query: &OpticsQuery<'_>,
        width: u32,
        height: u32,
        settings: &OpticsSettings,
    ) -> OpticsResolution {
        let mut manual = compute_manual_overrides(settings);

        if !settings.enable_lens_profile {
            return OpticsResolution {
                info: OpticsMatchInfo::default(),
                field: OpticsField::identity(),
                manual,
            };
        }

        let has_manual_override = settings.camera_override.is_some()
            || settings.lens_override.is_some()
            || settings.custom_lcp_path.is_some()
            || settings.profile_source != LensProfileSource::Auto;

        if !query.is_raw
            && settings.profile_source == LensProfileSource::Auto
            && !has_manual_override
        {
            return OpticsResolution {
                info: OpticsMatchInfo {
                    skipped_non_raw_auto: true,
                    ..Default::default()
                },
                field: OpticsField::identity(),
                manual,
            };
        }

        let (info, field) = self.resolve_and_bake(query, width, height, settings);
        manual.matched_profile = info.matched;
        OpticsResolution {
            info,
            field,
            manual,
        }
    }

    /// Backwards-compatible manual-only / summary resolver.
    pub fn resolve(
        &self,
        lens_model: Option<&str>,
        focal_mm: Option<f32>,
        aperture: Option<f32>,
        settings: &OpticsSettings,
    ) -> ResolvedOptics {
        let query = OpticsQuery {
            lens_model,
            focal_mm,
            aperture,
            is_raw: true,
            ..Default::default()
        };
        let mut out = compute_manual_overrides(settings);
        if settings.enable_lens_profile {
            out.matched_profile = self.inspect_match(&query, settings).matched;
        }
        out
    }

    fn inspect_selected_source(
        &self,
        query: &OpticsQuery<'_>,
        settings: &OpticsSettings,
    ) -> Option<OpticsMatchInfo> {
        let has_lensfun_override =
            settings.camera_override.is_some() || settings.lens_override.is_some();

        match settings.profile_source {
            LensProfileSource::Auto => {
                // If user picked a manual camera/lens override, prioritize Lensfun.
                if has_lensfun_override && let Some(m) = self.lensfun.match_combo(query, settings) {
                    return Some(info_from_lensfun(&m));
                }
                if let Some(path) = settings.custom_lcp_path.as_deref()
                    && let Some(lcp) = self.resolve_lcp(Some(path), query)
                {
                    return Some(info_from_lcp(&lcp, query));
                }
                // Embedded manufacturer RAW metadata is shot-specific and day-0 accurate!
                if let Some(emb) = query.embedded
                    && !emb.is_empty()
                {
                    return Some(info_from_embedded(emb, query));
                }
                if let Some(m) = self.lensfun.match_combo(query, settings) {
                    return Some(info_from_lensfun(&m));
                }
                if let Some(lcp) = self.resolve_lcp(None, query) {
                    return Some(info_from_lcp(&lcp, query));
                }
                None
            }
            LensProfileSource::Lensfun => self
                .lensfun
                .match_combo(query, settings)
                .map(|m| info_from_lensfun(&m)),
            LensProfileSource::Embedded => query
                .embedded
                .filter(|e| !e.is_empty())
                .map(|e| info_from_embedded(e, query)),
            LensProfileSource::CustomLcp => self
                .resolve_lcp(settings.custom_lcp_path.as_deref(), query)
                .map(|lcp| info_from_lcp(&lcp, query)),
        }
    }

    fn resolve_and_bake(
        &self,
        query: &OpticsQuery<'_>,
        width: u32,
        height: u32,
        settings: &OpticsSettings,
    ) -> (OpticsMatchInfo, OpticsField) {
        let has_lensfun_override =
            settings.camera_override.is_some() || settings.lens_override.is_some();

        let try_embedded = |emb: &EmbeddedOpticsData| -> (OpticsMatchInfo, OpticsField) {
            let info = info_from_embedded(emb, query);
            let field = bake_embedded_field(emb, width, height, settings);
            (info, field)
        };

        let try_lensfun =
            |m: &lensfun_backend::LensfunMatch<'_>| -> (OpticsMatchInfo, OpticsField) {
                let info = info_from_lensfun(m);
                let field = bake_lensfun_field(
                    m,
                    query.focal_mm,
                    query.aperture,
                    query.distance_m,
                    width,
                    height,
                    settings,
                );
                (info, field)
            };

        let try_lcp = |lcp: &LcpProfile| -> (OpticsMatchInfo, OpticsField) {
            let info = info_from_lcp(lcp, query);
            let focal = query.focal_mm.unwrap_or(50.0);
            let ap = query.aperture.unwrap_or(4.0);
            let dist = query.distance_m.unwrap_or(10.0);
            let crop = query.sensor_crop_factor.unwrap_or(1.0);
            let field = lcp.bake_field(focal, ap, dist, crop, width, height, settings);
            (info, field)
        };

        match settings.profile_source {
            LensProfileSource::Auto => {
                if has_lensfun_override && let Some(m) = self.lensfun.match_combo(query, settings) {
                    return try_lensfun(&m);
                }
                if let Some(path) = settings.custom_lcp_path.as_deref()
                    && let Some(lcp) = self.resolve_lcp(Some(path), query)
                {
                    return try_lcp(&lcp);
                }
                if let Some(emb) = query.embedded
                    && !emb.is_empty()
                {
                    return try_embedded(emb);
                }
                if let Some(m) = self.lensfun.match_combo(query, settings) {
                    return try_lensfun(&m);
                }
                if let Some(lcp) = self.resolve_lcp(None, query) {
                    return try_lcp(&lcp);
                }
                (OpticsMatchInfo::default(), OpticsField::identity())
            }
            LensProfileSource::Lensfun => {
                if let Some(m) = self.lensfun.match_combo(query, settings) {
                    try_lensfun(&m)
                } else {
                    (OpticsMatchInfo::default(), OpticsField::identity())
                }
            }
            LensProfileSource::Embedded => {
                if let Some(emb) = query.embedded
                    && !emb.is_empty()
                {
                    try_embedded(emb)
                } else {
                    (OpticsMatchInfo::default(), OpticsField::identity())
                }
            }
            LensProfileSource::CustomLcp => {
                if let Some(lcp) = self.resolve_lcp(settings.custom_lcp_path.as_deref(), query) {
                    try_lcp(&lcp)
                } else {
                    (OpticsMatchInfo::default(), OpticsField::identity())
                }
            }
        }
    }

    fn resolve_lcp(
        &self,
        explicit_path: Option<&str>,
        query: &OpticsQuery<'_>,
    ) -> Option<LcpProfile> {
        if let Some(p_str) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
            let path = PathBuf::from(p_str);
            if let Some(cached) = self
                .lcp_profiles
                .iter()
                .find(|p| p.source_path.as_deref() == Some(path.as_path()))
            {
                return Some(cached.clone());
            }
            if path.is_file() {
                return LcpProfile::load_file(&path).ok();
            }
        }

        // Auto-match against user LCP profiles loaded from `profiles_dir/lcp/`.
        let needle = query.lens_model.map(normalize_alnum)?;
        if needle.len() < 4 {
            return None;
        }
        self.lcp_profiles
            .iter()
            .find(|p| {
                let ln = normalize_alnum(&p.lens_name);
                ln == needle || (ln.len() >= 6 && (needle.contains(&ln) || ln.contains(&needle)))
            })
            .cloned()
    }
}

fn compute_manual_overrides(settings: &OpticsSettings) -> ResolvedOptics {
    // Manual distortion slider in Hugin normalized coords (`r = 1.0` at min(W, H) / 2).
    let manual_k1 = settings.distortion * 0.0014;
    let d_term = 1.0 - manual_k1;
    ResolvedOptics {
        distortion_abcd: [0.0, manual_k1, 0.0, d_term],
        vignette_k123: [-settings.vignette_fix * 0.0065, 0.0, 0.0, 0.0],
        tca_defringe: [
            1.0 + settings.ca_red * 0.00008,
            1.0 + settings.ca_blue * 0.00008,
            (settings.defringe_purple * 0.01).clamp(0.0, 1.0),
            (settings.defringe_green * 0.01).clamp(0.0, 1.0),
        ],
        matched_profile: false,
    }
}

fn info_from_lensfun(m: &lensfun_backend::LensfunMatch<'_>) -> OpticsMatchInfo {
    OpticsMatchInfo {
        matched: true,
        source: ProfileSourceUsed::Lensfun,
        camera_label: m.camera_label.clone(),
        lens_label: m.lens_label.clone(),
        effective_crop: m.effective_crop,
        is_fisheye: m.is_fisheye,
        has_distortion: m.has_distortion,
        has_tca: m.has_tca,
        has_vignette: m.has_vignette,
        skipped_non_raw_auto: false,
    }
}

fn info_from_embedded(emb: &EmbeddedOpticsData, query: &OpticsQuery<'_>) -> OpticsMatchInfo {
    let camera_label = query
        .camera_model
        .or(query.raw_model)
        .unwrap_or("Camera")
        .to_owned();
    let lens_label = query
        .lens_model
        .map(str::to_owned)
        .unwrap_or_else(|| emb.label.clone());
    OpticsMatchInfo {
        matched: true,
        source: ProfileSourceUsed::EmbeddedRaw,
        camera_label,
        lens_label,
        effective_crop: query.sensor_crop_factor.unwrap_or(1.0),
        is_fisheye: emb.dng_warp_fisheye.is_some(),
        has_distortion: emb.has_distortion(),
        has_tca: emb.has_tca(),
        has_vignette: emb.has_vignette(),
        skipped_non_raw_auto: false,
    }
}

fn info_from_lcp(lcp: &LcpProfile, query: &OpticsQuery<'_>) -> OpticsMatchInfo {
    OpticsMatchInfo {
        matched: true,
        source: ProfileSourceUsed::AdobeLcp,
        camera_label: if !lcp.model.is_empty() {
            lcp.model.clone()
        } else {
            query.camera_model.unwrap_or("Camera").to_owned()
        },
        lens_label: lcp.lens_name.clone(),
        effective_crop: query.sensor_crop_factor.unwrap_or_else(|| {
            lcp.entries
                .first()
                .map(|e| e.sensor_format_factor)
                .unwrap_or(1.0)
        }),
        is_fisheye: lcp.entries.iter().any(|e| e.is_fisheye),
        has_distortion: lcp.entries.iter().any(|e| e.perspective.is_some()),
        has_tca: lcp
            .entries
            .iter()
            .any(|e| e.ca_red_green.is_some() || e.ca_blue_green.is_some()),
        has_vignette: lcp.entries.iter().any(|e| e.vignette.is_some()),
        skipped_non_raw_auto: false,
    }
}

fn normalize_alnum(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Computes a 3x3 inverse geometry homography mapping output normalized UV `[0, 1]`
/// (inside the cropped frame) back to source image UV `[0, 1]`.
///
/// Packs into 3 `vec4<f32>` rows for WGSL uniform upload.
pub fn geometry_inverse_homography(geom: &GeometrySettings, aspect_ratio: f32) -> [[f32; 4]; 3] {
    let left = geom.crop_rect[0].clamp(0.0, 0.95);
    let top = geom.crop_rect[1].clamp(0.0, 0.95);
    let right = geom.crop_rect[2].clamp(left + 0.05, 1.0);
    let bottom = geom.crop_rect[3].clamp(top + 0.05, 1.0);

    let crop_w = right - left;
    let crop_h = bottom - top;
    let crop_cx = 0.5 * (left + right);
    let crop_cy = 0.5 * (top + bottom);

    let angle = geom.straighten_deg.to_radians()
        + (geom.rotate_90 % 4) as f32 * std::f32::consts::FRAC_PI_2;
    let cos_a = angle.cos();
    let sin_a = angle.sin();

    let scale = (100.0 / geom.perspective_scale.clamp(50.0, 200.0)).max(0.25);
    let sx = if geom.flip_h { -1.0 } else { 1.0 } * scale * (1.0 - geom.perspective_aspect * 0.003);
    let sy = if geom.flip_v { -1.0 } else { 1.0 } * scale * (1.0 + geom.perspective_aspect * 0.003);
    let aspect = aspect_ratio.max(0.1);

    let pv = geom.perspective_v * 0.0045;
    let ph = geom.perspective_h * 0.0045;

    let r00 = (cos_a * sx) * crop_w;
    let r01 = (-sin_a / aspect * sy) * crop_h;
    let r10 = (sin_a * aspect * sx) * crop_w;
    let r11 = (cos_a * sy) * crop_h;

    let tx = crop_cx - 0.5 * (r00 + r01);
    let ty = crop_cy - 0.5 * (r10 + r11);

    [
        [r00, r01, tx, 0.0],
        [r10, r11, ty, 0.0],
        [
            ph * crop_w,
            pv * crop_h,
            1.0 - 0.5 * (ph * crop_w + pv * crop_h),
            0.0,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{
        DngFixVignetteRadial, DngGainMap, DngWarpRectilinear, DngWarpRectilinearPlane,
        PanasonicEmbeddedOptics, SonyEmbeddedOptics,
    };

    #[test]
    fn loads_full_bundled_lensfun_database_with_cameras_lenses_and_mounts() {
        let db = LensDatabase::with_builtin_profiles();
        assert!(
            db.camera_count() >= 500,
            "expected full camera catalog, got {}",
            db.camera_count()
        );
        assert!(
            db.lens_count() >= 1000,
            "expected full lens catalog, got {}",
            db.lens_count()
        );
        assert!(
            db.mount_count() >= 30,
            "expected full mount catalog, got {}",
            db.mount_count()
        );
        assert!(!db.camera_entries().is_empty());
        assert!(!db.lens_entries().is_empty());
    }

    #[test]
    fn cross_sensor_camera_lens_combinations_scale_crop_factor_accurately() {
        let db = LensDatabase::with_builtin_profiles();
        let settings = OpticsSettings::default();

        // Full-frame Canon EF lens mounted on a Full-Frame Canon EOS 5D Mark IV (1.0x crop)
        let q_ff = OpticsQuery {
            camera_make: Some("Canon"),
            camera_model: Some("Canon EOS 5D Mark IV"),
            lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
            focal_mm: Some(24.0),
            aperture: Some(2.8),
            distance_m: Some(10.0),
            is_raw: true,
            ..Default::default()
        };
        let res_ff = db.resolve_full(&q_ff, 6000, 4000, &settings);
        assert!(res_ff.info.matched);
        assert_eq!(res_ff.info.source, ProfileSourceUsed::Lensfun);
        assert!((res_ff.info.effective_crop - 1.0).abs() < 0.05);
        assert!(!res_ff.field.is_identity);

        // Same full-frame lens mounted on an APS-C Canon EOS 90D (1.6x crop)
        let q_apsc = OpticsQuery {
            camera_make: Some("Canon"),
            camera_model: Some("Canon EOS 90D"),
            lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
            focal_mm: Some(24.0),
            aperture: Some(2.8),
            distance_m: Some(10.0),
            is_raw: true,
            ..Default::default()
        };
        let res_apsc = db.resolve_full(&q_apsc, 6000, 4000, &settings);
        assert!(res_apsc.info.matched);
        assert!(res_apsc.info.effective_crop > 1.5);

        // Corner vignetting compensation on APS-C (central sweet spot) should be milder than Full-Frame!
        let (_, _, _, vig_ff_corner) = res_ff.field.sample_uv(0.0, 0.0);
        let (_, _, _, vig_apsc_corner) = res_apsc.field.sample_uv(0.0, 0.0);
        assert!(
            vig_ff_corner >= vig_apsc_corner - 0.02,
            "FF corner vignette gain ({vig_ff_corner}) should be >= APS-C ({vig_apsc_corner})"
        );
    }

    #[test]
    fn brand_new_unknown_camera_uses_exif_crop_factor_and_matches_lenses() {
        let db = LensDatabase::with_builtin_profiles();
        let settings = OpticsSettings::default();

        let query = OpticsQuery {
            camera_make: Some("Sony"),
            camera_model: Some("ILCE-Future-2030"),
            lens_model: Some("FE 24-70mm F2.8 GM"),
            focal_mm: Some(24.0),
            aperture: Some(2.8),
            sensor_crop_factor: Some(1.5), // e.g., inferred from FocalLengthIn35mmFilm = 36mm
            is_raw: true,
            ..Default::default()
        };
        let res = db.resolve_full(&query, 6000, 4000, &settings);
        assert!(
            res.info.matched,
            "unknown future body should still match lens"
        );
        assert!((res.info.effective_crop - 1.5).abs() < 0.05);
    }

    #[test]
    fn portrait_and_landscape_produce_symmetric_radial_corrections() {
        let db = LensDatabase::with_builtin_profiles();
        let settings = OpticsSettings {
            auto_scale: false,
            ..Default::default()
        };
        let query = OpticsQuery {
            camera_make: Some("Canon"),
            camera_model: Some("Canon EOS 5D Mark IV"),
            lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
            focal_mm: Some(24.0),
            aperture: Some(2.8),
            is_raw: true,
            ..Default::default()
        };
        let land = db.resolve_full(&query, 6000, 4000, &settings);
        let port = db.resolve_full(&query, 4000, 6000, &settings);

        let (_, _, _, vig_land) = land.field.sample_uv(0.0, 0.0);
        let (_, _, _, vig_port) = port.field.sample_uv(0.0, 0.0);
        assert!(
            (vig_land - vig_port).abs() < 1e-3,
            "corner vignette gain must match in landscape ({vig_land}) and portrait ({vig_port})"
        );
    }

    #[test]
    fn auto_scale_keeps_all_perimeter_coordinates_in_bounds() {
        let db = LensDatabase::with_builtin_profiles();
        let settings = OpticsSettings {
            auto_scale: true,
            ..Default::default()
        };
        let query = OpticsQuery {
            camera_make: Some("Canon"),
            camera_model: Some("Canon EOS 5D Mark IV"),
            lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
            focal_mm: Some(70.0), // pincushion end where corners would otherwise go out of bounds
            aperture: Some(2.8),
            is_raw: true,
            ..Default::default()
        };
        let res = db.resolve_full(&query, 6000, 4000, &settings);
        assert!(res.info.matched);
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.0)] {
            let (_, g, _, _) = res.field.sample_uv(u, v);
            assert!(
                g[0] >= -0.002 && g[0] <= 1.002 && g[1] >= -0.002 && g[1] <= 1.002,
                "auto-scaled green UV out of bounds at ({u},{v}): {g:?}"
            );
        }
    }

    #[test]
    fn non_raw_auto_skips_double_correction_unless_forced() {
        let db = LensDatabase::with_builtin_profiles();
        let query = OpticsQuery {
            camera_make: Some("Canon"),
            camera_model: Some("Canon EOS 5D Mark IV"),
            lens_model: Some("Canon EF 24-70mm f/2.8L II USM"),
            focal_mm: Some(24.0),
            aperture: Some(2.8),
            is_raw: false, // JPEG already corrected in-camera
            ..Default::default()
        };
        let auto_res = db.resolve_full(&query, 6000, 4000, &OpticsSettings::default());
        assert!(!auto_res.info.matched);
        assert!(auto_res.info.skipped_non_raw_auto);
        assert!(auto_res.field.is_identity);

        let forced = OpticsSettings {
            profile_source: LensProfileSource::Lensfun,
            ..Default::default()
        };
        let forced_res = db.resolve_full(&query, 6000, 4000, &forced);
        assert!(forced_res.info.matched);
        assert!(!forced_res.field.is_identity);
    }

    #[test]
    fn evaluates_dng_sony_and_panasonic_embedded_optics_fields() {
        let db = LensDatabase::with_builtin_profiles();
        let settings = OpticsSettings {
            auto_scale: false,
            ..Default::default()
        };

        // 1. DNG WarpRectilinear (3 planes = distortion + TCA) + FixVignetteRadial + GainMap
        let dng_emb = EmbeddedOpticsData {
            label: "DNG OpcodeList3".to_owned(),
            dng_warp_rectilinear: Some(DngWarpRectilinear {
                planes: vec![
                    DngWarpRectilinearPlane {
                        kr: [1.0, -0.04, 0.005, 0.0, 0.0, 0.0],
                        kr_all: None,
                        kt: [0.0, 0.0],
                    },
                    DngWarpRectilinearPlane {
                        kr: [1.0, -0.042, 0.005, 0.0, 0.0, 0.0],
                        kr_all: None,
                        kt: [0.0, 0.0],
                    },
                    DngWarpRectilinearPlane {
                        kr: [1.0, -0.044, 0.005, 0.0, 0.0, 0.0],
                        kr_all: None,
                        kt: [0.0, 0.0],
                    },
                ],
                center: [0.5, 0.5],
                reciprocal: false,
            }),
            dng_vignette_radial: Some(DngFixVignetteRadial {
                k: [0.45, 0.1, 0.0, 0.0, 0.0],
                center: [0.5, 0.5],
            }),
            dng_gain_map: Some(DngGainMap {
                cols: 2,
                rows: 2,
                region: [0.0, 0.0, 1.0, 1.0],
                gains: vec![1.1, 1.0, 1.0, 1.1],
            }),
            ..Default::default()
        };
        let q_dng = OpticsQuery {
            is_raw: true,
            embedded: Some(&dng_emb),
            ..Default::default()
        };
        let res_dng = db.resolve_full(&q_dng, 4000, 3000, &settings);
        assert_eq!(res_dng.info.source, ProfileSourceUsed::EmbeddedRaw);
        assert!(res_dng.field.has_warp);
        assert!(res_dng.field.has_tca);
        assert!(res_dng.field.has_vignette);
        let (r, g, b, vig) = res_dng.field.sample_uv(0.0, 0.0);
        assert!((r[0] - g[0]).abs() > 1e-4);
        assert!((b[0] - g[0]).abs() > 1e-4);
        assert!(vig > 1.4);

        // 2. Sony 16-knot embedded LUTs
        let sony_emb = EmbeddedOpticsData {
            label: "Sony ARW".to_owned(),
            sony: Some(SonyEmbeddedOptics {
                distortion_knots: Some(vec![
                    0.0, -40.0, -90.0, -150.0, -220.0, -300.0, -390.0, -490.0, -600.0, -720.0,
                    -850.0, -980.0, -1100.0, -1220.0, -1350.0, -1500.0,
                ]),
                vignette_knots: Some(vec![
                    0.0, 50.0, 120.0, 200.0, 320.0, 480.0, 680.0, 920.0, 1200.0, 1520.0, 1880.0,
                    2280.0, 2700.0, 3150.0, 3600.0, 4096.0,
                ]),
                ca_red_knots: None,
                ca_blue_knots: None,
            }),
            ..Default::default()
        };
        let res_sony = db.resolve_full(
            &OpticsQuery {
                is_raw: true,
                embedded: Some(&sony_emb),
                ..Default::default()
            },
            6000,
            4000,
            &settings,
        );
        assert!(res_sony.field.has_warp);
        assert!(res_sony.field.has_vignette);

        // 3. Panasonic RW2 0x0119
        let pana_emb = EmbeddedOpticsData {
            label: "Panasonic RW2".to_owned(),
            panasonic: Some(PanasonicEmbeddedOptics {
                scale: 1.02,
                a: -0.05,
                b: 0.01,
                c: 0.0,
            }),
            ..Default::default()
        };
        let res_pana = db.resolve_full(
            &OpticsQuery {
                is_raw: true,
                embedded: Some(&pana_emb),
                ..Default::default()
            },
            5184,
            3888,
            &settings,
        );
        assert!(res_pana.field.has_warp);
    }

    #[test]
    fn parses_and_evaluates_adobe_lcp_profile() {
        let sample_lcp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
          <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
              <stCamera:CameraProfiles>
                <rdf:Seq>
                  <rdf:li stCamera:Make="Canon" stCamera:Model="Canon EOS R5"
                          stCamera:Lens="RF 28-70mm F2 L USM"
                          stCamera:FocalLength="28.0" stCamera:ApertureValue="2.0"
                          stCamera:FocusDistance="10.0" stCamera:SensorFormatFactor="1.0">
                    <stCamera:PerspectiveModel stCamera:FocalLengthX="0.78" stCamera:FocalLengthY="0.78"
                        stCamera:ImageXCenter="0.5" stCamera:ImageYCenter="0.5"
                        stCamera:RadialDistortParam1="-0.12" stCamera:RadialDistortParam2="0.03"
                        stCamera:RadialDistortParam3="0.0"/>
                    <stCamera:VignetteModel stCamera:FocalLengthX="0.78" stCamera:FocalLengthY="0.78"
                        stCamera:VignetteModelParam1="-0.85" stCamera:VignetteModelParam2="0.25"
                        stCamera:VignetteModelParam3="0.0"/>
                  </rdf:li>
                </rdf:Seq>
              </stCamera:CameraProfiles>
            </rdf:Description>
          </rdf:RDF>
        </x:xmpmeta>
        "#;

        let prof = LcpProfile::parse_xml(sample_lcp).expect("LCP XML should parse");
        assert_eq!(prof.lens_name, "RF 28-70mm F2 L USM");
        assert_eq!(prof.entries.len(), 1);
        let field = prof.bake_field(
            28.0,
            2.0,
            10.0,
            1.0,
            6000,
            4000,
            &OpticsSettings {
                auto_scale: false,
                ..Default::default()
            },
        );
        assert!(field.has_warp);
        assert!(field.has_vignette);
        let (_, _, _, vig_corner) = field.sample_uv(0.0, 0.0);
        assert!(vig_corner > 1.15);
    }

    #[test]
    fn identity_geometry_maps_uv_unchanged() {
        let m = geometry_inverse_homography(&GeometrySettings::default(), 1.5);
        assert!((m[0][0] - 1.0).abs() < 1e-5);
        assert!((m[1][1] - 1.0).abs() < 1e-5);
        assert!((m[0][2]).abs() < 1e-5);
        assert!((m[1][2]).abs() < 1e-5);
    }
}
