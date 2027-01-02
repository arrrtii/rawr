//! Domain types, sensor fingerprints, and strict camera/dimension/orientation
//! compatibility checks for Intelligent Sensor Dust Removal.

use crate::i18n::tr;
use rawr_core::{Orientation, PhotoMetadata, SpotPatch};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Version of the `.rawrdust.json` persistent camera defect map schema.
pub(super) const DEFECT_MAP_SCHEMA_VERSION: u32 = 1;

/// Recognizable ID prefix for non-destructive heal spots placed by Sensor Dust Removal.
/// Any spot without this prefix is treated as a protected user/retouch spot and is never
/// modified, overlapped, or removed.
pub(super) const SENSOR_DUST_SPOT_PREFIX: &str = "sensor_dust_";

/// Maximum defects stored in a single saved camera defect map.
pub(super) const MAX_DEFECTS_PER_MAP: usize = 64;

/// Category of persistent physical sensor defect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DefectKind {
    Dust,
    HotPixel,
    DeadPixel,
}

impl DefectKind {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Dust => tr("Dust"),
            Self::HotPixel => tr("Hot pixel"),
            Self::DeadPixel => tr("Dead pixel"),
        }
    }

    pub(super) fn short_tag(self) -> &'static str {
        match self {
            Self::Dust => "dust",
            Self::HotPixel => "hot",
            Self::DeadPixel => "dead",
        }
    }
}

/// A single recurring defect measured in normalized `[0, 1]` physical sensor coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct SensorDefect {
    pub id: String,
    pub kind: DefectKind,
    /// Normalized `[u, v]` in `[0.0, 1.0]` in the uncropped decoded sensor grid.
    pub sensor_uv: [f32; 2],
    /// Radius relative to sensor height (same unit as `SpotPatch::radius`).
    pub radius: f32,
    /// Seamless heal feather `[0.05, 1.0]`.
    pub feather: f32,
    /// Patch opacity `[0.0, 1.0]`.
    pub opacity: f32,
    /// Detection confidence `[0.0, 1.0]`.
    pub confidence: f32,
    /// Mean relative attenuation (dust/dead) or impulse excess (hot pixel).
    pub contrast: f32,
    pub seen_frames: usize,
    pub eligible_frames: usize,
    pub distinct_scenes: usize,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

fn default_enabled() -> bool {
    true
}

impl SensorDefect {
    pub(super) fn sanitize(&mut self) {
        self.sensor_uv[0] = finite_or(self.sensor_uv[0], 0.5).clamp(0.0, 1.0);
        self.sensor_uv[1] = finite_or(self.sensor_uv[1], 0.5).clamp(0.0, 1.0);
        let max_r = match self.kind {
            DefectKind::Dust => 0.08,
            DefectKind::HotPixel | DefectKind::DeadPixel => 0.02,
        };
        self.radius = finite_or(self.radius, 0.01).clamp(0.004, max_r);
        self.feather = finite_or(self.feather, 0.45).clamp(0.05, 1.0);
        self.opacity = finite_or(self.opacity, 1.0).clamp(0.0, 1.0);
        self.confidence = finite_or(self.confidence, 0.5).clamp(0.0, 1.0);
        self.contrast = finite_or(self.contrast, 0.0).clamp(0.0, 10.0);
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() || self.id.len() > 64 {
            return Err(tr("Defect entry has an invalid ID.").to_owned());
        }
        if !self.sensor_uv[0].is_finite()
            || !self.sensor_uv[1].is_finite()
            || !(0.0..=1.0).contains(&self.sensor_uv[0])
            || !(0.0..=1.0).contains(&self.sensor_uv[1])
        {
            return Err(tr("Defect coordinates are out of normalized sensor bounds.").to_owned());
        }
        if !self.radius.is_finite() || !(0.002..=0.12).contains(&self.radius) {
            return Err(tr("Defect radius is outside safe limits.").to_owned());
        }
        if !self.feather.is_finite()
            || !self.opacity.is_finite()
            || !self.confidence.is_finite()
            || !self.contrast.is_finite()
        {
            return Err(tr("Defect contains non-finite numeric parameters.").to_owned());
        }
        Ok(())
    }
}

fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Exact sensor identity used to verify that a defect map matches a target photo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SensorFingerprint {
    /// Canonical lowercase camera key (empty only when EXIF camera metadata is absent).
    pub camera_key: String,
    /// Human-readable camera display name (e.g. `"Sony ILCE-7RM5"`).
    pub camera_label: String,
    pub sensor_width: u32,
    pub sensor_height: u32,
    pub orientation: Orientation,
    #[serde(default)]
    pub is_raw: bool,
}

impl SensorFingerprint {
    pub(super) fn from_metadata(meta: &PhotoMetadata, catalog_camera_hint: Option<&str>) -> Self {
        let (camera_key, camera_label) = resolve_camera_identity(meta, catalog_camera_hint);
        Self {
            camera_key,
            camera_label,
            sensor_width: meta.width,
            sensor_height: meta.height,
            orientation: meta.orientation,
            is_raw: meta.is_raw,
        }
    }

    pub(super) fn orientation_code(ori: Orientation) -> u8 {
        match ori {
            Orientation::Normal => 0,
            Orientation::Rotate90Cw => 1,
            Orientation::Rotate180 => 2,
            Orientation::Rotate270Cw => 3,
        }
    }

    pub(super) fn orientation_label(ori: Orientation) -> &'static str {
        match ori {
            Orientation::Normal => tr("Normal"),
            Orientation::Rotate90Cw => tr("90° CW"),
            Orientation::Rotate180 => tr("180°"),
            Orientation::Rotate270Cw => tr("270° CW"),
        }
    }

    /// Hashable grouping key `(camera_key, width, height, orientation_code)`.
    pub(super) fn group_key(&self) -> (String, u32, u32, u8) {
        (
            self.camera_key.clone(),
            self.sensor_width,
            self.sensor_height,
            Self::orientation_code(self.orientation),
        )
    }

    pub(super) fn summary_label(&self) -> String {
        format!(
            "{} · {}×{} · {}",
            self.camera_label,
            self.sensor_width,
            self.sensor_height,
            Self::orientation_label(self.orientation)
        )
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.sensor_width == 0 || self.sensor_height == 0 {
            return Err(tr("Sensor defect map has invalid zero dimensions.").to_owned());
        }
        if self.camera_label.trim().is_empty() {
            return Err(tr("Sensor defect map is missing a camera label.").to_owned());
        }
        Ok(())
    }

    /// Strict compatibility check: camera body, exact sensor dimensions, and orientation
    /// must all match so spots are never applied at shifted or rotated coordinates.
    pub(super) fn check_compatible(&self, photo: &Self) -> Result<(), CompatibilityIssue> {
        if self.camera_key != photo.camera_key {
            return Err(CompatibilityIssue::CameraMismatch {
                expected: self.camera_label.clone(),
                found: photo.camera_label.clone(),
            });
        }
        if photo.sensor_width == 0 || photo.sensor_height == 0 {
            return Err(CompatibilityIssue::InvalidDimensions);
        }
        if photo.sensor_width == self.sensor_height
            && photo.sensor_height == self.sensor_width
            && self.sensor_width != self.sensor_height
        {
            return Err(CompatibilityIssue::SwappedDimensions {
                expected_w: self.sensor_width,
                expected_h: self.sensor_height,
                found_w: photo.sensor_width,
                found_h: photo.sensor_height,
            });
        }
        if photo.sensor_width != self.sensor_width || photo.sensor_height != self.sensor_height {
            return Err(CompatibilityIssue::DimensionMismatch {
                expected_w: self.sensor_width,
                expected_h: self.sensor_height,
                found_w: photo.sensor_width,
                found_h: photo.sensor_height,
            });
        }
        if photo.orientation != self.orientation {
            return Err(CompatibilityIssue::OrientationMismatch {
                expected: self.orientation,
                found: photo.orientation,
            });
        }
        Ok(())
    }
}

/// Reason a photo cannot safely share sensor coordinates with a defect map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CompatibilityIssue {
    CameraMismatch {
        expected: String,
        found: String,
    },
    InvalidDimensions,
    SwappedDimensions {
        expected_w: u32,
        expected_h: u32,
        found_w: u32,
        found_h: u32,
    },
    DimensionMismatch {
        expected_w: u32,
        expected_h: u32,
        found_w: u32,
        found_h: u32,
    },
    OrientationMismatch {
        expected: Orientation,
        found: Orientation,
    },
}

impl CompatibilityIssue {
    pub(super) fn description(&self) -> String {
        match self {
            Self::CameraMismatch { expected, found } => {
                tr_format!("Camera mismatch ({0}; map is for {1})", found, expected)
            }
            Self::InvalidDimensions => tr("Invalid zero image dimensions").to_owned(),
            Self::SwappedDimensions {
                expected_w,
                expected_h,
                found_w,
                found_h,
            } => tr_format!(
                "Rotated dimensions ({0}×{1}; map is {2}×{3})",
                found_w,
                found_h,
                expected_w,
                expected_h
            ),
            Self::DimensionMismatch {
                expected_w,
                expected_h,
                found_w,
                found_h,
            } => tr_format!(
                "Dimension mismatch ({0}×{1}; map is {2}×{3})",
                found_w,
                found_h,
                expected_w,
                expected_h
            ),
            Self::OrientationMismatch { expected, found } => tr_format!(
                "Orientation mismatch ({0}; map is {1})",
                SensorFingerprint::orientation_label(*found),
                SensorFingerprint::orientation_label(*expected)
            ),
        }
    }
}

/// Persistent camera-specific sensor defect map saved in `data_dir/sensor_dust`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct SensorDefectMap {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    pub sensor: SensorFingerprint,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub created_unix_secs: u64,
    #[serde(default)]
    pub updated_unix_secs: u64,
    #[serde(default)]
    pub source_photo_count: usize,
    #[serde(default)]
    pub distinct_scene_count: usize,
    #[serde(default)]
    pub defects: Vec<SensorDefect>,
}

impl SensorDefectMap {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.schema_version == 0 || self.schema_version > DEFECT_MAP_SCHEMA_VERSION {
            return Err(tr_format!(
                "Unsupported sensor map schema version {0} (max supported: {1}).",
                self.schema_version,
                DEFECT_MAP_SCHEMA_VERSION
            ));
        }
        if self.name.trim().is_empty() {
            return Err(tr("Sensor defect map name cannot be empty.").to_owned());
        }
        self.sensor.validate()?;
        if self.defects.len() > MAX_DEFECTS_PER_MAP {
            return Err(tr_format!(
                "Sensor defect map exceeds maximum of {0} defects.",
                MAX_DEFECTS_PER_MAP
            ));
        }
        for defect in &self.defects {
            defect.validate()?;
        }
        Ok(())
    }

    pub(super) fn enabled_counts(&self) -> (usize, usize) {
        let dust = self
            .defects
            .iter()
            .filter(|d| d.enabled && d.kind == DefectKind::Dust)
            .count();
        let pixels = self
            .defects
            .iter()
            .filter(|d| d.enabled && d.kind != DefectKind::Dust)
            .count();
        (dust, pixels)
    }

    pub(super) fn sanitize(&mut self) {
        for defect in &mut self.defects {
            defect.sanitize();
        }
    }
}

/// User-configurable options for scanning a Library photo selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ScanOptions {
    /// Detection sensitivity `[0.0, 1.0]` (`0.5` = balanced default).
    pub sensitivity: f32,
    pub detect_dust: bool,
    pub detect_hot_pixels: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            sensitivity: 0.5,
            detect_dust: true,
            detect_hot_pixels: true,
        }
    }
}

/// Options controlling how sensor defects are applied as editable `SpotPatch`es.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ApplyOptions {
    /// Remove previously auto-placed `sensor_dust_*` spots before placing updated ones.
    /// Manual user spots (without the `sensor_dust_` prefix) are ALWAYS preserved.
    pub replace_previous_auto_spots: bool,
    /// Allow applying to photos that carry heavy perspective/warp warnings (disabled by default
    /// for safety unless the user explicitly checks the photo after review).
    pub allow_heavy_transforms: bool,
}

impl Default for ApplyOptions {
    fn default() -> Self {
        Self {
            replace_previous_auto_spots: true,
            allow_heavy_transforms: false,
        }
    }
}

/// Summary of how sensor defects map onto one target photo's current recipe & transforms.
#[derive(Debug, Clone)]
pub(super) struct PhotoSpotPlan {
    /// New sensor-dust `SpotPatch` entries to append (after keeping user spots).
    pub added_spots: Vec<SpotPatch>,
    /// Number of existing non-sensor-dust user spots kept intact.
    pub protected_user_spots: usize,
    /// Number of previous `sensor_dust_*` spots that will be replaced.
    pub replaced_auto_spots: usize,
    /// Number of enabled defects skipped because an existing user spot already covers them.
    pub skipped_overlap_user: usize,
    /// Number of enabled defects skipped because they fall outside the photo's crop.
    pub skipped_outside_crop: usize,
    /// Number of enabled defects skipped because of `MAX_SPOTS` capacity.
    pub skipped_capacity: usize,
    /// Number of enabled defects skipped because geometry/optics could not invert safely.
    pub skipped_unsafe_transform: usize,
    /// True if the photo has non-default crop/rotate/flip/straighten/perspective/distortion.
    pub has_transforms: bool,
    /// True if strong perspective/anisotropic warp was detected (flagged for review).
    pub heavy_transform_warning: bool,
}

/// Per-photo compatibility & review state displayed in the Apply tab.
#[derive(Debug, Clone)]
pub(super) struct PhotoReviewRow {
    pub path: PathBuf,
    pub display_name: String,
    pub compatibility_error: Option<String>,
    pub sidecar_error: Option<String>,
    pub plan: Option<PhotoSpotPlan>,
    pub selected: bool,
    pub transform_summary: Option<String>,
}

impl PhotoReviewRow {
    pub(super) fn can_apply(&self) -> bool {
        self.compatibility_error.is_none()
            && self.sidecar_error.is_none()
            && self
                .plan
                .as_ref()
                .is_some_and(|p| !p.added_spots.is_empty() || p.replaced_auto_spots > 0)
    }
}

/// Compact RGB preview retained from the cleanest representative frame for spot inspection.
#[derive(Debug, Clone)]
pub(super) struct SensorPreviewImage {
    pub source_name: String,
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height * 3` sRGB bytes in uncropped sensor coordinates.
    pub rgb8: Vec<u8>,
}

/// Normalizes EXIF make + model into `(canonical_key, display_label)`.
/// Returns `("", tr("Unknown Camera"))` when EXIF camera metadata is absent or generic.
pub(super) fn resolve_camera_identity(
    meta: &PhotoMetadata,
    catalog_hint: Option<&str>,
) -> (String, String) {
    let is_synthetic_standard = meta.raw_make.is_none()
        && meta.raw_model.is_none()
        && meta.make.eq_ignore_ascii_case("Standard Image");

    let raw_label = if !is_synthetic_standard {
        let make = meta
            .raw_make
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| (!meta.make.trim().is_empty()).then_some(meta.make.as_str()));
        let model = meta
            .raw_model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| (!meta.model.trim().is_empty()).then_some(meta.model.as_str()));
        combine_make_model(make, model)
    } else {
        None
    }
    .or_else(|| {
        catalog_hint
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("Standard Image"))
            .map(str::to_owned)
    });

    match raw_label {
        Some(label) => {
            let key = normalize_camera_key(&label);
            if key.is_empty() {
                (String::new(), tr("Unknown Camera").to_owned())
            } else {
                (key, label)
            }
        }
        None => (String::new(), tr("Unknown Camera").to_owned()),
    }
}

pub(super) fn normalize_camera_key(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    let mut prev_space = true;
    for ch in label.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        }
    }
    out.trim().to_owned()
}

fn combine_make_model(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let mk = make.map(str::trim).filter(|s| !s.is_empty());
    let md = model.map(str::trim).filter(|s| !s.is_empty());
    match (mk, md) {
        (Some(mk), Some(md)) => {
            let mk_l = mk.to_ascii_lowercase();
            let md_l = md.to_ascii_lowercase();
            let first_word = mk_l.split_whitespace().next().unwrap_or("");
            let starts_with_brand = first_word.len() >= 2
                && md_l.starts_with(first_word)
                && md_l[first_word.len()..]
                    .chars()
                    .next()
                    .is_none_or(|c| c.is_whitespace() || c == '-' || c == '_');
            if md_l.starts_with(&mk_l) || starts_with_brand {
                Some(md.to_owned())
            } else {
                Some(format!("{mk} {md}"))
            }
        }
        (None, Some(md)) => Some(md.to_owned()),
        (Some(mk), None) => Some(mk.to_owned()),
        (None, None) => None,
    }
}

pub(super) fn is_sensor_dust_spot(spot: &SpotPatch) -> bool {
    spot.id.starts_with(SENSOR_DUST_SPOT_PREFIX)
}

pub(super) fn sanitize_spot_tag(id: &str) -> String {
    let clean: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(24)
        .collect();
    if clean.is_empty() {
        "map".to_owned()
    } else {
        clean
    }
}
