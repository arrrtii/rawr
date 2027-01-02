//! Intelligent Multi-Crop domain types, aspect-locked framing solver, smart focal analysis,
//! and 16-bit full-resolution buffer cropping for `rawr-export`.

mod geometry;
mod saliency;

pub use geometry::{
    crop_rendered_image_buffer, crop_uv_to_px, resolve_linked_focal_uv, resolve_variant_crop_px,
    resolve_variant_crop_uv,
};
pub use saliency::{analyze_focal_from_rgba8, analyze_focal_from_rgba16_srgb, combine_focal_cues};

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

/// Minimum allowed zoom factor (`1.0` = largest inscribed rectangle of the target aspect).
pub const MULTI_CROP_MIN_ZOOM: f32 = 1.0;
/// Maximum allowed zoom factor (`4.0` = 4x tighter framing).
pub const MULTI_CROP_MAX_ZOOM: f32 = 4.0;

/// How linked aspect-ratio crops determine their default focal anchor on each photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MultiCropAnchorMode {
    /// Automatically detect the primary subject / face per photo and frame linked ratios around it.
    #[default]
    SmartSubject,
    /// Use a shared manual focal point `[u, v]` across all linked ratios.
    LinkedFocal,
    /// Frame all linked ratios around the geometric center `[0.5, 0.5]`.
    Center,
}

impl MultiCropAnchorMode {
    pub const ALL: [Self; 3] = [Self::SmartSubject, Self::LinkedFocal, Self::Center];

    pub fn label(self) -> &'static str {
        match self {
            Self::SmartSubject => "Smart Subject",
            Self::LinkedFocal => "Linked Focal",
            Self::Center => "Center",
        }
    }
}

/// Manual framing override decoupling one aspect ratio from the linked anchor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiCropOverride {
    /// Desired crop box center `[cx, cy]` in normalized image UV `[0.0, 1.0]`.
    pub center_uv: [f32; 2],
    /// Tightness / zoom factor in `[1.0, 4.0]`.
    pub zoom: f32,
}

impl Default for MultiCropOverride {
    fn default() -> Self {
        Self {
            center_uv: [0.5, 0.5],
            zoom: MULTI_CROP_MIN_ZOOM,
        }
    }
}

impl MultiCropOverride {
    pub fn sanitized(self) -> Self {
        let cx = if self.center_uv[0].is_finite() {
            self.center_uv[0].clamp(0.0, 1.0)
        } else {
            0.5
        };
        let cy = if self.center_uv[1].is_finite() {
            self.center_uv[1].clamp(0.0, 1.0)
        } else {
            0.5
        };
        let zoom = if self.zoom.is_finite() {
            self.zoom.clamp(MULTI_CROP_MIN_ZOOM, MULTI_CROP_MAX_ZOOM)
        } else {
            MULTI_CROP_MIN_ZOOM
        };
        Self {
            center_uv: [cx, cy],
            zoom,
        }
    }
}

/// One editable aspect-ratio deliverable inside an Intelligent Multi-Crop set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiCropVariant {
    pub id: u64,
    pub label: String,
    pub suffix: String,
    pub aspect_w: f32,
    pub aspect_h: f32,
    pub enabled: bool,
    /// Optional template-wide manual override applied to photos without a per-photo override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual_override: Option<MultiCropOverride>,
}

impl Default for MultiCropVariant {
    fn default() -> Self {
        Self {
            id: 1,
            label: "16:9".to_owned(),
            suffix: "16x9".to_owned(),
            aspect_w: 16.0,
            aspect_h: 9.0,
            enabled: true,
            manual_override: None,
        }
    }
}

impl MultiCropVariant {
    /// Constructs a new enabled variant with sanitized positive aspect ratio values.
    pub fn new(
        id: u64,
        label: impl Into<String>,
        suffix: impl Into<String>,
        w: f32,
        h: f32,
    ) -> Self {
        let aspect_w = sanitize_aspect_dim(w, 16.0);
        let aspect_h = sanitize_aspect_dim(h, 9.0);
        Self {
            id,
            label: label.into(),
            suffix: suffix.into(),
            aspect_w,
            aspect_h,
            enabled: true,
            manual_override: None,
        }
    }

    /// Validated aspect ratio `width / height`, clamped to `[0.05, 20.0]`.
    pub fn aspect_ratio(&self) -> f32 {
        let w = sanitize_aspect_dim(self.aspect_w, 1.0);
        let h = sanitize_aspect_dim(self.aspect_h, 1.0);
        (w / h).clamp(0.05, 20.0)
    }

    /// Returns a clean, non-empty filename suffix tag for this ratio.
    pub fn effective_suffix(&self) -> String {
        let sanitized = sanitize_crop_tag(&self.suffix);
        if !sanitized.is_empty() {
            sanitized
        } else {
            format_aspect_tag(self.aspect_w, self.aspect_h)
        }
    }

    /// Returns a non-empty display label for UI lists and overlays.
    pub fn display_label(&self) -> String {
        let trimmed = self.label.trim();
        if !trimmed.is_empty() {
            trimmed.to_owned()
        } else {
            format_aspect_label(self.aspect_w, self.aspect_h)
        }
    }

    /// Swaps portrait/landscape orientation, updating default-style label and suffix when they
    /// match the previous ratio.
    pub fn flip_orientation(&mut self) {
        let old_label = format_aspect_label(self.aspect_w, self.aspect_h);
        let old_suffix = format_aspect_tag(self.aspect_w, self.aspect_h);
        std::mem::swap(&mut self.aspect_w, &mut self.aspect_h);
        if self.label.trim().is_empty() || self.label.trim() == old_label {
            self.label = format_aspect_label(self.aspect_w, self.aspect_h);
        }
        if self.suffix.trim().is_empty() || self.suffix.trim() == old_suffix {
            self.suffix = format_aspect_tag(self.aspect_w, self.aspect_h);
        }
    }
}

/// Per-photo manual framing overrides so multi-photo selections preserve Smart Subject framing
/// on untouched photos while honoring explicit adjustments on inspected photos.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MultiCropPhotoOverride {
    /// Manual linked focal point override `[u, v]` for this specific photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_uv: Option<[f32; 2]>,
    /// Per-variant (`variant_id`, override) manual framing overrides for this specific photo.
    #[serde(default)]
    pub variant_overrides: Vec<(u64, MultiCropOverride)>,
}

impl MultiCropPhotoOverride {
    pub fn variant_override(&self, variant_id: u64) -> Option<MultiCropOverride> {
        self.variant_overrides
            .iter()
            .find(|(id, _)| *id == variant_id)
            .map(|(_, ov)| ov.sanitized())
    }

    pub fn set_variant_override(&mut self, variant_id: u64, ov: MultiCropOverride) {
        let clean = ov.sanitized();
        if let Some((_, existing)) = self
            .variant_overrides
            .iter_mut()
            .find(|(id, _)| *id == variant_id)
        {
            *existing = clean;
        } else {
            self.variant_overrides.push((variant_id, clean));
        }
    }

    pub fn clear_variant_override(&mut self, variant_id: u64) {
        self.variant_overrides.retain(|(id, _)| *id != variant_id);
    }

    pub fn is_empty(&self) -> bool {
        self.focal_uv.is_none() && self.variant_overrides.is_empty()
    }
}

/// Complete serializable Intelligent Multi-Crop configuration for preview and batch export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiCropPlan {
    pub enabled: bool,
    pub anchor_mode: MultiCropAnchorMode,
    /// Shared linked focal point `[u, v]` in `[0.0, 1.0]` used in `LinkedFocal` mode.
    pub linked_focal_uv: [f32; 2],
    /// Simultaneous editable aspect-ratio deliverables generated from one recipe.
    pub variants: Vec<MultiCropVariant>,
    /// Per-photo manual focal and per-ratio overrides keyed by [`multi_crop_photo_key`].
    #[serde(default)]
    pub photo_overrides: HashMap<String, MultiCropPhotoOverride>,
}

impl Default for MultiCropPlan {
    fn default() -> Self {
        Self {
            enabled: false,
            anchor_mode: MultiCropAnchorMode::SmartSubject,
            linked_focal_uv: [0.5, 0.5],
            variants: Self::default_variants(),
            photo_overrides: HashMap::new(),
        }
    }
}

impl MultiCropPlan {
    /// Standard starter set covering widescreen, portrait feed, square, and vertical delivery.
    pub fn default_variants() -> Vec<MultiCropVariant> {
        vec![
            MultiCropVariant::new(1, "16:9", "16x9", 16.0, 9.0),
            MultiCropVariant::new(2, "4:5", "4x5", 4.0, 5.0),
            MultiCropVariant::new(3, "1:1", "1x1", 1.0, 1.0),
            MultiCropVariant::new(4, "9:16", "9x16", 9.0, 16.0),
        ]
    }

    /// Returns `true` when multi-crop is enabled and at least one aspect ratio is active.
    pub fn is_active(&self) -> bool {
        self.enabled && self.variants.iter().any(|v| v.enabled)
    }

    /// Returns enabled aspect-ratio variants in display/export order.
    pub fn enabled_variants(&self) -> Vec<&MultiCropVariant> {
        self.variants.iter().filter(|v| v.enabled).collect()
    }

    /// Allocates a fresh unique variant ID.
    pub fn next_variant_id(&self) -> u64 {
        self.variants
            .iter()
            .map(|v| v.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Appends a new enabled aspect-ratio variant and returns its assigned ID.
    pub fn add_variant(
        &mut self,
        label: impl Into<String>,
        suffix: impl Into<String>,
        aspect_w: f32,
        aspect_h: f32,
    ) -> u64 {
        let id = self.next_variant_id();
        self.variants
            .push(MultiCropVariant::new(id, label, suffix, aspect_w, aspect_h));
        id
    }

    /// Removes the variant with `id` and cleans up any per-photo overrides referencing it.
    pub fn remove_variant(&mut self, id: u64) -> bool {
        let before = self.variants.len();
        self.variants.retain(|v| v.id != id);
        if self.variants.len() == before {
            return false;
        }
        self.photo_overrides.retain(|_, ov| {
            ov.clear_variant_override(id);
            !ov.is_empty()
        });
        true
    }

    /// Restores the starter aspect-ratio set and clears overrides while keeping `enabled`.
    pub fn reset_defaults(&mut self) {
        self.anchor_mode = MultiCropAnchorMode::SmartSubject;
        self.linked_focal_uv = [0.5, 0.5];
        self.variants = Self::default_variants();
        self.photo_overrides.clear();
    }

    /// Resolves the active manual override (if any) for `(photo_key, variant)`.
    pub fn effective_variant_override(
        &self,
        photo_key: Option<&str>,
        variant: &MultiCropVariant,
    ) -> Option<MultiCropOverride> {
        photo_key
            .and_then(|k| self.photo_overrides.get(k))
            .and_then(|p| p.variant_override(variant.id))
            .or_else(|| variant.manual_override.map(MultiCropOverride::sanitized))
    }

    /// Returns the per-photo manual focal anchor override (if set) for `photo_key`.
    pub fn photo_focal_override(&self, photo_key: Option<&str>) -> Option<[f32; 2]> {
        photo_key
            .and_then(|k| self.photo_overrides.get(k))
            .and_then(|p| p.focal_uv)
            .map(clamp_uv)
    }

    /// Sets a manual focal override for `photo_key` (or updates `linked_focal_uv` when in
    /// `LinkedFocal` mode).
    pub fn set_focal_for_photo(&mut self, photo_key: Option<&str>, uv: [f32; 2]) {
        let clean = clamp_uv(uv);
        match self.anchor_mode {
            MultiCropAnchorMode::LinkedFocal => {
                self.linked_focal_uv = clean;
                if let Some(key) = photo_key
                    && let Some(entry) = self.photo_overrides.get_mut(key)
                {
                    entry.focal_uv = None;
                    if entry.is_empty() {
                        self.photo_overrides.remove(key);
                    }
                }
            }
            MultiCropAnchorMode::SmartSubject | MultiCropAnchorMode::Center => {
                if let Some(key) = photo_key {
                    let entry = self.photo_overrides.entry(key.to_owned()).or_default();
                    entry.focal_uv = Some(clean);
                } else {
                    self.linked_focal_uv = clean;
                }
            }
        }
    }

    /// Clears any manual focal override for `photo_key`.
    pub fn clear_focal_for_photo(&mut self, photo_key: Option<&str>) {
        if let Some(key) = photo_key
            && let Some(entry) = self.photo_overrides.get_mut(key)
        {
            entry.focal_uv = None;
            if entry.is_empty() {
                self.photo_overrides.remove(key);
            }
        }
        if self.anchor_mode == MultiCropAnchorMode::LinkedFocal {
            self.linked_focal_uv = [0.5, 0.5];
        }
    }

    /// Records a manual framing override for `(photo_key, variant_id)`.
    pub fn set_variant_override_for_photo(
        &mut self,
        photo_key: Option<&str>,
        variant_id: u64,
        ov: MultiCropOverride,
    ) {
        let clean = ov.sanitized();
        if let Some(key) = photo_key {
            let entry = self.photo_overrides.entry(key.to_owned()).or_default();
            entry.set_variant_override(variant_id, clean);
        } else if let Some(variant) = self.variants.iter_mut().find(|v| v.id == variant_id) {
            variant.manual_override = Some(clean);
        }
    }

    /// Promotes a variant's override to apply globally across all photos without their own override.
    pub fn apply_variant_override_to_all(&mut self, variant_id: u64, ov: MultiCropOverride) {
        let clean = ov.sanitized();
        if let Some(variant) = self.variants.iter_mut().find(|v| v.id == variant_id) {
            variant.manual_override = Some(clean);
        }
        self.photo_overrides.retain(|_, entry| {
            entry.clear_variant_override(variant_id);
            !entry.is_empty()
        });
    }

    /// Clears manual framing overrides for `variant_id` on `photo_key` (and global template override)
    /// so the variant immediately returns to linked framing.
    pub fn relink_variant(&mut self, photo_key: Option<&str>, variant_id: u64) {
        if let Some(key) = photo_key
            && let Some(entry) = self.photo_overrides.get_mut(key)
        {
            entry.clear_variant_override(variant_id);
            if entry.is_empty() {
                self.photo_overrides.remove(key);
            }
        }
        if let Some(variant) = self.variants.iter_mut().find(|v| v.id == variant_id) {
            variant.manual_override = None;
        }
    }

    /// Returns `true` when at least one enabled variant depends on automatic smart subject
    /// analysis for `photo_key`.
    pub fn needs_smart_analysis_for_photo(&self, photo_key: Option<&str>) -> bool {
        if self.anchor_mode != MultiCropAnchorMode::SmartSubject {
            return false;
        }
        if self.photo_focal_override(photo_key).is_some() {
            return false;
        }
        self.variants
            .iter()
            .filter(|v| v.enabled)
            .any(|v| self.effective_variant_override(photo_key, v).is_none())
    }
}

/// Result of offline smart subject / portrait focal analysis in normalized `[0, 1]` UV space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmartFocalAnalysis {
    /// Primary focal anchor `[u, v]` in `[0.0, 1.0]`.
    pub focal_uv: [f32; 2],
    /// Optional subject or face-group bounding box `[u0, v0, u1, v1]`.
    pub subject_box_uv: Option<[f32; 4]>,
    /// True when portrait face cues drove the focal region (enables portrait headroom).
    pub has_face: bool,
    /// Confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl Default for SmartFocalAnalysis {
    fn default() -> Self {
        Self {
            focal_uv: [0.5, 0.5],
            subject_box_uv: None,
            has_face: false,
            confidence: 0.0,
        }
    }
}

/// Exact integer pixel crop rectangle guaranteed to stay within source image bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CropRectPx {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Canonical photo identity key shared between Export dialog previews and background export jobs.
///
/// Purely lexical (zero filesystem syscalls) so UI frames never block on slow/offline storage.
pub fn multi_crop_photo_key(path: Option<&Path>, source_name: &str) -> String {
    match path {
        Some(p) => normalize_photo_key_lexical(p),
        None => format!("memory:{}", source_name.trim()),
    }
}

/// Formats a clean aspect label like `"16:9"`, `"4:5"`, or `"2.39:1"`.
pub fn format_aspect_label(w: f32, h: f32) -> String {
    let w = sanitize_aspect_dim(w, 1.0);
    let h = sanitize_aspect_dim(h, 1.0);
    format!("{}:{}", format_compact_num(w), format_compact_num(h))
}

/// Formats a filename-safe aspect tag like `"16x9"`, `"4x5"`, or `"2_39x1"`.
pub fn format_aspect_tag(w: f32, h: f32) -> String {
    let w = sanitize_aspect_dim(w, 1.0);
    let h = sanitize_aspect_dim(h, 1.0);
    let ws = format_compact_num(w).replace('.', "_");
    let hs = format_compact_num(h).replace('.', "_");
    format!("{ws}x{hs}")
}

/// Sanitizes a custom filename suffix tag to safe cross-platform characters.
pub fn sanitize_crop_tag(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(32));
    let mut prev_sep = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_sep = false;
        } else if matches!(ch, '-' | '_') {
            if !out.is_empty() && !prev_sep {
                out.push(ch);
                prev_sep = true;
            }
        } else if ch == ':' {
            out.push('x');
            prev_sep = false;
        } else if !out.is_empty() && !prev_sep {
            out.push('_');
            prev_sep = true;
        }
        if out.len() >= 32 {
            break;
        }
    }
    out.trim_matches(|c| c == '_' || c == '-').to_owned()
}

pub(super) fn clamp_uv(uv: [f32; 2]) -> [f32; 2] {
    let u = if uv[0].is_finite() {
        uv[0].clamp(0.0, 1.0)
    } else {
        0.5
    };
    let v = if uv[1].is_finite() {
        uv[1].clamp(0.0, 1.0)
    } else {
        0.5
    };
    [u, v]
}

fn normalize_photo_key_lexical(path: &Path) -> String {
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(comp.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let s = normalized.to_string_lossy().replace('\\', "/");
    let trimmed = s.strip_prefix("//?/").unwrap_or(&s);
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_owned()
    }
}

fn format_compact_num(v: f32) -> String {
    let rounded = v.round();
    if (v - rounded).abs() < 1e-3 {
        format!("{}", rounded as i64)
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

fn sanitize_aspect_dim(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.01 {
        v.clamp(0.05, 10_000.0)
    } else {
        fallback
    }
}
