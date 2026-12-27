//! Core domain types for `rawr`: non-destructive edit recipes, local masks,
//! curation sidecar documents, presets, sensor CFA descriptors, and coalescing history.

pub mod catalog_types;
pub mod compose;
pub mod masks;
pub mod optics_meta;
pub mod presets;
pub mod recipe;
pub mod retouch;

pub use catalog_types::*;
pub use compose::*;
pub use masks::*;
pub use optics_meta::*;
pub use presets::*;
pub use recipe::*;
pub use retouch::*;

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Color Filter Array pattern of a camera sensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfaPattern {
    /// 2x2 Bayer array indexed in row-major order `[c00, c01, c10, c11]` (`0=R, 1=G, 2=B`).
    Bayer2x2([u8; 4]),
    /// Fujifilm 6x6 X-Trans array indexed in row-major order (36 entries).
    XTrans6x6(Vec<u8>),
    /// Already demosaiced 3-channel RGB data (Apple ProRAW Linear DNG, TIFF, JPEG).
    LinearRgb,
}

impl CfaPattern {
    pub const RGGB: Self = Self::Bayer2x2([0, 1, 1, 2]);
    pub const BGGR: Self = Self::Bayer2x2([2, 1, 1, 0]);
    pub const GRBG: Self = Self::Bayer2x2([1, 0, 2, 1]);
    pub const GBRG: Self = Self::Bayer2x2([1, 2, 0, 1]);

    pub fn label(&self) -> &'static str {
        match self {
            Self::Bayer2x2([0, 1, 1, 2]) => "Bayer RGGB",
            Self::Bayer2x2([2, 1, 1, 0]) => "Bayer BGGR",
            Self::Bayer2x2([1, 0, 2, 1]) => "Bayer GRBG",
            Self::Bayer2x2([1, 2, 0, 1]) => "Bayer GBRG",
            Self::Bayer2x2(_) => "Bayer 2x2",
            Self::XTrans6x6(_) => "X-Trans 6x6",
            Self::LinearRgb => "Linear RGB",
        }
    }

    #[inline]
    pub fn color_at(&self, x: usize, y: usize) -> u8 {
        match self {
            Self::Bayer2x2(p) => p[(y & 1) * 2 + (x & 1)],
            Self::XTrans6x6(p) if p.len() == 36 => p[(y % 6) * 6 + (x % 6)],
            _ => 1,
        }
    }
}

/// EXIF orientation values mapped to standard transformations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Orientation {
    #[default]
    Normal,
    Rotate90Cw,
    Rotate180,
    Rotate270Cw,
}

impl Orientation {
    pub fn from_exif_u16(value: u16) -> Self {
        match value {
            3 => Self::Rotate180,
            6 => Self::Rotate90Cw,
            8 => Self::Rotate270Cw,
            _ => Self::Normal,
        }
    }
}

/// Camera and file metadata extracted during RAW / image decoding.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoMetadata {
    pub path: Option<PathBuf>,
    pub display_name: String,
    pub make: String,
    pub model: String,
    /// Original uncleaned EXIF `Make` (preserves vendor tokens like `"NIKON CORPORATION"` for Lensfun matching).
    pub raw_make: Option<String>,
    /// Original uncleaned EXIF `Model` (e.g. `"ILCE-7RM5"` or `"NIKON Z 8"`).
    pub raw_model: Option<String>,
    pub lens: Option<String>,
    /// Lens manufacturer from EXIF `LensMake` or RAW decoder lens table.
    pub lens_make: Option<String>,
    /// Resolved lens mount identifier when known (e.g. `"Canon RF"`, `"Sony E"`).
    pub lens_mount: Option<String>,
    /// EXIF `LensSpecification`: `[min_focal_mm, max_focal_mm, min_f_at_min, min_f_at_max]`.
    pub lens_spec: Option<[f32; 4]>,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub iso: Option<u32>,
    pub shutter_speed: Option<String>,
    pub aperture: Option<f32>,
    pub focal_length_mm: Option<f32>,
    /// EXIF `FocalLengthIn35mmFilm` (used to infer effective crop factor & APS-C crop mode).
    pub focal_length_35mm: Option<f32>,
    /// EXIF `SubjectDistance` in meters (used for 3D Lensfun vignetting interpolation).
    pub subject_distance_m: Option<f32>,
    /// Estimated effective sensor crop factor relative to 35mm full-frame (e.g., `1.0`, `1.5`, `2.0`).
    pub sensor_crop_factor: Option<f32>,
    /// `true` for camera RAW files (including DNG), `false` for pre-processed JPEG/PNG/TIFF/WebP.
    pub is_raw: bool,
    /// Optional manufacturer-embedded optical correction metadata extracted from the RAW container.
    pub embedded_optics: Option<EmbeddedOpticsData>,
    pub capture_date: Option<String>,
    /// EXIF GPS latitude in signed decimal degrees (`-90..=90`).
    #[serde(default)]
    pub gps_lat: Option<f64>,
    /// EXIF GPS longitude in signed decimal degrees (`-180..=180`).
    #[serde(default)]
    pub gps_lon: Option<f64>,
    /// EXIF capture timestamp in Unix seconds (UTC wall-clock from `DateTimeOriginal`).
    #[serde(default)]
    pub capture_timestamp_unix: Option<i64>,
    pub orientation: Orientation,
    pub cfa_label: String,
    pub decoder_backend: String,
    pub decode_ms: f32,
}

/// Coalescing undo/redo history stack.
#[derive(Debug, Clone)]
pub struct HistoryStack<T: Clone + PartialEq> {
    entries: Vec<T>,
    cursor: usize,
    max_entries: usize,
}

impl<T: Clone + PartialEq> HistoryStack<T> {
    pub fn new(initial: T, max_entries: usize) -> Self {
        Self {
            entries: vec![initial],
            cursor: 0,
            max_entries: max_entries.max(2),
        }
    }

    pub fn current(&self) -> &T {
        &self.entries[self.cursor]
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.cursor + 1 < self.entries.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn push(&mut self, state: T) {
        if self.entries[self.cursor] == state {
            return;
        }
        self.entries.truncate(self.cursor + 1);
        self.entries.push(state);
        if self.entries.len() > self.max_entries {
            let overflow = self.entries.len() - self.max_entries;
            self.entries.drain(0..overflow);
        }
        self.cursor = self.entries.len() - 1;
    }

    pub fn undo(&mut self) -> Option<&T> {
        if self.can_undo() {
            self.cursor -= 1;
            Some(&self.entries[self.cursor])
        } else {
            None
        }
    }

    pub fn redo(&mut self) -> Option<&T> {
        if self.can_redo() {
            self.cursor += 1;
            Some(&self.entries[self.cursor])
        } else {
            None
        }
    }

    pub fn reset(&mut self, initial: T) {
        self.entries.clear();
        self.entries.push(initial);
        self.cursor = 0;
    }

    pub fn entries(&self) -> &[T] {
        &self.entries
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn jump_to(&mut self, index: usize) -> Option<&T> {
        if index < self.entries.len() && index != self.cursor {
            self.cursor = index;
            Some(&self.entries[index])
        } else {
            None
        }
    }
}

/// Returns a concise studio-style description of the edit change from `prev` to `next`.
pub fn describe_recipe_change(prev: &EditRecipe, next: &EditRecipe) -> String {
    if next.is_neutral() && !prev.is_neutral() {
        return "Reset All Settings".to_owned();
    }

    let clean_zero = |v: f32, eps: f32| if v.abs() < eps { 0.0 } else { v };
    let mut changes: Vec<String> = Vec::new();

    // Scalar sliders
    if (next.exposure - prev.exposure).abs() > 1e-4 {
        changes.push(format!("Exposure {:+.2}", clean_zero(next.exposure, 0.005)));
    }
    let int_sliders: [(&str, f32, f32); 12] = [
        ("Temp", prev.temperature, next.temperature),
        ("Tint", prev.tint, next.tint),
        ("Contrast", prev.contrast, next.contrast),
        ("Highlights", prev.highlights, next.highlights),
        ("Shadows", prev.shadows, next.shadows),
        ("Whites", prev.whites, next.whites),
        ("Blacks", prev.blacks, next.blacks),
        ("Texture", prev.texture, next.texture),
        ("Clarity", prev.clarity, next.clarity),
        ("Dehaze", prev.dehaze, next.dehaze),
        ("Vibrance", prev.vibrance, next.vibrance),
        ("Saturation", prev.saturation, next.saturation),
    ];
    for (name, old_val, new_val) in int_sliders {
        if (new_val - old_val).abs() > 1e-4 {
            changes.push(format!("{name} {:+.0}", clean_zero(new_val, 0.5)));
        }
    }

    // Effects (Vignette & Grain)
    if next.effects != prev.effects {
        let vig_amt = (next.effects.vignette_amount - prev.effects.vignette_amount).abs() > 1e-4;
        let vig_other = (next.effects.vignette_midpoint - prev.effects.vignette_midpoint).abs()
            > 1e-4
            || (next.effects.vignette_feather - prev.effects.vignette_feather).abs() > 1e-4;
        let grain_amt = (next.effects.grain_amount - prev.effects.grain_amount).abs() > 1e-4;
        let grain_other = (next.effects.grain_size - prev.effects.grain_size).abs() > 1e-4;

        if vig_amt {
            changes.push(format!(
                "Vignette {:+.0}",
                clean_zero(next.effects.vignette_amount, 0.5)
            ));
        } else if vig_other {
            changes.push("Vignette".to_owned());
        }

        if grain_amt {
            changes.push(format!(
                "Grain {:+.0}",
                clean_zero(next.effects.grain_amount, 0.5)
            ));
        } else if grain_other {
            changes.push("Grain".to_owned());
        }
    }

    // Black & White
    if next.bw.enabled != prev.bw.enabled {
        changes.push(if next.bw.enabled {
            "Black & White".to_owned()
        } else {
            "Color".to_owned()
        });
    } else if next.bw != prev.bw {
        changes.push("B&W Mix".to_owned());
    }

    // Profile / Tone Mapper / LUT / DCP
    if next.camera_profile != prev.camera_profile {
        changes.push(format!("Profile: {}", next.camera_profile.label()));
    }
    if next.tone_mapper != prev.tone_mapper {
        changes.push(format!("Profile: {}", next.tone_mapper.label()));
    }
    if next.lut_path != prev.lut_path {
        changes.push(if next.lut_path.is_some() {
            "Load 3D LUT".to_owned()
        } else {
            "Clear 3D LUT".to_owned()
        });
    } else if (next.lut_strength - prev.lut_strength).abs() > 1e-4 {
        changes.push(format!("LUT Strength {:.0}%", next.lut_strength));
    }
    if next.dcp_path != prev.dcp_path {
        changes.push(if next.dcp_path.is_some() {
            "Load DCP Profile".to_owned()
        } else {
            "Clear DCP Profile".to_owned()
        });
    }

    // Geometry / Masks / Spots / Advanced Panels
    if next.geometry != prev.geometry {
        changes.push("Crop & Transform".to_owned());
    }
    if next.masks.len() > prev.masks.len() {
        let mask_name = next.masks.last().map(|m| m.name.as_str()).unwrap_or("Mask");
        changes.push(format!("Add Mask ({mask_name})"));
    } else if next.masks != prev.masks {
        changes.push("Local Mask Edit".to_owned());
    }
    if next.spots.len() > prev.spots.len() {
        changes.push("Spot Heal / Clone".to_owned());
    } else if next.spots != prev.spots {
        changes.push("Spot Edit".to_owned());
    }
    if next.red_eyes.len() > prev.red_eyes.len() {
        changes.push("Red-Eye Removal".to_owned());
    } else if next.red_eyes != prev.red_eyes {
        changes.push("Red-Eye Edit".to_owned());
    }
    if next.tone_curve != prev.tone_curve {
        changes.push("Tone Curve".to_owned());
    }
    if next.hsl != prev.hsl {
        changes.push("HSL / Color".to_owned());
    }
    if next.point_colors != prev.point_colors {
        changes.push("Point Color".to_owned());
    }
    if next.color_grading != prev.color_grading {
        changes.push("Color Grading".to_owned());
    }
    if next.detail != prev.detail {
        changes.push("Detail / Denoise".to_owned());
    }
    if next.optics != prev.optics {
        changes.push("Lens Corrections".to_owned());
    }
    if next.lens_blur != prev.lens_blur {
        if next.lens_blur.enabled != prev.lens_blur.enabled {
            changes.push(if next.lens_blur.enabled {
                "Enable Lens Blur".to_owned()
            } else {
                "Disable Lens Blur".to_owned()
            });
        } else {
            changes.push("Lens Blur".to_owned());
        }
    }
    if next.calibration != prev.calibration {
        changes.push("Calibration".to_owned());
    }
    if next.hdr_edit != prev.hdr_edit {
        changes.push(if next.hdr_edit {
            "HDR Edit On".to_owned()
        } else {
            "HDR Edit Off".to_owned()
        });
    }

    match changes.len() {
        0 => "Develop Edit".to_owned(),
        1 => changes.into_iter().next().unwrap(),
        _ => "Preset / Multi-Adjust".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_and_virtual_copies_roundtrip() {
        let mut doc = SidecarDocument::default();
        doc.curation.rating = 4;
        doc.curation.flag = PickFlag::Picked;
        doc.curation.color_label = ColorLabel::Blue;
        doc.master.exposure = 0.75;
        doc.add_snapshot("Base Edit", 1_700_000_000);
        let vc_id = doc.create_virtual_copy("B&W Variant");
        doc.active_recipe_mut().bw.enabled = true;

        let json = doc.to_json_pretty().unwrap();
        let parsed = SidecarDocument::from_json(&json).unwrap();
        assert_eq!(doc, parsed);
        assert_eq!(parsed.active_copy_id.as_deref(), Some(vc_id.as_str()));
        assert!(parsed.active_recipe().bw.enabled);
        assert!(!parsed.master.bw.enabled);
    }

    #[test]
    fn tone_curve_lut_is_monotonic_for_increasing_points() {
        let pts = vec![[0.0, 0.0], [0.25, 0.18], [0.75, 0.84], [1.0, 1.0]];
        let lut = ToneCurveSettings::sample_channel_lut(&pts, None);
        assert!((lut[0]).abs() < 1e-4);
        assert!((lut[255] - 1.0).abs() < 1e-4);
        for w in lut.windows(2) {
            assert!(w[1] >= w[0] - 1e-5, "monotonicity violated: {:?}", w);
        }
    }

    #[test]
    fn selective_copy_sync_respects_mask() {
        let mut dst = EditRecipe::default();
        dst.geometry.straighten_deg = 2.5;
        let src = EditRecipe {
            exposure: 1.2,
            clarity: 25.0,
            geometry: GeometrySettings {
                straighten_deg: -4.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mask = CopySyncMask::default(); // geometry = false by default
        dst.apply_selective(&src, &mask);
        assert_eq!(dst.exposure, 1.2);
        assert_eq!(dst.clarity, 25.0);
        assert_eq!(dst.geometry.straighten_deg, 2.5);
    }

    #[test]
    fn history_undo_redo_and_branch_truncation() {
        let mut h = HistoryStack::new(0i32, 4);
        h.push(1);
        h.push(1);
        h.push(2);
        assert_eq!(*h.current(), 2);
        assert_eq!(h.undo(), Some(&1));
        assert_eq!(h.undo(), Some(&0));
        assert_eq!(h.undo(), None);
        assert_eq!(h.redo(), Some(&1));
        h.push(99);
        assert!(!h.can_redo());
        assert_eq!(*h.current(), 99);
        assert_eq!(h.len(), 3);
    }

    #[test]
    fn cfa_bayer_indexing() {
        let rggb = CfaPattern::RGGB;
        assert_eq!(rggb.color_at(0, 0), 0);
        assert_eq!(rggb.color_at(1, 0), 1);
        assert_eq!(rggb.color_at(0, 1), 1);
        assert_eq!(rggb.color_at(1, 1), 2);
    }

    #[test]
    fn copy_sync_mask_helpers_and_photo_metadata_capture_date_serde() {
        let all_on = CopySyncMask::all_enabled();
        assert!(all_on.profile && all_on.geometry && all_on.masks && all_on.white_balance);

        let all_off = CopySyncMask::all_disabled();
        assert!(!all_off.profile && !all_off.light && !all_off.geometry && !all_off.masks);

        let mut meta = PhotoMetadata {
            display_name: "DSC0001.ARW".to_owned(),
            capture_date: Some("2025-08-14".to_owned()),
            ..Default::default()
        };
        let json = serde_json::to_string(&meta).unwrap();
        let parsed: PhotoMetadata = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.capture_date.as_deref(), Some("2025-08-14"));

        // Backward-compatibility: JSON missing `capture_date` defaults to None.
        meta.capture_date = None;
        let legacy_json = json.replace(r#""capture_date":"2025-08-14","#, "");
        let parsed_legacy: PhotoMetadata = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(parsed_legacy.capture_date, None);
    }

    #[test]
    fn history_entries_cursor_and_jump_to() {
        let mut h = HistoryStack::new("init".to_owned(), 8);
        h.push("step1".to_owned());
        h.push("step2".to_owned());
        h.push("step3".to_owned());

        assert_eq!(h.entries().len(), 4);
        assert_eq!(h.cursor(), 3);

        // Jumping to current index or out-of-bounds returns None.
        assert_eq!(h.jump_to(3), None);
        assert_eq!(h.jump_to(4), None);
        assert_eq!(h.jump_to(99), None);

        // Jumping backward and forward moves cursor cleanly without truncating entries.
        assert_eq!(h.jump_to(1).map(String::as_str), Some("step1"));
        assert_eq!(h.cursor(), 1);
        assert_eq!(h.current(), "step1");
        assert!(h.can_undo());
        assert!(h.can_redo());

        assert_eq!(h.jump_to(3).map(String::as_str), Some("step3"));
        assert_eq!(h.cursor(), 3);
        assert!(!h.can_redo());
        assert_eq!(h.jump_to(0).map(String::as_str), Some("init"));
        assert_eq!(h.cursor(), 0);
        assert!(!h.can_undo());
    }

    #[test]
    fn describe_recipe_change_covers_single_panels_and_multi_adjust() {
        let base = EditRecipe::default();

        // Single sliders
        let mut exp = base.clone();
        exp.exposure = 0.45;
        assert_eq!(describe_recipe_change(&base, &exp), "Exposure +0.45");
        assert_eq!(describe_recipe_change(&exp, &base), "Reset All Settings");

        let mut temp = base.clone();
        temp.temperature = 28.0;
        assert_eq!(describe_recipe_change(&base, &temp), "Temp +28");

        let mut hi = base.clone();
        hi.highlights = -35.0;
        assert_eq!(describe_recipe_change(&base, &hi), "Highlights -35");

        let mut vig = base.clone();
        vig.effects.vignette_amount = -18.0;
        assert_eq!(describe_recipe_change(&base, &vig), "Vignette -18");

        let mut grain = base.clone();
        grain.effects.grain_amount = 16.0;
        assert_eq!(describe_recipe_change(&base, &grain), "Grain +16");

        // B&W toggle & Profile
        let mut bw = base.clone();
        bw.bw.enabled = true;
        assert_eq!(describe_recipe_change(&base, &bw), "Black & White");
        let mut color = bw.clone();
        color.bw.enabled = false;
        color.contrast = 0.0;
        // Returning to completely neutral triggers Reset All Settings; keep another edit to test "Color".
        let mut bw_with_contrast = bw.clone();
        bw_with_contrast.contrast = 12.0;
        let mut color_with_contrast = bw_with_contrast.clone();
        color_with_contrast.bw.enabled = false;
        assert_eq!(
            describe_recipe_change(&bw_with_contrast, &color_with_contrast),
            "Color"
        );

        let mut prof = base.clone();
        prof.tone_mapper = ToneMapper::Sigmoid;
        assert_eq!(describe_recipe_change(&base, &prof), "Profile: Sigmoid");

        // Geometry, Masks, Spots, Panels
        let mut crop = base.clone();
        crop.geometry.straighten_deg = 2.0;
        assert_eq!(describe_recipe_change(&base, &crop), "Crop & Transform");

        let mut mask_added = base.clone();
        mask_added.masks.push(LocalMask {
            name: "Sky Gradient".to_owned(),
            ..Default::default()
        });
        assert_eq!(
            describe_recipe_change(&base, &mask_added),
            "Add Mask (Sky Gradient)"
        );
        let mut mask_edited = mask_added.clone();
        mask_edited.masks[0].adjustments.exposure = -0.5;
        assert_eq!(
            describe_recipe_change(&mask_added, &mask_edited),
            "Local Mask Edit"
        );

        let mut spot_added = base.clone();
        spot_added.spots.push(SpotPatch {
            id: "spot_1".to_owned(),
            target: [0.5, 0.5],
            source: [0.55, 0.5],
            radius: 0.02,
            feather: 0.35,
            opacity: 1.0,
            is_heal: true,
        });
        assert_eq!(
            describe_recipe_change(&base, &spot_added),
            "Spot Heal / Clone"
        );
        let mut spot_edited = spot_added.clone();
        spot_edited.spots[0].is_heal = false;
        assert_eq!(
            describe_recipe_change(&spot_added, &spot_edited),
            "Spot Edit"
        );

        let mut curve = base.clone();
        curve.tone_curve.parametric_highlights = 15.0;
        assert_eq!(describe_recipe_change(&base, &curve), "Tone Curve");

        let mut hsl = base.clone();
        hsl.hsl.saturation[0] = 20.0;
        assert_eq!(describe_recipe_change(&base, &hsl), "HSL / Color");

        let mut cg = base.clone();
        cg.color_grading.balance = 10.0;
        assert_eq!(describe_recipe_change(&base, &cg), "Color Grading");

        let mut det = base.clone();
        det.detail.sharpen_amount = 40.0;
        assert_eq!(describe_recipe_change(&base, &det), "Detail / Denoise");

        let mut opt = base.clone();
        opt.optics.distortion = -12.0;
        assert_eq!(describe_recipe_change(&base, &opt), "Lens Corrections");

        let mut cal = base.clone();
        cal.calibration.blue_hue = -10.0;
        assert_eq!(describe_recipe_change(&base, &cal), "Calibration");

        // Multi-adjust / Preset
        let mut multi = base.clone();
        multi.contrast = 20.0;
        multi.vibrance = 15.0;
        assert_eq!(
            describe_recipe_change(&base, &multi),
            "Preset / Multi-Adjust"
        );
    }

    #[test]
    fn point_color_lens_blur_red_eye_hdr_and_upright_guides_roundtrip_and_describe() {
        let mut recipe = EditRecipe::default();
        assert!(recipe.is_neutral());

        recipe.point_colors.push(PointColorSwatch {
            src_hue_deg: 210.0,
            hue_shift: -15.0,
            sat_shift: 20.0,
            luma_shift: -10.0,
            ..Default::default()
        });
        recipe.lens_blur = LensBlurSettings {
            enabled: true,
            blur_amount: 60.0,
            focal_depth: 0.35,
            focal_range: 0.12,
            bokeh_boost: 50.0,
            blade_count: 8,
            visualize_depth: false,
        };
        recipe.red_eyes.push(RedEyePatch {
            center: [0.42, 0.38],
            ..Default::default()
        });
        recipe.geometry.upright_guides.push(UprightGuide {
            start: [0.2, 0.1],
            end: [0.22, 0.9],
        });
        recipe.hdr_edit = true;
        recipe.masks.push(LocalMask {
            adjustments: LocalAdjustments {
                sharpen: 25.0,
                denoise: 15.0,
                curve_midtone: 12.0,
                hue_shift: -8.0,
                ..Default::default()
            },
            ..Default::default()
        });

        assert!(!recipe.is_neutral());
        let json = recipe.to_json_pretty().unwrap();
        let parsed = EditRecipe::from_json(&json).unwrap();
        assert_eq!(recipe, parsed);
        assert_eq!(parsed.point_colors[0].range, 50.0);
        assert!(parsed.point_colors[0].enabled);
        assert_eq!(parsed.red_eyes[0].radius, 0.018);
        assert_eq!(parsed.red_eyes[0].pupil_darken, 55.0);

        // Backward-compatibility: minimal legacy JSON fills defaults cleanly.
        let legacy: EditRecipe = serde_json::from_str("{}").unwrap();
        assert!(legacy.is_neutral());
        assert!(legacy.point_colors.is_empty());
        assert!(!legacy.lens_blur.enabled);
        assert_eq!(legacy.lens_blur.blade_count, 7);
        assert!(legacy.red_eyes.is_empty());
        assert!(!legacy.hdr_edit);

        // CopySyncMask backward-compatibility & selective apply
        let legacy_mask: CopySyncMask = serde_json::from_str(
            r#"{"profile":true,"white_balance":true,"light":true,"presence":true,"tone_curve":true,"hsl":true,"color_grading":true,"bw":true,"detail":true,"optics":true,"geometry":false,"effects":true,"calibration":true,"masks":false}"#,
        )
        .unwrap();
        assert!(legacy_mask.point_color);
        assert!(!legacy_mask.lens_blur);

        let mut dst = EditRecipe::default();
        dst.apply_selective(&recipe, &CopySyncMask::default());
        assert_eq!(dst.point_colors, recipe.point_colors);
        assert_eq!(dst.lens_blur, LensBlurSettings::default()); // lens_blur defaults off in CopySyncMask
        assert!(dst.red_eyes.is_empty()); // masks default off
        assert!(dst.hdr_edit); // light defaults on

        let mut dst_all = EditRecipe::default();
        dst_all.apply_selective(&recipe, &CopySyncMask::all_enabled());
        assert_eq!(dst_all.lens_blur, recipe.lens_blur);
        assert_eq!(dst_all.red_eyes, recipe.red_eyes);

        // reset_adjustments restores neutrality while preserving tone_mapper
        let mut to_reset = recipe.clone();
        to_reset.tone_mapper = ToneMapper::Sigmoid;
        to_reset.reset_adjustments();
        assert_eq!(to_reset.tone_mapper, ToneMapper::Sigmoid);
        assert!(to_reset.point_colors.is_empty());
        assert!(!to_reset.lens_blur.enabled);
        assert!(to_reset.red_eyes.is_empty());
        assert!(!to_reset.hdr_edit);

        // describe_recipe_change coverage
        let base = EditRecipe::default();
        let mut pc = base.clone();
        pc.point_colors.push(PointColorSwatch::default());
        assert_eq!(describe_recipe_change(&base, &pc), "Point Color");

        let mut lb = base.clone();
        lb.lens_blur.enabled = true;
        assert_eq!(describe_recipe_change(&base, &lb), "Enable Lens Blur");
        let mut lb2 = lb.clone();
        lb2.lens_blur.blur_amount = 75.0;
        assert_eq!(describe_recipe_change(&lb, &lb2), "Lens Blur");

        let mut re = base.clone();
        re.red_eyes.push(RedEyePatch::default());
        assert_eq!(describe_recipe_change(&base, &re), "Red-Eye Removal");

        let mut hdr = base.clone();
        hdr.hdr_edit = true;
        assert_eq!(describe_recipe_change(&base, &hdr), "HDR Edit On");

        // PhotoCuration & PhotoMetadata GPS/video/timestamp roundtrip
        let curation = PhotoCuration {
            gps_lat: Some(37.7749),
            gps_lon: Some(-122.4194),
            video_trim_in_sec: Some(1.5),
            video_trim_out_sec: Some(12.25),
            ..Default::default()
        };
        let cur_json = serde_json::to_string(&curation).unwrap();
        let cur_parsed: PhotoCuration = serde_json::from_str(&cur_json).unwrap();
        assert_eq!(curation, cur_parsed);

        let meta = PhotoMetadata {
            gps_lat: Some(35.6762),
            gps_lon: Some(139.6503),
            capture_timestamp_unix: Some(1_755_200_530),
            ..Default::default()
        };
        let meta_json = serde_json::to_string(&meta).unwrap();
        let meta_parsed: PhotoMetadata = serde_json::from_str(&meta_json).unwrap();
        assert_eq!(meta_parsed.gps_lat, Some(35.6762));
        assert_eq!(meta_parsed.gps_lon, Some(139.6503));
        assert_eq!(meta_parsed.capture_timestamp_unix, Some(1_755_200_530));
    }

    #[test]
    fn camera_profile_id_metadata_xmp_mapping_and_recipe_integration() {
        assert_eq!(CameraProfileId::ALL.len(), 12);
        let mut seen_ids = std::collections::HashSet::new();
        for profile in CameraProfileId::ALL {
            assert!(seen_ids.insert(profile.as_u32()), "duplicate profile id");
            assert!(!profile.label().is_empty());
            assert_eq!(
                CameraProfileId::from_xmp_name(profile.xmp_name()),
                Some(profile),
                "xmp_name roundtrip failed for {profile:?}"
            );
            assert_eq!(
                CameraProfileId::from_xmp_name(profile.label()),
                Some(profile),
                "label lookup failed for {profile:?}"
            );
            let expected_mono = matches!(
                profile,
                CameraProfileId::AdobeMonochrome | CameraProfileId::FujiAcros
            );
            assert_eq!(profile.is_monochrome(), expected_mono);
        }
        assert_eq!(
            CameraProfileId::from_xmp_name("Unknown Custom Profile"),
            None
        );

        let base = EditRecipe::default();
        assert_eq!(base.camera_profile, CameraProfileId::AdobeColor);

        let mut styled = base.clone();
        styled.camera_profile = CameraProfileId::FujiClassicChrome;
        styled.tone_mapper = ToneMapper::Sigmoid;
        assert_eq!(
            describe_recipe_change(
                &EditRecipe {
                    tone_mapper: ToneMapper::Sigmoid,
                    ..Default::default()
                },
                &styled
            ),
            "Profile: Film: Documentary Chrome"
        );

        // apply_selective honors mask.profile
        let mut dst_skip = EditRecipe::default();
        let mut mask_no_prof = CopySyncMask::all_enabled();
        mask_no_prof.profile = false;
        dst_skip.apply_selective(&styled, &mask_no_prof);
        assert_eq!(dst_skip.camera_profile, CameraProfileId::AdobeColor);

        let mut dst_apply = EditRecipe::default();
        dst_apply.apply_selective(&styled, &CopySyncMask::default());
        assert_eq!(dst_apply.camera_profile, CameraProfileId::FujiClassicChrome);

        // reset_adjustments resets camera_profile back to AdobeColor while preserving tone_mapper
        styled.reset_adjustments();
        assert_eq!(styled.camera_profile, CameraProfileId::AdobeColor);
        assert_eq!(styled.tone_mapper, ToneMapper::Sigmoid);
    }

    #[test]
    fn calibration_shadows_tint_and_ai_enhance_record_serde_roundtrip() {
        // Calibration shadows_tint roundtrip & legacy JSON compatibility
        let legacy_cal: CalibrationSettings =
            serde_json::from_str(r#"{"red_hue":5.0,"blue_sat":-10.0}"#).unwrap();
        assert_eq!(legacy_cal.shadows_tint, 0.0);
        assert_eq!(legacy_cal.red_hue, 5.0);

        let cal = CalibrationSettings {
            shadows_tint: -42.5,
            red_hue: 8.0,
            blue_sat: 14.0,
            ..Default::default()
        };
        let cal_json = serde_json::to_string(&cal).unwrap();
        let cal_parsed: CalibrationSettings = serde_json::from_str(&cal_json).unwrap();
        assert_eq!(cal, cal_parsed);

        // SidecarDocument AiEnhanceRecord roundtrip & legacy JSON compatibility
        let legacy_doc: SidecarDocument = SidecarDocument::from_json("{}").unwrap();
        assert_eq!(legacy_doc.ai_enhance, AiEnhanceRecord::default());
        assert!(!legacy_doc.ai_enhance.denoise_enabled);

        let doc = SidecarDocument {
            ai_enhance: AiEnhanceRecord {
                denoise_cache_file: Some("abc123_denoise.f16".to_owned()),
                denoise_model: Some("NAFNet-RAW-v2".to_owned()),
                denoise_strength: 0.72,
                denoise_enabled: true,
                remove_cache_file: Some("abc123_remove.f16".to_owned()),
                remove_enabled: true,
                super_res_cache_file: Some("abc123_sr2x.f16".to_owned()),
                super_res_enabled: false,
            },
            ..Default::default()
        };
        let json = doc.to_json_pretty().unwrap();
        let parsed = SidecarDocument::from_json(&json).unwrap();
        assert_eq!(doc, parsed);
        assert_eq!(
            parsed.ai_enhance.denoise_model.as_deref(),
            Some("NAFNet-RAW-v2")
        );
        assert!((parsed.ai_enhance.denoise_strength - 0.72).abs() < 1e-6);
        assert!(parsed.ai_enhance.denoise_enabled);
        assert!(parsed.ai_enhance.remove_enabled);
        assert!(!parsed.ai_enhance.super_res_enabled);
    }

    #[test]
    fn local_mask_submask_invert_remove_and_raster_refine_serde() {
        let mut mask = LocalMask {
            sub_masks: vec![
                SubMask::LinearGradient {
                    start: [0.0, 0.0],
                    end: [0.0, 0.5],
                    op: MaskCombineOp::Add,
                },
                SubMask::RadialGradient {
                    center: [0.5, 0.5],
                    radius: [0.2, 0.2],
                    angle_rad: 0.0,
                    feather: 0.5,
                    invert_inner: false,
                    op: MaskCombineOp::Add,
                },
                SubMask::LuminanceRange {
                    min_luma: 0.2,
                    max_luma: 0.8,
                    feather: 0.1,
                    op: MaskCombineOp::Intersect,
                },
            ],
            ..Default::default()
        };

        assert!(!mask.is_submask_inverted(0));
        assert!(!mask.is_submask_inverted(2));
        mask.set_submask_inverted(1, true);
        assert!(!mask.is_submask_inverted(0));
        assert!(mask.is_submask_inverted(1));
        assert!(!mask.is_submask_inverted(2));

        assert!(mask.toggle_submask_inverted(2));
        assert!(mask.is_submask_inverted(2));
        assert!(!mask.toggle_submask_inverted(1));
        assert!(!mask.is_submask_inverted(1));

        // Remove index 1 -> former index 2 (inverted = true) shifts to index 1
        let removed = mask.remove_submask(1);
        assert!(matches!(removed, Some(SubMask::RadialGradient { .. })));
        assert_eq!(mask.sub_masks.len(), 2);
        assert!(!mask.is_submask_inverted(0));
        assert!(mask.is_submask_inverted(1));
        assert!(mask.remove_submask(99).is_none());

        // Serde roundtrip with raster refine + backward compatibility with legacy JSON
        mask.raster_feather = 0.65;
        mask.raster_expand = -0.35;
        let json = serde_json::to_string(&mask).unwrap();
        let parsed: LocalMask = serde_json::from_str(&json).unwrap();
        assert_eq!(mask, parsed);

        let legacy: LocalMask =
            serde_json::from_str(r#"{"id":"legacy_1","name":"Legacy","enabled":true}"#).unwrap();
        assert!(legacy.sub_mask_inverted.is_empty());
        assert_eq!(legacy.raster_feather, 0.0);
        assert_eq!(legacy.raster_expand, 0.0);
    }

    #[test]
    fn metadata_preset_apply_disk_roundtrip_and_quick_collection_serde() {
        let builtins = builtin_metadata_presets();
        assert!(builtins.len() >= 4);
        assert!(builtins.iter().any(|p| p.name == "All Rights Reserved"));
        assert!(builtins.iter().any(|p| p.name == "Editorial / Press"));

        let preset = MetadataPreset {
            id: "studio_2026".to_owned(),
            name: "Studio 2026".to_owned(),
            creator: "Jane Doe".to_owned(),
            copyright: "© 2026 Jane Doe Studio".to_owned(),
            caption_prefix: "[Studio]".to_owned(),
            keywords: vec![
                "Portrait".to_owned(),
                "studio".to_owned(),
                "  editorial ".to_owned(),
            ],
        };

        let mut curation = PhotoCuration {
            caption: Some("Key light test".to_owned()),
            keywords: vec!["portrait".to_owned(), "raw".to_owned()],
            ..Default::default()
        };
        preset.apply_to(&mut curation);
        assert_eq!(curation.creator.as_deref(), Some("Jane Doe"));
        assert_eq!(
            curation.copyright.as_deref(),
            Some("© 2026 Jane Doe Studio")
        );
        assert_eq!(curation.caption.as_deref(), Some("[Studio] Key light test"));
        // Case-insensitive keyword dedup: "Portrait" skipped because "portrait" already exists
        assert_eq!(
            curation.keywords,
            vec!["portrait", "raw", "studio", "editorial"]
        );

        // Applying again should not duplicate prefix or keywords
        preset.apply_to(&mut curation);
        assert_eq!(curation.caption.as_deref(), Some("[Studio] Key light test"));
        assert_eq!(
            curation.keywords,
            vec!["portrait", "raw", "studio", "editorial"]
        );

        // Empty caption gets prefix directly
        let mut empty_cur = PhotoCuration::default();
        preset.apply_to(&mut empty_cur);
        assert_eq!(empty_cur.caption.as_deref(), Some("[Studio]"));

        // Quick collection flag serde roundtrip & legacy default false
        curation.in_quick_collection = true;
        let cur_json = serde_json::to_string(&curation).unwrap();
        let cur_parsed: PhotoCuration = serde_json::from_str(&cur_json).unwrap();
        assert_eq!(curation, cur_parsed);
        assert!(cur_parsed.in_quick_collection);

        let legacy_cur: PhotoCuration = serde_json::from_str(r#"{"rating":3}"#).unwrap();
        assert!(!legacy_cur.in_quick_collection);
        assert_eq!(legacy_cur.creator, None);
        assert_eq!(legacy_cur.copyright, None);

        // Disk save/load roundtrip
        let tmp_dir =
            std::env::temp_dir().join(format!("rawr_meta_presets_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let saved_path = save_user_metadata_preset(&tmp_dir, &preset).unwrap();
        assert!(saved_path.is_file());

        let loaded = load_user_metadata_presets(&tmp_dir);
        assert_eq!(loaded, vec![preset]);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
