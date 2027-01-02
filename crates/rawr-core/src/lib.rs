//! Core domain types for `rawr`: non-destructive edit recipes, local masks,
//! curation sidecar documents, presets, sensor CFA descriptors, and coalescing history.

pub mod catalog_types;
mod color_anchors;
pub mod compose;
pub mod masks;
pub mod optics_meta;
pub mod presets;
pub mod recipe;
pub mod relight;
pub mod retouch;

pub use catalog_types::*;
pub use color_anchors::{ColorAnchor, MAX_COLOR_ANCHORS};
pub use compose::*;
pub use masks::*;
pub use optics_meta::*;
pub use presets::*;
pub use recipe::*;
pub use relight::*;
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
    if next.color_anchors != prev.color_anchors {
        changes.push("Color Anchors".to_owned());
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
    if next.relight != prev.relight {
        changes.push("3D Relighting".to_owned());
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
        1 => changes.pop().unwrap_or_else(|| "Develop Edit".to_owned()),
        _ => "Preset / Multi-Adjust".to_owned(),
    }
}

#[cfg(test)]
mod tests;
