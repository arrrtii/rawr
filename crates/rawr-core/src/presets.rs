//! Built-in curated look presets, user preset persistence, `.xmp` & `.lrtemplate`
//! preset pack import, and strength-scaled preset application.

use crate::catalog_types::CopySyncMask;
use crate::recipe::{
    BwSettings, CalibrationSettings, CameraProfileId, ColorGradingSettings, ColorWheel, EditRecipe,
    EffectsSettings, HslSettings, ToneCurveSettings, ToneMapper,
};
use flate2::read::DeflateDecoder;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub id: String,
    pub name: String,
    pub category: String,
    pub built_in: bool,
    pub recipe: EditRecipe,
    pub mask: CopySyncMask,
}

impl Preset {
    pub fn apply_to(&self, target: &mut EditRecipe) {
        self.apply_to_with_amount(target, 1.0);
    }

    /// Returns a copy of this preset's [`EditRecipe`] with continuous develop adjustments
    /// scaled by `amount` (clamped to `0.0..=2.0`, corresponding to `0%..=200%` strength).
    pub fn scaled_recipe(&self, amount: f32) -> EditRecipe {
        let amount = if amount.is_finite() {
            amount.clamp(0.0, 2.0)
        } else {
            1.0
        };

        if (amount - 1.0).abs() <= 1e-6 {
            return self.recipe.clone();
        }

        let mut scaled = self.recipe.clone();

        // Light
        scaled.exposure = (scaled.exposure * amount).clamp(-5.0, 5.0);
        scaled.contrast = (scaled.contrast * amount).clamp(-100.0, 100.0);
        scaled.highlights = (scaled.highlights * amount).clamp(-100.0, 100.0);
        scaled.shadows = (scaled.shadows * amount).clamp(-100.0, 100.0);
        scaled.whites = (scaled.whites * amount).clamp(-100.0, 100.0);
        scaled.blacks = (scaled.blacks * amount).clamp(-100.0, 100.0);

        // Presence
        scaled.texture = (scaled.texture * amount).clamp(-100.0, 100.0);
        scaled.clarity = (scaled.clarity * amount).clamp(-100.0, 100.0);
        scaled.dehaze = (scaled.dehaze * amount).clamp(-100.0, 100.0);
        scaled.vibrance = (scaled.vibrance * amount).clamp(-100.0, 100.0);
        scaled.saturation = (scaled.saturation * amount).clamp(-100.0, 100.0);

        // White Balance
        scaled.temperature = (scaled.temperature * amount).clamp(-100.0, 100.0);
        scaled.tint = (scaled.tint * amount).clamp(-100.0, 100.0);

        // Tone Curve (parametric + point curves around identity diagonal y = x)
        scaled.tone_curve.parametric_highlights =
            (scaled.tone_curve.parametric_highlights * amount).clamp(-100.0, 100.0);
        scaled.tone_curve.parametric_lights =
            (scaled.tone_curve.parametric_lights * amount).clamp(-100.0, 100.0);
        scaled.tone_curve.parametric_darks =
            (scaled.tone_curve.parametric_darks * amount).clamp(-100.0, 100.0);
        scaled.tone_curve.parametric_shadows =
            (scaled.tone_curve.parametric_shadows * amount).clamp(-100.0, 100.0);
        scale_curve_points(&mut scaled.tone_curve.master_points, amount);
        scale_curve_points(&mut scaled.tone_curve.red_points, amount);
        scale_curve_points(&mut scaled.tone_curve.green_points, amount);
        scale_curve_points(&mut scaled.tone_curve.blue_points, amount);

        // HSL (24 sliders)
        for idx in 0..8 {
            scaled.hsl.hue[idx] = (scaled.hsl.hue[idx] * amount).clamp(-100.0, 100.0);
            scaled.hsl.saturation[idx] = (scaled.hsl.saturation[idx] * amount).clamp(-100.0, 100.0);
            scaled.hsl.luminance[idx] = (scaled.hsl.luminance[idx] * amount).clamp(-100.0, 100.0);
        }

        // Point Color swatches
        for swatch in &mut scaled.point_colors {
            swatch.hue_shift = (swatch.hue_shift * amount).clamp(-100.0, 100.0);
            swatch.sat_shift = (swatch.sat_shift * amount).clamp(-100.0, 100.0);
            swatch.luma_shift = (swatch.luma_shift * amount).clamp(-100.0, 100.0);
        }

        // Lens Blur amount
        scaled.lens_blur.blur_amount = (scaled.lens_blur.blur_amount * amount).clamp(0.0, 100.0);

        // Color Grading (preserve hue_deg, scale sat/lum, blend around 50.0, scale balance)
        scale_color_wheel(&mut scaled.color_grading.shadows, amount);
        scale_color_wheel(&mut scaled.color_grading.midtones, amount);
        scale_color_wheel(&mut scaled.color_grading.highlights, amount);
        scaled.color_grading.blending =
            (50.0 + (scaled.color_grading.blending - 50.0) * amount).clamp(0.0, 100.0);
        scaled.color_grading.balance = (scaled.color_grading.balance * amount).clamp(-100.0, 100.0);

        // B&W (preserve enabled flag, scale 8-band mix)
        for band in &mut scaled.bw.mix {
            *band = (*band * amount).clamp(-100.0, 100.0);
        }

        // Detail (scale amounts, preserve radius/detail/masking)
        scaled.detail.sharpen_amount = (scaled.detail.sharpen_amount * amount).clamp(0.0, 150.0);
        scaled.detail.denoise_luma = (scaled.detail.denoise_luma * amount).clamp(0.0, 100.0);
        scaled.detail.denoise_chroma = (scaled.detail.denoise_chroma * amount).clamp(0.0, 100.0);

        // Effects (scale amounts, preserve midpoint/feather/grain_size)
        scaled.effects.vignette_amount =
            (scaled.effects.vignette_amount * amount).clamp(-100.0, 100.0);
        scaled.effects.grain_amount = (scaled.effects.grain_amount * amount).clamp(0.0, 100.0);

        // Calibration (Shadows tint + 6 primary sliders)
        scaled.calibration.shadows_tint =
            (scaled.calibration.shadows_tint * amount).clamp(-100.0, 100.0);
        scaled.calibration.red_hue = (scaled.calibration.red_hue * amount).clamp(-100.0, 100.0);
        scaled.calibration.red_sat = (scaled.calibration.red_sat * amount).clamp(-100.0, 100.0);
        scaled.calibration.green_hue = (scaled.calibration.green_hue * amount).clamp(-100.0, 100.0);
        scaled.calibration.green_sat = (scaled.calibration.green_sat * amount).clamp(-100.0, 100.0);
        scaled.calibration.blue_hue = (scaled.calibration.blue_hue * amount).clamp(-100.0, 100.0);
        scaled.calibration.blue_sat = (scaled.calibration.blue_sat * amount).clamp(-100.0, 100.0);

        scaled
    }

    /// Applies this preset selectively onto `target` with strength `amount` (`0.0..=2.0`).
    /// When `amount <= 1e-4`, `target` is left unchanged.
    pub fn apply_to_with_amount(&self, target: &mut EditRecipe, amount: f32) {
        let amount = if amount.is_finite() {
            amount.clamp(0.0, 2.0)
        } else {
            1.0
        };
        if amount <= 1e-4 {
            return;
        }
        let scaled = self.scaled_recipe(amount);
        target.apply_selective(&scaled, &self.mask);
    }
}

fn scale_curve_points(points: &mut [[f32; 2]], amount: f32) {
    for pt in points {
        let x = pt[0];
        let y = pt[1];
        pt[1] = (x + (y - x) * amount).clamp(0.0, 1.0);
    }
}

fn scale_color_wheel(wheel: &mut ColorWheel, amount: f32) {
    wheel.saturation = (wheel.saturation * amount).clamp(0.0, 100.0);
    wheel.luminance = (wheel.luminance * amount).clamp(-100.0, 100.0);
}

/// Curated out-of-the-box looks showcasing `rawr`'s AgX, OKLab HSL, Color Grading, and Grain.
pub fn builtin_presets() -> Vec<Preset> {
    let look_mask = CopySyncMask {
        white_balance: false,
        geometry: false,
        optics: false,
        masks: false,
        ..CopySyncMask::default()
    };

    vec![
        Preset {
            id: "builtin_natural_agx".to_owned(),
            name: "Natural Filmic".to_owned(),
            category: "Starter".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                contrast: 8.0,
                vibrance: 10.0,
                ..Default::default()
            },
            mask: look_mask,
        },
        Preset {
            id: "builtin_portra_warm".to_owned(),
            name: "Warm Film (Portra-style)".to_owned(),
            category: "Film".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                temperature: 10.0,
                tint: 3.0,
                contrast: 10.0,
                highlights: -25.0,
                shadows: 20.0,
                blacks: 8.0,
                vibrance: 12.0,
                saturation: -5.0,
                tone_curve: ToneCurveSettings {
                    master_points: vec![[0.0, 0.03], [0.25, 0.23], [0.75, 0.77], [1.0, 0.98]],
                    ..Default::default()
                },
                hsl: HslSettings {
                    hue: [5.0, -4.0, -8.0, -15.0, 0.0, -6.0, 0.0, 0.0],
                    saturation: [0.0, 8.0, -12.0, -25.0, -10.0, -15.0, -10.0, 0.0],
                    luminance: [0.0, 10.0, 6.0, -8.0, 0.0, 5.0, 0.0, 0.0],
                },
                color_grading: ColorGradingSettings {
                    shadows: ColorWheel {
                        hue_deg: 205.0,
                        saturation: 12.0,
                        luminance: 0.0,
                    },
                    highlights: ColorWheel {
                        hue_deg: 42.0,
                        saturation: 16.0,
                        luminance: 0.0,
                    },
                    ..Default::default()
                },
                effects: EffectsSettings {
                    grain_amount: 16.0,
                    grain_size: 28.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: CopySyncMask {
                white_balance: true,
                ..look_mask
            },
        },
        Preset {
            id: "builtin_classic_chrome".to_owned(),
            name: "Classic Documentary".to_owned(),
            category: "Film".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                contrast: 22.0,
                highlights: -20.0,
                shadows: -12.0,
                clarity: 12.0,
                vibrance: -10.0,
                saturation: -16.0,
                hsl: HslSettings {
                    hue: [4.0, -5.0, -6.0, -18.0, -12.0, -14.0, 0.0, 0.0],
                    saturation: [-8.0, -10.0, -22.0, -32.0, -18.0, -24.0, -18.0, -12.0],
                    luminance: [-6.0, 4.0, 0.0, -12.0, -6.0, -14.0, 0.0, 0.0],
                },
                color_grading: ColorGradingSettings {
                    shadows: ColorWheel {
                        hue_deg: 195.0,
                        saturation: 14.0,
                        luminance: -4.0,
                    },
                    highlights: ColorWheel {
                        hue_deg: 48.0,
                        saturation: 10.0,
                        luminance: 0.0,
                    },
                    ..Default::default()
                },
                calibration: CalibrationSettings {
                    red_hue: 6.0,
                    blue_hue: -10.0,
                    blue_sat: -8.0,
                    ..Default::default()
                },
                effects: EffectsSettings {
                    vignette_amount: -14.0,
                    grain_amount: 12.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: look_mask,
        },
        Preset {
            id: "builtin_crisp_landscape".to_owned(),
            name: "Crisp Landscape".to_owned(),
            category: "Landscape".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::Sigmoid,
                contrast: 16.0,
                highlights: -42.0,
                shadows: 36.0,
                whites: 15.0,
                blacks: -12.0,
                texture: 18.0,
                clarity: 16.0,
                dehaze: 14.0,
                vibrance: 22.0,
                ..Default::default()
            },
            mask: look_mask,
        },
        Preset {
            id: "builtin_silver_bw".to_owned(),
            name: "Silver Gelatin B&W".to_owned(),
            category: "Monochrome".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                contrast: 28.0,
                highlights: -18.0,
                shadows: -8.0,
                whites: 18.0,
                blacks: -16.0,
                clarity: 18.0,
                bw: BwSettings {
                    enabled: true,
                    mix: [12.0, 18.0, 8.0, -10.0, -18.0, -32.0, -15.0, 0.0],
                },
                effects: EffectsSettings {
                    vignette_amount: -18.0,
                    grain_amount: 22.0,
                    grain_size: 32.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: look_mask,
        },
    ]
}

// ── User Preset Persistence ─────────────────────────────────────────────────

/// Converts an arbitrary string into a safe lowercase ASCII slug.
fn slugify_ascii(input: &str) -> String {
    let mut slug = String::with_capacity(input.len().min(96));
    let mut prev_sep = false;

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if ch == '-' || ch == '_' {
            if !slug.is_empty() && !prev_sep {
                slug.push(ch);
                prev_sep = true;
            }
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 96 {
            break;
        }
    }

    let trimmed = slug.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() {
        "preset".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Returns a sanitized safe ASCII filename ending in `.rawrpreset.json` for a user preset ID.
pub fn user_preset_filename(id: &str) -> String {
    format!("{}.rawrpreset.json", slugify_ascii(id))
}

/// Saves a user preset as pretty-printed JSON inside `presets_dir` using atomic temp-file write + rename.
pub fn save_user_preset(presets_dir: &Path, preset: &Preset) -> io::Result<PathBuf> {
    fs::create_dir_all(presets_dir)?;

    let mut to_save = preset.clone();
    to_save.built_in = false;

    let json = serde_json::to_string_pretty(&to_save)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let filename = user_preset_filename(&to_save.id);
    let final_path = presets_dir.join(&filename);
    crate::catalog_types::atomic_write_bytes(&final_path, json.as_bytes())?;

    Ok(final_path)
}

fn is_preset_json_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    !lower.starts_with('.') && (lower.ends_with(".rawrpreset.json") || lower.ends_with(".json"))
}

/// Loads all user presets (`*.rawrpreset.json` / `*.json`) from `presets_dir`, sorted by
/// category then name. Unreadable or malformed files are ignored gracefully, and `built_in`
/// is always forced to `false`.
pub fn load_user_presets(presets_dir: &Path) -> Vec<Preset> {
    let Ok(entries) = fs::read_dir(presets_dir) else {
        return Vec::new();
    };

    let mut presets = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || !is_preset_json_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut preset) = serde_json::from_str::<Preset>(&raw) else {
            continue;
        };
        preset.built_in = false;
        presets.push(preset);
    }

    presets.sort_by(|a, b| {
        a.category
            .to_ascii_lowercase()
            .cmp(&b.category.to_ascii_lowercase())
            .then_with(|| a.category.cmp(&b.category))
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.id.cmp(&b.id))
    });

    presets
}

/// Deletes any user preset file in `presets_dir` matching `preset_id`.
/// Returns `Ok(true)` if a matching file was deleted, `Ok(false)` if none was found.
pub fn delete_user_preset(presets_dir: &Path, preset_id: &str) -> io::Result<bool> {
    if !presets_dir.exists() {
        return Ok(false);
    }

    let mut deleted = false;
    for entry in fs::read_dir(presets_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() || !is_preset_json_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(preset) = serde_json::from_str::<Preset>(&raw) else {
            continue;
        };
        if preset.id == preset_id {
            fs::remove_file(&path)?;
            deleted = true;
        }
    }

    Ok(deleted)
}

/// Returns built-in presets followed by all user presets loaded from `presets_dir`.
pub fn all_presets(presets_dir: &Path) -> Vec<Preset> {
    let mut presets = builtin_presets();
    presets.extend(load_user_presets(presets_dir));
    presets
}

// ── Shared CRS Develop Parameter Mapper ─────────────────────────────────────

const XMP_BAND_SUFFIXES: [&str; 8] = [
    "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta",
];

trait CrsParamSource {
    fn get_f32(&self, key: &str) -> Option<f32>;
    fn get_bool(&self, key: &str) -> Option<bool>;
    fn get_str(&self, key: &str) -> Option<String>;
    fn get_curve(&self, key: &str) -> Option<Vec<[f32; 2]>>;
}

/// Normalizes CRS `0..=255` curve points into sorted, deduplicated `[0.0, 1.0]` control points.
/// Deduplicates identical `x` values keeping the latest occurrence, and requires at least 2 points.
fn normalize_curve_points(raw_points: Vec<[f32; 2]>) -> Option<Vec<[f32; 2]>> {
    let mut pts: Vec<[f32; 2]> = raw_points
        .into_iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .map(|[x, y]| [(x / 255.0).clamp(0.0, 1.0), (y / 255.0).clamp(0.0, 1.0)])
        .collect();

    // Rust's `sort_by` is stable, so identical `x` values keep their original order.
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

    let mut deduped: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for pt in pts {
        if let Some(last) = deduped.last_mut()
            && (last[0] - pt[0]).abs() <= 1e-6
        {
            *last = pt;
        } else {
            deduped.push(pt);
        }
    }

    (deduped.len() >= 2).then_some(deduped)
}

fn parse_curve_pair_str(text: &str) -> Option<[f32; 2]> {
    let mut parts = text.split(',');
    let x = parts.next()?.trim().parse::<f32>().ok()?;
    let y = parts.next()?.trim().parse::<f32>().ok()?;
    if parts.next().is_some() || !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some([x, y])
}

/// Maps all supported CRS Develop parameters from `src` into `(EditRecipe, CopySyncMask)`.
fn map_crs_develop_params<S: CrsParamSource>(src: &S) -> (EditRecipe, CopySyncMask) {
    let mut recipe = EditRecipe::default();
    let mut mask = CopySyncMask::all_disabled();

    // Exposure & Tone (Light) — with legacy PV2003/2010 fallbacks for Exposure/Contrast
    if let Some(v) = src
        .get_f32("Exposure2012")
        .or_else(|| src.get_f32("Exposure"))
    {
        recipe.exposure = v.clamp(-5.0, 5.0);
        mask.light = true;
    }
    if let Some(v) = src
        .get_f32("Contrast2012")
        .or_else(|| src.get_f32("Contrast"))
    {
        recipe.contrast = v.clamp(-100.0, 100.0);
        mask.light = true;
    }
    if let Some(v) = src.get_f32("Highlights2012") {
        recipe.highlights = v.clamp(-100.0, 100.0);
        mask.light = true;
    }
    if let Some(v) = src.get_f32("Shadows2012") {
        recipe.shadows = v.clamp(-100.0, 100.0);
        mask.light = true;
    }
    if let Some(v) = src.get_f32("Whites2012") {
        recipe.whites = v.clamp(-100.0, 100.0);
        mask.light = true;
    }
    if let Some(v) = src.get_f32("Blacks2012") {
        recipe.blacks = v.clamp(-100.0, 100.0);
        mask.light = true;
    }
    if let Some(b) = src.get_bool("HDREditMode") {
        recipe.hdr_edit = b;
        mask.light = true;
    }

    // Presence — with legacy fallback for Clarity
    if let Some(v) = src.get_f32("Texture") {
        recipe.texture = v.clamp(-100.0, 100.0);
        mask.presence = true;
    }
    if let Some(v) = src
        .get_f32("Clarity2012")
        .or_else(|| src.get_f32("Clarity"))
    {
        recipe.clarity = v.clamp(-100.0, 100.0);
        mask.presence = true;
    }
    if let Some(v) = src.get_f32("Dehaze") {
        recipe.dehaze = v.clamp(-100.0, 100.0);
        mask.presence = true;
    }
    if let Some(v) = src.get_f32("Vibrance") {
        recipe.vibrance = v.clamp(-100.0, 100.0);
        mask.presence = true;
    }
    if let Some(v) = src.get_f32("Saturation") {
        recipe.saturation = v.clamp(-100.0, 100.0);
        mask.presence = true;
    }

    // White Balance (only enable mask.white_balance when WB tags are actually present)
    if let Some(v) = src.get_f32("IncrementalTemperature") {
        recipe.temperature = v.clamp(-100.0, 100.0);
        mask.white_balance = true;
    } else if let Some(v) = src.get_f32("Temperature") {
        if (2000.0..=50000.0).contains(&v) {
            recipe.temperature = ((v - 5500.0) / 45.0).clamp(-100.0, 100.0);
            mask.white_balance = true;
        } else if (-100.0..=100.0).contains(&v) {
            recipe.temperature = v;
            mask.white_balance = true;
        }
    }

    if let Some(v) = src.get_f32("IncrementalTint") {
        recipe.tint = v.clamp(-100.0, 100.0);
        mask.white_balance = true;
    } else if let Some(v) = src.get_f32("Tint") {
        recipe.tint = v.clamp(-100.0, 100.0);
        mask.white_balance = true;
    }

    // Parametric Tone Curve
    if let Some(v) = src.get_f32("ParametricHighlights") {
        recipe.tone_curve.parametric_highlights = v.clamp(-100.0, 100.0);
        mask.tone_curve = true;
    }
    if let Some(v) = src.get_f32("ParametricLights") {
        recipe.tone_curve.parametric_lights = v.clamp(-100.0, 100.0);
        mask.tone_curve = true;
    }
    if let Some(v) = src.get_f32("ParametricDarks") {
        recipe.tone_curve.parametric_darks = v.clamp(-100.0, 100.0);
        mask.tone_curve = true;
    }
    if let Some(v) = src.get_f32("ParametricShadows") {
        recipe.tone_curve.parametric_shadows = v.clamp(-100.0, 100.0);
        mask.tone_curve = true;
    }

    // Point Tone Curves (Master PV2012 with legacy ToneCurve fallback + RGB channels)
    if let Some(pts) = src
        .get_curve("ToneCurvePV2012")
        .or_else(|| src.get_curve("ToneCurve"))
    {
        recipe.tone_curve.master_points = pts;
        mask.tone_curve = true;
    }
    if let Some(pts) = src.get_curve("ToneCurvePV2012Red") {
        recipe.tone_curve.red_points = pts;
        mask.tone_curve = true;
    }
    if let Some(pts) = src.get_curve("ToneCurvePV2012Green") {
        recipe.tone_curve.green_points = pts;
        mask.tone_curve = true;
    }
    if let Some(pts) = src.get_curve("ToneCurvePV2012Blue") {
        recipe.tone_curve.blue_points = pts;
        mask.tone_curve = true;
    }

    // 3-Way Color Grading & Legacy Split Toning fallback
    if let Some(v) = src
        .get_f32("ColorGradeShadowHue")
        .or_else(|| src.get_f32("SplitToningShadowHue"))
    {
        recipe.color_grading.shadows.hue_deg = v.rem_euclid(360.0);
        mask.color_grading = true;
    }
    if let Some(v) = src
        .get_f32("ColorGradeShadowSat")
        .or_else(|| src.get_f32("SplitToningShadowSaturation"))
    {
        recipe.color_grading.shadows.saturation = v.clamp(0.0, 100.0);
        mask.color_grading = true;
    }
    if let Some(v) = src.get_f32("ColorGradeShadowLum") {
        recipe.color_grading.shadows.luminance = v.clamp(-100.0, 100.0);
        mask.color_grading = true;
    }

    let mut midtone_set = false;
    if let Some(v) = src.get_f32("ColorGradeMidtoneHue") {
        recipe.color_grading.midtones.hue_deg = v.rem_euclid(360.0);
        midtone_set = true;
        mask.color_grading = true;
    }
    if let Some(v) = src.get_f32("ColorGradeMidtoneSat") {
        recipe.color_grading.midtones.saturation = v.clamp(0.0, 100.0);
        midtone_set = true;
        mask.color_grading = true;
    }
    if let Some(v) = src.get_f32("ColorGradeMidtoneLum") {
        recipe.color_grading.midtones.luminance = v.clamp(-100.0, 100.0);
        midtone_set = true;
        mask.color_grading = true;
    }

    if !midtone_set {
        if let Some(v) = src.get_f32("ColorGradeGlobalHue") {
            recipe.color_grading.midtones.hue_deg = v.rem_euclid(360.0);
            mask.color_grading = true;
        }
        if let Some(v) = src.get_f32("ColorGradeGlobalSat") {
            recipe.color_grading.midtones.saturation = v.clamp(0.0, 100.0);
            mask.color_grading = true;
        }
        if let Some(v) = src.get_f32("ColorGradeGlobalLum") {
            recipe.color_grading.midtones.luminance = v.clamp(-100.0, 100.0);
            mask.color_grading = true;
        }
    }

    if let Some(v) = src
        .get_f32("ColorGradeHighlightHue")
        .or_else(|| src.get_f32("SplitToningHighlightHue"))
    {
        recipe.color_grading.highlights.hue_deg = v.rem_euclid(360.0);
        mask.color_grading = true;
    }
    if let Some(v) = src
        .get_f32("ColorGradeHighlightSat")
        .or_else(|| src.get_f32("SplitToningHighlightSaturation"))
    {
        recipe.color_grading.highlights.saturation = v.clamp(0.0, 100.0);
        mask.color_grading = true;
    }
    if let Some(v) = src.get_f32("ColorGradeHighlightLum") {
        recipe.color_grading.highlights.luminance = v.clamp(-100.0, 100.0);
        mask.color_grading = true;
    }

    if let Some(v) = src.get_f32("ColorGradeBlending") {
        recipe.color_grading.blending = v.clamp(0.0, 100.0);
        mask.color_grading = true;
    }
    if let Some(v) = src
        .get_f32("ColorGradeBalance")
        .or_else(|| src.get_f32("SplitToningBalance"))
    {
        recipe.color_grading.balance = v.clamp(-100.0, 100.0);
        mask.color_grading = true;
    }

    // B&W Conversion & 8-band Gray Mixer
    if let Some(b) = src.get_bool("ConvertToGrayscale") {
        recipe.bw.enabled = b;
        mask.bw = true;
    }
    for (idx, suffix) in XMP_BAND_SUFFIXES.iter().enumerate() {
        let key = format!("GrayMixer{suffix}");
        if let Some(v) = src.get_f32(&key) {
            recipe.bw.mix[idx] = v.clamp(-100.0, 100.0);
            mask.bw = true;
        }
    }

    // HSL 8-band adjustments
    for (idx, suffix) in XMP_BAND_SUFFIXES.iter().enumerate() {
        let hue_key = format!("HueAdjustment{suffix}");
        if let Some(v) = src.get_f32(&hue_key) {
            recipe.hsl.hue[idx] = v.clamp(-100.0, 100.0);
            mask.hsl = true;
        }
        let sat_key = format!("SaturationAdjustment{suffix}");
        if let Some(v) = src.get_f32(&sat_key) {
            recipe.hsl.saturation[idx] = v.clamp(-100.0, 100.0);
            mask.hsl = true;
        }
        let lum_key = format!("LuminanceAdjustment{suffix}");
        if let Some(v) = src.get_f32(&lum_key) {
            recipe.hsl.luminance[idx] = v.clamp(-100.0, 100.0);
            mask.hsl = true;
        }
    }

    // Detail (Sharpening & Noise Reduction)
    if let Some(v) = src.get_f32("Sharpness") {
        recipe.detail.sharpen_amount = v.clamp(0.0, 150.0);
        mask.detail = true;
    }
    if let Some(v) = src.get_f32("SharpenRadius") {
        recipe.detail.sharpen_radius = v.clamp(0.5, 3.0);
        mask.detail = true;
    }
    if let Some(v) = src.get_f32("SharpenDetail") {
        recipe.detail.sharpen_detail = v.clamp(0.0, 100.0);
        mask.detail = true;
    }
    if let Some(v) = src.get_f32("SharpenEdgeMasking") {
        recipe.detail.sharpen_masking = v.clamp(0.0, 100.0);
        mask.detail = true;
    }
    if let Some(v) = src.get_f32("LuminanceSmoothing") {
        recipe.detail.denoise_luma = v.clamp(0.0, 100.0);
        mask.detail = true;
    }
    if let Some(v) = src.get_f32("ColorNoiseReduction") {
        recipe.detail.denoise_chroma = v.clamp(0.0, 100.0);
        mask.detail = true;
    }

    // Effects (Vignette & Grain)
    if let Some(v) = src.get_f32("PostCropVignetteAmount") {
        recipe.effects.vignette_amount = v.clamp(-100.0, 100.0);
        mask.effects = true;
    }
    if let Some(v) = src.get_f32("PostCropVignetteMidpoint") {
        recipe.effects.vignette_midpoint = v.clamp(0.0, 100.0);
        mask.effects = true;
    }
    if let Some(v) = src.get_f32("PostCropVignetteFeather") {
        recipe.effects.vignette_feather = v.clamp(0.0, 100.0);
        mask.effects = true;
    }
    if let Some(v) = src.get_f32("GrainAmount") {
        recipe.effects.grain_amount = v.clamp(0.0, 100.0);
        mask.effects = true;
    }
    if let Some(v) = src.get_f32("GrainSize") {
        recipe.effects.grain_size = v.clamp(0.0, 100.0);
        mask.effects = true;
    }

    // Camera Profile
    if let Some(profile_name) = src.get_str("CameraProfile")
        && let Some(profile) = CameraProfileId::from_xmp_name(&profile_name)
    {
        recipe.camera_profile = profile;
        mask.profile = true;
    }

    // Camera Calibration
    if let Some(v) = src.get_f32("ShadowTint") {
        recipe.calibration.shadows_tint = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }
    if let Some(v) = src.get_f32("RedHue") {
        recipe.calibration.red_hue = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }
    if let Some(v) = src.get_f32("RedSaturation") {
        recipe.calibration.red_sat = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }
    if let Some(v) = src.get_f32("GreenHue") {
        recipe.calibration.green_hue = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }
    if let Some(v) = src.get_f32("GreenSaturation") {
        recipe.calibration.green_sat = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }
    if let Some(v) = src.get_f32("BlueHue") {
        recipe.calibration.blue_hue = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }
    if let Some(v) = src.get_f32("BlueSaturation") {
        recipe.calibration.blue_sat = v.clamp(-100.0, 100.0);
        mask.calibration = true;
    }

    // Geometry, masks, and optics remain disabled by default for imported look presets.
    mask.geometry = false;
    mask.masks = false;
    mask.optics = false;

    (recipe, mask)
}

// ── Industry-Standard CRS `.xmp` Preset Import ──────────────────────────────

struct XmpParamSource<'a>(&'a str);

impl CrsParamSource for XmpParamSource<'_> {
    fn get_f32(&self, key: &str) -> Option<f32> {
        get_crs_f32(self.0, key)
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        get_crs_bool(self.0, key)
    }

    fn get_str(&self, key: &str) -> Option<String> {
        get_crs_str(self.0, key)
    }

    fn get_curve(&self, key: &str) -> Option<Vec<[f32; 2]>> {
        let body = extract_crs_element_body(self.0, key)?;
        let raw_pts: Vec<[f32; 2]> = extract_all_rdf_li(body)
            .into_iter()
            .filter_map(|item| parse_curve_pair_str(&unescape_xml(item.trim())))
            .collect();
        normalize_curve_points(raw_pts)
    }
}

/// Parses an XMP develop preset XML string into a [`Preset`].
pub fn parse_xmp_preset(xml: &str, fallback_name: &str) -> Result<Preset, String> {
    let trimmed = xml.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty()
        || !trimmed.contains('<')
        || !trimmed.contains('>')
        || (!trimmed.contains("crs:") && !trimmed.contains("camera-raw-settings"))
    {
        return Err("Input does not look like an XMP develop preset".to_owned());
    }

    let look_body = extract_crs_element_body(trimmed, "Look");
    let top_level_xml = if look_body.is_some() {
        strip_crs_element(trimmed, "Look")
    } else {
        Cow::Borrowed(trimmed)
    };

    let look_name = look_body
        .and_then(|look| get_crs_str(look, "Name"))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let name = get_crs_str(&top_level_xml, "Name")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or(look_name)
        .or_else(|| {
            let fb = fallback_name.trim();
            if fb.is_empty() {
                None
            } else {
                Some(fb.to_owned())
            }
        })
        .unwrap_or_else(|| "Imported Preset".to_owned());

    let category = get_crs_str(&top_level_xml, "Group")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Imported XMP".to_owned());

    let id = format!("xmp_{}", slugify_ascii(&name));
    let mask_group_body = extract_crs_element_body(trimmed, "MaskGroupBasedCorrections");
    let top_level_xml = if mask_group_body.is_some() {
        Cow::Owned(strip_crs_element(&top_level_xml, "MaskGroupBasedCorrections").into_owned())
    } else {
        top_level_xml
    };

    let (mut recipe, mut mask) = map_crs_develop_params(&XmpParamSource(&top_level_xml));

    if let Some(body) = mask_group_body {
        let parsed_masks = parse_xmp_mask_group_corrections(body);
        if !parsed_masks.is_empty() {
            recipe.masks = parsed_masks;
            mask.masks = true;
        }
    }

    // Gracefully honor `crs:Look` metadata (e.g. `<rdf:Description crs:Name="..." crs:Amount="..." crs:ConvertToGrayscale="True">`).
    if let Some(look) = look_body {
        let look_amount = get_crs_f32(look, "Amount").unwrap_or(1.0);
        if look_amount > 1e-4
            && get_crs_bool(&top_level_xml, "ConvertToGrayscale").is_none()
            && get_crs_bool(look, "ConvertToGrayscale") == Some(true)
        {
            recipe.bw.enabled = true;
            mask.bw = true;
        }
    }

    Ok(Preset {
        id,
        name,
        category,
        built_in: false,
        recipe,
        mask,
    })
}

/// Removes the first `<crs:<key> ...>...</crs:<key>>` element from `xml` so top-level
/// metadata and Develop attributes are not shadowed by nested blocks such as `<crs:Look>`.
fn strip_crs_element<'a>(xml: &'a str, key: &str) -> Cow<'a, str> {
    let open_prefix = format!("<crs:{key}");
    let close_tag = format!("</crs:{key}>");
    let mut offset = 0;

    while let Some(rel) = xml[offset..].find(&open_prefix) {
        let start = offset + rel;
        let after_name = start + open_prefix.len();
        let Some(next_char) = xml[after_name..].chars().next() else {
            break;
        };
        offset = after_name;

        if next_char != '>' && !next_char.is_ascii_whitespace() && next_char != '/' {
            continue;
        }
        let Some(open_end_rel) = xml[after_name..].find('>') else {
            break;
        };
        let open_tag_slice = &xml[after_name..after_name + open_end_rel];
        if open_tag_slice.trim_end().ends_with('/') {
            let end = after_name + open_end_rel + 1;
            let mut stripped = String::with_capacity(xml.len() - (end - start));
            stripped.push_str(&xml[..start]);
            stripped.push_str(&xml[end..]);
            return Cow::Owned(stripped);
        }

        let body_start = after_name + open_end_rel + 1;
        let Some(body_end_rel) = xml[body_start..].find(&close_tag) else {
            break;
        };
        let end = body_start + body_end_rel + close_tag.len();
        let mut stripped = String::with_capacity(xml.len() - (end - start));
        stripped.push_str(&xml[..start]);
        stripped.push_str(&xml[end..]);
        return Cow::Owned(stripped);
    }

    Cow::Borrowed(xml)
}

/// Parses industry-standard `crs:*` develop settings from a photo `.xmp`
/// sidecar string into an [`EditRecipe`].
///
/// Returns `Some(recipe)` when `crs:HasSettings="True"` or any recognized `crs:*` develop tag
/// (sliders, calibration, profile, HSL, B&W, curves, color grading, or crop) is present;
/// returns `None` for curation-only or non-XMP inputs.
pub fn parse_xmp_develop_recipe(xml: &str) -> Option<EditRecipe> {
    let trimmed = xml.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty()
        || !trimmed.contains('<')
        || !trimmed.contains('>')
        || (!trimmed.contains("crs:") && !trimmed.contains("camera-raw-settings"))
    {
        return None;
    }

    let look_body = extract_crs_element_body(trimmed, "Look");
    let top_level_xml = if look_body.is_some() {
        strip_crs_element(trimmed, "Look")
    } else {
        Cow::Borrowed(trimmed)
    };

    let mask_group_body = extract_crs_element_body(trimmed, "MaskGroupBasedCorrections");
    let top_level_xml = if mask_group_body.is_some() {
        Cow::Owned(strip_crs_element(&top_level_xml, "MaskGroupBasedCorrections").into_owned())
    } else {
        top_level_xml
    };

    let (mut recipe, mut mask) = map_crs_develop_params(&XmpParamSource(&top_level_xml));

    if let Some(body) = mask_group_body {
        let parsed_masks = parse_xmp_mask_group_corrections(body);
        if !parsed_masks.is_empty() {
            recipe.masks = parsed_masks;
            mask.masks = true;
        }
    }

    if let Some(look) = look_body {
        let look_amount = get_crs_f32(look, "Amount").unwrap_or(1.0);
        if look_amount > 1e-4 {
            if !mask.profile
                && let Some(look_name) = get_crs_str(look, "Name")
                && let Some(profile) = CameraProfileId::from_xmp_name(&look_name)
            {
                recipe.camera_profile = profile;
                mask.profile = true;
            }
            if get_crs_bool(&top_level_xml, "ConvertToGrayscale").is_none()
                && get_crs_bool(look, "ConvertToGrayscale") == Some(true)
            {
                recipe.bw.enabled = true;
                mask.bw = true;
            }
        }
    }

    // Parse crop & straighten geometry from photo XMP sidecars
    let mut has_crop_tag = false;
    let has_crop_flag = get_crs_bool(&top_level_xml, "HasCrop");
    if has_crop_flag == Some(true) {
        has_crop_tag = true;
    }
    if has_crop_flag != Some(false) {
        let left = get_crs_f32(&top_level_xml, "CropLeft");
        let top = get_crs_f32(&top_level_xml, "CropTop");
        let right = get_crs_f32(&top_level_xml, "CropRight");
        let bottom = get_crs_f32(&top_level_xml, "CropBottom");
        if left.is_some() || top.is_some() || right.is_some() || bottom.is_some() {
            let l = left.unwrap_or(0.0).clamp(0.0, 1.0);
            let t = top.unwrap_or(0.0).clamp(0.0, 1.0);
            let r = right.unwrap_or(1.0).clamp(0.0, 1.0);
            let b = bottom.unwrap_or(1.0).clamp(0.0, 1.0);
            if r > l + 1e-4 && b > t + 1e-4 {
                recipe.geometry.crop_rect = [l, t, r, b];
                has_crop_tag = true;
            }
        }
        if let Some(angle) = get_crs_f32(&top_level_xml, "CropAngle") {
            recipe.geometry.straighten_deg = angle.clamp(-45.0, 45.0);
            has_crop_tag = true;
        }
    }

    let has_settings = get_crs_bool(&top_level_xml, "HasSettings") == Some(true);
    let has_any_param = mask != CopySyncMask::all_disabled() || has_crop_tag;
    if !has_settings && !has_any_param {
        return None;
    }

    Some(recipe)
}

fn format_xmp_signed_slider(v: f32) -> String {
    let v = if v.abs() < 1e-4 { 0.0 } else { v };
    if (v - v.round()).abs() < 1e-3 {
        let i = v.round() as i32;
        if i > 0 {
            format!("+{i}")
        } else {
            format!("{i}")
        }
    } else if v > 0.0 {
        format!("+{v:.2}")
    } else {
        format!("{v:.2}")
    }
}

fn format_xmp_unsigned_slider(v: f32) -> String {
    let v = if v.abs() < 1e-4 { 0.0 } else { v.max(0.0) };
    if (v - v.round()).abs() < 1e-3 {
        format!("{}", v.round() as i32)
    } else {
        format!("{v:.2}")
    }
}

fn format_xmp_signed_ev(v: f32) -> String {
    let v = if v.abs() < 0.005 { 0.0 } else { v };
    if v > 0.0 {
        format!("+{v:.2}")
    } else {
        format!("{v:.2}")
    }
}

/// Serializes local masks into standard CRS/XMP `<crs:MaskGroupBasedCorrections>` XML
/// elements (including standard `crs:Local*` sliders + `rawr:*` extensions for Skin Smooth,
/// GPU Feather/Expand, and semantic [`crate::AiMaskSource`] recipes so imported XMP masks
/// can be automatically recomputed on any photo).
pub fn serialize_masks_to_xmp_xml(masks: &[crate::LocalMask]) -> String {
    if masks.is_empty() {
        return String::new();
    }
    let mut xml = String::with_capacity(masks.len() * 512);
    xml.push_str("      <crs:MaskGroupBasedCorrections>\n        <rdf:Seq>\n");
    for mask in masks {
        let a = &mask.adjustments;
        let active = if mask.enabled { "true" } else { "false" };
        let inv = if mask.inverted { "true" } else { "false" };
        let name_esc = escape_xmp_attr(&mask.name);
        xml.push_str("          <rdf:li>\n");
        xml.push_str("            <rdf:Description\n");
        xml.push_str("              crs:What=\"Correction\"\n");
        xml.push_str(&format!(
            "              crs:CorrectionActive=\"{active}\"\n"
        ));
        xml.push_str(&format!(
            "              crs:CorrectionName=\"{name_esc}\"\n"
        ));
        xml.push_str(&format!(
            "              crs:CorrectionAmount=\"{:.3}\"\n",
            mask.opacity.clamp(0.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalExposure2012=\"{:.3}\"\n",
            (a.exposure / 4.0).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalContrast2012=\"{:.3}\"\n",
            (a.contrast * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalHighlights2012=\"{:.3}\"\n",
            (a.highlights * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalShadows2012=\"{:.3}\"\n",
            (a.shadows * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalWhites2012=\"{:.3}\"\n",
            (a.whites * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalBlacks2012=\"{:.3}\"\n",
            (a.blacks * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalClarity2012=\"{:.3}\"\n",
            (a.clarity * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalTexture=\"{:.3}\"\n",
            (a.texture * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalDehaze=\"{:.3}\"\n",
            (a.dehaze * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalSaturation=\"{:.3}\"\n",
            (a.saturation * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalTemperature=\"{:.3}\"\n",
            (a.temperature * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalTint=\"{:.3}\"\n",
            (a.tint * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalSharpness=\"{:.3}\"\n",
            (a.sharpness * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalLuminanceNoise=\"{:.3}\"\n",
            (a.denoise * 0.01).clamp(0.0, 1.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalSkinSmooth=\"{:.1}\"\n",
            a.skin_smooth.clamp(0.0, 100.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalSharpen=\"{:.1}\"\n",
            a.sharpen.clamp(-100.0, 100.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalHueShift=\"{:.1}\"\n",
            a.hue_shift.clamp(-100.0, 100.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalCurveMidtone=\"{:.1}\"\n",
            a.curve_midtone.clamp(-100.0, 100.0)
        ));
        xml.push_str(&format!("              rawr:MaskInverted=\"{inv}\"\n"));
        xml.push_str(&format!(
            "              rawr:MaskRasterFeather=\"{:.3}\"\n",
            mask.raster_feather.clamp(0.0, 1.0)
        ));
        xml.push_str(&format!(
            "              rawr:MaskRasterExpand=\"{:.3}\"\n",
            mask.raster_expand.clamp(-1.0, 1.0)
        ));
        if let Some(group) = &mask.auto_group {
            xml.push_str(&format!(
                "              rawr:AutoGroup=\"{}\"\n",
                escape_xmp_attr(group)
            ));
        }
        if let Some(src) = mask.primary_ai_source()
            && let Ok(src_json) = serde_json::to_string(src)
        {
            xml.push_str(&format!(
                "              rawr:AiMaskSource=\"{}\"\n",
                escape_xmp_attr(&src_json)
            ));
        }
        xml.push_str("              />\n");
        xml.push_str("          </rdf:li>\n");
    }
    xml.push_str("        </rdf:Seq>\n      </crs:MaskGroupBasedCorrections>\n");
    xml
}

fn escape_xmp_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn unescape_xmp_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn get_rawr_attr(xml: &str, key: &str) -> Option<String> {
    let needle = format!("rawr:{key}=\"");
    let start = xml.find(&needle)? + needle.len();
    let rest = &xml[start..];
    let end = rest.find('"')?;
    Some(unescape_xmp_attr(&rest[..end]))
}

/// Finds the next balanced `<rdf:li ...>...</rdf:li>` (or self-closing `<rdf:li .../>`)
/// element in `input`, safely handling nested `<rdf:li>` inside `<crs:CorrectionMasks>`.
fn next_balanced_rdf_li(input: &str) -> Option<(&str, &str)> {
    let start = input.find("<rdf:li")?;
    let rest = &input[start..];
    let open_end = rest.find('>')?;
    if rest[..open_end].ends_with('/') {
        let end = open_end + 1;
        return Some((&rest[..end], &rest[end..]));
    }
    let mut depth = 1usize;
    let mut pos = open_end + 1;
    while pos < rest.len() {
        let next_open = rest[pos..].find("<rdf:li");
        let next_close = rest[pos..].find("</rdf:li>");
        match (next_open, next_close) {
            (Some(o), Some(c)) if o < c => {
                let tag_start = pos + o;
                let Some(tag_close) = rest[tag_start..].find('>') else {
                    break;
                };
                if !rest[tag_start..tag_start + tag_close].ends_with('/') {
                    depth += 1;
                }
                pos = tag_start + tag_close + 1;
            }
            (_, Some(c)) => {
                let close_end = pos + c + "</rdf:li>".len();
                depth -= 1;
                if depth == 0 {
                    return Some((&rest[..close_end], &rest[close_end..]));
                }
                pos = close_end;
            }
            _ => break,
        }
    }
    None
}

/// Parses `<crs:MaskGroupBasedCorrections>` items (from external CRS/XMP or RAWr `.xmp` sidecars)
/// into [`crate::LocalMask`] entries. Semantic AI masks are reconstructed with a placeholder
/// `1×1` raster and `ai_stale = true` so RAWr automatically recomputes them on the target photo.
fn parse_xmp_mask_group_corrections(body: &str) -> Vec<crate::LocalMask> {
    let mut masks = Vec::new();
    let mut cursor = body;
    let mut idx = 0usize;

    while let Some((item, next_cursor)) = next_balanced_rdf_li(cursor) {
        cursor = next_cursor;

        // Skip nested mask-subitem lists that aren't top-level Corrections.
        if !item.contains("crs:What=\"Correction\"") && !item.contains("crs:CorrectionName=") {
            continue;
        }
        idx += 1;
        let name = get_crs_str(item, "CorrectionName")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("XMP Mask {idx}"));
        let enabled = get_crs_bool(item, "CorrectionActive").unwrap_or(true);
        let opacity = get_crs_f32(item, "CorrectionAmount")
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let inverted = get_rawr_attr(item, "MaskInverted")
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let raster_feather = get_rawr_attr(item, "MaskRasterFeather")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let raster_expand = get_rawr_attr(item, "MaskRasterExpand")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .unwrap_or(0.0)
            .clamp(-1.0, 1.0);
        let auto_group = get_rawr_attr(item, "AutoGroup").filter(|s| !s.is_empty());

        let adjustments = crate::LocalAdjustments {
            exposure: (get_crs_f32(item, "LocalExposure2012").unwrap_or(0.0) * 4.0)
                .clamp(-4.0, 4.0),
            contrast: (get_crs_f32(item, "LocalContrast2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            highlights: (get_crs_f32(item, "LocalHighlights2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            shadows: (get_crs_f32(item, "LocalShadows2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            whites: (get_crs_f32(item, "LocalWhites2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            blacks: (get_crs_f32(item, "LocalBlacks2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            clarity: (get_crs_f32(item, "LocalClarity2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            texture: (get_crs_f32(item, "LocalTexture").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            dehaze: (get_crs_f32(item, "LocalDehaze").unwrap_or(0.0) * 100.0).clamp(-100.0, 100.0),
            saturation: (get_crs_f32(item, "LocalSaturation").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            temperature: (get_crs_f32(item, "LocalTemperature").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            tint: (get_crs_f32(item, "LocalTint").unwrap_or(0.0) * 100.0).clamp(-100.0, 100.0),
            sharpness: (get_crs_f32(item, "LocalSharpness").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            denoise: (get_crs_f32(item, "LocalLuminanceNoise").unwrap_or(0.0) * 100.0)
                .clamp(0.0, 100.0),
            skin_smooth: get_rawr_attr(item, "LocalSkinSmooth")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 100.0),
            sharpen: get_rawr_attr(item, "LocalSharpen")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0),
            hue_shift: get_rawr_attr(item, "LocalHueShift")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0),
            curve_midtone: get_rawr_attr(item, "LocalCurveMidtone")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0),
        };

        // Reconstruct semantic AI mask source from either RAWr's exact `rawr:AiMaskSource`
        // or standard CRS/XMP `crs:MaskSubType` / `crs:MaskName` hints.
        let ai_source = get_rawr_attr(item, "AiMaskSource")
            .and_then(|s| serde_json::from_str::<crate::AiMaskSource>(&s).ok())
            .or_else(|| infer_external_xmp_ai_source(item, &name));

        let (sub_masks, ai_stale) = if let Some(source) = ai_source {
            (
                vec![crate::SubMask::Raster {
                    label: name.clone(),
                    width: 1,
                    height: 1,
                    alpha_r8: vec![0],
                    op: crate::MaskCombineOp::Add,
                    source: Some(source),
                }],
                true,
            )
        } else {
            (Vec::new(), false)
        };

        let base_adjustments = auto_group.as_ref().map(|_| adjustments.clone());
        masks.push(crate::LocalMask {
            id: format!("mask_xmp_{idx}"),
            name,
            enabled,
            inverted,
            opacity,
            sub_masks,
            sub_mask_inverted: Vec::new(),
            raster_feather,
            raster_expand,
            auto_group,
            ai_stale,
            base_adjustments,
            adjustments,
        });
    }
    masks
}

/// Maps standard CRS/XMP `crs:MaskName` / `crs:MaskSubCategoryID` portrait/subject hints
/// onto RAWr [`crate::AiMaskSource`] when importing external `.xmp` sidecars and presets.
fn infer_external_xmp_ai_source(item: &str, correction_name: &str) -> Option<crate::AiMaskSource> {
    use crate::PeopleMaskPart;
    let hay = format!("{} {}", correction_name, item).to_ascii_lowercase();
    if hay.contains("face skin") || hay.contains("facial skin") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::FaceSkin],
            person_index: None,
        })
    } else if hay.contains("body skin") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::BodySkin],
            person_index: None,
        })
    } else if hay.contains("iris") || hay.contains("pupil") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::IrisPupil],
            person_index: None,
        })
    } else if hay.contains("sclera") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::EyeSclera],
            person_index: None,
        })
    } else if hay.contains("teeth") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Teeth],
            person_index: None,
        })
    } else if hay.contains("eyebrow") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Eyebrows],
            person_index: None,
        })
    } else if hay.contains("lip") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Lips],
            person_index: None,
        })
    } else if hay.contains("facial hair") || hay.contains("beard") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::FacialHair],
            person_index: None,
        })
    } else if hay.contains("hair") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Hair],
            person_index: None,
        })
    } else if hay.contains("clothes") || hay.contains("clothing") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Clothes],
            person_index: None,
        })
    } else if hay.contains("under-eye") || hay.contains("under eye") {
        Some(crate::AiMaskSource::UnderEyes { person_index: None })
    } else if hay.contains("select sky") || hay.contains("masktype=\"sky\"") {
        Some(crate::AiMaskSource::Target {
            target_id: "sky".to_owned(),
        })
    } else if hay.contains("select subject") || hay.contains("masktype=\"subject\"") {
        Some(crate::AiMaskSource::Target {
            target_id: "subject".to_owned(),
        })
    } else {
        None
    }
}

/// Serializes an [`EditRecipe`] into standard `crs:*` XML attributes
/// for two-way `.xmp` sidecar interoperability.
pub fn serialize_recipe_to_crs_attrs(recipe: &EditRecipe) -> Vec<(String, String)> {
    let mut attrs: Vec<(String, String)> = Vec::with_capacity(72);
    let mut push = |k: &str, v: String| {
        attrs.push((k.to_owned(), v));
    };

    push("crs:HasSettings", "True".to_owned());
    push("crs:Version", "17.0".to_owned());
    push(
        "crs:CameraProfile",
        recipe.camera_profile.xmp_name().to_owned(),
    );

    // Light
    push(
        "crs:Exposure2012",
        format_xmp_signed_ev(recipe.exposure.clamp(-5.0, 5.0)),
    );
    push(
        "crs:Contrast2012",
        format_xmp_signed_slider(recipe.contrast.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Highlights2012",
        format_xmp_signed_slider(recipe.highlights.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Shadows2012",
        format_xmp_signed_slider(recipe.shadows.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Whites2012",
        format_xmp_signed_slider(recipe.whites.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Blacks2012",
        format_xmp_signed_slider(recipe.blacks.clamp(-100.0, 100.0)),
    );
    if recipe.hdr_edit {
        push("crs:HDREditMode", "1".to_owned());
    }

    // Presence
    push(
        "crs:Texture",
        format_xmp_signed_slider(recipe.texture.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Clarity2012",
        format_xmp_signed_slider(recipe.clarity.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Dehaze",
        format_xmp_signed_slider(recipe.dehaze.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Vibrance",
        format_xmp_signed_slider(recipe.vibrance.clamp(-100.0, 100.0)),
    );
    push(
        "crs:Saturation",
        format_xmp_signed_slider(recipe.saturation.clamp(-100.0, 100.0)),
    );

    // White Balance
    push(
        "crs:IncrementalTemperature",
        format_xmp_signed_slider(recipe.temperature.clamp(-100.0, 100.0)),
    );
    push(
        "crs:IncrementalTint",
        format_xmp_signed_slider(recipe.tint.clamp(-100.0, 100.0)),
    );

    // Camera Calibration
    push(
        "crs:ShadowTint",
        format_xmp_signed_slider(recipe.calibration.shadows_tint.clamp(-100.0, 100.0)),
    );
    push(
        "crs:RedHue",
        format_xmp_signed_slider(recipe.calibration.red_hue.clamp(-100.0, 100.0)),
    );
    push(
        "crs:RedSaturation",
        format_xmp_signed_slider(recipe.calibration.red_sat.clamp(-100.0, 100.0)),
    );
    push(
        "crs:GreenHue",
        format_xmp_signed_slider(recipe.calibration.green_hue.clamp(-100.0, 100.0)),
    );
    push(
        "crs:GreenSaturation",
        format_xmp_signed_slider(recipe.calibration.green_sat.clamp(-100.0, 100.0)),
    );
    push(
        "crs:BlueHue",
        format_xmp_signed_slider(recipe.calibration.blue_hue.clamp(-100.0, 100.0)),
    );
    push(
        "crs:BlueSaturation",
        format_xmp_signed_slider(recipe.calibration.blue_sat.clamp(-100.0, 100.0)),
    );

    // Detail
    push(
        "crs:Sharpness",
        format_xmp_unsigned_slider(recipe.detail.sharpen_amount.clamp(0.0, 150.0)),
    );
    if (recipe.detail.sharpen_radius - 1.0).abs() > 1e-3 {
        push(
            "crs:SharpenRadius",
            format!("{:+.2}", recipe.detail.sharpen_radius.clamp(0.5, 3.0)),
        );
    }
    if (recipe.detail.sharpen_detail - 25.0).abs() > 1e-3 {
        push(
            "crs:SharpenDetail",
            format_xmp_unsigned_slider(recipe.detail.sharpen_detail.clamp(0.0, 100.0)),
        );
    }
    if recipe.detail.sharpen_masking.abs() > 1e-3 {
        push(
            "crs:SharpenEdgeMasking",
            format_xmp_unsigned_slider(recipe.detail.sharpen_masking.clamp(0.0, 100.0)),
        );
    }
    push(
        "crs:LuminanceSmoothing",
        format_xmp_unsigned_slider(recipe.detail.denoise_luma.clamp(0.0, 100.0)),
    );
    push(
        "crs:ColorNoiseReduction",
        format_xmp_unsigned_slider(recipe.detail.denoise_chroma.clamp(0.0, 100.0)),
    );

    // Effects (emit when non-default)
    if recipe.effects.vignette_amount.abs() > 1e-3 {
        push(
            "crs:PostCropVignetteAmount",
            format_xmp_signed_slider(recipe.effects.vignette_amount.clamp(-100.0, 100.0)),
        );
        push(
            "crs:PostCropVignetteMidpoint",
            format_xmp_unsigned_slider(recipe.effects.vignette_midpoint.clamp(0.0, 100.0)),
        );
        push(
            "crs:PostCropVignetteFeather",
            format_xmp_unsigned_slider(recipe.effects.vignette_feather.clamp(0.0, 100.0)),
        );
    }
    if recipe.effects.grain_amount.abs() > 1e-3 {
        push(
            "crs:GrainAmount",
            format_xmp_unsigned_slider(recipe.effects.grain_amount.clamp(0.0, 100.0)),
        );
        push(
            "crs:GrainSize",
            format_xmp_unsigned_slider(recipe.effects.grain_size.clamp(0.0, 100.0)),
        );
    }

    // Parametric Tone Curve (emit when non-zero)
    if recipe.tone_curve.parametric_highlights.abs() > 1e-3
        || recipe.tone_curve.parametric_lights.abs() > 1e-3
        || recipe.tone_curve.parametric_darks.abs() > 1e-3
        || recipe.tone_curve.parametric_shadows.abs() > 1e-3
    {
        push(
            "crs:ParametricHighlights",
            format_xmp_signed_slider(recipe.tone_curve.parametric_highlights.clamp(-100.0, 100.0)),
        );
        push(
            "crs:ParametricLights",
            format_xmp_signed_slider(recipe.tone_curve.parametric_lights.clamp(-100.0, 100.0)),
        );
        push(
            "crs:ParametricDarks",
            format_xmp_signed_slider(recipe.tone_curve.parametric_darks.clamp(-100.0, 100.0)),
        );
        push(
            "crs:ParametricShadows",
            format_xmp_signed_slider(recipe.tone_curve.parametric_shadows.clamp(-100.0, 100.0)),
        );
    }

    // 3-Way Color Grading (emit when non-default)
    if recipe.color_grading != ColorGradingSettings::default() {
        let cg = &recipe.color_grading;
        push(
            "crs:ColorGradeShadowHue",
            format_xmp_unsigned_slider(cg.shadows.hue_deg.rem_euclid(360.0)),
        );
        push(
            "crs:ColorGradeShadowSat",
            format_xmp_unsigned_slider(cg.shadows.saturation.clamp(0.0, 100.0)),
        );
        push(
            "crs:ColorGradeShadowLum",
            format_xmp_signed_slider(cg.shadows.luminance.clamp(-100.0, 100.0)),
        );
        push(
            "crs:ColorGradeMidtoneHue",
            format_xmp_unsigned_slider(cg.midtones.hue_deg.rem_euclid(360.0)),
        );
        push(
            "crs:ColorGradeMidtoneSat",
            format_xmp_unsigned_slider(cg.midtones.saturation.clamp(0.0, 100.0)),
        );
        push(
            "crs:ColorGradeMidtoneLum",
            format_xmp_signed_slider(cg.midtones.luminance.clamp(-100.0, 100.0)),
        );
        push(
            "crs:ColorGradeHighlightHue",
            format_xmp_unsigned_slider(cg.highlights.hue_deg.rem_euclid(360.0)),
        );
        push(
            "crs:ColorGradeHighlightSat",
            format_xmp_unsigned_slider(cg.highlights.saturation.clamp(0.0, 100.0)),
        );
        push(
            "crs:ColorGradeHighlightLum",
            format_xmp_signed_slider(cg.highlights.luminance.clamp(-100.0, 100.0)),
        );
        push(
            "crs:ColorGradeBlending",
            format_xmp_unsigned_slider(cg.blending.clamp(0.0, 100.0)),
        );
        push(
            "crs:ColorGradeBalance",
            format_xmp_signed_slider(cg.balance.clamp(-100.0, 100.0)),
        );
    }

    // 8-band HSL
    for (idx, suffix) in XMP_BAND_SUFFIXES.iter().enumerate() {
        push(
            &format!("crs:HueAdjustment{suffix}"),
            format_xmp_signed_slider(recipe.hsl.hue[idx].clamp(-100.0, 100.0)),
        );
        push(
            &format!("crs:SaturationAdjustment{suffix}"),
            format_xmp_signed_slider(recipe.hsl.saturation[idx].clamp(-100.0, 100.0)),
        );
        push(
            &format!("crs:LuminanceAdjustment{suffix}"),
            format_xmp_signed_slider(recipe.hsl.luminance[idx].clamp(-100.0, 100.0)),
        );
    }

    // B&W
    push(
        "crs:ConvertToGrayscale",
        if recipe.bw.enabled { "True" } else { "False" }.to_owned(),
    );
    if recipe.bw.enabled || recipe.bw.mix.iter().any(|v| v.abs() > 1e-3) {
        for (idx, suffix) in XMP_BAND_SUFFIXES.iter().enumerate() {
            push(
                &format!("crs:GrayMixer{suffix}"),
                format_xmp_signed_slider(recipe.bw.mix[idx].clamp(-100.0, 100.0)),
            );
        }
    }

    // Crop & Straighten
    let has_crop = recipe.geometry.is_cropped() || recipe.geometry.straighten_deg.abs() > 1e-4;
    push(
        "crs:HasCrop",
        if has_crop { "True" } else { "False" }.to_owned(),
    );
    if has_crop {
        push(
            "crs:CropLeft",
            format!("{:.6}", recipe.geometry.crop_rect[0].clamp(0.0, 1.0)),
        );
        push(
            "crs:CropTop",
            format!("{:.6}", recipe.geometry.crop_rect[1].clamp(0.0, 1.0)),
        );
        push(
            "crs:CropRight",
            format!("{:.6}", recipe.geometry.crop_rect[2].clamp(0.0, 1.0)),
        );
        push(
            "crs:CropBottom",
            format!("{:.6}", recipe.geometry.crop_rect[3].clamp(0.0, 1.0)),
        );
        push(
            "crs:CropAngle",
            format!("{:.4}", recipe.geometry.straighten_deg.clamp(-45.0, 45.0)),
        );
    }

    attrs
}

/// Reads and parses an XMP develop preset file from disk.
pub fn import_xmp_preset(path: &Path) -> Result<Preset, String> {
    let xml = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read XMP preset '{}': {e}", path.display()))?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Preset");
    parse_xmp_preset(&xml, fallback_name)
}

fn get_crs_str(xml: &str, key: &str) -> Option<String> {
    extract_crs_attr(xml, key).or_else(|| extract_crs_element(xml, key))
}

fn get_crs_f32(xml: &str, key: &str) -> Option<f32> {
    let raw = get_crs_str(xml, key)?;
    let v = raw.trim().parse::<f32>().ok()?;
    v.is_finite().then_some(v)
}

fn get_crs_bool(xml: &str, key: &str) -> Option<bool> {
    let raw = get_crs_str(xml, key)?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

/// Extracts `crs:<key>="value"` or `crs:<key>='value'` ensuring exact key boundaries.
fn extract_crs_attr(xml: &str, key: &str) -> Option<String> {
    let needle = format!("crs:{key}");
    let bytes = xml.as_bytes();
    let mut offset = 0;

    while let Some(rel) = xml[offset..].find(&needle) {
        let start = offset + rel;
        let before_ok = start == 0 || bytes[start - 1].is_ascii_whitespace();
        let after = start + needle.len();
        offset = after;

        if !before_ok {
            continue;
        }

        let rest = xml[after..].trim_start();
        let Some(after_eq) = rest.strip_prefix('=') else {
            continue;
        };
        let after_eq = after_eq.trim_start();
        let quote = after_eq.chars().next()?;
        if quote != '"' && quote != '\'' {
            continue;
        }
        let value_rest = &after_eq[quote.len_utf8()..];
        let end_q = value_rest.find(quote)?;
        return Some(unescape_xml(&value_rest[..end_q]));
    }

    None
}

/// Extracts the raw inner body of `<crs:<key> ...>body</crs:<key>>`.
fn extract_crs_element_body<'a>(xml: &'a str, key: &str) -> Option<&'a str> {
    let open_prefix = format!("<crs:{key}");
    let close_tag = format!("</crs:{key}>");
    let mut offset = 0;

    while let Some(rel) = xml[offset..].find(&open_prefix) {
        let start = offset + rel;
        let after_name = start + open_prefix.len();
        let next_char = xml[after_name..].chars().next()?;
        offset = after_name;

        if next_char != '>' && !next_char.is_ascii_whitespace() && next_char != '/' {
            continue;
        }

        let open_end_rel = xml[after_name..].find('>')?;
        let open_tag_slice = &xml[after_name..after_name + open_end_rel];
        if open_tag_slice.trim_end().ends_with('/') {
            // Self-closing tag with no body
            continue;
        }

        let body_start = after_name + open_end_rel + 1;
        let body_end_rel = xml[body_start..].find(&close_tag)?;
        return Some(&xml[body_start..body_start + body_end_rel]);
    }

    None
}

/// Extracts `<crs:<key> ...>value</crs:<key>>`, unwrapping `<rdf:Alt><rdf:li ...>value</rdf:li></rdf:Alt>` when present.
fn extract_crs_element(xml: &str, key: &str) -> Option<String> {
    let body = extract_crs_element_body(xml, key)?;

    if let Some(li_text) = extract_first_rdf_li(body) {
        return Some(unescape_xml(li_text.trim()));
    }

    let plain = body.trim();
    if !plain.is_empty() && !plain.contains('<') {
        return Some(unescape_xml(plain));
    }

    None
}

fn extract_first_rdf_li(body: &str) -> Option<&str> {
    extract_all_rdf_li(body).into_iter().next()
}

fn extract_all_rdf_li(body: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut offset = 0;
    while let Some(rel) = body[offset..].find("<rdf:li") {
        let start = offset + rel + "<rdf:li".len();
        let Some(next_char) = body[start..].chars().next() else {
            break;
        };
        offset = start;
        if next_char != '>' && !next_char.is_ascii_whitespace() && next_char != '/' {
            continue;
        }
        let Some(open_end) = body[start..].find('>') else {
            break;
        };
        let open_tag_slice = &body[start..start + open_end];
        if open_tag_slice.trim_end().ends_with('/') {
            offset = start + open_end + 1;
            continue;
        }
        let content_start = start + open_end + 1;
        let Some(close) = body[content_start..].find("</rdf:li>") else {
            break;
        };
        items.push(&body[content_start..content_start + close]);
        offset = content_start + close + "</rdf:li>".len();
    }
    items
}

fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let entity = &after[..semi];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

// ── Legacy `.lrtemplate` (Lua Table) Preset Import ──────────────────────────

#[derive(Debug)]
enum LuaValue {
    Number(f32),
    Bool(bool),
    String(String),
    Table(LuaTable),
    Nil,
}

#[derive(Debug, Default)]
struct LuaTable {
    named: Vec<(String, LuaValue)>,
    positional: Vec<LuaValue>,
}

impl LuaTable {
    fn get(&self, key: &str) -> Option<&LuaValue> {
        // Return the latest assignment for duplicate keys (Lua semantics).
        self.named
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            LuaValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_table(&self, key: &str) -> Option<&LuaTable> {
        match self.get(key)? {
            LuaValue::Table(t) => Some(t),
            _ => None,
        }
    }
}

struct LuaParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> LuaParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek_byte(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_whitespace() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.rest().starts_with("--") {
                self.pos += 2;
                if self.rest().starts_with("[[") {
                    self.pos += 2;
                    if let Some(end) = self.rest().find("]]") {
                        self.pos += end + 2;
                    } else {
                        self.pos = self.src.len();
                    }
                } else if let Some(nl) = self.rest().find('\n') {
                    self.pos += nl + 1;
                } else {
                    self.pos = self.src.len();
                }
            } else {
                break;
            }
        }
    }

    fn parse_root(&mut self) -> Result<(Option<String>, LuaTable), String> {
        self.skip_ws_and_comments();
        if self.rest().is_empty() {
            return Err("Lua preset template is empty".to_owned());
        }

        let mut root_ident: Option<String> = None;

        if self.peek_byte() != Some(b'{') {
            let ident = self.parse_ident()?;
            self.skip_ws_and_comments();
            if ident == "local" {
                let name = self.parse_ident()?;
                self.skip_ws_and_comments();
                self.expect_byte(b'=')?;
                root_ident = Some(name);
            } else if ident == "return" {
                // `return { ... }`
            } else {
                self.expect_byte(b'=')?;
                root_ident = Some(ident);
            }
        }

        self.skip_ws_and_comments();
        let table = self.parse_table(0)?;
        self.skip_ws_and_comments();
        if self.peek_byte() == Some(b';') {
            self.pos += 1;
            self.skip_ws_and_comments();
        }
        if !self.rest().is_empty() {
            return Err("Unexpected trailing content in Lua preset template".to_owned());
        }

        Ok((root_ident, table))
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws_and_comments();
        match self.peek_byte() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(format!(
                "Expected '{}' at byte {} in Lua preset template",
                expected as char, self.pos
            )),
        }
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        self.skip_ws_and_comments();
        let start = self.pos;
        let bytes = self.src.as_bytes();
        let Some(&first) = bytes.get(self.pos) else {
            return Err("Unexpected end of Lua preset template".to_owned());
        };
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(format!(
                "Expected identifier at byte {} in Lua preset template",
                self.pos
            ));
        }
        self.pos += 1;
        while let Some(&b) = bytes.get(self.pos) {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_table(&mut self, depth: usize) -> Result<LuaTable, String> {
        if depth > 32 {
            return Err("Lua preset template table nesting exceeds maximum depth".to_owned());
        }
        self.expect_byte(b'{')?;
        let mut table = LuaTable::default();

        loop {
            self.skip_ws_and_comments();
            if self.peek_byte() == Some(b'}') {
                self.pos += 1;
                break;
            }
            if self.rest().is_empty() {
                return Err("Unterminated Lua table in Lua preset template".to_owned());
            }

            // Bracketed key `[expr] = value`
            if self.peek_byte() == Some(b'[') {
                self.pos += 1;
                self.skip_ws_and_comments();
                let key_val = self.parse_value(depth + 1)?;
                self.expect_byte(b']')?;
                self.expect_byte(b'=')?;
                let val = self.parse_value(depth + 1)?;
                match key_val {
                    LuaValue::String(k) => table.named.push((k, val)),
                    LuaValue::Number(_) => table.positional.push(val),
                    _ => {}
                }
            } else if let Some(b) = self.peek_byte()
                && (b.is_ascii_alphabetic() || b == b'_')
            {
                let saved = self.pos;
                let ident = self.parse_ident()?;
                self.skip_ws_and_comments();
                if self.peek_byte() == Some(b'=') {
                    self.pos += 1;
                    let val = self.parse_value(depth + 1)?;
                    table.named.push((ident, val));
                } else {
                    self.pos = saved;
                    let val = self.parse_value(depth + 1)?;
                    table.positional.push(val);
                }
            } else {
                let val = self.parse_value(depth + 1)?;
                table.positional.push(val);
            }

            self.skip_ws_and_comments();
            match self.peek_byte() {
                Some(b',') | Some(b';') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or '}}' at byte {} in Lua preset template",
                        self.pos
                    ));
                }
            }
        }

        Ok(table)
    }

    fn parse_value(&mut self, depth: usize) -> Result<LuaValue, String> {
        self.skip_ws_and_comments();
        let Some(b) = self.peek_byte() else {
            return Err("Unexpected end of Lua preset template while parsing value".to_owned());
        };

        match b {
            b'{' => self.parse_table(depth).map(LuaValue::Table),
            b'"' | b'\'' => self.parse_string().map(LuaValue::String),
            b'[' if self.rest().starts_with("[[") => self.parse_long_string().map(LuaValue::String),
            b'+' | b'-' | b'.' | b'0'..=b'9' => self.parse_number().map(LuaValue::Number),
            _ if b.is_ascii_alphabetic() || b == b'_' => {
                let ident = self.parse_ident()?;
                match ident.as_str() {
                    "true" => Ok(LuaValue::Bool(true)),
                    "false" => Ok(LuaValue::Bool(false)),
                    "nil" => Ok(LuaValue::Nil),
                    _ => Ok(LuaValue::String(ident)),
                }
            }
            _ => Err(format!(
                "Unexpected token '{}' at byte {} in Lua preset template",
                b as char, self.pos
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let quote = self.peek_byte().ok_or("Unexpected EOF in string")?;
        self.pos += 1;
        let mut out = String::new();
        let mut chars = self.src[self.pos..].char_indices();

        while let Some((rel, ch)) = chars.next() {
            if ch as u32 == quote as u32 {
                self.pos += rel + ch.len_utf8();
                return Ok(out);
            }
            if ch == '\\' {
                let Some((_, esc)) = chars.next() else {
                    return Err("Unterminated escape sequence in Lua preset template".to_owned());
                };
                match esc {
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            } else {
                out.push(ch);
            }
        }

        Err("Unterminated string literal in Lua preset template".to_owned())
    }

    fn parse_long_string(&mut self) -> Result<String, String> {
        self.pos += 2; // skip "[["
        let Some(end) = self.rest().find("]]") else {
            return Err("Unterminated long string literal in Lua preset template".to_owned());
        };
        let content = self.rest()[..end].to_owned();
        self.pos += end + 2;
        Ok(content)
    }

    fn parse_number(&mut self) -> Result<f32, String> {
        let start = self.pos;
        let bytes = self.src.as_bytes();
        if matches!(bytes.get(self.pos), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let mut has_digit = false;
        while let Some(&b) = bytes.get(self.pos) {
            if b.is_ascii_digit() {
                has_digit = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while let Some(&b) = bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    has_digit = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if !has_digit {
            return Err(format!(
                "Invalid number at byte {start} in Lua preset template"
            ));
        }
        if matches!(bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(&b) = bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let slice = &self.src[start..self.pos];
        let val = slice
            .parse::<f32>()
            .map_err(|_| format!("Invalid number '{slice}' in Lua preset template"))?;
        if !val.is_finite() {
            return Err(format!(
                "Non-finite number '{slice}' in Lua preset template"
            ));
        }
        Ok(val)
    }
}

struct LuaTableParamSource<'a>(&'a LuaTable);

impl CrsParamSource for LuaTableParamSource<'_> {
    fn get_f32(&self, key: &str) -> Option<f32> {
        match self.0.get(key)? {
            LuaValue::Number(v) if v.is_finite() => Some(*v),
            LuaValue::String(s) => s.trim().parse::<f32>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        match self.0.get(key)? {
            LuaValue::Bool(b) => Some(*b),
            LuaValue::Number(v) if v.is_finite() => Some(*v != 0.0),
            LuaValue::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => Some(true),
                "false" | "0" | "no" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    fn get_str(&self, key: &str) -> Option<String> {
        self.0.get_str(key).map(str::to_owned)
    }

    fn get_curve(&self, key: &str) -> Option<Vec<[f32; 2]>> {
        let tbl = self.0.get_table(key)?;
        let mut flat_nums: Vec<f32> = Vec::new();
        let mut string_pts: Vec<[f32; 2]> = Vec::new();

        for val in &tbl.positional {
            match val {
                LuaValue::Number(v) if v.is_finite() => flat_nums.push(*v),
                LuaValue::String(s) => {
                    if let Some(pair) = parse_curve_pair_str(s.trim()) {
                        string_pts.push(pair);
                    }
                }
                _ => {}
            }
        }

        let raw_pts = if flat_nums.len() >= 4 {
            flat_nums.as_chunks::<2>().0.to_vec()
        } else {
            string_pts
        };

        normalize_curve_points(raw_pts)
    }
}

/// Parses a legacy `.lrtemplate` (Lua table) Develop preset into a [`Preset`].
pub fn parse_lrtemplate_preset(
    source: &str,
    fallback_name: &str,
    fallback_category: Option<&str>,
) -> Result<Preset, String> {
    let trimmed = source.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Err("Lua preset template is empty".to_owned());
    }

    let mut parser = LuaParser::new(trimmed);
    let (root_ident, root_table) = parser.parse_root()?;

    if let Some(ty) = root_table.get_str("type")
        && !ty.eq_ignore_ascii_case("develop")
    {
        return Err(format!(
            "Lua preset template type '{ty}' is not a Develop preset"
        ));
    }

    let settings_from_value = root_table
        .get_table("value")
        .and_then(|v| v.get_table("settings"));
    let settings_direct = root_table.get_table("settings");
    let has_settings_table = settings_from_value.is_some()
        || settings_direct.is_some()
        || root_ident.as_deref() == Some("settings");

    let settings_table = settings_from_value
        .or(settings_direct)
        .unwrap_or(&root_table);

    let has_template_metadata = has_settings_table
        || root_table.get_str("internalName").is_some()
        || root_table
            .get_str("type")
            .is_some_and(|t| t.eq_ignore_ascii_case("develop"));

    let (recipe, mask) = map_crs_develop_params(&LuaTableParamSource(settings_table));
    let has_any_develop_param = mask != CopySyncMask::all_disabled();

    if !has_template_metadata && !(root_ident.as_deref() == Some("s") && has_any_develop_param) {
        return Err("Input does not look like a .lrtemplate Develop preset".to_owned());
    }

    let name = root_table
        .get_str("title")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            root_table
                .get_str("internalName")
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            let fb = fallback_name.trim();
            if fb.is_empty() {
                None
            } else {
                Some(fb.to_owned())
            }
        })
        .unwrap_or_else(|| "Imported Preset".to_owned());

    let category = fallback_category
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Imported Template".to_owned());

    let id = format!("tpl_{}", slugify_ascii(&name));

    Ok(Preset {
        id,
        name,
        category,
        built_in: false,
        recipe,
        mask,
    })
}

/// Reads and parses a legacy `.lrtemplate` preset file from disk.
pub fn import_lrtemplate_preset(path: &Path) -> Result<Preset, String> {
    let source = fs::read_to_string(path).map_err(|e| {
        format!(
            "Failed to read Lua preset template '{}': {e}",
            path.display()
        )
    })?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Preset");
    parse_lrtemplate_preset(&source, fallback_name, None)
}

// ── Pure-Rust ZIP Archive Reader for Preset Packs ───────────────────────────

const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_CDFH_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const MAX_ZIP_ENTRY_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB safety cap per entry
const MAX_ZIP_TOTAL_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB cumulative safety cap across all entries

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn validate_zip_entry_path(raw_name: &str) -> Result<String, String> {
    let normalized = raw_name.replace('\\', "/");
    if normalized.starts_with('/') || normalized.starts_with("//") {
        return Err(format!(
            "ZIP entry '{raw_name}' contains an unsafe absolute path"
        ));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "ZIP entry '{raw_name}' contains an unsafe drive prefix"
        ));
    }
    for segment in normalized.split('/') {
        if segment == ".." {
            return Err(format!(
                "ZIP entry '{raw_name}' contains unsafe path traversal ('..')"
            ));
        }
    }
    Ok(normalized)
}

/// Pure-Rust ZIP archive reader parsing End-of-Central-Directory, Central Directory,
/// and Local File Headers. Supports Stored (`0`) and Deflate (`8`) compression methods
/// and rejects unsafe path traversal (`..`, absolute paths, drive prefixes).
pub fn extract_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if bytes.len() < 22 {
        return Err("Invalid ZIP archive: file too short".to_owned());
    }

    // Locate End of Central Directory (EOCD) record scanning backwards up to max 64 KiB comment.
    let min_eocd_pos = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos: Option<usize> = None;
    for pos in (min_eocd_pos..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, pos) == Some(ZIP_EOCD_SIG) {
            let comment_len = read_u16_le(bytes, pos + 20).unwrap_or(0) as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }

    let eocd_pos = eocd_pos
        .ok_or_else(|| "Invalid ZIP archive: End of Central Directory not found".to_owned())?;

    let total_entries = read_u16_le(bytes, eocd_pos + 10)
        .ok_or_else(|| "Invalid ZIP archive: truncated EOCD".to_owned())?
        as usize;
    let cd_size = read_u32_le(bytes, eocd_pos + 12)
        .ok_or_else(|| "Invalid ZIP archive: truncated EOCD".to_owned())?
        as usize;
    let cd_offset = read_u32_le(bytes, eocd_pos + 16)
        .ok_or_else(|| "Invalid ZIP archive: truncated EOCD".to_owned())?
        as usize;

    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| "Invalid ZIP archive: Central Directory offset overflow".to_owned())?;
    if cd_end > eocd_pos {
        return Err("Invalid ZIP archive: Central Directory extends past EOCD".to_owned());
    }

    let mut entries = Vec::with_capacity(total_entries.min(1024));
    let mut seen_local_offsets = HashSet::<u64>::with_capacity(total_entries.min(1024));
    let mut total_uncompressed: u64 = 0;
    let mut cursor = cd_offset;

    for _ in 0..total_entries {
        if cursor >= cd_end {
            break;
        }
        if cursor + 46 > cd_end || read_u32_le(bytes, cursor) != Some(ZIP_CDFH_SIG) {
            return Err(format!(
                "Invalid ZIP archive: bad Central Directory header at offset {cursor}"
            ));
        }

        let compression_method = read_u16_le(bytes, cursor + 10)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?;
        let compressed_size = read_u32_le(bytes, cursor + 20)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let uncompressed_size = read_u32_le(bytes, cursor + 24)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as u64;
        let name_len = read_u16_le(bytes, cursor + 28)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let extra_len = read_u16_le(bytes, cursor + 30)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let comment_len = read_u16_le(bytes, cursor + 32)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let local_header_offset = read_u32_le(bytes, cursor + 42)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;

        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .filter(|&end| end <= cd_end)
            .ok_or_else(|| {
                "Invalid ZIP archive: Central Directory filename out of bounds".to_owned()
            })?;
        let raw_name = String::from_utf8_lossy(&bytes[name_start..name_end]);
        let name = validate_zip_entry_path(&raw_name)?;

        cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .filter(|&next| next <= cd_end)
            .ok_or_else(|| {
                "Invalid ZIP archive: Central Directory entry out of bounds".to_owned()
            })?;

        if !seen_local_offsets.insert(local_header_offset as u64) {
            return Err(format!(
                "Invalid ZIP archive: duplicate local header offset {local_header_offset} for '{name}'"
            ));
        }

        // Skip directory entries.
        if name.is_empty() || name.ends_with('/') {
            continue;
        }

        if uncompressed_size > MAX_ZIP_ENTRY_BYTES {
            return Err(format!(
                "ZIP entry '{name}' exceeds maximum supported size ({uncompressed_size} bytes)"
            ));
        }

        let remaining_budget = MAX_ZIP_TOTAL_BYTES.saturating_sub(total_uncompressed);
        if uncompressed_size > remaining_budget {
            return Err(format!(
                "ZIP archive exceeds maximum cumulative decompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
            ));
        }

        // Parse Local File Header at `local_header_offset`.
        if local_header_offset
            .checked_add(30)
            .is_none_or(|end| end > bytes.len())
            || read_u32_le(bytes, local_header_offset) != Some(ZIP_LFH_SIG)
        {
            return Err(format!(
                "Invalid ZIP archive: bad Local File Header for '{name}' at offset {local_header_offset}"
            ));
        }

        let lfh_name_len = read_u16_le(bytes, local_header_offset + 26).unwrap_or(0) as usize;
        let lfh_extra_len = read_u16_le(bytes, local_header_offset + 28).unwrap_or(0) as usize;
        let data_start = local_header_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or_else(|| {
                format!("Invalid ZIP archive: Local File Header overflow for '{name}'")
            })?;
        let data_end = data_start
            .checked_add(compressed_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| {
                format!("Invalid ZIP archive: compressed payload out of bounds for '{name}'")
            })?;

        let payload = &bytes[data_start..data_end];
        let entry_cap = MAX_ZIP_ENTRY_BYTES.min(remaining_budget);
        let data = match compression_method {
            0 => {
                if payload.len() as u64 > MAX_ZIP_ENTRY_BYTES {
                    return Err(format!("ZIP entry '{name}' exceeds maximum supported size"));
                }
                if payload.len() as u64 > remaining_budget {
                    return Err(format!(
                        "ZIP archive exceeds maximum cumulative decompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
                    ));
                }
                payload.to_vec()
            }
            8 => {
                let mut decoder = DeflateDecoder::new(payload).take(entry_cap + 1);
                let mut out = Vec::with_capacity((uncompressed_size as usize).min(1024 * 1024));
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| format!("Failed to deflate ZIP entry '{name}': {e}"))?;
                if out.len() as u64 > MAX_ZIP_ENTRY_BYTES {
                    return Err(format!(
                        "ZIP entry '{name}' exceeds maximum decompressed size limit"
                    ));
                }
                if out.len() as u64 > remaining_budget {
                    return Err(format!(
                        "ZIP archive exceeds maximum cumulative decompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
                    ));
                }
                out
            }
            other => {
                return Err(format!(
                    "Unsupported ZIP compression method {other} for entry '{name}'"
                ));
            }
        };

        total_uncompressed = total_uncompressed.saturating_add(data.len() as u64);
        entries.push((name, data));
    }

    Ok(entries)
}

// ── Unified Auto-Detecting Single-File & Recursive Batch Pack Importer ──────

const MAX_PRESET_PACK_WALK_DEPTH: usize = 4;

/// Returns `true` if `path` has a supported preset filename (`.xmp`, `.lrtemplate`,
/// `.rawrpreset.json`, `.json`, or `.zip`) and is not a hidden dotfile.
pub fn is_importable_preset_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".xmp")
        || lower.ends_with(".lrtemplate")
        || lower.ends_with(".rawrpreset.json")
        || lower.ends_with(".json")
        || lower.ends_with(".zip")
}

fn is_zip_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".zip"))
}

fn parse_preset_from_bytes(entry_name: &str, data: &[u8]) -> Result<Preset, String> {
    let file_name = entry_name.rsplit('/').next().unwrap_or(entry_name);
    let lower = file_name.to_ascii_lowercase();
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Preset");

    if lower.ends_with(".xmp") {
        let text = String::from_utf8_lossy(data);
        parse_xmp_preset(&text, stem)
    } else if lower.ends_with(".lrtemplate") {
        let text = String::from_utf8_lossy(data);
        parse_lrtemplate_preset(&text, stem, None)
    } else if lower.ends_with(".rawrpreset.json") || lower.ends_with(".json") {
        let mut preset = serde_json::from_slice::<Preset>(data)
            .map_err(|e| format!("Invalid JSON preset '{entry_name}': {e}"))?;
        preset.built_in = false;
        if preset.id.trim().is_empty() {
            let fallback = if !preset.name.trim().is_empty() {
                preset.name.as_str()
            } else {
                stem
            };
            preset.id = format!("user_{}", slugify_ascii(fallback));
        }
        Ok(preset)
    } else {
        Err(format!("Unsupported preset format: '{entry_name}'"))
    }
}

fn is_zip_preset_entry(entry_name: &str) -> bool {
    let mut segments = entry_name.split('/').filter(|s| !s.is_empty());
    let mut last_seg = "";
    for seg in &mut segments {
        if seg.eq_ignore_ascii_case("__MACOSX") || seg.starts_with('.') {
            return false;
        }
        last_seg = seg;
    }
    if last_seg.is_empty() {
        return false;
    }
    let lower = last_seg.to_ascii_lowercase();
    lower.ends_with(".xmp")
        || lower.ends_with(".lrtemplate")
        || lower.ends_with(".rawrpreset.json")
        || lower.ends_with(".json")
}

fn zip_entry_subfolder_category(entry_name: &str) -> Option<String> {
    let segments: Vec<&str> = entry_name.split('/').filter(|s| !s.is_empty()).collect();
    if segments.len() >= 2 {
        let parent = segments[segments.len() - 2].trim();
        if !parent.is_empty() {
            return Some(parent.to_owned());
        }
    }
    None
}

/// Auto-detects the preset format by extension (`.xmp`, `.lrtemplate`, `.rawrpreset.json`, `.json`)
/// and parses the preset file into a non-built-in [`Preset`].
pub fn import_external_preset_file(path: &Path) -> Result<Preset, String> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Err(format!("Invalid preset file path: '{}'", path.display()));
    };
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".xmp") {
        import_xmp_preset(path)
    } else if lower.ends_with(".lrtemplate") {
        import_lrtemplate_preset(path)
    } else if lower.ends_with(".rawrpreset.json") || lower.ends_with(".json") {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read JSON preset '{}': {e}", path.display()))?;
        let mut preset = serde_json::from_str::<Preset>(&raw)
            .map_err(|e| format!("Invalid JSON preset '{}': {e}", path.display()))?;
        preset.built_in = false;
        if preset.id.trim().is_empty() {
            let fallback = if !preset.name.trim().is_empty() {
                preset.name.as_str()
            } else {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported")
            };
            preset.id = format!("user_{}", slugify_ascii(fallback));
        }
        Ok(preset)
    } else {
        Err(format!(
            "Unsupported preset file format: '{}'",
            path.display()
        ))
    }
}

/// Summary report returned by [`import_presets_from_paths`].
#[derive(Debug, Clone, Default)]
pub struct BatchPresetImportReport {
    pub imported: Vec<Preset>,
    pub imported_adaptive: Vec<crate::UserAdaptivePreset>,
    pub failed: Vec<(PathBuf, String)>,
}

/// Imports presets from any combination of files, `.zip` preset packs, and/or directories
/// (recursing up to depth 4, skipping hidden directories/files and `__MACOSX/`), preserving
/// subfolder names as categories for presets with generic categories, preventing ID collisions,
/// and saving each preset into `presets_dir`.
pub fn import_presets_from_paths(paths: &[PathBuf], presets_dir: &Path) -> BatchPresetImportReport {
    let mut report = BatchPresetImportReport::default();
    let mut discovered: Vec<(PathBuf, Option<String>)> = Vec::new();

    for path in paths {
        if path.is_dir() {
            collect_preset_files_from_dir(path, 0, &mut discovered, &mut report.failed);
        } else if path.is_file() {
            discovered.push((path.clone(), None));
        } else {
            report.failed.push((
                path.clone(),
                format!("Preset path does not exist: '{}'", path.display()),
            ));
        }
    }

    let mut existing_categories: HashMap<String, String> = load_user_presets(presets_dir)
        .into_iter()
        .map(|p| (slugify_ascii(&p.id), p.category.to_ascii_lowercase()))
        .collect();
    let mut batch_used: HashSet<String> = HashSet::new();

    for (file_path, subdir_category) in discovered {
        if is_zip_file(&file_path) {
            let zip_bytes = match fs::read(&file_path) {
                Ok(b) => b,
                Err(err) => {
                    report.failed.push((
                        file_path.clone(),
                        format!(
                            "Failed to read ZIP preset pack '{}': {err}",
                            file_path.display()
                        ),
                    ));
                    continue;
                }
            };
            let mut entries = match extract_zip_entries(&zip_bytes) {
                Ok(e) => e,
                Err(err) => {
                    report.failed.push((file_path, err));
                    continue;
                }
            };
            entries.sort_by(|a, b| {
                a.0.to_ascii_lowercase()
                    .cmp(&b.0.to_ascii_lowercase())
                    .then_with(|| a.0.cmp(&b.0))
            });

            for (entry_name, entry_bytes) in entries {
                if !is_zip_preset_entry(&entry_name) {
                    continue;
                }
                let virtual_path =
                    PathBuf::from(format!("{}::{}", file_path.display(), entry_name));
                let entry_cat =
                    zip_entry_subfolder_category(&entry_name).or_else(|| subdir_category.clone());
                match parse_preset_from_bytes(&entry_name, &entry_bytes) {
                    Ok(preset) => finalize_and_save_imported_preset(
                        preset,
                        virtual_path,
                        entry_cat,
                        presets_dir,
                        &mut existing_categories,
                        &mut batch_used,
                        &mut report,
                    ),
                    Err(err) => report.failed.push((virtual_path, err)),
                }
            }
            continue;
        }

        match import_external_preset_file(&file_path) {
            Ok(preset) => finalize_and_save_imported_preset(
                preset,
                file_path,
                subdir_category,
                presets_dir,
                &mut existing_categories,
                &mut batch_used,
                &mut report,
            ),
            Err(err) => report.failed.push((file_path, err)),
        }
    }

    report
}

fn finalize_and_save_imported_preset(
    mut preset: Preset,
    source_path: PathBuf,
    subdir_category: Option<String>,
    presets_dir: &Path,
    existing_categories: &mut HashMap<String, String>,
    batch_used: &mut HashSet<String>,
    report: &mut BatchPresetImportReport,
) {
    preset.built_in = false;

    if let Some(folder_cat) = subdir_category
        && (preset.category.trim().is_empty()
            || preset.category == "Imported XMP"
            || preset.category == "Imported Template")
    {
        preset.category = folder_cat;
    }

    disambiguate_preset_id(&mut preset, existing_categories, batch_used);

    // If the imported .xmp preset contains semantic AI masks (e.g. external Adaptive: Portrait presets),
    // also register it directly into Adaptive: Portrait (`adaptive_presets.json`).
    let adaptive_saved = if let Some(adaptive) = crate::UserAdaptivePreset::from_recipe_masks(
        preset.name.clone(),
        preset.category.clone(),
        &preset.recipe.masks,
    ) {
        let mut list = crate::load_user_adaptive_presets(presets_dir);
        list.retain(|p| p.id != adaptive.id);
        list.push(adaptive.clone());
        match crate::save_user_adaptive_presets(presets_dir, &list) {
            Ok(()) => {
                report.imported_adaptive.push(adaptive);
                true
            }
            Err(err) => {
                report.failed.push((
                    source_path.clone(),
                    format!("Failed to save adaptive preset '{}': {err}", preset.name),
                ));
                false
            }
        }
    } else {
        false
    };

    // If the preset is purely adaptive AI masks (no global develop changes), don't duplicate it
    // as a no-op global look preset.
    let mut non_mask_only = preset.mask;
    non_mask_only.masks = false;
    if adaptive_saved && non_mask_only == CopySyncMask::all_disabled() {
        return;
    }

    match save_user_preset(presets_dir, &preset) {
        Ok(_) => {
            let slug = slugify_ascii(&preset.id);
            batch_used.insert(slug.clone());
            existing_categories.insert(slug, preset.category.to_ascii_lowercase());
            report.imported.push(preset);
        }
        Err(err) => {
            report.failed.push((
                source_path,
                format!("Failed to save imported preset '{}': {err}", preset.name),
            ));
        }
    }
}

fn collect_preset_files_from_dir(
    dir: &Path,
    depth: usize,
    out: &mut Vec<(PathBuf, Option<String>)>,
    failed: &mut Vec<(PathBuf, String)>,
) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            failed.push((
                dir.to_path_buf(),
                format!("Failed to read directory '{}': {err}", dir.display()),
            ));
            return;
        }
    };

    let mut child_paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        match entry {
            Ok(e) => child_paths.push(e.path()),
            Err(err) => failed.push((
                dir.to_path_buf(),
                format!(
                    "Failed to read directory entry in '{}': {err}",
                    dir.display()
                ),
            )),
        }
    }

    child_paths.sort_by(|a, b| {
        let a_key = a.to_string_lossy().to_ascii_lowercase();
        let b_key = b.to_string_lossy().to_ascii_lowercase();
        a_key.cmp(&b_key).then_with(|| a.cmp(b))
    });

    for path in child_paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if depth < MAX_PRESET_PACK_WALK_DEPTH {
                collect_preset_files_from_dir(&path, depth + 1, out, failed);
            }
        } else if path.is_file() && is_importable_preset_file(&path) {
            let subdir_category = if depth >= 1 {
                path.parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            } else {
                None
            };
            out.push((path, subdir_category));
        }
    }
}

fn disambiguate_preset_id(
    preset: &mut Preset,
    existing_categories: &HashMap<String, String>,
    batch_used: &HashSet<String>,
) {
    let base_slug = slugify_ascii(&preset.id);
    let preset_cat_lower = preset.category.to_ascii_lowercase();

    let collides = batch_used.contains(&base_slug)
        || existing_categories
            .get(&base_slug)
            .is_some_and(|existing_cat| existing_cat != &preset_cat_lower);

    if !collides {
        return;
    }

    let cat_slug = slugify_ascii(&preset.category);
    let cat_candidate = format!("{}_{}", preset.id, cat_slug);
    let cat_candidate_slug = slugify_ascii(&cat_candidate);

    if cat_candidate_slug != base_slug
        && !batch_used.contains(&cat_candidate_slug)
        && !existing_categories.contains_key(&cat_candidate_slug)
    {
        preset.id = cat_candidate;
        return;
    }

    let mut suffix = 2usize;
    loop {
        let candidate = format!("{}_{}", preset.id, suffix);
        let candidate_slug = slugify_ascii(&candidate);
        if !batch_used.contains(&candidate_slug)
            && !existing_categories.contains_key(&candidate_slug)
        {
            preset.id = candidate;
            return;
        }
        suffix += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rawr_core_presets_{label}_{}_{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn user_preset_filename_sanitizes_slug() {
        assert_eq!(
            user_preset_filename("My Custom Look! (2026)"),
            "my_custom_look_2026.rawrpreset.json"
        );
        assert_eq!(
            user_preset_filename("../bad/path\\name"),
            "bad_path_name.rawrpreset.json"
        );
        assert_eq!(user_preset_filename("   "), "preset.rawrpreset.json");
    }

    #[test]
    fn user_preset_save_load_delete_and_all_presets_roundtrip() {
        let dir = unique_temp_dir("roundtrip");

        let p_b = Preset {
            id: "user_zebra".to_owned(),
            name: "Zebra Matte".to_owned(),
            category: "Portraits".to_owned(),
            built_in: true, // Should be forced to false on save & load
            recipe: EditRecipe {
                exposure: 0.35,
                contrast: 12.0,
                ..Default::default()
            },
            mask: CopySyncMask::default(),
        };
        let p_a = Preset {
            id: "user_amber".to_owned(),
            name: "Amber Dusk".to_owned(),
            category: "Film".to_owned(),
            built_in: false,
            recipe: EditRecipe {
                temperature: 14.0,
                vibrance: 18.0,
                ..Default::default()
            },
            mask: CopySyncMask::all_enabled(),
        };

        let path_b = save_user_preset(&dir, &p_b).unwrap();
        let path_a = save_user_preset(&dir, &p_a).unwrap();
        assert!(path_b.exists());
        assert!(path_a.exists());

        // Add an unreadable/malformed JSON file to ensure graceful skipping
        fs::write(dir.join("corrupted.json"), "{ not valid json").unwrap();

        let loaded = load_user_presets(&dir);
        assert_eq!(loaded.len(), 2);
        // Sorted by category then name: Film -> Portraits
        assert_eq!(loaded[0].id, "user_amber");
        assert_eq!(loaded[1].id, "user_zebra");
        assert!(!loaded[0].built_in);
        assert!(!loaded[1].built_in);
        assert_eq!(loaded[1].recipe.exposure, 0.35);

        let all = all_presets(&dir);
        let builtins = builtin_presets();
        assert_eq!(all.len(), builtins.len() + 2);
        assert_eq!(all[0].id, builtins[0].id);
        assert_eq!(all.last().unwrap().id, "user_zebra");

        // Delete one preset by ID
        assert!(delete_user_preset(&dir, "user_amber").unwrap());
        assert!(!delete_user_preset(&dir, "user_amber").unwrap());
        assert!(!delete_user_preset(&dir, "nonexistent_id").unwrap());

        let remaining = load_user_presets(&dir);
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "user_zebra");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_xmp_color_hsl_detail_effects_calibration() {
        let xmp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
         <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description rdf:about=""
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:PresetType="Normal"
            crs:Exposure2012="+0.65"
            crs:Contrast2012="+18"
            crs:Highlights2012="-45"
            crs:Shadows2012="+32"
            crs:Whites2012="+10"
            crs:Blacks2012="-14"
            crs:Texture="+12"
            crs:Clarity2012="+8"
            crs:Dehaze="+5"
            crs:Vibrance="+16"
            crs:Saturation="-6"
            crs:Temperature="6400"
            crs:Tint="+7"
            crs:HueAdjustmentOrange="-5"
            crs:SaturationAdjustmentGreen="-30"
            crs:LuminanceAdjustmentBlue="-15"
            crs:Sharpness="45"
            crs:LuminanceSmoothing="20"
            crs:ColorNoiseReduction="25"
            crs:PostCropVignetteAmount="-18"
            crs:GrainAmount="22"
            crs:GrainSize="34"
            crs:RedHue="+6"
            crs:RedSaturation="-4"
            crs:GreenHue="+10"
            crs:GreenSaturation="-8"
            crs:BlueHue="-12"
            crs:BlueSaturation="+14">
           <crs:Name>
            <rdf:Alt>
             <rdf:li xml:lang="x-default">Kodak Gold &amp; Warmth</rdf:li>
            </rdf:Alt>
           </crs:Name>
           <crs:Group>
            <rdf:Alt>
             <rdf:li xml:lang="x-default">Analog Pack</rdf:li>
            </rdf:Alt>
           </crs:Group>
          </rdf:Description>
         </rdf:RDF>
        </x:xmpmeta>
        "#;

        let preset = parse_xmp_preset(xmp, "Fallback").unwrap();
        assert_eq!(preset.name, "Kodak Gold & Warmth");
        assert_eq!(preset.category, "Analog Pack");
        assert!(!preset.built_in);

        // Light
        assert!(preset.mask.light);
        assert!((preset.recipe.exposure - 0.65).abs() < 1e-4);
        assert_eq!(preset.recipe.contrast, 18.0);
        assert_eq!(preset.recipe.highlights, -45.0);
        assert_eq!(preset.recipe.shadows, 32.0);
        assert_eq!(preset.recipe.whites, 10.0);
        assert_eq!(preset.recipe.blacks, -14.0);

        // Presence
        assert!(preset.mask.presence);
        assert_eq!(preset.recipe.texture, 12.0);
        assert_eq!(preset.recipe.clarity, 8.0);
        assert_eq!(preset.recipe.dehaze, 5.0);
        assert_eq!(preset.recipe.vibrance, 16.0);
        assert_eq!(preset.recipe.saturation, -6.0);

        // White balance (6400K -> (6400 - 5500) / 45 = +20.0)
        assert!(preset.mask.white_balance);
        assert!((preset.recipe.temperature - 20.0).abs() < 1e-4);
        assert_eq!(preset.recipe.tint, 7.0);

        // HSL
        assert!(preset.mask.hsl);
        assert_eq!(preset.recipe.hsl.hue[1], -5.0); // Orange
        assert_eq!(preset.recipe.hsl.saturation[3], -30.0); // Green
        assert_eq!(preset.recipe.hsl.luminance[5], -15.0); // Blue

        // Detail
        assert!(preset.mask.detail);
        assert_eq!(preset.recipe.detail.sharpen_amount, 45.0);
        assert_eq!(preset.recipe.detail.denoise_luma, 20.0);
        assert_eq!(preset.recipe.detail.denoise_chroma, 25.0);

        // Effects
        assert!(preset.mask.effects);
        assert_eq!(preset.recipe.effects.vignette_amount, -18.0);
        assert_eq!(preset.recipe.effects.grain_amount, 22.0);
        assert_eq!(preset.recipe.effects.grain_size, 34.0);

        // Calibration
        assert!(preset.mask.calibration);
        assert_eq!(preset.recipe.calibration.red_hue, 6.0);
        assert_eq!(preset.recipe.calibration.red_sat, -4.0);
        assert_eq!(preset.recipe.calibration.green_hue, 10.0);
        assert_eq!(preset.recipe.calibration.green_sat, -8.0);
        assert_eq!(preset.recipe.calibration.blue_hue, -12.0);
        assert_eq!(preset.recipe.calibration.blue_sat, 14.0);

        // Unset sections remain disabled
        assert!(!preset.mask.bw);
        assert!(!preset.mask.geometry);
        assert!(!preset.mask.masks);
        assert!(!preset.mask.optics);
    }

    #[test]
    fn parse_xmp_bw_and_no_wb_keeps_wb_mask_false() {
        let xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Contrast2012="+35"
            crs:ConvertToGrayscale="True"
            crs:GrayMixerRed="+20"
            crs:GrayMixerBlue="-40"
            crs:GrayMixerMagenta="+10">
        </rdf:Description>
        "#;

        let preset = parse_xmp_preset(xmp, "Tri-X 400").unwrap();
        assert_eq!(preset.name, "Tri-X 400");
        assert_eq!(preset.category, "Imported XMP");
        assert!(preset.mask.light);
        assert!(preset.mask.bw);
        assert!(!preset.mask.white_balance);
        assert!(!preset.mask.hsl);
        assert!(!preset.mask.effects);
        assert!(preset.recipe.bw.enabled);
        assert_eq!(preset.recipe.bw.mix[0], 20.0); // Red
        assert_eq!(preset.recipe.bw.mix[5], -40.0); // Blue
        assert_eq!(preset.recipe.bw.mix[7], 10.0); // Magenta
    }

    #[test]
    fn parse_xmp_rejects_invalid_input_and_imports_file() {
        assert!(parse_xmp_preset("", "Empty").is_err());
        assert!(parse_xmp_preset("not xml at all", "Plain").is_err());
        assert!(parse_xmp_preset("<html><body>No CRS here</body></html>", "Html").is_err());

        let dir = unique_temp_dir("xmp_import");
        fs::create_dir_all(&dir).unwrap();
        let xmp_path = dir.join("Cine Teal.xmp");
        fs::write(
            &xmp_path,
            r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:IncrementalTemperature="-12" crs:IncrementalTint="+4" crs:Dehaze="+15"/>"#,
        )
        .unwrap();

        let imported = import_xmp_preset(&xmp_path).unwrap();
        assert_eq!(imported.name, "Cine Teal");
        assert_eq!(imported.category, "Imported XMP");
        assert!(imported.mask.white_balance);
        assert!(imported.mask.presence);
        assert!(!imported.mask.light);
        assert_eq!(imported.recipe.temperature, -12.0);
        assert_eq!(imported.recipe.tint, 4.0);
        assert_eq!(imported.recipe.dehaze, 15.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_xmp_point_tone_curves_sorting_dedup_and_legacy_fallback() {
        let xmp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
         <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description rdf:about=""
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure="+0.50"
            crs:Contrast="+15"
            crs:Clarity="+12">
           <crs:ToneCurvePV2012>
            <rdf:Seq>
             <rdf:li>192, 204</rdf:li>
             <rdf:li>0, 12</rdf:li>
             <rdf:li>64 , 50</rdf:li>
             <rdf:li>64, 58.5</rdf:li>
             <rdf:li>255,245</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012>
           <crs:ToneCurvePV2012Red>
            <rdf:Seq>
             <rdf:li>0, 5</rdf:li>
             <rdf:li>128, 136</rdf:li>
             <rdf:li>255, 255</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012Red>
           <crs:ToneCurvePV2012Green>
            <rdf:Seq>
             <rdf:li>0, 0</rdf:li>
             <rdf:li>127.5, 120</rdf:li>
             <rdf:li>255, 250</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012Green>
           <crs:ToneCurvePV2012Blue>
            <rdf:Seq>
             <rdf:li>0, 15</rdf:li>
             <rdf:li>255, 240</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012Blue>
          </rdf:Description>
         </rdf:RDF>
        </x:xmpmeta>
        "#;

        let preset = parse_xmp_preset(xmp, "Matte Curves").unwrap();
        assert!(preset.mask.tone_curve);
        // Legacy basic fallbacks work when *2012 variants are absent.
        assert!(preset.mask.light);
        assert!((preset.recipe.exposure - 0.5).abs() < 1e-4);
        assert_eq!(preset.recipe.contrast, 15.0);
        assert!(preset.mask.presence);
        assert_eq!(preset.recipe.clarity, 12.0);

        // Master curve: sorted by x, duplicate x=64 keeps latest (58.5 / 255.0).
        let m = &preset.recipe.tone_curve.master_points;
        assert_eq!(m.len(), 4);
        assert!((m[0][0] - 0.0).abs() < 1e-5);
        assert!((m[0][1] - 12.0 / 255.0).abs() < 1e-5);
        assert!((m[1][0] - 64.0 / 255.0).abs() < 1e-5);
        assert!((m[1][1] - 58.5 / 255.0).abs() < 1e-5);
        assert!((m[2][0] - 192.0 / 255.0).abs() < 1e-5);
        assert!((m[2][1] - 204.0 / 255.0).abs() < 1e-5);
        assert!((m[3][0] - 1.0).abs() < 1e-5);
        assert!((m[3][1] - 245.0 / 255.0).abs() < 1e-5);

        // RGB curves
        assert_eq!(preset.recipe.tone_curve.red_points.len(), 3);
        assert!((preset.recipe.tone_curve.red_points[1][1] - 136.0 / 255.0).abs() < 1e-5);
        assert_eq!(preset.recipe.tone_curve.green_points.len(), 3);
        assert!((preset.recipe.tone_curve.green_points[1][0] - 0.5).abs() < 1e-5);
        assert_eq!(preset.recipe.tone_curve.blue_points.len(), 2);
        assert!((preset.recipe.tone_curve.blue_points[0][1] - 15.0 / 255.0).abs() < 1e-5);

        // Legacy <crs:ToneCurve> fallback when ToneCurvePV2012 is absent
        let legacy_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
          <crs:ToneCurve>
            <rdf:Seq>
              <rdf:li>0, 20</rdf:li>
              <rdf:li>255, 235</rdf:li>
            </rdf:Seq>
          </crs:ToneCurve>
        </rdf:Description>
        "#;
        let legacy = parse_xmp_preset(legacy_xmp, "Legacy Curve").unwrap();
        assert!(legacy.mask.tone_curve);
        assert_eq!(legacy.recipe.tone_curve.master_points.len(), 2);
        assert!((legacy.recipe.tone_curve.master_points[0][1] - 20.0 / 255.0).abs() < 1e-5);
        assert!((legacy.recipe.tone_curve.master_points[1][1] - 235.0 / 255.0).abs() < 1e-5);
    }

    #[test]
    fn parse_xmp_color_grading_global_and_split_toning_fallback() {
        // Modern 3-way Color Grading (takes precedence over legacy SplitToning)
        let modern_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:ColorGradeShadowHue="212"
            crs:ColorGradeShadowSat="18"
            crs:ColorGradeShadowLum="-10"
            crs:ColorGradeMidtoneHue="45"
            crs:ColorGradeMidtoneSat="12"
            crs:ColorGradeMidtoneLum="+5"
            crs:ColorGradeHighlightHue="38"
            crs:ColorGradeHighlightSat="24"
            crs:ColorGradeHighlightLum="+8"
            crs:ColorGradeGlobalHue="180"
            crs:ColorGradeGlobalSat="50"
            crs:ColorGradeBlending="68"
            crs:ColorGradeBalance="-22"
            crs:SplitToningShadowHue="100"
            crs:SplitToningShadowSaturation="90"
            crs:SplitToningBalance="+40"/>
        "#;
        let modern = parse_xmp_preset(modern_xmp, "Modern CG").unwrap();
        assert!(modern.mask.color_grading);
        let cg = &modern.recipe.color_grading;
        assert_eq!(cg.shadows.hue_deg, 212.0);
        assert_eq!(cg.shadows.saturation, 18.0);
        assert_eq!(cg.shadows.luminance, -10.0);
        // Midtones explicitly set, so ColorGradeGlobal does not override them
        assert_eq!(cg.midtones.hue_deg, 45.0);
        assert_eq!(cg.midtones.saturation, 12.0);
        assert_eq!(cg.midtones.luminance, 5.0);
        assert_eq!(cg.highlights.hue_deg, 38.0);
        assert_eq!(cg.highlights.saturation, 24.0);
        assert_eq!(cg.highlights.luminance, 8.0);
        assert_eq!(cg.blending, 68.0);
        assert_eq!(cg.balance, -22.0);

        // Global wheel maps into midtones when midtones aren't explicitly set
        let global_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:ColorGradeGlobalHue="32"
            crs:ColorGradeGlobalSat="14"
            crs:ColorGradeGlobalLum="-6"/>
        "#;
        let global = parse_xmp_preset(global_xmp, "Global CG").unwrap();
        assert!(global.mask.color_grading);
        assert_eq!(global.recipe.color_grading.midtones.hue_deg, 32.0);
        assert_eq!(global.recipe.color_grading.midtones.saturation, 14.0);
        assert_eq!(global.recipe.color_grading.midtones.luminance, -6.0);

        // Legacy Split Toning fallback
        let split_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:SplitToningShadowHue="220"
            crs:SplitToningShadowSaturation="25"
            crs:SplitToningHighlightHue="48"
            crs:SplitToningHighlightSaturation="16"
            crs:SplitToningBalance="+15"/>
        "#;
        let split = parse_xmp_preset(split_xmp, "Legacy Split").unwrap();
        assert!(split.mask.color_grading);
        assert_eq!(split.recipe.color_grading.shadows.hue_deg, 220.0);
        assert_eq!(split.recipe.color_grading.shadows.saturation, 25.0);
        assert_eq!(split.recipe.color_grading.highlights.hue_deg, 48.0);
        assert_eq!(split.recipe.color_grading.highlights.saturation, 16.0);
        assert_eq!(split.recipe.color_grading.balance, 15.0);
    }

    #[test]
    fn parse_lrtemplate_full_lua_preset_and_rejection() {
        let lrtemplate = r#"
        -- Legacy Lua Develop preset with comments & escaped quotes
        s = {
            id = "3A1B2C3D-1234-5678-9ABC-DEF012345678",
            internalName = "Internal Portra",
            title = "Portra \"400\" \\ Classic",
            type = "Develop",
            value = {
                settings = {
                    -- Light & Presence
                    Exposure2012 = 0.35,
                    Contrast2012 = 16,
                    Highlights2012 = -30,
                    Shadows2012 = 24,
                    Whites2012 = 8,
                    Blacks2012 = -10,
                    Texture = 6,
                    Clarity2012 = -4,
                    Dehaze = 5,
                    Vibrance = 14,
                    Saturation = -6,
                    IncrementalTemperature = 10,
                    IncrementalTint = 3,
                    -- Parametric & Point Tone Curves
                    ParametricShadows = -5,
                    ParametricHighlights = 8,
                    ToneCurvePV2012 = {
                        0, 18,
                        64, 58,
                        192, 200,
                        255, 245,
                    },
                    ToneCurvePV2012Red = { 0, 4, 255, 252 },
                    ToneCurvePV2012Blue = { 0, 12, 255, 240 },
                    -- Split Toning
                    SplitToningShadowHue = 205,
                    SplitToningShadowSaturation = 14,
                    SplitToningHighlightHue = 42,
                    SplitToningHighlightSaturation = 18,
                    SplitToningBalance = -12,
                    -- B&W + Gray Mixer
                    ConvertToGrayscale = true,
                    GrayMixerRed = 22,
                    GrayMixerBlue = -35,
                    -- HSL
                    HueAdjustmentOrange = -6,
                    SaturationAdjustmentGreen = -28,
                    LuminanceAdjustmentBlue = -14,
                    -- Detail & Effects & Calibration
                    Sharpness = 35,
                    SharpenRadius = 1.2,
                    LuminanceSmoothing = 15,
                    ColorNoiseReduction = 25,
                    PostCropVignetteAmount = -14,
                    GrainAmount = 20,
                    GrainSize = 32,
                    RedHue = 6,
                    BlueHue = -10,
                    BlueSaturation = 12,
                },
                uuid = "00000000-0000-0000-0000-000000000000",
            },
            version = 0,
        }
        "#;

        let preset = parse_lrtemplate_preset(lrtemplate, "Fallback", Some("Film Pack")).unwrap();
        assert_eq!(preset.name, "Portra \"400\" \\ Classic");
        assert_eq!(preset.category, "Film Pack");
        assert!(!preset.built_in);

        // Light & Presence & WB
        assert!(preset.mask.light);
        assert!((preset.recipe.exposure - 0.35).abs() < 1e-4);
        assert_eq!(preset.recipe.contrast, 16.0);
        assert_eq!(preset.recipe.highlights, -30.0);
        assert_eq!(preset.recipe.shadows, 24.0);
        assert!(preset.mask.presence);
        assert_eq!(preset.recipe.clarity, -4.0);
        assert_eq!(preset.recipe.vibrance, 14.0);
        assert!(preset.mask.white_balance);
        assert_eq!(preset.recipe.temperature, 10.0);
        assert_eq!(preset.recipe.tint, 3.0);

        // Curves
        assert!(preset.mask.tone_curve);
        assert_eq!(preset.recipe.tone_curve.parametric_shadows, -5.0);
        assert_eq!(preset.recipe.tone_curve.parametric_highlights, 8.0);
        assert_eq!(preset.recipe.tone_curve.master_points.len(), 4);
        assert!((preset.recipe.tone_curve.master_points[0][1] - 18.0 / 255.0).abs() < 1e-5);
        assert!((preset.recipe.tone_curve.master_points[1][0] - 64.0 / 255.0).abs() < 1e-5);
        assert!((preset.recipe.tone_curve.master_points[3][1] - 245.0 / 255.0).abs() < 1e-5);
        assert_eq!(preset.recipe.tone_curve.red_points.len(), 2);
        assert_eq!(preset.recipe.tone_curve.blue_points.len(), 2);

        // Split Toning
        assert!(preset.mask.color_grading);
        assert_eq!(preset.recipe.color_grading.shadows.hue_deg, 205.0);
        assert_eq!(preset.recipe.color_grading.shadows.saturation, 14.0);
        assert_eq!(preset.recipe.color_grading.highlights.hue_deg, 42.0);
        assert_eq!(preset.recipe.color_grading.highlights.saturation, 18.0);
        assert_eq!(preset.recipe.color_grading.balance, -12.0);

        // B&W & HSL & Detail & Effects & Calibration
        assert!(preset.mask.bw);
        assert!(preset.recipe.bw.enabled);
        assert_eq!(preset.recipe.bw.mix[0], 22.0);
        assert_eq!(preset.recipe.bw.mix[5], -35.0);
        assert!(preset.mask.hsl);
        assert_eq!(preset.recipe.hsl.hue[1], -6.0);
        assert_eq!(preset.recipe.hsl.saturation[3], -28.0);
        assert_eq!(preset.recipe.hsl.luminance[5], -14.0);
        assert!(preset.mask.detail);
        assert_eq!(preset.recipe.detail.sharpen_amount, 35.0);
        assert!((preset.recipe.detail.sharpen_radius - 1.2).abs() < 1e-4);
        assert!(preset.mask.effects);
        assert_eq!(preset.recipe.effects.vignette_amount, -14.0);
        assert_eq!(preset.recipe.effects.grain_amount, 20.0);
        assert!(preset.mask.calibration);
        assert_eq!(preset.recipe.calibration.red_hue, 6.0);
        assert_eq!(preset.recipe.calibration.blue_hue, -10.0);
        assert_eq!(preset.recipe.calibration.blue_sat, 12.0);
        assert!(!preset.mask.geometry);
        assert!(!preset.mask.masks);
        assert!(!preset.mask.optics);

        // Rejection of garbage / non-template / non-Develop inputs
        assert!(parse_lrtemplate_preset("", "Empty", None).is_err());
        assert!(parse_lrtemplate_preset("just random text", "Bad", None).is_err());
        assert!(parse_lrtemplate_preset("foo = { bar = 1 }", "NonTemplate", None).is_err());
        assert!(
            parse_lrtemplate_preset(
                r#"s = { title = "Web Export", type = "Export", value = {} }"#,
                "Export",
                None
            )
            .is_err()
        );
        assert!(parse_lrtemplate_preset(r#"s = { title = "Unterminated"#, "Broken", None).is_err());
    }

    #[test]
    fn recursive_batch_pack_import_categories_formats_and_collision_handling() {
        let root = unique_temp_dir("batch_pack");
        let pack_dir = root.join("CommercialPack");
        let presets_dir = root.join("user_presets");

        fs::create_dir_all(pack_dir.join("Portraits")).unwrap();
        fs::create_dir_all(pack_dir.join("Monochrome")).unwrap();
        fs::create_dir_all(pack_dir.join("Vintage")).unwrap();
        fs::create_dir_all(pack_dir.join(".hidden_dir")).unwrap();

        // Pre-populate an existing user preset in a DIFFERENT category with the same ID as an imported preset.
        let existing = Preset {
            id: "xmp_warm_glow".to_owned(),
            name: "Warm Glow".to_owned(),
            category: "Existing Custom".to_owned(),
            built_in: false,
            recipe: EditRecipe {
                contrast: 5.0,
                ..Default::default()
            },
            mask: CopySyncMask::default(),
        };
        save_user_preset(&presets_dir, &existing).unwrap();

        // 1. Subfolder XMP without <crs:Group> -> inherits "Portraits", collides with existing -> disambiguated!
        fs::write(
            pack_dir.join("Portraits").join("Warm Glow.xmp"),
            r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.25"/>"#,
        )
        .unwrap();

        // 2. Another subfolder XMP with the SAME name -> inherits "Vintage", collides in batch -> disambiguated!
        fs::write(
            pack_dir.join("Vintage").join("Warm Glow.xmp"),
            r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="+20"/>"#,
        )
        .unwrap();

        // 3. Subfolder .lrtemplate -> inherits "Monochrome"
        fs::write(
            pack_dir.join("Monochrome").join("HP5.lrtemplate"),
            r#"s = { title = "Ilford HP5", type = "Develop", value = { settings = { ConvertToGrayscale = true, Contrast2012 = 28 } } }"#,
        )
        .unwrap();

        // 4. Subfolder XMP WITH explicit <crs:Group> -> preserves explicit group
        fs::write(
            pack_dir.join("Portraits").join("Studio.xmp"),
            r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Group="Pro Studio" crs:Clarity2012="+10"/>"#,
        )
        .unwrap();

        // 5. Corrupted XMP -> recorded in `failed` without aborting batch
        fs::write(
            pack_dir.join("Vintage").join("broken.xmp"),
            "not valid xmp content",
        )
        .unwrap();

        // 6. Ignored files: hidden dir, hidden file, non-preset readme
        fs::write(
            pack_dir.join(".hidden_dir").join("Secret.xmp"),
            r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="+50"/>"#,
        )
        .unwrap();
        fs::write(
            pack_dir.join("Portraits").join(".DS_Store.xmp"),
            r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="+50"/>"#,
        )
        .unwrap();
        fs::write(pack_dir.join("README.txt"), "Install instructions").unwrap();

        assert!(is_importable_preset_file(Path::new("Look.XMP")));
        assert!(is_importable_preset_file(Path::new("Film.lrtemplate")));
        assert!(is_importable_preset_file(Path::new("My.rawrpreset.json")));
        assert!(!is_importable_preset_file(Path::new(".hidden.xmp")));
        assert!(!is_importable_preset_file(Path::new("README.txt")));

        let report = import_presets_from_paths(&[pack_dir], &presets_dir);
        assert_eq!(report.imported.len(), 4);
        assert_eq!(report.failed.len(), 1);
        assert!(report.failed[0].0.ends_with("broken.xmp"));

        // Verify subfolder categories & explicit group preservation
        let hp5 = report
            .imported
            .iter()
            .find(|p| p.name == "Ilford HP5")
            .unwrap();
        assert_eq!(hp5.category, "Monochrome");
        assert!(hp5.recipe.bw.enabled);

        let studio = report.imported.iter().find(|p| p.name == "Studio").unwrap();
        assert_eq!(studio.category, "Pro Studio");

        let warm_portraits = report
            .imported
            .iter()
            .find(|p| p.name == "Warm Glow" && p.category == "Portraits")
            .unwrap();
        let warm_vintage = report
            .imported
            .iter()
            .find(|p| p.name == "Warm Glow" && p.category == "Vintage")
            .unwrap();
        assert_ne!(warm_portraits.id, existing.id);
        assert_ne!(warm_vintage.id, existing.id);
        assert_ne!(warm_portraits.id, warm_vintage.id);

        // Verify all 5 presets (1 existing + 4 imported) are persisted cleanly on disk
        let persisted = load_user_presets(&presets_dir);
        assert_eq!(persisted.len(), 5);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_to_with_amount_scales_scalars_curves_and_color_grading() {
        let preset = Preset {
            id: "test_scale".to_owned(),
            name: "Scale Test".to_owned(),
            category: "Test".to_owned(),
            built_in: false,
            recipe: EditRecipe {
                exposure: 1.0,
                contrast: 40.0,
                temperature: 20.0,
                tone_curve: ToneCurveSettings {
                    parametric_highlights: -20.0,
                    master_points: vec![[0.0, 0.10], [0.5, 0.60], [1.0, 0.90]],
                    red_points: vec![[0.0, 0.0], [0.5, 0.65], [1.0, 1.0]],
                    ..Default::default()
                },
                hsl: HslSettings {
                    hue: [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    saturation: [0.0, -40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    luminance: [0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
                color_grading: ColorGradingSettings {
                    shadows: ColorWheel {
                        hue_deg: 210.0,
                        saturation: 30.0,
                        luminance: -10.0,
                    },
                    highlights: ColorWheel {
                        hue_deg: 42.0,
                        saturation: 60.0,
                        luminance: 20.0,
                    },
                    blending: 70.0,
                    balance: -20.0,
                    ..Default::default()
                },
                bw: BwSettings {
                    enabled: true,
                    mix: [20.0, 0.0, 0.0, 0.0, 0.0, -30.0, 0.0, 0.0],
                },
                detail: crate::recipe::DetailSettings {
                    sharpen_amount: 60.0,
                    sharpen_radius: 1.5,
                    sharpen_detail: 40.0,
                    sharpen_masking: 20.0,
                    denoise_luma: 24.0,
                    denoise_chroma: 30.0,
                },
                effects: EffectsSettings {
                    vignette_amount: -30.0,
                    vignette_midpoint: 40.0,
                    vignette_feather: 65.0,
                    grain_amount: 40.0,
                    grain_size: 35.0,
                },
                calibration: CalibrationSettings {
                    red_hue: 12.0,
                    blue_sat: -18.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: CopySyncMask {
                white_balance: true,
                geometry: false,
                optics: false,
                masks: false,
                ..CopySyncMask::default()
            },
        };

        // 0.0 leaves target completely untouched
        let mut target_zero = EditRecipe {
            exposure: -0.75,
            contrast: 12.0,
            ..Default::default()
        };
        let before = target_zero.clone();
        preset.apply_to_with_amount(&mut target_zero, 0.0);
        assert_eq!(target_zero, before);

        // 0.5 scales halfway smoothly
        let mut target_half = EditRecipe::default();
        preset.apply_to_with_amount(&mut target_half, 0.5);
        assert!((target_half.exposure - 0.5).abs() < 1e-5);
        assert!((target_half.contrast - 20.0).abs() < 1e-5);
        assert!((target_half.temperature - 10.0).abs() < 1e-5);
        assert!((target_half.tone_curve.parametric_highlights - (-10.0)).abs() < 1e-5);
        // Point curve interpolated around y = x: [0.0, 0.05], [0.5, 0.55], [1.0, 0.95]
        assert!((target_half.tone_curve.master_points[0][1] - 0.05).abs() < 1e-5);
        assert!((target_half.tone_curve.master_points[1][1] - 0.55).abs() < 1e-5);
        assert!((target_half.tone_curve.master_points[2][1] - 0.95).abs() < 1e-5);
        assert!((target_half.tone_curve.red_points[1][1] - 0.575).abs() < 1e-5);
        // Color grading preserves hue, scales sat/lum, interpolates blending around 50
        assert_eq!(target_half.color_grading.shadows.hue_deg, 210.0);
        assert!((target_half.color_grading.shadows.saturation - 15.0).abs() < 1e-5);
        assert!((target_half.color_grading.shadows.luminance - (-5.0)).abs() < 1e-5);
        assert_eq!(target_half.color_grading.highlights.hue_deg, 42.0);
        assert!((target_half.color_grading.highlights.saturation - 30.0).abs() < 1e-5);
        assert!((target_half.color_grading.blending - 60.0).abs() < 1e-5);
        assert!((target_half.color_grading.balance - (-10.0)).abs() < 1e-5);
        // B&W preserves enabled flag, scales mix
        assert!(target_half.bw.enabled);
        assert!((target_half.bw.mix[0] - 10.0).abs() < 1e-5);
        assert!((target_half.bw.mix[5] - (-15.0)).abs() < 1e-5);
        // Detail & Effects preserve non-amount parameters
        assert!((target_half.detail.sharpen_amount - 30.0).abs() < 1e-5);
        assert_eq!(target_half.detail.sharpen_radius, 1.5);
        assert_eq!(target_half.detail.sharpen_detail, 40.0);
        assert_eq!(target_half.detail.sharpen_masking, 20.0);
        assert!((target_half.effects.vignette_amount - (-15.0)).abs() < 1e-5);
        assert_eq!(target_half.effects.vignette_midpoint, 40.0);
        assert_eq!(target_half.effects.vignette_feather, 65.0);
        assert!((target_half.effects.grain_amount - 20.0).abs() < 1e-5);
        assert_eq!(target_half.effects.grain_size, 35.0);

        // 1.0 matches apply_to identically
        let mut target_full = EditRecipe::default();
        let mut target_compat = EditRecipe::default();
        preset.apply_to_with_amount(&mut target_full, 1.0);
        preset.apply_to(&mut target_compat);
        assert_eq!(target_full, target_compat);

        // 2.0 doubles and clamps cleanly
        let mut target_double = EditRecipe::default();
        preset.apply_to_with_amount(&mut target_double, 2.0);
        assert!((target_double.exposure - 2.0).abs() < 1e-5);
        assert!((target_double.contrast - 80.0).abs() < 1e-5);
        assert!((target_double.tone_curve.master_points[0][1] - 0.20).abs() < 1e-5);
        assert!((target_double.tone_curve.master_points[1][1] - 0.70).abs() < 1e-5);
        assert!((target_double.tone_curve.master_points[2][1] - 0.80).abs() < 1e-5);
        assert_eq!(target_double.color_grading.shadows.hue_deg, 210.0);
        assert!((target_double.color_grading.shadows.saturation - 60.0).abs() < 1e-5);
        // Highlights saturation 60 * 2.0 = 120 -> clamped to 100
        assert_eq!(target_double.color_grading.highlights.saturation, 100.0);
        assert!((target_double.color_grading.blending - 90.0).abs() < 1e-5);
        assert!((target_double.color_grading.balance - (-40.0)).abs() < 1e-5);
        assert!((target_double.detail.sharpen_amount - 120.0).abs() < 1e-5);
        assert!((target_double.calibration.red_hue - 24.0).abs() < 1e-5);
        assert!((target_double.calibration.blue_sat - (-36.0)).abs() < 1e-5);
    }

    /// Minimal pure-Rust ZIP builder for unit tests supporting Stored (0) and Deflate (8).
    fn build_test_zip(entries: &[(&str, &[u8], u16)]) -> Vec<u8> {
        use flate2::Compression;
        use flate2::write::DeflateEncoder;
        use std::io::Write;

        let mut out = Vec::new();
        let mut cd = Vec::new();

        for &(name, data, method) in entries {
            let compressed = match method {
                0 => data.to_vec(),
                8 => {
                    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                    enc.write_all(data).unwrap();
                    enc.finish().unwrap()
                }
                _ => panic!("unsupported test compression method"),
            };

            let local_offset = out.len() as u32;
            let name_bytes = name.as_bytes();
            let comp_len = compressed.len() as u32;
            let uncomp_len = data.len() as u32;

            // Local File Header
            out.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by reader)
            out.extend_from_slice(&comp_len.to_le_bytes());
            out.extend_from_slice(&uncomp_len.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&compressed);

            // Central Directory File Header
            cd.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
            cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
            cd.extend_from_slice(&comp_len.to_le_bytes());
            cd.extend_from_slice(&uncomp_len.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk number
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            cd.extend_from_slice(&local_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }

        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);

        // End of Central Directory
        let count = entries.len() as u16;
        out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len

        out
    }

    #[test]
    fn zip_reader_supports_stored_deflate_and_rejects_path_traversal() {
        let zip_bytes = build_test_zip(&[
            ("Pack/Stored.txt", b"hello stored world", 0),
            (
                "Pack/Deflated.txt",
                b"hello deflated world repeated repeated repeated repeated!",
                8,
            ),
            ("Pack/EmptyDir/", b"", 0),
        ]);

        let entries = extract_zip_entries(&zip_bytes).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, "Pack/Stored.txt");
        assert_eq!(entries[0].1, b"hello stored world");
        assert_eq!(entries[1].0, "Pack/Deflated.txt");
        assert_eq!(
            entries[1].1,
            b"hello deflated world repeated repeated repeated repeated!"
        );

        // Reject path traversal (`..`), absolute paths, and Windows drive prefixes.
        for bad_name in [
            "../evil.xmp",
            "Pack/../../evil.xmp",
            "/etc/passwd",
            "C:\\Windows\\evil.xmp",
        ] {
            let evil_zip = build_test_zip(&[(bad_name, b"bad", 0)]);
            assert!(
                extract_zip_entries(&evil_zip).is_err(),
                "expected '{bad_name}' to be rejected"
            );
        }

        assert!(extract_zip_entries(b"not a zip file").is_err());
    }

    #[test]
    fn zip_reader_rejects_overlapping_and_cumulative_zip_bombs() {
        // 1. Overlapping-entry zip bomb: two Central Directory entries pointing to the same LFH offset.
        let mut overlap_zip = Vec::new();
        let lfh_offset = 0u32;
        let payload = b"shared payload";
        let name_a = b"a.xmp";
        let name_b = b"b.xmp";

        // Single Local File Header at offset 0.
        overlap_zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        overlap_zip.extend_from_slice(&20u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes()); // stored
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u32.to_le_bytes());
        overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        overlap_zip.extend_from_slice(&(name_a.len() as u16).to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(name_a);
        overlap_zip.extend_from_slice(payload);

        // Two Central Directory headers both pointing to `lfh_offset = 0`.
        let cd_offset = overlap_zip.len() as u32;
        for name in [&name_a[..], &name_b[..]] {
            overlap_zip.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
            overlap_zip.extend_from_slice(&20u16.to_le_bytes());
            overlap_zip.extend_from_slice(&20u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u32.to_le_bytes());
            overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            overlap_zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u16.to_le_bytes());
            overlap_zip.extend_from_slice(&0u32.to_le_bytes());
            overlap_zip.extend_from_slice(&lfh_offset.to_le_bytes());
            overlap_zip.extend_from_slice(name);
        }
        let cd_size = (overlap_zip.len() as u32) - cd_offset;
        overlap_zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&2u16.to_le_bytes());
        overlap_zip.extend_from_slice(&2u16.to_le_bytes());
        overlap_zip.extend_from_slice(&cd_size.to_le_bytes());
        overlap_zip.extend_from_slice(&cd_offset.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());

        let overlap_err = extract_zip_entries(&overlap_zip)
            .expect_err("overlapping local header offsets must be rejected");
        assert!(
            overlap_err.contains("duplicate local header offset"),
            "unexpected error: {overlap_err}"
        );

        // 2. Cumulative multi-entry zip bomb: 5 deflated 30 MiB entries (each <= 32 MiB, total 150 MiB > 128 MiB).
        // Even with lied-about header uncompressed_size = 1024, actual inflated output exceeds cumulative cap.
        use flate2::Compression;
        use flate2::write::DeflateEncoder;
        use std::io::Write;

        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        let mb = vec![0u8; 1024 * 1024];
        for _ in 0..30 {
            enc.write_all(&mb).unwrap();
        }
        let deflated_30m = enc.finish().unwrap();

        let mut bomb_zip = Vec::new();
        let mut cd = Vec::new();
        for idx in 0..5u32 {
            let name = format!("entry_{idx}.xmp");
            let name_bytes = name.as_bytes();
            let lfh_off = bomb_zip.len() as u32;

            bomb_zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
            bomb_zip.extend_from_slice(&20u16.to_le_bytes());
            bomb_zip.extend_from_slice(&0u16.to_le_bytes());
            bomb_zip.extend_from_slice(&8u16.to_le_bytes()); // deflate
            bomb_zip.extend_from_slice(&0u16.to_le_bytes());
            bomb_zip.extend_from_slice(&0u16.to_le_bytes());
            bomb_zip.extend_from_slice(&0u32.to_le_bytes());
            bomb_zip.extend_from_slice(&(deflated_30m.len() as u32).to_le_bytes());
            bomb_zip.extend_from_slice(&1024u32.to_le_bytes()); // spoofed header size
            bomb_zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            bomb_zip.extend_from_slice(&0u16.to_le_bytes());
            bomb_zip.extend_from_slice(name_bytes);
            bomb_zip.extend_from_slice(&deflated_30m);

            cd.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&8u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(deflated_30m.len() as u32).to_le_bytes());
            cd.extend_from_slice(&1024u32.to_le_bytes()); // spoofed header size
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }

        let cd_off = bomb_zip.len() as u32;
        let cd_len = cd.len() as u32;
        bomb_zip.extend_from_slice(&cd);
        bomb_zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());
        bomb_zip.extend_from_slice(&5u16.to_le_bytes());
        bomb_zip.extend_from_slice(&5u16.to_le_bytes());
        bomb_zip.extend_from_slice(&cd_len.to_le_bytes());
        bomb_zip.extend_from_slice(&cd_off.to_le_bytes());
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());

        let cum_err = extract_zip_entries(&bomb_zip)
            .expect_err("cumulative multi-entry zip bomb must be rejected");
        assert!(
            cum_err.contains("cumulative decompressed size"),
            "unexpected error: {cum_err}"
        );
    }

    #[test]
    fn zip_preset_pack_import_unpacks_formats_skips_macosx_and_preserves_categories() {
        let root = unique_temp_dir("zip_pack");
        let presets_dir = root.join("user_presets");
        fs::create_dir_all(&root).unwrap();

        let xmp_stored = br#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.40" crs:Contrast2012="+12"/>"#;
        let lrt_deflated = br#"s = { title = "Velvia 50", type = "Develop", value = { settings = { Vibrance = 25, Saturation = 10 } } }"#;
        let json_preset = Preset {
            id: "json_mood".to_owned(),
            name: "Moody Blue".to_owned(),
            category: String::new(), // generic/empty -> inherits internal zip folder "Cinema"
            built_in: false,
            recipe: EditRecipe {
                temperature: -15.0,
                ..Default::default()
            },
            mask: CopySyncMask::default(),
        };
        let json_bytes = serde_json::to_vec(&json_preset).unwrap();

        let zip_bytes = build_test_zip(&[
            ("AnalogPack/Portraits/Warm Skin.xmp", xmp_stored, 0),
            ("AnalogPack/Slide/Velvia.lrtemplate", lrt_deflated, 8),
            ("AnalogPack/Cinema/Moody.rawrpreset.json", &json_bytes, 8),
            (
                "__MACOSX/AnalogPack/Portraits/._Warm Skin.xmp",
                xmp_stored,
                0,
            ),
            ("AnalogPack/Portraits/.hidden.xmp", xmp_stored, 0),
            ("AnalogPack/README.txt", b"Instructions", 0),
        ]);

        let zip_path = root.join("AnalogPack.zip");
        fs::write(&zip_path, &zip_bytes).unwrap();
        assert!(is_importable_preset_file(&zip_path));

        let report = import_presets_from_paths(&[zip_path], &presets_dir);
        assert!(
            report.failed.is_empty(),
            "unexpected failures: {:?}",
            report.failed
        );
        assert_eq!(report.imported.len(), 3);

        let warm = report
            .imported
            .iter()
            .find(|p| p.name == "Warm Skin")
            .unwrap();
        assert_eq!(warm.category, "Portraits");
        assert!((warm.recipe.exposure - 0.40).abs() < 1e-4);

        let velvia = report
            .imported
            .iter()
            .find(|p| p.name == "Velvia 50")
            .unwrap();
        assert_eq!(velvia.category, "Slide");
        assert_eq!(velvia.recipe.vibrance, 25.0);

        let moody = report
            .imported
            .iter()
            .find(|p| p.name == "Moody Blue")
            .unwrap();
        assert_eq!(moody.category, "Cinema");
        assert_eq!(moody.recipe.temperature, -15.0);

        let persisted = load_user_presets(&presets_dir);
        assert_eq!(persisted.len(), 3);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_xmp_crs_look_name_fallback_and_grayscale() {
        // 1. Missing top-level crs:Name -> falls back to crs:Look Name; honors crs:ConvertToGrayscale="True".
        let look_only_xmp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
         <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description rdf:about=""
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Contrast2012="+20">
           <crs:Look>
            <rdf:Description
              crs:Name="Adobe Monochrome"
              crs:Amount="1.000000"
              crs:ConvertToGrayscale="True"/>
           </crs:Look>
          </rdf:Description>
         </rdf:RDF>
        </x:xmpmeta>
        "#;
        let preset = parse_xmp_preset(look_only_xmp, "FallbackName").unwrap();
        assert_eq!(preset.name, "Adobe Monochrome");
        assert!(preset.mask.bw);
        assert!(preset.recipe.bw.enabled);
        assert_eq!(preset.recipe.contrast, 20.0);

        // 2. Top-level <crs:Name> element takes priority over <crs:Look crs:Name="..."> attribute.
        let top_level_wins_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure2012="+0.30">
          <crs:Name>
            <rdf:Alt>
              <rdf:li xml:lang="x-default">My Signature Preset</rdf:li>
            </rdf:Alt>
          </crs:Name>
          <crs:Look>
            <rdf:Description crs:Name="Adobe Color" crs:Amount="1.0">
              <crs:Group><rdf:Alt><rdf:li>Profiles</rdf:li></rdf:Alt></crs:Group>
              <crs:Parameters>
                <rdf:Description crs:ConvertToGrayscale="True"/>
              </crs:Parameters>
            </rdf:Description>
          </crs:Look>
        </rdf:Description>
        "#;
        let preset2 = parse_xmp_preset(top_level_wins_xmp, "Fallback2").unwrap();
        assert_eq!(preset2.name, "My Signature Preset");
        assert_eq!(preset2.category, "Imported XMP");
        assert!(preset2.recipe.bw.enabled);
        assert!(preset2.mask.bw);
    }

    #[test]
    fn xmp_develop_recipe_roundtrip_calibration_profile_hsl_and_crop() {
        let mut orig = EditRecipe {
            camera_profile: CameraProfileId::FujiClassicChrome,
            exposure: 0.75,
            contrast: 18.0,
            highlights: -35.0,
            shadows: 28.0,
            whites: 12.0,
            blacks: -15.0,
            texture: 14.0,
            clarity: 9.0,
            dehaze: 6.0,
            vibrance: 20.0,
            saturation: -8.0,
            temperature: 15.0,
            tint: -4.0,
            ..Default::default()
        };
        orig.calibration = CalibrationSettings {
            shadows_tint: -38.0,
            red_hue: 10.0,
            red_sat: -5.0,
            green_hue: 12.0,
            green_sat: -6.0,
            blue_hue: -14.0,
            blue_sat: 16.0,
        };
        orig.detail.sharpen_amount = 48.0;
        orig.detail.denoise_luma = 22.0;
        orig.detail.denoise_chroma = 30.0;
        orig.hsl.hue = [5.0, -4.0, 0.0, -12.0, 6.0, -10.0, 0.0, 3.0];
        orig.hsl.saturation = [8.0, 4.0, -10.0, -25.0, -6.0, -14.0, 2.0, -3.0];
        orig.hsl.luminance = [-2.0, 6.0, 4.0, -8.0, 0.0, -12.0, 3.0, 1.0];
        orig.bw.enabled = true;
        orig.bw.mix = [10.0, 15.0, 5.0, -10.0, -15.0, -25.0, -5.0, 0.0];
        orig.geometry.crop_rect = [0.1, 0.15, 0.85, 0.9];
        orig.geometry.straighten_deg = -3.25;

        let attrs = serialize_recipe_to_crs_attrs(&orig);
        let find_attr = |k: &str| {
            attrs
                .iter()
                .find(|(ak, _)| ak == k)
                .map(|(_, av)| av.as_str())
        };
        assert_eq!(find_attr("crs:HasSettings"), Some("True"));
        assert_eq!(find_attr("crs:Version"), Some("17.0"));
        assert_eq!(
            find_attr("crs:CameraProfile"),
            Some("Camera CLASSIC CHROME")
        );
        assert_eq!(find_attr("crs:ShadowTint"), Some("-38"));
        assert_eq!(find_attr("crs:ConvertToGrayscale"), Some("True"));
        assert_eq!(find_attr("crs:HasCrop"), Some("True"));

        // Build a standards-compliant XMP sidecar from serialized attributes
        let mut xml = String::from(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/""#,
        );
        for (k, v) in &attrs {
            xml.push_str(&format!("\n  {k}=\"{v}\""));
        }
        xml.push_str("/></rdf:RDF></x:xmpmeta>");

        let parsed = parse_xmp_develop_recipe(&xml).expect("should parse serialized XMP recipe");
        assert_eq!(parsed.camera_profile, CameraProfileId::FujiClassicChrome);
        assert!((parsed.exposure - 0.75).abs() < 1e-3);
        assert_eq!(parsed.contrast, 18.0);
        assert_eq!(parsed.highlights, -35.0);
        assert_eq!(parsed.shadows, 28.0);
        assert_eq!(parsed.whites, 12.0);
        assert_eq!(parsed.blacks, -15.0);
        assert_eq!(parsed.texture, 14.0);
        assert_eq!(parsed.clarity, 9.0);
        assert_eq!(parsed.dehaze, 6.0);
        assert_eq!(parsed.vibrance, 20.0);
        assert_eq!(parsed.saturation, -8.0);
        assert_eq!(parsed.temperature, 15.0);
        assert_eq!(parsed.tint, -4.0);
        assert_eq!(parsed.calibration, orig.calibration);
        assert_eq!(parsed.detail.sharpen_amount, 48.0);
        assert_eq!(parsed.detail.denoise_luma, 22.0);
        assert_eq!(parsed.detail.denoise_chroma, 30.0);
        assert_eq!(parsed.hsl, orig.hsl);
        assert_eq!(parsed.bw, orig.bw);
        for i in 0..4 {
            assert!((parsed.geometry.crop_rect[i] - orig.geometry.crop_rect[i]).abs() < 1e-4);
        }
        assert!((parsed.geometry.straighten_deg - (-3.25)).abs() < 1e-3);

        // Preset importer also picks up crs:ShadowTint and crs:CameraProfile
        let preset = parse_xmp_preset(&xml, "Classic Chrome Test").unwrap();
        assert_eq!(
            preset.recipe.camera_profile,
            CameraProfileId::FujiClassicChrome
        );
        assert_eq!(preset.recipe.calibration.shadows_tint, -38.0);
        assert!(preset.mask.profile);
        assert!(preset.mask.calibration);

        // Curation-only XMP sidecar (no crs:* develop settings) returns None
        let curation_only = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>"#;
        assert_eq!(parse_xmp_develop_recipe(curation_only), None);
    }

    #[test]
    fn xmp_hdr_edit_mode_two_way_roundtrip() {
        // Default SDR recipe must not emit crs:HDREditMode
        let sdr = EditRecipe::default();
        let sdr_attrs = serialize_recipe_to_crs_attrs(&sdr);
        assert!(
            !sdr_attrs.iter().any(|(k, _)| k == "crs:HDREditMode"),
            "SDR recipe should not emit crs:HDREditMode"
        );

        // HDR recipe emits ("crs:HDREditMode", "1") and roundtrips back to hdr_edit = true
        let hdr = EditRecipe {
            hdr_edit: true,
            exposure: 1.25,
            ..Default::default()
        };
        let hdr_attrs = serialize_recipe_to_crs_attrs(&hdr);
        assert!(
            hdr_attrs
                .iter()
                .any(|(k, v)| k == "crs:HDREditMode" && v == "1"),
            "HDR recipe must emit crs:HDREditMode=\"1\""
        );

        let mut xml = String::from(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/""#,
        );
        for (k, v) in &hdr_attrs {
            xml.push_str(&format!("\n  {k}=\"{v}\""));
        }
        xml.push_str("/></rdf:RDF></x:xmpmeta>");

        let parsed = parse_xmp_develop_recipe(&xml).expect("should parse HDR XMP recipe");
        assert!(parsed.hdr_edit, "crs:HDREditMode=\"1\" must parse true");
        assert!((parsed.exposure - 1.25).abs() < 1e-3);

        // Also accepts crs:HDREditMode="true" / "True" and preset import
        let true_xml = r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HDREditMode="true"/>"#;
        let parsed_true =
            parse_xmp_develop_recipe(true_xml).expect("should parse crs:HDREditMode=\"true\"");
        assert!(parsed_true.hdr_edit);
        let preset_true = parse_xmp_preset(true_xml, "HDR Preset").unwrap();
        assert!(preset_true.recipe.hdr_edit);
        assert!(preset_true.mask.light);

        // Explicit "0" / "false" keeps hdr_edit = false
        let off_xml = r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HDREditMode="0"/>"#;
        let parsed_off =
            parse_xmp_develop_recipe(off_xml).expect("should parse crs:HDREditMode=\"0\"");
        assert!(!parsed_off.hdr_edit);
    }

    #[test]
    fn import_external_adaptive_portrait_xmp_preset_saves_adaptive_without_noop_global() {
        let dir = std::env::temp_dir().join(format!(
            "rawr_test_adaptive_xmp_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let presets_dir = dir.join("presets");
        fs::create_dir_all(&presets_dir).unwrap();

        let xmp_path = dir.join("Studio Soft Portrait.xmp");
        let xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about=""
  xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
  crs:PresetType="Normal"
  crs:HasSettings="True">
  <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Studio Soft Portrait</rdf:li></rdf:Alt></crs:Name>
  <crs:MaskGroupBasedCorrections>
    <rdf:Seq>
      <rdf:li crs:What="Correction" crs:CorrectionName="Face Skin" crs:CorrectionActive="true" crs:LocalTexture="-0.45" crs:LocalClarity2012="-0.20" crs:LocalExposure2012="0.0375">
        <crs:CorrectionMasks>
          <rdf:Seq>
            <rdf:li><rdf:Description crs:What="Mask/Image" crs:MaskName="Face Skin"/></rdf:li>
          </rdf:Seq>
        </crs:CorrectionMasks>
      </rdf:li>
      <rdf:li crs:What="Correction" crs:CorrectionName="Iris and Pupil" crs:CorrectionActive="true" crs:LocalExposure2012="0.075" crs:LocalClarity2012="0.25" crs:LocalSaturation="0.20">
        <crs:CorrectionMasks>
          <rdf:Seq>
            <rdf:li crs:What="Mask/Image" crs:MaskName="Iris and Pupil"/>
          </rdf:Seq>
        </crs:CorrectionMasks>
      </rdf:li>
    </rdf:Seq>
  </crs:MaskGroupBasedCorrections>
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>"#;
        fs::write(&xmp_path, xmp).unwrap();

        let report = import_presets_from_paths(std::slice::from_ref(&xmp_path), &presets_dir);
        assert!(
            report.failed.is_empty(),
            "unexpected import failures: {:?}",
            report.failed
        );
        assert!(
            report.imported.is_empty(),
            "mask-only Adaptive .xmp should not create a no-op global preset duplicate"
        );
        assert_eq!(report.imported_adaptive.len(), 1);
        let adaptive = &report.imported_adaptive[0];
        assert_eq!(adaptive.name, "Studio Soft Portrait");
        assert_eq!(adaptive.layers.len(), 2);
        assert_eq!(
            adaptive.layers[0].source,
            crate::AiMaskSource::People {
                parts: vec![crate::PeopleMaskPart::FaceSkin],
                person_index: None,
            }
        );
        assert!((adaptive.layers[0].adjustments.texture - (-45.0)).abs() < 1e-2);
        assert_eq!(
            adaptive.layers[1].source,
            crate::AiMaskSource::People {
                parts: vec![crate::PeopleMaskPart::IrisPupil],
                person_index: None,
            }
        );
        assert!((adaptive.layers[1].adjustments.exposure - 0.30).abs() < 1e-2);

        // Verify persisted into adaptive_presets.json alongside presets_dir.
        let persisted = crate::load_user_adaptive_presets(&presets_dir);
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].name, "Studio Soft Portrait");
        assert_eq!(persisted[0].layers.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
