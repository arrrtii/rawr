//! Built-in curated look presets, user preset persistence, `.xmp` & `.lrtemplate`
//! preset pack import, and strength-scaled preset application.

mod builtin;
mod crs;
mod io;
mod lrtemplate;
mod xmp;
mod xmp_masks;
mod xmp_serialize;
mod zip_pack;

#[cfg(test)]
mod tests;

pub use builtin::builtin_presets;
pub use io::{
    BatchPresetImportReport, all_presets, delete_user_preset, import_external_preset_file,
    import_presets_from_paths, is_importable_preset_file, load_user_presets, save_user_preset,
    user_preset_filename,
};
pub use lrtemplate::{import_lrtemplate_preset, parse_lrtemplate_preset};
pub use xmp::{import_xmp_preset, parse_xmp_develop_recipe, parse_xmp_preset};
pub use xmp_masks::serialize_masks_to_xmp_xml;
pub use xmp_serialize::serialize_recipe_to_crs_attrs;
pub use zip_pack::extract_zip_entries;

use crate::catalog_types::CopySyncMask;
use crate::recipe::{ColorWheel, EditRecipe};
use serde::{Deserialize, Serialize};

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
