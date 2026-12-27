use super::crs::XMP_BAND_SUFFIXES;
use crate::recipe::{ColorGradingSettings, EditRecipe};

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
