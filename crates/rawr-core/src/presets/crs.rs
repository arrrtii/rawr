use crate::catalog_types::CopySyncMask;
use crate::recipe::{CameraProfileId, EditRecipe};

pub(super) const XMP_BAND_SUFFIXES: [&str; 8] = [
    "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta",
];

pub(super) trait CrsParamSource {
    fn get_f32(&self, key: &str) -> Option<f32>;
    fn get_bool(&self, key: &str) -> Option<bool>;
    fn get_str(&self, key: &str) -> Option<String>;
    fn get_curve(&self, key: &str) -> Option<Vec<[f32; 2]>>;
}

/// Normalizes CRS `0..=255` curve points into sorted, deduplicated `[0.0, 1.0]` control points.
/// Deduplicates identical `x` values keeping the latest occurrence, and requires at least 2 points.
pub(super) fn normalize_curve_points(raw_points: Vec<[f32; 2]>) -> Option<Vec<[f32; 2]>> {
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

pub(super) fn parse_curve_pair_str(text: &str) -> Option<[f32; 2]> {
    let mut parts = text.split(',');
    let x = parts.next()?.trim().parse::<f32>().ok()?;
    let y = parts.next()?.trim().parse::<f32>().ok()?;
    if parts.next().is_some() || !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some([x, y])
}

/// Maps all supported CRS Develop parameters from `src` into `(EditRecipe, CopySyncMask)`.
pub(super) fn map_crs_develop_params<S: CrsParamSource>(src: &S) -> (EditRecipe, CopySyncMask) {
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
