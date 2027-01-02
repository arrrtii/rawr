//! Human-readable localized labels and value formatting for [`AdjustmentKey`].

use super::recipe_diff::{AdjustmentKey, EPS, find_mask};
use crate::i18n::tr;
use rawr_core::{ColorWheel, EditRecipe, HslSettings};

impl AdjustmentKey {
    pub(super) fn label(&self, context_recipes: &[&EditRecipe]) -> String {
        match self {
            Self::ToneMapper => tr("Tone Mapper").to_owned(),
            Self::CameraProfile => tr("Camera Profile").to_owned(),
            Self::LutPath => tr("3D LUT File").to_owned(),
            Self::LutStrength => tr("LUT Strength").to_owned(),
            Self::DcpPath => tr("DCP Profile").to_owned(),
            Self::Temperature => tr("Temperature").to_owned(),
            Self::Tint => tr("Tint").to_owned(),
            Self::Exposure => tr("Exposure").to_owned(),
            Self::Contrast => tr("Contrast").to_owned(),
            Self::Highlights => tr("Highlights").to_owned(),
            Self::Shadows => tr("Shadows").to_owned(),
            Self::Whites => tr("Whites").to_owned(),
            Self::Blacks => tr("Blacks").to_owned(),
            Self::HdrEdit => tr("HDR Edit Mode").to_owned(),
            Self::Texture => tr("Texture").to_owned(),
            Self::Clarity => tr("Clarity").to_owned(),
            Self::Dehaze => tr("Dehaze").to_owned(),
            Self::Vibrance => tr("Vibrance").to_owned(),
            Self::Saturation => tr("Saturation").to_owned(),
            Self::ToneCurveParametric => tr("Parametric Curve").to_owned(),
            Self::ToneCurveMaster => tr("Master Curve").to_owned(),
            Self::ToneCurveRed => tr("Red Curve").to_owned(),
            Self::ToneCurveGreen => tr("Green Curve").to_owned(),
            Self::ToneCurveBlue => tr("Blue Curve").to_owned(),
            Self::HslHue(b) => tr_format!("{0} Hue", tr(hsl_band_name(*b))),
            Self::HslSat(b) => tr_format!("{0} Saturation", tr(hsl_band_name(*b))),
            Self::HslLuma(b) => tr_format!("{0} Luminance", tr(hsl_band_name(*b))),
            Self::PointColors => tr("Point Color Swatches").to_owned(),
            Self::ColorAnchors => tr("Color Anchors").to_owned(),
            Self::GradingShadows => tr("Shadows Grade").to_owned(),
            Self::GradingMidtones => tr("Midtones Grade").to_owned(),
            Self::GradingHighlights => tr("Highlights Grade").to_owned(),
            Self::GradingBalance => tr("Grading Balance & Blend").to_owned(),
            Self::BwEnabled => tr("Black & White Mode").to_owned(),
            Self::BwMix => tr("B&W Channel Mix").to_owned(),
            Self::SharpenAmount => tr("Sharpen Amount").to_owned(),
            Self::SharpenRadius => tr("Sharpen Radius").to_owned(),
            Self::SharpenDetail => tr("Sharpen Detail").to_owned(),
            Self::SharpenMasking => tr("Sharpen Masking").to_owned(),
            Self::DenoiseLuma => tr("Luminance Denoise").to_owned(),
            Self::DenoiseChroma => tr("Color Denoise").to_owned(),
            Self::OpticsProfile => tr("Lens Profile Options").to_owned(),
            Self::OpticsDistortion => tr("Manual Distortion").to_owned(),
            Self::OpticsVignette => tr("Lens Vignette Fix").to_owned(),
            Self::OpticsCaRed => tr("CA Red / Cyan").to_owned(),
            Self::OpticsCaBlue => tr("CA Blue / Yellow").to_owned(),
            Self::OpticsDefringePurple => tr("Purple Defringe").to_owned(),
            Self::OpticsDefringeGreen => tr("Green Defringe").to_owned(),
            Self::CropRect => tr("Crop Area").to_owned(),
            Self::StraightenDeg => tr("Straighten Angle").to_owned(),
            Self::Orientation => tr("Rotate / Flip").to_owned(),
            Self::Perspective => tr("Perspective Upright").to_owned(),
            Self::VignetteAmount => tr("Vignette Amount").to_owned(),
            Self::VignetteShape => tr("Vignette Midpoint & Feather").to_owned(),
            Self::GrainAmount => tr("Film Grain Amount").to_owned(),
            Self::GrainSize => tr("Film Grain Size").to_owned(),
            Self::LensBlur => tr("Lens Blur").to_owned(),
            Self::Relight => tr("3D Relighting").to_owned(),
            Self::CalShadowsTint => tr("Shadows Tint").to_owned(),
            Self::CalRedHue => tr("Red Primary Hue").to_owned(),
            Self::CalRedSat => tr("Red Primary Sat").to_owned(),
            Self::CalGreenHue => tr("Green Primary Hue").to_owned(),
            Self::CalGreenSat => tr("Green Primary Sat").to_owned(),
            Self::CalBlueHue => tr("Blue Primary Hue").to_owned(),
            Self::CalBlueSat => tr("Blue Primary Sat").to_owned(),
            Self::LocalMaskById(id) => {
                let name = context_recipes
                    .iter()
                    .find_map(|r| {
                        r.masks
                            .iter()
                            .find(|m| &m.id == id)
                            .map(|m| m.name.as_str())
                    })
                    .unwrap_or(id.as_str());
                tr_format!("Mask: {0}", name)
            }
            Self::Spots => tr("Spot Heal / Clone").to_owned(),
            Self::RedEyes => tr("Red-Eye Patches").to_owned(),
        }
    }

    pub(super) fn format_value(&self, r: &EditRecipe) -> String {
        if let (Some(v), Some(meta)) = (self.get_scalar(r), self.scalar_meta()) {
            return format_signed_scalar(v, meta.precision);
        }
        match self {
            Self::ToneMapper => r.tone_mapper.label().to_owned(),
            Self::CameraProfile => r.camera_profile.label().to_owned(),
            Self::LutPath => path_tail_or_none(r.lut_path.as_deref()),
            Self::DcpPath => path_tail_or_none(r.dcp_path.as_deref()),
            Self::HdrEdit | Self::BwEnabled => {
                let on = matches!(self, Self::HdrEdit) && r.hdr_edit
                    || matches!(self, Self::BwEnabled) && r.bw.enabled;
                if on { tr("On") } else { tr("Off") }.to_owned()
            }
            Self::ToneCurveParametric => format!(
                "{:+.0}/{:+.0}/{:+.0}/{:+.0}",
                r.tone_curve.parametric_shadows,
                r.tone_curve.parametric_darks,
                r.tone_curve.parametric_lights,
                r.tone_curve.parametric_highlights
            ),
            Self::ToneCurveMaster => tr_format!("{0} pts", r.tone_curve.master_points.len()),
            Self::ToneCurveRed => tr_format!("{0} pts", r.tone_curve.red_points.len()),
            Self::ToneCurveGreen => tr_format!("{0} pts", r.tone_curve.green_points.len()),
            Self::ToneCurveBlue => tr_format!("{0} pts", r.tone_curve.blue_points.len()),
            Self::PointColors => tr_format!("{0} swatch(es)", r.point_colors.len()),
            Self::ColorAnchors => tr_format!("{0} anchor(s)", r.color_anchors.len()),
            Self::GradingShadows => format_wheel(r.color_grading.shadows),
            Self::GradingMidtones => format_wheel(r.color_grading.midtones),
            Self::GradingHighlights => format_wheel(r.color_grading.highlights),
            Self::GradingBalance => format!(
                "Bal {:+.0} / Bl {:.0}",
                r.color_grading.balance, r.color_grading.blending
            ),
            Self::BwMix => tr("Custom mix").to_owned(),
            Self::OpticsProfile => {
                if r.optics.enable_lens_profile {
                    r.optics.profile_source.label().to_owned()
                } else {
                    tr("Off").to_owned()
                }
            }
            Self::CropRect => {
                let [l, t, ri, b] = r.geometry.crop_rect;
                format!("{:.0}%x{:.0}%", (ri - l) * 100.0, (b - t) * 100.0)
            }
            Self::Orientation => format!(
                "{}°{}{}",
                u16::from(r.geometry.rotate_90) * 90,
                if r.geometry.flip_h { " H" } else { "" },
                if r.geometry.flip_v { " V" } else { "" }
            ),
            Self::Perspective => format!(
                "V{:+.0} H{:+.0}",
                r.geometry.perspective_v, r.geometry.perspective_h
            ),
            Self::VignetteShape => format!(
                "Mid {:.0} / Fth {:.0}",
                r.effects.vignette_midpoint, r.effects.vignette_feather
            ),
            Self::LensBlur => {
                if r.lens_blur.enabled {
                    format!("{:.0}%", r.lens_blur.blur_amount)
                } else {
                    tr("Off").to_owned()
                }
            }
            Self::Relight => match &r.relight {
                Some(rl) if rl.enabled => tr_format!("{0} light(s)", rl.lights.len()),
                _ => tr("Off").to_owned(),
            },
            Self::LocalMaskById(id) => match find_mask(r, id) {
                Some(m) if m.enabled => tr_format!("Active ({0}%)", (m.opacity * 100.0).round()),
                Some(_) => tr("Disabled").to_owned(),
                None => tr("Absent").to_owned(),
            },
            Self::Spots => tr_format!("{0} spot(s)", r.spots.len()),
            Self::RedEyes => tr_format!("{0} patch(es)", r.red_eyes.len()),
            _ => String::new(),
        }
    }
}

pub(super) fn format_signed_scalar(value: f32, precision: u8) -> String {
    let clean = if value.abs() < 0.004 { 0.0 } else { value };
    match precision {
        2 => format!("{clean:+.2}"),
        1 => format!("{clean:+.1}"),
        _ => format!("{clean:+.0}"),
    }
}

fn hsl_band_name(band: u8) -> &'static str {
    HslSettings::BAND_NAMES[usize::from(band).min(7)]
}

fn format_wheel(w: ColorWheel) -> String {
    if w.saturation.abs() <= EPS && w.luminance.abs() <= EPS {
        tr("Neutral").to_owned()
    } else {
        format!(
            "H{:.0}° S{:.0} L{:+.0}",
            w.hue_deg, w.saturation, w.luminance
        )
    }
}

fn path_tail_or_none(path: Option<&str>) -> String {
    match path {
        Some(p) => std::path::Path::new(p)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| p.to_owned()),
        None => tr("None").to_owned(),
    }
}
