//! Granular recipe diffing and selective cross-branch adjustment copying.
//!
//! Covers every field of [`EditRecipe`] down to individual continuous sliders, per-band HSL
//! channels, individual local masks matched by stable [`LocalMask::id`], and compound panels.

use super::super::types::MAX_LOCAL_MASKS;
use crate::i18n::tr;
use rawr_core::{EditRecipe, LocalMask};
use std::collections::HashSet;

pub(super) const EPS: f32 = 1e-4;

/// High-level Develop adjustment category used to group diffs and copy toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum AdjustmentGroup {
    Profile,
    WhiteBalance,
    Light,
    Presence,
    ToneCurve,
    Hsl,
    PointColor,
    ColorGrading,
    Bw,
    Detail,
    Optics,
    Geometry,
    Effects,
    LensBlur,
    Relight,
    Calibration,
    LocalEdits,
}

impl AdjustmentGroup {
    pub(super) const ALL: [Self; 17] = [
        Self::Profile,
        Self::WhiteBalance,
        Self::Light,
        Self::Presence,
        Self::ToneCurve,
        Self::Hsl,
        Self::PointColor,
        Self::ColorGrading,
        Self::Bw,
        Self::Detail,
        Self::Optics,
        Self::Geometry,
        Self::Effects,
        Self::LensBlur,
        Self::Relight,
        Self::Calibration,
        Self::LocalEdits,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Profile => tr("Profile & Color"),
            Self::WhiteBalance => tr("White Balance"),
            Self::Light => tr("Light & Tone"),
            Self::Presence => tr("Presence"),
            Self::ToneCurve => tr("Tone Curve"),
            Self::Hsl => tr("HSL / Color"),
            Self::PointColor => tr("Point Color & Anchors"),
            Self::ColorGrading => tr("Color Grading"),
            Self::Bw => tr("Black & White"),
            Self::Detail => tr("Detail & Denoise"),
            Self::Optics => tr("Lens Corrections"),
            Self::Geometry => tr("Crop & Transform"),
            Self::Effects => tr("Effects"),
            Self::LensBlur => tr("Lens Blur"),
            Self::Relight => tr("3D Relighting"),
            Self::Calibration => tr("Calibration"),
            Self::LocalEdits => tr("Local Masks & Retouch"),
        }
    }

    pub(super) fn is_tone_and_color(self) -> bool {
        matches!(
            self,
            Self::Profile
                | Self::WhiteBalance
                | Self::Light
                | Self::Presence
                | Self::ToneCurve
                | Self::Hsl
                | Self::PointColor
                | Self::ColorGrading
                | Self::Bw
                | Self::Calibration
        )
    }
}

/// Atomic addressable adjustment inside an [`EditRecipe`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum AdjustmentKey {
    ToneMapper,
    CameraProfile,
    LutPath,
    LutStrength,
    DcpPath,
    Temperature,
    Tint,
    Exposure,
    Contrast,
    Highlights,
    Shadows,
    Whites,
    Blacks,
    HdrEdit,
    Texture,
    Clarity,
    Dehaze,
    Vibrance,
    Saturation,
    ToneCurveParametric,
    ToneCurveMaster,
    ToneCurveRed,
    ToneCurveGreen,
    ToneCurveBlue,
    HslHue(u8),
    HslSat(u8),
    HslLuma(u8),
    PointColors,
    ColorAnchors,
    GradingShadows,
    GradingMidtones,
    GradingHighlights,
    GradingBalance,
    BwEnabled,
    BwMix,
    SharpenAmount,
    SharpenRadius,
    SharpenDetail,
    SharpenMasking,
    DenoiseLuma,
    DenoiseChroma,
    OpticsProfile,
    OpticsDistortion,
    OpticsVignette,
    OpticsCaRed,
    OpticsCaBlue,
    OpticsDefringePurple,
    OpticsDefringeGreen,
    CropRect,
    StraightenDeg,
    Orientation,
    Perspective,
    VignetteAmount,
    VignetteShape,
    GrainAmount,
    GrainSize,
    LensBlur,
    Relight,
    CalShadowsTint,
    CalRedHue,
    CalRedSat,
    CalGreenHue,
    CalGreenSat,
    CalBlueHue,
    CalBlueSat,
    LocalMaskById(String),
    Spots,
    RedEyes,
}

#[derive(Clone, Copy)]
pub(super) struct ScalarMeta {
    pub min: f32,
    pub max: f32,
    pub precision: u8,
}

impl AdjustmentKey {
    pub(super) fn group(&self) -> AdjustmentGroup {
        use AdjustmentGroup as G;
        match self {
            Self::ToneMapper
            | Self::CameraProfile
            | Self::LutPath
            | Self::LutStrength
            | Self::DcpPath => G::Profile,
            Self::Temperature | Self::Tint => G::WhiteBalance,
            Self::Exposure
            | Self::Contrast
            | Self::Highlights
            | Self::Shadows
            | Self::Whites
            | Self::Blacks
            | Self::HdrEdit => G::Light,
            Self::Texture | Self::Clarity | Self::Dehaze | Self::Vibrance | Self::Saturation => {
                G::Presence
            }
            Self::ToneCurveParametric
            | Self::ToneCurveMaster
            | Self::ToneCurveRed
            | Self::ToneCurveGreen
            | Self::ToneCurveBlue => G::ToneCurve,
            Self::HslHue(_) | Self::HslSat(_) | Self::HslLuma(_) => G::Hsl,
            Self::PointColors | Self::ColorAnchors => G::PointColor,
            Self::GradingShadows
            | Self::GradingMidtones
            | Self::GradingHighlights
            | Self::GradingBalance => G::ColorGrading,
            Self::BwEnabled | Self::BwMix => G::Bw,
            Self::SharpenAmount
            | Self::SharpenRadius
            | Self::SharpenDetail
            | Self::SharpenMasking
            | Self::DenoiseLuma
            | Self::DenoiseChroma => G::Detail,
            Self::OpticsProfile
            | Self::OpticsDistortion
            | Self::OpticsVignette
            | Self::OpticsCaRed
            | Self::OpticsCaBlue
            | Self::OpticsDefringePurple
            | Self::OpticsDefringeGreen => G::Optics,
            Self::CropRect | Self::StraightenDeg | Self::Orientation | Self::Perspective => {
                G::Geometry
            }
            Self::VignetteAmount | Self::VignetteShape | Self::GrainAmount | Self::GrainSize => {
                G::Effects
            }
            Self::LensBlur => G::LensBlur,
            Self::Relight => G::Relight,
            Self::CalShadowsTint
            | Self::CalRedHue
            | Self::CalRedSat
            | Self::CalGreenHue
            | Self::CalGreenSat
            | Self::CalBlueHue
            | Self::CalBlueSat => G::Calibration,
            Self::LocalMaskById(_) | Self::Spots | Self::RedEyes => G::LocalEdits,
        }
    }

    pub(super) fn scalar_meta(&self) -> Option<ScalarMeta> {
        let m = |min, max, precision| {
            Some(ScalarMeta {
                min,
                max,
                precision,
            })
        };
        match self {
            Self::Exposure => m(-5.0, 5.0, 2),
            Self::Temperature
            | Self::Tint
            | Self::Contrast
            | Self::Highlights
            | Self::Shadows
            | Self::Whites
            | Self::Blacks
            | Self::Texture
            | Self::Clarity
            | Self::Dehaze
            | Self::Vibrance
            | Self::Saturation
            | Self::HslHue(_)
            | Self::HslSat(_)
            | Self::HslLuma(_)
            | Self::OpticsDistortion
            | Self::OpticsVignette
            | Self::OpticsCaRed
            | Self::OpticsCaBlue
            | Self::VignetteAmount
            | Self::CalShadowsTint
            | Self::CalRedHue
            | Self::CalRedSat
            | Self::CalGreenHue
            | Self::CalGreenSat
            | Self::CalBlueHue
            | Self::CalBlueSat => m(-100.0, 100.0, 0),
            Self::LutStrength
            | Self::SharpenAmount
            | Self::SharpenDetail
            | Self::SharpenMasking
            | Self::DenoiseLuma
            | Self::DenoiseChroma
            | Self::OpticsDefringePurple
            | Self::OpticsDefringeGreen
            | Self::GrainAmount
            | Self::GrainSize => m(0.0, 100.0, 0),
            Self::SharpenRadius => m(0.5, 3.0, 2),
            Self::StraightenDeg => m(-45.0, 45.0, 1),
            _ => None,
        }
    }

    pub(super) fn get_scalar(&self, r: &EditRecipe) -> Option<f32> {
        Some(match *self {
            Self::LutStrength => r.lut_strength,
            Self::Temperature => r.temperature,
            Self::Tint => r.tint,
            Self::Exposure => r.exposure,
            Self::Contrast => r.contrast,
            Self::Highlights => r.highlights,
            Self::Shadows => r.shadows,
            Self::Whites => r.whites,
            Self::Blacks => r.blacks,
            Self::Texture => r.texture,
            Self::Clarity => r.clarity,
            Self::Dehaze => r.dehaze,
            Self::Vibrance => r.vibrance,
            Self::Saturation => r.saturation,
            Self::HslHue(b) => r.hsl.hue[usize::from(b).min(7)],
            Self::HslSat(b) => r.hsl.saturation[usize::from(b).min(7)],
            Self::HslLuma(b) => r.hsl.luminance[usize::from(b).min(7)],
            Self::SharpenAmount => r.detail.sharpen_amount,
            Self::SharpenRadius => r.detail.sharpen_radius,
            Self::SharpenDetail => r.detail.sharpen_detail,
            Self::SharpenMasking => r.detail.sharpen_masking,
            Self::DenoiseLuma => r.detail.denoise_luma,
            Self::DenoiseChroma => r.detail.denoise_chroma,
            Self::OpticsDistortion => r.optics.distortion,
            Self::OpticsVignette => r.optics.vignette_fix,
            Self::OpticsCaRed => r.optics.ca_red,
            Self::OpticsCaBlue => r.optics.ca_blue,
            Self::OpticsDefringePurple => r.optics.defringe_purple,
            Self::OpticsDefringeGreen => r.optics.defringe_green,
            Self::StraightenDeg => r.geometry.straighten_deg,
            Self::VignetteAmount => r.effects.vignette_amount,
            Self::GrainAmount => r.effects.grain_amount,
            Self::GrainSize => r.effects.grain_size,
            Self::CalShadowsTint => r.calibration.shadows_tint,
            Self::CalRedHue => r.calibration.red_hue,
            Self::CalRedSat => r.calibration.red_sat,
            Self::CalGreenHue => r.calibration.green_hue,
            Self::CalGreenSat => r.calibration.green_sat,
            Self::CalBlueHue => r.calibration.blue_hue,
            Self::CalBlueSat => r.calibration.blue_sat,
            _ => return None,
        })
    }

    pub(super) fn set_scalar(&self, r: &mut EditRecipe, value: f32) {
        let Some(meta) = self.scalar_meta() else {
            return;
        };
        let clamped = if value.is_finite() {
            value.clamp(meta.min, meta.max)
        } else {
            0.0_f32.clamp(meta.min, meta.max)
        };
        match *self {
            Self::LutStrength => r.lut_strength = clamped,
            Self::Temperature => r.temperature = clamped,
            Self::Tint => r.tint = clamped,
            Self::Exposure => r.exposure = clamped,
            Self::Contrast => r.contrast = clamped,
            Self::Highlights => r.highlights = clamped,
            Self::Shadows => r.shadows = clamped,
            Self::Whites => r.whites = clamped,
            Self::Blacks => r.blacks = clamped,
            Self::Texture => r.texture = clamped,
            Self::Clarity => r.clarity = clamped,
            Self::Dehaze => r.dehaze = clamped,
            Self::Vibrance => r.vibrance = clamped,
            Self::Saturation => r.saturation = clamped,
            Self::HslHue(b) => r.hsl.hue[usize::from(b).min(7)] = clamped,
            Self::HslSat(b) => r.hsl.saturation[usize::from(b).min(7)] = clamped,
            Self::HslLuma(b) => r.hsl.luminance[usize::from(b).min(7)] = clamped,
            Self::SharpenAmount => r.detail.sharpen_amount = clamped,
            Self::SharpenRadius => r.detail.sharpen_radius = clamped,
            Self::SharpenDetail => r.detail.sharpen_detail = clamped,
            Self::SharpenMasking => r.detail.sharpen_masking = clamped,
            Self::DenoiseLuma => r.detail.denoise_luma = clamped,
            Self::DenoiseChroma => r.detail.denoise_chroma = clamped,
            Self::OpticsDistortion => r.optics.distortion = clamped,
            Self::OpticsVignette => r.optics.vignette_fix = clamped,
            Self::OpticsCaRed => r.optics.ca_red = clamped,
            Self::OpticsCaBlue => r.optics.ca_blue = clamped,
            Self::OpticsDefringePurple => r.optics.defringe_purple = clamped,
            Self::OpticsDefringeGreen => r.optics.defringe_green = clamped,
            Self::StraightenDeg => r.geometry.straighten_deg = clamped,
            Self::VignetteAmount => r.effects.vignette_amount = clamped,
            Self::GrainAmount => r.effects.grain_amount = clamped,
            Self::GrainSize => r.effects.grain_size = clamped,
            Self::CalShadowsTint => r.calibration.shadows_tint = clamped,
            Self::CalRedHue => r.calibration.red_hue = clamped,
            Self::CalRedSat => r.calibration.red_sat = clamped,
            Self::CalGreenHue => r.calibration.green_hue = clamped,
            Self::CalGreenSat => r.calibration.green_sat = clamped,
            Self::CalBlueHue => r.calibration.blue_hue = clamped,
            Self::CalBlueSat => r.calibration.blue_sat = clamped,
            _ => {}
        }
    }

    pub(super) fn equals_in(&self, a: &EditRecipe, b: &EditRecipe) -> bool {
        if let (Some(va), Some(vb)) = (self.get_scalar(a), self.get_scalar(b)) {
            return (va - vb).abs() <= EPS;
        }
        match self {
            Self::ToneMapper => a.tone_mapper == b.tone_mapper,
            Self::CameraProfile => a.camera_profile == b.camera_profile,
            Self::LutPath => a.lut_path == b.lut_path,
            Self::DcpPath => a.dcp_path == b.dcp_path,
            Self::HdrEdit => a.hdr_edit == b.hdr_edit,
            Self::ToneCurveParametric => {
                (a.tone_curve.parametric_highlights - b.tone_curve.parametric_highlights).abs()
                    <= EPS
                    && (a.tone_curve.parametric_lights - b.tone_curve.parametric_lights).abs()
                        <= EPS
                    && (a.tone_curve.parametric_darks - b.tone_curve.parametric_darks).abs() <= EPS
                    && (a.tone_curve.parametric_shadows - b.tone_curve.parametric_shadows).abs()
                        <= EPS
            }
            Self::ToneCurveMaster => a.tone_curve.master_points == b.tone_curve.master_points,
            Self::ToneCurveRed => a.tone_curve.red_points == b.tone_curve.red_points,
            Self::ToneCurveGreen => a.tone_curve.green_points == b.tone_curve.green_points,
            Self::ToneCurveBlue => a.tone_curve.blue_points == b.tone_curve.blue_points,
            Self::PointColors => a.point_colors == b.point_colors,
            Self::ColorAnchors => a.color_anchors == b.color_anchors,
            Self::GradingShadows => a.color_grading.shadows == b.color_grading.shadows,
            Self::GradingMidtones => a.color_grading.midtones == b.color_grading.midtones,
            Self::GradingHighlights => a.color_grading.highlights == b.color_grading.highlights,
            Self::GradingBalance => {
                (a.color_grading.blending - b.color_grading.blending).abs() <= EPS
                    && (a.color_grading.balance - b.color_grading.balance).abs() <= EPS
            }
            Self::BwEnabled => a.bw.enabled == b.bw.enabled,
            Self::BwMix => a.bw.mix == b.bw.mix,
            Self::OpticsProfile => {
                a.optics.enable_lens_profile == b.optics.enable_lens_profile
                    && a.optics.profile_source == b.optics.profile_source
                    && a.optics.correct_distortion == b.optics.correct_distortion
                    && a.optics.correct_tca == b.optics.correct_tca
                    && a.optics.correct_vignette == b.optics.correct_vignette
                    && a.optics.auto_scale == b.optics.auto_scale
                    && a.optics.defish_projection == b.optics.defish_projection
                    && a.optics.camera_override == b.optics.camera_override
                    && a.optics.lens_override == b.optics.lens_override
                    && a.optics.custom_lcp_path == b.optics.custom_lcp_path
            }
            Self::CropRect => a.geometry.crop_rect == b.geometry.crop_rect,
            Self::Orientation => {
                a.geometry.rotate_90 == b.geometry.rotate_90
                    && a.geometry.flip_h == b.geometry.flip_h
                    && a.geometry.flip_v == b.geometry.flip_v
            }
            Self::Perspective => {
                (a.geometry.perspective_v - b.geometry.perspective_v).abs() <= EPS
                    && (a.geometry.perspective_h - b.geometry.perspective_h).abs() <= EPS
                    && (a.geometry.perspective_aspect - b.geometry.perspective_aspect).abs() <= EPS
                    && (a.geometry.perspective_scale - b.geometry.perspective_scale).abs() <= EPS
                    && a.geometry.upright_guides == b.geometry.upright_guides
            }
            Self::VignetteShape => {
                (a.effects.vignette_midpoint - b.effects.vignette_midpoint).abs() <= EPS
                    && (a.effects.vignette_feather - b.effects.vignette_feather).abs() <= EPS
            }
            Self::LensBlur => a.lens_blur == b.lens_blur,
            Self::Relight => a.relight == b.relight,
            Self::LocalMaskById(id) => find_mask(a, id) == find_mask(b, id),
            Self::Spots => a.spots == b.spots,
            Self::RedEyes => a.red_eyes == b.red_eyes,
            _ => true,
        }
    }

    pub(super) fn copy_value(&self, src: &EditRecipe, dst: &mut EditRecipe) {
        if let Some(val) = self.get_scalar(src) {
            self.set_scalar(dst, val);
            return;
        }
        match self {
            Self::ToneMapper => dst.tone_mapper = src.tone_mapper,
            Self::CameraProfile => dst.camera_profile = src.camera_profile,
            Self::LutPath => dst.lut_path = src.lut_path.clone(),
            Self::DcpPath => dst.dcp_path = src.dcp_path.clone(),
            Self::HdrEdit => dst.hdr_edit = src.hdr_edit,
            Self::ToneCurveParametric => {
                dst.tone_curve.parametric_highlights = src.tone_curve.parametric_highlights;
                dst.tone_curve.parametric_lights = src.tone_curve.parametric_lights;
                dst.tone_curve.parametric_darks = src.tone_curve.parametric_darks;
                dst.tone_curve.parametric_shadows = src.tone_curve.parametric_shadows;
            }
            Self::ToneCurveMaster => {
                dst.tone_curve.master_points = src.tone_curve.master_points.clone();
            }
            Self::ToneCurveRed => dst.tone_curve.red_points = src.tone_curve.red_points.clone(),
            Self::ToneCurveGreen => {
                dst.tone_curve.green_points = src.tone_curve.green_points.clone();
            }
            Self::ToneCurveBlue => dst.tone_curve.blue_points = src.tone_curve.blue_points.clone(),
            Self::PointColors => dst.point_colors = src.point_colors.clone(),
            Self::ColorAnchors => dst.color_anchors = src.color_anchors.clone(),
            Self::GradingShadows => dst.color_grading.shadows = src.color_grading.shadows,
            Self::GradingMidtones => dst.color_grading.midtones = src.color_grading.midtones,
            Self::GradingHighlights => dst.color_grading.highlights = src.color_grading.highlights,
            Self::GradingBalance => {
                dst.color_grading.blending = src.color_grading.blending;
                dst.color_grading.balance = src.color_grading.balance;
            }
            Self::BwEnabled => dst.bw.enabled = src.bw.enabled,
            Self::BwMix => dst.bw.mix = src.bw.mix,
            Self::OpticsProfile => {
                dst.optics.enable_lens_profile = src.optics.enable_lens_profile;
                dst.optics.profile_source = src.optics.profile_source;
                dst.optics.correct_distortion = src.optics.correct_distortion;
                dst.optics.correct_tca = src.optics.correct_tca;
                dst.optics.correct_vignette = src.optics.correct_vignette;
                dst.optics.auto_scale = src.optics.auto_scale;
                dst.optics.defish_projection = src.optics.defish_projection;
                dst.optics.camera_override = src.optics.camera_override.clone();
                dst.optics.lens_override = src.optics.lens_override.clone();
                dst.optics.custom_lcp_path = src.optics.custom_lcp_path.clone();
            }
            Self::CropRect => dst.geometry.crop_rect = src.geometry.crop_rect,
            Self::Orientation => {
                dst.geometry.rotate_90 = src.geometry.rotate_90;
                dst.geometry.flip_h = src.geometry.flip_h;
                dst.geometry.flip_v = src.geometry.flip_v;
            }
            Self::Perspective => {
                dst.geometry.perspective_v = src.geometry.perspective_v;
                dst.geometry.perspective_h = src.geometry.perspective_h;
                dst.geometry.perspective_aspect = src.geometry.perspective_aspect;
                dst.geometry.perspective_scale = src.geometry.perspective_scale;
                dst.geometry.upright_guides = src.geometry.upright_guides.clone();
            }
            Self::VignetteShape => {
                dst.effects.vignette_midpoint = src.effects.vignette_midpoint;
                dst.effects.vignette_feather = src.effects.vignette_feather;
            }
            Self::LensBlur => dst.lens_blur = src.lens_blur.clone(),
            Self::Relight => dst.relight = src.relight.clone(),
            Self::LocalMaskById(id) => {
                match (
                    find_mask(src, id),
                    dst.masks.iter().position(|m| &m.id == id),
                ) {
                    (Some(src_mask), Some(pos)) => dst.masks[pos] = src_mask.clone(),
                    (Some(src_mask), None) => {
                        if dst.masks.len() < MAX_LOCAL_MASKS {
                            dst.masks.push(src_mask.clone());
                        }
                    }
                    (None, Some(pos)) => {
                        dst.masks.remove(pos);
                    }
                    (None, None) => {}
                }
            }
            Self::Spots => dst.spots = src.spots.clone(),
            Self::RedEyes => dst.red_eyes = src.red_eyes.clone(),
            _ => {}
        }
    }
}

/// Single atomic difference between two recipes.
#[derive(Debug, Clone)]
pub(super) struct AdjustmentChange {
    pub key: AdjustmentKey,
    pub group: AdjustmentGroup,
    pub label: String,
    pub from_value: String,
    pub to_value: String,
}

fn static_keys() -> Vec<AdjustmentKey> {
    use AdjustmentKey as K;
    let mut keys = vec![
        K::CameraProfile,
        K::ToneMapper,
        K::LutPath,
        K::LutStrength,
        K::DcpPath,
        K::Temperature,
        K::Tint,
        K::Exposure,
        K::Contrast,
        K::Highlights,
        K::Shadows,
        K::Whites,
        K::Blacks,
        K::HdrEdit,
        K::Texture,
        K::Clarity,
        K::Dehaze,
        K::Vibrance,
        K::Saturation,
        K::ToneCurveParametric,
        K::ToneCurveMaster,
        K::ToneCurveRed,
        K::ToneCurveGreen,
        K::ToneCurveBlue,
    ];
    for band in 0u8..8 {
        keys.push(K::HslHue(band));
        keys.push(K::HslSat(band));
        keys.push(K::HslLuma(band));
    }
    keys.extend([
        K::PointColors,
        K::ColorAnchors,
        K::GradingShadows,
        K::GradingMidtones,
        K::GradingHighlights,
        K::GradingBalance,
        K::BwEnabled,
        K::BwMix,
        K::SharpenAmount,
        K::SharpenRadius,
        K::SharpenDetail,
        K::SharpenMasking,
        K::DenoiseLuma,
        K::DenoiseChroma,
        K::OpticsProfile,
        K::OpticsDistortion,
        K::OpticsVignette,
        K::OpticsCaRed,
        K::OpticsCaBlue,
        K::OpticsDefringePurple,
        K::OpticsDefringeGreen,
        K::CropRect,
        K::StraightenDeg,
        K::Orientation,
        K::Perspective,
        K::VignetteAmount,
        K::VignetteShape,
        K::GrainAmount,
        K::GrainSize,
        K::LensBlur,
        K::Relight,
        K::CalShadowsTint,
        K::CalRedHue,
        K::CalRedSat,
        K::CalGreenHue,
        K::CalGreenSat,
        K::CalBlueHue,
        K::CalBlueSat,
        K::Spots,
        K::RedEyes,
    ]);
    keys
}

/// Computes every atomic adjustment that differs between `from` and `to`.
pub(super) fn diff_recipes(from: &EditRecipe, to: &EditRecipe) -> Vec<AdjustmentChange> {
    let mut keys = static_keys();
    let mut seen_masks = HashSet::new();
    for mask in from.masks.iter().chain(to.masks.iter()) {
        if seen_masks.insert(mask.id.clone()) {
            keys.push(AdjustmentKey::LocalMaskById(mask.id.clone()));
        }
    }

    let ctx = [to, from];
    let mut out = Vec::new();
    for key in keys {
        if !key.equals_in(from, to) {
            out.push(AdjustmentChange {
                group: key.group(),
                label: key.label(&ctx),
                from_value: key.format_value(from),
                to_value: key.format_value(to),
                key,
            });
        }
    }
    out
}

/// Compact human-readable diff summary cached on each visual graph row.
pub(super) fn summarize_step_diff(from: &EditRecipe, to: &EditRecipe) -> String {
    let changes = diff_recipes(from, to);
    let count = changes.len();
    if count == 0 {
        return tr("No recipe change").to_owned();
    }
    let preview: Vec<String> = changes
        .iter()
        .take(3)
        .map(|c| format!("{} {}", c.label, c.to_value))
        .collect();
    if count <= 3 {
        preview.join(" · ")
    } else {
        tr_format!("{0} · +{1} more", preview.join(" · "), count - 3)
    }
}

/// Copies only `selected_keys` from `src` onto a clone of `dst`, marking AI masks stale
/// if geometry changed so RAWr's AI mask geometry invariant stays intact.
pub(super) fn copy_selected_adjustments(
    src: &EditRecipe,
    dst: &EditRecipe,
    selected_keys: &HashSet<AdjustmentKey>,
) -> EditRecipe {
    let mut next = dst.clone();
    for key in selected_keys {
        key.copy_value(src, &mut next);
    }
    mark_ai_masks_stale_on_geometry_change(dst, &mut next);
    next
}

pub(super) fn mark_ai_masks_stale_on_geometry_change(before: &EditRecipe, after: &mut EditRecipe) {
    if before.geometry != after.geometry {
        for mask in &mut after.masks {
            if mask.has_ai_source() {
                mask.ai_stale = true;
            }
        }
    }
}

pub(super) fn find_mask<'a>(recipe: &'a EditRecipe, id: &str) -> Option<&'a LocalMask> {
    recipe.masks.iter().find(|m| m.id == id)
}
