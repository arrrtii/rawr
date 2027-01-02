//! Independent, reversible edits for the inspection renderer. Keep raster data
//! on one working copy throughout a scan, including linked mask dependencies.
use super::super::types::MAX_LOCAL_MASKS;
use crate::{develop_panel::reset_section, i18n::tr};
use rawr_core::{AiMaskSource, EditRecipe, LocalMask};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Effect {
    Layer(usize),
    Group(&'static str),
    Mask(usize),
    Light(usize),
    Restore(usize, u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Category {
    Tone,
    Color,
    Lighting,
    Local,
    Retouch,
    Detail,
    Finish,
}
impl Category {
    pub const ALL: [Self; 7] = [
        Self::Tone,
        Self::Color,
        Self::Lighting,
        Self::Retouch,
        Self::Local,
        Self::Detail,
        Self::Finish,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Tone => tr("Tone"),
            Self::Color => tr("Color"),
            Self::Lighting => tr("Lighting"),
            Self::Local => tr("All masks"),
            Self::Retouch => tr("Retouching"),
            Self::Detail => tr("Detail"),
            Self::Finish => tr("Effects"),
        }
    }

    pub fn apply(self, r: &mut EditRecipe) {
        use Category::*;
        let keys: &[&str] = match self {
            Tone => &["Tone", "TONE_CURVE"],
            Color => &[
                "White Balance",
                "HSL",
                "COLOR_GRADING",
                "POINT_COLOR",
                "COLOR_ANCHORS",
                "BW_MIX",
                "CALIBRATION",
                "LUT",
                "Vibrance",
                "Saturation",
            ],
            Lighting => &["RELIGHT"],
            Detail => &["DETAIL", "LENS_BLUR", "Texture", "Clarity", "Dehaze"],
            Finish => &["EFFECTS"],
            Retouch => &["HEAL"],
            Local => &[],
        };
        for key in keys {
            Effect::Group(key).apply(r);
        }
        for m in &mut r.masks {
            if self == Local
                || (self == Retouch && retouch(m))
                || (self == Lighting && mapped_light(m))
            {
                m.adjustments = Default::default();
            }
        }
    }
}

fn mapped_light(m: &LocalMask) -> bool {
    m.auto_group.as_deref() == Some("light_mapping")
}

pub(super) fn retouch(mask: &LocalMask) -> bool {
    mask.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
        || mask.adjustments.skin_smooth > 0.
        || mask.sub_masks.iter().any(|s| {
            matches!(
                s.ai_source(),
                Some(AiMaskSource::People { .. } | AiMaskSource::UnderEyes { .. })
            )
        })
}

impl Effect {
    pub fn control(self) -> &'static str {
        match self {
            Self::Light(_) => "RELIGHT",
            Self::Group(
                k @ ("HSL" | "TONE_CURVE" | "COLOR_GRADING" | "POINT_COLOR" | "COLOR_ANCHORS"
                | "BW_MIX" | "CALIBRATION" | "EFFECTS" | "DETAIL" | "LENS_BLUR"
                | "LENS_CORRECTIONS"),
            ) => k,
            _ => "BASIC",
        }
    }

    pub fn title(self, r: &EditRecipe) -> String {
        match self {
            Self::Layer(i) => tr_format!("Layer {0}", i + 1),
            Self::Mask(i) | Self::Restore(i, _) => {
                tr_format!("Mask {0} · {1}", i + 1, &r.masks[i].name)
            }
            Self::Light(i) => tr_format!("Light {0}", i + 1),
            Self::Group(k) => match k {
                "TONE_CURVE" => tr("Tone Curve"),
                "HSL" => tr("HSL"),
                "POINT_COLOR" => tr("Point Color"),
                "COLOR_ANCHORS" => tr("Color Anchors"),
                "COLOR_GRADING" => tr("Color Grading"),
                "BW_MIX" => tr("B&W Mix"),
                "DETAIL" => tr("Detail"),
                "HEAL" => tr("Heal and red eye"),
                "LENS_BLUR" => tr("Lens Blur"),
                "LENS_CORRECTIONS" => tr("Lens Corrections"),
                "CALIBRATION" => tr("Calibration"),
                "EFFECTS" => tr("Effects"),
                "PROFILE" => tr("Profile and tone mapping"),
                _ => tr(k),
            }
            .to_owned(),
        }
    }

    pub fn apply(self, r: &mut EditRecipe) {
        match self {
            Self::Layer(_) => {}
            Self::Mask(i) => r.masks[i].adjustments = Default::default(),
            Self::Restore(i, amount) => {
                let m = &mut r.masks[i];
                let fraction = 1. - f32::from(amount.min(100)) / 100.;
                m.adjustments = m.adjustments.scaled(fraction);
                if let Some(base) = &mut m.base_adjustments {
                    *base = base.scaled(fraction);
                }
            }
            Self::Light(i) => {
                if let Some(r) = &mut r.relight {
                    r.lights[i].enabled = false
                }
            }
            Self::Group(k) => match k {
                "HEAL" => {
                    r.spots.clear();
                    r.red_eyes.clear();
                }
                "PROFILE" => {
                    let d = EditRecipe::default();
                    r.camera_profile = d.camera_profile;
                    r.tone_mapper = d.tone_mapper;
                }
                "LUT" => r.lut_strength = 0.,
                "Exposure" => r.exposure = 0.,
                "Contrast" => r.contrast = 0.,
                "Highlights" => r.highlights = 0.,
                "Shadows" => r.shadows = 0.,
                "Whites" => r.whites = 0.,
                "Blacks" => r.blacks = 0.,
                "Vibrance" => r.vibrance = 0.,
                "Saturation" => r.saturation = 0.,
                "Texture" => r.texture = 0.,
                "Clarity" => r.clarity = 0.,
                "Dehaze" => r.dehaze = 0.,
                _ => reset_section(r, k),
            },
        }
    }
}

pub(super) fn active(r: &EditRecipe) -> Vec<Effect> {
    let d = EditRecipe::default();
    let mut effects = Vec::new();
    for (name, on) in [
        ("Exposure", r.exposure != 0.),
        ("Contrast", r.contrast != 0.),
        ("Highlights", r.highlights != 0.),
        ("Shadows", r.shadows != 0.),
        ("Whites", r.whites != 0.),
        ("Blacks", r.blacks != 0.),
        ("Texture", r.texture != 0.),
        ("Clarity", r.clarity != 0.),
        ("Dehaze", r.dehaze != 0.),
        ("Vibrance", r.vibrance != 0.),
        ("Saturation", r.saturation != 0.),
        ("White Balance", r.temperature != 0. || r.tint != 0.),
        (
            "PROFILE",
            r.camera_profile != d.camera_profile || r.tone_mapper != d.tone_mapper,
        ),
        ("TONE_CURVE", r.tone_curve != d.tone_curve),
        ("HSL", r.hsl != d.hsl),
        ("POINT_COLOR", !r.point_colors.is_empty()),
        ("COLOR_ANCHORS", !r.color_anchors.is_empty()),
        ("COLOR_GRADING", r.color_grading != d.color_grading),
        ("BW_MIX", r.bw.enabled),
        ("CALIBRATION", r.calibration != d.calibration),
        ("LUT", r.lut_path.is_some() && r.lut_strength != 0.),
        ("DETAIL", r.detail != d.detail),
        ("EFFECTS", r.effects != d.effects),
        ("LENS_BLUR", r.lens_blur.enabled),
        ("HEAL", !r.spots.is_empty() || !r.red_eyes.is_empty()),
        ("LENS_CORRECTIONS", r.optics != d.optics),
    ] {
        if on {
            effects.push(Effect::Group(name));
        }
    }
    for (i, m) in r.masks.iter().take(MAX_LOCAL_MASKS).enumerate() {
        if m.enabled && m.opacity > 0. && m.adjustments != Default::default() {
            effects.push(Effect::Mask(i));
        }
    }
    if let Some(lights) = r.relight.as_deref().filter(|l| l.enabled) {
        for (i, l) in lights.lights.iter().enumerate() {
            if l.enabled && l.intensity > 0. {
                effects.push(Effect::Light(i));
            }
        }
    }
    effects
}

/// Keep all raster and brush payloads on one worker snapshot, even during
/// continuous restore slider movements. Only the adjustment records change.
pub(super) fn compare<T>(
    recipe: &mut EditRecipe,
    category: Category,
    measure: impl FnOnce(&EditRecipe) -> T,
) -> T {
    let masks = std::mem::take(&mut recipe.masks);
    let mut variant = recipe.clone();
    let adjustments: Vec<_> = masks.iter().map(|m| m.adjustments.clone()).collect();
    variant.masks = masks;
    category.apply(&mut variant);
    let result = measure(&variant);
    recipe.masks = variant.masks;
    for (m, saved) in recipe.masks.iter_mut().zip(adjustments) {
        m.adjustments = saved;
    }
    result
}

/// Run a single probe without cloning any mask rasters or disturbing their IDs.
pub(super) fn probe<T>(
    recipe: &mut EditRecipe,
    effect: Effect,
    measure: impl FnOnce(&EditRecipe) -> T,
) -> T {
    if let Effect::Mask(i) | Effect::Restore(i, _) = effect {
        let saved = recipe.masks[i].adjustments.clone();
        let base = recipe.masks[i].base_adjustments.clone();
        effect.apply(recipe);
        let result = measure(recipe);
        recipe.masks[i].adjustments = saved;
        recipe.masks[i].base_adjustments = base;
        return result;
    }
    let masks = std::mem::take(&mut recipe.masks);
    let mut variant = recipe.clone();
    variant.masks = masks;
    effect.apply(&mut variant);
    let result = measure(&variant);
    recipe.masks = variant.masks;
    result
}
