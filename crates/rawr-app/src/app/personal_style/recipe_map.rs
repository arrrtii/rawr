//! Mapping between editable `EditRecipe` Develop sliders and the 65-D continuous target vector,
//! plus user-editable profile controls (`ProfileControls`, `GroupToggles`, `ProfileBias`).

use crate::i18n::tr;
use rawr_core::{CameraProfileId, ColorWheel, EditRecipe, ToneMapper};
use serde::{Deserialize, Serialize};

pub(super) const TARGET_DIM: usize = 65;

pub(super) const T_EXPOSURE: usize = 0;
pub(super) const T_CONTRAST: usize = 1;
const T_HIGHLIGHTS: usize = 2;
const T_SHADOWS: usize = 3;
const T_WHITES: usize = 4;
pub(super) const T_BLACKS: usize = 5;
pub(super) const T_TEMPERATURE: usize = 6;
const T_TINT: usize = 7;
const T_TEXTURE: usize = 8;
const T_CLARITY: usize = 9;
const T_DEHAZE: usize = 10;
const T_VIBRANCE: usize = 11;
const T_SATURATION: usize = 12;
const T_CURVE_HI: usize = 13;
const T_CURVE_LT: usize = 14;
const T_CURVE_DK: usize = 15;
const T_CURVE_SH: usize = 16;
const T_HSL_HUE_START: usize = 17;
const T_HSL_SAT_START: usize = 25;
const T_HSL_LUM_START: usize = 33;
const T_GRADE_START: usize = 41;
const T_GRADE_BLENDING: usize = 50;
const T_GRADE_BALANCE: usize = 51;
const T_SHARPEN: usize = 52;
const T_DENOISE_LUMA: usize = 53;
const T_DENOISE_CHROMA: usize = 54;
const T_VIGNETTE: usize = 55;
const T_GRAIN: usize = 56;
const T_BW_MIX_START: usize = 57;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub(super) enum ApplyMode {
    #[default]
    ReplaceGroups,
    BlendWithCurrent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct GroupToggles {
    pub light: bool,
    pub white_balance: bool,
    pub presence: bool,
    pub tone_curve: bool,
    pub color: bool,
    pub finishing: bool,
    pub profile_look: bool,
}

impl Default for GroupToggles {
    fn default() -> Self {
        Self {
            light: true,
            white_balance: true,
            presence: true,
            tone_curve: true,
            color: true,
            finishing: true,
            profile_look: true,
        }
    }
}

impl GroupToggles {
    pub(super) fn any_enabled(&self) -> bool {
        self.light
            || self.white_balance
            || self.presence
            || self.tone_curve
            || self.color
            || self.finishing
            || self.profile_look
    }
}

/// Persistent user-editable bias nudges layered on top of predicted sliders.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub(super) struct ProfileBias {
    pub exposure: f32,
    pub contrast: f32,
    pub temperature: f32,
    pub tint: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub vibrance: f32,
    pub saturation: f32,
}

impl ProfileBias {
    pub(super) fn is_zero(&self) -> bool {
        self.exposure.abs() < 1e-4
            && self.contrast.abs() < 1e-4
            && self.temperature.abs() < 1e-4
            && self.tint.abs() < 1e-4
            && self.highlights.abs() < 1e-4
            && self.shadows.abs() < 1e-4
            && self.vibrance.abs() < 1e-4
            && self.saturation.abs() < 1e-4
    }

    pub(super) fn sanitize(&mut self) {
        self.exposure = finite_or(self.exposure, 0.0).clamp(-2.0, 2.0);
        self.contrast = finite_or(self.contrast, 0.0).clamp(-40.0, 40.0);
        self.temperature = finite_or(self.temperature, 0.0).clamp(-40.0, 40.0);
        self.tint = finite_or(self.tint, 0.0).clamp(-40.0, 40.0);
        self.highlights = finite_or(self.highlights, 0.0).clamp(-40.0, 40.0);
        self.shadows = finite_or(self.shadows, 0.0).clamp(-40.0, 40.0);
        self.vibrance = finite_or(self.vibrance, 0.0).clamp(-40.0, 40.0);
        self.saturation = finite_or(self.saturation, 0.0).clamp(-40.0, 40.0);
    }

    pub(super) fn offset_for(&self, idx: usize) -> f32 {
        match idx {
            T_EXPOSURE => self.exposure,
            T_CONTRAST => self.contrast,
            T_HIGHLIGHTS => self.highlights,
            T_SHADOWS => self.shadows,
            T_TEMPERATURE => self.temperature,
            T_TINT => self.tint,
            T_VIBRANCE => self.vibrance,
            T_SATURATION => self.saturation,
            _ => 0.0,
        }
    }
}

/// Editable controls persisted on each named profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct ProfileControls {
    /// Intensity scaling in `[0.0, 1.5]`.
    pub strength: f32,
    /// `0.0` = static learned average look, `1.0` = full condition-adaptive prediction.
    pub adaptivity: f32,
    pub apply_mode: ApplyMode,
    pub groups: GroupToggles,
    pub bias: ProfileBias,
}

impl Default for ProfileControls {
    fn default() -> Self {
        Self {
            strength: 1.0,
            adaptivity: 1.0,
            apply_mode: ApplyMode::ReplaceGroups,
            groups: GroupToggles::default(),
            bias: ProfileBias::default(),
        }
    }
}

impl ProfileControls {
    pub(super) fn sanitize(&mut self) {
        self.strength = finite_or(self.strength, 1.0).clamp(0.0, 1.5);
        self.adaptivity = finite_or(self.adaptivity, 1.0).clamp(0.0, 1.0);
        self.bias.sanitize();
    }
}

pub(super) struct SliderDiff {
    pub label: &'static str,
    pub current: f32,
    pub proposed: f32,
    pub adaptive_delta: f32,
    pub precision: u8,
}

#[inline]
pub(super) fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

pub(super) fn target_neutral(idx: usize) -> f32 {
    if idx == T_GRADE_BLENDING { 50.0 } else { 0.0 }
}

pub(super) fn target_bounds(idx: usize) -> (f32, f32) {
    match idx {
        T_EXPOSURE => (-5.0, 5.0),
        T_GRADE_BLENDING | T_DENOISE_LUMA | T_DENOISE_CHROMA | T_GRAIN => (0.0, 100.0),
        T_SHARPEN => (0.0, 150.0),
        _ => (-100.0, 100.0),
    }
}

pub(super) fn target_envelope_pad(idx: usize) -> f32 {
    match idx {
        T_EXPOSURE => 0.45,
        T_SHARPEN => 15.0,
        _ => 12.0,
    }
}

fn target_group_enabled(idx: usize, g: &GroupToggles) -> bool {
    match idx {
        T_EXPOSURE..=T_BLACKS => g.light,
        T_TEMPERATURE..=T_TINT => g.white_balance,
        T_TEXTURE..=T_SATURATION => g.presence,
        T_CURVE_HI..=T_CURVE_SH => g.tone_curve,
        T_HSL_HUE_START..=T_GRADE_BALANCE => g.color,
        T_SHARPEN..=T_GRAIN => g.finishing,
        T_BW_MIX_START..=64 => g.profile_look,
        _ => false,
    }
}

fn encode_wheel(w: ColorWheel) -> [f32; 3] {
    let rad = w.hue_deg.to_radians();
    let sat = w.saturation.clamp(0.0, 100.0);
    [
        sat * rad.cos(),
        sat * rad.sin(),
        w.luminance.clamp(-100.0, 100.0),
    ]
}

fn decode_wheel(x: f32, y: f32, luma: f32) -> ColorWheel {
    let sat = x.hypot(y).clamp(0.0, 100.0);
    let hue_deg = if sat < 0.15 {
        0.0
    } else {
        y.atan2(x).to_degrees().rem_euclid(360.0)
    };
    ColorWheel {
        hue_deg,
        saturation: if sat < 0.15 { 0.0 } else { sat },
        luminance: luma.clamp(-100.0, 100.0),
    }
}

pub(super) fn extract_target_vector(recipe: &EditRecipe) -> Vec<f32> {
    let mut t = vec![0.0f32; TARGET_DIM];
    t[T_EXPOSURE] = recipe.exposure;
    t[T_CONTRAST] = recipe.contrast;
    t[T_HIGHLIGHTS] = recipe.highlights;
    t[T_SHADOWS] = recipe.shadows;
    t[T_WHITES] = recipe.whites;
    t[T_BLACKS] = recipe.blacks;
    t[T_TEMPERATURE] = recipe.temperature;
    t[T_TINT] = recipe.tint;
    t[T_TEXTURE] = recipe.texture;
    t[T_CLARITY] = recipe.clarity;
    t[T_DEHAZE] = recipe.dehaze;
    t[T_VIBRANCE] = recipe.vibrance;
    t[T_SATURATION] = recipe.saturation;
    t[T_CURVE_HI] = recipe.tone_curve.parametric_highlights;
    t[T_CURVE_LT] = recipe.tone_curve.parametric_lights;
    t[T_CURVE_DK] = recipe.tone_curve.parametric_darks;
    t[T_CURVE_SH] = recipe.tone_curve.parametric_shadows;
    t[T_HSL_HUE_START..T_HSL_HUE_START + 8].copy_from_slice(&recipe.hsl.hue);
    t[T_HSL_SAT_START..T_HSL_SAT_START + 8].copy_from_slice(&recipe.hsl.saturation);
    t[T_HSL_LUM_START..T_HSL_LUM_START + 8].copy_from_slice(&recipe.hsl.luminance);
    let sh = encode_wheel(recipe.color_grading.shadows);
    let mid = encode_wheel(recipe.color_grading.midtones);
    let hi = encode_wheel(recipe.color_grading.highlights);
    t[T_GRADE_START..T_GRADE_START + 3].copy_from_slice(&sh);
    t[T_GRADE_START + 3..T_GRADE_START + 6].copy_from_slice(&mid);
    t[T_GRADE_START + 6..T_GRADE_START + 9].copy_from_slice(&hi);
    t[T_GRADE_BLENDING] = recipe.color_grading.blending;
    t[T_GRADE_BALANCE] = recipe.color_grading.balance;
    t[T_SHARPEN] = recipe.detail.sharpen_amount;
    t[T_DENOISE_LUMA] = recipe.detail.denoise_luma;
    t[T_DENOISE_CHROMA] = recipe.detail.denoise_chroma;
    t[T_VIGNETTE] = recipe.effects.vignette_amount;
    t[T_GRAIN] = recipe.effects.grain_amount;
    t[T_BW_MIX_START..T_BW_MIX_START + 8].copy_from_slice(&recipe.bw.mix);
    for (idx, val) in t.iter_mut().enumerate() {
        let (lo, hi_b) = target_bounds(idx);
        *val = finite_or(*val, target_neutral(idx)).clamp(lo, hi_b);
    }
    t
}

/// Returns `true` when `recipe` contains at least one non-neutral learnable Develop edit.
pub(super) fn has_learnable_edits(recipe: &EditRecipe) -> bool {
    if recipe.bw.enabled
        || recipe.camera_profile != CameraProfileId::default()
        || recipe.tone_mapper != ToneMapper::default()
    {
        return true;
    }
    let targets = extract_target_vector(recipe);
    targets
        .iter()
        .enumerate()
        .any(|(idx, &v)| (v - target_neutral(idx)).abs() > 1e-3)
}

pub(super) fn apply_targets_to_recipe(
    base: &EditRecipe,
    targets: &[f32; TARGET_DIM],
    discrete: (Option<CameraProfileId>, Option<ToneMapper>, Option<bool>),
    controls: &ProfileControls,
) -> (EditRecipe, usize) {
    let current = extract_target_vector(base);
    let blend_t = finite_or(controls.strength, 1.0).clamp(0.0, 1.0);
    let mut final_vec = [0.0f32; TARGET_DIM];
    let mut changed = 0usize;

    for idx in 0..TARGET_DIM {
        if !target_group_enabled(idx, &controls.groups) {
            final_vec[idx] = current[idx];
            continue;
        }
        let (dom_lo, dom_hi) = target_bounds(idx);
        let proposed = match controls.apply_mode {
            ApplyMode::ReplaceGroups => targets[idx],
            ApplyMode::BlendWithCurrent => {
                let full = if controls.strength <= 1.0 && controls.strength > 1e-4 {
                    let neutral = target_neutral(idx);
                    let bias = controls.bias.offset_for(idx);
                    let pred_only = (targets[idx] - bias - neutral) / controls.strength;
                    (neutral + pred_only + bias).clamp(dom_lo, dom_hi)
                } else {
                    targets[idx]
                };
                (current[idx] + blend_t * (full - current[idx])).clamp(dom_lo, dom_hi)
            }
        };
        let snapped = snap_slider_value(idx, proposed);
        if (snapped - current[idx]).abs() > slider_epsilon(idx) {
            changed += 1;
        }
        final_vec[idx] = snapped;
    }

    let mut next = base.clone();
    write_targets_to_recipe(&mut next, &final_vec, &controls.groups);

    let (camera_profile, tone_mapper, bw_enabled) = discrete;
    if controls.groups.profile_look && controls.strength > 0.05 {
        if let Some(cp) = camera_profile
            && next.camera_profile != cp
        {
            next.camera_profile = cp;
            changed += 1;
        }
        if let Some(tm) = tone_mapper
            && next.tone_mapper != tm
        {
            next.tone_mapper = tm;
            changed += 1;
        }
        if bw_enabled == Some(true) && !next.bw.enabled {
            next.bw.enabled = true;
            changed += 1;
        }
    }
    (next, changed)
}

pub(super) fn build_slider_diffs(
    targets: &[f32; TARGET_DIM],
    baseline: &[f32; TARGET_DIM],
    current: &EditRecipe,
    proposed: &EditRecipe,
) -> Vec<SliderDiff> {
    let cur_v = extract_target_vector(current);
    let prop_v = extract_target_vector(proposed);
    let rows: [(usize, &'static str, u8); 18] = [
        (T_EXPOSURE, tr("Exposure"), 2),
        (T_CONTRAST, tr("Contrast"), 0),
        (T_HIGHLIGHTS, tr("Highlights"), 0),
        (T_SHADOWS, tr("Shadows"), 0),
        (T_WHITES, tr("Whites"), 0),
        (T_BLACKS, tr("Blacks"), 0),
        (T_TEMPERATURE, tr("Temperature"), 0),
        (T_TINT, tr("Tint"), 0),
        (T_TEXTURE, tr("Texture"), 0),
        (T_CLARITY, tr("Clarity"), 0),
        (T_DEHAZE, tr("Dehaze"), 0),
        (T_VIBRANCE, tr("Vibrance"), 0),
        (T_SATURATION, tr("Saturation"), 0),
        (T_SHARPEN, tr("Sharpening"), 0),
        (T_DENOISE_LUMA, tr("Luma Denoise"), 0),
        (T_DENOISE_CHROMA, tr("Color Denoise"), 0),
        (T_VIGNETTE, tr("Vignette"), 0),
        (T_GRAIN, tr("Grain"), 0),
    ];

    rows.into_iter()
        .filter_map(|(idx, label, precision)| {
            let c = cur_v[idx];
            let p = prop_v[idx];
            let eps = slider_epsilon(idx);
            if (p - c).abs() <= eps && (p - target_neutral(idx)).abs() <= eps {
                return None;
            }
            Some(SliderDiff {
                label,
                current: c,
                proposed: p,
                adaptive_delta: targets[idx] - baseline[idx],
                precision,
            })
        })
        .collect()
}

pub(super) fn build_extra_notes(
    current: &EditRecipe,
    proposed: &EditRecipe,
    controls: &ProfileControls,
) -> Vec<String> {
    let mut notes = Vec::new();
    if controls.groups.tone_curve && proposed.tone_curve != current.tone_curve {
        notes.push(tr("Parametric Tone Curve updated").to_owned());
    }
    if controls.groups.color && proposed.hsl != current.hsl {
        notes.push(tr("HSL color mixer bands updated").to_owned());
    }
    if controls.groups.color && proposed.color_grading != current.color_grading {
        notes.push(tr("3-Way Color Grading wheels updated").to_owned());
    }
    if controls.groups.profile_look {
        if proposed.camera_profile != current.camera_profile {
            notes.push(tr_format!(
                "Camera Profile: {0}",
                proposed.camera_profile.label()
            ));
        }
        if proposed.tone_mapper != current.tone_mapper {
            notes.push(tr_format!("Tone Mapper: {0}", proposed.tone_mapper.label()));
        }
        if proposed.bw.enabled != current.bw.enabled && proposed.bw.enabled {
            notes.push(tr("Black & White mode enabled").to_owned());
        }
    }
    notes
}

fn slider_epsilon(idx: usize) -> f32 {
    if idx == T_EXPOSURE { 0.005 } else { 0.25 }
}

fn snap_slider_value(idx: usize, val: f32) -> f32 {
    let (lo, hi) = target_bounds(idx);
    let clamped = finite_or(val, target_neutral(idx)).clamp(lo, hi);
    if idx == T_EXPOSURE {
        (clamped * 100.0).round() / 100.0
    } else {
        (clamped * 2.0).round() / 2.0
    }
}

fn write_targets_to_recipe(dst: &mut EditRecipe, v: &[f32; TARGET_DIM], g: &GroupToggles) {
    if g.light {
        dst.exposure = v[T_EXPOSURE];
        dst.contrast = v[T_CONTRAST];
        dst.highlights = v[T_HIGHLIGHTS];
        dst.shadows = v[T_SHADOWS];
        dst.whites = v[T_WHITES];
        dst.blacks = v[T_BLACKS];
    }
    if g.white_balance {
        dst.temperature = v[T_TEMPERATURE];
        dst.tint = v[T_TINT];
    }
    if g.presence {
        dst.texture = v[T_TEXTURE];
        dst.clarity = v[T_CLARITY];
        dst.dehaze = v[T_DEHAZE];
        dst.vibrance = v[T_VIBRANCE];
        dst.saturation = v[T_SATURATION];
    }
    if g.tone_curve {
        dst.tone_curve.parametric_highlights = v[T_CURVE_HI];
        dst.tone_curve.parametric_lights = v[T_CURVE_LT];
        dst.tone_curve.parametric_darks = v[T_CURVE_DK];
        dst.tone_curve.parametric_shadows = v[T_CURVE_SH];
    }
    if g.color {
        dst.hsl
            .hue
            .copy_from_slice(&v[T_HSL_HUE_START..T_HSL_HUE_START + 8]);
        dst.hsl
            .saturation
            .copy_from_slice(&v[T_HSL_SAT_START..T_HSL_SAT_START + 8]);
        dst.hsl
            .luminance
            .copy_from_slice(&v[T_HSL_LUM_START..T_HSL_LUM_START + 8]);
        dst.color_grading.shadows =
            decode_wheel(v[T_GRADE_START], v[T_GRADE_START + 1], v[T_GRADE_START + 2]);
        dst.color_grading.midtones = decode_wheel(
            v[T_GRADE_START + 3],
            v[T_GRADE_START + 4],
            v[T_GRADE_START + 5],
        );
        dst.color_grading.highlights = decode_wheel(
            v[T_GRADE_START + 6],
            v[T_GRADE_START + 7],
            v[T_GRADE_START + 8],
        );
        dst.color_grading.blending = v[T_GRADE_BLENDING];
        dst.color_grading.balance = v[T_GRADE_BALANCE];
    }
    if g.finishing {
        dst.detail.sharpen_amount = v[T_SHARPEN];
        dst.detail.denoise_luma = v[T_DENOISE_LUMA];
        dst.detail.denoise_chroma = v[T_DENOISE_CHROMA];
        dst.effects.vignette_amount = v[T_VIGNETTE];
        dst.effects.grain_amount = v[T_GRAIN];
    }
    if g.profile_look {
        dst.bw
            .mix
            .copy_from_slice(&v[T_BW_MIX_START..T_BW_MIX_START + 8]);
    }
}
