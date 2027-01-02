//! Settings, presets, view modes, and Develop mask slot accounting for Depth-Aware Atmosphere.

use super::super::types::MAX_LOCAL_MASKS;
use super::filters::is_color_tinted;
use rawr_core::{EditRecipe, LocalMask, SubMask};

pub(super) const ATMOSPHERE_GROUP: &str = "atmosphere";
pub(super) type Point = [f32; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) enum Preset {
    #[default]
    MorningFog,
    AtmosphericPerspective,
    SunsetGlow,
    LightDiffusion,
    VolumetricRays,
}

impl Preset {
    pub(super) const ALL: [Self; 5] = [
        Self::MorningFog,
        Self::AtmosphericPerspective,
        Self::SunsetGlow,
        Self::LightDiffusion,
        Self::VolumetricRays,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::MorningFog => "Morning Fog",
            Self::AtmosphericPerspective => "Perspective",
            Self::SunsetGlow => "Sunset Glow",
            Self::LightDiffusion => "Light Diffusion",
            Self::VolumetricRays => "Light Rays",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) enum View {
    Original,
    #[default]
    Atmosphere,
    DepthMap,
    EffectMask,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Settings {
    pub(super) preset: Preset,
    pub(super) fog_start_uv: Point,
    pub(super) fog_start_depth: f32,
    pub(super) height: f32,
    pub(super) density: f32,
    pub(super) falloff: f32,
    pub(super) aerial_perspective: f32,
    pub(super) near_protection: f32,
    pub(super) color: [u8; 3],
    pub(super) color_strength: f32,
    pub(super) sunset_glow: f32,
    pub(super) sunset_spread: f32,
    pub(super) diffusion: f32,
    pub(super) diffusion_radius: f32,
    pub(super) rays_intensity: f32,
    pub(super) rays_length: f32,
    pub(super) rays_occlusion: f32,
    pub(super) sun_uv: Point,
    pub(super) view: View,
}

impl Default for Settings {
    fn default() -> Self {
        Self::from_preset(Preset::MorningFog)
    }
}

impl Settings {
    pub(super) fn from_preset(preset: Preset) -> Self {
        match preset {
            Preset::MorningFog => Self {
                preset,
                fog_start_uv: [0.5, 0.56],
                fog_start_depth: 0.36,
                height: 44.0,
                density: 58.0,
                falloff: 48.0,
                aerial_perspective: 28.0,
                near_protection: 85.0,
                color: [214, 228, 242],
                color_strength: 42.0,
                sunset_glow: 0.0,
                sunset_spread: 56.0,
                diffusion: 26.0,
                diffusion_radius: 42.0,
                rays_intensity: 0.0,
                rays_length: 65.0,
                rays_occlusion: 74.0,
                sun_uv: [0.76, 0.20],
                view: View::Atmosphere,
            },
            Preset::AtmosphericPerspective => Self {
                preset,
                fog_start_uv: [0.5, 0.56],
                fog_start_depth: 0.34,
                height: 100.0,
                density: 46.0,
                falloff: 62.0,
                aerial_perspective: 78.0,
                near_protection: 90.0,
                color: [158, 194, 236],
                color_strength: 62.0,
                sunset_glow: 0.0,
                sunset_spread: 55.0,
                diffusion: 14.0,
                diffusion_radius: 36.0,
                rays_intensity: 0.0,
                rays_length: 65.0,
                rays_occlusion: 72.0,
                sun_uv: [0.76, 0.20],
                view: View::Atmosphere,
            },
            Preset::SunsetGlow => Self {
                preset,
                fog_start_uv: [0.5, 0.56],
                fog_start_depth: 0.34,
                height: 76.0,
                density: 36.0,
                falloff: 58.0,
                aerial_perspective: 32.0,
                near_protection: 84.0,
                color: [252, 178, 96],
                color_strength: 76.0,
                sunset_glow: 74.0,
                sunset_spread: 64.0,
                diffusion: 38.0,
                diffusion_radius: 54.0,
                rays_intensity: 24.0,
                rays_length: 62.0,
                rays_occlusion: 68.0,
                sun_uv: [0.72, 0.24],
                view: View::Atmosphere,
            },
            Preset::LightDiffusion => Self {
                preset,
                fog_start_uv: [0.5, 0.56],
                fog_start_depth: 0.32,
                height: 85.0,
                density: 22.0,
                falloff: 55.0,
                aerial_perspective: 18.0,
                near_protection: 88.0,
                color: [246, 232, 206],
                color_strength: 44.0,
                sunset_glow: 18.0,
                sunset_spread: 58.0,
                diffusion: 78.0,
                diffusion_radius: 62.0,
                rays_intensity: 0.0,
                rays_length: 60.0,
                rays_occlusion: 70.0,
                sun_uv: [0.68, 0.22],
                view: View::Atmosphere,
            },
            Preset::VolumetricRays => Self {
                preset,
                fog_start_uv: [0.5, 0.56],
                fog_start_depth: 0.34,
                height: 72.0,
                density: 34.0,
                falloff: 45.0,
                aerial_perspective: 24.0,
                near_protection: 86.0,
                color: [250, 212, 146],
                color_strength: 58.0,
                sunset_glow: 28.0,
                sunset_spread: 46.0,
                diffusion: 24.0,
                diffusion_radius: 42.0,
                rays_intensity: 78.0,
                rays_length: 74.0,
                rays_occlusion: 78.0,
                sun_uv: [0.26, 0.18],
                view: View::Atmosphere,
            },
        }
    }

    pub(super) fn apply_preset_preserving_anchors(&mut self, preset: Preset) {
        let fog_start_uv = self.fog_start_uv;
        let fog_start_depth = self.fog_start_depth;
        let sun_uv = self.sun_uv;
        let view = if self.view == View::Original {
            View::Atmosphere
        } else {
            self.view
        };
        *self = Self::from_preset(preset);
        self.fog_start_uv = fog_start_uv;
        self.fog_start_depth = fog_start_depth;
        self.sun_uv = sun_uv;
        self.view = view;
    }

    pub(super) fn has_fog(&self) -> bool {
        self.density > 0.5 || self.aerial_perspective > 0.5
    }

    pub(super) fn has_sunset_glow(&self) -> bool {
        self.sunset_glow > 0.5
    }

    pub(super) fn has_diffusion(&self) -> bool {
        self.diffusion > 0.5
    }

    pub(super) fn has_rays(&self) -> bool {
        self.rays_intensity > 0.5
    }

    pub(super) fn uses_sun(&self) -> bool {
        self.has_sunset_glow() || self.has_rays()
    }

    pub(super) fn has_any_effect(&self) -> bool {
        self.has_fog() || self.has_sunset_glow() || self.has_diffusion() || self.has_rays()
    }

    /// Maximum `(total_masks, raster_layers)` that `build_masks` may emit for these settings.
    pub(super) fn planned_mask_counts(&self) -> (usize, usize) {
        let mut masks = 0usize;
        let mut rasters = 0usize;
        if self.has_fog() {
            masks += 1;
            rasters += 1;
            if is_color_tinted(self.color, self.color_strength) {
                masks += 1;
            }
        }
        if self.has_sunset_glow() {
            masks += 1;
            rasters += 1;
        }
        if self.has_diffusion() {
            masks += 1;
            rasters += 1;
        }
        if self.has_rays() {
            masks += 1;
            rasters += 1;
        }
        (masks, rasters)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlotBudget {
    pub(super) free_masks: usize,
    pub(super) free_rasters: usize,
    pub(super) replacing_count: usize,
}

impl SlotBudget {
    pub(super) fn fits(self, need_masks: usize, need_rasters: usize) -> bool {
        need_masks > 0 && need_masks <= self.free_masks && need_rasters <= self.free_rasters
    }
}

pub(super) fn count_rasters(mask: &LocalMask) -> usize {
    mask.sub_masks
        .iter()
        .filter(|s| matches!(s, SubMask::Raster { .. }))
        .count()
}

/// Indices of prior `"atmosphere"` masks that can be safely replaced without
/// breaking any external `SubMask::Linked` mask created by the photographer.
pub(super) fn replaceable_atmosphere_indices(recipe: &EditRecipe) -> Vec<usize> {
    let atmo_indices: Vec<usize> = recipe
        .masks
        .iter()
        .enumerate()
        .filter(|(_, m)| m.auto_group.as_deref() == Some(ATMOSPHERE_GROUP))
        .map(|(idx, _)| idx)
        .collect();
    if atmo_indices.is_empty() {
        return Vec::new();
    }
    let externally_linked = recipe.masks.iter().any(|m| {
        m.auto_group.as_deref() != Some(ATMOSPHERE_GROUP)
            && atmo_indices
                .iter()
                .any(|&i| m.references(&recipe.masks[i].id))
    });
    if externally_linked {
        Vec::new()
    } else {
        atmo_indices
    }
}

pub(super) fn slot_budget(recipe: &EditRecipe, replace_existing: bool) -> SlotBudget {
    let replaceable = if replace_existing {
        replaceable_atmosphere_indices(recipe)
    } else {
        Vec::new()
    };
    let mut kept_masks = 0usize;
    let mut kept_rasters = 0usize;
    for (idx, mask) in recipe.masks.iter().enumerate() {
        if replaceable.contains(&idx) {
            continue;
        }
        kept_masks += 1;
        kept_rasters += count_rasters(mask);
    }
    SlotBudget {
        free_masks: MAX_LOCAL_MASKS.saturating_sub(kept_masks),
        free_rasters: MAX_LOCAL_MASKS.saturating_sub(kept_rasters),
        replacing_count: replaceable.len(),
    }
}
