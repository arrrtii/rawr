//! Automatic studio portrait retouch masks, anatomical people part descriptors,
//! Adaptive Portrait multi-mask suites, and Local Mask Effect presets.

mod adaptive;
mod builtin_presets;
mod builtin_suites;

#[cfg(test)]
mod tests;

pub use adaptive::{
    UserAdaptiveLayer, UserAdaptivePreset, load_user_adaptive_presets, save_user_adaptive_presets,
    user_adaptive_presets_path,
};
pub use builtin_presets::{
    builtin_auto_retouch_presets, builtin_local_effect_presets, find_auto_retouch_preset,
};

use crate::masks::{AiMaskSource, LocalAdjustments};
use serde::{Deserialize, Serialize};

/// Canonical group tag attached to multi-mask Adaptive Portrait suite layers so switching
/// between Adaptive Portrait presets cleanly replaces prior suite layers while keeping
/// unrelated manual or AI masks intact.
pub const ADAPTIVE_PORTRAIT_GROUP: &str = "adaptive_portrait";

/// Anatomical portrait/people semantic region for automatic people masking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeopleMaskPart {
    EntirePerson,
    FaceSkin,
    BodySkin,
    Eyebrows,
    Eyes,
    EyeSclera,
    IrisPupil,
    Lips,
    Teeth,
    Hair,
    FacialHair,
    Clothes,
}

impl PeopleMaskPart {
    /// All supported portrait/people semantic parts in canonical UI order.
    pub const ALL: [Self; 12] = [
        Self::EntirePerson,
        Self::FaceSkin,
        Self::BodySkin,
        Self::Eyebrows,
        Self::Eyes,
        Self::EyeSclera,
        Self::IrisPupil,
        Self::Lips,
        Self::Teeth,
        Self::Hair,
        Self::FacialHair,
        Self::Clothes,
    ];

    /// Full human-readable label for UI display and mask names.
    pub fn label(self) -> &'static str {
        match self {
            Self::EntirePerson => "Entire Person",
            Self::FaceSkin => "Face Skin",
            Self::BodySkin => "Body Skin",
            Self::Eyebrows => "Eyebrows",
            Self::Eyes => "Eyes",
            Self::EyeSclera => "Eye Sclera",
            Self::IrisPupil => "Iris & Pupil",
            Self::Lips => "Lips",
            Self::Teeth => "Teeth",
            Self::Hair => "Hair",
            Self::FacialHair => "Facial Hair",
            Self::Clothes => "Clothes",
        }
    }

    /// Compact pill label for dense toolbar rows.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::EntirePerson => "Person",
            Self::FaceSkin => "Face",
            Self::BodySkin => "Body",
            Self::Eyebrows => "Brows",
            Self::Eyes => "Eyes",
            Self::EyeSclera => "Sclera",
            Self::IrisPupil => "Iris",
            Self::Lips => "Lips",
            Self::Teeth => "Teeth",
            Self::Hair => "Hair",
            Self::FacialHair => "Beard",
            Self::Clothes => "Clothes",
        }
    }
}

/// Target region kind for an [`AutoRetouchLayerSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AutoRetouchLayerTarget {
    /// Union of one or more [`PeopleMaskPart`]s.
    PeopleParts(&'static [PeopleMaskPart]),
    /// Dedicated under-eye dark-circle / tear-trough region derived from `Eyes` + `FaceSkin`.
    UnderEyes,
}

/// Whether an automatic retouch preset replaces the active Adaptive Portrait suite or
/// appends targeted single-feature retouch mask(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoRetouchKind {
    /// Full multi-mask Adaptive Portrait suite (replaces any prior suite layers cleanly).
    AdaptivePortraitSuite,
    /// Targeted single-feature automatic retouch mask(s) (appends to existing masks).
    SingleFeature,
}

/// Specification for one automatically generated retouch mask layer inside an
/// [`AutoRetouchPreset`].
#[derive(Debug, Clone, PartialEq)]
pub struct AutoRetouchLayerSpec {
    /// Layer display name in the Masks panel (e.g. `"Retouch: Face Skin"`).
    pub name: &'static str,
    /// One or more anatomical parts unioned into this layer's raster alpha mask.
    pub parts: &'static [PeopleMaskPart],
    /// When `true`, generates the specialized under-eye dark-circle crescent derived from
    /// `Eyes` + `FaceSkin` rather than unioning `parts` directly.
    pub under_eyes: bool,
    /// Skip generating this layer when the detected anatomical region has negligible coverage
    /// (for example, `Teeth` when the subject has a closed mouth, or `BodySkin` in tight headshots).
    pub optional_if_empty: bool,
    /// Minimum fraction of mask pixels with `alpha >= 32` required when `optional_if_empty` is set.
    pub min_coverage_fraction: f32,
    /// Default GPU real-time raster edge feather (`0.0..=1.0`).
    pub raster_feather: f32,
    /// Default GPU real-time raster edge expand/contract (`-1.0..=1.0`).
    pub raster_expand: f32,
    /// Default mask opacity (`0.0..=1.0`).
    pub opacity: f32,
    /// Pre-tuned studio local adjustments applied inside this anatomical mask.
    pub adjustments: LocalAdjustments,
}

impl AutoRetouchLayerSpec {
    /// Builds the persistent [`AiMaskSource`] stored on the generated raster sub-mask.
    pub fn to_ai_source(&self, person_index: Option<usize>) -> AiMaskSource {
        if self.under_eyes {
            AiMaskSource::UnderEyes { person_index }
        } else {
            AiMaskSource::People {
                parts: self.parts.to_vec(),
                person_index,
            }
        }
    }
}

/// One-click automatic studio portrait retouch preset that detects anatomical
/// regions locally and spawns editable, non-destructive [`crate::LocalMask`] layers.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoRetouchPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub short_label: &'static str,
    pub description: &'static str,
    pub kind: AutoRetouchKind,
    pub layers: Vec<AutoRetouchLayerSpec>,
}

impl AutoRetouchPreset {
    /// Collects all unique [`PeopleMaskPart`] targets needed across every layer in this preset,
    /// preserving deterministic first-seen order so batch inference runs each model only once.
    pub fn required_parts(&self) -> Vec<PeopleMaskPart> {
        let mut parts = Vec::new();
        for layer in &self.layers {
            if layer.under_eyes {
                for p in [PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin] {
                    if !parts.contains(&p) {
                        parts.push(p);
                    }
                }
            }
            for &part in layer.parts {
                if !parts.contains(&part) {
                    parts.push(part);
                }
            }
        }
        parts
    }
}

/// Reusable Local Adjustment "Effect" preset for the Masking Effect dropdown
/// that populates any selected mask's [`LocalAdjustments`] in one click.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalEffectPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub adjustments: LocalAdjustments,
}
