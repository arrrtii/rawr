//! Automatic studio portrait retouch masks, anatomical people part descriptors,
//! Adaptive Portrait multi-mask suites, and Local Mask Effect presets.

use crate::masks::{AiMaskSource, LocalAdjustments, LocalMask};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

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

/// User-saved custom Adaptive Preset storing semantic AI mask recipes + local adjustments
/// so they can be reapplied to any future portrait with one click.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserAdaptiveLayer {
    pub name: String,
    pub source: AiMaskSource,
    #[serde(default)]
    pub inverted: bool,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default)]
    pub raster_feather: f32,
    #[serde(default)]
    pub raster_expand: f32,
    pub adjustments: LocalAdjustments,
}

fn default_one() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserAdaptivePreset {
    pub id: String,
    pub name: String,
    pub category: String,
    #[serde(default = "default_adaptive_kind")]
    pub kind: AutoRetouchKind,
    pub layers: Vec<UserAdaptiveLayer>,
}

fn default_adaptive_kind() -> AutoRetouchKind {
    AutoRetouchKind::AdaptivePortraitSuite
}

impl UserAdaptivePreset {
    /// Captures all semantic AI masks currently on the photo into a reusable Adaptive Preset.
    pub fn from_recipe_masks(name: String, category: String, masks: &[LocalMask]) -> Option<Self> {
        let mut layers = Vec::new();
        for mask in masks {
            if !mask.enabled {
                continue;
            }
            let Some(source) = mask.primary_ai_source().cloned() else {
                continue;
            };
            layers.push(UserAdaptiveLayer {
                name: mask.name.clone(),
                source,
                inverted: mask.inverted,
                opacity: mask.opacity,
                raster_feather: mask.raster_feather,
                raster_expand: mask.raster_expand,
                adjustments: mask.adjustments.clone(),
            });
        }
        if layers.is_empty() {
            return None;
        }
        let slug: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let kind = if layers.len() > 1 {
            AutoRetouchKind::AdaptivePortraitSuite
        } else {
            AutoRetouchKind::SingleFeature
        };
        Some(Self {
            id: format!("user_adaptive_{slug}"),
            name,
            category: if category.trim().is_empty() {
                "Adaptive: User".to_owned()
            } else {
                category
            },
            kind,
            layers,
        })
    }
}

pub fn user_adaptive_presets_path(config_dir: &Path) -> PathBuf {
    config_dir.join("adaptive_presets.json")
}

pub fn load_user_adaptive_presets(config_dir: &Path) -> Vec<UserAdaptivePreset> {
    let path = user_adaptive_presets_path(config_dir);
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

pub fn save_user_adaptive_presets(
    config_dir: &Path,
    presets: &[UserAdaptivePreset],
) -> io::Result<()> {
    fs::create_dir_all(config_dir)?;
    let path = user_adaptive_presets_path(config_dir);
    let json = serde_json::to_string_pretty(presets).map_err(io::Error::other)?;
    crate::catalog_types::atomic_write_bytes(&path, json.as_bytes())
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

/// Returns the curated catalog of editorial Adaptive Portrait suites and
/// one-click single-feature automatic retouch presets.
pub fn builtin_auto_retouch_presets() -> Vec<AutoRetouchPreset> {
    vec![
        // -----------------------------------------------------------------
        // 1. Multi-Mask Adaptive: Portrait Suites
        // -----------------------------------------------------------------
        AutoRetouchPreset {
            id: "adaptive_enhance_portrait",
            name: "Enhance Portrait",
            short_label: "Enhance",
            description: "Balanced studio portrait retouch: natural skin smoothing, bright crisp eyes, sclera cleanup, teeth whitening (if visible), and subtle brow & hair definition.",
            kind: AutoRetouchKind::AdaptivePortraitSuite,
            layers: vec![
                AutoRetouchLayerSpec {
                    name: "Retouch: Face Skin",
                    parts: &[PeopleMaskPart::FaceSkin],
                    under_eyes: false,
                    optional_if_empty: false,
                    min_coverage_fraction: 0.0,
                    raster_feather: 0.14,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.08,
                        highlights: -8.0,
                        texture: -18.0,
                        skin_smooth: 34.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Iris & Pupil",
                    parts: &[PeopleMaskPart::IrisPupil],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.06,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.25,
                        saturation: 20.0,
                        texture: 22.0,
                        clarity: 20.0,
                        sharpness: 12.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Eye Sclera",
                    parts: &[PeopleMaskPart::EyeSclera],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.14,
                        saturation: -26.0,
                        highlights: 6.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Teeth",
                    parts: &[PeopleMaskPart::Teeth],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0002,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.28,
                        highlights: 8.0,
                        temperature: -6.0,
                        saturation: -52.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Eyebrows",
                    parts: &[PeopleMaskPart::Eyebrows],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0002,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: -0.14,
                        contrast: 8.0,
                        texture: 14.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Hair",
                    parts: &[PeopleMaskPart::Hair],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.004,
                    raster_feather: 0.12,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 6.0,
                        shadows: 12.0,
                        texture: 14.0,
                        clarity: 8.0,
                        ..Default::default()
                    },
                },
            ],
        },
        AutoRetouchPreset {
            id: "adaptive_polished_portrait",
            name: "Polished Portrait",
            short_label: "Polished",
            description: "Studio editorial polish: silky frequency-separated skin smoothing across face & body while keeping eyes, lips, and teeth crisp.",
            kind: AutoRetouchKind::AdaptivePortraitSuite,
            layers: vec![
                AutoRetouchLayerSpec {
                    name: "Retouch: Face Skin",
                    parts: &[PeopleMaskPart::FaceSkin],
                    under_eyes: false,
                    optional_if_empty: false,
                    min_coverage_fraction: 0.0,
                    raster_feather: 0.15,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.12,
                        highlights: -10.0,
                        texture: -28.0,
                        clarity: -8.0,
                        skin_smooth: 54.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Body Skin",
                    parts: &[PeopleMaskPart::BodySkin],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.003,
                    raster_feather: 0.15,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        texture: -20.0,
                        skin_smooth: 38.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Iris & Pupil",
                    parts: &[PeopleMaskPart::IrisPupil],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.06,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.30,
                        saturation: 24.0,
                        texture: 26.0,
                        clarity: 24.0,
                        sharpness: 14.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Eye Sclera",
                    parts: &[PeopleMaskPart::EyeSclera],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.16,
                        saturation: -30.0,
                        highlights: 8.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Lips",
                    parts: &[PeopleMaskPart::Lips],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0003,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 8.0,
                        tint: 5.0,
                        saturation: 14.0,
                        texture: 6.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Teeth",
                    parts: &[PeopleMaskPart::Teeth],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0002,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.30,
                        highlights: 10.0,
                        temperature: -6.0,
                        saturation: -56.0,
                        ..Default::default()
                    },
                },
            ],
        },
        AutoRetouchPreset {
            id: "adaptive_glamour_portrait",
            name: "Glamour Portrait",
            short_label: "Glamour",
            description: "Soft luminous beauty look with creamy skin glow, vivid radiant eyes, lush lips, and glossy hair.",
            kind: AutoRetouchKind::AdaptivePortraitSuite,
            layers: vec![
                AutoRetouchLayerSpec {
                    name: "Retouch: Face Skin",
                    parts: &[PeopleMaskPart::FaceSkin],
                    under_eyes: false,
                    optional_if_empty: false,
                    min_coverage_fraction: 0.0,
                    raster_feather: 0.18,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.16,
                        highlights: -12.0,
                        shadows: 10.0,
                        texture: -38.0,
                        clarity: -14.0,
                        skin_smooth: 70.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Body Skin",
                    parts: &[PeopleMaskPart::BodySkin],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.003,
                    raster_feather: 0.16,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        texture: -26.0,
                        clarity: -8.0,
                        skin_smooth: 52.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Iris & Pupil",
                    parts: &[PeopleMaskPart::IrisPupil],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.06,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.36,
                        saturation: 30.0,
                        texture: 28.0,
                        clarity: 28.0,
                        sharpness: 16.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Lips",
                    parts: &[PeopleMaskPart::Lips],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0003,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 12.0,
                        highlights: 10.0,
                        tint: 8.0,
                        saturation: 22.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Hair",
                    parts: &[PeopleMaskPart::Hair],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.004,
                    raster_feather: 0.12,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 14.0,
                        texture: 18.0,
                        clarity: 10.0,
                        ..Default::default()
                    },
                },
            ],
        },
        AutoRetouchPreset {
            id: "adaptive_sculpted_portrait",
            name: "Sculpted Portrait",
            short_label: "Sculpted",
            description: "3D contour modeling: smooths skin blemishes while sculpting facial contrast, defined brows, crisp eyes, and structured lips.",
            kind: AutoRetouchKind::AdaptivePortraitSuite,
            layers: vec![
                AutoRetouchLayerSpec {
                    name: "Retouch: Face Skin",
                    parts: &[PeopleMaskPart::FaceSkin],
                    under_eyes: false,
                    optional_if_empty: false,
                    min_coverage_fraction: 0.0,
                    raster_feather: 0.14,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 16.0,
                        highlights: 12.0,
                        shadows: -12.0,
                        texture: -16.0,
                        clarity: 8.0,
                        skin_smooth: 38.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Iris & Pupil",
                    parts: &[PeopleMaskPart::IrisPupil],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.06,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.30,
                        saturation: 22.0,
                        texture: 24.0,
                        clarity: 26.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Eyebrows",
                    parts: &[PeopleMaskPart::Eyebrows],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0002,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: -0.22,
                        contrast: 14.0,
                        texture: 20.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Lips",
                    parts: &[PeopleMaskPart::Lips],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0003,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 12.0,
                        saturation: 12.0,
                        ..Default::default()
                    },
                },
            ],
        },
        AutoRetouchPreset {
            id: "adaptive_gritty_portrait",
            name: "Gritty Portrait",
            short_label: "Gritty",
            description: "Dramatic editorial character look: boosts facial micro-texture, midtone grit, piercing eyes, dark brows, and textured hair.",
            kind: AutoRetouchKind::AdaptivePortraitSuite,
            layers: vec![
                AutoRetouchLayerSpec {
                    name: "Retouch: Face Skin",
                    parts: &[PeopleMaskPart::FaceSkin],
                    under_eyes: false,
                    optional_if_empty: false,
                    min_coverage_fraction: 0.0,
                    raster_feather: 0.12,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 14.0,
                        saturation: -10.0,
                        texture: 22.0,
                        clarity: 18.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Iris & Pupil",
                    parts: &[PeopleMaskPart::IrisPupil],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.00015,
                    raster_feather: 0.06,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.32,
                        saturation: 18.0,
                        texture: 30.0,
                        clarity: 32.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Eyebrows",
                    parts: &[PeopleMaskPart::Eyebrows],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0002,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: -0.24,
                        contrast: 16.0,
                        texture: 24.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Retouch: Hair",
                    parts: &[PeopleMaskPart::Hair],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.004,
                    raster_feather: 0.12,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        contrast: 14.0,
                        texture: 26.0,
                        clarity: 20.0,
                        ..Default::default()
                    },
                },
            ],
        },
        // -----------------------------------------------------------------
        // 2. Single-Feature One-Click Automatic Retouch Masks
        // -----------------------------------------------------------------
        AutoRetouchPreset {
            id: "retouch_smooth_skin",
            name: "Smooth Skin",
            short_label: "Smooth Skin",
            description: "Automatically masks Face & Body Skin and applies frequency-separated skin smoothing while preserving natural pores and crisp facial features.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Smooth Skin",
                parts: &[PeopleMaskPart::FaceSkin, PeopleMaskPart::BodySkin],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.14,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    highlights: -6.0,
                    texture: -24.0,
                    clarity: -6.0,
                    skin_smooth: 48.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_soften_skin_lite",
            name: "Soften Skin (Lite)",
            short_label: "Soften Lite",
            description: "Subtle natural skin softening on Face & Body Skin for clean editorial portraits without a heavy retouched look.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Soften Skin (Lite)",
                parts: &[PeopleMaskPart::FaceSkin, PeopleMaskPart::BodySkin],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.12,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    texture: -12.0,
                    skin_smooth: 24.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_enhance_eyes",
            name: "Enhance Eyes",
            short_label: "Enhance Eyes",
            description: "Automatically creates separate Iris & Pupil (brighten, clarity, color pop) and Eye Sclera (brighten, reduce redness) masks.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![
                AutoRetouchLayerSpec {
                    name: "Auto: Iris & Pupil",
                    parts: &[PeopleMaskPart::IrisPupil],
                    under_eyes: false,
                    optional_if_empty: false,
                    min_coverage_fraction: 0.0,
                    raster_feather: 0.06,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.28,
                        saturation: 22.0,
                        texture: 24.0,
                        clarity: 22.0,
                        sharpness: 14.0,
                        ..Default::default()
                    },
                },
                AutoRetouchLayerSpec {
                    name: "Auto: Eye Sclera",
                    parts: &[PeopleMaskPart::EyeSclera],
                    under_eyes: false,
                    optional_if_empty: true,
                    min_coverage_fraction: 0.0001,
                    raster_feather: 0.08,
                    raster_expand: 0.0,
                    opacity: 1.0,
                    adjustments: LocalAdjustments {
                        exposure: 0.16,
                        highlights: 8.0,
                        saturation: -28.0,
                        ..Default::default()
                    },
                },
            ],
        },
        AutoRetouchPreset {
            id: "retouch_whiten_teeth",
            name: "Whiten Teeth",
            short_label: "Whiten Teeth",
            description: "Automatically masks visible teeth, neutralizes warm yellow cast, and gently lifts enamel brightness.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Whiten Teeth",
                parts: &[PeopleMaskPart::Teeth],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.08,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    exposure: 0.32,
                    highlights: 10.0,
                    temperature: -8.0,
                    saturation: -58.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_enhance_lips",
            name: "Enhance Lips",
            short_label: "Enhance Lips",
            description: "Automatically masks upper & lower lips (excluding teeth) to boost natural color richness and subtle contrast.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Enhance Lips",
                parts: &[PeopleMaskPart::Lips],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.08,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    contrast: 8.0,
                    tint: 6.0,
                    saturation: 16.0,
                    texture: 8.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_darken_eyebrows",
            name: "Darken Eyebrows",
            short_label: "Darken Brows",
            description: "Automatically masks eyebrows to deepen tone and add crisp brow hair definition.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Eyebrows",
                parts: &[PeopleMaskPart::Eyebrows],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.08,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    exposure: -0.22,
                    contrast: 12.0,
                    shadows: -12.0,
                    texture: 18.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_enhance_hair",
            name: "Enhance Hair",
            short_label: "Enhance Hair",
            description: "Automatically masks hair to lift shadow detail, boost strand texture, and add dimensional sheen.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Enhance Hair",
                parts: &[PeopleMaskPart::Hair],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.12,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    contrast: 10.0,
                    shadows: 14.0,
                    texture: 20.0,
                    clarity: 12.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_under_eyes",
            name: "Soften Under-Eyes",
            short_label: "Under-Eyes",
            description: "Automatically targets tear-trough dark circles directly below the eyes (strictly excluding eyelashes) to gently brighten shadows and soften fine lines.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Under-Eyes",
                parts: &[PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin],
                under_eyes: true,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.22,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    exposure: 0.28,
                    shadows: 22.0,
                    saturation: -10.0,
                    texture: -16.0,
                    skin_smooth: 36.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_darken_beard",
            name: "Darken Beard",
            short_label: "Darken Beard",
            description: "Automatically masks facial hair (beard, mustache, stubble) to deepen tone and sharpen grooming texture.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Facial Hair",
                parts: &[PeopleMaskPart::FacialHair],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.10,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    exposure: -0.22,
                    contrast: 12.0,
                    blacks: -12.0,
                    texture: 20.0,
                    clarity: 12.0,
                    ..Default::default()
                },
            }],
        },
        AutoRetouchPreset {
            id: "retouch_enhance_clothes",
            name: "Enhance Clothes",
            short_label: "Clothes",
            description: "Automatically masks clothing to bring out fabric texture, crispness, and clean color depth.",
            kind: AutoRetouchKind::SingleFeature,
            layers: vec![AutoRetouchLayerSpec {
                name: "Auto: Enhance Clothes",
                parts: &[PeopleMaskPart::Clothes],
                under_eyes: false,
                optional_if_empty: false,
                min_coverage_fraction: 0.0,
                raster_feather: 0.10,
                raster_expand: 0.0,
                opacity: 1.0,
                adjustments: LocalAdjustments {
                    contrast: 12.0,
                    saturation: 8.0,
                    texture: 16.0,
                    clarity: 14.0,
                    ..Default::default()
                },
            }],
        },
    ]
}

/// Looks up a built-in automatic retouch preset by its stable identifier.
pub fn find_auto_retouch_preset(id: &str) -> Option<AutoRetouchPreset> {
    builtin_auto_retouch_presets()
        .into_iter()
        .find(|p| p.id == id)
}

/// Curated studio Local Mask "Effect" presets for the Masking Local Adjustments dropdown.
pub fn builtin_local_effect_presets() -> Vec<LocalEffectPreset> {
    vec![
        LocalEffectPreset {
            id: "effect_soften_skin",
            name: "Soften Skin",
            description: "Frequency-separated skin smoothing with natural micro-texture retention.",
            adjustments: LocalAdjustments {
                highlights: -6.0,
                texture: -24.0,
                clarity: -6.0,
                skin_smooth: 48.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_soften_skin_lite",
            name: "Soften Skin (Lite)",
            description: "Subtle natural skin pore & blemish softening.",
            adjustments: LocalAdjustments {
                texture: -12.0,
                skin_smooth: 24.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_iris_enhance",
            name: "Iris Enhance",
            description: "Brightens eyes and boosts iris clarity, texture, and pigment saturation.",
            adjustments: LocalAdjustments {
                exposure: 0.30,
                saturation: 24.0,
                texture: 24.0,
                clarity: 22.0,
                sharpness: 14.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_sclera_brighten",
            name: "Eye Sclera Clean",
            description: "Subtly brightens whites of the eyes and reduces redness.",
            adjustments: LocalAdjustments {
                exposure: 0.16,
                highlights: 8.0,
                saturation: -28.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_teeth_whitening",
            name: "Teeth Whitening",
            description: "Reduces yellow saturation and gently lifts tooth brightness.",
            adjustments: LocalAdjustments {
                exposure: 0.32,
                highlights: 10.0,
                temperature: -8.0,
                saturation: -58.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_enhance_lips",
            name: "Enhance Lips",
            description: "Adds subtle color richness, warmth, and contrast to lips.",
            adjustments: LocalAdjustments {
                contrast: 8.0,
                tint: 6.0,
                saturation: 16.0,
                texture: 8.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_darken_eyebrows",
            name: "Darken Eyebrows",
            description: "Deepens brow tone and sharpens brow texture.",
            adjustments: LocalAdjustments {
                exposure: -0.22,
                contrast: 12.0,
                shadows: -12.0,
                texture: 18.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_enhance_hair",
            name: "Enhance Hair",
            description: "Recovers hair shadow detail and boosts strand texture.",
            adjustments: LocalAdjustments {
                contrast: 10.0,
                shadows: 14.0,
                texture: 20.0,
                clarity: 12.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_under_eyes",
            name: "Soften Under-Eyes",
            description: "Gently brightens dark circles and softens under-eye texture.",
            adjustments: LocalAdjustments {
                exposure: 0.28,
                shadows: 22.0,
                saturation: -10.0,
                texture: -16.0,
                skin_smooth: 36.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_darken_beard",
            name: "Darken Beard",
            description: "Deepens facial hair tone and boosts beard texture.",
            adjustments: LocalAdjustments {
                exposure: -0.22,
                contrast: 12.0,
                blacks: -12.0,
                texture: 20.0,
                clarity: 12.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_dodge",
            name: "Dodge (Lighten)",
            description: "Subtle local +0.35 EV exposure lift for portrait contouring.",
            adjustments: LocalAdjustments {
                exposure: 0.35,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_burn",
            name: "Burn (Darken)",
            description: "Subtle local -0.35 EV exposure cut for portrait contouring.",
            adjustments: LocalAdjustments {
                exposure: -0.35,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_warm_glow",
            name: "Warm Glow",
            description: "Adds soft golden warmth and lifted midtones.",
            adjustments: LocalAdjustments {
                exposure: 0.15,
                temperature: 16.0,
                highlights: -10.0,
                clarity: -10.0,
                ..Default::default()
            },
        },
        LocalEffectPreset {
            id: "effect_clarity_pop",
            name: "Clarity & Texture Pop",
            description: "Crisp micro-contrast boost for eyes, hair, jewelry, or clothing.",
            adjustments: LocalAdjustments {
                contrast: 10.0,
                texture: 22.0,
                clarity: 20.0,
                ..Default::default()
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn people_mask_part_all_has_unique_labels_and_twelve_parts() {
        assert_eq!(PeopleMaskPart::ALL.len(), 12);
        let mut labels = HashSet::new();
        let mut shorts = HashSet::new();
        for part in PeopleMaskPart::ALL {
            assert!(labels.insert(part.label()), "duplicate label {:?}", part);
            assert!(
                shorts.insert(part.short_label()),
                "duplicate short label {:?}",
                part
            );
        }
    }

    #[test]
    fn compressed_raster_mask_roundtrips_and_accepts_legacy_u8_array() {
        let w = 512u32;
        let h = 512u32;
        let mut alpha = vec![0u8; (w * h) as usize];
        for y in 128..384 {
            for x in 128..384 {
                alpha[y * w as usize + x] = 255;
            }
        }
        let mask = crate::LocalMask {
            id: "m1".to_owned(),
            name: "Face Skin".to_owned(),
            sub_masks: vec![crate::SubMask::Raster {
                label: "Face Skin".to_owned(),
                width: w,
                height: h,
                alpha_r8: alpha,
                op: crate::MaskCombineOp::Add,
                source: Some(AiMaskSource::People {
                    parts: vec![PeopleMaskPart::FaceSkin],
                    person_index: Some(0),
                }),
            }],
            ..Default::default()
        };
        let json = serde_json::to_string(&mask).expect("serialize compressed raster mask");
        assert!(json.contains("\"z8:"), "expected z8 compressed payload");
        assert!(
            json.len() < 4096,
            "512x512 binary mask JSON should be tiny (<4 KB), got {} bytes",
            json.len()
        );
        let roundtrip: crate::LocalMask = serde_json::from_str(&json).expect("deserialize z8");
        assert_eq!(roundtrip, mask);

        let legacy = r#"{
            "kind": "raster",
            "label": "Legacy",
            "width": 2,
            "height": 2,
            "alpha_r8": [0, 128, 255, 64],
            "op": "add"
        }"#;
        let parsed: crate::SubMask = serde_json::from_str(legacy).expect("legacy array parses");
        match parsed {
            crate::SubMask::Raster {
                alpha_r8, source, ..
            } => {
                assert_eq!(alpha_r8, vec![0, 128, 255, 64]);
                assert_eq!(source, None);
            }
            _ => panic!("expected Raster submask"),
        }
    }

    #[test]
    fn user_adaptive_preset_captures_and_roundtrips_semantic_masks() {
        let masks = vec![
            crate::LocalMask {
                id: "m1".to_owned(),
                name: "Retouch: Face Skin".to_owned(),
                enabled: true,
                raster_feather: 0.15,
                sub_masks: vec![crate::SubMask::Raster {
                    label: "Face Skin".to_owned(),
                    width: 4,
                    height: 4,
                    alpha_r8: vec![255; 16],
                    op: crate::MaskCombineOp::Add,
                    source: Some(AiMaskSource::People {
                        parts: vec![PeopleMaskPart::FaceSkin],
                        person_index: None,
                    }),
                }],
                adjustments: LocalAdjustments {
                    skin_smooth: 44.0,
                    texture: -20.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            crate::LocalMask {
                id: "m2".to_owned(),
                name: "Manual Brush".to_owned(),
                enabled: true,
                sub_masks: vec![],
                ..Default::default()
            },
        ];
        let preset = UserAdaptivePreset::from_recipe_masks(
            "My Studio Portrait".to_owned(),
            "Adaptive: User".to_owned(),
            &masks,
        )
        .expect("captures semantic mask");
        assert_eq!(preset.layers.len(), 1);
        assert_eq!(preset.layers[0].name, "Retouch: Face Skin");
        assert!((preset.layers[0].adjustments.skin_smooth - 44.0).abs() < 1e-6);

        let dir =
            std::env::temp_dir().join(format!("rawr_test_user_adaptive_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        save_user_adaptive_presets(&dir, std::slice::from_ref(&preset)).expect("save");
        let loaded = load_user_adaptive_presets(&dir);
        assert_eq!(loaded, vec![preset]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builtin_auto_retouch_presets_have_unique_ids_and_valid_layers() {
        let presets = builtin_auto_retouch_presets();
        assert!(presets.len() >= 10);
        let mut ids = HashSet::new();
        for preset in &presets {
            assert!(ids.insert(preset.id), "duplicate preset id {}", preset.id);
            assert!(!preset.layers.is_empty());
            assert!(find_auto_retouch_preset(preset.id).is_some());
            for layer in &preset.layers {
                assert!(!layer.parts.is_empty());
                assert!((0.0..=1.0).contains(&layer.opacity));
                assert!((0.0..=1.0).contains(&layer.raster_feather));
                assert!((-1.0..=1.0).contains(&layer.raster_expand));
            }
            assert!(!preset.required_parts().is_empty());
        }
    }

    #[test]
    fn local_adjustments_scaled_clamps_skin_smooth_and_texture() {
        let base = LocalAdjustments {
            exposure: 0.3,
            texture: -30.0,
            skin_smooth: 60.0,
            saturation: -55.0,
            ..Default::default()
        };
        let half = base.scaled(0.5);
        assert!((half.exposure - 0.15).abs() < 1e-6);
        assert!((half.texture - (-15.0)).abs() < 1e-6);
        assert!((half.skin_smooth - 30.0).abs() < 1e-6);
        assert!((half.saturation - (-27.5)).abs() < 1e-6);

        let double = base.scaled(2.0);
        assert!((double.skin_smooth - 100.0).abs() < 1e-6);
        assert!((double.saturation - (-100.0)).abs() < 1e-6);
    }

    #[test]
    fn local_mask_deserializes_legacy_json_without_new_fields() {
        let legacy = r#"{
            "id": "mask_1",
            "name": "Face",
            "enabled": true,
            "inverted": false,
            "opacity": 1.0,
            "sub_masks": [],
            "adjustments": { "exposure": 0.25, "clarity": -10.0 }
        }"#;
        let parsed: crate::LocalMask = serde_json::from_str(legacy).expect("legacy json parses");
        assert_eq!(parsed.auto_group, None);
        assert_eq!(parsed.adjustments.texture, 0.0);
        assert_eq!(parsed.adjustments.skin_smooth, 0.0);
        assert!((parsed.adjustments.clarity - (-10.0)).abs() < 1e-6);
    }
}
