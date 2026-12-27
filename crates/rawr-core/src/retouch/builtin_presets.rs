use super::builtin_suites::builtin_adaptive_portrait_suites;
use super::{
    AutoRetouchKind, AutoRetouchLayerSpec, AutoRetouchPreset, LocalEffectPreset, PeopleMaskPart,
};
use crate::masks::LocalAdjustments;

/// Returns the curated catalog of editorial Adaptive Portrait suites and
/// one-click single-feature automatic retouch presets.
pub fn builtin_auto_retouch_presets() -> Vec<AutoRetouchPreset> {
    let mut presets = builtin_adaptive_portrait_suites();
    presets.extend([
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
    ]);
    presets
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
