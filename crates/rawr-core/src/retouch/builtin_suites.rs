use super::{AutoRetouchKind, AutoRetouchLayerSpec, AutoRetouchPreset, PeopleMaskPart};
use crate::masks::LocalAdjustments;

/// Curated multi-mask Adaptive Portrait suites.
pub(super) fn builtin_adaptive_portrait_suites() -> Vec<AutoRetouchPreset> {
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
    ]
}
