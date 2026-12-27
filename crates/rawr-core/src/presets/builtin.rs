use super::Preset;
use crate::catalog_types::CopySyncMask;
use crate::recipe::{
    BwSettings, CalibrationSettings, ColorGradingSettings, ColorWheel, EditRecipe, EffectsSettings,
    HslSettings, ToneCurveSettings, ToneMapper,
};

/// Curated out-of-the-box looks showcasing `rawr`'s AgX, OKLab HSL, Color Grading, and Grain.
pub fn builtin_presets() -> Vec<Preset> {
    let look_mask = CopySyncMask {
        white_balance: false,
        geometry: false,
        optics: false,
        masks: false,
        ..CopySyncMask::default()
    };

    vec![
        Preset {
            id: "builtin_natural_agx".to_owned(),
            name: "Natural Filmic".to_owned(),
            category: "Starter".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                contrast: 8.0,
                vibrance: 10.0,
                ..Default::default()
            },
            mask: look_mask,
        },
        Preset {
            id: "builtin_portra_warm".to_owned(),
            name: "Warm Negative Film".to_owned(),
            category: "Film".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                temperature: 10.0,
                tint: 3.0,
                contrast: 10.0,
                highlights: -25.0,
                shadows: 20.0,
                blacks: 8.0,
                vibrance: 12.0,
                saturation: -5.0,
                tone_curve: ToneCurveSettings {
                    master_points: vec![[0.0, 0.03], [0.25, 0.23], [0.75, 0.77], [1.0, 0.98]],
                    ..Default::default()
                },
                hsl: HslSettings {
                    hue: [5.0, -4.0, -8.0, -15.0, 0.0, -6.0, 0.0, 0.0],
                    saturation: [0.0, 8.0, -12.0, -25.0, -10.0, -15.0, -10.0, 0.0],
                    luminance: [0.0, 10.0, 6.0, -8.0, 0.0, 5.0, 0.0, 0.0],
                },
                color_grading: ColorGradingSettings {
                    shadows: ColorWheel {
                        hue_deg: 205.0,
                        saturation: 12.0,
                        luminance: 0.0,
                    },
                    highlights: ColorWheel {
                        hue_deg: 42.0,
                        saturation: 16.0,
                        luminance: 0.0,
                    },
                    ..Default::default()
                },
                effects: EffectsSettings {
                    grain_amount: 16.0,
                    grain_size: 28.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: CopySyncMask {
                white_balance: true,
                ..look_mask
            },
        },
        Preset {
            id: "builtin_classic_chrome".to_owned(),
            name: "Classic Documentary".to_owned(),
            category: "Film".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                contrast: 22.0,
                highlights: -20.0,
                shadows: -12.0,
                clarity: 12.0,
                vibrance: -10.0,
                saturation: -16.0,
                hsl: HslSettings {
                    hue: [4.0, -5.0, -6.0, -18.0, -12.0, -14.0, 0.0, 0.0],
                    saturation: [-8.0, -10.0, -22.0, -32.0, -18.0, -24.0, -18.0, -12.0],
                    luminance: [-6.0, 4.0, 0.0, -12.0, -6.0, -14.0, 0.0, 0.0],
                },
                color_grading: ColorGradingSettings {
                    shadows: ColorWheel {
                        hue_deg: 195.0,
                        saturation: 14.0,
                        luminance: -4.0,
                    },
                    highlights: ColorWheel {
                        hue_deg: 48.0,
                        saturation: 10.0,
                        luminance: 0.0,
                    },
                    ..Default::default()
                },
                calibration: CalibrationSettings {
                    red_hue: 6.0,
                    blue_hue: -10.0,
                    blue_sat: -8.0,
                    ..Default::default()
                },
                effects: EffectsSettings {
                    vignette_amount: -14.0,
                    grain_amount: 12.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: look_mask,
        },
        Preset {
            id: "builtin_crisp_landscape".to_owned(),
            name: "Crisp Landscape".to_owned(),
            category: "Landscape".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::Sigmoid,
                contrast: 16.0,
                highlights: -42.0,
                shadows: 36.0,
                whites: 15.0,
                blacks: -12.0,
                texture: 18.0,
                clarity: 16.0,
                dehaze: 14.0,
                vibrance: 22.0,
                ..Default::default()
            },
            mask: look_mask,
        },
        Preset {
            id: "builtin_silver_bw".to_owned(),
            name: "Silver Gelatin B&W".to_owned(),
            category: "Monochrome".to_owned(),
            built_in: true,
            recipe: EditRecipe {
                tone_mapper: ToneMapper::AgX,
                contrast: 28.0,
                highlights: -18.0,
                shadows: -8.0,
                whites: 18.0,
                blacks: -16.0,
                clarity: 18.0,
                bw: BwSettings {
                    enabled: true,
                    mix: [12.0, 18.0, 8.0, -10.0, -18.0, -32.0, -15.0, 0.0],
                },
                effects: EffectsSettings {
                    vignette_amount: -18.0,
                    grain_amount: 22.0,
                    grain_size: 32.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            mask: look_mask,
        },
    ]
}
