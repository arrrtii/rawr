use super::zip_pack::{ZIP_CDFH_SIG, ZIP_EOCD_SIG, ZIP_LFH_SIG};
use super::*;
use crate::recipe::{
    BwSettings, CalibrationSettings, CameraProfileId, ColorGradingSettings, EffectsSettings,
    HslSettings, ToneCurveSettings,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn unique_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rawr_core_presets_{label}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn user_preset_filename_sanitizes_slug() {
    assert_eq!(
        user_preset_filename("My Custom Look! (2026)"),
        "my_custom_look_2026.rawrpreset.json"
    );
    assert_eq!(
        user_preset_filename("../bad/path\\name"),
        "bad_path_name.rawrpreset.json"
    );
    assert_eq!(user_preset_filename("   "), "preset.rawrpreset.json");
}

#[test]
fn user_preset_save_load_delete_and_all_presets_roundtrip() {
    let dir = unique_temp_dir("roundtrip");

    let p_b = Preset {
        id: "user_zebra".to_owned(),
        name: "Zebra Matte".to_owned(),
        category: "Portraits".to_owned(),
        built_in: true, // Should be forced to false on save & load
        recipe: EditRecipe {
            exposure: 0.35,
            contrast: 12.0,
            ..Default::default()
        },
        mask: CopySyncMask::default(),
    };
    let p_a = Preset {
        id: "user_amber".to_owned(),
        name: "Amber Dusk".to_owned(),
        category: "Film".to_owned(),
        built_in: false,
        recipe: EditRecipe {
            temperature: 14.0,
            vibrance: 18.0,
            ..Default::default()
        },
        mask: CopySyncMask::all_enabled(),
    };

    let path_b = save_user_preset(&dir, &p_b).unwrap();
    let path_a = save_user_preset(&dir, &p_a).unwrap();
    assert!(path_b.exists());
    assert!(path_a.exists());

    // Add an unreadable/malformed JSON file to ensure graceful skipping
    fs::write(dir.join("corrupted.json"), "{ not valid json").unwrap();

    let loaded = load_user_presets(&dir);
    assert_eq!(loaded.len(), 2);
    // Sorted by category then name: Film -> Portraits
    assert_eq!(loaded[0].id, "user_amber");
    assert_eq!(loaded[1].id, "user_zebra");
    assert!(!loaded[0].built_in);
    assert!(!loaded[1].built_in);
    assert_eq!(loaded[1].recipe.exposure, 0.35);

    let all = all_presets(&dir);
    let builtins = builtin_presets();
    assert_eq!(all.len(), builtins.len() + 2);
    assert_eq!(all[0].id, builtins[0].id);
    assert_eq!(all.last().unwrap().id, "user_zebra");

    // Delete one preset by ID
    assert!(delete_user_preset(&dir, "user_amber").unwrap());
    assert!(!delete_user_preset(&dir, "user_amber").unwrap());
    assert!(!delete_user_preset(&dir, "nonexistent_id").unwrap());

    let remaining = load_user_presets(&dir);
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, "user_zebra");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parse_xmp_color_hsl_detail_effects_calibration() {
    let xmp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
         <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description rdf:about=""
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:PresetType="Normal"
            crs:Exposure2012="+0.65"
            crs:Contrast2012="+18"
            crs:Highlights2012="-45"
            crs:Shadows2012="+32"
            crs:Whites2012="+10"
            crs:Blacks2012="-14"
            crs:Texture="+12"
            crs:Clarity2012="+8"
            crs:Dehaze="+5"
            crs:Vibrance="+16"
            crs:Saturation="-6"
            crs:Temperature="6400"
            crs:Tint="+7"
            crs:HueAdjustmentOrange="-5"
            crs:SaturationAdjustmentGreen="-30"
            crs:LuminanceAdjustmentBlue="-15"
            crs:Sharpness="45"
            crs:LuminanceSmoothing="20"
            crs:ColorNoiseReduction="25"
            crs:PostCropVignetteAmount="-18"
            crs:GrainAmount="22"
            crs:GrainSize="34"
            crs:RedHue="+6"
            crs:RedSaturation="-4"
            crs:GreenHue="+10"
            crs:GreenSaturation="-8"
            crs:BlueHue="-12"
            crs:BlueSaturation="+14">
           <crs:Name>
            <rdf:Alt>
             <rdf:li xml:lang="x-default">Kodak Gold &amp; Warmth</rdf:li>
            </rdf:Alt>
           </crs:Name>
           <crs:Group>
            <rdf:Alt>
             <rdf:li xml:lang="x-default">Analog Pack</rdf:li>
            </rdf:Alt>
           </crs:Group>
          </rdf:Description>
         </rdf:RDF>
        </x:xmpmeta>
        "#;

    let preset = parse_xmp_preset(xmp, "Fallback").unwrap();
    assert_eq!(preset.name, "Kodak Gold & Warmth");
    assert_eq!(preset.category, "Analog Pack");
    assert!(!preset.built_in);

    // Light
    assert!(preset.mask.light);
    assert!((preset.recipe.exposure - 0.65).abs() < 1e-4);
    assert_eq!(preset.recipe.contrast, 18.0);
    assert_eq!(preset.recipe.highlights, -45.0);
    assert_eq!(preset.recipe.shadows, 32.0);
    assert_eq!(preset.recipe.whites, 10.0);
    assert_eq!(preset.recipe.blacks, -14.0);

    // Presence
    assert!(preset.mask.presence);
    assert_eq!(preset.recipe.texture, 12.0);
    assert_eq!(preset.recipe.clarity, 8.0);
    assert_eq!(preset.recipe.dehaze, 5.0);
    assert_eq!(preset.recipe.vibrance, 16.0);
    assert_eq!(preset.recipe.saturation, -6.0);

    // White balance (6400K -> (6400 - 5500) / 45 = +20.0)
    assert!(preset.mask.white_balance);
    assert!((preset.recipe.temperature - 20.0).abs() < 1e-4);
    assert_eq!(preset.recipe.tint, 7.0);

    // HSL
    assert!(preset.mask.hsl);
    assert_eq!(preset.recipe.hsl.hue[1], -5.0); // Orange
    assert_eq!(preset.recipe.hsl.saturation[3], -30.0); // Green
    assert_eq!(preset.recipe.hsl.luminance[5], -15.0); // Blue

    // Detail
    assert!(preset.mask.detail);
    assert_eq!(preset.recipe.detail.sharpen_amount, 45.0);
    assert_eq!(preset.recipe.detail.denoise_luma, 20.0);
    assert_eq!(preset.recipe.detail.denoise_chroma, 25.0);

    // Effects
    assert!(preset.mask.effects);
    assert_eq!(preset.recipe.effects.vignette_amount, -18.0);
    assert_eq!(preset.recipe.effects.grain_amount, 22.0);
    assert_eq!(preset.recipe.effects.grain_size, 34.0);

    // Calibration
    assert!(preset.mask.calibration);
    assert_eq!(preset.recipe.calibration.red_hue, 6.0);
    assert_eq!(preset.recipe.calibration.red_sat, -4.0);
    assert_eq!(preset.recipe.calibration.green_hue, 10.0);
    assert_eq!(preset.recipe.calibration.green_sat, -8.0);
    assert_eq!(preset.recipe.calibration.blue_hue, -12.0);
    assert_eq!(preset.recipe.calibration.blue_sat, 14.0);

    // Unset sections remain disabled
    assert!(!preset.mask.bw);
    assert!(!preset.mask.geometry);
    assert!(!preset.mask.masks);
    assert!(!preset.mask.optics);
}

#[test]
fn parse_xmp_bw_and_no_wb_keeps_wb_mask_false() {
    let xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Contrast2012="+35"
            crs:ConvertToGrayscale="True"
            crs:GrayMixerRed="+20"
            crs:GrayMixerBlue="-40"
            crs:GrayMixerMagenta="+10">
        </rdf:Description>
        "#;

    let preset = parse_xmp_preset(xmp, "Tri-X 400").unwrap();
    assert_eq!(preset.name, "Tri-X 400");
    assert_eq!(preset.category, "Imported XMP");
    assert!(preset.mask.light);
    assert!(preset.mask.bw);
    assert!(!preset.mask.white_balance);
    assert!(!preset.mask.hsl);
    assert!(!preset.mask.effects);
    assert!(preset.recipe.bw.enabled);
    assert_eq!(preset.recipe.bw.mix[0], 20.0); // Red
    assert_eq!(preset.recipe.bw.mix[5], -40.0); // Blue
    assert_eq!(preset.recipe.bw.mix[7], 10.0); // Magenta
}

#[test]
fn parse_xmp_rejects_invalid_input_and_imports_file() {
    assert!(parse_xmp_preset("", "Empty").is_err());
    assert!(parse_xmp_preset("not xml at all", "Plain").is_err());
    assert!(parse_xmp_preset("<html><body>No CRS here</body></html>", "Html").is_err());

    let dir = unique_temp_dir("xmp_import");
    fs::create_dir_all(&dir).unwrap();
    let xmp_path = dir.join("Cine Teal.xmp");
    fs::write(
        &xmp_path,
        r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:IncrementalTemperature="-12" crs:IncrementalTint="+4" crs:Dehaze="+15"/>"#,
    )
    .unwrap();

    let imported = import_xmp_preset(&xmp_path).unwrap();
    assert_eq!(imported.name, "Cine Teal");
    assert_eq!(imported.category, "Imported XMP");
    assert!(imported.mask.white_balance);
    assert!(imported.mask.presence);
    assert!(!imported.mask.light);
    assert_eq!(imported.recipe.temperature, -12.0);
    assert_eq!(imported.recipe.tint, 4.0);
    assert_eq!(imported.recipe.dehaze, 15.0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parse_xmp_point_tone_curves_sorting_dedup_and_legacy_fallback() {
    let xmp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
         <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description rdf:about=""
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure="+0.50"
            crs:Contrast="+15"
            crs:Clarity="+12">
           <crs:ToneCurvePV2012>
            <rdf:Seq>
             <rdf:li>192, 204</rdf:li>
             <rdf:li>0, 12</rdf:li>
             <rdf:li>64 , 50</rdf:li>
             <rdf:li>64, 58.5</rdf:li>
             <rdf:li>255,245</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012>
           <crs:ToneCurvePV2012Red>
            <rdf:Seq>
             <rdf:li>0, 5</rdf:li>
             <rdf:li>128, 136</rdf:li>
             <rdf:li>255, 255</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012Red>
           <crs:ToneCurvePV2012Green>
            <rdf:Seq>
             <rdf:li>0, 0</rdf:li>
             <rdf:li>127.5, 120</rdf:li>
             <rdf:li>255, 250</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012Green>
           <crs:ToneCurvePV2012Blue>
            <rdf:Seq>
             <rdf:li>0, 15</rdf:li>
             <rdf:li>255, 240</rdf:li>
            </rdf:Seq>
           </crs:ToneCurvePV2012Blue>
          </rdf:Description>
         </rdf:RDF>
        </x:xmpmeta>
        "#;

    let preset = parse_xmp_preset(xmp, "Matte Curves").unwrap();
    assert!(preset.mask.tone_curve);
    // Legacy basic fallbacks work when *2012 variants are absent.
    assert!(preset.mask.light);
    assert!((preset.recipe.exposure - 0.5).abs() < 1e-4);
    assert_eq!(preset.recipe.contrast, 15.0);
    assert!(preset.mask.presence);
    assert_eq!(preset.recipe.clarity, 12.0);

    // Master curve: sorted by x, duplicate x=64 keeps latest (58.5 / 255.0).
    let m = &preset.recipe.tone_curve.master_points;
    assert_eq!(m.len(), 4);
    assert!((m[0][0] - 0.0).abs() < 1e-5);
    assert!((m[0][1] - 12.0 / 255.0).abs() < 1e-5);
    assert!((m[1][0] - 64.0 / 255.0).abs() < 1e-5);
    assert!((m[1][1] - 58.5 / 255.0).abs() < 1e-5);
    assert!((m[2][0] - 192.0 / 255.0).abs() < 1e-5);
    assert!((m[2][1] - 204.0 / 255.0).abs() < 1e-5);
    assert!((m[3][0] - 1.0).abs() < 1e-5);
    assert!((m[3][1] - 245.0 / 255.0).abs() < 1e-5);

    // RGB curves
    assert_eq!(preset.recipe.tone_curve.red_points.len(), 3);
    assert!((preset.recipe.tone_curve.red_points[1][1] - 136.0 / 255.0).abs() < 1e-5);
    assert_eq!(preset.recipe.tone_curve.green_points.len(), 3);
    assert!((preset.recipe.tone_curve.green_points[1][0] - 0.5).abs() < 1e-5);
    assert_eq!(preset.recipe.tone_curve.blue_points.len(), 2);
    assert!((preset.recipe.tone_curve.blue_points[0][1] - 15.0 / 255.0).abs() < 1e-5);

    // Legacy <crs:ToneCurve> fallback when ToneCurvePV2012 is absent
    let legacy_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
          <crs:ToneCurve>
            <rdf:Seq>
              <rdf:li>0, 20</rdf:li>
              <rdf:li>255, 235</rdf:li>
            </rdf:Seq>
          </crs:ToneCurve>
        </rdf:Description>
        "#;
    let legacy = parse_xmp_preset(legacy_xmp, "Legacy Curve").unwrap();
    assert!(legacy.mask.tone_curve);
    assert_eq!(legacy.recipe.tone_curve.master_points.len(), 2);
    assert!((legacy.recipe.tone_curve.master_points[0][1] - 20.0 / 255.0).abs() < 1e-5);
    assert!((legacy.recipe.tone_curve.master_points[1][1] - 235.0 / 255.0).abs() < 1e-5);
}

#[test]
fn parse_xmp_color_grading_global_and_split_toning_fallback() {
    // Modern 3-way Color Grading (takes precedence over legacy SplitToning)
    let modern_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:ColorGradeShadowHue="212"
            crs:ColorGradeShadowSat="18"
            crs:ColorGradeShadowLum="-10"
            crs:ColorGradeMidtoneHue="45"
            crs:ColorGradeMidtoneSat="12"
            crs:ColorGradeMidtoneLum="+5"
            crs:ColorGradeHighlightHue="38"
            crs:ColorGradeHighlightSat="24"
            crs:ColorGradeHighlightLum="+8"
            crs:ColorGradeGlobalHue="180"
            crs:ColorGradeGlobalSat="50"
            crs:ColorGradeBlending="68"
            crs:ColorGradeBalance="-22"
            crs:SplitToningShadowHue="100"
            crs:SplitToningShadowSaturation="90"
            crs:SplitToningBalance="+40"/>
        "#;
    let modern = parse_xmp_preset(modern_xmp, "Modern CG").unwrap();
    assert!(modern.mask.color_grading);
    let cg = &modern.recipe.color_grading;
    assert_eq!(cg.shadows.hue_deg, 212.0);
    assert_eq!(cg.shadows.saturation, 18.0);
    assert_eq!(cg.shadows.luminance, -10.0);
    // Midtones explicitly set, so ColorGradeGlobal does not override them
    assert_eq!(cg.midtones.hue_deg, 45.0);
    assert_eq!(cg.midtones.saturation, 12.0);
    assert_eq!(cg.midtones.luminance, 5.0);
    assert_eq!(cg.highlights.hue_deg, 38.0);
    assert_eq!(cg.highlights.saturation, 24.0);
    assert_eq!(cg.highlights.luminance, 8.0);
    assert_eq!(cg.blending, 68.0);
    assert_eq!(cg.balance, -22.0);

    // Global wheel maps into midtones when midtones aren't explicitly set
    let global_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:ColorGradeGlobalHue="32"
            crs:ColorGradeGlobalSat="14"
            crs:ColorGradeGlobalLum="-6"/>
        "#;
    let global = parse_xmp_preset(global_xmp, "Global CG").unwrap();
    assert!(global.mask.color_grading);
    assert_eq!(global.recipe.color_grading.midtones.hue_deg, 32.0);
    assert_eq!(global.recipe.color_grading.midtones.saturation, 14.0);
    assert_eq!(global.recipe.color_grading.midtones.luminance, -6.0);

    // Legacy Split Toning fallback
    let split_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:SplitToningShadowHue="220"
            crs:SplitToningShadowSaturation="25"
            crs:SplitToningHighlightHue="48"
            crs:SplitToningHighlightSaturation="16"
            crs:SplitToningBalance="+15"/>
        "#;
    let split = parse_xmp_preset(split_xmp, "Legacy Split").unwrap();
    assert!(split.mask.color_grading);
    assert_eq!(split.recipe.color_grading.shadows.hue_deg, 220.0);
    assert_eq!(split.recipe.color_grading.shadows.saturation, 25.0);
    assert_eq!(split.recipe.color_grading.highlights.hue_deg, 48.0);
    assert_eq!(split.recipe.color_grading.highlights.saturation, 16.0);
    assert_eq!(split.recipe.color_grading.balance, 15.0);
}

#[test]
fn parse_lrtemplate_full_lua_preset_and_rejection() {
    let lrtemplate = r#"
        -- Legacy Lua Develop preset with comments & escaped quotes
        s = {
            id = "3A1B2C3D-1234-5678-9ABC-DEF012345678",
            internalName = "Internal Portra",
            title = "Portra \"400\" \\ Classic",
            type = "Develop",
            value = {
                settings = {
                    -- Light & Presence
                    Exposure2012 = 0.35,
                    Contrast2012 = 16,
                    Highlights2012 = -30,
                    Shadows2012 = 24,
                    Whites2012 = 8,
                    Blacks2012 = -10,
                    Texture = 6,
                    Clarity2012 = -4,
                    Dehaze = 5,
                    Vibrance = 14,
                    Saturation = -6,
                    IncrementalTemperature = 10,
                    IncrementalTint = 3,
                    -- Parametric & Point Tone Curves
                    ParametricShadows = -5,
                    ParametricHighlights = 8,
                    ToneCurvePV2012 = {
                        0, 18,
                        64, 58,
                        192, 200,
                        255, 245,
                    },
                    ToneCurvePV2012Red = { 0, 4, 255, 252 },
                    ToneCurvePV2012Blue = { 0, 12, 255, 240 },
                    -- Split Toning
                    SplitToningShadowHue = 205,
                    SplitToningShadowSaturation = 14,
                    SplitToningHighlightHue = 42,
                    SplitToningHighlightSaturation = 18,
                    SplitToningBalance = -12,
                    -- B&W + Gray Mixer
                    ConvertToGrayscale = true,
                    GrayMixerRed = 22,
                    GrayMixerBlue = -35,
                    -- HSL
                    HueAdjustmentOrange = -6,
                    SaturationAdjustmentGreen = -28,
                    LuminanceAdjustmentBlue = -14,
                    -- Detail & Effects & Calibration
                    Sharpness = 35,
                    SharpenRadius = 1.2,
                    LuminanceSmoothing = 15,
                    ColorNoiseReduction = 25,
                    PostCropVignetteAmount = -14,
                    GrainAmount = 20,
                    GrainSize = 32,
                    RedHue = 6,
                    BlueHue = -10,
                    BlueSaturation = 12,
                },
                uuid = "00000000-0000-0000-0000-000000000000",
            },
            version = 0,
        }
        "#;

    let preset = parse_lrtemplate_preset(lrtemplate, "Fallback", Some("Film Pack")).unwrap();
    assert_eq!(preset.name, "Portra \"400\" \\ Classic");
    assert_eq!(preset.category, "Film Pack");
    assert!(!preset.built_in);

    // Light & Presence & WB
    assert!(preset.mask.light);
    assert!((preset.recipe.exposure - 0.35).abs() < 1e-4);
    assert_eq!(preset.recipe.contrast, 16.0);
    assert_eq!(preset.recipe.highlights, -30.0);
    assert_eq!(preset.recipe.shadows, 24.0);
    assert!(preset.mask.presence);
    assert_eq!(preset.recipe.clarity, -4.0);
    assert_eq!(preset.recipe.vibrance, 14.0);
    assert!(preset.mask.white_balance);
    assert_eq!(preset.recipe.temperature, 10.0);
    assert_eq!(preset.recipe.tint, 3.0);

    // Curves
    assert!(preset.mask.tone_curve);
    assert_eq!(preset.recipe.tone_curve.parametric_shadows, -5.0);
    assert_eq!(preset.recipe.tone_curve.parametric_highlights, 8.0);
    assert_eq!(preset.recipe.tone_curve.master_points.len(), 4);
    assert!((preset.recipe.tone_curve.master_points[0][1] - 18.0 / 255.0).abs() < 1e-5);
    assert!((preset.recipe.tone_curve.master_points[1][0] - 64.0 / 255.0).abs() < 1e-5);
    assert!((preset.recipe.tone_curve.master_points[3][1] - 245.0 / 255.0).abs() < 1e-5);
    assert_eq!(preset.recipe.tone_curve.red_points.len(), 2);
    assert_eq!(preset.recipe.tone_curve.blue_points.len(), 2);

    // Split Toning
    assert!(preset.mask.color_grading);
    assert_eq!(preset.recipe.color_grading.shadows.hue_deg, 205.0);
    assert_eq!(preset.recipe.color_grading.shadows.saturation, 14.0);
    assert_eq!(preset.recipe.color_grading.highlights.hue_deg, 42.0);
    assert_eq!(preset.recipe.color_grading.highlights.saturation, 18.0);
    assert_eq!(preset.recipe.color_grading.balance, -12.0);

    // B&W & HSL & Detail & Effects & Calibration
    assert!(preset.mask.bw);
    assert!(preset.recipe.bw.enabled);
    assert_eq!(preset.recipe.bw.mix[0], 22.0);
    assert_eq!(preset.recipe.bw.mix[5], -35.0);
    assert!(preset.mask.hsl);
    assert_eq!(preset.recipe.hsl.hue[1], -6.0);
    assert_eq!(preset.recipe.hsl.saturation[3], -28.0);
    assert_eq!(preset.recipe.hsl.luminance[5], -14.0);
    assert!(preset.mask.detail);
    assert_eq!(preset.recipe.detail.sharpen_amount, 35.0);
    assert!((preset.recipe.detail.sharpen_radius - 1.2).abs() < 1e-4);
    assert!(preset.mask.effects);
    assert_eq!(preset.recipe.effects.vignette_amount, -14.0);
    assert_eq!(preset.recipe.effects.grain_amount, 20.0);
    assert!(preset.mask.calibration);
    assert_eq!(preset.recipe.calibration.red_hue, 6.0);
    assert_eq!(preset.recipe.calibration.blue_hue, -10.0);
    assert_eq!(preset.recipe.calibration.blue_sat, 12.0);
    assert!(!preset.mask.geometry);
    assert!(!preset.mask.masks);
    assert!(!preset.mask.optics);

    // Rejection of garbage / non-template / non-Develop inputs
    assert!(parse_lrtemplate_preset("", "Empty", None).is_err());
    assert!(parse_lrtemplate_preset("just random text", "Bad", None).is_err());
    assert!(parse_lrtemplate_preset("foo = { bar = 1 }", "NonTemplate", None).is_err());
    assert!(
        parse_lrtemplate_preset(
            r#"s = { title = "Web Export", type = "Export", value = {} }"#,
            "Export",
            None
        )
        .is_err()
    );
    assert!(parse_lrtemplate_preset(r#"s = { title = "Unterminated"#, "Broken", None).is_err());
}

#[test]
fn recursive_batch_pack_import_categories_formats_and_collision_handling() {
    let root = unique_temp_dir("batch_pack");
    let pack_dir = root.join("CommercialPack");
    let presets_dir = root.join("user_presets");

    fs::create_dir_all(pack_dir.join("Portraits")).unwrap();
    fs::create_dir_all(pack_dir.join("Monochrome")).unwrap();
    fs::create_dir_all(pack_dir.join("Vintage")).unwrap();
    fs::create_dir_all(pack_dir.join(".hidden_dir")).unwrap();

    // Pre-populate an existing user preset in a DIFFERENT category with the same ID as an imported preset.
    let existing = Preset {
        id: "xmp_warm_glow".to_owned(),
        name: "Warm Glow".to_owned(),
        category: "Existing Custom".to_owned(),
        built_in: false,
        recipe: EditRecipe {
            contrast: 5.0,
            ..Default::default()
        },
        mask: CopySyncMask::default(),
    };
    save_user_preset(&presets_dir, &existing).unwrap();

    // 1. Subfolder XMP without <crs:Group> -> inherits "Portraits", collides with existing -> disambiguated!
    fs::write(
        pack_dir.join("Portraits").join("Warm Glow.xmp"),
        r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.25"/>"#,
    )
    .unwrap();

    // 2. Another subfolder XMP with the SAME name -> inherits "Vintage", collides in batch -> disambiguated!
    fs::write(
        pack_dir.join("Vintage").join("Warm Glow.xmp"),
        r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="+20"/>"#,
    )
    .unwrap();

    // 3. Subfolder .lrtemplate -> inherits "Monochrome"
    fs::write(
        pack_dir.join("Monochrome").join("HP5.lrtemplate"),
        r#"s = { title = "Ilford HP5", type = "Develop", value = { settings = { ConvertToGrayscale = true, Contrast2012 = 28 } } }"#,
    )
    .unwrap();

    // 4. Subfolder XMP WITH explicit <crs:Group> -> preserves explicit group
    fs::write(
        pack_dir.join("Portraits").join("Studio.xmp"),
        r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Group="Pro Studio" crs:Clarity2012="+10"/>"#,
    )
    .unwrap();

    // 5. Corrupted XMP -> recorded in `failed` without aborting batch
    fs::write(
        pack_dir.join("Vintage").join("broken.xmp"),
        "not valid xmp content",
    )
    .unwrap();

    // 6. Ignored files: hidden dir, hidden file, non-preset readme
    fs::write(
        pack_dir.join(".hidden_dir").join("Secret.xmp"),
        r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="+50"/>"#,
    )
    .unwrap();
    fs::write(
        pack_dir.join("Portraits").join(".DS_Store.xmp"),
        r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="+50"/>"#,
    )
    .unwrap();
    fs::write(pack_dir.join("README.txt"), "Install instructions").unwrap();

    assert!(is_importable_preset_file(Path::new("Look.XMP")));
    assert!(is_importable_preset_file(Path::new("Film.lrtemplate")));
    assert!(is_importable_preset_file(Path::new("My.rawrpreset.json")));
    assert!(!is_importable_preset_file(Path::new(".hidden.xmp")));
    assert!(!is_importable_preset_file(Path::new("README.txt")));

    let report = import_presets_from_paths(&[pack_dir], &presets_dir);
    assert_eq!(report.imported.len(), 4);
    assert_eq!(report.failed.len(), 1);
    assert!(report.failed[0].0.ends_with("broken.xmp"));

    // Verify subfolder categories & explicit group preservation
    let hp5 = report
        .imported
        .iter()
        .find(|p| p.name == "Ilford HP5")
        .unwrap();
    assert_eq!(hp5.category, "Monochrome");
    assert!(hp5.recipe.bw.enabled);

    let studio = report.imported.iter().find(|p| p.name == "Studio").unwrap();
    assert_eq!(studio.category, "Pro Studio");

    let warm_portraits = report
        .imported
        .iter()
        .find(|p| p.name == "Warm Glow" && p.category == "Portraits")
        .unwrap();
    let warm_vintage = report
        .imported
        .iter()
        .find(|p| p.name == "Warm Glow" && p.category == "Vintage")
        .unwrap();
    assert_ne!(warm_portraits.id, existing.id);
    assert_ne!(warm_vintage.id, existing.id);
    assert_ne!(warm_portraits.id, warm_vintage.id);

    // Verify all 5 presets (1 existing + 4 imported) are persisted cleanly on disk
    let persisted = load_user_presets(&presets_dir);
    assert_eq!(persisted.len(), 5);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn apply_to_with_amount_scales_scalars_curves_and_color_grading() {
    let preset = Preset {
        id: "test_scale".to_owned(),
        name: "Scale Test".to_owned(),
        category: "Test".to_owned(),
        built_in: false,
        recipe: EditRecipe {
            exposure: 1.0,
            contrast: 40.0,
            temperature: 20.0,
            tone_curve: ToneCurveSettings {
                parametric_highlights: -20.0,
                master_points: vec![[0.0, 0.10], [0.5, 0.60], [1.0, 0.90]],
                red_points: vec![[0.0, 0.0], [0.5, 0.65], [1.0, 1.0]],
                ..Default::default()
            },
            hsl: HslSettings {
                hue: [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                saturation: [0.0, -40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                luminance: [0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            color_grading: ColorGradingSettings {
                shadows: ColorWheel {
                    hue_deg: 210.0,
                    saturation: 30.0,
                    luminance: -10.0,
                },
                highlights: ColorWheel {
                    hue_deg: 42.0,
                    saturation: 60.0,
                    luminance: 20.0,
                },
                blending: 70.0,
                balance: -20.0,
                ..Default::default()
            },
            bw: BwSettings {
                enabled: true,
                mix: [20.0, 0.0, 0.0, 0.0, 0.0, -30.0, 0.0, 0.0],
            },
            detail: crate::recipe::DetailSettings {
                sharpen_amount: 60.0,
                sharpen_radius: 1.5,
                sharpen_detail: 40.0,
                sharpen_masking: 20.0,
                denoise_luma: 24.0,
                denoise_chroma: 30.0,
            },
            effects: EffectsSettings {
                vignette_amount: -30.0,
                vignette_midpoint: 40.0,
                vignette_feather: 65.0,
                grain_amount: 40.0,
                grain_size: 35.0,
            },
            calibration: CalibrationSettings {
                red_hue: 12.0,
                blue_sat: -18.0,
                ..Default::default()
            },
            ..Default::default()
        },
        mask: CopySyncMask {
            white_balance: true,
            geometry: false,
            optics: false,
            masks: false,
            ..CopySyncMask::default()
        },
    };

    // 0.0 leaves target completely untouched
    let mut target_zero = EditRecipe {
        exposure: -0.75,
        contrast: 12.0,
        ..Default::default()
    };
    let before = target_zero.clone();
    preset.apply_to_with_amount(&mut target_zero, 0.0);
    assert_eq!(target_zero, before);

    // 0.5 scales halfway smoothly
    let mut target_half = EditRecipe::default();
    preset.apply_to_with_amount(&mut target_half, 0.5);
    assert!((target_half.exposure - 0.5).abs() < 1e-5);
    assert!((target_half.contrast - 20.0).abs() < 1e-5);
    assert!((target_half.temperature - 10.0).abs() < 1e-5);
    assert!((target_half.tone_curve.parametric_highlights - (-10.0)).abs() < 1e-5);
    // Point curve interpolated around y = x: [0.0, 0.05], [0.5, 0.55], [1.0, 0.95]
    assert!((target_half.tone_curve.master_points[0][1] - 0.05).abs() < 1e-5);
    assert!((target_half.tone_curve.master_points[1][1] - 0.55).abs() < 1e-5);
    assert!((target_half.tone_curve.master_points[2][1] - 0.95).abs() < 1e-5);
    assert!((target_half.tone_curve.red_points[1][1] - 0.575).abs() < 1e-5);
    // Color grading preserves hue, scales sat/lum, interpolates blending around 50
    assert_eq!(target_half.color_grading.shadows.hue_deg, 210.0);
    assert!((target_half.color_grading.shadows.saturation - 15.0).abs() < 1e-5);
    assert!((target_half.color_grading.shadows.luminance - (-5.0)).abs() < 1e-5);
    assert_eq!(target_half.color_grading.highlights.hue_deg, 42.0);
    assert!((target_half.color_grading.highlights.saturation - 30.0).abs() < 1e-5);
    assert!((target_half.color_grading.blending - 60.0).abs() < 1e-5);
    assert!((target_half.color_grading.balance - (-10.0)).abs() < 1e-5);
    // B&W preserves enabled flag, scales mix
    assert!(target_half.bw.enabled);
    assert!((target_half.bw.mix[0] - 10.0).abs() < 1e-5);
    assert!((target_half.bw.mix[5] - (-15.0)).abs() < 1e-5);
    // Detail & Effects preserve non-amount parameters
    assert!((target_half.detail.sharpen_amount - 30.0).abs() < 1e-5);
    assert_eq!(target_half.detail.sharpen_radius, 1.5);
    assert_eq!(target_half.detail.sharpen_detail, 40.0);
    assert_eq!(target_half.detail.sharpen_masking, 20.0);
    assert!((target_half.effects.vignette_amount - (-15.0)).abs() < 1e-5);
    assert_eq!(target_half.effects.vignette_midpoint, 40.0);
    assert_eq!(target_half.effects.vignette_feather, 65.0);
    assert!((target_half.effects.grain_amount - 20.0).abs() < 1e-5);
    assert_eq!(target_half.effects.grain_size, 35.0);

    // 1.0 matches apply_to identically
    let mut target_full = EditRecipe::default();
    let mut target_compat = EditRecipe::default();
    preset.apply_to_with_amount(&mut target_full, 1.0);
    preset.apply_to(&mut target_compat);
    assert_eq!(target_full, target_compat);

    // 2.0 doubles and clamps cleanly
    let mut target_double = EditRecipe::default();
    preset.apply_to_with_amount(&mut target_double, 2.0);
    assert!((target_double.exposure - 2.0).abs() < 1e-5);
    assert!((target_double.contrast - 80.0).abs() < 1e-5);
    assert!((target_double.tone_curve.master_points[0][1] - 0.20).abs() < 1e-5);
    assert!((target_double.tone_curve.master_points[1][1] - 0.70).abs() < 1e-5);
    assert!((target_double.tone_curve.master_points[2][1] - 0.80).abs() < 1e-5);
    assert_eq!(target_double.color_grading.shadows.hue_deg, 210.0);
    assert!((target_double.color_grading.shadows.saturation - 60.0).abs() < 1e-5);
    // Highlights saturation 60 * 2.0 = 120 -> clamped to 100
    assert_eq!(target_double.color_grading.highlights.saturation, 100.0);
    assert!((target_double.color_grading.blending - 90.0).abs() < 1e-5);
    assert!((target_double.color_grading.balance - (-40.0)).abs() < 1e-5);
    assert!((target_double.detail.sharpen_amount - 120.0).abs() < 1e-5);
    assert!((target_double.calibration.red_hue - 24.0).abs() < 1e-5);
    assert!((target_double.calibration.blue_sat - (-36.0)).abs() < 1e-5);
}

/// Minimal pure-Rust ZIP builder for unit tests supporting Stored (0) and Deflate (8).
fn build_test_zip(entries: &[(&str, &[u8], u16)]) -> Vec<u8> {
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    let mut out = Vec::new();
    let mut cd = Vec::new();

    for &(name, data, method) in entries {
        let compressed = match method {
            0 => data.to_vec(),
            8 => {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(data).unwrap();
                enc.finish().unwrap()
            }
            _ => panic!("unsupported test compression method"),
        };

        let local_offset = out.len() as u32;
        let name_bytes = name.as_bytes();
        let comp_len = compressed.len() as u32;
        let uncomp_len = data.len() as u32;

        // Local File Header
        out.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by reader)
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&compressed);

        // Central Directory File Header
        cd.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
        cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
        cd.extend_from_slice(&0u16.to_le_bytes()); // flags
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
        cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
        cd.extend_from_slice(&comp_len.to_le_bytes());
        cd.extend_from_slice(&uncomp_len.to_le_bytes());
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
        cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
        cd.extend_from_slice(&0u16.to_le_bytes()); // disk number
        cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        cd.extend_from_slice(&local_offset.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);

    // End of Central Directory
    let count = entries.len() as u16;
    out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    out
}

#[test]
fn zip_reader_supports_stored_deflate_and_rejects_path_traversal() {
    let zip_bytes = build_test_zip(&[
        ("Pack/Stored.txt", b"hello stored world", 0),
        (
            "Pack/Deflated.txt",
            b"hello deflated world repeated repeated repeated repeated!",
            8,
        ),
        ("Pack/EmptyDir/", b"", 0),
    ]);

    let entries = extract_zip_entries(&zip_bytes).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, "Pack/Stored.txt");
    assert_eq!(entries[0].1, b"hello stored world");
    assert_eq!(entries[1].0, "Pack/Deflated.txt");
    assert_eq!(
        entries[1].1,
        b"hello deflated world repeated repeated repeated repeated!"
    );

    // Reject path traversal (`..`), absolute paths, and Windows drive prefixes.
    for bad_name in [
        "../evil.xmp",
        "Pack/../../evil.xmp",
        "/etc/passwd",
        "C:\\Windows\\evil.xmp",
    ] {
        let evil_zip = build_test_zip(&[(bad_name, b"bad", 0)]);
        assert!(
            extract_zip_entries(&evil_zip).is_err(),
            "expected '{bad_name}' to be rejected"
        );
    }

    assert!(extract_zip_entries(b"not a zip file").is_err());
}

#[test]
fn zip_reader_rejects_overlapping_and_cumulative_zip_bombs() {
    // 1. Overlapping-entry zip bomb: two Central Directory entries pointing to the same LFH offset.
    let mut overlap_zip = Vec::new();
    let lfh_offset = 0u32;
    let payload = b"shared payload";
    let name_a = b"a.xmp";
    let name_b = b"b.xmp";

    // Single Local File Header at offset 0.
    overlap_zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
    overlap_zip.extend_from_slice(&20u16.to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes()); // stored
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());
    overlap_zip.extend_from_slice(&0u32.to_le_bytes());
    overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    overlap_zip.extend_from_slice(&(name_a.len() as u16).to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());
    overlap_zip.extend_from_slice(name_a);
    overlap_zip.extend_from_slice(payload);

    // Two Central Directory headers both pointing to `lfh_offset = 0`.
    let cd_offset = overlap_zip.len() as u32;
    for name in [&name_a[..], &name_b[..]] {
        overlap_zip.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
        overlap_zip.extend_from_slice(&20u16.to_le_bytes());
        overlap_zip.extend_from_slice(&20u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u32.to_le_bytes());
        overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        overlap_zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        overlap_zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u16.to_le_bytes());
        overlap_zip.extend_from_slice(&0u32.to_le_bytes());
        overlap_zip.extend_from_slice(&lfh_offset.to_le_bytes());
        overlap_zip.extend_from_slice(name);
    }
    let cd_size = (overlap_zip.len() as u32) - cd_offset;
    overlap_zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());
    overlap_zip.extend_from_slice(&2u16.to_le_bytes());
    overlap_zip.extend_from_slice(&2u16.to_le_bytes());
    overlap_zip.extend_from_slice(&cd_size.to_le_bytes());
    overlap_zip.extend_from_slice(&cd_offset.to_le_bytes());
    overlap_zip.extend_from_slice(&0u16.to_le_bytes());

    let overlap_err = extract_zip_entries(&overlap_zip)
        .expect_err("overlapping local header offsets must be rejected");
    assert!(
        overlap_err.contains("duplicate local header offset"),
        "unexpected error: {overlap_err}"
    );

    // 2. Cumulative multi-entry zip bomb: 5 deflated 30 MiB entries (each <= 32 MiB, total 150 MiB > 128 MiB).
    // Even with lied-about header uncompressed_size = 1024, actual inflated output exceeds cumulative cap.
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
    let mb = vec![0u8; 1024 * 1024];
    for _ in 0..30 {
        enc.write_all(&mb).unwrap();
    }
    let deflated_30m = enc.finish().unwrap();

    let mut bomb_zip = Vec::new();
    let mut cd = Vec::new();
    for idx in 0..5u32 {
        let name = format!("entry_{idx}.xmp");
        let name_bytes = name.as_bytes();
        let lfh_off = bomb_zip.len() as u32;

        bomb_zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        bomb_zip.extend_from_slice(&20u16.to_le_bytes());
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());
        bomb_zip.extend_from_slice(&8u16.to_le_bytes()); // deflate
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());
        bomb_zip.extend_from_slice(&0u32.to_le_bytes());
        bomb_zip.extend_from_slice(&(deflated_30m.len() as u32).to_le_bytes());
        bomb_zip.extend_from_slice(&1024u32.to_le_bytes()); // spoofed header size
        bomb_zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        bomb_zip.extend_from_slice(&0u16.to_le_bytes());
        bomb_zip.extend_from_slice(name_bytes);
        bomb_zip.extend_from_slice(&deflated_30m);

        cd.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&(deflated_30m.len() as u32).to_le_bytes());
        cd.extend_from_slice(&1024u32.to_le_bytes()); // spoofed header size
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lfh_off.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }

    let cd_off = bomb_zip.len() as u32;
    let cd_len = cd.len() as u32;
    bomb_zip.extend_from_slice(&cd);
    bomb_zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    bomb_zip.extend_from_slice(&0u16.to_le_bytes());
    bomb_zip.extend_from_slice(&0u16.to_le_bytes());
    bomb_zip.extend_from_slice(&5u16.to_le_bytes());
    bomb_zip.extend_from_slice(&5u16.to_le_bytes());
    bomb_zip.extend_from_slice(&cd_len.to_le_bytes());
    bomb_zip.extend_from_slice(&cd_off.to_le_bytes());
    bomb_zip.extend_from_slice(&0u16.to_le_bytes());

    let cum_err = extract_zip_entries(&bomb_zip)
        .expect_err("cumulative multi-entry zip bomb must be rejected");
    assert!(
        cum_err.contains("cumulative decompressed size"),
        "unexpected error: {cum_err}"
    );
}

#[test]
fn zip_preset_pack_import_unpacks_formats_skips_macosx_and_preserves_categories() {
    let root = unique_temp_dir("zip_pack");
    let presets_dir = root.join("user_presets");
    fs::create_dir_all(&root).unwrap();

    let xmp_stored = br#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.40" crs:Contrast2012="+12"/>"#;
    let lrt_deflated = br#"s = { title = "Velvia 50", type = "Develop", value = { settings = { Vibrance = 25, Saturation = 10 } } }"#;
    let json_preset = Preset {
        id: "json_mood".to_owned(),
        name: "Moody Blue".to_owned(),
        category: String::new(), // generic/empty -> inherits internal zip folder "Cinema"
        built_in: false,
        recipe: EditRecipe {
            temperature: -15.0,
            ..Default::default()
        },
        mask: CopySyncMask::default(),
    };
    let json_bytes = serde_json::to_vec(&json_preset).unwrap();

    let zip_bytes = build_test_zip(&[
        ("AnalogPack/Portraits/Warm Skin.xmp", xmp_stored, 0),
        ("AnalogPack/Slide/Velvia.lrtemplate", lrt_deflated, 8),
        ("AnalogPack/Cinema/Moody.rawrpreset.json", &json_bytes, 8),
        (
            "__MACOSX/AnalogPack/Portraits/._Warm Skin.xmp",
            xmp_stored,
            0,
        ),
        ("AnalogPack/Portraits/.hidden.xmp", xmp_stored, 0),
        ("AnalogPack/README.txt", b"Instructions", 0),
    ]);

    let zip_path = root.join("AnalogPack.zip");
    fs::write(&zip_path, &zip_bytes).unwrap();
    assert!(is_importable_preset_file(&zip_path));

    let report = import_presets_from_paths(&[zip_path], &presets_dir);
    assert!(
        report.failed.is_empty(),
        "unexpected failures: {:?}",
        report.failed
    );
    assert_eq!(report.imported.len(), 3);

    let warm = report
        .imported
        .iter()
        .find(|p| p.name == "Warm Skin")
        .unwrap();
    assert_eq!(warm.category, "Portraits");
    assert!((warm.recipe.exposure - 0.40).abs() < 1e-4);

    let velvia = report
        .imported
        .iter()
        .find(|p| p.name == "Velvia 50")
        .unwrap();
    assert_eq!(velvia.category, "Slide");
    assert_eq!(velvia.recipe.vibrance, 25.0);

    let moody = report
        .imported
        .iter()
        .find(|p| p.name == "Moody Blue")
        .unwrap();
    assert_eq!(moody.category, "Cinema");
    assert_eq!(moody.recipe.temperature, -15.0);

    let persisted = load_user_presets(&presets_dir);
    assert_eq!(persisted.len(), 3);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn parse_xmp_crs_look_name_fallback_and_grayscale() {
    // 1. Missing top-level crs:Name -> falls back to crs:Look Name; honors crs:ConvertToGrayscale="True".
    let look_only_xmp = r#"
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
         <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description rdf:about=""
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Contrast2012="+20">
           <crs:Look>
            <rdf:Description
              crs:Name="Adobe Monochrome"
              crs:Amount="1.000000"
              crs:ConvertToGrayscale="True"/>
           </crs:Look>
          </rdf:Description>
         </rdf:RDF>
        </x:xmpmeta>
        "#;
    let preset = parse_xmp_preset(look_only_xmp, "FallbackName").unwrap();
    assert_eq!(preset.name, "Adobe Monochrome");
    assert!(preset.mask.bw);
    assert!(preset.recipe.bw.enabled);
    assert_eq!(preset.recipe.contrast, 20.0);

    // 2. Top-level <crs:Name> element takes priority over <crs:Look crs:Name="..."> attribute.
    let top_level_wins_xmp = r#"
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure2012="+0.30">
          <crs:Name>
            <rdf:Alt>
              <rdf:li xml:lang="x-default">My Signature Preset</rdf:li>
            </rdf:Alt>
          </crs:Name>
          <crs:Look>
            <rdf:Description crs:Name="Adobe Color" crs:Amount="1.0">
              <crs:Group><rdf:Alt><rdf:li>Profiles</rdf:li></rdf:Alt></crs:Group>
              <crs:Parameters>
                <rdf:Description crs:ConvertToGrayscale="True"/>
              </crs:Parameters>
            </rdf:Description>
          </crs:Look>
        </rdf:Description>
        "#;
    let preset2 = parse_xmp_preset(top_level_wins_xmp, "Fallback2").unwrap();
    assert_eq!(preset2.name, "My Signature Preset");
    assert_eq!(preset2.category, "Imported XMP");
    assert!(preset2.recipe.bw.enabled);
    assert!(preset2.mask.bw);
}

#[test]
fn xmp_develop_recipe_roundtrip_calibration_profile_hsl_and_crop() {
    let mut orig = EditRecipe {
        camera_profile: CameraProfileId::FujiClassicChrome,
        exposure: 0.75,
        contrast: 18.0,
        highlights: -35.0,
        shadows: 28.0,
        whites: 12.0,
        blacks: -15.0,
        texture: 14.0,
        clarity: 9.0,
        dehaze: 6.0,
        vibrance: 20.0,
        saturation: -8.0,
        temperature: 15.0,
        tint: -4.0,
        ..Default::default()
    };
    orig.calibration = CalibrationSettings {
        shadows_tint: -38.0,
        red_hue: 10.0,
        red_sat: -5.0,
        green_hue: 12.0,
        green_sat: -6.0,
        blue_hue: -14.0,
        blue_sat: 16.0,
    };
    orig.detail.sharpen_amount = 48.0;
    orig.detail.denoise_luma = 22.0;
    orig.detail.denoise_chroma = 30.0;
    orig.hsl.hue = [5.0, -4.0, 0.0, -12.0, 6.0, -10.0, 0.0, 3.0];
    orig.hsl.saturation = [8.0, 4.0, -10.0, -25.0, -6.0, -14.0, 2.0, -3.0];
    orig.hsl.luminance = [-2.0, 6.0, 4.0, -8.0, 0.0, -12.0, 3.0, 1.0];
    orig.bw.enabled = true;
    orig.bw.mix = [10.0, 15.0, 5.0, -10.0, -15.0, -25.0, -5.0, 0.0];
    orig.geometry.crop_rect = [0.1, 0.15, 0.85, 0.9];
    orig.geometry.straighten_deg = -3.25;

    let attrs = serialize_recipe_to_crs_attrs(&orig);
    let find_attr = |k: &str| {
        attrs
            .iter()
            .find(|(ak, _)| ak == k)
            .map(|(_, av)| av.as_str())
    };
    assert_eq!(find_attr("crs:HasSettings"), Some("True"));
    assert_eq!(find_attr("crs:Version"), Some("17.0"));
    assert_eq!(
        find_attr("crs:CameraProfile"),
        Some("Camera CLASSIC CHROME")
    );
    assert_eq!(find_attr("crs:ShadowTint"), Some("-38"));
    assert_eq!(find_attr("crs:ConvertToGrayscale"), Some("True"));
    assert_eq!(find_attr("crs:HasCrop"), Some("True"));

    // Build a standards-compliant XMP sidecar from serialized attributes
    let mut xml = String::from(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/""#,
    );
    for (k, v) in &attrs {
        xml.push_str(&format!("\n  {k}=\"{v}\""));
    }
    xml.push_str("/></rdf:RDF></x:xmpmeta>");

    let parsed = parse_xmp_develop_recipe(&xml).expect("should parse serialized XMP recipe");
    assert_eq!(parsed.camera_profile, CameraProfileId::FujiClassicChrome);
    assert!((parsed.exposure - 0.75).abs() < 1e-3);
    assert_eq!(parsed.contrast, 18.0);
    assert_eq!(parsed.highlights, -35.0);
    assert_eq!(parsed.shadows, 28.0);
    assert_eq!(parsed.whites, 12.0);
    assert_eq!(parsed.blacks, -15.0);
    assert_eq!(parsed.texture, 14.0);
    assert_eq!(parsed.clarity, 9.0);
    assert_eq!(parsed.dehaze, 6.0);
    assert_eq!(parsed.vibrance, 20.0);
    assert_eq!(parsed.saturation, -8.0);
    assert_eq!(parsed.temperature, 15.0);
    assert_eq!(parsed.tint, -4.0);
    assert_eq!(parsed.calibration, orig.calibration);
    assert_eq!(parsed.detail.sharpen_amount, 48.0);
    assert_eq!(parsed.detail.denoise_luma, 22.0);
    assert_eq!(parsed.detail.denoise_chroma, 30.0);
    assert_eq!(parsed.hsl, orig.hsl);
    assert_eq!(parsed.bw, orig.bw);
    for i in 0..4 {
        assert!((parsed.geometry.crop_rect[i] - orig.geometry.crop_rect[i]).abs() < 1e-4);
    }
    assert!((parsed.geometry.straighten_deg - (-3.25)).abs() < 1e-3);

    // Preset importer also picks up crs:ShadowTint and crs:CameraProfile
    let preset = parse_xmp_preset(&xml, "Classic Chrome Test").unwrap();
    assert_eq!(
        preset.recipe.camera_profile,
        CameraProfileId::FujiClassicChrome
    );
    assert_eq!(preset.recipe.calibration.shadows_tint, -38.0);
    assert!(preset.mask.profile);
    assert!(preset.mask.calibration);

    // Curation-only XMP sidecar (no crs:* develop settings) returns None
    let curation_only = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>"#;
    assert_eq!(parse_xmp_develop_recipe(curation_only), None);
}

#[test]
fn xmp_hdr_edit_mode_two_way_roundtrip() {
    // Default SDR recipe must not emit crs:HDREditMode
    let sdr = EditRecipe::default();
    let sdr_attrs = serialize_recipe_to_crs_attrs(&sdr);
    assert!(
        !sdr_attrs.iter().any(|(k, _)| k == "crs:HDREditMode"),
        "SDR recipe should not emit crs:HDREditMode"
    );

    // HDR recipe emits ("crs:HDREditMode", "1") and roundtrips back to hdr_edit = true
    let hdr = EditRecipe {
        hdr_edit: true,
        exposure: 1.25,
        ..Default::default()
    };
    let hdr_attrs = serialize_recipe_to_crs_attrs(&hdr);
    assert!(
        hdr_attrs
            .iter()
            .any(|(k, v)| k == "crs:HDREditMode" && v == "1"),
        "HDR recipe must emit crs:HDREditMode=\"1\""
    );

    let mut xml = String::from(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/""#,
    );
    for (k, v) in &hdr_attrs {
        xml.push_str(&format!("\n  {k}=\"{v}\""));
    }
    xml.push_str("/></rdf:RDF></x:xmpmeta>");

    let parsed = parse_xmp_develop_recipe(&xml).expect("should parse HDR XMP recipe");
    assert!(parsed.hdr_edit, "crs:HDREditMode=\"1\" must parse true");
    assert!((parsed.exposure - 1.25).abs() < 1e-3);

    // Also accepts crs:HDREditMode="true" / "True" and preset import
    let true_xml = r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HDREditMode="true"/>"#;
    let parsed_true =
        parse_xmp_develop_recipe(true_xml).expect("should parse crs:HDREditMode=\"true\"");
    assert!(parsed_true.hdr_edit);
    let preset_true = parse_xmp_preset(true_xml, "HDR Preset").unwrap();
    assert!(preset_true.recipe.hdr_edit);
    assert!(preset_true.mask.light);

    // Explicit "0" / "false" keeps hdr_edit = false
    let off_xml = r#"<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HDREditMode="0"/>"#;
    let parsed_off = parse_xmp_develop_recipe(off_xml).expect("should parse crs:HDREditMode=\"0\"");
    assert!(!parsed_off.hdr_edit);
}

#[test]
fn import_external_adaptive_portrait_xmp_preset_saves_adaptive_without_noop_global() {
    let dir = std::env::temp_dir().join(format!(
        "rawr_test_adaptive_xmp_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let presets_dir = dir.join("presets");
    fs::create_dir_all(&presets_dir).unwrap();

    let xmp_path = dir.join("Studio Soft Portrait.xmp");
    let xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about=""
  xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
  crs:PresetType="Normal"
  crs:HasSettings="True">
  <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Studio Soft Portrait</rdf:li></rdf:Alt></crs:Name>
  <crs:MaskGroupBasedCorrections>
    <rdf:Seq>
      <rdf:li crs:What="Correction" crs:CorrectionName="Face Skin" crs:CorrectionActive="true" crs:LocalTexture="-0.45" crs:LocalClarity2012="-0.20" crs:LocalExposure2012="0.0375">
        <crs:CorrectionMasks>
          <rdf:Seq>
            <rdf:li><rdf:Description crs:What="Mask/Image" crs:MaskName="Face Skin"/></rdf:li>
          </rdf:Seq>
        </crs:CorrectionMasks>
      </rdf:li>
      <rdf:li crs:What="Correction" crs:CorrectionName="Iris and Pupil" crs:CorrectionActive="true" crs:LocalExposure2012="0.075" crs:LocalClarity2012="0.25" crs:LocalSaturation="0.20">
        <crs:CorrectionMasks>
          <rdf:Seq>
            <rdf:li crs:What="Mask/Image" crs:MaskName="Iris and Pupil"/>
          </rdf:Seq>
        </crs:CorrectionMasks>
      </rdf:li>
    </rdf:Seq>
  </crs:MaskGroupBasedCorrections>
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>"#;
    fs::write(&xmp_path, xmp).unwrap();

    let report = import_presets_from_paths(std::slice::from_ref(&xmp_path), &presets_dir);
    assert!(
        report.failed.is_empty(),
        "unexpected import failures: {:?}",
        report.failed
    );
    assert!(
        report.imported.is_empty(),
        "mask-only Adaptive .xmp should not create a no-op global preset duplicate"
    );
    assert_eq!(report.imported_adaptive.len(), 1);
    let adaptive = &report.imported_adaptive[0];
    assert_eq!(adaptive.name, "Studio Soft Portrait");
    assert_eq!(adaptive.layers.len(), 2);
    assert_eq!(
        adaptive.layers[0].source,
        crate::AiMaskSource::People {
            parts: vec![crate::PeopleMaskPart::FaceSkin],
            person_index: None,
        }
    );
    assert!((adaptive.layers[0].adjustments.texture - (-45.0)).abs() < 1e-2);
    assert_eq!(
        adaptive.layers[1].source,
        crate::AiMaskSource::People {
            parts: vec![crate::PeopleMaskPart::IrisPupil],
            person_index: None,
        }
    );
    assert!((adaptive.layers[1].adjustments.exposure - 0.30).abs() < 1e-2);

    // Verify persisted into adaptive_presets.json alongside presets_dir.
    let persisted = crate::load_user_adaptive_presets(&presets_dir);
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].name, "Studio Soft Portrait");
    assert_eq!(persisted[0].layers.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}
