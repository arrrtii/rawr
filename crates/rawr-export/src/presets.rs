//! Built-in and user-saved named export presets (`*.exportpreset.json`).

use crate::{
    ExportFormat, ExportSettings, MetadataPolicy, OutputSharpening, ResizeMode, WatermarkMode,
    WatermarkPosition, WatermarkSettings,
};
use rawr_color::OutputColorSpace;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const EXPORT_PRESET_EXT: &str = ".exportpreset.json";

/// Named, serializable export preset wrapping [`ExportSettings`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportPreset {
    pub id: String,
    pub name: String,
    pub built_in: bool,
    pub settings: ExportSettings,
}

/// Returns the built-in photography export presets shipped with `rawr`.
pub fn builtin_export_presets() -> Vec<ExportPreset> {
    vec![
        ExportPreset {
            id: "builtin_web_social_2048".to_owned(),
            name: "Web / Social (2048px JPEG sRGB)".to_owned(),
            built_in: true,
            settings: ExportSettings {
                format: ExportFormat::Jpeg,
                jpeg_quality: 88,
                color_space: OutputColorSpace::Srgb,
                resize: ResizeMode::LongEdge(2048),
                sharpening: OutputSharpening::Screen,
                metadata_policy: MetadataPolicy::StripGps,
                embed_icc: true,
                ..ExportSettings::default()
            },
        },
        ExportPreset {
            id: "builtin_client_proof_2560".to_owned(),
            name: "Client Proof (2560px P3 + Watermark)".to_owned(),
            built_in: true,
            settings: ExportSettings {
                format: ExportFormat::Jpeg,
                jpeg_quality: 92,
                color_space: OutputColorSpace::DisplayP3,
                resize: ResizeMode::LongEdge(2560),
                sharpening: OutputSharpening::Screen,
                metadata_policy: MetadataPolicy::StripGps,
                embed_icc: true,
                watermark: WatermarkSettings {
                    mode: WatermarkMode::Text,
                    text: "© Proof".to_owned(),
                    position: WatermarkPosition::BottomRight,
                    ..WatermarkSettings::default()
                },
                ..ExportSettings::default()
            },
        },
        ExportPreset {
            id: "builtin_print_archival_tiff16".to_owned(),
            name: "Print Archival (16-bit TIFF Adobe RGB)".to_owned(),
            built_in: true,
            settings: ExportSettings {
                format: ExportFormat::Tiff16,
                color_space: OutputColorSpace::AdobeRgb,
                resize: ResizeMode::Original,
                sharpening: OutputSharpening::MattePaper,
                metadata_policy: MetadataPolicy::KeepAll,
                embed_icc: true,
                ..ExportSettings::default()
            },
        },
        ExportPreset {
            id: "builtin_full_res_png_p3".to_owned(),
            name: "Full-Res Lossless PNG (Display P3)".to_owned(),
            built_in: true,
            settings: ExportSettings {
                format: ExportFormat::Png,
                color_space: OutputColorSpace::DisplayP3,
                resize: ResizeMode::Original,
                sharpening: OutputSharpening::None,
                metadata_policy: MetadataPolicy::KeepAll,
                embed_icc: true,
                ..ExportSettings::default()
            },
        },
    ]
}

fn slugify_ascii(input: &str) -> String {
    let mut slug = String::with_capacity(input.len().min(96));
    let mut prev_sep = false;

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if ch == '-' || ch == '_' {
            if !slug.is_empty() && !prev_sep {
                slug.push(ch);
                prev_sep = true;
            }
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 96 {
            break;
        }
    }

    let trimmed = slug.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() {
        "export_preset".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn export_preset_filename(id: &str, name: &str) -> String {
    let key = if !id.trim().is_empty() { id } else { name };
    format!("{}{EXPORT_PRESET_EXT}", slugify_ascii(key))
}

fn is_export_preset_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    !lower.starts_with('.') && lower.ends_with(EXPORT_PRESET_EXT)
}

/// Saves a user export preset as pretty-printed `*.exportpreset.json` inside `dir`
/// using an atomic temp-file write + rename.
pub fn save_export_preset(dir: &Path, preset: &ExportPreset) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;

    let mut to_save = preset.clone();
    to_save.built_in = false;

    let json = serde_json::to_string_pretty(&to_save)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let filename = export_preset_filename(&to_save.id, &to_save.name);
    let final_path = dir.join(&filename);
    crate::write_file_atomic_io(&final_path, json.as_bytes())?;

    Ok(final_path)
}

/// Loads all user export presets (`*.exportpreset.json`) from `dir`, sorted by name,
/// with `built_in` forced to `false`. Unreadable or malformed files are ignored gracefully.
pub fn load_export_presets(dir: &Path) -> Vec<ExportPreset> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };

    let mut presets = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || !is_export_preset_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut preset) = serde_json::from_str::<ExportPreset>(&raw) else {
            continue;
        };
        preset.built_in = false;
        presets.push(preset);
    }

    presets.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.id.cmp(&b.id))
    });

    presets
}

/// Deletes any user export preset file in `dir` whose `id` matches `id`.
///
/// Returns `Ok(true)` if at least one file was removed, or `Ok(false)` if none matched.
pub fn delete_export_preset(dir: &Path, id: &str) -> io::Result<bool> {
    if !dir.exists() {
        return Ok(false);
    }

    let mut deleted = false;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() || !is_export_preset_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(preset) = serde_json::from_str::<ExportPreset>(&raw) else {
            continue;
        };
        if preset.id == id {
            fs::remove_file(&path)?;
            deleted = true;
        }
    }

    Ok(deleted)
}

/// Returns [`builtin_export_presets`] followed by all user presets loaded from `dir`.
pub fn all_export_presets(dir: &Path) -> Vec<ExportPreset> {
    let mut presets = builtin_export_presets();
    presets.extend(load_export_presets(dir));
    presets
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static PRESET_TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_presets_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rawr_export_presets_test_{label}_{}_{}",
            std::process::id(),
            PRESET_TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn builtin_presets_match_expected_photography_profiles() {
        let presets = builtin_export_presets();
        assert_eq!(presets.len(), 4);
        assert!(presets.iter().all(|p| p.built_in));

        assert_eq!(presets[0].name, "Web / Social (2048px JPEG sRGB)");
        assert_eq!(presets[0].settings.format, ExportFormat::Jpeg);
        assert_eq!(presets[0].settings.jpeg_quality, 88);
        assert_eq!(presets[0].settings.color_space, OutputColorSpace::Srgb);
        assert_eq!(presets[0].settings.resize, ResizeMode::LongEdge(2048));
        assert_eq!(presets[0].settings.sharpening, OutputSharpening::Screen);
        assert_eq!(
            presets[0].settings.metadata_policy,
            MetadataPolicy::StripGps
        );
        assert!(presets[0].settings.embed_icc);

        assert_eq!(presets[1].name, "Client Proof (2560px P3 + Watermark)");
        assert_eq!(presets[1].settings.format, ExportFormat::Jpeg);
        assert_eq!(presets[1].settings.jpeg_quality, 92);
        assert_eq!(presets[1].settings.color_space, OutputColorSpace::DisplayP3);
        assert_eq!(presets[1].settings.resize, ResizeMode::LongEdge(2560));
        assert_eq!(presets[1].settings.sharpening, OutputSharpening::Screen);
        assert_eq!(
            presets[1].settings.metadata_policy,
            MetadataPolicy::StripGps
        );
        assert_eq!(presets[1].settings.watermark.mode, WatermarkMode::Text);
        assert_eq!(presets[1].settings.watermark.text, "© Proof");
        assert_eq!(
            presets[1].settings.watermark.position,
            WatermarkPosition::BottomRight
        );

        assert_eq!(presets[2].name, "Print Archival (16-bit TIFF Adobe RGB)");
        assert_eq!(presets[2].settings.format, ExportFormat::Tiff16);
        assert_eq!(presets[2].settings.color_space, OutputColorSpace::AdobeRgb);
        assert_eq!(presets[2].settings.resize, ResizeMode::Original);
        assert_eq!(presets[2].settings.sharpening, OutputSharpening::MattePaper);
        assert_eq!(presets[2].settings.metadata_policy, MetadataPolicy::KeepAll);
        assert!(presets[2].settings.embed_icc);

        assert_eq!(presets[3].name, "Full-Res Lossless PNG (Display P3)");
        assert_eq!(presets[3].settings.format, ExportFormat::Png);
        assert_eq!(presets[3].settings.color_space, OutputColorSpace::DisplayP3);
        assert_eq!(presets[3].settings.resize, ResizeMode::Original);
        assert_eq!(presets[3].settings.sharpening, OutputSharpening::None);
        assert_eq!(presets[3].settings.metadata_policy, MetadataPolicy::KeepAll);
        assert!(presets[3].settings.embed_icc);
    }

    #[test]
    fn save_load_overwrite_delete_and_all_presets_roundtrip() {
        let dir = temp_presets_dir("roundtrip");

        let zeta = ExportPreset {
            id: "user_zeta".to_owned(),
            name: "Zeta WebP".to_owned(),
            built_in: true, // Should be forced to false on save/load.
            settings: ExportSettings {
                format: ExportFormat::WebP,
                color_space: OutputColorSpace::Rec2020,
                resize: ResizeMode::LongEdge(1600),
                metadata_policy: MetadataPolicy::StripAll,
                embed_icc: true,
                ..ExportSettings::default()
            },
        };
        let alpha = ExportPreset {
            id: "user_alpha".to_owned(),
            name: "Alpha Gallery".to_owned(),
            built_in: false,
            settings: ExportSettings {
                format: ExportFormat::Jpeg,
                jpeg_quality: 95,
                color_space: OutputColorSpace::DisplayP3,
                ..ExportSettings::default()
            },
        };

        let zeta_path = save_export_preset(&dir, &zeta).unwrap();
        assert!(
            zeta_path
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .ends_with(".exportpreset.json")
        );
        save_export_preset(&dir, &alpha).unwrap();

        // Write a corrupted file and an unrelated file to confirm graceful skipping.
        fs::write(dir.join("broken.exportpreset.json"), "{ not valid json").unwrap();
        fs::write(dir.join("ignore.json"), "{}").unwrap();

        let loaded = load_export_presets(&dir);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].name, "Alpha Gallery");
        assert_eq!(loaded[1].name, "Zeta WebP");
        assert!(!loaded[0].built_in);
        assert!(!loaded[1].built_in);
        assert_eq!(loaded[1].settings, zeta.settings);

        // Overwrite an existing preset cleanly (exercises Windows atomic overwrite path).
        let mut updated_zeta = zeta.clone();
        updated_zeta.settings.resize = ResizeMode::LongEdge(3000);
        save_export_preset(&dir, &updated_zeta).unwrap();
        let reloaded = load_export_presets(&dir);
        assert_eq!(reloaded[1].settings.resize, ResizeMode::LongEdge(3000));

        // all_export_presets returns built-ins followed by user presets.
        let all = all_export_presets(&dir);
        assert_eq!(all.len(), 6);
        assert!(all[..4].iter().all(|p| p.built_in));
        assert!(all[4..].iter().all(|p| !p.built_in));
        assert_eq!(all[4].id, "user_alpha");
        assert_eq!(all[5].id, "user_zeta");

        // Delete existing preset, then verify second delete returns Ok(false).
        assert!(delete_export_preset(&dir, "user_alpha").unwrap());
        assert!(!delete_export_preset(&dir, "user_alpha").unwrap());
        let after_delete = load_export_presets(&dir);
        assert_eq!(after_delete.len(), 1);
        assert_eq!(after_delete[0].id, "user_zeta");

        let _ = fs::remove_dir_all(&dir);
    }
}
