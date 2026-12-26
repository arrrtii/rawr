//! Persistent cross-platform user preferences stored as JSON in the OS config directory.

use crate::{DisplayBitDepth, GpuBackendPreference, PlatformError};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const PREFERENCES_FILENAME: &str = "preferences.json";
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// User-configurable application state and settings persisted across sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppPreferences {
    /// BCP 47 interface language override. None follows the OS language list.
    pub language: Option<String>,
    pub last_folder: Option<PathBuf>,
    pub include_subfolders: bool,
    pub thumb_size: f32,
    pub show_metadata_panel: bool,
    pub solo_mode: bool,
    pub auto_advance: bool,
    pub show_left_panel: bool,
    pub show_right_panel: bool,
    pub show_filmstrip: bool,
    /// Optional AI inference tier override (`"standard"` or `"nvidia_cuda"`).
    pub preferred_ai_tier: Option<String>,
    /// Optional preferred AI Denoise model ID (`"auto"`, `"rawforge_treenet_heavy"`, etc.).
    pub preferred_denoise_model: Option<String>,
    pub default_export_preset_id: Option<String>,
    pub lensfun_dir: Option<PathBuf>,
    pub gpu_backend: GpuBackendPreference,
    pub display_bit_depth: DisplayBitDepth,
}

impl Default for AppPreferences {
    fn default() -> Self {
        Self {
            language: None,
            last_folder: None,
            include_subfolders: false,
            thumb_size: 192.0,
            show_metadata_panel: false,
            solo_mode: false,
            auto_advance: false,
            show_left_panel: true,
            show_right_panel: true,
            show_filmstrip: true,
            preferred_ai_tier: None,
            preferred_denoise_model: None,
            default_export_preset_id: None,
            lensfun_dir: None,
            gpu_backend: GpuBackendPreference::Auto,
            display_bit_depth: DisplayBitDepth::Sdr8Bit,
        }
    }
}

impl AppPreferences {
    /// Only a missing preferences file indicates a new installation. Existing
    /// users may have an older, unreadable or damaged file.
    pub fn is_first_launch(config_dir: &Path) -> bool {
        matches!(
            config_dir.join(PREFERENCES_FILENAME).try_exists(),
            Ok(false)
        )
    }

    /// Loads preferences from `config_dir/preferences.json`.
    ///
    /// Gracefully returns [`Self::default`] when the file is missing, unreadable,
    /// or contains malformed JSON.
    pub fn load(config_dir: &Path) -> Self {
        let path = config_dir.join(PREFERENCES_FILENAME);
        let Ok(contents) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&contents).unwrap_or_default()
    }

    /// Saves preferences as pretty-printed JSON to `config_dir/preferences.json`.
    ///
    /// Creates `config_dir` if it does not exist and writes atomically via a
    /// temporary file + rename (with a Windows-safe replace fallback).
    pub fn save(&self, config_dir: &Path) -> Result<PathBuf, PlatformError> {
        std::fs::create_dir_all(config_dir)?;

        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        let target_path = config_dir.join(PREFERENCES_FILENAME);
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = config_dir.join(format!(
            "{PREFERENCES_FILENAME}.tmp.{}.{seq}",
            std::process::id()
        ));

        std::fs::write(&tmp_path, json.as_bytes())?;

        if std::fs::rename(&tmp_path, &target_path).is_ok() {
            return Ok(target_path);
        }

        // Windows does not allow std::fs::rename to overwrite an existing destination file.
        // Swap safely via a temporary backup, falling back to direct overwrite if locked.
        let bak_path = config_dir.join(format!(
            "{PREFERENCES_FILENAME}.bak.{}.{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&bak_path);

        let moved_existing =
            target_path.exists() && std::fs::rename(&target_path, &bak_path).is_ok();
        if std::fs::rename(&tmp_path, &target_path).is_ok() {
            if moved_existing {
                let _ = std::fs::remove_file(&bak_path);
            }
            return Ok(target_path);
        }

        // Restore backup if we moved the original out of the way, then fall back to direct write.
        if moved_existing {
            let _ = std::fs::rename(&bak_path, &target_path);
        }
        let write_result = std::fs::write(&target_path, json.as_bytes());
        let _ = std::fs::remove_file(&tmp_path);
        write_result?;
        Ok(target_path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_test_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rawr_prefs_{label}_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn save_and_load_roundtrip_and_overwrite() {
        let dir = temp_test_dir("roundtrip");

        let prefs = AppPreferences {
            language: Some("zh-Hant".to_owned()),
            last_folder: Some(PathBuf::from("/photos/2026/iceland")),
            include_subfolders: true,
            thumb_size: 256.0,
            show_metadata_panel: true,
            solo_mode: true,
            auto_advance: true,
            show_left_panel: false,
            show_right_panel: true,
            show_filmstrip: false,
            preferred_ai_tier: Some("nvidia_cuda".to_owned()),
            preferred_denoise_model: Some("raw_forge_tree_net_heavy".to_owned()),
            default_export_preset_id: Some("web_srgb_2048".to_owned()),
            lensfun_dir: Some(PathBuf::from("/custom/lensfun")),
            gpu_backend: GpuBackendPreference::Vulkan,
            display_bit_depth: DisplayBitDepth::WideGamut10Bit,
        };

        let saved_path = prefs.save(&dir).expect("initial save should succeed");
        assert_eq!(saved_path, dir.join("preferences.json"));
        assert!(saved_path.is_file());

        let loaded = AppPreferences::load(&dir);
        assert_eq!(loaded, prefs);

        // Overwrite an existing preferences.json to exercise Windows-safe atomic replacement.
        let mut updated = prefs;
        updated.thumb_size = 144.0;
        updated.preferred_ai_tier = Some("standard".to_owned());
        updated.display_bit_depth = DisplayBitDepth::HdrScRgb;
        updated.save(&dir).expect("overwrite save should succeed");

        let reloaded = AppPreferences::load(&dir);
        assert_eq!(reloaded, updated);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_returns_default_when_missing_or_corrupt() {
        let dir = temp_test_dir("fallback");

        // Missing directory & file.
        assert!(AppPreferences::is_first_launch(&dir));
        assert_eq!(AppPreferences::load(&dir), AppPreferences::default());

        // Malformed JSON.
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("preferences.json"), b"{ not valid json !!!").unwrap();
        assert!(!AppPreferences::is_first_launch(&dir));
        assert_eq!(AppPreferences::load(&dir), AppPreferences::default());

        // Partial JSON fills remaining fields from Default via #[serde(default)].
        std::fs::write(
            dir.join("preferences.json"),
            r#"{ "solo_mode": true, "thumb_size": 320.0 }"#,
        )
        .unwrap();
        let partial = AppPreferences::load(&dir);
        assert_eq!(partial.language, None);
        assert!(!AppPreferences::is_first_launch(&dir));
        assert!(partial.solo_mode);
        assert_eq!(partial.thumb_size, 320.0);
        assert!(partial.show_left_panel);
        assert!(partial.show_right_panel);
        assert!(partial.show_filmstrip);
        assert_eq!(partial.gpu_backend, GpuBackendPreference::Auto);
        assert_eq!(partial.display_bit_depth, DisplayBitDepth::Sdr8Bit);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
