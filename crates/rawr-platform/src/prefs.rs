//! Persistent cross-platform user preferences stored as JSON in the OS config directory.

use crate::fs::{Durability, atomic_write_bytes, backup_corrupt_file};
use crate::{DisplayBitDepth, GpuBackendPreference, PlatformError};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;
use tracing::error;

const PREFERENCES_FILENAME: &str = "preferences.json";

/// Structured error returned by [`AppPreferences::load_checked`].
#[derive(Debug, Error)]
pub enum PrefsLoadError {
    #[error("preferences file does not exist")]
    Missing,
    #[error("failed to read preferences file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("malformed preferences JSON in {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}

/// User-configurable application state and settings persisted across sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppPreferences {
    /// BCP 47 interface language override. None follows the OS language list.
    pub language: Option<String>,
    /// Public GitHub release checks. No catalog data is sent.
    pub check_for_updates: bool,
    pub last_update_check: u64,
    pub skipped_update: Option<String>,
    /// Version-tolerant UI state owned by rawr-app.
    pub studio: Option<serde_json::Value>,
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
            check_for_updates: true,
            last_update_check: 0,
            skipped_update: None,
            studio: None,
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

    /// Loads preferences from `config_dir/preferences.json`, distinguishing a missing file
    /// from an unreadable or malformed preferences document.
    pub fn load_checked(config_dir: &Path) -> Result<Self, PrefsLoadError> {
        let path = config_dir.join(PREFERENCES_FILENAME);
        let contents = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(PrefsLoadError::Missing);
            }
            Err(source) => return Err(PrefsLoadError::Io { path, source }),
        };
        serde_json::from_str(&contents).map_err(|source| PrefsLoadError::Parse { path, source })
    }

    /// Loads preferences from `config_dir/preferences.json`.
    ///
    /// Returns [`Self::default`] when the file is missing, unreadable, or malformed,
    /// logging an error on corrupt/unreadable files while leaving the file on disk untouched.
    pub fn load(config_dir: &Path) -> Self {
        match Self::load_checked(config_dir) {
            Ok(prefs) => prefs,
            Err(PrefsLoadError::Missing) => Self::default(),
            Err(err) => {
                error!("{err}");
                Self::default()
            }
        }
    }

    /// Saves preferences as pretty-printed JSON to `config_dir/preferences.json`.
    ///
    /// Fails closed (refusing automatic overwrite) if an existing `preferences.json` is
    /// unreadable or malformed. Call [`Self::save_with_corrupt_backup`] when performing an
    /// explicit user-approved recovery overwrite.
    pub fn save(&self, config_dir: &Path) -> Result<PathBuf, PlatformError> {
        let target_path = config_dir.join(PREFERENCES_FILENAME);
        match Self::load_checked(config_dir) {
            Ok(_) | Err(PrefsLoadError::Missing) => {}
            Err(err) => {
                return Err(PlatformError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "refusing to overwrite damaged preferences {} automatically ({err})",
                        target_path.display()
                    ),
                )));
            }
        }

        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        atomic_write_bytes(&target_path, json.as_bytes(), Durability::Durable)?;
        Ok(target_path)
    }

    /// Saves preferences after durably backing up any existing unreadable/malformed
    /// `preferences.json` to a timestamped `.corrupt.<ts>.bak` sibling.
    ///
    /// Fails closed if creating the backup fails — never overwrites damaged user bytes
    /// without a verified backup.
    pub fn save_with_corrupt_backup(&self, config_dir: &Path) -> Result<PathBuf, PlatformError> {
        let target_path = config_dir.join(PREFERENCES_FILENAME);
        if matches!(
            Self::load_checked(config_dir),
            Err(PrefsLoadError::Parse { .. } | PrefsLoadError::Io { .. })
        ) && let Some(bak) = backup_corrupt_file(&target_path)?
        {
            error!(
                original = %target_path.display(),
                backup = %bak.display(),
                "Backed up damaged preferences.json before saving updated preferences"
            );
        }

        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        atomic_write_bytes(&target_path, json.as_bytes(), Durability::Durable)?;
        Ok(target_path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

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
            studio: Some(serde_json::json!({"compact":true})),
            language: Some("zh-Hant".to_owned()),
            check_for_updates: false,
            last_update_check: 144,
            skipped_update: Some("0.3.0".into()),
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
    fn load_returns_default_when_missing_or_corrupt_and_preserves_corrupt_bytes_on_save() {
        let dir = temp_test_dir("fallback");

        // Missing directory & file.
        assert!(AppPreferences::is_first_launch(&dir));
        assert!(matches!(
            AppPreferences::load_checked(&dir),
            Err(PrefsLoadError::Missing)
        ));
        assert_eq!(AppPreferences::load(&dir), AppPreferences::default());

        // Malformed JSON: load_checked returns Parse, original bytes stay untouched,
        // and subsequent save preserves exact corrupt bytes in a `.corrupt.*.bak` sibling.
        std::fs::create_dir_all(&dir).unwrap();
        let corrupt_bytes = b"{ not valid json !!!";
        std::fs::write(dir.join("preferences.json"), corrupt_bytes).unwrap();
        assert!(!AppPreferences::is_first_launch(&dir));
        assert!(matches!(
            AppPreferences::load_checked(&dir),
            Err(PrefsLoadError::Parse { .. })
        ));
        assert_eq!(AppPreferences::load(&dir), AppPreferences::default());
        assert_eq!(
            std::fs::read(dir.join("preferences.json")).unwrap(),
            corrupt_bytes
        );

        let updated = AppPreferences {
            solo_mode: true,
            ..Default::default()
        };
        assert!(
            updated.save(&dir).is_err(),
            "automatic save must refuse to overwrite corrupt preferences"
        );
        assert_eq!(
            std::fs::read(dir.join("preferences.json")).unwrap(),
            corrupt_bytes
        );

        updated
            .save_with_corrupt_backup(&dir)
            .expect("explicit recovery save over corrupt should succeed");
        let backups: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains(".corrupt.") && n.ends_with(".bak"))
            })
            .collect();
        assert_eq!(backups.len(), 1, "expected one corrupt backup file");
        assert_eq!(std::fs::read(&backups[0]).unwrap(), corrupt_bytes);

        // Invalid UTF-8 bytes are also preserved by save_with_corrupt_backup (not silently clobbered).
        let bad_utf8 = b"\xFF\xFE\x00not-utf8";
        std::fs::write(dir.join("preferences.json"), bad_utf8).unwrap();
        assert!(matches!(
            AppPreferences::load_checked(&dir),
            Err(PrefsLoadError::Io { .. })
        ));
        assert!(updated.save(&dir).is_err());
        updated
            .save_with_corrupt_backup(&dir)
            .expect("recovery save over invalid UTF-8 should back up raw bytes");
        let backups_after: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains(".corrupt.") && n.ends_with(".bak"))
            })
            .collect();
        assert_eq!(backups_after.len(), 2);
        assert!(
            backups_after
                .iter()
                .any(|p| std::fs::read(p).ok().as_deref() == Some(bad_utf8.as_slice()))
        );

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
