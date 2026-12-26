//! Non-destructive curation metadata, snapshots, virtual copies, and sidecar documents.

use crate::recipe::EditRecipe;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const SIDECAR_SCHEMA_VERSION: u32 = 1;

static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomically writes `bytes` to `path` via a unique sibling temporary file,
/// `sync_all()`, and safe rename with `.bak` fallback so an existing target is
/// never deleted before a replacement is safely staged.
pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let pid = std::process::id();
    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".{pid}.{seq}.tmp"));
    let tmp_path = PathBuf::from(tmp_os);

    let write_res = (|| -> io::Result<()> {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    match fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            if !path.exists() {
                let _ = fs::remove_file(&tmp_path);
                return Err(first_err);
            }

            let mut bak_os = path.as_os_str().to_os_string();
            bak_os.push(format!(".{pid}.{seq}.bak"));
            let bak_path = PathBuf::from(bak_os);

            if let Err(bak_err) = fs::rename(path, &bak_path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(bak_err);
            }

            match fs::rename(&tmp_path, path) {
                Ok(()) => {
                    let _ = fs::remove_file(&bak_path);
                    Ok(())
                }
                Err(retry_err) => {
                    let _ = fs::rename(&bak_path, path);
                    let _ = fs::remove_file(&tmp_path);
                    Err(retry_err)
                }
            }
        }
    }
}

/// Culling pick/reject triage flag (industry-standard XMP / Photo Mechanic convention).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PickFlag {
    #[default]
    Unflagged,
    Picked,
    Rejected,
}

impl PickFlag {
    /// Standard XMP `xmpDM:pick` convention: `1` = Picked, `0` = Unflagged, `-1` = Rejected.
    pub fn to_xmp_pick(self) -> i32 {
        match self {
            Self::Picked => 1,
            Self::Unflagged => 0,
            Self::Rejected => -1,
        }
    }

    pub fn from_xmp_pick(val: i32) -> Self {
        match val {
            v if v > 0 => Self::Picked,
            v if v < 0 => Self::Rejected,
            _ => Self::Unflagged,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Unflagged => "Unflagged",
            Self::Picked => "Picked",
            Self::Rejected => "Rejected",
        }
    }
}

/// Standard color label compatible with XMP `xmp:Label`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ColorLabel {
    #[default]
    None,
    Red,
    Yellow,
    Green,
    Blue,
    Purple,
}

impl ColorLabel {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Red,
        Self::Yellow,
        Self::Green,
        Self::Blue,
        Self::Purple,
    ];

    pub fn to_xmp_str(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Red => Some("Red"),
            Self::Yellow => Some("Yellow"),
            Self::Green => Some("Green"),
            Self::Blue => Some("Blue"),
            Self::Purple => Some("Purple"),
        }
    }

    pub fn from_xmp_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "red" => Self::Red,
            "yellow" => Self::Yellow,
            "green" => Self::Green,
            "blue" => Self::Blue,
            "purple" | "magenta" => Self::Purple,
            _ => Self::None,
        }
    }

    pub fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Red => 1,
            Self::Yellow => 2,
            Self::Green => 3,
            Self::Blue => 4,
            Self::Purple => 5,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Red,
            2 => Self::Yellow,
            3 => Self::Green,
            4 => Self::Blue,
            5 => Self::Purple,
            _ => Self::None,
        }
    }

    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::None => [100, 100, 110],
            Self::Red => [239, 68, 68],
            Self::Yellow => [234, 179, 8],
            Self::Green => [34, 197, 94],
            Self::Blue => [59, 130, 246],
            Self::Purple => [168, 85, 247],
        }
    }
}

/// Interoperable photo curation metadata (synced to standard `.xmp` sidecars).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PhotoCuration {
    /// Star rating `0..=5`.
    pub rating: u8,
    pub flag: PickFlag,
    pub color_label: ColorLabel,
    pub keywords: Vec<String>,
    pub title: Option<String>,
    pub caption: Option<String>,
    /// Optional creator / photographer attribution (IPTC / XMP `dc:creator`).
    #[serde(default)]
    pub creator: Option<String>,
    /// Optional copyright notice (IPTC / XMP `dc:rights`).
    #[serde(default)]
    pub copyright: Option<String>,
    /// Quick Collection membership flag (toggled with `B` in Library / Develop).
    #[serde(default)]
    pub in_quick_collection: bool,
    /// Optional GPS latitude in signed decimal degrees (`-90..=90`).
    #[serde(default)]
    pub gps_lat: Option<f64>,
    /// Optional GPS longitude in signed decimal degrees (`-180..=180`).
    #[serde(default)]
    pub gps_lon: Option<f64>,
    /// Optional non-destructive video trim in-point in seconds.
    #[serde(default)]
    pub video_trim_in_sec: Option<f32>,
    /// Optional non-destructive video trim out-point in seconds.
    #[serde(default)]
    pub video_trim_out_sec: Option<f32>,
}

/// Reusable IPTC/XMP metadata template applied during import or in Library/Develop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MetadataPreset {
    pub id: String,
    pub name: String,
    pub creator: String,
    pub copyright: String,
    pub caption_prefix: String,
    pub keywords: Vec<String>,
}

impl MetadataPreset {
    /// Merges non-empty creator, copyright, caption prefix, and case-insensitively
    /// deduplicated keywords into `curation`.
    pub fn apply_to(&self, curation: &mut PhotoCuration) {
        let creator = self.creator.trim();
        if !creator.is_empty() {
            curation.creator = Some(creator.to_owned());
        }

        let copyright = self.copyright.trim();
        if !copyright.is_empty() {
            curation.copyright = Some(copyright.to_owned());
        }

        let prefix = self.caption_prefix.trim();
        if !prefix.is_empty() {
            match curation.caption.as_deref().map(str::trim) {
                None | Some("") => {
                    curation.caption = Some(prefix.to_owned());
                }
                Some(existing) => {
                    let already_prefixed = existing
                        .get(..prefix.len())
                        .is_some_and(|head| head.eq_ignore_ascii_case(prefix));
                    if !already_prefixed {
                        curation.caption = Some(format!("{prefix} {existing}"));
                    }
                }
            }
        }

        for kw in &self.keywords {
            let trimmed = kw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !curation
                .keywords
                .iter()
                .any(|existing| existing.trim().eq_ignore_ascii_case(trimmed))
            {
                curation.keywords.push(trimmed.to_owned());
            }
        }
    }
}

/// Curated out-of-the-box metadata presets for common photography licensing workflows.
pub fn builtin_metadata_presets() -> Vec<MetadataPreset> {
    vec![
        MetadataPreset {
            id: "builtin_all_rights_reserved".to_owned(),
            name: "All Rights Reserved".to_owned(),
            creator: String::new(),
            copyright: "© All Rights Reserved".to_owned(),
            caption_prefix: String::new(),
            keywords: vec!["copyrighted".to_owned()],
        },
        MetadataPreset {
            id: "builtin_editorial_press".to_owned(),
            name: "Editorial / Press".to_owned(),
            creator: String::new(),
            copyright: "© Editorial Use Only".to_owned(),
            caption_prefix: "[Editorial]".to_owned(),
            keywords: vec!["editorial".to_owned(), "press".to_owned()],
        },
        MetadataPreset {
            id: "builtin_client_proof".to_owned(),
            name: "Client Proof (Copyrighted)".to_owned(),
            creator: String::new(),
            copyright: "© Proof — Do Not Distribute Without License".to_owned(),
            caption_prefix: "[Client Proof]".to_owned(),
            keywords: vec!["client".to_owned(), "proof".to_owned()],
        },
        MetadataPreset {
            id: "builtin_creative_commons_cc_by".to_owned(),
            name: "Creative Commons CC BY".to_owned(),
            creator: String::new(),
            copyright: "Licensed under Creative Commons CC BY 4.0".to_owned(),
            caption_prefix: String::new(),
            keywords: vec!["cc-by".to_owned(), "creative commons".to_owned()],
        },
    ]
}

fn slugify_metadata_preset_id(input: &str) -> String {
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
        "metadata_preset".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn is_metadata_preset_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    !lower.starts_with('.') && (lower.ends_with(".rawrmeta.json") || lower.ends_with(".json"))
}

/// Loads all user metadata presets (`*.rawrmeta.json` / `*.json`) from `dir`, sorted by name.
/// Missing directories and unreadable/malformed files are ignored gracefully.
pub fn load_user_metadata_presets(dir: &Path) -> Vec<MetadataPreset> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };

    let mut presets = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || !is_metadata_preset_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(preset) = serde_json::from_str::<MetadataPreset>(&raw) else {
            continue;
        };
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

/// Saves a user metadata preset as pretty-printed JSON inside `dir` using atomic temp-file write + rename.
pub fn save_user_metadata_preset(dir: &Path, preset: &MetadataPreset) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;

    let json = serde_json::to_string_pretty(preset)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let id_or_name = if preset.id.trim().is_empty() {
        preset.name.as_str()
    } else {
        preset.id.as_str()
    };
    let filename = format!("{}.rawrmeta.json", slugify_metadata_preset_id(id_or_name));
    let final_path = dir.join(&filename);
    atomic_write_bytes(&final_path, json.as_bytes())?;

    Ok(final_path)
}

/// Named immutable checkpoint of an [`EditRecipe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub id: String,
    pub name: String,
    pub created_unix: u64,
    pub recipe: EditRecipe,
}

/// Alternative non-destructive edit variant sharing the same RAW file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualCopy {
    pub id: String,
    pub name: String,
    pub recipe: EditRecipe,
    #[serde(default)]
    pub snapshots: Vec<Snapshot>,
}

/// Persistent non-destructive record of cached AI enhancement outputs (Denoise, Remove, Super Resolution).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AiEnhanceRecord {
    /// Filename inside the app's AI cache dir (or sidecar-relative) storing the denoised linear buffer.
    pub denoise_cache_file: Option<String>,
    /// Model display name / ID used for cached denoise.
    pub denoise_model: Option<String>,
    /// Strength (`0.0..=1.0`) used when generating the cached denoise buffer.
    pub denoise_strength: f32,
    /// Non-destructive toggle to enable/disable the cached AI Denoise layer without deleting it.
    pub denoise_enabled: bool,
    /// Cached AI Object Removal (inpainting) linear buffer filename.
    pub remove_cache_file: Option<String>,
    pub remove_enabled: bool,
    /// Cached AI Super Resolution 2x linear buffer filename.
    pub super_res_cache_file: Option<String>,
    pub super_res_enabled: bool,
}

/// Complete `.rawr.json` sidecar document stored next to a RAW file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SidecarDocument {
    pub schema_version: u32,
    pub curation: PhotoCuration,
    pub master: EditRecipe,
    pub snapshots: Vec<Snapshot>,
    pub virtual_copies: Vec<VirtualCopy>,
    pub active_copy_id: Option<String>,
    #[serde(default)]
    pub ai_enhance: AiEnhanceRecord,
}

impl Default for SidecarDocument {
    fn default() -> Self {
        Self {
            schema_version: SIDECAR_SCHEMA_VERSION,
            curation: PhotoCuration::default(),
            master: EditRecipe::default(),
            snapshots: Vec::new(),
            virtual_copies: Vec::new(),
            active_copy_id: None,
            ai_enhance: AiEnhanceRecord::default(),
        }
    }
}

impl SidecarDocument {
    pub fn active_recipe(&self) -> &EditRecipe {
        if let Some(id) = &self.active_copy_id
            && let Some(vc) = self.virtual_copies.iter().find(|v| &v.id == id)
        {
            return &vc.recipe;
        }
        &self.master
    }

    pub fn active_recipe_mut(&mut self) -> &mut EditRecipe {
        if let Some(id) = &self.active_copy_id
            && let Some(vc) = self.virtual_copies.iter_mut().find(|v| &v.id == id)
        {
            return &mut vc.recipe;
        }
        &mut self.master
    }

    pub fn create_virtual_copy(&mut self, name: impl Into<String>) -> String {
        let idx = self.virtual_copies.len() + 1;
        let id = format!("vc_{idx}");
        let base_recipe = self.active_recipe().clone();
        self.virtual_copies.push(VirtualCopy {
            id: id.clone(),
            name: name.into(),
            recipe: base_recipe,
            snapshots: Vec::new(),
        });
        self.active_copy_id = Some(id.clone());
        id
    }

    pub fn add_snapshot(&mut self, name: impl Into<String>, created_unix: u64) {
        let recipe = self.active_recipe().clone();
        let snap = Snapshot {
            id: format!("snap_{}_{}", created_unix, self.snapshots.len() + 1),
            name: name.into(),
            created_unix,
            recipe,
        };
        if let Some(id) = &self.active_copy_id
            && let Some(vc) = self.virtual_copies.iter_mut().find(|v| &v.id == id)
        {
            vc.snapshots.push(snap);
            return;
        }
        self.snapshots.push(snap);
    }

    pub fn active_snapshots(&self) -> &[Snapshot] {
        if let Some(id) = &self.active_copy_id
            && let Some(vc) = self.virtual_copies.iter().find(|v| &v.id == id)
        {
            return &vc.snapshots;
        }
        &self.snapshots
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(input: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(input)
    }
}

const fn default_true() -> bool {
    true
}

/// Selective parameter groups for Copy / Paste / Batch Sync Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CopySyncMask {
    pub profile: bool,
    pub white_balance: bool,
    pub light: bool,
    pub presence: bool,
    pub tone_curve: bool,
    pub hsl: bool,
    #[serde(default = "default_true")]
    pub point_color: bool,
    pub color_grading: bool,
    pub bw: bool,
    pub detail: bool,
    pub optics: bool,
    pub geometry: bool,
    pub effects: bool,
    #[serde(default)]
    pub lens_blur: bool,
    pub calibration: bool,
    pub masks: bool,
}

impl CopySyncMask {
    /// Returns a mask with every parameter group enabled (including geometry & masks).
    pub const fn all_enabled() -> Self {
        Self {
            profile: true,
            white_balance: true,
            light: true,
            presence: true,
            tone_curve: true,
            hsl: true,
            point_color: true,
            color_grading: true,
            bw: true,
            detail: true,
            optics: true,
            geometry: true,
            effects: true,
            lens_blur: true,
            calibration: true,
            masks: true,
        }
    }

    /// Returns a mask with every parameter group disabled.
    pub const fn all_disabled() -> Self {
        Self {
            profile: false,
            white_balance: false,
            light: false,
            presence: false,
            tone_curve: false,
            hsl: false,
            point_color: false,
            color_grading: false,
            bw: false,
            detail: false,
            optics: false,
            geometry: false,
            effects: false,
            lens_blur: false,
            calibration: false,
            masks: false,
        }
    }
}

impl Default for CopySyncMask {
    fn default() -> Self {
        Self {
            profile: true,
            white_balance: true,
            light: true,
            presence: true,
            tone_curve: true,
            hsl: true,
            point_color: true,
            color_grading: true,
            bw: true,
            detail: true,
            optics: true,
            // Geometry, lens blur & local masks default off during batch copy (studio ergonomics)
            geometry: false,
            effects: true,
            lens_blur: false,
            calibration: true,
            masks: false,
        }
    }
}
