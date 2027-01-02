//! Core catalog domain types, query filters, scopes, facets, and database error definitions.

use rawr_core::{ColorLabel, PickFlag};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use thiserror::Error;

/// Cached EXIF + stat fields loaded from SQLite before a folder rescan so unchanged
/// files skip expensive RAW header parsing while still refreshing sidecars.
#[derive(Debug, Clone)]
pub(crate) struct CachedFolderExif {
    pub file_size: u64,
    pub mtime_unix: i64,
    pub mtime_ns: u32,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_mm: Option<f32>,
    pub shutter: Option<String>,
    pub capture_date: Option<String>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub capture_timestamp_unix: Option<i64>,
}

#[derive(Debug, Error)]
pub enum DbError {
    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Filesystem error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Invalid catalog operation: {0}")]
    InvalidArgument(String),
    #[error("Folder scan discarded because catalog was modified concurrently")]
    StaleScan,
}

/// Lightweight photo record displayed in Library Grid, Filmstrip, and Search results.
#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub path: PathBuf,
    pub folder: PathBuf,
    pub file_name: String,
    pub file_size: u64,
    pub mtime_unix: i64,
    pub rating: u8,
    pub flag: PickFlag,
    pub color_label: ColorLabel,
    pub is_edited: bool,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_mm: Option<f32>,
    pub shutter: Option<String>,
    pub capture_date: Option<String>,
    pub keywords: Vec<String>,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub creator: Option<String>,
    pub copyright: Option<String>,
    pub in_quick_collection: bool,
    pub stack_id: Option<i64>,
    pub stack_rank: i32,
    pub stack_count: usize,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub capture_timestamp_unix: Option<i64>,
    pub is_video: bool,
    pub has_smart_preview: bool,
}

/// Library navigation scope for querying entries or EXIF facets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogScope {
    Folder(PathBuf),
    FolderRecursive(PathBuf),
    AllPhotos,
    QuickCollection,
    Album(i64),
    SmartCollection(i64),
    Person(i64),
    PublishService(i64),
}

/// User-managed photo collection (virtual album).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Album {
    pub id: i64,
    pub name: String,
    pub photo_count: usize,
}

/// Named person tag with live photo count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersonRecord {
    pub id: i64,
    pub name: String,
    pub photo_count: usize,
}

/// Dynamic rule predicate defining a studio Smart Collection.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmartCollectionRule {
    pub min_rating: u8,
    pub flag: Option<PickFlag>,
    pub color_label: Option<ColorLabel>,
    pub edited_only: bool,
    pub camera_contains: Option<String>,
    pub lens_contains: Option<String>,
    pub keyword: Option<String>,
    pub min_iso: Option<u32>,
    pub max_iso: Option<u32>,
}

/// Persisted dynamic collection with live match count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmartCollection {
    pub id: i64,
    pub name: String,
    pub rule: SmartCollectionRule,
    pub photo_count: usize,
}

/// Distinct sorted EXIF & metadata facets available in the current scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExifFacets {
    pub cameras: Vec<String>,
    pub lenses: Vec<String>,
    pub keywords: Vec<String>,
    pub dates: Vec<String>,
}

/// Active Library filter predicate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CatalogFilter {
    pub min_rating: u8,
    pub flag: Option<PickFlag>,
    pub color_label: Option<ColorLabel>,
    pub edited_only: bool,
    pub search_text: String,
    pub sort_by: SortField,
    pub sort_desc: bool,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub keyword: Option<String>,
    pub capture_date: Option<String>,
    pub collapse_stacks: bool,
    pub expanded_stacks: Vec<i64>,
}

impl Default for CatalogFilter {
    fn default() -> Self {
        Self {
            min_rating: 0,
            flag: None,
            color_label: None,
            edited_only: false,
            search_text: String::new(),
            sort_by: SortField::default(),
            sort_desc: false,
            camera_model: None,
            lens: None,
            keyword: None,
            capture_date: None,
            collapse_stacks: true,
            expanded_stacks: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SortField {
    #[default]
    FileName,
    CaptureDate,
    ModifiedTime,
    Rating,
    FileSize,
}

impl SortField {
    pub const ALL: [Self; 5] = [
        Self::FileName,
        Self::CaptureDate,
        Self::ModifiedTime,
        Self::Rating,
        Self::FileSize,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::FileName => "Name",
            Self::CaptureDate => "Capture Date",
            Self::ModifiedTime => "Date Modified",
            Self::Rating => "Rating",
            Self::FileSize => "File Size",
        }
    }
}
