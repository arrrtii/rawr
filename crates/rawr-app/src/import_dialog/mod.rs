//! Studio SD Card / Folder Import & Ingest Wizard for `rawr`.
//!
//! Scans a source folder or memory card on a background thread, presents a virtualized
//! 4-column thumbnail picker with duplicate detection, and executes non-blocking
//! copy/move/add-in-place ingest with date-based folder organization, template renaming,
//! and automatic preset / album / keyword / rating / flag application.

mod candidates;
mod inspector;
mod ui;
mod worker;

#[cfg(test)]
mod tests;

use rawr_catalog::{
    FolderOrganization, IngestCandidate, IngestMode, IngestOptions, IngestProgress,
};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

/// Summary returned once by [`ImportDialogState::poll`] when an ingest run completes.
#[derive(Debug)]
pub struct ImportCompletion {
    pub view: ImportView,
    pub mode: IngestMode,
    pub organization: FolderOrganization,
    pub writes_sidecar_metadata: bool,
    pub imported_paths: Vec<PathBuf>,
    pub moved_pairs: Vec<(PathBuf, PathBuf)>,
    pub dest_dir: PathBuf,
    pub target_album_id: Option<i64>,
    pub skipped_duplicates: usize,
    pub errors: Vec<String>,
}

/// Scan and load on the ingest worker before publishing terminal completion.
#[derive(Debug, Default)]
pub struct ImportView {
    pub active: Option<rawr_catalog::LoadedSidecar>,
    pub subfolders: Option<Vec<PathBuf>>,
}

/// Modal state and asynchronous scan/ingest workers for the Import Photos wizard.
pub struct ImportDialogState {
    pub open: bool,
    pub options: IngestOptions,
    pub candidates: Vec<IngestCandidate>,
    pub keywords_input: String,
    pub rename_enabled: bool,
    pub rename_template: String,
    pub selected_preset_id: Option<String>,
    pub scanning: bool,

    scan_rx: Option<Receiver<Vec<IngestCandidate>>>,
    progress: Arc<Mutex<IngestProgress>>,
    cancel_flag: Arc<AtomicBool>,
    is_running: bool,
    completion_emitted: bool,
    done_rx: Option<Receiver<(IngestProgress, ImportView)>>,
    run_mode: IngestMode,
    run_organization: FolderOrganization,
    run_writes_metadata: bool,
    run_dest_dir: PathBuf,
    run_target_album_id: Option<i64>,
}

impl Default for ImportDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl ImportDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            options: IngestOptions::default(),
            candidates: Vec::new(),
            keywords_input: String::new(),
            rename_enabled: false,
            rename_template: "{date}_{orig}".to_owned(),
            selected_preset_id: None,
            scanning: false,
            scan_rx: None,
            progress: Arc::new(Mutex::new(IngestProgress::default())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            is_running: false,
            completion_emitted: true,
            done_rx: None,
            run_mode: IngestMode::default(),
            run_organization: FolderOrganization::default(),
            run_writes_metadata: false,
            run_dest_dir: PathBuf::new(),
            run_target_album_id: None,
        }
    }
}
