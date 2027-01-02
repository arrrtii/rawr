use crate::compose_view::ComposeAiMaskKind;
use crate::export_dialog::ExportJobTarget;
use crate::i18n::tr;
use crate::modules_view::FaceClusterPreview;
use egui::{Context, Key};
use rawr_ai::{
    AiError, AiModelKind, DenoiseModelId, DownloadProgress, FaceModelId, GeneratedMask,
    GenerativeFillDownloadProgress, GenerativeFillModelId, ModelManager, ModelTier,
};
use rawr_catalog::{FolderSyncReport, OsmTileCache, PublishItemStatus, ReverseGeocodeResult};
use rawr_color::OutputColorSpace;
use rawr_core::{BuiltinSkyPreset, ComposeLayerMask, EditRecipe, LocalMask};
use rawr_decode::DecodedImage;
use rawr_export::ExportSettings;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

/// RAII worker-lifetime counter so relocation eligibility knows whether background photo
/// threads are still active even after their UI receivers have been dropped on scope switch.
pub(super) struct ActiveWorkerGuard(Arc<AtomicUsize>);

impl ActiveWorkerGuard {
    pub(super) fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for ActiveWorkerGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Completed cache-producing single-photo AI layer waiting for `batch_commit` contention to
/// clear instead of discarding finished GPU work and deleting its newly generated `.rawrai`.
pub(super) struct DeferredAiLayerCommit {
    pub(super) session_id: u64,
    pub(super) target_path: Option<PathBuf>,
    pub(super) kind: AiCacheLayerKind,
    pub(super) cache_file: String,
    pub(super) denoise_meta: Option<(String, f32)>,
    pub(super) image: Arc<DecodedImage>,
    pub(super) success_banner: String,
    pub(super) disable_higher_priority_layers: bool,
}

pub(super) type DecodeResult = Result<Arc<DecodedImage>, String>;
pub(super) type PhotoDecodeResult = Result<DecodedPhotoBundle, String>;
pub(super) type DuplicateGroups = Vec<Vec<PathBuf>>;
pub(super) type FinishedAiOutcome = (u64, Option<PathBuf>, Result<Option<AiJobResult>, String>);

pub(super) static PRINT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(super) const MAX_LOCAL_MASKS: usize = 16;
pub(super) const BULK_EDIT_ASYNC_THRESHOLD: usize = 20;
pub(super) const AI_MASK_DIM: u32 = 1024;
pub(super) const COMPOSE_MAX_BASE_EDGE: u32 = 2048;
pub(super) const LENS_BLUR_DEPTH_DIM: u32 = 512;
pub(super) const MAX_HISTORY_ENTRIES: usize = 128;
pub(super) const OSM_WORKER_THREADS: usize = 2;
pub(super) const OSM_QUEUE_CAP: usize = 32;

pub(super) enum ComposeAiTaskResult {
    Unavailable(String),
    LayerMask {
        layer_id: String,
        kind: ComposeAiMaskKind,
        mask: ComposeLayerMask,
        engine_label: String,
        elapsed_ms: f32,
    },
    SkyReplacement {
        preset: BuiltinSkyPreset,
        mask: ComposeLayerMask,
        engine_label: String,
        elapsed_ms: f32,
    },
    AiSelection {
        kind: ComposeAiMaskKind,
        mask: ComposeLayerMask,
        engine_label: String,
        elapsed_ms: f32,
    },
    ContentAwareFill {
        width: u32,
        height: u32,
        filled_rgba8: Vec<u8>,
        engine_label: String,
        elapsed_ms: f32,
    },
}

pub(super) struct ComposeGenFillOutcome {
    pub(super) prompt: String,
    pub(super) negative_prompt: String,
    pub(super) steps: u32,
    pub(super) guidance_scale: f32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) variants: Vec<(u64, Vec<u8>)>,
    pub(super) engine_label: String,
    pub(super) elapsed_ms: f32,
}

pub(super) enum ComposeGenFillMsg {
    Progress(String),
    Done(Result<ComposeGenFillOutcome, String>),
    Cancelled,
}

pub(super) struct PendingComposeGenFill {
    pub(super) session_id: u64,
    pub(super) target_path: Option<PathBuf>,
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) rx: mpsc::Receiver<ComposeGenFillMsg>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MaskToolKind {
    Brush,
    Linear,
    Radial,
}

pub(super) enum AiJobResult {
    LiveMask(Box<super::live_masks::CaptureResult>),
    Matte(Box<super::ai_matting::MattingResult>),
    Mask {
        generated: GeneratedMask,
        custom_name: Option<String>,
        source: Option<rawr_core::AiMaskSource>,
        replace_mask_id: Option<String>,
    },
    AutoRetouchBatch {
        preset_name: String,
        replace_group: Option<String>,
        masks: Vec<LocalMask>,
        skipped_empty: Vec<String>,
        engine_label: String,
        elapsed_ms: f32,
    },
    DetectedPeople {
        people: Vec<rawr_ai::DetectedPerson>,
        silent: bool,
    },
    RecomputedMasks {
        request: super::ai_masks::MaskRefresh,
        /// `(mask_idx, Vec<(submask_idx, GeneratedMask)>)`
        updates: Vec<(usize, Vec<(usize, GeneratedMask)>)>,
        elapsed_ms: f32,
    },
    AutoBlemishSpots {
        spots: Vec<rawr_core::SpotPatch>,
        elapsed_ms: f32,
    },
    Denoise {
        image: Arc<DecodedImage>,
        cache_file: Option<String>,
        strength: f32,
    },
    LensBlurDepth(GeneratedMask),
    RelightDepth(Box<super::ai_relight::RelightResult>),
    Inpainted {
        image: Arc<DecodedImage>,
        cache_file: Option<String>,
    },
    ReflectionsRemoved {
        image: Arc<DecodedImage>,
        cache_file: Option<String>,
    },
    BgPeopleRemoved(Option<(Arc<DecodedImage>, usize, Option<String>)>),
    SuperRes {
        image: Arc<DecodedImage>,
        engine_label: String,
        cache_file: Option<String>,
    },
}

pub(super) enum AiJobMsg {
    Progress(String),
    Done(Result<AiJobResult, String>),
    Cancelled,
}

pub(super) enum PublishJobMsg {
    Progress {
        done: usize,
        total: usize,
    },
    PublishedItem {
        service_id: i64,
        photo_path: PathBuf,
        item_generation: i64,
        recipe_hash: String,
        output: rawr_platform::PublishedFile,
        published_mtime: i64,
    },
    Finished {
        service_name: String,
        cancelled: bool,
        errors: Vec<String>,
    },
}

pub(super) struct PendingPublishJob {
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) rx: mpsc::Receiver<PublishJobMsg>,
    pub(super) confirmed_count: usize,
    pub(super) stale_count: usize,
    pub(super) db_errors: Vec<String>,
}

/// Snapshot computed off the UI thread for Publish Service pending counts and active-service
/// per-photo statuses (avoiding synchronous sidecar disk reads on every UI refresh).
pub(super) struct PublishStatusSnapshot {
    pub(super) revision: u64,
    pub(super) pending_counts: Vec<(i64, usize)>,
    pub(super) active_service_id: Option<i64>,
    pub(super) active_statuses: HashMap<PathBuf, PublishItemStatus>,
    pub(super) active_pending_count: usize,
    pub(super) error: Option<String>,
}

pub(super) enum WebGalleryJobMsg {
    Progress(String),
    Done(Result<(PathBuf, usize), String>),
}

pub(super) struct PendingAiJob {
    pub(super) session_id: u64,
    pub(super) target_path: Option<PathBuf>,
    pub(super) label: String,
    pub(super) cancel_flag: Option<Arc<AtomicBool>>,
    pub(super) rx: mpsc::Receiver<AiJobMsg>,
}

pub(super) struct PendingMergeJob {
    pub(super) session_id: u64,
    pub(super) label: String,
    pub(super) rx: mpsc::Receiver<DecodeResult>,
}

pub(super) struct FaceScanResult {
    pub(super) clusters: Vec<FaceClusterPreview>,
    pub(super) face_count: usize,
    pub(super) active_engine: Option<&'static str>,
}

pub(super) struct SmartPreviewBuildResult {
    pub(super) built_paths: Vec<PathBuf>,
    pub(super) failed: usize,
}

pub(super) struct ExternalEditResult {
    pub(super) original_path: PathBuf,
    pub(super) tif_path: PathBuf,
    pub(super) open_warning: Option<String>,
}

pub(super) struct DecodedPhotoBundle {
    pub(super) raw_image: Arc<DecodedImage>,
    pub(super) active_ai_layer: Option<(&'static str, Arc<DecodedImage>)>,
    pub(super) is_proxy: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AiCacheLayerKind {
    Denoise,
    Remove,
    SuperRes,
}

impl AiCacheLayerKind {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Denoise => "denoise",
            Self::Remove => "remove",
            Self::SuperRes => "super_res",
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Denoise => "AI Denoise",
            Self::Remove => "AI Remove",
            Self::SuperRes => "AI Super-Res 2x",
        }
    }
}

pub(super) struct AiCacheLoadOutcome {
    pub(super) toggled_kind: Option<AiCacheLayerKind>,
    pub(super) result: Result<Option<(&'static str, Arc<DecodedImage>)>, String>,
}

pub(super) struct PendingAiCacheLoad {
    pub(super) session_id: u64,
    pub(super) target_path: Option<PathBuf>,
    pub(super) rx: mpsc::Receiver<AiCacheLoadOutcome>,
}

pub(super) struct PendingExportPrep {
    pub(super) settings: ExportSettings,
    pub(super) include_compose_layers: bool,
    pub(super) multi_crop: Option<rawr_export::MultiCropPlan>,
    pub(super) rx: mpsc::Receiver<Vec<ExportJobTarget>>,
}

pub(super) struct BulkEditOutcome {
    pub(super) summary: String,
    pub(super) first_error: Option<String>,
    pub(super) modified_paths: Vec<PathBuf>,
}

/// Active background bulk sidecar-editing job together with the canonicalized set of
/// targeted photo paths so active selection switches and saves never race with it.
pub(super) struct PendingBulkEdit {
    pub(super) scope_session_id: u64,
    pub(super) targets: HashSet<PathBuf>,
    pub(super) rx: mpsc::Receiver<BulkEditOutcome>,
}

pub(super) enum FsRescanKind {
    Watcher,
    Subfolders { select_if_missing: bool },
    SyncFolder,
}

pub(super) enum FsRescanErr {
    Stale,
    Other(String),
}

pub(super) enum FsRescanOutcome {
    Scan(Result<usize, FsRescanErr>),
    Sync(Result<FolderSyncReport, FsRescanErr>),
}

pub(super) struct FsRescanResult {
    pub(super) dir: PathBuf,
    pub(super) subfolders: Vec<PathBuf>,
    pub(super) kind: FsRescanKind,
    pub(super) outcome: FsRescanOutcome,
}

pub(super) struct OsmTileRequest {
    pub(super) z: u8,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) cache: OsmTileCache,
    pub(super) ctx: Context,
}

pub(super) enum ModelDownloadMsg {
    Progress(DownloadProgress),
    GenFillProgress(GenerativeFillDownloadProgress),
    Done(Result<PathBuf, AiError>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ModelDownloadTarget {
    Catalog(AiModelKind, ModelTier),
    Denoise(DenoiseModelId),
    Face(FaceModelId),
    GenerativeFill(GenerativeFillModelId),
}

impl ModelDownloadTarget {
    pub(crate) fn display_name(&self) -> String {
        match *self {
            Self::Catalog(kind, tier) => ModelManager::spec_for_tier(kind, tier).name,
            Self::Denoise(id) => ModelManager::denoise_spec(id)
                .map(|s| s.name)
                .unwrap_or_else(|| tr(id.label()).to_owned()),
            Self::Face(id) => ModelManager::face_spec(id).name,
            Self::GenerativeFill(id) => ModelManager::generative_fill_spec(id).name,
        }
    }

    pub(crate) fn approx_size_mb(&self) -> u32 {
        match *self {
            Self::Catalog(kind, tier) => ModelManager::spec_for_tier(kind, tier).approx_size_mb,
            Self::Denoise(id) => ModelManager::denoise_spec(id)
                .map(|s| s.approx_size_mb)
                .unwrap_or(20),
            Self::Face(id) => ModelManager::face_spec(id).approx_size_mb,
            Self::GenerativeFill(id) => ModelManager::generative_fill_spec(id).approx_size_mb,
        }
    }

    pub(super) fn default_filename(&self) -> String {
        match *self {
            Self::Catalog(kind, tier) => ModelManager::spec_for_tier(kind, tier).filename,
            Self::Denoise(id) => ModelManager::denoise_spec(id)
                .map(|s| s.filename)
                .unwrap_or_default(),
            Self::Face(id) => ModelManager::face_spec(id).filename,
            Self::GenerativeFill(id) => ModelManager::generative_fill_spec(id).subdir,
        }
    }

    pub(super) fn installed_size_bytes(&self, mgr: &ModelManager) -> Option<u64> {
        match *self {
            Self::Catalog(kind, tier) => mgr.installed_size_bytes_for_tier(kind, tier),
            Self::Denoise(id) => mgr.installed_denoise_size_bytes(id),
            Self::Face(id) => mgr.installed_face_size_bytes(id),
            Self::GenerativeFill(id) => mgr.installed_generative_fill_size_bytes(id),
        }
    }
}

pub(super) struct PendingModelDownload {
    pub(super) target: ModelDownloadTarget,
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) rx: mpsc::Receiver<ModelDownloadMsg>,
}

pub(super) struct BatchDenoiseSummary {
    pub(super) succeeded: usize,
    pub(super) failed: usize,
    pub(super) cancelled: bool,
    pub(super) first_error: Option<String>,
}

pub(super) enum BatchDenoiseMsg {
    Progress(String),
    PhotoCommitted {
        path: PathBuf,
        ai_enhance: rawr_core::AiEnhanceRecord,
        superseded_old_cache: Option<String>,
    },
    Done(BatchDenoiseSummary),
}

pub(super) struct PendingBatchDenoise {
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) rx: mpsc::Receiver<BatchDenoiseMsg>,
}

pub(super) enum FaceDownloadMsg {
    Progress(u64, Option<u64>),
    Done(Result<PathBuf, AiError>),
}

pub(super) struct PendingFaceDownload {
    pub(super) id: FaceModelId,
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) rx: mpsc::Receiver<FaceDownloadMsg>,
}

pub(super) enum PreviewBuildMsg {
    Progress(usize, usize),
    Done {
        completed: usize,
        total: usize,
        cancelled: bool,
    },
}

pub(super) struct PendingPreviewBuild {
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) rx: mpsc::Receiver<PreviewBuildMsg>,
}

pub(super) type TetherDetectPayload = (
    Vec<rawr_platform::ConnectedCamera>,
    rawr_platform::CameraSettings,
    rawr_platform::CameraConfigChoices,
);
pub(super) type TetherSettingsPayload = (
    rawr_platform::CameraSettings,
    Option<rawr_platform::CameraConfigChoices>,
);
pub(super) type TetherConfigPayload =
    Result<(String, String, rawr_platform::CameraSettings), String>;
pub(super) type TetherLiveViewPayload = Result<(u32, u32, Vec<u8>), String>;
pub(super) type SlideshowExportPayload = Result<(PathBuf, usize), String>;
pub(super) type VideoProbePayload = Result<rawr_platform::VideoProbeInfo, String>;
pub(super) type VideoFramePayload = Result<(u32, u32, Vec<u8>), String>;

pub(super) type OsmTilePayload = (u8, u32, u32, Option<egui::ColorImage>);
pub(super) type GeocodeResult = Result<(PathBuf, ReverseGeocodeResult), String>;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) enum SoftProofTarget {
    #[default]
    Off,
    Space(OutputColorSpace),
    CustomIcc(String),
}

impl SoftProofTarget {
    pub(super) fn is_active(&self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn short_label(&self) -> Option<String> {
        match self {
            Self::Off => None,
            Self::Space(OutputColorSpace::Srgb) => Some("sRGB".to_owned()),
            Self::Space(OutputColorSpace::DisplayP3) => Some("Display P3".to_owned()),
            Self::Space(OutputColorSpace::AdobeRgb) => Some("Adobe RGB".to_owned()),
            Self::Space(OutputColorSpace::Rec2020) => Some("Rec.2020".to_owned()),
            Self::Space(OutputColorSpace::ProPhotoRgb) => Some("ProPhoto RGB".to_owned()),
            Self::CustomIcc(name) => Some(name.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) enum DisplayIccState {
    #[default]
    StandardSrgb,
    AutoSystem(String),
    CustomIcc(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpeedEditParam {
    Exposure,
    Temperature,
    Contrast,
    Highlights,
    Shadows,
}

impl SpeedEditParam {
    pub(crate) const ALL: [Self; 5] = [
        Self::Exposure,
        Self::Temperature,
        Self::Contrast,
        Self::Highlights,
        Self::Shadows,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Exposure => tr("Exposure"),
            Self::Temperature => tr("Temp"),
            Self::Contrast => tr("Contrast"),
            Self::Highlights => tr("Highlights"),
            Self::Shadows => tr("Shadows"),
        }
    }

    pub(crate) fn key(self) -> Key {
        match self {
            Self::Exposure => Key::E,
            Self::Temperature => Key::W,
            Self::Contrast => Key::T,
            Self::Highlights => Key::H,
            Self::Shadows => Key::S,
        }
    }

    pub(super) fn apply_scroll(self, recipe: &mut EditRecipe, steps: f32) -> bool {
        if steps.abs() < 1e-5 {
            return false;
        }
        let prev = match self {
            Self::Exposure => recipe.exposure,
            Self::Temperature => recipe.temperature,
            Self::Contrast => recipe.contrast,
            Self::Highlights => recipe.highlights,
            Self::Shadows => recipe.shadows,
        };
        let next = match self {
            Self::Exposure => (prev + steps * 0.10).clamp(-5.0, 5.0),
            Self::Temperature => (prev + steps * 4.0).clamp(-100.0, 100.0),
            Self::Contrast => (prev + steps * 4.0).clamp(-100.0, 100.0),
            Self::Highlights => (prev + steps * 5.0).clamp(-100.0, 100.0),
            Self::Shadows => (prev + steps * 5.0).clamp(-100.0, 100.0),
        };
        match self {
            Self::Exposure => recipe.exposure = next,
            Self::Temperature => recipe.temperature = next,
            Self::Contrast => recipe.contrast = next,
            Self::Highlights => recipe.highlights = next,
            Self::Shadows => recipe.shadows = next,
        }
        (next - prev).abs() > 1e-6
    }

    pub(super) fn toast_text(self, recipe: &EditRecipe) -> String {
        match self {
            Self::Exposure => tr_format!(
                "Speed Edit: Exposure {0} EV",
                format_args!("{:+.2}", recipe.exposure)
            ),
            Self::Temperature => tr_format!(
                "Speed Edit: Temperature {0}",
                format_args!("{:+.0}", recipe.temperature)
            ),
            Self::Contrast => tr_format!(
                "Speed Edit: Contrast {0}",
                format_args!("{:+.0}", recipe.contrast)
            ),
            Self::Highlights => tr_format!(
                "Speed Edit: Highlights {0}",
                format_args!("{:+.0}", recipe.highlights)
            ),
            Self::Shadows => tr_format!(
                "Speed Edit: Shadows {0}",
                format_args!("{:+.0}", recipe.shadows)
            ),
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct SpeedEditState {
    pub(super) active_param: Option<SpeedEditParam>,
    pub(super) dirty: bool,
    pub(super) toast_text: Option<String>,
    pub(super) toast_until: Option<Instant>,
}

impl SpeedEditState {
    pub(super) fn reset_active(&mut self) {
        self.active_param = None;
        self.dirty = false;
    }
}
