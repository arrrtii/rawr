//! Folder-first darkroom shell. The selected sidecar owns committed edits.
//! A working recipe drives interactive previews until the next commit.
use crate::batch_dialogs::{
    AiCullDialogAction, AiCullResultsDialogState, AutoStackDialogState, BatchRenameDialogState,
    CopyPasteAction, CopyPasteDialogState, FocusCullEntry, SmartCollectionDialogAction,
    SmartCollectionDialogState, TetherSetupDialogState,
};
use crate::canvas::{self, Canvas, CanvasAction};
use crate::compose_view::{
    ComposeAiMaskKind, ComposeGenerativeFillRequest, ComposeViewOutput, ComposeWorkspaceState,
};
use crate::develop_left_panel::{self, DevelopLeftOutput};
use crate::develop_panel::{
    self, ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState, DevelopTab, TatTarget,
};
use crate::export_dialog::{
    ExportDialogState, ExportJobTarget, ExportScope, composite_rawrcomp_onto_rgba16_srgb,
};
use crate::i18n::{engine_label as display_engine, tr};
use crate::import_dialog::{ImportCompletion, ImportDialogState};
use crate::library_view::{
    self, LibraryAction, LibrarySidebarState, LibraryViewState, MetadataPanelState, PainterMode,
    QuickDevelopOp, ThumbnailTextureStore, WorkspaceMode,
};
use crate::macos_edr::{self, DisplayEdrInfo, NativeEdrWindow};
use crate::modules_view::{
    self, BookViewState, FaceClusterPreview, MapViewState, ModulesAction, PeopleViewState,
    PrintTemplate, PrintViewState, SlideshowState, TetherSessionState, VideoPlayerState,
};
use crate::quick_start::{self, Action as QuickStartAction};
use crate::shortcuts_overlay::ShortcutsOverlayState;
use crate::theme;
use crate::web_gallery_dialog::{self, WebGalleryDialogState};
use egui::{
    Align, Align2, Color32, Context, CornerRadius, FontId, Key, Layout, Rect, RichText, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use rawr_ai::{
    AiError, AiMaskTarget, AiModelKind, DenoiseModelId, DownloadProgress, FaceModelId,
    GeneratedMask, GenerativeFillDownloadProgress, GenerativeFillModelId, GenerativeFillRequest,
    HostHardwareSpec, ModelManager, ModelTier, PeopleMaskPart,
};
use rawr_catalog::{
    Album, BatchRenamePreview, CatalogEntry, CatalogFilter, CatalogScope, CatalogService,
    ExifFacets, FolderOrganization, FolderSyncReport, IngestMode, KeywordNode, OsmTileCache,
    PersonRecord, PublishItemStatus, ReverseGeocodeResult, SmartCollection, ThumbnailCache,
    build_keyword_tree, compute_recipe_hash, execute_batch_rename, geotag_entries_from_gpx,
    load_sidecar, parse_gpx_track, save_sidecar,
};
use rawr_color::{
    DcpProfile, Lut3D, Mat3, OutputColorSpace, REC2020_TO_SRGB, SRGB_TO_REC2020, SoftProofOptions,
    build_display_lut_from_icc, build_soft_proof_for_space_with_options,
    build_soft_proof_from_icc_with_options, linear_to_srgb, srgb_to_linear,
};
use rawr_core::{
    BuiltinSkyPreset, ColorLabel, ComposeDocument, ComposeLayerMask, CopySyncMask, EditRecipe,
    HistoryStack, LensProfileSource, LocalAdjustments, LocalMask, MaskCombineOp, PhotoCuration,
    PickFlag, Preset, SidecarDocument, SubMask,
};
use rawr_decode::{
    DecodeChain, DecodedImage, DecodedPixels, RAW_EXTENSIONS, STANDARD_EXTENSIONS,
    generate_synthetic_bayer_raw, is_supported_media,
};
use rawr_export::{
    DecodedPsdDocument, ExportFormat, ExportSettings, ExportSourceMetadata, MetadataPolicy,
    OutputSharpening, PsdLayerInput, RenderedImageBuffer, ResizeMode, WatermarkSettings,
    WebGalleryPhoto, build_xmp_packet, export_html_web_gallery, export_rendered_image,
    export_rendered_image_with_metadata, extract_source_exif_bytes, read_psd_multilayer_rgba8,
    write_linear_dng_from_linear_rec2020_f16, write_psd_multilayer_rgba8,
};
#[cfg(any(not(target_os = "macos"), test))]
use rawr_gpu::CompareMode;
use rawr_gpu::{HeadlessGpu, OverlayOptions, RawrGpuPipeline, ViewportProxyMode};
use rawr_merge::{FocusStackOptions, HdrMergeOptions, PanoramaOptions};
use rawr_optics::{
    LensDatabase, LensfunUpdateSummary, OpticsQuery, UprightLine, download_lensfun_database,
};
use rawr_platform::{AppPaths, AppPreferences, discover_system_display_icc, move_to_trash};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

type DecodeResult = Result<Arc<DecodedImage>, String>;
type PhotoDecodeResult = Result<DecodedPhotoBundle, String>;
type DuplicateGroups = Vec<Vec<PathBuf>>;
type FinishedAiOutcome = (u64, Option<PathBuf>, Result<Option<AiJobResult>, String>);

static PRINT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

const MAX_LOCAL_MASKS: usize = 16;
const BULK_EDIT_ASYNC_THRESHOLD: usize = 20;
const AI_MASK_DIM: u32 = 1024;
const COMPOSE_MAX_BASE_EDGE: u32 = 2048;
const LENS_BLUR_DEPTH_DIM: u32 = 512;
const MAX_HISTORY_ENTRIES: usize = 128;
const OSM_WORKER_THREADS: usize = 2;
const OSM_QUEUE_CAP: usize = 32;

enum ComposeAiTaskResult {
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

struct ComposeGenFillOutcome {
    prompt: String,
    negative_prompt: String,
    steps: u32,
    guidance_scale: f32,
    width: u32,
    height: u32,
    variants: Vec<(u64, Vec<u8>)>,
    engine_label: String,
    elapsed_ms: f32,
}

enum ComposeGenFillMsg {
    Progress(String),
    Done(Result<ComposeGenFillOutcome, String>),
    Cancelled,
}

struct PendingComposeGenFill {
    session_id: u64,
    target_path: Option<PathBuf>,
    cancel_flag: Arc<AtomicBool>,
    rx: mpsc::Receiver<ComposeGenFillMsg>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskToolKind {
    Brush,
    Linear,
    Radial,
}

enum AiJobResult {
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

enum AiJobMsg {
    Progress(String),
    Done(Result<AiJobResult, String>),
    Cancelled,
}

enum PublishJobMsg {
    Progress {
        done: usize,
        total: usize,
    },
    PublishedItem {
        service_id: i64,
        photo_path: PathBuf,
        recipe_hash: String,
        output_path: PathBuf,
        published_mtime: i64,
    },
    Finished {
        service_name: String,
        published_count: usize,
        errors: Vec<String>,
    },
}

enum WebGalleryJobMsg {
    Progress(String),
    Done(Result<(PathBuf, usize), String>),
}

struct PendingAiJob {
    session_id: u64,
    target_path: Option<PathBuf>,
    label: String,
    cancel_flag: Option<Arc<AtomicBool>>,
    rx: mpsc::Receiver<AiJobMsg>,
}

struct PendingMergeJob {
    session_id: u64,
    label: String,
    rx: mpsc::Receiver<DecodeResult>,
}

struct FaceScanResult {
    clusters: Vec<FaceClusterPreview>,
    face_count: usize,
    active_engine: Option<&'static str>,
}

struct SmartPreviewBuildResult {
    built_paths: Vec<PathBuf>,
    failed: usize,
}

struct ExternalEditResult {
    original_path: PathBuf,
    tif_path: PathBuf,
    open_warning: Option<String>,
}

struct DecodedPhotoBundle {
    raw_image: Arc<DecodedImage>,
    active_ai_layer: Option<(&'static str, Arc<DecodedImage>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AiCacheLayerKind {
    Denoise,
    Remove,
    SuperRes,
}

impl AiCacheLayerKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Denoise => "denoise",
            Self::Remove => "remove",
            Self::SuperRes => "super_res",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Denoise => "AI Denoise",
            Self::Remove => "AI Remove",
            Self::SuperRes => "AI Super-Res 2x",
        }
    }
}

struct AiCacheLoadOutcome {
    toggled_kind: Option<AiCacheLayerKind>,
    result: Result<Option<(&'static str, Arc<DecodedImage>)>, String>,
}

struct PendingAiCacheLoad {
    session_id: u64,
    target_path: Option<PathBuf>,
    rx: mpsc::Receiver<AiCacheLoadOutcome>,
}

struct PendingExportPrep {
    settings: ExportSettings,
    include_compose_layers: bool,
    rx: mpsc::Receiver<Vec<ExportJobTarget>>,
}

struct BulkEditOutcome {
    summary: String,
    first_error: Option<String>,
    modified_paths: Vec<PathBuf>,
}

enum FsRescanKind {
    Watcher,
    Subfolders { select_if_missing: bool },
    SyncFolder,
}

enum FsRescanOutcome {
    Scan(Result<usize, String>),
    Sync(Result<FolderSyncReport, String>),
}

struct FsRescanResult {
    dir: PathBuf,
    subfolders: Vec<PathBuf>,
    kind: FsRescanKind,
    outcome: FsRescanOutcome,
}

struct OsmTileRequest {
    z: u8,
    x: u32,
    y: u32,
    cache: OsmTileCache,
    ctx: Context,
}

enum ModelDownloadMsg {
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

    fn default_filename(&self) -> String {
        match *self {
            Self::Catalog(kind, tier) => ModelManager::spec_for_tier(kind, tier).filename,
            Self::Denoise(id) => ModelManager::denoise_spec(id)
                .map(|s| s.filename)
                .unwrap_or_default(),
            Self::Face(id) => ModelManager::face_spec(id).filename,
            Self::GenerativeFill(id) => ModelManager::generative_fill_spec(id).subdir,
        }
    }

    fn installed_size_bytes(&self, mgr: &ModelManager) -> Option<u64> {
        match *self {
            Self::Catalog(kind, tier) => mgr.installed_size_bytes_for_tier(kind, tier),
            Self::Denoise(id) => mgr.installed_denoise_size_bytes(id),
            Self::Face(id) => mgr.installed_face_size_bytes(id),
            Self::GenerativeFill(id) => mgr.installed_generative_fill_size_bytes(id),
        }
    }
}

struct PendingModelDownload {
    target: ModelDownloadTarget,
    cancel_flag: Arc<AtomicBool>,
    rx: mpsc::Receiver<ModelDownloadMsg>,
}

struct BatchDenoiseSummary {
    succeeded: usize,
    failed: usize,
    cancelled: bool,
    processed_paths: Vec<PathBuf>,
}

enum BatchDenoiseMsg {
    Progress(String),
    Done(BatchDenoiseSummary),
}

struct PendingBatchDenoise {
    cancel_flag: Arc<AtomicBool>,
    rx: mpsc::Receiver<BatchDenoiseMsg>,
}

enum FaceDownloadMsg {
    Progress(u64, Option<u64>),
    Done(Result<PathBuf, AiError>),
}

struct PendingFaceDownload {
    id: FaceModelId,
    cancel_flag: Arc<AtomicBool>,
    rx: mpsc::Receiver<FaceDownloadMsg>,
}

enum PreviewBuildMsg {
    Progress(usize, usize),
    Done {
        completed: usize,
        total: usize,
        cancelled: bool,
    },
}

struct PendingPreviewBuild {
    cancel_flag: Arc<AtomicBool>,
    rx: mpsc::Receiver<PreviewBuildMsg>,
}

type TetherDetectPayload = (
    Vec<rawr_platform::ConnectedCamera>,
    rawr_platform::CameraSettings,
    rawr_platform::CameraConfigChoices,
);
type TetherSettingsPayload = (
    rawr_platform::CameraSettings,
    Option<rawr_platform::CameraConfigChoices>,
);
type TetherConfigPayload = Result<(String, String, rawr_platform::CameraSettings), String>;
type TetherLiveViewPayload = Result<(u32, u32, Vec<u8>), String>;
type SlideshowExportPayload = Result<(PathBuf, usize), String>;
type VideoProbePayload = Result<rawr_platform::VideoProbeInfo, String>;
type VideoFramePayload = Result<(u32, u32, Vec<u8>), String>;

type OsmTilePayload = (u8, u32, u32, Option<egui::ColorImage>);
type GeocodeResult = Result<(PathBuf, ReverseGeocodeResult), String>;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum SoftProofTarget {
    #[default]
    Off,
    Space(OutputColorSpace),
    CustomIcc(String),
}

impl SoftProofTarget {
    fn is_active(&self) -> bool {
        !matches!(self, Self::Off)
    }

    fn short_label(&self) -> Option<String> {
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
enum DisplayIccState {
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

    fn apply_scroll(self, recipe: &mut EditRecipe, steps: f32) -> bool {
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

    fn toast_text(self, recipe: &EditRecipe) -> String {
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
struct SpeedEditState {
    active_param: Option<SpeedEditParam>,
    dirty: bool,
    toast_text: Option<String>,
    toast_until: Option<Instant>,
}

impl SpeedEditState {
    fn reset_active(&mut self) {
        self.active_param = None;
        self.dirty = false;
    }
}

pub struct RawrApp {
    render_state: Option<egui_wgpu::RenderState>,
    app_icon: Option<Arc<egui::IconData>>,
    top_bar_icon: Option<egui::TextureHandle>,
    catalog: CatalogService,
    config_dir: Option<PathBuf>,
    data_dir: PathBuf,
    prefs: AppPreferences,
    presets_dir: PathBuf,
    profiles_dir: PathBuf,
    ai_cache_dir: PathBuf,
    lens_db: Arc<LensDatabase>,
    pending_lensfun_update:
        Option<mpsc::Receiver<Result<(LensfunUpdateSummary, LensDatabase), String>>>,
    scope: CatalogScope,
    include_subfolders: bool,
    albums: Vec<Album>,
    smart_collections: Vec<SmartCollection>,
    people: Vec<PersonRecord>,
    keyword_tree: Vec<KeywordNode>,
    facets: ExifFacets,
    all_indexed_count: usize,
    filter: CatalogFilter,
    entries: Vec<CatalogEntry>,
    all: Vec<CatalogEntry>,
    subfolders: Vec<PathBuf>,
    thumbs: ThumbnailTextureStore,
    thumb_size: f32,
    mode: WorkspaceMode,
    selected: Option<PathBuf>,
    selected_paths: HashSet<PathBuf>,
    survey_paths: Vec<PathBuf>,
    candidate: Option<PathBuf>,
    reference_photo: Option<PathBuf>,
    compare_zoom: f32,
    compare_pan: Vec2,
    decoded: Option<Arc<DecodedImage>>,
    raw_original_decoded: Option<Arc<DecodedImage>>,
    lens_blur_depth: Option<(u32, u32, Vec<u8>)>,
    photo_session_id: u64,
    scope_session_id: u64,
    catalog_dirty: bool,
    last_ctx: Option<Context>,
    albums_revision: u64,
    photo_album_ids_cache_key: Option<(PathBuf, u64)>,
    photo_album_ids: HashSet<i64>,
    photo_album_ids_vec: Vec<i64>,
    pending: Option<(u64, mpsc::Receiver<PhotoDecodeResult>)>,
    pending_ai_cache_load: Option<PendingAiCacheLoad>,
    pending_ai: Option<PendingAiJob>,
    active_object_prompt_mask_id: Option<String>,
    pending_people_scan: Option<(
        u64,
        Option<PathBuf>,
        mpsc::Receiver<Vec<rawr_ai::DetectedPerson>>,
    )>,
    pending_auto_update_ai_masks: bool,
    pending_batch_denoise: Option<PendingBatchDenoise>,
    pending_preview_build: Option<PendingPreviewBuild>,
    pending_merge: Option<PendingMergeJob>,
    focus_stack_rx: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    focus_stack_dialog_open: bool,
    focus_stack_options: FocusStackOptions,
    compose: ComposeWorkspaceState,
    compose_base_revision: u64,
    compose_ai_rx: Option<(u64, Option<PathBuf>, mpsc::Receiver<ComposeAiTaskResult>)>,
    pending_gen_fill: Option<PendingComposeGenFill>,
    compose_export_rx: Option<mpsc::Receiver<Result<String, String>>>,
    pending_compose_psd_import: Option<(u64, mpsc::Receiver<Result<DecodedPsdDocument, String>>)>,
    pending_fs_rescan: Option<(u64, mpsc::Receiver<FsRescanResult>)>,
    pending_face_scan: Option<(u64, mpsc::Receiver<FaceScanResult>)>,
    pending_focus_cull: Option<(u64, mpsc::Receiver<Vec<FocusCullEntry>>)>,
    pending_duplicate_scan: Option<(u64, mpsc::Receiver<DuplicateGroups>)>,
    pending_bulk_edit: Option<(u64, mpsc::Receiver<BulkEditOutcome>)>,
    pending_smart_preview_build: Option<mpsc::Receiver<SmartPreviewBuildResult>>,
    pending_external_edit: Option<mpsc::Receiver<Result<ExternalEditResult, String>>>,
    pending_module_export: Option<mpsc::Receiver<Result<String, String>>>,
    pending_dng_export: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    pending_export_prep: Option<PendingExportPrep>,
    pending_tether_shutter: Option<mpsc::Receiver<Result<(), String>>>,
    pending_download: Option<PendingModelDownload>,
    pending_download_queue: VecDeque<ModelDownloadTarget>,
    pending_face_download: Option<PendingFaceDownload>,
    gen_fill_download_progress: Option<GenerativeFillDownloadProgress>,
    model_download_error: Option<String>,
    sidecar: SidecarDocument,
    recipe: EditRecipe,
    active_preset_base: Option<(EditRecipe, Preset)>,
    history: HistoryStack<EditRecipe>,
    history_labels: Vec<String>,
    clipboard: Option<EditRecipe>,
    clipboard_mask: CopySyncMask,
    develop_state: DevelopPanelState,
    sidebar_state: LibrarySidebarState,
    library_view_state: LibraryViewState,
    metadata_panel_state: MetadataPanelState,
    show_metadata_panel: bool,
    show_top_bar: bool,
    show_filmstrip: bool,
    show_left_panel: bool,
    show_right_panel: bool,
    lights_out: u8,
    auto_advance: bool,
    quick_start: quick_start::QuickStartState,
    shortcuts_overlay: ShortcutsOverlayState,
    last_viewport_rect: Option<Rect>,
    import_dialog: ImportDialogState,
    copy_paste_dialog: CopyPasteDialogState,
    batch_rename_dialog: BatchRenameDialogState,
    smart_collection_dialog: SmartCollectionDialogState,
    auto_stack_dialog: AutoStackDialogState,
    ai_cull_dialog: AiCullResultsDialogState,
    tether_setup_dialog: TetherSetupDialogState,
    people_state: PeopleViewState,
    map_state: MapViewState,
    osm_tile_cache: OsmTileCache,
    osm_in_flight: HashSet<(u8, u32, u32)>,
    osm_failed_tiles: HashMap<(u8, u32, u32), (Instant, u32)>,
    osm_req_tx: Option<mpsc::SyncSender<OsmTileRequest>>,
    osm_tx: mpsc::Sender<OsmTilePayload>,
    osm_rx: mpsc::Receiver<OsmTilePayload>,
    pending_geocode: Option<mpsc::Receiver<GeocodeResult>>,
    print_state: PrintViewState,
    book_state: BookViewState,
    slideshow_state: SlideshowState,
    slideshow_export_rx: Option<mpsc::Receiver<SlideshowExportPayload>>,
    tether_state: TetherSessionState,
    tether_watcher: Option<RecommendedWatcher>,
    tether_rx: Option<mpsc::Receiver<PathBuf>>,
    tether_seen: HashSet<PathBuf>,
    pending_tether_detect: Option<mpsc::Receiver<TetherDetectPayload>>,
    pending_tether_settings: Option<mpsc::Receiver<TetherSettingsPayload>>,
    pending_tether_config: Option<mpsc::Receiver<TetherConfigPayload>>,
    pending_tether_capture: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    tether_live_view_rx: Option<mpsc::Receiver<TetherLiveViewPayload>>,
    tether_live_view_texture: Option<egui::TextureHandle>,
    tether_live_view_in_flight: bool,
    tether_live_view_last_req: f64,
    video_player: VideoPlayerState,
    video_probe_rx: Option<(PathBuf, mpsc::Receiver<VideoProbePayload>)>,
    video_frame_rx: Option<(PathBuf, mpsc::Receiver<VideoFramePayload>)>,
    pending_video_seek: Option<f64>,
    video_decode_in_flight: bool,
    video_still_rx: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    video_export_rx: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    secondary_window_open: bool,
    edr_info: DisplayEdrInfo,
    edr_window: Option<NativeEdrWindow>,
    pending_publish: Option<mpsc::Receiver<PublishJobMsg>>,
    web_gallery_dialog: WebGalleryDialogState,
    web_gallery_export_rx: Option<mpsc::Receiver<WebGalleryJobMsg>>,
    export: ExportDialogState,
    canvas: Canvas,
    overlays: OverlayOptions,
    soft_proof_target: SoftProofTarget,
    last_soft_proof_space: OutputColorSpace,
    soft_proof_simulate_paper_ink: bool,
    soft_proof_custom_icc_bytes: Option<Vec<u8>>,
    gamut_warning: bool,
    display_icc: DisplayIccState,
    speed_edit: SpeedEditState,
    tat_sample_cache: Option<(u32, u32, Vec<u16>)>,
    tat_drag_rgb: Option<[f32; 3]>,
    gpu_dirty: bool,
    gpu_lut: Option<String>,
    gpu_dcp: Option<String>,
    fs_wake_registered: bool,
    viewport_proxy_mode: ViewportProxyMode,
    status_banner: Option<String>,
    error: Option<String>,
}

impl RawrApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial: Option<PathBuf>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        theme::apply_darkroom_theme(&cc.egui_ctx);
        let paths = AppPaths::discover()?;
        paths.ensure_exist()?;
        let catalog = CatalogService::new(&paths.cache_dir)?;
        let prefs = AppPreferences::load(&paths.config_dir);
        crate::i18n::select(prefs.language.as_deref());
        crate::i18n::install_fonts(&cc.egui_ctx, crate::i18n::current().code);
        let mut db = LensDatabase::load_with_user_dirs(Some(&paths.profiles_dir));
        let data_lensfun_dir = paths.lensfun_dir();
        if data_lensfun_dir.is_dir() {
            db.load_lensfun_dir(&data_lensfun_dir);
        }
        if let Some(user_lf_dir) = &prefs.lensfun_dir
            && user_lf_dir.is_dir()
        {
            db.load_lensfun_dir(user_lf_dir);
        }
        let lens_db = Arc::new(db);
        let render_state = cc.wgpu_render_state.clone();
        let mut is_nvidia_gpu = false;
        if let Some(rs) = &render_state {
            let info = rs.adapter.get_info();
            is_nvidia_gpu = detect_nvidia_gpu(info.vendor, &info.name);
            let label = format!("{} ({:?})", info.name, info.backend);
            let mut pipeline = RawrGpuPipeline::new(&rs.device, rs.target_format, label);
            pipeline.set_lens_db(Arc::clone(&lens_db));
            rs.renderer.write().callback_resources.insert(pipeline);
        }
        let mut app = Self::with_catalog(catalog, render_state);
        if let Some((w, h, rgba)) = crate::load_app_icon_rgba() {
            app.app_icon = Some(Arc::new(egui::IconData {
                rgba,
                width: w,
                height: h,
            }));
        }
        app.config_dir = Some(paths.config_dir.clone());
        app.data_dir = paths.data_dir.clone();
        app.presets_dir = paths.config_dir.join("presets");
        app.profiles_dir = paths.profiles_dir.clone();
        app.ai_cache_dir = paths.ai_enhance_cache_dir();
        app.osm_tile_cache = OsmTileCache::new(paths.map_tiles_cache_dir());
        app.develop_state.lensfun_profile_count = lens_db.lens_count();
        app.lens_db = lens_db;
        app.reload_presets();
        app.reload_metadata_presets();
        app.load_print_templates();
        app.sync_face_model_status();
        app.edr_info = macos_edr::query_display_edr_info();
        app.sync_edr_state();
        app.develop_state.is_nvidia_gpu = is_nvidia_gpu;
        if is_nvidia_gpu {
            app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
        }
        app.compose
            .apply_host_hardware_profile(HostHardwareSpec::detect());
        crate::macos_open::register_egui_ctx(cc.egui_ctx.clone());
        crate::macos_menu::install_menu_bar(cc.egui_ctx.clone());
        let initial =
            initial.or_else(|| crate::macos_open::take_pending_paths().into_iter().next());
        app.start_session(prefs, &cc.egui_ctx, initial);
        Ok(app)
    }

    fn with_catalog(catalog: CatalogService, render_state: Option<egui_wgpu::RenderState>) -> Self {
        let discovered_paths = AppPaths::discover().ok();
        let data_dir = discovered_paths
            .as_ref()
            .map(|p| p.data_dir.clone())
            .unwrap_or_else(|| std::env::temp_dir().join("rawr_data"));
        let presets_dir = discovered_paths
            .as_ref()
            .map(|p| p.config_dir.join("presets"))
            .unwrap_or_else(|| std::env::temp_dir().join("rawr_presets"));
        let profiles_dir = discovered_paths
            .as_ref()
            .map(|p| p.profiles_dir.clone())
            .unwrap_or_else(|| std::env::temp_dir().join("rawr_profiles"));
        let ai_cache_dir = discovered_paths
            .as_ref()
            .map(AppPaths::ai_enhance_cache_dir)
            .unwrap_or_else(|| std::env::temp_dir().join("rawr_ai_enhance"));
        let map_tiles_dir = discovered_paths
            .as_ref()
            .map(AppPaths::map_tiles_cache_dir)
            .unwrap_or_else(|| std::env::temp_dir().join("rawr_map_tiles"));
        let (osm_tx, osm_rx) = mpsc::channel();
        let lens_db = Arc::new(LensDatabase::with_builtin_profiles());
        let mut develop_state = DevelopPanelState::default();
        develop_state.lensfun_profile_count = lens_db.lens_count();
        let mut app = Self {
            render_state,
            app_icon: None,
            top_bar_icon: None,
            catalog,
            config_dir: None,
            data_dir,
            prefs: AppPreferences::default(),
            presets_dir,
            profiles_dir,
            ai_cache_dir,
            lens_db,
            pending_lensfun_update: None,
            scope: CatalogScope::AllPhotos,
            include_subfolders: false,
            albums: vec![],
            smart_collections: vec![],
            people: vec![],
            keyword_tree: vec![],
            facets: ExifFacets::default(),
            all_indexed_count: 0,
            filter: CatalogFilter::default(),
            entries: vec![],
            all: vec![],
            subfolders: vec![],
            thumbs: ThumbnailTextureStore::new(),
            thumb_size: 192.,
            mode: WorkspaceMode::Develop,
            selected: None,
            selected_paths: HashSet::new(),
            survey_paths: vec![],
            candidate: None,
            reference_photo: None,
            compare_zoom: 1.,
            compare_pan: Vec2::ZERO,
            decoded: None,
            raw_original_decoded: None,
            lens_blur_depth: None,
            photo_session_id: 1,
            scope_session_id: 1,
            catalog_dirty: false,
            last_ctx: None,
            albums_revision: 1,
            photo_album_ids_cache_key: None,
            photo_album_ids: HashSet::new(),
            photo_album_ids_vec: Vec::new(),
            pending: None,
            pending_ai_cache_load: None,
            pending_ai: None,
            active_object_prompt_mask_id: None,
            pending_people_scan: None,
            pending_auto_update_ai_masks: false,
            pending_batch_denoise: None,
            pending_preview_build: None,
            pending_merge: None,
            focus_stack_rx: None,
            focus_stack_dialog_open: false,
            focus_stack_options: FocusStackOptions::default(),
            compose: ComposeWorkspaceState::new(),
            compose_base_revision: 1,
            compose_ai_rx: None,
            pending_gen_fill: None,
            compose_export_rx: None,
            pending_compose_psd_import: None,
            pending_fs_rescan: None,
            pending_face_scan: None,
            pending_focus_cull: None,
            pending_duplicate_scan: None,
            pending_bulk_edit: None,
            pending_smart_preview_build: None,
            pending_external_edit: None,
            pending_module_export: None,
            pending_dng_export: None,
            pending_export_prep: None,
            pending_tether_shutter: None,
            pending_download: None,
            pending_download_queue: VecDeque::new(),
            pending_face_download: None,
            gen_fill_download_progress: None,
            model_download_error: None,
            sidecar: SidecarDocument::default(),
            recipe: EditRecipe::default(),
            active_preset_base: None,
            history: HistoryStack::new(EditRecipe::default(), MAX_HISTORY_ENTRIES),
            history_labels: vec![tr("Initial Open").to_owned()],
            clipboard: None,
            clipboard_mask: CopySyncMask::default(),
            develop_state,
            sidebar_state: LibrarySidebarState::default(),
            library_view_state: LibraryViewState::default(),
            metadata_panel_state: MetadataPanelState::default(),
            show_metadata_panel: false,
            show_top_bar: true,
            show_filmstrip: true,
            show_left_panel: true,
            show_right_panel: true,
            lights_out: 0,
            auto_advance: false,
            quick_start: quick_start::QuickStartState::default(),
            shortcuts_overlay: ShortcutsOverlayState::default(),
            last_viewport_rect: None,
            import_dialog: ImportDialogState::new(),
            copy_paste_dialog: CopyPasteDialogState::new(),
            batch_rename_dialog: BatchRenameDialogState::new(),
            smart_collection_dialog: SmartCollectionDialogState::new(),
            auto_stack_dialog: AutoStackDialogState::new(),
            ai_cull_dialog: AiCullResultsDialogState::new(),
            tether_setup_dialog: TetherSetupDialogState::new(),
            people_state: PeopleViewState::default(),
            map_state: MapViewState::default(),
            osm_tile_cache: OsmTileCache::new(map_tiles_dir),
            osm_in_flight: HashSet::new(),
            osm_failed_tiles: HashMap::new(),
            osm_req_tx: None,
            osm_tx,
            osm_rx,
            pending_geocode: None,
            print_state: PrintViewState::default(),
            book_state: BookViewState::default(),
            slideshow_state: SlideshowState::default(),
            slideshow_export_rx: None,
            tether_state: TetherSessionState::default(),
            tether_watcher: None,
            tether_rx: None,
            tether_seen: HashSet::new(),
            pending_tether_detect: None,
            pending_tether_settings: None,
            pending_tether_config: None,
            pending_tether_capture: None,
            tether_live_view_rx: None,
            tether_live_view_texture: None,
            tether_live_view_in_flight: false,
            tether_live_view_last_req: 0.0,
            video_player: VideoPlayerState::default(),
            video_probe_rx: None,
            video_frame_rx: None,
            pending_video_seek: None,
            video_decode_in_flight: false,
            video_still_rx: None,
            video_export_rx: None,
            secondary_window_open: false,
            edr_info: macos_edr::query_display_edr_info(),
            edr_window: None,
            pending_publish: None,
            web_gallery_dialog: WebGalleryDialogState::default(),
            web_gallery_export_rx: None,
            export: ExportDialogState::new(),
            canvas: Canvas::default(),
            overlays: OverlayOptions::default(),
            soft_proof_target: SoftProofTarget::Off,
            last_soft_proof_space: OutputColorSpace::Srgb,
            soft_proof_simulate_paper_ink: false,
            soft_proof_custom_icc_bytes: None,
            gamut_warning: false,
            display_icc: DisplayIccState::StandardSrgb,
            speed_edit: SpeedEditState::default(),
            tat_sample_cache: None,
            tat_drag_rgb: None,
            gpu_dirty: false,
            gpu_lut: None,
            gpu_dcp: None,
            fs_wake_registered: false,
            viewport_proxy_mode: ViewportProxyMode::AutoProxy,
            status_banner: None,
            error: None,
        };
        app.sync_preset_name_lists();
        app.sync_face_model_status();
        app.sync_edr_state();
        app.refresh();
        app
    }

    fn sync_edr_state(&mut self) {
        self.develop_state.edr_info_label = self.edr_info.display_label.clone();
        self.develop_state.edr_supported = self.edr_info.supports_edr;
        self.develop_state.edr_window_open = self.edr_window.is_some();
    }

    fn toggle_edr_window(&mut self) {
        if let Some(mut win) = self.edr_window.take() {
            win.close();
            self.develop_state.edr_window_open = false;
            self.status_banner = Some(tr("Closed 10-bit XDR/HDR preview window.").to_owned());
            return;
        }
        self.edr_info = macos_edr::query_display_edr_info();
        self.sync_edr_state();
        let Some(rs) = &self.render_state else {
            self.error = Some(
                tr("GPU render state is unavailable for the 10-bit XDR/HDR preview window.")
                    .to_owned(),
            );
            return;
        };
        match NativeEdrWindow::open(
            &rs.instance,
            &rs.adapter,
            &rs.device,
            tr("RAWr - 10-bit XDR / HDR Preview"),
            1280,
            820,
        ) {
            Ok(win) => {
                self.edr_window = Some(win);
                self.develop_state.edr_window_open = true;
                self.error = None;
                self.status_banner = Some(tr("Opened 10-bit XDR/HDR preview window").to_owned());
            }
            Err(err) => {
                self.develop_state.edr_window_open = false;
                self.error = Some(err);
            }
        }
    }

    fn update_edr_window(&mut self) {
        let Some(rs) = &self.render_state else {
            return;
        };
        let Some(win) = self.edr_window.as_mut() else {
            return;
        };
        if !win.is_visible() {
            win.close();
            self.edr_window = None;
            self.develop_state.edr_window_open = false;
            return;
        }
        let mut renderer = rs.renderer.write();
        if let Some(pipeline) = renderer.callback_resources.get_mut::<RawrGpuPipeline>()
            && let Err(err) = win.render_frame(
                pipeline,
                &rs.device,
                &rs.queue,
                self.canvas.zoom(),
                self.canvas.pan().into(),
                self.canvas.compare,
                self.canvas.split(),
                self.edr_info.current_headroom.max(2.0),
            )
        {
            tracing::warn!("10-bit XDR/HDR preview render skipped: {err}");
        }
    }

    fn refresh_publish_services(&mut self) {
        match self.catalog.list_publish_services() {
            Ok(mut services) => {
                for svc in &mut services {
                    if let Ok(pending) = self
                        .catalog
                        .count_publish_service_pending_with_sidecars(svc.id)
                    {
                        svc.pending_count = pending;
                    }
                }
                self.library_view_state.publish_services = services;
            }
            Err(e) => self.error = Some(e.to_string()),
        }

        if let CatalogScope::PublishService(id) = self.scope {
            self.library_view_state.active_publish_service_id = Some(id);
            match self.catalog.publish_service_statuses(id) {
                Ok(statuses) => {
                    let mut map = HashMap::with_capacity(statuses.len());
                    let mut pending = 0usize;
                    for (item, status) in statuses {
                        if matches!(
                            status,
                            PublishItemStatus::NewToPublish
                                | PublishItemStatus::ModifiedToRepublish
                        ) {
                            pending += 1;
                        }
                        map.insert(item.photo_path, status);
                    }
                    self.library_view_state.active_publish_statuses = map;
                    self.library_view_state.active_publish_pending_count = pending;
                }
                Err(e) => {
                    self.library_view_state.active_publish_statuses.clear();
                    self.library_view_state.active_publish_pending_count = 0;
                    self.error = Some(e.to_string());
                }
            }
        } else {
            self.library_view_state.active_publish_service_id = None;
            self.library_view_state.active_publish_pending_count = 0;
            self.library_view_state.active_publish_statuses.clear();
        }
    }

    fn publish_service_name(&self, id: i64) -> String {
        self.library_view_state
            .publish_services
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| tr("Publish Service").to_owned())
    }

    fn resolve_target_paths(&self, paths: Vec<PathBuf>) -> Vec<PathBuf> {
        if !paths.is_empty() {
            return paths;
        }
        if !self.selected_paths.is_empty() {
            let mut ordered: Vec<PathBuf> = self
                .entries
                .iter()
                .filter(|e| self.selected_paths.contains(&e.path))
                .map(|e| e.path.clone())
                .collect();
            if ordered.is_empty() {
                ordered = self.selected_paths.iter().cloned().collect();
            }
            return ordered;
        }
        self.selected.iter().cloned().collect()
    }

    fn start_publish_service(&mut self, service_id: i64, ctx: &Context) {
        if self.pending_publish.is_some() {
            self.status_banner = Some(tr("A Publish Service job is already running.").to_owned());
            return;
        }
        let service = match self.catalog.get_publish_service(service_id) {
            Ok(Some(svc)) => svc,
            Ok(None) => {
                self.error = Some(tr("Publish Service no longer exists.").to_owned());
                self.refresh_publish_services();
                return;
            }
            Err(e) => {
                self.error = Some(tr_format!("Could not load Publish Service: {0}", e));
                return;
            }
        };
        let statuses = match self.catalog.publish_service_statuses(service_id) {
            Ok(s) => s,
            Err(e) => {
                self.error = Some(tr_format!("Could not read Publish Service items: {0}", e));
                return;
            }
        };
        let mut to_publish: Vec<PathBuf> = statuses
            .iter()
            .filter(|(_, status)| {
                matches!(
                    status,
                    PublishItemStatus::NewToPublish | PublishItemStatus::ModifiedToRepublish
                )
            })
            .map(|(item, _)| item.photo_path.clone())
            .collect();
        if to_publish.is_empty() {
            to_publish = statuses
                .into_iter()
                .map(|(item, _)| item.photo_path)
                .collect();
        }
        if to_publish.is_empty() {
            self.status_banner = Some(tr_format!(
                "Publish Service \"{0}\" has no photos to publish.",
                service.name
            ));
            return;
        }

        let mut settings = serde_json::from_str::<ExportSettings>(&service.export_settings_json)
            .unwrap_or_default();
        settings.output_dir = service.target_dir.clone();

        let total = to_publish.len();
        self.library_view_state.publish_running = Some((0, total));
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Publishing {0} photo(s) to \"{1}\"...",
            total,
            service.name
        ));

        let (tx, rx) = mpsc::channel();
        self.pending_publish = Some(rx);
        let ai_cache_dir = self.ai_cache_dir.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let thumb_cache = self.catalog.thumbnail_cache().clone();
        let service_name = service.name.clone();
        let ctx_bg = ctx.clone();

        std::thread::spawn(move || {
            let mut errors = Vec::new();
            let mut published_count = 0usize;
            if let Err(e) = std::fs::create_dir_all(&settings.output_dir) {
                errors.push(tr_format!(
                    "Could not create publish directory {0}: {1}",
                    settings.output_dir.display(),
                    e
                ));
                let _ = tx.send(PublishJobMsg::Finished {
                    service_name,
                    published_count: 0,
                    errors,
                });
                ctx_bg.request_repaint();
                return;
            }

            let mut gpu_slot: Option<HeadlessGpu> = None;
            for (idx, photo_path) in to_publish.into_iter().enumerate() {
                let stem = photo_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("photo")
                    .to_owned();
                if let Some((w, h, rgba8)) = render_developed_photo_rgba8_with_gpu(
                    &mut gpu_slot,
                    &photo_path,
                    4096,
                    &ai_cache_dir,
                    &lens_db,
                    &thumb_cache,
                ) {
                    let rgba16_srgb: Vec<u16> = rgba8
                        .into_iter()
                        .map(|v| (u16::from(v) << 8) | u16::from(v))
                        .collect();
                    let buf = RenderedImageBuffer {
                        width: w,
                        height: h,
                        rgba16_srgb,
                    };
                    match export_rendered_image(&buf, &stem, idx + 1, &settings) {
                        Ok(output_path) => {
                            let sidecar = load_sidecar(&photo_path);
                            let recipe_hash = compute_recipe_hash(sidecar.active_recipe());
                            let published_mtime = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map(|d| d.as_secs() as i64)
                                .unwrap_or(0);
                            published_count += 1;
                            let _ = tx.send(PublishJobMsg::PublishedItem {
                                service_id,
                                photo_path,
                                recipe_hash,
                                output_path,
                                published_mtime,
                            });
                        }
                        Err(e) => {
                            errors.push(format!("{stem}: {e}"));
                        }
                    }
                } else {
                    errors.push(tr_format!("{0}: failed to render developed pixels", stem));
                }

                let _ = tx.send(PublishJobMsg::Progress {
                    done: idx + 1,
                    total,
                });
                ctx_bg.request_repaint();
            }

            let _ = tx.send(PublishJobMsg::Finished {
                service_name,
                published_count,
                errors,
            });
            ctx_bg.request_repaint();
        });
    }

    fn open_web_gallery_dialog(&mut self) {
        self.flush_catalog_if_dirty();
        self.web_gallery_dialog.open = true;
        self.web_gallery_dialog.last_error = None;
        if !self.web_gallery_dialog.exporting {
            self.web_gallery_dialog.progress_text = None;
        }
    }

    fn web_gallery_target_count(&self) -> usize {
        if !self.selected_paths.is_empty() {
            let selected = self
                .entries
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .count();
            if selected > 0 {
                return selected;
            }
            let selected_all = self
                .all
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .count();
            if selected_all > 0 {
                return selected_all;
            }
        }
        self.entries.iter().filter(|e| !e.is_video).count()
    }

    fn web_gallery_target_entries(&self) -> Vec<CatalogEntry> {
        if !self.selected_paths.is_empty() {
            let selected: Vec<CatalogEntry> = self
                .entries
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .cloned()
                .collect();
            if !selected.is_empty() {
                return selected;
            }
            let selected_all: Vec<CatalogEntry> = self
                .all
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .cloned()
                .collect();
            if !selected_all.is_empty() {
                return selected_all;
            }
        }
        self.entries
            .iter()
            .filter(|e| !e.is_video)
            .cloned()
            .collect()
    }

    fn build_web_gallery_exif_summary(entry: &CatalogEntry) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(cam) = entry
            .camera_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(cam.to_owned());
        }
        if let Some(lens) = entry
            .lens
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(lens.to_owned());
        }
        if let Some(focal) = entry.focal_mm.filter(|v| v.is_finite() && *v > 0.0) {
            parts.push(format!("{focal:.0}mm"));
        }
        if let Some(ap) = entry.aperture.filter(|v| v.is_finite() && *v > 0.0) {
            parts.push(format!("f/{ap:.1}"));
        }
        if let Some(shutter) = entry
            .shutter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(shutter.to_owned());
        }
        if let Some(iso) = entry.iso.filter(|v| *v > 0) {
            parts.push(format!("ISO {iso}"));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" | "))
        }
    }

    fn start_web_gallery_export(&mut self, ctx: &Context) {
        if self.web_gallery_dialog.exporting || self.web_gallery_export_rx.is_some() {
            return;
        }
        let Some(output_dir) = self
            .web_gallery_dialog
            .output_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty())
        else {
            self.web_gallery_dialog.last_error =
                Some(tr("Please choose an output folder first.").to_owned());
            return;
        };
        let targets = self.web_gallery_target_entries();
        if targets.is_empty() {
            self.web_gallery_dialog.last_error =
                Some(tr("No photos available to export in the current Library scope.").to_owned());
            return;
        }

        let options = self.web_gallery_dialog.options.clone();
        let total = targets.len();
        self.web_gallery_dialog.exporting = true;
        self.web_gallery_dialog.last_error = None;
        self.web_gallery_dialog.progress_text =
            Some(tr_format!("Rendering 0 of {0} photos...", total));

        let (tx, rx) = mpsc::channel();
        self.web_gallery_export_rx = Some(rx);
        let ai_cache_dir = self.ai_cache_dir.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let thumb_cache = self.catalog.thumbnail_cache().clone();
        let ctx_bg = ctx.clone();

        std::thread::spawn(move || {
            let mut gpu_slot: Option<HeadlessGpu> = None;
            let mut photos = Vec::with_capacity(total);
            for (idx, entry) in targets.into_iter().enumerate() {
                let _ = tx.send(WebGalleryJobMsg::Progress(tr_format!(
                    "Rendering photo {0} of {1}: {2}",
                    idx + 1,
                    total,
                    entry.file_name
                )));
                ctx_bg.request_repaint();

                if let Some((width, height, rgba8)) = render_developed_photo_rgba8_with_gpu(
                    &mut gpu_slot,
                    &entry.path,
                    options.full_max_edge,
                    &ai_cache_dir,
                    &lens_db,
                    &thumb_cache,
                ) {
                    let exif_summary = Self::build_web_gallery_exif_summary(&entry);
                    photos.push(WebGalleryPhoto {
                        file_name: entry.file_name,
                        title: entry.title,
                        caption: entry.caption,
                        exif_summary,
                        width,
                        height,
                        rgba8,
                    });
                }
            }

            if photos.is_empty() {
                let _ = tx.send(WebGalleryJobMsg::Done(Err(tr(
                    "Could not render any photos for the web gallery.",
                )
                .to_owned())));
                ctx_bg.request_repaint();
                return;
            }

            let _ = tx.send(WebGalleryJobMsg::Progress(tr_format!(
                "Writing HTML Web Gallery ({0} photos)...",
                photos.len()
            )));
            ctx_bg.request_repaint();

            let count = photos.len();
            let result = export_html_web_gallery(&options, &photos, &output_dir)
                .map(|index_html| (index_html, count))
                .map_err(|e| e.to_string());
            let _ = tx.send(WebGalleryJobMsg::Done(result));
            ctx_bg.request_repaint();
        });
    }

    fn sync_face_model_status(&mut self) {
        let mgr = &self.develop_state.model_manager;
        let yunet = mgr.is_face_model_installed(FaceModelId::YuNetDetector);
        let sface = mgr.is_face_model_installed(FaceModelId::SFaceRecognizer);
        self.people_state.yunet_installed = yunet;
        self.people_state.sface_installed = sface;
        self.people_state.face_engine_label = if !ModelManager::onnx_feature_enabled() {
            "Built-in Heuristic".to_owned()
        } else {
            match (yunet, sface) {
                (true, true) => "ONNX YuNet + SFace".to_owned(),
                (true, false) => "ONNX YuNet".to_owned(),
                (false, true) => "Heuristic + ONNX SFace".to_owned(),
                (false, false) => "Built-in Heuristic".to_owned(),
            }
        };
    }

    fn set_batch_denoise_status(&mut self, status: Option<String>) {
        self.sidebar_state.batch_denoise_status.clone_from(&status);
        self.metadata_panel_state.batch_denoise_status = status;
    }

    fn start_session(&mut self, prefs: AppPreferences, ctx: &Context, initial: Option<PathBuf>) {
        self.include_subfolders = prefs.include_subfolders;
        self.thumb_size = prefs.thumb_size.clamp(140.0, 320.0);
        self.show_metadata_panel = prefs.show_metadata_panel;
        self.develop_state.solo_mode = prefs.solo_mode;
        self.auto_advance = prefs.auto_advance;
        self.show_left_panel = prefs.show_left_panel;
        self.show_right_panel = prefs.show_right_panel;
        self.show_filmstrip = prefs.show_filmstrip;
        match prefs.preferred_ai_tier.as_deref() {
            Some("standard") => {
                self.develop_state.model_manager.preferred_tier = ModelTier::Standard;
            }
            Some("nvidia_cuda") => {
                self.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
            }
            _ => {}
        }
        if let Some(id_str) = prefs.preferred_denoise_model.as_deref()
            && let Some(id) = DenoiseModelId::from_str_opt(id_str)
        {
            self.develop_state.selected_denoise_model = id;
        }
        if let Some(preset_id) = prefs.default_export_preset_id.as_deref() {
            self.export.apply_preset_by_id(preset_id);
        }
        self.prefs = prefs;
        if let Some(path) =
            initial.or_else(|| self.prefs.last_folder.clone().filter(|p| p.is_dir()))
        {
            self.open(path, ctx);
        } else if self
            .config_dir
            .as_deref()
            .is_some_and(AppPreferences::is_first_launch)
        {
            self.mode = WorkspaceMode::Library;
            self.quick_start.show_guide();
        }
    }

    fn sync_preferences_from_state(&mut self) -> bool {
        let mut next = self.prefs.clone();
        if let Some(dir) = self.catalog.active_folder() {
            next.last_folder = Some(dir.to_path_buf());
        }
        next.include_subfolders = self.include_subfolders;
        next.thumb_size = self.thumb_size.clamp(140.0, 320.0);
        next.show_metadata_panel = self.show_metadata_panel;
        next.solo_mode = self.develop_state.solo_mode;
        next.auto_advance = self.auto_advance;
        next.show_left_panel = self.show_left_panel;
        next.show_right_panel = self.show_right_panel;
        next.show_filmstrip = self.show_filmstrip;
        next.preferred_ai_tier = Some(
            match self.develop_state.model_manager.preferred_tier {
                ModelTier::Standard => "standard",
                ModelTier::NvidiaCuda => "nvidia_cuda",
            }
            .to_owned(),
        );
        next.preferred_denoise_model = Some(
            self.develop_state
                .selected_denoise_model
                .as_str()
                .to_owned(),
        );
        next.default_export_preset_id = self.export.active_preset_id.clone();
        let changed = next != self.prefs;
        self.prefs = next;
        changed
    }

    fn save_preferences(&mut self) {
        self.sync_preferences_from_state();
        if let Some(config_dir) = &self.config_dir
            && let Err(e) = self.prefs.save(config_dir)
        {
            tracing::warn!("Failed to persist preferences: {e}");
        }
    }

    fn reload_presets(&mut self) {
        self.develop_state.presets = rawr_core::all_presets(&self.presets_dir);
        self.develop_state.user_adaptive_presets =
            rawr_core::load_user_adaptive_presets(&self.presets_dir);
        self.sync_preset_name_lists();
    }

    fn sync_preset_name_lists(&mut self) {
        let names: Vec<String> = self
            .develop_state
            .presets
            .iter()
            .map(|p| p.name.clone())
            .collect();
        self.library_view_state
            .available_preset_names
            .clone_from(&names);
        self.tether_state.available_preset_names = names;
    }

    fn reload_metadata_presets(&mut self) {
        let mut presets = rawr_core::builtin_metadata_presets();
        let user_dir = self.data_dir.join("metadata_presets");
        presets.extend(rawr_core::load_user_metadata_presets(&user_dir));
        self.library_view_state.metadata_presets = presets;
    }

    fn print_templates_path(&self) -> PathBuf {
        self.data_dir.join("print_templates.json")
    }

    fn load_print_templates(&mut self) {
        let path = self.print_templates_path();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            match serde_json::from_str::<Vec<PrintTemplate>>(&raw) {
                Ok(templates) => {
                    self.print_state.saved_templates = templates;
                }
                Err(e) => {
                    tracing::warn!("Could not parse print templates at {}: {e}", path.display());
                }
            }
        }
    }

    fn save_print_templates(&mut self) -> Result<(), String> {
        let path = self.print_templates_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| tr_format!("Failed to create data directory: {0}", e))?;
        }
        let json = serde_json::to_string_pretty(&self.print_state.saved_templates)
            .map_err(|e| tr_format!("Failed to serialize print templates: {0}", e))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)
            .map_err(|e| tr_format!("Failed to write temp print templates: {0}", e))?;
        if let Err(rename_err) = std::fs::rename(&tmp, &path) {
            if path.exists() {
                std::fs::remove_file(&path)
                    .map_err(|e| tr_format!("Failed to replace print templates: {0}", e))?;
                std::fs::rename(&tmp, &path)
                    .map_err(|e| tr_format!("Failed to finalize print templates: {0}", e))?;
            } else {
                let _ = std::fs::remove_file(&tmp);
                return Err(tr_format!(
                    "Failed to save print templates: {0}",
                    rename_err
                ));
            }
        }
        Ok(())
    }

    fn default_folder_scope(&self) -> CatalogScope {
        if let Some(dir) = self.catalog.active_folder() {
            if self.include_subfolders {
                CatalogScope::FolderRecursive(dir.to_path_buf())
            } else {
                CatalogScope::Folder(dir.to_path_buf())
            }
        } else {
            CatalogScope::AllPhotos
        }
    }

    fn refresh(&mut self) {
        match self.catalog.list_albums() {
            Ok(albums) => self.albums = albums,
            Err(e) => self.error = Some(e.to_string()),
        }
        match self.catalog.list_smart_collections() {
            Ok(smart_collections) => self.smart_collections = smart_collections,
            Err(e) => self.error = Some(e.to_string()),
        }
        self.people = self.catalog.list_people().unwrap_or_default();
        match self.catalog.count_all_photos() {
            Ok(count) => self.all_indexed_count = count,
            Err(e) => self.error = Some(e.to_string()),
        }
        self.library_view_state.quick_collection_count =
            self.catalog.quick_collection_count().unwrap_or(0);
        match self.catalog.query_facets(&self.scope) {
            Ok(facets) => self.facets = facets,
            Err(e) => self.error = Some(e.to_string()),
        }
        let all_filter = CatalogFilter {
            collapse_stacks: false,
            ..Default::default()
        };
        match self.catalog.query_scope(&self.scope, &all_filter) {
            Ok(all) => self.all = all,
            Err(e) => self.error = Some(e.to_string()),
        }
        self.keyword_tree = build_keyword_tree(&self.all);
        self.filter_entries();
        self.refresh_publish_services();
        self.catalog_dirty = false;
    }

    fn filter_entries(&mut self) {
        match self.catalog.query_scope(&self.scope, &self.filter) {
            Ok(entries) => self.entries = entries,
            Err(e) => self.error = Some(e.to_string()),
        }
        let visible_paths: HashSet<&Path> = self.entries.iter().map(|e| e.path.as_path()).collect();
        self.selected_paths
            .retain(|p| visible_paths.contains(p.as_path()));
        if self.selected_paths.is_empty()
            && let Some(sel) = &self.selected
            && visible_paths.contains(sel.as_path())
        {
            self.selected_paths.insert(sel.clone());
        }
    }

    fn flush_catalog_if_dirty(&mut self) {
        if self.catalog_dirty {
            self.refresh();
        }
    }

    fn bump_scope_session(&mut self) -> u64 {
        self.scope_session_id = self.scope_session_id.wrapping_add(1).max(1);
        self.pending_face_scan = None;
        self.pending_focus_cull = None;
        self.pending_duplicate_scan = None;
        self.pending_fs_rescan = None;
        self.people_state.scanning = false;
        self.scope_session_id
    }

    fn set_scope(&mut self, scope: CatalogScope) {
        self.scope = scope;
        self.bump_scope_session();
    }

    fn open(&mut self, path: PathBuf, ctx: &Context) {
        self.quick_start.open = false;
        self.last_ctx = Some(ctx.clone());
        let folder = path.is_dir();
        let dir = if folder {
            path.clone()
        } else {
            path.parent().unwrap_or(Path::new(".")).to_path_buf()
        };
        if let Err(e) = self.catalog.open_folder(dir.clone()) {
            self.error = Some(e.to_string());
            return;
        }
        self.bump_scope_session();
        self.scope = if self.include_subfolders {
            CatalogScope::FolderRecursive(dir.clone())
        } else {
            CatalogScope::Folder(dir.clone())
        };
        self.subfolders = CatalogService::list_subfolders(&dir);
        if !self.library_view_state.filter_locked {
            self.filter = CatalogFilter::default();
        }
        self.clear_active_preset();
        self.thumbs.clear();
        self.candidate = None;
        self.survey_paths.clear();
        self.refresh();
        self.mode = if folder {
            WorkspaceMode::Library
        } else {
            WorkspaceMode::Develop
        };
        self.select(
            if folder {
                self.entries.first().map(|e| e.path.clone())
            } else {
                Some(path)
            },
            ctx,
        );
        if self.include_subfolders {
            self.status_banner = Some(tr("Scanning subfolders...").to_owned());
            self.spawn_fs_rescan(
                dir,
                true,
                FsRescanKind::Subfolders {
                    select_if_missing: folder,
                },
                ctx,
            );
        }
        self.save_preferences();
    }

    fn pick(&mut self, folder: bool, ctx: &Context) {
        let dlg = rfd::FileDialog::new();
        let picked = if folder {
            dlg.set_title(tr("Open photo folder")).pick_folder()
        } else {
            dlg.set_title(tr("Open RAW or photo"))
                .add_filter(
                    tr("Photos"),
                    &[RAW_EXTENSIONS, STANDARD_EXTENSIONS].concat(),
                )
                .add_filter(tr("Camera RAW"), RAW_EXTENSIONS)
                .add_filter(tr("Standard images"), STANDARD_EXTENSIONS)
                .pick_file()
        };
        if let Some(p) = picked {
            self.open(p, ctx);
        }
    }

    fn select(&mut self, path: Option<PathBuf>, ctx: &Context) {
        self.clear_active_preset();
        self.selected_paths.clear();
        if let Some(p) = &path {
            self.selected_paths.insert(p.clone());
        }
        self.set_active_photo(path, ctx);
    }

    fn bump_photo_session(&mut self) -> u64 {
        self.photo_session_id = self.photo_session_id.wrapping_add(1).max(1);
        self.photo_session_id
    }

    fn cancel_active_photo_async_jobs(&mut self) {
        self.pending = None;
        self.pending_ai_cache_load = None;
        self.pending_people_scan = None;
        self.pending_merge = None;
        self.compose_ai_rx = None;
        if let Some(job) = self.pending_gen_fill.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        self.compose.gen_fill_running = false;
        self.compose.gen_fill_progress = None;
        self.pending_compose_psd_import = None;
        if let Some(job) = self.pending_ai.take()
            && let Some(flag) = &job.cancel_flag
        {
            flag.store(true, Ordering::Release);
        }
        self.develop_state.ai_busy_label = None;
        self.develop_state.ai_can_cancel = false;
    }

    fn set_active_photo(&mut self, path: Option<PathBuf>, ctx: &Context) {
        self.persist_sidecar_if_dirty();
        self.autosave_compose_if_dirty();
        self.compose.clear_session_buffers();
        self.bump_photo_session();
        // Dropping receivers + bumping photo_session_id makes late results harmless.
        self.cancel_active_photo_async_jobs();
        self.speed_edit.reset_active();
        self.tat_sample_cache = None;
        self.tat_drag_rgb = None;
        self.decoded = None;
        self.raw_original_decoded = None;
        self.lens_blur_depth = None;
        self.develop_state.has_lens_blur_depth = false;
        self.error = None;
        self.selected = path;
        self.sidecar = self
            .selected
            .as_deref()
            .map(load_sidecar)
            .unwrap_or_default();
        self.canvas.reset();
        self.active_object_prompt_mask_id = None;
        self.develop_state.new_snapshot_name.clear();
        self.bump_compose_base_revision();
        self.reset_version();
        self.ensure_decode(ctx);
    }

    fn ordered_selected_paths(&self) -> Vec<PathBuf> {
        let mut out = Vec::with_capacity(self.selected_paths.len());
        let mut seen = HashSet::with_capacity(self.selected_paths.len());
        for entry in &self.entries {
            if self.selected_paths.contains(&entry.path) && seen.insert(entry.path.clone()) {
                out.push(entry.path.clone());
            }
        }
        for entry in &self.all {
            if self.selected_paths.contains(&entry.path) && seen.insert(entry.path.clone()) {
                out.push(entry.path.clone());
            }
        }
        if out.len() < self.selected_paths.len() {
            let mut rem: Vec<PathBuf> = self
                .selected_paths
                .iter()
                .filter(|p| !seen.contains(*p))
                .cloned()
                .collect();
            rem.sort();
            out.extend(rem);
        }
        out
    }

    fn seed_survey_paths(&mut self) {
        let all_paths: HashSet<&Path> = self.all.iter().map(|e| e.path.as_path()).collect();
        self.survey_paths
            .retain(|p| all_paths.contains(p.as_path()));
        if self.survey_paths.is_empty() {
            let selected = self.ordered_selected_paths();
            if selected.len() >= 2 {
                self.survey_paths = selected.into_iter().take(9).collect();
            } else {
                self.survey_paths = self
                    .entries
                    .iter()
                    .take(4)
                    .map(|e| e.path.clone())
                    .collect();
            }
        }
    }

    fn reset_history(&mut self, initial: EditRecipe, label: impl Into<String>) {
        self.history.reset(initial);
        self.history_labels.clear();
        self.history_labels.push(label.into());
    }

    fn push_history_with_label(&mut self, next: EditRecipe, label: String) {
        if self.history.current() == &next {
            return;
        }
        let cursor = self.history.cursor();
        self.history.push(next);
        self.history_labels.truncate(cursor + 1);
        self.history_labels.push(label);
        if self.history_labels.len() > MAX_HISTORY_ENTRIES {
            let overflow = self.history_labels.len() - MAX_HISTORY_ENTRIES;
            self.history_labels.drain(0..overflow);
        }
        debug_assert_eq!(self.history.entries().len(), self.history_labels.len());
    }

    fn clear_active_preset(&mut self) {
        self.active_preset_base = None;
        self.develop_state.active_preset_id = None;
        self.develop_state.preset_amount = 1.0;
    }

    fn reset_version(&mut self) {
        self.bump_photo_session();
        self.pending_ai_cache_load = None;
        self.pending_people_scan = None;
        self.pending_merge = None;
        self.compose_ai_rx = None;
        if let Some(job) = self.pending_gen_fill.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        self.compose.gen_fill_running = false;
        self.compose.gen_fill_progress = None;
        self.pending_compose_psd_import = None;
        if let Some(job) = self.pending_ai.take()
            && let Some(flag) = &job.cancel_flag
        {
            flag.store(true, Ordering::Release);
        }
        self.develop_state.ai_busy_label = None;
        self.develop_state.ai_can_cancel = false;
        self.clear_active_preset();
        self.develop_state.detected_people.clear();
        self.develop_state.selected_person = None;
        self.develop_state.hovered_person = None;
        self.develop_state.people_scanned_for_photo = false;
        self.develop_state.suite_amount = 1.0;
        self.pending_auto_update_ai_masks = false;
        self.recipe = self.sidecar.active_recipe().clone();
        self.reset_history(self.recipe.clone(), tr("Initial Open"));
        self.reset_tool();
        self.gpu_dirty = true;
        self.bump_compose_base_revision();
    }

    fn bump_compose_base_revision(&mut self) {
        self.compose_base_revision = self.compose_base_revision.wrapping_add(1).max(1);
        self.compose.invalidate_base_revision();
    }

    fn reset_tool(&mut self) {
        self.canvas.tool = ActiveCanvasTool::PanZoom;
        self.tat_drag_rgb = None;
        self.develop_state.selected_mask = None;
        self.develop_state.hover_preview_preset = None;
        self.overlays.selected_mask_overlay = None;
    }

    fn set_mode(&mut self, mode: WorkspaceMode, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        if self.mode != mode {
            let leaving_compose = self.mode == WorkspaceMode::Compose;
            self.commit();
            self.speed_edit.reset_active();
            self.mode = mode;
            self.reset_tool();
            self.gpu_dirty = true;
            if leaving_compose {
                self.autosave_compose_if_dirty();
                self.compose.release_gpu_resources();
                self.compose.status_note = Some(tr("Released Compose GPU memory").to_owned());
                self.status_banner = Some(tr("Released Compose GPU memory").to_owned());
            }
        }
        if !matches!(mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
            self.flush_catalog_if_dirty();
        }
        if mode == WorkspaceMode::Compare && self.candidate.is_none() {
            self.candidate = self
                .entries
                .iter()
                .find(|e| Some(&e.path) != self.selected.as_ref())
                .map(|e| e.path.clone());
        }
        if mode == WorkspaceMode::Survey {
            self.seed_survey_paths();
        }
        self.ensure_decode(ctx);
    }

    fn step(&mut self, forward: bool, ctx: &Context) {
        let index = self
            .entries
            .iter()
            .position(|e| Some(&e.path) == self.selected.as_ref());
        let next = match index {
            Some(i) if forward => i + 1,
            Some(i) => i.saturating_sub(1),
            None if forward => 0,
            None => self.entries.len().saturating_sub(1),
        };
        if let Some(entry) = self.entries.get(next)
            && index != Some(next)
        {
            let path = entry.path.clone();
            self.commit();
            self.select(Some(path), ctx);
        }
    }

    fn ensure_decode(&mut self, ctx: &Context) {
        if !matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose)
            || self.decoded.is_some()
            || self.pending.is_some()
        {
            return;
        }
        let Some(path) = self.selected.clone() else {
            return;
        };
        let is_video = self
            .entries
            .iter()
            .find(|e| e.path == path)
            .or_else(|| self.all.iter().find(|e| e.path == path))
            .is_some_and(|e| e.is_video);
        if is_video {
            return;
        }
        if let Some(img) = self.catalog.prefetcher().get(&path) {
            self.accept_decoded_source(img, None, false, ctx);
        } else {
            let decode_target = match self.catalog.resolve_editable_path(&path) {
                Some((resolved, true)) => {
                    self.status_banner = Some(tr("Editing offline Smart Preview").into());
                    resolved
                }
                Some((resolved, false)) => resolved,
                None => path,
            };
            self.decode(Some(decode_target), ctx);
        }
    }

    fn test_raw(&mut self, ctx: &Context) {
        self.mode = WorkspaceMode::Develop;
        self.select(None, ctx);
        self.decode(None, ctx);
    }

    fn decode(&mut self, path: Option<PathBuf>, ctx: &Context) {
        let (tx, rx) = mpsc::channel();
        self.pending = Some((self.photo_session_id, rx));
        let ai_specs = self.enabled_ai_layer_specs();
        let ctx = ctx.clone();
        rayon::spawn(move || {
            let result = match path {
                Some(p) => DecodeChain::new()
                    .decode_path(&p)
                    .map_err(|e| e.to_string()),
                None => Ok(generate_synthetic_bayer_raw(3000, 2000)),
            };
            let bundle = result.map(|img| {
                let raw_image = Arc::new(img);
                let active_ai_layer = load_first_ai_layer_from_specs(&ai_specs);
                DecodedPhotoBundle {
                    raw_image,
                    active_ai_layer,
                }
            });
            let _ = tx.send(bundle);
            ctx.request_repaint();
        });
    }

    fn spawn_fs_rescan(
        &mut self,
        dir: PathBuf,
        include_subfolders: bool,
        kind: FsRescanKind,
        ctx: &Context,
    ) {
        let cache_root = self.catalog.cache_root().to_path_buf();
        let scope_sid = self.scope_session_id;
        let (tx, rx) = mpsc::channel();
        self.pending_fs_rescan = Some((scope_sid, rx));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let outcome = match kind {
                FsRescanKind::SyncFolder => FsRescanOutcome::Sync(
                    CatalogService::new(&cache_root)
                        .and_then(|svc| svc.sync_folder(&dir))
                        .map_err(|e| e.to_string()),
                ),
                FsRescanKind::Watcher | FsRescanKind::Subfolders { .. } => FsRescanOutcome::Scan(
                    CatalogService::new(&cache_root)
                        .and_then(|svc| {
                            if include_subfolders {
                                svc.scan_folder_recursive(&dir)
                            } else {
                                svc.scan_folder(&dir)
                            }
                        })
                        .map_err(|e| e.to_string()),
                ),
            };
            let subfolders = CatalogService::list_subfolders(&dir);
            let _ = tx.send(FsRescanResult {
                dir,
                subfolders,
                kind,
                outcome,
            });
            ctx_bg.request_repaint();
        });
    }

    fn poll(&mut self, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        if !self.fs_wake_registered {
            let ctx_wake = ctx.clone();
            self.catalog.set_fs_wake_callback(Some(Arc::new(move || {
                ctx_wake.request_repaint();
            })));
            self.fs_wake_registered = true;
        }
        for path in crate::macos_open::take_pending_paths() {
            self.open(path, ctx);
        }
        for cmd in crate::macos_menu::take_pending_commands() {
            self.handle_mac_menu_command(cmd, ctx);
        }
        self.thumbs.poll_uploads(ctx);
        if let Some(done) = self.import_dialog.poll(ctx) {
            self.handle_import_completion(done, ctx);
        }
        if self.pending_fs_rescan.is_none()
            && self.pending_bulk_edit.is_none()
            && let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf)
            && self.catalog.take_fs_dirty()
        {
            let include_subfolders = self.include_subfolders;
            self.spawn_fs_rescan(dir, include_subfolders, FsRescanKind::Watcher, ctx);
        }
        let mut fs_rescan_done: Option<(u64, FsRescanResult)> = None;
        if let Some((sid, rx)) = &self.pending_fs_rescan {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => fs_rescan_done = Some((sid, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_fs_rescan = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, done)) = fs_rescan_done {
            self.pending_fs_rescan = None;
            if sid == self.scope_session_id
                && self.catalog.active_folder() == Some(done.dir.as_path())
            {
                match done.outcome {
                    FsRescanOutcome::Scan(scan_result) => {
                        match scan_result {
                            Ok(count) => {
                                if matches!(done.kind, FsRescanKind::Subfolders { .. }) {
                                    self.error = None;
                                    self.status_banner = Some(tr_format!(
                                        "Scanned {0} photo(s) including subfolders.",
                                        count
                                    ));
                                }
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "Background folder rescan failed for {}: {e}",
                                    done.dir.display()
                                );
                                self.error = Some(e);
                            }
                        }
                        self.subfolders = done.subfolders;
                        self.refresh();
                        if matches!(
                            done.kind,
                            FsRescanKind::Subfolders {
                                select_if_missing: true
                            }
                        ) && !self
                            .entries
                            .iter()
                            .any(|e| Some(&e.path) == self.selected.as_ref())
                        {
                            self.select(self.entries.first().map(|e| e.path.clone()), ctx);
                        }
                    }
                    FsRescanOutcome::Sync(sync_result) => match sync_result {
                        Ok(report) => {
                            self.subfolders = done.subfolders;
                            self.refresh();
                            self.error = None;
                            self.status_banner = Some(tr_format!(
                                "Synced folder: {0} added, {1} removed ({2} total).",
                                report.added,
                                report.removed,
                                report.total
                            ));
                        }
                        Err(e) => {
                            self.error = Some(tr_format!("Folder sync failed: {0}", e));
                        }
                    },
                }
            }
        }
        if self.tether_state.active {
            ctx.request_repaint_after(Duration::from_millis(500));
            let mut incoming = Vec::new();
            if let Some(rx) = &self.tether_rx {
                while let Ok(p) = rx.try_recv() {
                    incoming.push(p);
                }
            }
            for p in incoming {
                self.ingest_tether_capture(p, ctx);
            }
        }
        if let Some((session_id, rx)) = &self.pending {
            let sid = *session_id;
            match rx.try_recv() {
                Ok(Ok(bundle)) => {
                    self.pending = None;
                    if sid == self.photo_session_id {
                        let ai_already_resolved = bundle.active_ai_layer.is_some()
                            || self.enabled_ai_layer_specs().is_empty();
                        self.accept_decoded_source(
                            bundle.raw_image,
                            bundle.active_ai_layer,
                            ai_already_resolved,
                            ctx,
                        );
                    }
                }
                Ok(Err(e)) => {
                    self.pending = None;
                    if sid == self.photo_session_id {
                        self.error = Some(e);
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending = None;
                    if sid == self.photo_session_id {
                        self.error = Some(tr("Decoder stopped unexpectedly").into());
                    }
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        let mut ai_cache_load_done: Option<(u64, Option<PathBuf>, AiCacheLoadOutcome)> = None;
        if let Some(job) = &self.pending_ai_cache_load {
            match job.rx.try_recv() {
                Ok(outcome) => {
                    ai_cache_load_done = Some((job.session_id, job.target_path.clone(), outcome));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_ai_cache_load = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, target_path, outcome)) = ai_cache_load_done {
            self.pending_ai_cache_load = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome.toggled_kind {
                    Some(kind) => match outcome.result {
                        Ok(preloaded) => {
                            self.set_ai_layer_enabled_flag(kind, true);
                            self.persist();
                            self.apply_resolved_ai_layer_with_preloaded(preloaded);
                            self.error = None;
                            self.status_banner =
                                Some(tr_format!("{0} layer enabled.", tr(kind.label())));
                        }
                        Err(e) => {
                            self.set_ai_layer_enabled_flag(kind, false);
                            self.persist();
                            self.request_resolve_active_ai_layer(ctx);
                            self.error = Some(tr_format!(
                                "Cached {0} layer unavailable: {1}",
                                tr(kind.label()),
                                e
                            ));
                        }
                    },
                    None => match outcome.result {
                        Ok(Some((kind, img))) => {
                            self.apply_resolved_ai_layer_with_preloaded(Some((kind, img)));
                        }
                        Ok(None) => {
                            if let Some(orig) = self.raw_original_decoded.clone() {
                                self.decoded = Some(orig);
                                self.bump_compose_base_revision();
                                self.render_image(true);
                            }
                        }
                        Err(e) => {
                            tracing::warn!("Background AI cache layer load failed: {e}");
                        }
                    },
                }
            }
        }
        let mut bulk_edit_done: Option<(u64, BulkEditOutcome)> = None;
        if let Some((sid, rx)) = &self.pending_bulk_edit {
            let sid = *sid;
            match rx.try_recv() {
                Ok(outcome) => bulk_edit_done = Some((sid, outcome)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_bulk_edit = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = bulk_edit_done {
            self.pending_bulk_edit = None;
            if sid == self.scope_session_id {
                let _ = self.catalog.take_fs_dirty();
                if let Some(sel) = self.selected.clone()
                    && outcome.modified_paths.iter().any(|p| p == &sel)
                    && self.sidecar.active_recipe() == &self.recipe
                {
                    let reloaded = load_sidecar(&sel);
                    let recipe_changed = reloaded.active_recipe() != &self.recipe;
                    self.sidecar = reloaded;
                    if recipe_changed {
                        self.recipe = self.sidecar.active_recipe().clone();
                        self.push_history_with_label(
                            self.recipe.clone(),
                            tr("Bulk Update").to_owned(),
                        );
                        self.gpu_dirty = true;
                        self.bump_compose_base_revision();
                    }
                }
                self.refresh();
                if let Some(err) = outcome.first_error {
                    self.error = Some(err);
                }
                self.status_banner = Some(outcome.summary);
            } else {
                ctx.request_repaint();
            }
        }
        let mut finished_ai: Option<FinishedAiOutcome> = None;
        if let Some(job) = &mut self.pending_ai {
            let sid = job.session_id;
            let target_path = job.target_path.clone();
            loop {
                match job.rx.try_recv() {
                    Ok(AiJobMsg::Progress(label)) => {
                        job.label = label;
                    }
                    Ok(AiJobMsg::Cancelled) => {
                        finished_ai = Some((sid, target_path, Ok(None)));
                        break;
                    }
                    Ok(AiJobMsg::Done(Ok(result))) => {
                        finished_ai = Some((sid, target_path, Ok(Some(result))));
                        break;
                    }
                    Ok(AiJobMsg::Done(Err(e))) => {
                        finished_ai = Some((sid, target_path, Err(e)));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        finished_ai = Some((
                            sid,
                            target_path,
                            Err(tr("AI worker stopped unexpectedly").into()),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some((sid, target_path, outcome)) = finished_ai {
            self.pending_ai = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome {
                    Ok(None) => {
                        self.error = None;
                        self.status_banner = Some(tr("AI Denoise cancelled.").to_owned());
                    }
                    Ok(Some(AiJobResult::Mask {
                        generated,
                        custom_name,
                        source,
                        replace_mask_id,
                    })) => {
                        self.apply_generated_ai_mask_with_source(
                            generated,
                            custom_name.as_deref(),
                            source,
                            replace_mask_id.as_deref(),
                        );
                    }
                    Ok(Some(AiJobResult::AutoRetouchBatch {
                        preset_name,
                        replace_group,
                        masks,
                        skipped_empty,
                        engine_label,
                        elapsed_ms,
                    })) => {
                        self.apply_auto_retouch_batch(
                            &preset_name,
                            replace_group.as_deref(),
                            masks,
                            &skipped_empty,
                            &engine_label,
                            elapsed_ms,
                        );
                    }
                    Ok(Some(AiJobResult::DetectedPeople { people, silent })) => {
                        self.apply_detected_portrait_people(people, silent, ctx);
                    }
                    Ok(Some(AiJobResult::RecomputedMasks {
                        updates,
                        elapsed_ms,
                    })) => {
                        self.apply_recomputed_ai_masks(updates, elapsed_ms);
                    }
                    Ok(Some(AiJobResult::AutoBlemishSpots { spots, elapsed_ms })) => {
                        self.apply_auto_blemish_spots(spots, elapsed_ms);
                    }
                    Ok(Some(AiJobResult::Denoise {
                        image: denoised,
                        cache_file,
                        strength,
                    })) => {
                        self.pending_ai_cache_load = None;
                        let backend = denoised.metadata.decoder_backend.clone();
                        if let Some(fname) = cache_file {
                            self.sidecar.ai_enhance.denoise_cache_file = Some(fname);
                            self.sidecar.ai_enhance.denoise_model = Some(backend.clone());
                            self.sidecar.ai_enhance.denoise_strength = strength;
                            self.sidecar.ai_enhance.denoise_enabled = true;
                            self.persist();
                        }
                        self.decoded = Some(denoised);
                        self.bump_compose_base_revision();
                        self.render_image(true);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "AI Denoise complete ({0})",
                            display_engine(&backend)
                        ));
                    }
                    Ok(Some(AiJobResult::LensBlurDepth(generated))) => {
                        self.apply_lens_blur_depth(generated);
                    }
                    Ok(Some(AiJobResult::Inpainted {
                        image: inpainted,
                        cache_file,
                    })) => {
                        self.pending_ai_cache_load = None;
                        let backend = inpainted.metadata.decoder_backend.clone();
                        if let Some(fname) = cache_file {
                            self.sidecar.ai_enhance.remove_cache_file = Some(fname);
                            self.sidecar.ai_enhance.remove_enabled = true;
                            self.persist();
                        }
                        self.decoded = Some(inpainted);
                        self.bump_compose_base_revision();
                        self.render_image(true);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "AI Object Removal complete ({0})",
                            display_engine(&backend)
                        ));
                    }
                    Ok(Some(AiJobResult::ReflectionsRemoved {
                        image: cleaned,
                        cache_file,
                    })) => {
                        self.pending_ai_cache_load = None;
                        if let Some(fname) = cache_file {
                            self.sidecar.ai_enhance.remove_cache_file = Some(fname);
                            self.sidecar.ai_enhance.remove_enabled = true;
                            self.persist();
                        }
                        self.decoded = Some(cleaned);
                        self.bump_compose_base_revision();
                        self.render_image(true);
                        self.error = None;
                        self.status_banner =
                            Some(tr("Removed window/glass reflections.").to_owned());
                    }
                    Ok(Some(AiJobResult::BgPeopleRemoved(None))) => {
                        self.error = None;
                        self.status_banner =
                            Some(tr("No background people detected to remove").to_owned());
                    }
                    Ok(Some(AiJobResult::BgPeopleRemoved(Some((cleaned, count, cache_file))))) => {
                        self.pending_ai_cache_load = None;
                        if let Some(fname) = cache_file {
                            self.sidecar.ai_enhance.remove_cache_file = Some(fname);
                            self.sidecar.ai_enhance.remove_enabled = true;
                            self.persist();
                        }
                        self.decoded = Some(cleaned);
                        self.bump_compose_base_revision();
                        self.render_image(true);
                        self.error = None;
                        self.status_banner =
                            Some(tr_format!("Removed {0} background person(s)", count));
                    }
                    Ok(Some(AiJobResult::SuperRes {
                        image: upscaled,
                        engine_label,
                        cache_file,
                    })) => {
                        self.pending_ai_cache_load = None;
                        let (w, h) = (upscaled.width, upscaled.height);
                        if let Some(fname) = cache_file {
                            self.sidecar.ai_enhance.super_res_cache_file = Some(fname);
                            self.sidecar.ai_enhance.super_res_enabled = true;
                            self.persist();
                        }
                        self.decoded = Some(upscaled);
                        self.bump_compose_base_revision();
                        self.render_image(true);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Super Resolution 2x complete ({0}x{1}, {2})",
                            w,
                            h,
                            display_engine(&engine_label)
                        ));
                    }
                    Err(e) => {
                        self.error = Some(e);
                    }
                }
            }
        }
        let mut people_scan_done: Option<(u64, Option<PathBuf>, Vec<rawr_ai::DetectedPerson>)> =
            None;
        if let Some((sid, target_path, rx)) = &self.pending_people_scan {
            match rx.try_recv() {
                Ok(people) => {
                    people_scan_done = Some((*sid, target_path.clone(), people));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_people_scan = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some((sid, target_path, people)) = people_scan_done {
            self.pending_people_scan = None;
            if sid == self.photo_session_id && target_path == self.selected {
                self.apply_detected_portrait_people(people, true, ctx);
            }
        }
        if self.pending_auto_update_ai_masks && self.pending_ai.is_none() {
            self.pending_auto_update_ai_masks = false;
            self.start_update_stale_ai_masks(ctx);
        }
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = self
            .pending_ai
            .as_ref()
            .is_some_and(|j| j.cancel_flag.is_some());
        let mut finished_download: Option<(ModelDownloadTarget, Result<PathBuf, AiError>)> = None;
        if let Some(dl) = &self.pending_download {
            loop {
                match dl.rx.try_recv() {
                    Ok(ModelDownloadMsg::Progress(progress)) => {
                        self.develop_state.active_download = Some(progress);
                    }
                    Ok(ModelDownloadMsg::GenFillProgress(progress)) => {
                        self.develop_state.active_download = Some(DownloadProgress {
                            kind: AiModelKind::ObjectRemove,
                            tier: ModelTier::Standard,
                            denoise_model: None,
                            bytes_downloaded: progress.bytes_downloaded,
                            total_bytes: progress.total_bytes,
                        });
                        self.gen_fill_download_progress = Some(progress);
                    }
                    Ok(ModelDownloadMsg::Done(result)) => {
                        finished_download = Some((dl.target, result));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        finished_download = Some((
                            dl.target,
                            Err(AiError::Http(
                                tr("Model download worker stopped unexpectedly").into(),
                            )),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some((target, result)) = finished_download {
            self.pending_download = None;
            self.develop_state.active_download = None;
            self.gen_fill_download_progress = None;
            self.finish_model_download(target, result, ctx);
        }
        let mut merge_done: Option<(u64, DecodeResult)> = None;
        if let Some(job) = &self.pending_merge {
            match job.rx.try_recv() {
                Ok(res) => merge_done = Some((job.session_id, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    merge_done = Some((
                        job.session_id,
                        Err(tr("Merge worker stopped unexpectedly").into()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, res)) = merge_done {
            self.pending_merge = None;
            if sid == self.photo_session_id {
                match res {
                    Ok(merged) => self.open_in_memory_develop(merged),
                    Err(e) => self.error = Some(e),
                }
            }
        }
        if let Some(rx) = &self.focus_stack_rx {
            match rx.try_recv() {
                Ok(Ok(out_path)) => {
                    self.focus_stack_rx = None;
                    if let Err(e) = self.catalog.index_paths(std::slice::from_ref(&out_path)) {
                        tracing::warn!(
                            "Failed to index Focus Stack output {}: {e}",
                            out_path.display()
                        );
                        self.error =
                            Some(tr_format!("Focus Stack saved, but indexing failed: {0}", e));
                    } else {
                        self.error = None;
                    }
                    self.refresh();
                    if !matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
                        self.set_mode(WorkspaceMode::Develop, ctx);
                    }
                    self.select(Some(out_path.clone()), ctx);
                    let name = out_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| out_path.display().to_string());
                    self.status_banner = Some(tr_format!("Focus Stack saved & opened: {0}", name));
                }
                Ok(Err(e)) => {
                    self.focus_stack_rx = None;
                    self.error = Some(e);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.focus_stack_rx = None;
                    self.error = Some(tr("Focus Stack worker stopped unexpectedly").into());
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        let mut compose_ai_done: Option<(
            u64,
            Option<PathBuf>,
            Result<ComposeAiTaskResult, String>,
        )> = None;
        if let Some((sid, target_path, rx)) = &self.compose_ai_rx {
            match rx.try_recv() {
                Ok(res) => compose_ai_done = Some((*sid, target_path.clone(), Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    compose_ai_done = Some((
                        *sid,
                        target_path.clone(),
                        Err(tr("Compose AI mask worker stopped unexpectedly").into()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, target_path, outcome)) = compose_ai_done {
            self.compose_ai_rx = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome {
                    Ok(ComposeAiTaskResult::LayerMask {
                        layer_id,
                        kind,
                        mask,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose.attach_mask_to_layer(&layer_id, mask);
                        let msg = tr_format!(
                            "Attached {0} mask in {1} ms ({2})",
                            tr(kind.label()),
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(ComposeAiTaskResult::SkyReplacement {
                        preset,
                        mask,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose.add_sky_replacement_layer(preset, mask);
                        let msg = tr_format!(
                            "AI Sky '{0}' applied in {1} ms ({2})",
                            tr(preset.label()),
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(ComposeAiTaskResult::AiSelection {
                        kind,
                        mask,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose.apply_ai_selection(mask, kind);
                        let msg = tr_format!(
                            "{0} selection ready in {1} ms ({2})",
                            tr(kind.label()),
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(ComposeAiTaskResult::ContentAwareFill {
                        width,
                        height,
                        filled_rgba8,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose
                            .apply_content_aware_fill_result(filled_rgba8, width, height);
                        let msg = tr_format!(
                            "Content-Aware Fill applied in {0} ms ({1})",
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Err(e) => {
                        self.error = Some(e);
                    }
                }
            }
        }
        type GenFillDone = (
            u64,
            Option<PathBuf>,
            Result<Option<ComposeGenFillOutcome>, String>,
        );
        let mut gen_fill_done: Option<GenFillDone> = None;
        if let Some(job) = &self.pending_gen_fill {
            loop {
                match job.rx.try_recv() {
                    Ok(ComposeGenFillMsg::Progress(stage)) => {
                        self.compose.gen_fill_progress = Some(stage.clone());
                        self.compose.status_note = Some(stage);
                    }
                    Ok(ComposeGenFillMsg::Done(res)) => {
                        gen_fill_done =
                            Some((job.session_id, job.target_path.clone(), res.map(Some)));
                        break;
                    }
                    Ok(ComposeGenFillMsg::Cancelled) => {
                        gen_fill_done = Some((job.session_id, job.target_path.clone(), Ok(None)));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        gen_fill_done = Some((
                            job.session_id,
                            job.target_path.clone(),
                            Err(tr("Generative Fill worker stopped unexpectedly").into()),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some((sid, target_path, outcome)) = gen_fill_done {
            self.pending_gen_fill = None;
            self.compose.gen_fill_running = false;
            self.compose.gen_fill_progress = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome {
                    Ok(Some(res)) => {
                        let count = res.variants.len();
                        let engine_label = res.engine_label.clone();
                        self.compose.apply_generative_fill_result(
                            res.prompt,
                            res.negative_prompt,
                            res.engine_label,
                            res.steps,
                            res.guidance_scale,
                            res.width,
                            res.height,
                            res.variants,
                        );
                        let msg = tr_format!(
                            "Generative Fill ({0} var) ready in {1} s ({2})",
                            count,
                            format_args!("{:.1}", res.elapsed_ms / 1000.0),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(None) => {
                        let msg = tr("Cancelled Generative Fill.").to_owned();
                        self.compose.status_note = Some(msg.clone());
                        self.status_banner = Some(msg);
                    }
                    Err(e) => {
                        self.compose.status_note = Some(e.clone());
                        self.error = Some(e);
                    }
                }
            }
        }
        let mut compose_psd_done: Option<(u64, Result<DecodedPsdDocument, String>)> = None;
        if let Some((sid, rx)) = &self.pending_compose_psd_import {
            match rx.try_recv() {
                Ok(res) => compose_psd_done = Some((*sid, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    compose_psd_done = Some((
                        *sid,
                        Err(tr("Compose PSD import worker stopped unexpectedly").into()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = compose_psd_done {
            self.pending_compose_psd_import = None;
            if sid == self.photo_session_id {
                match outcome {
                    Ok(doc) => {
                        let count = doc.layers.len();
                        let (w, h) = (doc.width, doc.height);
                        self.compose.import_decoded_psd_layers(w, h, doc.layers);
                        let msg = tr_format!("Imported PSD ({0}x{1}, {2} layers)", w, h, count);
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Err(e) => {
                        self.error = Some(tr_format!("Failed to open PSD: {0}", e));
                    }
                }
            }
        }
        if let Some(rx) = &self.compose_export_rx {
            match rx.try_recv() {
                Ok(Ok(msg)) => {
                    self.compose_export_rx = None;
                    self.compose.status_note = Some(msg.clone());
                    self.error = None;
                    self.status_banner = Some(msg);
                }
                Ok(Err(e)) => {
                    self.compose_export_rx = None;
                    self.error = Some(e);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.compose_export_rx = None;
                    self.error = Some(tr("Compose export worker stopped unexpectedly").into());
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(rx) = &self.pending_lensfun_update {
            match rx.try_recv() {
                Ok(Ok((summary, new_db))) => {
                    self.pending_lensfun_update = None;
                    self.develop_state.lensfun_updating = false;
                    let shared = Arc::new(new_db);
                    self.apply_updated_lens_db(shared);
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Updated Lensfun DB ({0} XML files - {1} cameras, {2} lenses).",
                        summary.files_written,
                        self.lens_db.camera_count(),
                        self.lens_db.lens_count()
                    ));
                }
                Ok(Err(e)) => {
                    self.pending_lensfun_update = None;
                    self.develop_state.lensfun_updating = false;
                    self.error = Some(tr_format!("Lensfun database update failed: {0}", e));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_lensfun_update = None;
                    self.develop_state.lensfun_updating = false;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        // Poll Batch AI Denoise queue
        let mut batch_progress: Option<String> = None;
        let mut batch_done: Option<Result<BatchDenoiseSummary, String>> = None;
        if let Some(job) = &self.pending_batch_denoise {
            loop {
                match job.rx.try_recv() {
                    Ok(BatchDenoiseMsg::Progress(msg)) => {
                        batch_progress = Some(msg);
                    }
                    Ok(BatchDenoiseMsg::Done(summary)) => {
                        batch_done = Some(Ok(summary));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        batch_done = Some(Err(
                            tr("Batch AI Denoise worker stopped unexpectedly").to_owned()
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(msg) = batch_progress {
            self.set_batch_denoise_status(Some(msg));
        }
        if let Some(outcome) = batch_done {
            self.pending_batch_denoise = None;
            self.set_batch_denoise_status(None);
            match outcome {
                Ok(BatchDenoiseSummary {
                    succeeded,
                    failed,
                    cancelled,
                    processed_paths,
                }) => {
                    if let Some(sel) = self.selected.clone()
                        && processed_paths.contains(&sel)
                    {
                        self.sidecar = load_sidecar(&sel);
                        self.request_resolve_active_ai_layer(ctx);
                    }
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(if cancelled {
                        tr_format!("Batch AI Denoise cancelled ({0} completed).", succeeded)
                    } else if failed > 0 {
                        tr_format!(
                            "Batch AI Denoise complete: {0} denoised, {1} failed.",
                            succeeded,
                            failed
                        )
                    } else {
                        tr_format!(
                            "Batch AI Denoise complete: {0} photo(s) enhanced.",
                            succeeded
                        )
                    });
                }
                Err(e) => {
                    self.error = Some(e);
                }
            }
        }
        // Poll People neural face model downloads
        let mut face_dl_progress: Option<String> = None;
        let mut face_dl_done: Option<(FaceModelId, Result<PathBuf, AiError>)> = None;
        if let Some(dl) = &self.pending_face_download {
            loop {
                match dl.rx.try_recv() {
                    Ok(FaceDownloadMsg::Progress(bytes, total)) => {
                        let mb = bytes as f64 / (1024.0 * 1024.0);
                        let label = if let Some(tot) = total.filter(|&t| t > 0) {
                            let tot_mb = tot as f64 / (1024.0 * 1024.0);
                            tr_format!(
                                "Downloading {0}: {1} / {2} MB...",
                                tr(dl.id.label()),
                                format_args!("{:.1}", mb),
                                format_args!("{:.1}", tot_mb)
                            )
                        } else {
                            tr_format!(
                                "Downloading {0}: {1} MB...",
                                tr(dl.id.label()),
                                format_args!("{:.1}", mb)
                            )
                        };
                        face_dl_progress = Some(label);
                    }
                    Ok(FaceDownloadMsg::Done(res)) => {
                        face_dl_done = Some((dl.id, res));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        face_dl_done = Some((
                            dl.id,
                            Err(AiError::Http(
                                tr("Face model download worker stopped unexpectedly").to_owned(),
                            )),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(status) = face_dl_progress {
            self.people_state.face_download_status = Some(status);
        }
        if let Some((id, res)) = face_dl_done {
            self.pending_face_download = None;
            self.people_state.face_download_status = None;
            self.sync_face_model_status();
            self.finish_model_download(ModelDownloadTarget::Face(id), res, ctx);
        }
        // Poll live OpenStreetMap tile downloads & upload GPU textures
        while let Ok((z, x, y, color_img)) = self.osm_rx.try_recv() {
            self.osm_in_flight.remove(&(z, x, y));
            if let Some(img) = color_img {
                self.osm_failed_tiles.remove(&(z, x, y));
                if self.map_state.osm_tile_textures.len() >= 256 {
                    self.map_state
                        .osm_tile_textures
                        .retain(|&(tz, _, _), _| tz == z);
                    if self.map_state.osm_tile_textures.len() >= 256 {
                        self.map_state.osm_tile_textures.clear();
                    }
                }
                let handle = ctx.load_texture(
                    format!("osm_{z}_{x}_{y}"),
                    img,
                    egui::TextureOptions::LINEAR,
                );
                self.map_state.osm_tile_textures.insert((z, x, y), handle);
            } else {
                let now = Instant::now();
                let entry = self.osm_failed_tiles.entry((z, x, y)).or_insert((now, 0));
                entry.0 = now;
                entry.1 = entry.1.saturating_add(1);
            }
        }
        // Poll Nominatim reverse geocoding
        let mut geocode_done: Option<GeocodeResult> = None;
        if let Some(rx) = &self.pending_geocode {
            match rx.try_recv() {
                Ok(res) => geocode_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    geocode_done = Some(Err(
                        tr("Reverse geocoding worker stopped unexpectedly").into()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = geocode_done {
            self.pending_geocode = None;
            self.map_state.reverse_geocode_busy = false;
            match res {
                Ok((path, geo)) => {
                    let place = geo.display_name.clone();
                    if self.selected.as_deref() == Some(path.as_path()) {
                        self.map_state.last_geocode_place = Some(place.clone());
                    }
                    let city = geo.city;
                    let country = geo.country;
                    if city.is_some() || country.is_some() {
                        self.curate(Some(&path), |c| {
                            for tag in [city.as_deref(), country.as_deref()].into_iter().flatten() {
                                let trimmed = tag.trim();
                                if !trimmed.is_empty()
                                    && !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(trimmed))
                                {
                                    c.keywords.push(trimmed.to_owned());
                                }
                            }
                        });
                    }
                    self.error = None;
                    self.status_banner = Some(tr_format!("Reverse geocoded: {0}", place));
                }
                Err(e) => {
                    self.error = Some(tr_format!("Reverse geocoding failed: {0}", e));
                }
            }
        }
        // Poll background 1:1 / Standard Preview Builder
        let mut preview_progress: Option<(usize, usize)> = None;
        let mut preview_done: Option<(usize, usize, bool)> = None;
        if let Some(job) = &self.pending_preview_build {
            loop {
                match job.rx.try_recv() {
                    Ok(PreviewBuildMsg::Progress(done, total)) => {
                        preview_progress = Some((done, total));
                    }
                    Ok(PreviewBuildMsg::Done {
                        completed,
                        total,
                        cancelled,
                    }) => {
                        preview_done = Some((completed, total, cancelled));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        preview_done = Some((0, 0, true));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(prog) = preview_progress {
            self.library_view_state.preview_build_status = Some(prog);
        }
        if let Some((completed, total, cancelled)) = preview_done {
            self.pending_preview_build = None;
            self.library_view_state.preview_build_status = None;
            if total > 0 {
                self.status_banner = Some(if cancelled {
                    tr_format!(
                        "Preview build cancelled ({0}/{1} generated).",
                        completed,
                        total
                    )
                } else {
                    tr_format!(
                        "Built standard previews for {0}/{1} photo(s).",
                        completed,
                        total
                    )
                });
            }
        }
        // Poll USB Camera Tether detection, settings refresh, remote config, Live View EVF, and capture
        let mut tether_detect_done: Option<TetherDetectPayload> = None;
        if let Some(rx) = &self.pending_tether_detect {
            match rx.try_recv() {
                Ok(res) => tether_detect_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_detect_done = Some((
                        Vec::new(),
                        rawr_platform::CameraSettings::default(),
                        rawr_platform::CameraConfigChoices::default(),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((cams, settings, choices)) = tether_detect_done {
            self.pending_tether_detect = None;
            if let Some(cam) = cams.into_iter().next() {
                let status = tr_format!("Connected: {0} ({1})", cam.model, cam.port);
                self.tether_state.connected_camera = Some(cam);
                self.tether_state.camera_settings = settings;
                self.tether_state.camera_choices = choices;
                self.tether_state.tether_status = Some(status.clone());
                self.status_banner = Some(status);
            } else {
                self.tether_state.connected_camera = None;
                self.tether_state.camera_settings = rawr_platform::CameraSettings::default();
                self.tether_state.camera_choices = rawr_platform::CameraConfigChoices::default();
                self.stop_tether_live_view();
                let msg = if rawr_platform::gphoto2_available() {
                    tr("No USB camera detected (folder-watch tether still active)").to_owned()
                } else {
                    tr("gphoto2 not installed on PATH (folder-watch tether still active)")
                        .to_owned()
                };
                self.tether_state.tether_status = Some(msg.clone());
                self.status_banner = Some(msg);
            }
        }
        let mut tether_settings_done: Option<TetherSettingsPayload> = None;
        if let Some(rx) = &self.pending_tether_settings {
            match rx.try_recv() {
                Ok(payload) => tether_settings_done = Some(payload),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_tether_settings = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((settings, choices)) = tether_settings_done {
            self.pending_tether_settings = None;
            self.tether_state.camera_settings = settings;
            if let Some(c) = choices {
                self.tether_state.camera_choices = c;
            }
            self.tether_state.tether_status = Some(tr("Refreshed camera settings.").to_owned());
        }
        let mut tether_config_done: Option<TetherConfigPayload> = None;
        if let Some(rx) = &self.pending_tether_config {
            match rx.try_recv() {
                Ok(res) => tether_config_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_config_done = Some(Err(tr(
                        "USB tether config worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = tether_config_done {
            self.pending_tether_config = None;
            match res {
                Ok((key, value, settings)) => {
                    self.tether_state.camera_settings = settings;
                    self.tether_state.tether_status =
                        Some(tr_format!("Updated {0} to {1}.", key, value));
                }
                Err(e) => {
                    self.tether_state.tether_status = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        let mut live_view_done: Option<TetherLiveViewPayload> = None;
        if let Some(rx) = &self.tether_live_view_rx {
            match rx.try_recv() {
                Ok(res) => live_view_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    live_view_done = Some(Err(
                        tr("Tether Live View worker stopped unexpectedly").to_owned()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = live_view_done {
            self.tether_live_view_rx = None;
            self.tether_live_view_in_flight = false;
            if self.tether_state.active && self.tether_state.live_view_active {
                match res {
                    Ok((w, h, rgba)) => {
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba,
                        );
                        if let Some(handle) = &mut self.tether_live_view_texture {
                            handle.set(image, egui::TextureOptions::LINEAR);
                        } else {
                            let handle = ctx.load_texture(
                                "rawr_tether_live_view",
                                image,
                                egui::TextureOptions::LINEAR,
                            );
                            self.tether_live_view_texture = Some(handle);
                        }
                    }
                    Err(e) => {
                        self.tether_state.tether_status =
                            Some(tr_format!("Live View error: {0}", e));
                    }
                }
            }
        }
        if self.tether_state.active
            && self.tether_state.live_view_active
            && let Some(cam) = self.tether_state.connected_camera.clone()
        {
            ctx.request_repaint_after(Duration::from_millis(125));
            let now = ctx.input(|i| i.time);
            if !self.tether_live_view_in_flight
                && (self.tether_live_view_last_req <= 0.0
                    || now - self.tether_live_view_last_req >= 0.125)
            {
                self.tether_live_view_in_flight = true;
                self.tether_live_view_last_req = now;
                let (tx, rx) = mpsc::channel();
                self.tether_live_view_rx = Some(rx);
                let ctx_lv = ctx.clone();
                std::thread::spawn(move || {
                    let res = rawr_platform::capture_tether_preview_jpeg(&cam)
                        .map_err(|e| e.to_string())
                        .and_then(|jpeg| {
                            let img = image::load_from_memory_with_format(
                                &jpeg,
                                image::ImageFormat::Jpeg,
                            )
                            .or_else(|_| image::load_from_memory(&jpeg))
                            .map_err(|e| tr_format!("Failed to decode Live View JPEG: {0}", e))?;
                            let rgba = img.to_rgba8();
                            let (w, h) = rgba.dimensions();
                            Ok((w, h, rgba.into_raw()))
                        });
                    let _ = tx.send(res);
                    ctx_lv.request_repaint();
                });
            }
        }
        let mut tether_capture_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.pending_tether_capture {
            match rx.try_recv() {
                Ok(res) => tether_capture_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_capture_done = Some(Err(tr(
                        "USB tether capture worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = tether_capture_done {
            self.pending_tether_capture = None;
            match res {
                Ok(captured_path) => {
                    let name = captured_path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| captured_path.display().to_string());
                    self.tether_state.tether_status = Some(tr_format!("Captured {0}", name));
                    self.ingest_tether_capture(captured_path, ctx);
                }
                Err(e) => {
                    self.tether_state.tether_status = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        // Poll async video probe, frame extraction, still capture, and graded MP4 export
        let mut video_probe_done: Option<(PathBuf, VideoProbePayload)> = None;
        if let Some((path, rx)) = &self.video_probe_rx {
            match rx.try_recv() {
                Ok(res) => video_probe_done = Some((path.clone(), res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.video_probe_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((path, res)) = video_probe_done {
            self.video_probe_rx = None;
            if self.video_player.loaded_path.as_deref() == Some(path.as_path()) {
                match res {
                    Ok(info) => {
                        self.video_player.probe = Some(info);
                    }
                    Err(e) => {
                        self.video_player.status_message = Some(e);
                    }
                }
            }
        }
        let mut video_frame_done: Option<(PathBuf, VideoFramePayload)> = None;
        if let Some((path, rx)) = &self.video_frame_rx {
            match rx.try_recv() {
                Ok(res) => video_frame_done = Some((path.clone(), res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.video_frame_rx = None;
                    self.video_decode_in_flight = false;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((path, res)) = video_frame_done {
            self.video_frame_rx = None;
            self.video_decode_in_flight = false;
            if self.video_player.loaded_path.as_deref() == Some(path.as_path()) {
                match res {
                    Ok((w, h, rgba)) => {
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba,
                        );
                        if let Some(handle) = &mut self.video_player.frame_texture {
                            handle.set(image, egui::TextureOptions::LINEAR);
                        } else {
                            let handle = ctx.load_texture(
                                "rawr_video_frame",
                                image,
                                egui::TextureOptions::LINEAR,
                            );
                            self.video_player.frame_texture = Some(handle);
                        }
                    }
                    Err(e) => {
                        self.video_player.playing = false;
                        self.video_player.status_message = Some(e);
                    }
                }
                if let Some(next_sec) = self.pending_video_seek.take() {
                    self.request_video_frame(path, next_sec as f32, ctx);
                }
            }
        }
        if !self.video_decode_in_flight
            && let Some(next_sec) = self.pending_video_seek.take()
            && let Some(active_path) = self.video_player.loaded_path.clone()
        {
            self.request_video_frame(active_path, next_sec as f32, ctx);
        }
        let mut video_still_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.video_still_rx {
            match rx.try_recv() {
                Ok(res) => video_still_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    video_still_done = Some(Err(tr(
                        "Video still capture worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = video_still_done {
            self.video_still_rx = None;
            match res {
                Ok(out_path) => {
                    if let Some(dir) = self.catalog.active_folder()
                        && out_path.parent() == Some(dir)
                    {
                        if let Err(e) = self.catalog.index_paths(std::slice::from_ref(&out_path)) {
                            tracing::warn!(
                                "Failed to index captured video still {}: {e}",
                                out_path.display()
                            );
                            self.error = Some(tr_format!(
                                "Captured still, but catalog indexing failed: {0}",
                                e
                            ));
                        } else {
                            self.error = None;
                        }
                        self.refresh();
                    } else {
                        self.error = None;
                    }
                    let msg = tr_format!("Captured video still to {0}.", out_path.display());
                    self.video_player.status_message = Some(msg.clone());
                    self.status_banner = Some(msg);
                }
                Err(e) => {
                    self.video_player.status_message = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        let mut video_export_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.video_export_rx {
            match rx.try_recv() {
                Ok(res) => video_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    video_export_done = Some(Err(
                        tr("Video export worker stopped unexpectedly").to_owned()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = video_export_done {
            self.video_export_rx = None;
            self.video_player.exporting = false;
            match res {
                Ok(out_path) => {
                    let msg = tr_format!("Exported graded video to {0}.", out_path.display());
                    self.video_player.status_message = Some(msg.clone());
                    self.error = None;
                    self.status_banner = Some(msg);
                }
                Err(e) => {
                    self.video_player.status_message = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        let mut slideshow_export_done: Option<SlideshowExportPayload> = None;
        if let Some(rx) = &self.slideshow_export_rx {
            match rx.try_recv() {
                Ok(res) => slideshow_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    slideshow_export_done = Some(Err(tr(
                        "Slideshow MP4 export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = slideshow_export_done {
            self.slideshow_export_rx = None;
            self.slideshow_state.exporting_mp4 = false;
            match res {
                Ok((out_path, slide_count)) => {
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Exported {0}-slide MP4 to {1}.",
                        slide_count,
                        out_path.display()
                    ));
                }
                Err(e) => {
                    self.error = Some(tr_format!("Slideshow MP4 export failed: {0}", e));
                }
            }
        }
        let mut publish_finished: Option<(String, usize, Vec<String>)> = None;
        let mut publish_items_marked = Vec::new();
        if let Some(rx) = &self.pending_publish {
            ctx.request_repaint_after(Duration::from_millis(120));
            loop {
                match rx.try_recv() {
                    Ok(PublishJobMsg::Progress { done, total }) => {
                        self.library_view_state.publish_running = Some((done, total));
                    }
                    Ok(PublishJobMsg::PublishedItem {
                        service_id,
                        photo_path,
                        recipe_hash,
                        output_path,
                        published_mtime,
                    }) => {
                        publish_items_marked.push((
                            service_id,
                            photo_path,
                            recipe_hash,
                            output_path,
                            published_mtime,
                        ));
                    }
                    Ok(PublishJobMsg::Finished {
                        service_name,
                        published_count,
                        errors,
                    }) => {
                        publish_finished = Some((service_name, published_count, errors));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        publish_finished = Some((
                            tr("Publish Service").to_owned(),
                            0,
                            vec![tr("Publish worker stopped unexpectedly.").to_owned()],
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        for (service_id, photo_path, recipe_hash, output_path, published_mtime) in
            publish_items_marked
        {
            if let Err(e) = self.catalog.mark_publish_item_published(
                service_id,
                &photo_path,
                &recipe_hash,
                &output_path,
                published_mtime,
            ) {
                self.error = Some(tr_format!("Failed to record publish state: {0}", e));
            }
        }
        if let Some((service_name, published_count, errors)) = publish_finished {
            self.pending_publish = None;
            self.library_view_state.publish_running = None;
            self.refresh();
            if errors.is_empty() {
                self.error = None;
                self.status_banner = Some(tr_format!(
                    "Published {0} photo(s) via \"{1}\".",
                    published_count,
                    service_name
                ));
            } else {
                let preview = errors.first().cloned().unwrap_or_default();
                self.status_banner = Some(tr_format!(
                    "Published {0} photo(s) via \"{1}\" ({2} error(s)).",
                    published_count,
                    service_name,
                    errors.len()
                ));
                self.error = Some(tr_format!("Publish Service error: {0}", preview));
            }
        }
        let mut web_gallery_done: Option<Result<(PathBuf, usize), String>> = None;
        if let Some(rx) = &self.web_gallery_export_rx {
            ctx.request_repaint_after(Duration::from_millis(120));
            loop {
                match rx.try_recv() {
                    Ok(WebGalleryJobMsg::Progress(msg)) => {
                        self.web_gallery_dialog.progress_text = Some(msg);
                    }
                    Ok(WebGalleryJobMsg::Done(res)) => {
                        web_gallery_done = Some(res);
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        web_gallery_done = Some(Err(tr(
                            "Web Gallery export worker stopped unexpectedly.",
                        )
                        .to_owned()));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(res) = web_gallery_done {
            self.web_gallery_export_rx = None;
            self.web_gallery_dialog.exporting = false;
            self.web_gallery_dialog.progress_text = None;
            match res {
                Ok((index_html, count)) => {
                    self.web_gallery_dialog.last_error = None;
                    self.web_gallery_dialog.open = false;
                    self.error = None;
                    self.status_banner =
                        Some(tr_format!("Exported HTML Web Gallery ({0} photos)", count));
                    if self.web_gallery_dialog.open_in_browser
                        && let Err(e) = open_in_os_default(&index_html)
                    {
                        self.error = Some(tr_format!(
                            "Exported gallery, but could not open {0}: {1}",
                            index_html.display(),
                            e
                        ));
                    }
                }
                Err(e) => {
                    self.web_gallery_dialog.last_error = Some(e.clone());
                    self.error = Some(tr_format!("Web Gallery export failed: {0}", e));
                }
            }
        }
        // Poll offloaded background Library / Module / Export-prep / Tether shutter jobs
        let mut face_scan_done: Option<(u64, Result<FaceScanResult, String>)> = None;
        if let Some((sid, rx)) = &self.pending_face_scan {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => face_scan_done = Some((sid, Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    face_scan_done = Some((
                        sid,
                        Err(tr("Face scan worker stopped unexpectedly").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = face_scan_done {
            self.pending_face_scan = None;
            if sid == self.scope_session_id {
                self.people_state.scanning = false;
                self.sync_face_model_status();
                match outcome {
                    Ok(res) => {
                        if let Some(engine) = res.active_engine {
                            self.people_state.face_engine_label = engine.to_owned();
                        }
                        self.people_state.clusters = res.clusters;
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Face scan complete: {0} face(s) in {1} cluster(s) ({2}).",
                            res.face_count,
                            self.people_state.clusters.len(),
                            tr(&self.people_state.face_engine_label)
                        ));
                    }
                    Err(e) => {
                        self.error = Some(e);
                    }
                }
            }
        }

        let mut focus_cull_done: Option<(u64, Result<Vec<FocusCullEntry>, String>)> = None;
        if let Some((sid, rx)) = &self.pending_focus_cull {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => focus_cull_done = Some((sid, Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    focus_cull_done = Some((
                        sid,
                        Err(tr("AI focus cull worker stopped unexpectedly").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = focus_cull_done {
            self.pending_focus_cull = None;
            if sid == self.scope_session_id {
                match outcome {
                    Ok(results) => {
                        let count = results.len();
                        self.ai_cull_dialog.open_focus_results(results);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "AI Focus & Blink analysis complete ({0} photos).",
                            count
                        ));
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }

        let mut dup_scan_done: Option<(u64, Result<DuplicateGroups, String>)> = None;
        if let Some((sid, rx)) = &self.pending_duplicate_scan {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => dup_scan_done = Some((sid, Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    dup_scan_done = Some((
                        sid,
                        Err(tr("Duplicate finder worker stopped unexpectedly").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = dup_scan_done {
            self.pending_duplicate_scan = None;
            if sid == self.scope_session_id {
                match outcome {
                    Ok(groups) => {
                        let group_count = groups.len();
                        self.ai_cull_dialog.open_duplicate_results(groups);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Duplicate scan complete ({0} similar group(s) found).",
                            group_count
                        ));
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }

        let mut sp_done: Option<Result<SmartPreviewBuildResult, String>> = None;
        if let Some(rx) = &self.pending_smart_preview_build {
            match rx.try_recv() {
                Ok(res) => sp_done = Some(Ok(res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    sp_done = Some(Err(
                        tr("Smart Preview builder worker stopped unexpectedly").to_owned()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = sp_done {
            self.pending_smart_preview_build = None;
            match outcome {
                Ok(res) => {
                    let built = res.built_paths.len();
                    for path in &res.built_paths {
                        if let Err(e) = self.catalog.db().set_has_smart_preview(path, true) {
                            tracing::warn!(
                                "Failed to mark Smart Preview flag for {}: {e}",
                                path.display()
                            );
                        }
                    }
                    self.refresh();
                    if built > 0 {
                        self.error = None;
                        self.status_banner = Some(if res.failed == 0 {
                            tr_format!("Built {0} Smart Preview(s) for offline editing.", built)
                        } else {
                            tr_format!(
                                "Built {0} Smart Preview(s) ({1} skipped).",
                                built,
                                res.failed
                            )
                        });
                    } else {
                        self.error = Some(
                            tr("Failed to build Smart Previews for the selected photos.").into(),
                        );
                    }
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut ext_edit_done: Option<Result<ExternalEditResult, String>> = None;
        if let Some(rx) = &self.pending_external_edit {
            match rx.try_recv() {
                Ok(res) => ext_edit_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    ext_edit_done = Some(Err(tr(
                        "External editor export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = ext_edit_done {
            self.pending_external_edit = None;
            match outcome {
                Ok(res) => {
                    let mut warnings = Vec::new();
                    if let Err(e) = self
                        .catalog
                        .index_paths(std::slice::from_ref(&res.tif_path))
                    {
                        tracing::warn!(
                            "Failed to index external edit TIFF {}: {e}",
                            res.tif_path.display()
                        );
                        warnings.push(tr_format!("index failed: {0}", e));
                    }
                    if let Err(e) = self
                        .catalog
                        .stack_photos(&[res.tif_path.clone(), res.original_path.clone()])
                    {
                        tracing::warn!(
                            "Failed to stack external edit TIFF {}: {e}",
                            res.tif_path.display()
                        );
                        warnings.push(tr_format!("stack failed: {0}", e));
                    } else if let Err(e) = self.catalog.promote_to_stack_top(&res.tif_path) {
                        tracing::warn!(
                            "Failed to promote external edit TIFF {}: {e}",
                            res.tif_path.display()
                        );
                        warnings.push(tr_format!("stack promote failed: {0}", e));
                    }
                    if let Some(w) = res.open_warning {
                        tracing::warn!("External editor launch warning: {w}");
                        warnings.push(w);
                    }
                    self.refresh();
                    let fname = res
                        .tif_path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| res.tif_path.display().to_string());
                    if warnings.is_empty() {
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Created 16-bit TIFF edit copy {0} (stacked on original).",
                            fname
                        ));
                    } else {
                        let summary = warnings.join("; ");
                        self.error = Some(tr_format!("Edit In External warning: {0}", summary));
                        self.status_banner = Some(tr_format!(
                            "Created 16-bit TIFF edit copy {0} with warning.",
                            fname
                        ));
                    }
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut mod_export_done: Option<Result<String, String>> = None;
        if let Some(rx) = &self.pending_module_export {
            match rx.try_recv() {
                Ok(res) => mod_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    mod_export_done = Some(Err(tr(
                        "Print/Book export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = mod_export_done {
            self.pending_module_export = None;
            match outcome {
                Ok(msg) => {
                    self.error = None;
                    self.status_banner = Some(msg);
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut dng_export_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.pending_dng_export {
            match rx.try_recv() {
                Ok(res) => dng_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    dng_export_done = Some(Err(tr(
                        "Enhanced DNG export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = dng_export_done {
            self.pending_dng_export = None;
            match outcome {
                Ok(out_path) => {
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Saved Enhanced Linear DNG to {0}.",
                        out_path.display()
                    ));
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut export_prep_done: Option<(Vec<ExportJobTarget>, ExportSettings, bool)> = None;
        if let Some(prep) = &self.pending_export_prep {
            match prep.rx.try_recv() {
                Ok(jobs) => {
                    export_prep_done =
                        Some((jobs, prep.settings.clone(), prep.include_compose_layers));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_export_prep = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((jobs, settings, include_compose_layers)) = export_prep_done {
            self.pending_export_prep = None;
            self.export.start_export_batch_with_settings(
                jobs,
                settings,
                include_compose_layers,
                Arc::clone(&self.lens_db),
                ctx.clone(),
            );
        }

        let mut tether_shutter_done: Option<Result<(), String>> = None;
        if let Some(rx) = &self.pending_tether_shutter {
            match rx.try_recv() {
                Ok(res) => tether_shutter_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_shutter_done = Some(Err(tr(
                        "Tether shutter command worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = tether_shutter_done {
            self.pending_tether_shutter = None;
            match outcome {
                Ok(()) => {
                    self.tether_state.tether_status =
                        Some(tr("Triggered tether shutter command.").to_owned());
                }
                Err(e) => {
                    tracing::warn!("Tether shutter command failed: {e}");
                    self.tether_state.tether_status = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }

        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
            && p.poll_histogram(&rs.device, false)
        {
            ctx.request_repaint();
        }
        if !self.any_ai_task_running() {
            let (cached_onnx, _) = rawr_ai::loaded_session_stats();
            if cached_onnx > 0 {
                let _evicted = rawr_ai::evict_idle_sessions(Duration::from_secs(90));
                if rawr_ai::loaded_session_stats().0 > 0 {
                    ctx.request_repaint_after(Duration::from_secs(30));
                }
            }
        }
    }

    fn any_ai_task_running(&mut self) -> bool {
        self.pending_ai.is_some()
            || self.compose_ai_rx.is_some()
            || self.pending_gen_fill.is_some()
            || self.compose_export_rx.is_some()
            || self.pending_people_scan.is_some()
            || self.pending_face_scan.is_some()
            || self.pending_batch_denoise.is_some()
            || self.pending_auto_update_ai_masks
            || self.pending_publish.is_some()
            || self.web_gallery_export_rx.is_some()
            || self.export.is_running()
    }

    fn open_in_memory_develop(&mut self, image: Arc<DecodedImage>) {
        self.autosave_compose_if_dirty();
        self.compose.clear_session_buffers();
        self.commit();
        self.speed_edit.reset_active();
        self.tat_sample_cache = None;
        self.tat_drag_rgb = None;
        self.mode = WorkspaceMode::Develop;
        self.cancel_active_photo_async_jobs();
        self.raw_original_decoded = None;
        self.lens_blur_depth = None;
        self.develop_state.has_lens_blur_depth = false;
        self.error = None;
        self.selected = None;
        self.sidecar = SidecarDocument::default();
        self.canvas.reset();
        self.active_object_prompt_mask_id = None;
        self.develop_state.new_snapshot_name.clear();
        self.reset_version();
        self.accept_image(image);
    }

    fn readback_or_fallback_rgba16(&mut self) -> Option<(u32, u32, Vec<u16>)> {
        if let Some(rs) = &self.render_state {
            let mut renderer = rs.renderer.write();
            if let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() {
                if self.overlays != OverlayOptions::default() && self.decoded.is_some() {
                    p.update_develop(
                        &rs.device,
                        &rs.queue,
                        &self.recipe,
                        OverlayOptions::default(),
                    );
                    self.gpu_dirty = true;
                }
                if let Some(buf) = p.readback_after_rgba16_srgb(&rs.device, &rs.queue) {
                    return Some(buf);
                }
            }
        }
        self.decoded
            .as_deref()
            .and_then(decoded_image_to_rgba16_srgb)
    }

    fn start_ai_mask(&mut self, target: AiMaskTarget, ctx: &Context) {
        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI masking.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Generating {0}...", tr(target.label())),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_semantic_mask_with_models(
                &rgba16,
                w,
                h,
                target,
                AI_MASK_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: None,
                source: Some(rawr_core::AiMaskSource::Target {
                    target_id: target.target_id().to_owned(),
                }),
                replace_mask_id: None,
            })));
            ctx.request_repaint();
        });
    }

    fn start_lens_blur_depth(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for Lens Blur depth map.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Generating Lens Blur Depth Map...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_semantic_mask_with_models(
                &rgba16,
                w,
                h,
                AiMaskTarget::Depth,
                LENS_BLUR_DEPTH_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::LensBlurDepth(generated))));
            ctx.request_repaint();
        });
    }

    fn apply_lens_blur_depth(&mut self, generated: GeneratedMask) {
        let (w, h) = (generated.width, generated.height);
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_lens_blur_depth_map(&rs.device, &rs.queue, w, h, &generated.alpha_r8);
        }
        self.lens_blur_depth = Some((w, h, generated.alpha_r8));
        self.develop_state.has_lens_blur_depth = true;
        self.recipe.lens_blur.enabled = true;
        self.commit_with_label(tr("AI Lens Blur Depth"));
        self.render_image(false);
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Lens Blur depth map ready in {0} ms ({1})",
            format_args!("{:.0}", generated.elapsed_ms),
            display_engine(&generated.engine_label)
        ));
    }

    fn sample_lens_blur_depth_at_uv(&self, uv: [f32; 2]) -> f32 {
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);
        if let Some((w, h, alpha)) = &self.lens_blur_depth
            && *w > 0
            && *h > 0
            && alpha.len() >= (*w as usize) * (*h as usize)
        {
            let px = (u * (*w - 1) as f32).round() as usize;
            let py = (v * (*h - 1) as f32).round() as usize;
            return f32::from(alpha[py * (*w as usize) + px]) / 255.0;
        }
        (v * 0.7 + 0.15).clamp(0.0, 1.0)
    }

    fn people_mask_label(part: PeopleMaskPart, person_index: Option<usize>) -> String {
        let label = tr(part.label());
        match person_index {
            Some(idx) => format!("{} ({})", label, tr_format!("Person {0}", idx + 1)),
            None => label.to_owned(),
        }
    }

    fn start_people_part_mask(&mut self, part: PeopleMaskPart, ctx: &Context) {
        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI People masking.").into());
            return;
        };
        let person_index = self.develop_state.selected_person;
        let person_box_uv = person_index.and_then(|idx| {
            self.develop_state
                .detected_people
                .iter()
                .find(|p| p.index == idx)
                .map(|p| p.face_box_uv)
        });
        let custom_name = match person_index {
            Some(idx) => format!("AI {} (P{})", part.label(), idx + 1),
            None => format!("AI {}", part.label()),
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!(
                "Generating {0}...",
                Self::people_mask_label(part, person_index)
            ),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mut batch = rawr_ai::generate_people_parts_batch_for_person(
                &rgba16,
                w,
                h,
                &[part],
                person_box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let generated = batch.pop().map(|(_, m)| m).unwrap_or_else(|| {
                rawr_ai::generate_people_part_mask(&rgba16, w, h, part, AI_MASK_DIM, &model_manager)
            });
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: Some(custom_name),
                source: Some(rawr_core::AiMaskSource::People {
                    parts: vec![part],
                    person_index,
                }),
                replace_mask_id: None,
            })));
            ctx.request_repaint();
        });
    }

    fn start_auto_retouch_preset(&mut self, preset_id: &str, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(preset) = rawr_core::find_auto_retouch_preset(preset_id) else {
            self.error = Some(tr_format!(
                "Unknown automatic retouch preset: {0}",
                preset_id
            ));
            return;
        };

        let replace_group = (preset.kind == rawr_core::AutoRetouchKind::AdaptivePortraitSuite)
            .then(|| rawr_core::ADAPTIVE_PORTRAIT_GROUP.to_owned());
        let remaining_existing = match &replace_group {
            Some(group) => self
                .recipe
                .masks
                .iter()
                .filter(|m| m.auto_group.as_deref() != Some(group.as_str()))
                .count(),
            None => self.recipe.masks.len(),
        };
        if remaining_existing >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }

        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for Automatic Retouch masking.").into());
            return;
        };

        let strength = self.develop_state.retouch_strength.clamp(0.25, 1.50);
        let person_index = self.develop_state.selected_person;
        let person_box_uv = person_index.and_then(|idx| {
            self.develop_state
                .detected_people
                .iter()
                .find(|p| p.index == idx)
                .map(|p| p.face_box_uv)
        });
        let preset_name = tr(preset.name).to_owned();
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Auto Retouch: {0}...", preset_name),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let required_parts = preset.required_parts();
            let generated_vec = rawr_ai::generate_people_parts_batch_for_person(
                &rgba16,
                w,
                h,
                &required_parts,
                person_box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let mut mask_map: std::collections::HashMap<PeopleMaskPart, GeneratedMask> =
                generated_vec.into_iter().collect();

            let engine_label = mask_map
                .values()
                .next()
                .map(|m| m.engine_label.clone())
                .unwrap_or_else(|| "Offline Portrait Engine".to_owned());

            let mut built_masks = Vec::with_capacity(preset.layers.len());
            let mut skipped_empty = Vec::new();

            for layer in &preset.layers {
                let combined = if layer.under_eyes {
                    match (
                        mask_map.get(&PeopleMaskPart::Eyes),
                        mask_map.get(&PeopleMaskPart::FaceSkin),
                    ) {
                        (Some(eyes), Some(face)) => {
                            rawr_ai::generate_under_eyes_mask(&rgba16, w, h, eyes, face)
                        }
                        _ => continue,
                    }
                } else {
                    let part_refs: Vec<&GeneratedMask> =
                        layer.parts.iter().filter_map(|p| mask_map.get(p)).collect();
                    if part_refs.is_empty() {
                        continue;
                    }
                    if part_refs.len() == 1 {
                        part_refs[0].clone()
                    } else {
                        rawr_ai::union_generated_masks(&part_refs, layer.name)
                    }
                };

                if layer.optional_if_empty {
                    let coverage = rawr_ai::mask_coverage_fraction(&combined.alpha_r8, 32);
                    if coverage < layer.min_coverage_fraction {
                        let feature = layer
                            .name
                            .split_once(": ")
                            .map_or(layer.name, |(_, name)| name);
                        skipped_empty.push(tr(feature).to_owned());
                        continue;
                    }
                }

                let ai_source = layer.to_ai_source(person_index);
                let sub = combined.into_submask_with_source(MaskCombineOp::Add, Some(ai_source));
                let scaled_adj = layer.adjustments.scaled(strength);
                let base_adjustments = replace_group.as_ref().map(|_| scaled_adj.clone());
                let layer_name = match person_index {
                    Some(idx) => format!("{} (P{})", layer.name, idx + 1),
                    None => layer.name.to_owned(),
                };
                built_masks.push(LocalMask {
                    id: String::new(),
                    name: layer_name,
                    enabled: true,
                    inverted: false,
                    opacity: layer.opacity,
                    sub_masks: vec![sub],
                    sub_mask_inverted: Vec::new(),
                    raster_feather: layer.raster_feather,
                    raster_expand: layer.raster_expand,
                    auto_group: replace_group.clone(),
                    ai_stale: false,
                    base_adjustments,
                    adjustments: scaled_adj,
                });
            }
            mask_map.clear();

            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::AutoRetouchBatch {
                preset_name,
                replace_group,
                masks: built_masks,
                skipped_empty,
                engine_label,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    fn start_user_adaptive_preset(&mut self, preset_id: &str, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(preset) = self
            .develop_state
            .user_adaptive_presets
            .iter()
            .find(|p| p.id == preset_id)
            .cloned()
        else {
            self.error = Some(tr_format!("Unknown custom adaptive preset: {0}", preset_id));
            return;
        };
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for custom Adaptive Preset.").into());
            return;
        };

        let replace_group = (preset.kind == rawr_core::AutoRetouchKind::AdaptivePortraitSuite)
            .then(|| rawr_core::ADAPTIVE_PORTRAIT_GROUP.to_owned());
        let strength = self.develop_state.retouch_strength.clamp(0.25, 1.50);
        let preset_name = preset.name.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Adaptive Preset: {0}...", preset_name),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let needs_people = preset.layers.iter().any(|l| {
                matches!(
                    l.source,
                    rawr_core::AiMaskSource::People {
                        person_index: Some(_),
                        ..
                    } | rawr_core::AiMaskSource::UnderEyes {
                        person_index: Some(_)
                    }
                )
            });
            let people = if needs_people {
                rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager)
            } else {
                Vec::new()
            };

            let mut built_masks = Vec::with_capacity(preset.layers.len());
            let mut engine_label = "Adaptive AI Engine".to_owned();
            for layer in &preset.layers {
                let generated = rawr_ai::recompute_ai_mask_from_source(
                    &rgba16,
                    w,
                    h,
                    &layer.source,
                    &people,
                    AI_MASK_DIM,
                    &model_manager,
                );
                engine_label = generated.engine_label.clone();
                let sub = generated
                    .into_submask_with_source(MaskCombineOp::Add, Some(layer.source.clone()));
                let scaled_adj = layer.adjustments.scaled(strength);
                let base_adjustments = replace_group.as_ref().map(|_| scaled_adj.clone());
                built_masks.push(LocalMask {
                    id: String::new(),
                    name: layer.name.clone(),
                    enabled: true,
                    inverted: layer.inverted,
                    opacity: layer.opacity,
                    sub_masks: vec![sub],
                    sub_mask_inverted: Vec::new(),
                    raster_feather: layer.raster_feather,
                    raster_expand: layer.raster_expand,
                    auto_group: replace_group.clone(),
                    ai_stale: false,
                    base_adjustments,
                    adjustments: scaled_adj,
                });
            }

            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::AutoRetouchBatch {
                preset_name,
                replace_group,
                masks: built_masks,
                skipped_empty: Vec::new(),
                engine_label,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    fn start_scan_portrait_people(&mut self, ctx: &Context) {
        self.start_scan_portrait_people_inner(false, ctx);
    }

    fn start_scan_portrait_people_inner(&mut self, silent: bool, ctx: &Context) {
        if silent {
            if self.pending_people_scan.is_some() {
                return;
            }
        } else if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            if !silent {
                self.error = Some(tr("No developed image available to scan people.").into());
            }
            return;
        };
        self.develop_state.people_scanned_for_photo = true;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        if silent {
            let (tx, rx) = mpsc::channel();
            self.pending_people_scan = Some((self.photo_session_id, self.selected.clone(), rx));
            std::thread::spawn(move || {
                let people = rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager);
                let _ = tx.send(people);
                ctx.request_repaint();
            });
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Scanning portrait people...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        std::thread::spawn(move || {
            let people = rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager);
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::DetectedPeople {
                people,
                silent: false,
            })));
            ctx.request_repaint();
        });
    }

    fn apply_detected_portrait_people(
        &mut self,
        people: Vec<rawr_ai::DetectedPerson>,
        silent: bool,
        ctx: &Context,
    ) {
        let count = people.len();
        self.develop_state.detected_people = people
            .into_iter()
            .map(|p| {
                let thumb = if p.thumb_w > 0
                    && p.thumb_h > 0
                    && p.thumb_rgba8.len() == (p.thumb_w * p.thumb_h * 4) as usize
                {
                    let img = egui::ColorImage::from_rgba_unmultiplied(
                        [p.thumb_w as usize, p.thumb_h as usize],
                        &p.thumb_rgba8,
                    );
                    Some(ctx.load_texture(
                        format!("portrait_person_{}", p.index),
                        img,
                        egui::TextureOptions::LINEAR,
                    ))
                } else {
                    None
                };
                crate::develop_panel::DetectedPersonUi {
                    index: p.index,
                    face_box_uv: p.face_box_uv,
                    thumb,
                }
            })
            .collect();
        self.develop_state.selected_person = None;
        if !silent {
            self.error = None;
            self.status_banner = Some(if count == 0 {
                tr("No distinct people detected in this photo.").to_owned()
            } else {
                tr_format!(
                    "Detected {0} people - pick All People or P1..P{1} to target masks.",
                    count,
                    count
                )
            });
        }
    }

    fn start_update_stale_ai_masks(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let work_items: Vec<(usize, Vec<(usize, rawr_core::AiMaskSource)>)> = self
            .recipe
            .masks
            .iter()
            .enumerate()
            .filter_map(|(m_idx, mask)| {
                let subs: Vec<(usize, rawr_core::AiMaskSource)> = mask
                    .sub_masks
                    .iter()
                    .enumerate()
                    .filter_map(|(s_idx, sm)| sm.ai_source().cloned().map(|src| (s_idx, src)))
                    .collect();
                if subs.is_empty() {
                    None
                } else {
                    Some((m_idx, subs))
                }
            })
            .collect();
        if work_items.is_empty() {
            for m in &mut self.recipe.masks {
                m.ai_stale = false;
            }
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            return;
        };

        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Updating {0} AI mask(s)...", work_items.len()),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let needs_people = work_items.iter().any(|(_, subs)| {
                subs.iter().any(|(_, src)| {
                    matches!(
                        src,
                        rawr_core::AiMaskSource::People {
                            person_index: Some(_),
                            ..
                        } | rawr_core::AiMaskSource::UnderEyes {
                            person_index: Some(_)
                        }
                    )
                })
            });
            let people = if needs_people {
                rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager)
            } else {
                Vec::new()
            };

            // Pre-batch all global All-People parts in ONE shared pass!
            let mut global_people_parts = Vec::new();
            for (_, subs) in &work_items {
                for (_, src) in subs {
                    match src {
                        rawr_core::AiMaskSource::People {
                            parts,
                            person_index: None,
                        } => {
                            for &p in parts {
                                if !global_people_parts.contains(&p) {
                                    global_people_parts.push(p);
                                }
                            }
                        }
                        rawr_core::AiMaskSource::UnderEyes { person_index: None } => {
                            for p in [PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin] {
                                if !global_people_parts.contains(&p) {
                                    global_people_parts.push(p);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let global_people_map: std::collections::HashMap<PeopleMaskPart, GeneratedMask> =
                if global_people_parts.is_empty() {
                    std::collections::HashMap::new()
                } else {
                    rawr_ai::generate_people_parts_batch(
                        &rgba16,
                        w,
                        h,
                        &global_people_parts,
                        AI_MASK_DIM,
                        &model_manager,
                    )
                    .into_iter()
                    .collect()
                };

            let mut updates = Vec::with_capacity(work_items.len());
            for (m_idx, subs) in work_items {
                let mut sub_updates = Vec::with_capacity(subs.len());
                for (s_idx, src) in subs {
                    let generated = match &src {
                        rawr_core::AiMaskSource::People {
                            parts,
                            person_index: None,
                        } => {
                            let refs: Vec<&GeneratedMask> = parts
                                .iter()
                                .filter_map(|p| global_people_map.get(p))
                                .collect();
                            if !refs.is_empty() {
                                rawr_ai::union_generated_masks(&refs, "People")
                            } else {
                                rawr_ai::recompute_ai_mask_from_source(
                                    &rgba16,
                                    w,
                                    h,
                                    &src,
                                    &people,
                                    AI_MASK_DIM,
                                    &model_manager,
                                )
                            }
                        }
                        rawr_core::AiMaskSource::UnderEyes { person_index: None } => {
                            match (
                                global_people_map.get(&PeopleMaskPart::Eyes),
                                global_people_map.get(&PeopleMaskPart::FaceSkin),
                            ) {
                                (Some(eyes), Some(face)) => {
                                    rawr_ai::generate_under_eyes_mask(&rgba16, w, h, eyes, face)
                                }
                                _ => rawr_ai::recompute_ai_mask_from_source(
                                    &rgba16,
                                    w,
                                    h,
                                    &src,
                                    &people,
                                    AI_MASK_DIM,
                                    &model_manager,
                                ),
                            }
                        }
                        _ => rawr_ai::recompute_ai_mask_from_source(
                            &rgba16,
                            w,
                            h,
                            &src,
                            &people,
                            AI_MASK_DIM,
                            &model_manager,
                        ),
                    };
                    sub_updates.push((s_idx, generated));
                }
                updates.push((m_idx, sub_updates));
            }

            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::RecomputedMasks {
                updates,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    fn apply_recomputed_ai_masks(
        &mut self,
        updates: Vec<(usize, Vec<(usize, GeneratedMask)>)>,
        elapsed_ms: f32,
    ) {
        let mut updated_masks = 0usize;
        for (m_idx, sub_updates) in updates {
            let Some(mask) = self.recipe.masks.get_mut(m_idx) else {
                continue;
            };
            let mut changed_any = false;
            for (s_idx, generated) in sub_updates {
                if let Some(rawr_core::SubMask::Raster {
                    width,
                    height,
                    alpha_r8,
                    ..
                }) = mask.sub_masks.get_mut(s_idx)
                {
                    *width = generated.width;
                    *height = generated.height;
                    *alpha_r8 = generated.alpha_r8;
                    changed_any = true;
                }
            }
            if changed_any {
                mask.ai_stale = false;
                updated_masks += 1;
            }
        }
        if updated_masks > 0 {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "Updated {0} AI mask(s) for this photo in {1} ms.",
                updated_masks,
                format_args!("{:.0}", elapsed_ms)
            ));
            self.commit_with_label(tr("Update AI Masks"));
            self.gpu_dirty = true;
        }
    }

    fn start_auto_blemish_spots(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        const MAX_SPOTS_LIMIT: usize = 32;
        let remaining = MAX_SPOTS_LIMIT.saturating_sub(self.recipe.spots.len());
        if remaining == 0 {
            self.error = Some(tr("Maximum of 32 Spot Heal patches reached.").into());
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for Auto Blemish detection.").into());
            return;
        };
        let person_box_uv = self.develop_state.selected_person.and_then(|idx| {
            self.develop_state
                .detected_people
                .iter()
                .find(|p| p.index == idx)
                .map(|p| p.face_box_uv)
        });
        let max_new = remaining.min(16);
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Detecting face blemishes...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let batch = rawr_ai::generate_people_parts_batch_for_person(
                &rgba16,
                w,
                h,
                &[PeopleMaskPart::FaceSkin],
                person_box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let spots = batch
                .first()
                .map(|(_, face_mask)| {
                    rawr_ai::detect_face_blemish_spots(&rgba16, w, h, face_mask, max_new)
                })
                .unwrap_or_default();
            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::AutoBlemishSpots {
                spots,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    fn apply_auto_blemish_spots(&mut self, spots: Vec<rawr_core::SpotPatch>, elapsed_ms: f32) {
        const MAX_SPOTS_LIMIT: usize = 32;
        if spots.is_empty() {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "Auto Blemishes: skin looks clean (0 discrete blemishes found in {0} ms).",
                format_args!("{:.0}", elapsed_ms)
            ));
            return;
        }
        let mut added = 0usize;
        for mut spot in spots {
            if self.recipe.spots.len() >= MAX_SPOTS_LIMIT {
                break;
            }
            spot.id = format!("auto_blemish_{}", self.recipe.spots.len() + 1);
            self.recipe.spots.push(spot);
            added += 1;
        }
        if added > 0 {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "Auto Blemishes: healed {0} face spot(s) in {1} ms (editable in Heal tab).",
                added,
                format_args!("{:.0}", elapsed_ms)
            ));
            self.commit_with_label(tr("Auto-Heal Face Blemishes"));
            self.gpu_dirty = true;
        }
    }

    fn apply_suite_amount(&mut self, commit: bool) {
        let amt = self.develop_state.suite_amount.clamp(0.0, 2.0);
        let mut touched = false;
        for mask in &mut self.recipe.masks {
            if mask.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP) {
                mask.rescale_from_base(amt);
                touched = true;
            }
        }
        if touched {
            self.gpu_dirty = true;
            if commit {
                let pct = (amt * 100.0).round();
                self.commit_with_label(tr_format!(
                    "Adaptive Portrait Amount ({0}%)",
                    format_args!("{:.0}", pct)
                ));
            }
        }
    }

    fn save_user_adaptive_preset_action(&mut self, name: String) {
        let Some(preset) = rawr_core::UserAdaptivePreset::from_recipe_masks(
            name.clone(),
            "Adaptive: User".to_owned(),
            &self.recipe.masks,
        ) else {
            self.error =
                Some(tr("No enabled semantic AI masks to save as an Adaptive Preset.").into());
            return;
        };
        let mut list = rawr_core::load_user_adaptive_presets(&self.presets_dir);
        list.retain(|p| p.id != preset.id);
        list.push(preset);
        match rawr_core::save_user_adaptive_presets(&self.presets_dir, &list) {
            Ok(()) => {
                self.develop_state.user_adaptive_presets = list;
                self.error = None;
                self.status_banner =
                    Some(tr_format!("Saved custom Adaptive Preset \"{0}\".", name));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to save Adaptive Preset: {0}", e));
            }
        }
    }

    fn delete_user_adaptive_preset_action(&mut self, id: &str) {
        let mut list = rawr_core::load_user_adaptive_presets(&self.presets_dir);
        let before = list.len();
        list.retain(|p| p.id != id);
        if list.len() != before {
            match rawr_core::save_user_adaptive_presets(&self.presets_dir, &list) {
                Ok(()) => {
                    self.develop_state.user_adaptive_presets = list;
                    self.error = None;
                    self.status_banner = Some(tr("Deleted custom Adaptive Preset.").to_owned());
                }
                Err(e) => {
                    self.error = Some(tr_format!("Failed to delete Adaptive Preset: {0}", e));
                }
            }
        }
    }

    fn start_ai_object_box(&mut self, box_uv: [f32; 4], ctx: &Context) {
        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI Object selection.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Selecting AI Object...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_object_box_mask(
                &rgba16,
                w,
                h,
                box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: Some("AI Object".to_owned()),
                source: Some(rawr_core::AiMaskSource::ObjectBox { box_uv }),
                replace_mask_id: None,
            })));
            ctx.request_repaint();
        });
    }

    fn start_ai_object_prompt(
        &mut self,
        box_uv: Option<[f32; 4]>,
        points: Vec<rawr_core::ObjectPromptPoint>,
        brush_strokes: Vec<Vec<[f32; 2]>>,
        refine_active: bool,
        ctx: &Context,
    ) {
        if box_uv.is_none() && points.is_empty() && brush_strokes.is_empty() {
            return;
        }
        let replace_mask_id = if refine_active {
            self.active_object_prompt_mask_id.clone().filter(|id| {
                self.recipe.masks.iter().enumerate().any(|(idx, m)| {
                    &m.id == id
                        && self
                            .develop_state
                            .selected_mask
                            .is_none_or(|sel| sel == idx)
                        && m.sub_masks.iter().any(|s| {
                            matches!(
                                s.ai_source(),
                                Some(
                                    rawr_core::AiMaskSource::ObjectBox { .. }
                                        | rawr_core::AiMaskSource::ObjectPrompt { .. }
                                )
                            )
                        })
                })
            })
        } else {
            None
        };
        if replace_mask_id.is_none() && self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI Object selection.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: if replace_mask_id.is_some() {
                tr("Refining AI Object...").to_owned()
            } else {
                tr("Selecting AI Object...").to_owned()
            },
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let prompt = rawr_ai::ObjectPromptInput {
                box_uv,
                points: points.clone(),
                brush_strokes: brush_strokes.clone(),
            };
            let generated = rawr_ai::generate_object_prompt_mask(
                &rgba16,
                w,
                h,
                &prompt,
                AI_MASK_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: Some("AI Object".to_owned()),
                source: Some(rawr_core::AiMaskSource::ObjectPrompt {
                    box_uv,
                    points,
                    brush_strokes,
                }),
                replace_mask_id,
            })));
            ctx.request_repaint();
        });
    }

    fn start_ai_object_remove(&mut self, strokes: Vec<[f32; 3]>, ctx: &Context) {
        if strokes.is_empty() || self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI Object Removal.").into());
            return;
        };
        let base_meta = self
            .decoded
            .as_ref()
            .map(|d| d.metadata.clone())
            .unwrap_or_default();
        let (tx, rx) = mpsc::channel();
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("AI Object Removal (Inpainting)...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mask_r8 = rasterize_remove_strokes_r8(&strokes, 256, 256, w, h);
            let res =
                rawr_ai::inpaint_object_removal(&rgba16, w, h, &mask_r8, 256, 256, &model_manager);
            let decoded = rgba16_srgb_to_linear_rec2020_decoded(
                res.width,
                res.height,
                &res.rgba16_srgb,
                base_meta,
                res.engine_label,
            );
            let cache_file = save_ai_layer_cache_to_dir(
                &ai_cache_dir,
                target_path.as_deref(),
                "remove",
                &decoded,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Inpainted {
                image: Arc::new(decoded),
                cache_file,
            })));
            ctx.request_repaint();
        });
    }

    fn start_super_resolution(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(decoded) = self.decoded.clone() else {
            self.error = Some(tr("No active photo loaded for Super Resolution.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("AI Super Resolution 2x...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = rawr_ai::super_resolution_2x(&decoded, &model_manager)
                .map(|(img, engine_label)| {
                    let cache_file = save_ai_layer_cache_to_dir(
                        &ai_cache_dir,
                        target_path.as_deref(),
                        "super_res",
                        &img,
                    );
                    AiJobResult::SuperRes {
                        image: Arc::new(img),
                        engine_label,
                        cache_file,
                    }
                })
                .map_err(|e| tr_format!("Super Resolution failed: {0}", e));
            let _ = tx.send(AiJobMsg::Done(res));
            ctx.request_repaint();
        });
    }

    fn start_remove_reflections(&mut self, strength: f32, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(base_decoded) = self
            .decoded
            .clone()
            .or_else(|| self.raw_original_decoded.clone())
        else {
            self.error = Some(tr("No active photo loaded for reflection removal.").into());
            return;
        };
        let strength = strength.clamp(0.0, 1.0);
        let (tx, rx) = mpsc::channel();
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("Removing glass reflections...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let cleaned = rawr_ai::remove_window_reflections(&base_decoded, strength);
            let cache_file = save_ai_layer_cache_to_dir(
                &ai_cache_dir,
                target_path.as_deref(),
                "remove",
                &cleaned,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::ReflectionsRemoved {
                image: Arc::new(cleaned),
                cache_file,
            })));
            ctx.request_repaint();
        });
    }

    fn start_remove_bg_people(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for background people removal.").into());
            return;
        };
        let base_meta = self
            .decoded
            .as_ref()
            .map(|d| d.metadata.clone())
            .unwrap_or_default();
        let (tx, rx) = mpsc::channel();
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("Removing background people...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let outcome = rawr_ai::remove_background_people(&rgba16, w, h, &model_manager).map(
                |(inpaint_res, count)| {
                    let decoded = rgba16_srgb_to_linear_rec2020_decoded(
                        inpaint_res.width,
                        inpaint_res.height,
                        &inpaint_res.rgba16_srgb,
                        base_meta,
                        inpaint_res.engine_label,
                    );
                    let cache_file = save_ai_layer_cache_to_dir(
                        &ai_cache_dir,
                        target_path.as_deref(),
                        "remove",
                        &decoded,
                    );
                    (Arc::new(decoded), count, cache_file)
                },
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::BgPeopleRemoved(outcome))));
            ctx.request_repaint();
        });
    }

    fn run_auto_upright(&mut self) {
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for Auto Upright.").into());
            return;
        };
        let sol = rawr_optics::detect_auto_upright(&rgba16, w, h);
        self.recipe.geometry.straighten_deg = sol.straighten_deg;
        self.recipe.geometry.perspective_v = sol.vertical_perspective;
        self.commit_with_label(tr("Auto Upright"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr_format!(
            "Auto Upright: Straighten {0} deg, Vertical {1}",
            format_args!("{:+.1}", sol.straighten_deg),
            format_args!("{:+.0}", sol.vertical_perspective)
        ));
    }

    fn run_guided_upright_solver(&mut self) {
        if self.recipe.geometry.upright_guides.len() < 2 {
            self.status_banner =
                Some(tr("Draw 2-4 reference lines along straight architectural edges").into());
            return;
        }
        let lines: Vec<UprightLine> = self
            .recipe
            .geometry
            .upright_guides
            .iter()
            .map(|g| UprightLine {
                start: g.start,
                end: g.end,
            })
            .collect();
        let sol = rawr_optics::solve_guided_upright(&lines);
        self.recipe.geometry.straighten_deg = sol.straighten_deg;
        self.recipe.geometry.perspective_v = sol.vertical_perspective;
        self.recipe.geometry.perspective_h = sol.horizontal_perspective;
        self.commit_with_label(tr("Guided Upright"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr_format!(
            "Guided Upright: Straighten {0} deg, V {1}, H {2}",
            format_args!("{:+.1}", sol.straighten_deg),
            format_args!("{:+.0}", sol.vertical_perspective),
            format_args!("{:+.0}", sol.horizontal_perspective)
        ));
    }

    fn toggle_reference_view(&mut self) {
        self.develop_state.reference_view_active = !self.develop_state.reference_view_active;
        if self.develop_state.reference_view_active && self.reference_photo.is_none() {
            self.reference_photo = self
                .entries
                .iter()
                .find(|e| Some(&e.path) != self.selected.as_ref() && !e.is_video)
                .map(|e| e.path.clone())
                .or_else(|| self.selected.clone());
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn apply_generated_ai_mask(&mut self, generated: GeneratedMask, custom_name: Option<&str>) {
        let source = Some(rawr_core::AiMaskSource::Target {
            target_id: generated.target.target_id().to_owned(),
        });
        self.apply_generated_ai_mask_with_source(generated, custom_name, source, None);
    }

    fn apply_generated_ai_mask_with_source(
        &mut self,
        generated: GeneratedMask,
        custom_name: Option<&str>,
        source: Option<rawr_core::AiMaskSource>,
        replace_mask_id: Option<&str>,
    ) {
        let is_object_source = matches!(
            source,
            Some(
                rawr_core::AiMaskSource::ObjectBox { .. }
                    | rawr_core::AiMaskSource::ObjectPrompt { .. }
            )
        );
        // Keep the sidecar name stable for numbering and translate only the status text.
        let base_name = custom_name.unwrap_or_else(|| generated.target.label());
        let display_name = match &source {
            Some(rawr_core::AiMaskSource::People {
                parts,
                person_index,
            }) if parts.len() == 1 => Self::people_mask_label(parts[0], *person_index),
            _ if is_object_source => tr("AI Object").to_owned(),
            _ => custom_name
                .unwrap_or_else(|| tr(generated.target.label()))
                .to_owned(),
        };
        let engine_label = generated.engine_label.clone();
        let elapsed_ms = generated.elapsed_ms;
        let sub = generated.into_submask_with_source(MaskCombineOp::Add, source);

        if let Some(target_id) = replace_mask_id
            && let Some(idx) = self.recipe.masks.iter().position(|m| m.id == target_id)
        {
            let mask = &mut self.recipe.masks[idx];
            if let Some(slot) = mask
                .sub_masks
                .iter_mut()
                .find(|s| matches!(s, rawr_core::SubMask::Raster { .. }))
            {
                *slot = sub;
            } else {
                mask.sub_masks.insert(0, sub);
            }
            mask.ai_stale = false;
            self.develop_state.selected_mask = Some(idx);
            self.develop_state.active_submask = 0;
            self.active_object_prompt_mask_id = Some(target_id.to_owned());
            if !self.canvas.tool.is_ai_object_select() {
                self.canvas.tool = ActiveCanvasTool::PanZoom;
            }
            self.overlays.selected_mask_overlay = Some(idx);
            self.error = None;
            self.status_banner = Some(tr_format!(
                "{0} refined in {1} ms ({2})",
                display_name,
                format_args!("{:.0}", elapsed_ms),
                display_engine(&engine_label)
            ));
            self.commit();
            self.gpu_dirty = true;
            return;
        }

        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        let idx = self.recipe.masks.len();
        let existing = self
            .recipe
            .masks
            .iter()
            .filter(|m| m.name == base_name || m.name.starts_with(&format!("{base_name} ")))
            .count();
        let name = if existing == 0 {
            base_name.to_owned()
        } else {
            format!("{base_name} {}", existing + 1)
        };
        let mut next_num = idx + 1;
        while self
            .recipe
            .masks
            .iter()
            .any(|m| m.id == format!("mask_{next_num}"))
        {
            next_num += 1;
        }
        let mask_id = format!("mask_{next_num}");
        self.recipe.masks.push(LocalMask {
            id: mask_id.clone(),
            name,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![sub],
            sub_mask_inverted: Vec::new(),
            raster_feather: 0.0,
            raster_expand: 0.0,
            auto_group: None,
            ai_stale: false,
            base_adjustments: None,
            adjustments: LocalAdjustments::default(),
        });
        self.develop_state.selected_mask = Some(idx);
        self.develop_state.active_submask = 0;
        if is_object_source {
            self.active_object_prompt_mask_id = Some(mask_id);
            if !self.canvas.tool.is_ai_object_select() {
                self.canvas.tool = ActiveCanvasTool::PanZoom;
            }
        } else {
            self.canvas.tool = ActiveCanvasTool::PanZoom;
        }
        self.overlays.selected_mask_overlay = Some(idx);
        self.error = None;
        self.status_banner = Some(tr_format!(
            "{0} ready in {1} ms ({2})",
            display_name,
            format_args!("{:.0}", elapsed_ms),
            display_engine(&engine_label)
        ));
        self.commit();
        self.gpu_dirty = true;
    }

    fn apply_auto_retouch_batch(
        &mut self,
        preset_name: &str,
        replace_group: Option<&str>,
        masks: Vec<LocalMask>,
        skipped_empty: &[String],
        engine_label: &str,
        elapsed_ms: f32,
    ) {
        if let Some(group) = replace_group {
            self.recipe
                .masks
                .retain(|m| m.auto_group.as_deref() != Some(group));
            self.develop_state.suite_amount = 1.0;
        }

        let first_added_idx = self.recipe.masks.len();
        let mut used_ids: HashSet<String> =
            self.recipe.masks.iter().map(|m| m.id.clone()).collect();
        let mut id_seq = self.recipe.masks.len() + 1;
        let mut added_count = 0usize;
        let mut dropped_for_limit = 0usize;

        for mut mask in masks {
            if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
                dropped_for_limit += 1;
                continue;
            }
            let base_name = mask.name.clone();
            let existing = self
                .recipe
                .masks
                .iter()
                .filter(|m| m.name == base_name || m.name.starts_with(&format!("{base_name} ")))
                .count();
            if existing > 0 {
                mask.name = format!("{base_name} {}", existing + 1);
            }
            let unique_id = loop {
                let candidate = format!("mask_retouch_{id_seq}_{}", added_count + 1);
                id_seq += 1;
                if used_ids.insert(candidate.clone()) {
                    break candidate;
                }
            };
            mask.id = unique_id;
            self.recipe.masks.push(mask);
            added_count += 1;
        }

        if added_count > 0 {
            self.develop_state.selected_mask = Some(first_added_idx);
            self.develop_state.active_submask = 0;
            self.canvas.tool = ActiveCanvasTool::PanZoom;
            // Keep ruby overlay off so the retouched face/skin improvement is immediately visible;
            // user can press 'O' anytime to inspect the mask region.
            self.overlays.selected_mask_overlay = None;
            self.error = None;

            let mut msg = tr_format!(
                "{0}: {1} retouch mask(s) in {2} ms ({3})",
                preset_name,
                added_count,
                format_args!("{:.0}", elapsed_ms),
                display_engine(engine_label)
            );
            if !skipped_empty.is_empty() {
                msg.push_str(&tr_format!(
                    " | skipped empty: {0}",
                    skipped_empty.join(", ")
                ));
            }
            if dropped_for_limit > 0 {
                msg.push_str(&tr_format!(
                    " | {0} omitted ({1} mask limit)",
                    dropped_for_limit,
                    MAX_LOCAL_MASKS
                ));
            }
            self.status_banner = Some(msg);
            self.commit_with_label(tr_format!("Auto Retouch: {0}", preset_name));
            self.gpu_dirty = true;
        } else {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "{0}: no visible portrait features detected to mask.",
                preset_name
            ));
        }
    }

    fn start_ai_denoise(&mut self, strength: f32, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(decoded) = self
            .raw_original_decoded
            .clone()
            .or_else(|| self.decoded.clone())
        else {
            return;
        };
        let strength = strength.clamp(0.0, 1.0);
        let selected_model = self.develop_state.selected_denoise_model;
        let is_bayer = rawr_ai::is_bayer_decoded(&decoded);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let initial_label = if ModelManager::onnx_feature_enabled()
            && let Some((spec, _)) = self
                .develop_state
                .model_manager
                .resolve_denoise_model(selected_model, is_bayer)
        {
            tr_format!("{0}: Loading model...", tr(spec.id.label()))
        } else {
            tr_format!(
                "AI Denoise ({0}%)...",
                format_args!("{:.0}", strength * 100.0)
            )
        };
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: initial_label,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = true;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let result = rawr_ai::denoise_decoded_image_with_selection(
                &decoded,
                strength,
                selected_model,
                &model_manager,
                &cancel_flag,
                |done, total| {
                    let _ = progress_tx.send(AiJobMsg::Progress(tr_format!(
                        "AI Denoise: {0}/{1} tiles...",
                        done,
                        total
                    )));
                    progress_ctx.request_repaint();
                },
            );
            match result {
                Ok(denoised) => {
                    let cache_file = save_ai_layer_cache_to_dir(
                        &ai_cache_dir,
                        target_path.as_deref(),
                        "denoise",
                        &denoised,
                    );
                    let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                        image: Arc::new(denoised),
                        cache_file,
                        strength,
                    })));
                }
                Err(AiError::Cancelled) => {
                    let _ = tx.send(AiJobMsg::Cancelled);
                }
                Err(err) => {
                    let _ = tx.send(AiJobMsg::Done(Err(tr_format!(
                        "AI Denoise failed: {0}",
                        err
                    ))));
                }
            }
            ctx.request_repaint();
        });
    }

    fn cancel_ai_job(&mut self) {
        if let Some(job) = &mut self.pending_ai
            && let Some(flag) = &job.cancel_flag
        {
            flag.store(true, Ordering::Release);
            job.label = tr("Cancelling AI Denoise...").to_owned();
            self.develop_state.ai_busy_label = Some(job.label.clone());
            self.status_banner = Some(tr("Cancelling AI Denoise...").to_owned());
        }
    }

    fn start_model_downloads(&mut self, targets: Vec<ModelDownloadTarget>, ctx: &Context) {
        // Some tiers and the denoise catalog share files. Deduplicate by destination,
        // including downloads already started from Develop or People.
        let mut filenames: HashSet<_> = self
            .pending_download_queue
            .iter()
            .map(ModelDownloadTarget::default_filename)
            .collect();
        if let Some(dl) = &self.pending_download {
            filenames.insert(dl.target.default_filename());
        }
        if let Some(dl) = &self.pending_face_download {
            filenames.insert(ModelDownloadTarget::Face(dl.id).default_filename());
        }
        let mgr = &self.develop_state.model_manager;
        let queue_len = self.pending_download_queue.len();
        self.pending_download_queue
            .extend(targets.into_iter().filter(|target| {
                let filename = target.default_filename();
                !filename.is_empty()
                    && filenames.insert(filename)
                    && target.installed_size_bytes(mgr).is_none()
            }));
        if (self.pending_download.is_some() || self.pending_face_download.is_some())
            && let Some(target) = self.pending_download_queue.get(queue_len)
        {
            self.status_banner = Some(tr_format!("Queued download of {0}.", target.display_name()));
        }
        self.start_next_model_download(ctx);
    }

    fn start_next_model_download(&mut self, ctx: &Context) {
        if self.pending_download.is_some() || self.pending_face_download.is_some() {
            return;
        }
        while let Some(target) = self.pending_download_queue.pop_front() {
            // A queued file could have been imported since the batch started.
            if target
                .installed_size_bytes(&self.develop_state.model_manager)
                .is_some()
            {
                continue;
            }
            self.model_download_error = None;
            self.error = None;
            match target {
                ModelDownloadTarget::Catalog(kind, tier) => {
                    self.start_model_download(kind, tier, ctx)
                }
                ModelDownloadTarget::Denoise(id) => self.start_denoise_model_download(id, ctx),
                ModelDownloadTarget::Face(id) => self.start_face_model_download(id, ctx),
                ModelDownloadTarget::GenerativeFill(id) => {
                    self.start_generative_fill_model_download(id, ctx)
                }
            }
            break;
        }
    }

    fn finish_model_download(
        &mut self,
        target: ModelDownloadTarget,
        result: Result<PathBuf, AiError>,
        ctx: &Context,
    ) {
        let name = target.display_name();
        match result {
            Ok(path) => {
                self.develop_state.invalidate_model_status_cache();
                self.error = None;
                let size_mb = target
                    .installed_size_bytes(&self.develop_state.model_manager)
                    .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| format!("~{} MB", target.approx_size_mb()));
                let default_name = target.default_filename();
                let file_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&default_name);
                self.status_banner = Some(tr_format!(
                    "Installed {0} ({1}) - {2}",
                    name,
                    size_mb,
                    file_name
                ));
                self.start_next_model_download(ctx);
            }
            Err(AiError::Cancelled) => {
                self.pending_download_queue.clear();
                self.status_banner = Some(tr_format!("Cancelled download of {0}.", name));
            }
            Err(e) => {
                self.pending_download_queue.clear();
                self.model_download_error =
                    Some(tr_format!("Failed to download {0}: {1}", name, e));
                self.error.clone_from(&self.model_download_error);
            }
        }
    }

    fn start_model_download(&mut self, kind: AiModelKind, tier: ModelTier, ctx: &Context) {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let denoise_model = match (kind, tier) {
            (AiModelKind::NeuralDenoise, ModelTier::Standard) => Some(DenoiseModelId::ScunetPsnr),
            (AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda) => {
                Some(DenoiseModelId::NafnetSiddW64)
            }
            _ => None,
        };
        self.pending_download = Some(PendingModelDownload {
            target: ModelDownloadTarget::Catalog(kind, tier),
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.develop_state.active_download = Some(DownloadProgress {
            kind,
            tier,
            denoise_model,
            bytes_downloaded: 0,
            total_bytes: None,
        });
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let result =
                model_manager.download_model_for_tier(kind, tier, &cancel_flag, |progress| {
                    let _ = progress_tx.send(ModelDownloadMsg::Progress(progress));
                    progress_ctx.request_repaint();
                });
            let _ = tx.send(ModelDownloadMsg::Done(result));
            ctx.request_repaint();
        });
    }

    fn start_denoise_model_download(&mut self, id: DenoiseModelId, ctx: &Context) {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let tier = match id {
            DenoiseModelId::NafnetSiddW64 => ModelTier::NvidiaCuda,
            _ => ModelTier::Standard,
        };
        self.pending_download = Some(PendingModelDownload {
            target: ModelDownloadTarget::Denoise(id),
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.develop_state.active_download = Some(DownloadProgress {
            kind: AiModelKind::NeuralDenoise,
            tier,
            denoise_model: Some(id),
            bytes_downloaded: 0,
            total_bytes: None,
        });
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let result = model_manager.download_denoise_model(id, &cancel_flag, |progress| {
                let _ = progress_tx.send(ModelDownloadMsg::Progress(progress));
                progress_ctx.request_repaint();
            });
            let _ = tx.send(ModelDownloadMsg::Done(result));
            ctx.request_repaint();
        });
    }

    fn start_face_model_download(&mut self, id: FaceModelId, ctx: &Context) {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_face_download = Some(PendingFaceDownload {
            id,
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.people_state.face_download_status =
            Some(tr_format!("Downloading {0}...", tr(id.label())));
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let res = model_manager.download_face_model(id, &cancel_flag, |dl, tot| {
                let _ = progress_tx.send(FaceDownloadMsg::Progress(dl, tot));
                progress_ctx.request_repaint();
            });
            let _ = tx.send(FaceDownloadMsg::Done(res));
            ctx.request_repaint();
        });
    }

    fn start_generative_fill_model_download(&mut self, id: GenerativeFillModelId, ctx: &Context) {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_download = Some(PendingModelDownload {
            target: ModelDownloadTarget::GenerativeFill(id),
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.develop_state.active_download = Some(DownloadProgress {
            kind: AiModelKind::ObjectRemove,
            tier: ModelTier::Standard,
            denoise_model: None,
            bytes_downloaded: 0,
            total_bytes: None,
        });
        self.gen_fill_download_progress = Some(GenerativeFillDownloadProgress {
            model_id: id,
            file_index: 1,
            file_count: ModelManager::generative_fill_spec(id).files.len(),
            file_label: "Preparing...".to_owned(),
            bytes_downloaded: 0,
            total_bytes: None,
        });
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let result =
                model_manager.download_generative_fill_model(id, &cancel_flag, |progress| {
                    let _ = progress_tx.send(ModelDownloadMsg::GenFillProgress(progress));
                    progress_ctx.request_repaint();
                });
            let _ = tx.send(ModelDownloadMsg::Done(result));
            ctx.request_repaint();
        });
    }

    fn delete_generative_fill_model(&mut self, id: GenerativeFillModelId) {
        if self.pending_download.is_some() {
            return;
        }
        let spec = ModelManager::generative_fill_spec(id);
        match self
            .develop_state
            .model_manager
            .delete_generative_fill_model(id)
        {
            Ok(()) => {
                self.develop_state.invalidate_model_status_cache();
                self.error = None;
                self.status_banner = Some(tr_format!("Removed {0}.", spec.name));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to delete {0}: {1}", spec.name, e));
            }
        }
    }

    fn start_download_all_mask_models(&mut self, tier: ModelTier, ctx: &Context) {
        let targets = ModelManager::catalog_for_tier(tier)
            .into_iter()
            .filter(|spec| {
                !matches!(
                    spec.kind,
                    AiModelKind::NeuralDenoise
                        | AiModelKind::SuperResolution
                        | AiModelKind::ObjectRemove
                )
            })
            .map(|spec| ModelDownloadTarget::Catalog(spec.kind, tier))
            .collect();
        self.start_model_downloads(targets, ctx);
    }

    fn cancel_model_downloads(&mut self) {
        self.pending_download_queue.clear();
        if let Some(dl) = &self.pending_download {
            dl.cancel_flag.store(true, Ordering::Release);
            self.status_banner = Some(tr_format!(
                "Cancelling download of {0}...",
                dl.target.display_name()
            ));
        }
        if let Some(dl) = &self.pending_face_download {
            dl.cancel_flag.store(true, Ordering::Release);
            self.people_state.face_download_status = Some(tr_format!(
                "Cancelling download of {0}...",
                tr(dl.id.label())
            ));
        }
    }

    fn import_local_denoise_model(&mut self, id: DenoiseModelId) {
        if self.pending_download.is_some() {
            return;
        }
        let Some(spec) = ModelManager::denoise_spec(id) else {
            return;
        };
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr_format!("Import ONNX Weights for {0}", spec.name))
            .add_filter(tr("ONNX Model"), &["onnx"])
            .pick_file()
        else {
            return;
        };
        match self
            .develop_state
            .model_manager
            .import_local_denoise_model(id, &path)
        {
            Ok(_) => {
                self.develop_state.invalidate_model_status_cache();
                self.error = None;
                let size_mb = self
                    .develop_state
                    .model_manager
                    .installed_denoise_size_bytes(id)
                    .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| format!("~{} MB", spec.approx_size_mb));
                self.status_banner = Some(tr_format!("Imported {0} ({1}).", spec.name, size_mb));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to import {0}: {1}", spec.name, e));
            }
        }
    }

    fn delete_denoise_model(&mut self, id: DenoiseModelId) {
        if self.pending_download.is_some() {
            return;
        }
        let Some(spec) = ModelManager::denoise_spec(id) else {
            return;
        };
        match self.develop_state.model_manager.delete_denoise_model(id) {
            Ok(()) => {
                self.develop_state.invalidate_model_status_cache();
                self.error = None;
                self.status_banner = Some(tr_format!("Removed {0}.", spec.name));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to delete {0}: {1}", spec.name, e));
            }
        }
    }

    fn import_local_model(&mut self, kind: AiModelKind, tier: ModelTier) {
        if self.pending_download.is_some() {
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Import ONNX Model (.onnx)"))
            .add_filter(tr("ONNX Model"), &["onnx"])
            .pick_file()
        else {
            return;
        };
        self.import_local_model_from_path(kind, tier, &path);
    }

    fn import_local_model_from_path(&mut self, kind: AiModelKind, tier: ModelTier, path: &Path) {
        let spec = ModelManager::spec_for_tier(kind, tier);
        match self
            .develop_state
            .model_manager
            .import_local_model_for_tier(kind, tier, path)
        {
            Ok(_) => {
                self.develop_state.invalidate_model_status_cache();
                self.error = None;
                let size_mb = self
                    .develop_state
                    .model_manager
                    .installed_size_bytes_for_tier(kind, tier)
                    .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| format!("~{} MB", spec.approx_size_mb));
                self.status_banner = Some(tr_format!("Imported {0} ({1}).", spec.name, size_mb));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to import {0}: {1}", spec.name, e));
            }
        }
    }

    fn delete_ai_model(&mut self, kind: AiModelKind, tier: ModelTier) {
        if self.pending_download.is_some() {
            return;
        }
        let spec = ModelManager::spec_for_tier(kind, tier);
        match self
            .develop_state
            .model_manager
            .delete_model_for_tier(kind, tier)
        {
            Ok(()) => {
                self.develop_state.invalidate_model_status_cache();
                self.error = None;
                self.status_banner = Some(tr_format!(
                    "Removed {0} (reverted to Built-in Fallback).",
                    spec.name
                ));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to delete {0}: {1}", spec.name, e));
            }
        }
    }

    fn start_hdr_merge(&mut self, ctx: &Context) {
        if self.pending_merge.is_some() {
            return;
        }
        let Some(paths) = rfd::FileDialog::new()
            .set_title(tr("Select 2+ Bracketed Photos for HDR Merge"))
            .add_filter(
                tr("Photos"),
                &[RAW_EXTENSIONS, STANDARD_EXTENSIONS].concat(),
            )
            .add_filter(tr("Camera RAW"), RAW_EXTENSIONS)
            .add_filter(tr("Standard images"), STANDARD_EXTENSIONS)
            .pick_files()
        else {
            return;
        };
        if paths.len() < 2 {
            self.error = Some(tr("Select at least 2 bracketed photos for HDR Merge.").into());
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_merge = Some(PendingMergeJob {
            session_id: self.photo_session_id,
            label: tr_format!("Merging {0} HDR brackets...", paths.len()),
            rx,
        });
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = paths
                .par_iter()
                .map(|p| {
                    let decoded = DecodeChain::new()
                        .decode_path(p)
                        .map_err(|e| tr_format!("Failed to decode {0}: {1}", p.display(), e))?;
                    rawr_merge::LinearFrame::from_decoded(&decoded).map_err(|e| {
                        tr_format!("Failed to prepare HDR frame {0}: {1}", p.display(), e)
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|frames| {
                    rawr_merge::hdr::merge_hdr_brackets_owned(frames, &HdrMergeOptions::default())
                        .map(Arc::new)
                        .map_err(|e| tr_format!("HDR merge failed: {0}", e))
                });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    fn start_panorama_stitch(&mut self, ctx: &Context) {
        if self.pending_merge.is_some() {
            return;
        }
        let Some(paths) = rfd::FileDialog::new()
            .set_title(tr("Select 2+ Overlapping Photos for Panorama"))
            .add_filter(
                tr("Photos"),
                &[RAW_EXTENSIONS, STANDARD_EXTENSIONS].concat(),
            )
            .add_filter(tr("Camera RAW"), RAW_EXTENSIONS)
            .add_filter(tr("Standard images"), STANDARD_EXTENSIONS)
            .pick_files()
        else {
            return;
        };
        if paths.len() < 2 {
            self.error =
                Some(tr("Select at least 2 overlapping photos for Panorama Stitch.").into());
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_merge = Some(PendingMergeJob {
            session_id: self.photo_session_id,
            label: tr_format!("Stitching {0} panorama frames...", paths.len()),
            rx,
        });
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = paths
                .par_iter()
                .map(|p| {
                    let decoded = DecodeChain::new()
                        .decode_path(p)
                        .map_err(|e| tr_format!("Failed to decode {0}: {1}", p.display(), e))?;
                    rawr_merge::LinearFrame::from_decoded(&decoded).map_err(|e| {
                        tr_format!("Failed to prepare panorama frame {0}: {1}", p.display(), e)
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|frames| {
                    rawr_merge::pano::stitch_panorama_owned(frames, &PanoramaOptions::default())
                        .map(Arc::new)
                        .map_err(|e| tr_format!("Panorama stitch failed: {0}", e))
                });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    fn start_focus_stack(&mut self, ctx: &Context) {
        self.start_focus_stack_with_options(self.focus_stack_options.clone(), ctx);
    }

    fn start_focus_stack_with_options(&mut self, options: FocusStackOptions, ctx: &Context) {
        if self.focus_stack_rx.is_some() {
            return;
        }
        let paths = self.ordered_selected_paths();
        if paths.len() < 2 {
            self.status_banner =
                Some(tr("Select 2 or more photos in Library/Filmstrip to Focus Stack").into());
            return;
        }
        let out_path = unique_focus_stack_dng_path(&paths[0]);
        let (tx, rx) = mpsc::channel();
        self.focus_stack_rx = Some(rx);
        self.error = None;
        self.status_banner = Some(tr_format!("Focus stacking {0} photos...", paths.len()));
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = paths
                .par_iter()
                .map(|p| {
                    DecodeChain::new()
                        .decode_path(p)
                        .map_err(|e| tr_format!("Failed to decode {0}: {1}", p.display(), e))
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|frames| {
                    rawr_merge::focus_stack::merge_focus_stack_decoded_owned(frames, &options)
                        .map_err(|e| tr_format!("Focus Stack failed: {0}", e))
                })
                .and_then(|merged| match &merged.pixels {
                    DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
                        write_linear_dng_from_linear_rec2020_f16(
                            &out_path,
                            merged.width,
                            merged.height,
                            rgba_f16,
                            None,
                        )
                        .map(|()| out_path.clone())
                        .map_err(|e| tr_format!("Failed to write Focus Stack DNG: {0}", e))
                    }
                    DecodedPixels::RawMosaic { .. } => {
                        Err(tr("Focus Stack returned unexpected mosaic buffer").to_owned())
                    }
                });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    fn show_focus_stack_dialog(&mut self, ctx: &Context) {
        if !self.focus_stack_dialog_open {
            return;
        }
        let mut open = self.focus_stack_dialog_open;
        let selected_count = self.ordered_selected_paths().len();
        let busy = self.focus_stack_rx.is_some();
        let mut run_clicked = false;
        let mut cancel_clicked = false;

        let frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Focus Stack Options"))
            .id(egui::Id::unique("rawr_focus_stack_options_dialog"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(frame)
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.set_min_width(340.0);
                ui.label(
                    RichText::new(tr_format!("Selected bracket: {0} photo(s)", selected_count))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                ui.checkbox(
                    &mut self.focus_stack_options.align_frames,
                    tr("Align Frames (Ward MTB)"),
                )
                .on_hover_text(
                    tr("Compensate translation drift between focus steps before fusing."),
                );
                ui.add_enabled(
                    self.focus_stack_options.align_frames,
                    egui::Checkbox::new(
                        &mut self.focus_stack_options.compensate_breathing,
                        tr("Compensate Focus Breathing (Scale)"),
                    ),
                )
                .on_hover_text(
                    tr("Compensate radial magnification shift (lens focus breathing) across focus planes."),
                );
                ui.checkbox(
                    &mut self.focus_stack_options.use_pyramid_fusion,
                    tr("Multi-Scale Pyramid Fusion"),
                )
                .on_hover_text(
                    tr("Use Burt-Adelson multi-scale Laplacian pyramid fusion for halo-free transitions."),
                );

                ui.add_space(6.0);
                egui::Grid::new("rawr_focus_stack_params_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new(tr("Smooth Radius")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(&mut self.focus_stack_options.smooth_radius, 0..=12)
                                .suffix(" px"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Sharpness Power")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(
                                &mut self.focus_stack_options.sharpness_power,
                                1.0..=6.0,
                            )
                            .fixed_decimals(1),
                        );
                        ui.end_row();
                    });

                if selected_count < 2 {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            tr("Select 2 or more photos in Library/Filmstrip to Focus Stack."),
                        )
                        .size(11.0)
                        .color(Color32::from_rgb(234, 179, 8)),
                    );
                }

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let run_label = tr_format!("Run Focus Stack ({0} photos)", selected_count);
                        if ui
                            .add_enabled(selected_count >= 2 && !busy, egui::Button::new(run_label))
                            .clicked()
                        {
                            run_clicked = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            cancel_clicked = true;
                        }
                    });
                });
            });

        if cancel_clicked {
            open = false;
        }
        if run_clicked {
            open = false;
            self.start_focus_stack(ctx);
        }
        self.focus_stack_dialog_open = open;
    }

    fn sync_compose_base(&mut self) {
        if self.decoded.is_none()
            || self
                .compose
                .is_base_synced(self.selected.as_deref(), self.compose_base_revision)
        {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            return;
        };
        let (out_w, out_h, rgba8) =
            rgba16_to_rgba8_downscaled(w, h, &rgba16, COMPOSE_MAX_BASE_EDGE);
        self.compose.set_base_rgba8(
            out_w,
            out_h,
            rgba8,
            self.selected.clone(),
            self.compose_base_revision,
        );
    }

    fn readback_or_compose_base_rgba16(&mut self) -> Option<(u32, u32, Vec<u16>)> {
        if let Some(buf) = self.readback_or_fallback_rgba16() {
            return Some(buf);
        }
        self.compose.base_rgba8_slice().map(|(w, h, rgba8)| {
            let rgba16 = rgba8.iter().map(|&b| u16::from(b) * 257).collect();
            (w, h, rgba16)
        })
    }

    fn start_compose_ai_mask(&mut self, layer_id: String, kind: ComposeAiMaskKind, ctx: &Context) {
        if self.compose_ai_rx.is_some() {
            self.compose.status_note = Some(tr("AI mask task already running...").to_owned());
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_compose_base_rgba16() else {
            self.error = Some(tr("No developed image available for Compose AI masking.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.compose_ai_rx = Some((self.photo_session_id, self.selected.clone(), rx));
        self.compose.status_note = Some(tr_format!("Generating {0} mask...", tr(kind.label())));
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = match kind {
                ComposeAiMaskKind::Subject => rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Subject,
                    AI_MASK_DIM,
                    &model_manager,
                ),
                ComposeAiMaskKind::Sky => rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Sky,
                    AI_MASK_DIM,
                    &model_manager,
                ),
                ComposeAiMaskKind::Depth => rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Depth,
                    AI_MASK_DIM,
                    &model_manager,
                ),
                ComposeAiMaskKind::PeopleFace => rawr_ai::generate_people_part_mask(
                    &rgba16,
                    w,
                    h,
                    PeopleMaskPart::FaceSkin,
                    AI_MASK_DIM,
                    &model_manager,
                ),
            };
            let mask = ComposeLayerMask::new(generated.width, generated.height, generated.alpha_r8);
            let _ = tx.send(ComposeAiTaskResult::LayerMask {
                layer_id,
                kind,
                mask,
                engine_label: generated.engine_label,
                elapsed_ms: generated.elapsed_ms,
            });
            ctx.request_repaint();
        });
    }

    fn start_compose_ai_sky_replacement(&mut self, preset: BuiltinSkyPreset, ctx: &Context) {
        if self.compose_ai_rx.is_some() {
            self.compose.status_note = Some(tr("AI mask task already running...").to_owned());
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_compose_base_rgba16() else {
            self.error = Some(tr("No developed image available for AI Sky Replacement.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.compose_ai_rx = Some((self.photo_session_id, self.selected.clone(), rx));
        self.compose.status_note =
            Some(tr_format!("Generating AI Sky '{0}'...", tr(preset.label())));
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_semantic_mask_with_models(
                &rgba16,
                w,
                h,
                AiMaskTarget::Sky,
                AI_MASK_DIM,
                &model_manager,
            );
            let mask = ComposeLayerMask::new(generated.width, generated.height, generated.alpha_r8);
            let _ = tx.send(ComposeAiTaskResult::SkyReplacement {
                preset,
                mask,
                engine_label: generated.engine_label,
                elapsed_ms: generated.elapsed_ms,
            });
            ctx.request_repaint();
        });
    }

    fn autosave_compose_if_dirty(&mut self) {
        if !self.compose.needs_autosave() {
            return;
        }
        let Some(photo_path) = self
            .compose
            .doc
            .base_photo_path
            .as_deref()
            .or(self.selected.as_deref())
        else {
            return;
        };
        let sidecar_path = ComposeDocument::sidecar_path_for(photo_path);
        match self.compose.doc.save_to_path(&sidecar_path) {
            Ok(()) => {
                self.compose.mark_saved();
            }
            Err(e) => {
                tracing::warn!(
                    "Failed to auto-save Compose sidecar {}: {e}",
                    sidecar_path.display()
                );
            }
        }
    }

    fn build_active_export_metadata(&self) -> ExportSourceMetadata {
        let active_entry = self.selected.as_ref().and_then(|p| {
            self.entries
                .iter()
                .find(|e| &e.path == p)
                .or_else(|| self.all.iter().find(|e| &e.path == p))
        });
        Self::build_export_metadata(
            self.selected.as_deref(),
            active_entry,
            &self.sidecar,
            self.decoded.as_deref(),
        )
    }

    fn render_compose_base_full_res_rgba16_with_gpu(
        decoded: Option<&DecodedImage>,
        fallback_base: Option<(u32, u32, Vec<u8>)>,
        recipe: &EditRecipe,
        gpu_opt: &mut Option<HeadlessGpu>,
    ) -> Option<(u32, u32, Vec<u16>)> {
        if let Some(src) = decoded
            && let Some(gpu) = gpu_opt.as_mut()
        {
            if let Some(dcp_path) = recipe.dcp_path.as_deref()
                && let Ok(mat) = load_matrix(Path::new(dcp_path))
            {
                gpu.pipeline
                    .set_dcp_matrix(&gpu.device, &gpu.queue, Some(mat));
            }
            if let Some(lut_path) = recipe.lut_path.as_deref()
                && let Ok(lut) = Lut3D::from_file(Path::new(lut_path))
            {
                gpu.pipeline
                    .set_cube_lut(&gpu.device, &gpu.queue, Some(&lut));
            }
            if let Some((w, h, rgba16)) =
                gpu.pipeline
                    .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, src, recipe)
                && w > 0
                && h > 0
            {
                return Some((w, h, rgba16));
            }
        }
        fallback_base.map(|(w, h, rgba8)| {
            let rgba16: Vec<u16> = rgba8.par_iter().map(|&b| u16::from(b) * 257).collect();
            (w, h, rgba16)
        })
    }

    fn start_compose_ai_selection(&mut self, kind: ComposeAiMaskKind, ctx: &Context) {
        if self.compose_ai_rx.is_some() {
            self.compose.status_note = Some(tr("AI mask task already running...").to_owned());
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_compose_base_rgba16() else {
            self.error = Some(tr("No developed image available for Compose AI selection.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.compose_ai_rx = Some((self.photo_session_id, self.selected.clone(), rx));
        self.compose.status_note =
            Some(tr_format!("Generating {0} selection...", tr(kind.label())));
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = match kind {
                ComposeAiMaskKind::Subject => rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Subject,
                    AI_MASK_DIM,
                    &model_manager,
                ),
                ComposeAiMaskKind::Sky => rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Sky,
                    AI_MASK_DIM,
                    &model_manager,
                ),
                ComposeAiMaskKind::Depth => rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Depth,
                    AI_MASK_DIM,
                    &model_manager,
                ),
                ComposeAiMaskKind::PeopleFace => rawr_ai::generate_people_part_mask(
                    &rgba16,
                    w,
                    h,
                    PeopleMaskPart::FaceSkin,
                    AI_MASK_DIM,
                    &model_manager,
                ),
            };
            let mask = ComposeLayerMask::new(generated.width, generated.height, generated.alpha_r8);
            let _ = tx.send(ComposeAiTaskResult::AiSelection {
                kind,
                mask,
                engine_label: generated.engine_label,
                elapsed_ms: generated.elapsed_ms,
            });
            ctx.request_repaint();
        });
    }

    fn start_compose_content_aware_fill(&mut self, ctx: &Context) {
        if self.compose_ai_rx.is_some() {
            self.compose.status_note = Some(tr("AI task already running...").to_owned());
            return;
        }
        let Some(sel) = self.compose.selection.clone() else {
            self.compose.status_note =
                Some(tr("Create a selection first to run Content-Aware Fill.").to_owned());
            return;
        };
        if sel.width == 0 || sel.height == 0 || sel.alpha_r8.is_empty() {
            self.compose.status_note =
                Some(tr("Create a selection first to run Content-Aware Fill.").to_owned());
            return;
        }
        let gpu_pair = self.render_state.as_ref().map(|rs| (&rs.device, &rs.queue));
        let Some((w, h, comp_rgba8)) = self.compose.current_uncropped_composite_rgba8(gpu_pair)
        else {
            self.error = Some(tr("No composite available for Content-Aware Fill.").into());
            return;
        };
        let rgba16_srgb: Vec<u16> = comp_rgba8.par_iter().map(|&b| u16::from(b) * 257).collect();
        let (tx, rx) = mpsc::channel();
        self.compose_ai_rx = Some((self.photo_session_id, self.selected.clone(), rx));
        self.compose.status_note = Some(tr("Running Content-Aware Fill...").to_owned());
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let result = rawr_ai::inpaint_object_removal(
                &rgba16_srgb,
                w,
                h,
                &sel.alpha_r8,
                sel.width,
                sel.height,
                &model_manager,
            );
            let filled_rgba8: Vec<u8> = result
                .rgba16_srgb
                .par_iter()
                .map(|&v| ((u32::from(v) * 255 + 32768) / 65535) as u8)
                .collect();
            let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(ComposeAiTaskResult::ContentAwareFill {
                width: result.width,
                height: result.height,
                filled_rgba8,
                engine_label: result.engine_label,
                elapsed_ms,
            });
            ctx.request_repaint();
        });
    }

    fn start_compose_generative_fill(&mut self, req: ComposeGenerativeFillRequest, ctx: &Context) {
        if self.compose_ai_rx.is_some() || self.pending_gen_fill.is_some() {
            self.compose.status_note = Some(tr("AI task already running...").to_owned());
            return;
        }
        let Some(sel) = self.compose.selection.clone() else {
            self.compose.status_note =
                Some(tr("Create a selection first to run Generative Fill.").to_owned());
            return;
        };
        if sel.width == 0 || sel.height == 0 || sel.alpha_r8.is_empty() {
            self.compose.status_note =
                Some(tr("Create a selection first to run Generative Fill.").to_owned());
            return;
        }
        let gpu_pair = self.render_state.as_ref().map(|rs| (&rs.device, &rs.queue));
        let Some((w, h, comp_rgba8)) = self.compose.current_uncropped_composite_rgba8(gpu_pair)
        else {
            self.error = Some(tr("No composite available for Generative Fill.").into());
            return;
        };
        let rgba16_srgb: Vec<u16> = comp_rgba8.par_iter().map(|&b| u16::from(b) * 257).collect();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_gen_fill = Some(PendingComposeGenFill {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.compose.gen_fill_running = true;
        self.compose.gen_fill_progress = Some(tr("Starting Generative Fill...").to_owned());
        self.compose.status_note = Some(tr("Running Generative Fill...").to_owned());

        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let ai_req = GenerativeFillRequest {
                prompt: req.prompt.clone(),
                negative_prompt: req.negative_prompt.clone(),
                model_id: req.model_id,
                auto_select_model: req.auto_select_model,
                num_variations: req.num_variations,
                seed: req.seed,
                steps: req.steps,
                guidance_scale: req.guidance_scale,
            };
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let res = rawr_ai::generative_fill(
                &rgba16_srgb,
                w,
                h,
                &sel.alpha_r8,
                sel.width,
                sel.height,
                &ai_req,
                &model_manager,
                &cancel_flag,
                |p| {
                    let _ = progress_tx.send(ComposeGenFillMsg::Progress(p.stage));
                    progress_ctx.request_repaint();
                },
            );
            match res {
                Ok(gf) => {
                    let variants: Vec<(u64, Vec<u8>)> = gf
                        .variants
                        .into_iter()
                        .map(|v| {
                            let rgba8: Vec<u8> = v
                                .rgba16_srgb
                                .par_iter()
                                .map(|&px| ((u32::from(px) * 255 + 32768) / 65535) as u8)
                                .collect();
                            (v.seed, rgba8)
                        })
                        .collect();
                    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
                    let _ = tx.send(ComposeGenFillMsg::Done(Ok(ComposeGenFillOutcome {
                        prompt: req.prompt,
                        negative_prompt: req.negative_prompt,
                        steps: req.steps,
                        guidance_scale: req.guidance_scale,
                        width: gf.width,
                        height: gf.height,
                        variants,
                        engine_label: gf.engine_label,
                        elapsed_ms,
                    })));
                }
                Err(AiError::Cancelled) => {
                    let _ = tx.send(ComposeGenFillMsg::Cancelled);
                }
                Err(err) => {
                    let _ = tx.send(ComposeGenFillMsg::Done(Err(tr_format!(
                        "Generative Fill failed: {0}",
                        err
                    ))));
                }
            }
            ctx.request_repaint();
        });
    }

    fn cancel_compose_generative_fill(&mut self) {
        if let Some(job) = &self.pending_gen_fill {
            job.cancel_flag.store(true, Ordering::Release);
            self.compose.gen_fill_progress = Some(tr("Cancelling...").to_owned());
            self.compose.status_note = Some(tr("Cancelling Generative Fill...").to_owned());
        }
    }

    fn save_compose_rawrcomp(&mut self) {
        let target = self
            .selected
            .as_deref()
            .or(self.compose.doc.base_photo_path.as_deref())
            .map(ComposeDocument::sidecar_path_for)
            .or_else(|| {
                rfd::FileDialog::new()
                    .set_title(tr("Save Compose Layer Sidecar (.rawrcomp)"))
                    .add_filter(tr("RAWr Compose Sidecar"), &["rawrcomp"])
                    .set_file_name("untitled.rawrcomp")
                    .save_file()
            });
        let Some(path) = target else {
            return;
        };
        match self.compose.doc.save_to_path(&path) {
            Ok(()) => {
                self.compose.mark_saved();
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let msg = tr_format!("Saved Compose sidecar: {0}", name);
                self.compose.status_note = Some(msg.clone());
                self.error = None;
                self.status_banner = Some(msg);
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to save .rawrcomp: {0}", e));
            }
        }
    }

    fn export_compose_multilayer_psd(&mut self, ctx: &Context) {
        if self.compose_export_rx.is_some() {
            self.compose.status_note = Some(tr("Compose export already running...").to_owned());
            return;
        }
        self.sync_compose_base();
        if self.decoded.is_none() && self.compose.base_rgba8_slice().is_none() {
            self.error = Some(tr("No image loaded to export multi-layer PSD.").into());
            return;
        }
        let default_name = self
            .selected
            .as_deref()
            .and_then(Path::file_stem)
            .map(|s| format!("{}_layers.psd", s.to_string_lossy()))
            .unwrap_or_else(|| "compose_layers.psd".to_owned());
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Export Multi-Layer PSD"))
            .add_filter(tr("PSD Document"), &["psd"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        let preview_long_edge = self
            .compose
            .base_rgba8_slice()
            .map(|(w, h, _)| w.max(h))
            .unwrap_or(COMPOSE_MAX_BASE_EDGE);
        let decoded_opt = self.decoded.clone();
        let fallback_base = self
            .compose
            .base_rgba8_slice()
            .map(|(w, h, s)| (w, h, s.to_vec()));
        let recipe = self.recipe.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let doc = self.compose.doc.clone();
        let selected_path = self.selected.clone();
        let mut export_meta = self.build_active_export_metadata();
        let (tx, rx) = mpsc::channel();
        self.compose_export_rx = Some(rx);
        self.error = None;
        let msg = tr("Exporting Multi-Layer PSD...").to_owned();
        self.compose.status_note = Some(msg.clone());
        self.status_banner = Some(msg);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            export_meta.source_exif_raw =
                selected_path.as_deref().and_then(extract_source_exif_bytes);
            let mut gpu_opt = if decoded_opt.is_some() {
                HeadlessGpu::with_lens_db(lens_db).ok()
            } else {
                None
            };
            let full_base = if decoded_opt.is_some() && gpu_opt.is_some() {
                Self::render_compose_base_full_res_rgba16_with_gpu(
                    decoded_opt.as_deref(),
                    fallback_base,
                    &recipe,
                    &mut gpu_opt,
                )
                .map(|(w, h, rgba16)| {
                    let rgba8: Vec<u8> = rgba16
                        .par_iter()
                        .map(|&v| ((u32::from(v) * 255 + 32768) / 65535) as u8)
                        .collect();
                    drop(rgba16);
                    (w, h, rgba8)
                })
            } else {
                fallback_base
            };
            drop(gpu_opt);
            drop(decoded_opt);
            let Some((full_w, full_h, full_base_rgba8)) = full_base else {
                let _ = tx.send(Err(
                    tr("No image loaded to export multi-layer PSD.").to_owned()
                ));
                ctx.request_repaint();
                return;
            };
            let xmp_packet = build_xmp_packet(&export_meta);
            let scale = (full_w.max(full_h) as f32 / preview_long_edge.max(1) as f32).max(1.0);
            let scaled_doc = doc.scaled_for_resolution(scale);
            let (out_w, out_h, layers, merged_rgb8) = rawr_gpu::ComposeRenderer::new()
                .render_layers_for_psd(&scaled_doc, &full_base_rgba8, full_w, full_h);
            drop(full_base_rgba8);
            let psd_layers: Vec<PsdLayerInput> = layers
                .into_iter()
                .map(|l| PsdLayerInput {
                    name: l.name,
                    visible: l.visible,
                    opacity: l.opacity,
                    fill_opacity: l.fill_opacity,
                    clipping: l.clipping,
                    blend_mode_key: l.blend_mode_key,
                    rgba8: l.rgba8,
                    mask_r8: l.mask_r8,
                    mask_inverted: l.mask_inverted,
                })
                .collect();
            let icc = OutputColorSpace::Srgb.encode_icc_bytes().ok();
            let res = write_psd_multilayer_rgba8(
                &path,
                out_w,
                out_h,
                &psd_layers,
                &merged_rgb8,
                icc.as_deref(),
                xmp_packet.as_deref(),
            )
            .map(|()| {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                tr_format!(
                    "Exported Multi-Layer PSD ({0}x{1}, {2} layers): {3}",
                    out_w,
                    out_h,
                    psd_layers.len(),
                    name
                )
            })
            .map_err(|e| tr_format!("Multi-Layer PSD export failed: {0}", e));
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn import_compose_psd(&mut self, ctx: &Context) {
        if self.pending_compose_psd_import.is_some() {
            self.compose.status_note = Some(tr("PSD import already in progress...").to_owned());
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Open Multi-Layer PSD"))
            .add_filter(tr("PSD Document"), &["psd"])
            .pick_file()
        else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_compose_psd_import = Some((self.photo_session_id, rx));
        let msg = tr("Opening Multi-Layer PSD...").to_owned();
        self.compose.status_note = Some(msg.clone());
        self.status_banner = Some(msg);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = read_psd_multilayer_rgba8(&path).map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn import_compose_image_layer(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Import Image Layer"))
            .add_filter(tr("Images"), &["png", "jpg", "jpeg", "tif", "tiff", "webp"])
            .pick_file()
        else {
            return;
        };
        self.compose.import_image_layer_from_path(path);
    }

    fn export_compose_flattened(&mut self, ctx: &Context) {
        if self.compose_export_rx.is_some() {
            self.compose.status_note = Some(tr("Compose export already running...").to_owned());
            return;
        }
        self.sync_compose_base();
        if self.decoded.is_none() && self.compose.base_rgba8_slice().is_none() {
            self.error = Some(tr("No composite available to export.").into());
            return;
        }
        let default_name = self
            .selected
            .as_deref()
            .and_then(Path::file_stem)
            .map(|s| format!("{}_compose.png", s.to_string_lossy()))
            .unwrap_or_else(|| "compose_export.png".to_owned());
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Export Flattened Composite"))
            .add_filter(tr("PNG Image"), &["png"])
            .add_filter(tr("JPEG Image"), &["jpg", "jpeg"])
            .add_filter(tr("TIFF Image"), &["tif", "tiff"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        let decoded_opt = self.decoded.clone();
        let fallback_base = self
            .compose
            .base_rgba8_slice()
            .map(|(w, h, s)| (w, h, s.to_vec()));
        let recipe = self.recipe.clone();
        let doc = self.compose.doc.clone();
        let selected_path = self.selected.clone();
        let mut export_meta = self.build_active_export_metadata();
        let lens_db = Arc::clone(&self.lens_db);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let format = match ext.as_str() {
            "jpg" | "jpeg" => ExportFormat::Jpeg,
            "tif" | "tiff" => ExportFormat::Tiff16,
            _ => ExportFormat::Png,
        };
        let output_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let source_stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "compose_export".to_owned());
        let source_name = format!("{source_stem}.{}", format.extension());

        let (tx, rx) = mpsc::channel();
        self.compose_export_rx = Some(rx);
        self.error = None;
        let msg = tr("Exporting flattened composite...").to_owned();
        self.compose.status_note = Some(msg.clone());
        self.status_banner = Some(msg);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            export_meta.source_exif_raw =
                selected_path.as_deref().and_then(extract_source_exif_bytes);
            let mut gpu_opt = HeadlessGpu::with_lens_db(lens_db).ok();
            let Some((full_w, full_h, full_base_rgba16)) =
                Self::render_compose_base_full_res_rgba16_with_gpu(
                    decoded_opt.as_deref(),
                    fallback_base,
                    &recipe,
                    &mut gpu_opt,
                )
            else {
                let _ = tx.send(Err(tr("No composite available to export.").to_owned()));
                ctx.request_repaint();
                return;
            };
            drop(decoded_opt);
            let gpu_pair = gpu_opt.as_ref().map(|g| (&g.device, &g.queue));
            let (out_w, out_h, out_rgba16) = composite_rawrcomp_onto_rgba16_srgb(
                full_w,
                full_h,
                full_base_rgba16,
                &doc,
                gpu_pair,
            );
            drop(gpu_opt);
            let buf = RenderedImageBuffer {
                width: out_w,
                height: out_h,
                rgba16_srgb: out_rgba16,
            };
            let settings = ExportSettings {
                output_dir,
                filename_template: "{orig}".to_owned(),
                format,
                jpeg_quality: 95,
                color_space: OutputColorSpace::Srgb,
                embed_icc: true,
                resize: ResizeMode::Original,
                sharpening: OutputSharpening::None,
                metadata_policy: MetadataPolicy::KeepAll,
                watermark: WatermarkSettings::default(),
            };
            let res = export_rendered_image_with_metadata(
                &buf,
                &source_name,
                1,
                &settings,
                Some(&export_meta),
            )
            .map(|written_path| {
                let final_path =
                    if written_path != path && std::fs::rename(&written_path, &path).is_ok() {
                        path
                    } else {
                        written_path
                    };
                let name = final_path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| final_path.display().to_string());
                tr_format!(
                    "Exported flattened composite ({0}x{1}): {2}",
                    out_w,
                    out_h,
                    name
                )
            })
            .map_err(|e| tr_format!("Flattened export failed: {0}", e));
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn handle_compose_output(&mut self, out: ComposeViewOutput, ctx: &Context) {
        if let Some((layer_id, kind)) = out.request_ai_mask_for_layer {
            self.start_compose_ai_mask(layer_id, kind, ctx);
        }
        if let Some(preset) = out.request_ai_sky_replacement {
            self.start_compose_ai_sky_replacement(preset, ctx);
        }
        if let Some(kind) = out.request_ai_selection {
            self.start_compose_ai_selection(kind, ctx);
        }
        if out.request_content_aware_fill {
            self.start_compose_content_aware_fill(ctx);
        }
        if let Some(req) = out.request_generative_fill {
            self.start_compose_generative_fill(req, ctx);
        }
        if out.cancel_generative_fill {
            self.cancel_compose_generative_fill();
        }
        if let Some(model_id) = out.download_generative_fill_model {
            self.start_model_downloads(vec![ModelDownloadTarget::GenerativeFill(model_id)], ctx);
        }
        if let Some(layer_id) = out.pick_custom_sky_for_layer
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Choose Custom Sky Image"))
                .add_filter(tr("Images"), &["png", "jpg", "jpeg", "tif", "tiff", "webp"])
                .pick_file()
        {
            self.compose.set_custom_sky_path_for_layer(&layer_id, path);
        }
        if let Some(layer_id) = out.pick_lut_for_layer
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Load 3D LUT (.cube)"))
                .add_filter("3D LUT", &["cube"])
                .pick_file()
        {
            self.compose.set_lut_path_for_layer(&layer_id, path);
        }
        if out.save_rawrcomp {
            self.save_compose_rawrcomp();
        }
        if out.export_multilayer_psd {
            self.export_compose_multilayer_psd(ctx);
        }
        if out.import_psd {
            self.import_compose_psd(ctx);
        }
        if out.import_image_layer {
            self.import_compose_image_layer();
        }
        if out.export_flattened {
            self.export_compose_flattened(ctx);
        }
        if out.open_focus_stack {
            self.focus_stack_dialog_open = true;
        }
        if out.release_gpu_memory {
            self.compose.release_gpu_resources();
            self.compose.status_note = Some(tr("Released Compose GPU memory").to_owned());
            self.status_banner = Some(tr("Released Compose GPU memory").to_owned());
        }
    }

    fn compose_workspace(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        if self.gpu_dirty && self.decoded.is_some() && self.render_state.is_some() {
            self.render_image(false);
        }
        self.sync_compose_base();
        self.develop_state.ensure_model_status_cache();
        self.compose.gen_fill_installed = [
            self.develop_state
                .cached_is_gen_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51),
            self.develop_state
                .cached_is_gen_fill_installed(GenerativeFillModelId::SdCppFlux1FillQ4),
        ];
        self.compose.gen_fill_downloading = self.gen_fill_download_progress.as_ref().map(|p| {
            let mb = p.bytes_downloaded as f64 / 1_048_576.0;
            if let Some(tot) = p.total_bytes.filter(|&t| t > 0) {
                format!(
                    "Downloading ({}/{}) {mb:.0}/{:.0} MB",
                    p.file_index,
                    p.file_count,
                    tot as f64 / 1_048_576.0
                )
            } else {
                format!("Downloading ({}/{}) {mb:.0} MB", p.file_index, p.file_count)
            }
        });
        let gpu_pair = self.render_state.as_ref().map(|rs| (&rs.device, &rs.queue));
        self.compose.modal_open = self.any_modal_open();
        let compose_out = self.compose.show(&ctx, ui, gpu_pair);
        if !compose_out.is_empty() {
            self.handle_compose_output(compose_out, &ctx);
        }
    }

    fn soft_proof_options(&self) -> SoftProofOptions {
        SoftProofOptions {
            simulate_paper_ink: self.soft_proof_simulate_paper_ink,
        }
    }

    fn set_soft_proof_space(&mut self, space: Option<OutputColorSpace>) {
        match space {
            None => {
                self.soft_proof_target = SoftProofTarget::Off;
                self.gamut_warning = false;
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_soft_proof(&rs.device, &rs.queue, None, false);
                }
            }
            Some(sp) => {
                match build_soft_proof_for_space_with_options(sp, 33, self.soft_proof_options()) {
                    Ok(proof) => {
                        self.last_soft_proof_space = sp;
                        self.soft_proof_custom_icc_bytes = None;
                        self.soft_proof_target = SoftProofTarget::Space(sp);
                        if let Some(rs) = &self.render_state
                            && let Some(p) = rs
                                .renderer
                                .write()
                                .callback_resources
                                .get_mut::<RawrGpuPipeline>()
                        {
                            p.set_soft_proof(
                                &rs.device,
                                &rs.queue,
                                Some(&proof),
                                self.gamut_warning,
                            );
                        }
                    }
                    Err(e) => self.error = Some(tr_format!("Soft proof LUT error: {0}", e)),
                }
            }
        }
    }

    fn set_soft_proof_custom_icc(&mut self, path: &Path) {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                self.error = Some(tr_format!("Could not read ICC profile: {0}", e));
                return;
            }
        };
        match build_soft_proof_from_icc_with_options(&bytes, 33, self.soft_proof_options()) {
            Ok(proof) => {
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tr("Custom ICC").to_owned());
                self.soft_proof_custom_icc_bytes = Some(bytes);
                self.soft_proof_target = SoftProofTarget::CustomIcc(name);
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_soft_proof(&rs.device, &rs.queue, Some(&proof), self.gamut_warning);
                }
            }
            Err(e) => self.error = Some(tr_format!("Invalid printer ICC profile: {0}", e)),
        }
    }

    fn rebuild_active_soft_proof(&mut self) {
        match self.soft_proof_target.clone() {
            SoftProofTarget::Off => (),
            SoftProofTarget::Space(sp) => self.set_soft_proof_space(Some(sp)),
            SoftProofTarget::CustomIcc(_) => {
                if let Some(bytes) = self.soft_proof_custom_icc_bytes.clone() {
                    match build_soft_proof_from_icc_with_options(
                        &bytes,
                        33,
                        self.soft_proof_options(),
                    ) {
                        Ok(proof) => {
                            if let Some(rs) = &self.render_state
                                && let Some(p) = rs
                                    .renderer
                                    .write()
                                    .callback_resources
                                    .get_mut::<RawrGpuPipeline>()
                            {
                                p.set_soft_proof(
                                    &rs.device,
                                    &rs.queue,
                                    Some(&proof),
                                    self.gamut_warning,
                                );
                            }
                        }
                        Err(e) => self.error = Some(tr_format!("Soft proof LUT error: {0}", e)),
                    }
                }
            }
        }
    }

    fn toggle_soft_proof(&mut self) {
        if self.soft_proof_target.is_active() {
            self.set_soft_proof_space(None);
        } else {
            self.set_soft_proof_space(Some(self.last_soft_proof_space));
        }
    }

    fn create_proof_copy(&mut self) {
        if !self.soft_proof_target.is_active()
            || (self.selected.is_none() && self.decoded.is_none())
        {
            return;
        }
        self.persist_sidecar_if_dirty();
        let label = self
            .soft_proof_target
            .short_label()
            .unwrap_or_else(|| tr("Soft Proof").to_owned());
        self.sidecar
            .create_virtual_copy(tr_format!("Proof Copy ({0})", label));
        self.reset_version();
        self.persist();
        self.status_banner = Some(tr("Created Proof Copy").to_owned());
    }

    fn set_gamut_warning(&mut self, enabled: bool) {
        if enabled && !self.soft_proof_target.is_active() {
            self.gamut_warning = true;
            self.set_soft_proof_space(Some(OutputColorSpace::Srgb));
            return;
        }
        self.gamut_warning = enabled;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_gamut_warning(enabled);
        }
    }

    fn set_display_icc_auto(&mut self) {
        let Some(profile) = discover_system_display_icc() else {
            self.display_icc = DisplayIccState::StandardSrgb;
            self.error =
                Some(tr("No calibrated OS display ICC profile found; using standard sRGB.").into());
            return;
        };
        match build_display_lut_from_icc(&profile.icc_bytes, 33) {
            Ok(lut) => {
                self.display_icc = DisplayIccState::AutoSystem(profile.name);
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_display_icc_lut(&rs.device, &rs.queue, Some(&lut));
                }
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to build system monitor ICC LUT: {0}", e))
            }
        }
    }

    fn set_display_icc_custom(&mut self, path: &Path) {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                self.error = Some(tr_format!("Could not read monitor ICC file: {0}", e));
                return;
            }
        };
        match build_display_lut_from_icc(&bytes, 33) {
            Ok(lut) => {
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tr("Custom Monitor ICC").to_owned());
                self.display_icc = DisplayIccState::CustomIcc(name);
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_display_icc_lut(&rs.device, &rs.queue, Some(&lut));
                }
            }
            Err(e) => self.error = Some(tr_format!("Invalid monitor ICC profile: {0}", e)),
        }
    }

    fn clear_display_icc(&mut self) {
        self.display_icc = DisplayIccState::StandardSrgb;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_display_icc_lut(&rs.device, &rs.queue, None);
        }
    }

    fn proof_badge_text(&self) -> Option<String> {
        let paper_suffix =
            if self.soft_proof_simulate_paper_ink && self.soft_proof_target.is_active() {
                tr("  |  PAPER & INK")
            } else {
                ""
            };
        let proof = self
            .soft_proof_target
            .short_label()
            .map(|label| tr_format!("SOFT PROOF: {0}{1}", label, paper_suffix));
        match (proof, self.gamut_warning) {
            (Some(proof), true) => Some(format!("{proof}  ·  {}", tr("GAMUT WARNING"))),
            (None, true) => Some(tr("GAMUT WARNING").to_owned()),
            (proof, false) => proof,
        }
    }

    fn handle_speed_edit(&mut self, ctx: &Context, canvas_hovered: bool) {
        let held_param = if self.any_modal_open() || ctx.egui_wants_keyboard_input() {
            None
        } else {
            ctx.input(|i| {
                if i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt || i.modifiers.shift {
                    return None;
                }
                if let Some(active) = self.speed_edit.active_param
                    && i.key_down(active.key())
                {
                    return Some(active);
                }
                SpeedEditParam::ALL
                    .into_iter()
                    .find(|p| i.key_down(p.key()))
            })
        };

        if let Some(prev) = self.speed_edit.active_param
            && held_param != Some(prev)
        {
            if self.speed_edit.dirty {
                self.commit();
                self.speed_edit.dirty = false;
            } else if prev == SpeedEditParam::Temperature && self.mode == WorkspaceMode::Develop {
                self.canvas.tool = if self.canvas.tool == ActiveCanvasTool::WbEyedropper {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::WbEyedropper
                };
            } else if prev == SpeedEditParam::Shadows && self.mode == WorkspaceMode::Develop {
                self.toggle_soft_proof();
            }
            self.speed_edit.active_param = held_param;
        }

        if let Some(param) = held_param {
            self.speed_edit.active_param = Some(param);
            if canvas_hovered {
                self.canvas.suppress_scroll_zoom = true;
                let scroll_steps: f32 = ctx.input(|i| {
                    let mut steps = 0.0f32;
                    for ev in &i.events {
                        if let egui::Event::MouseWheel { unit, delta, .. } = ev {
                            steps += match unit {
                                egui::MouseWheelUnit::Line => delta.y,
                                egui::MouseWheelUnit::Page => delta.y * 3.0,
                                egui::MouseWheelUnit::Point => delta.y / 30.0,
                            };
                        }
                    }
                    steps
                });
                if scroll_steps.abs() > 1e-5 {
                    if param.apply_scroll(&mut self.recipe, scroll_steps) {
                        self.gpu_dirty = true;
                        self.speed_edit.dirty = true;
                    }
                    self.speed_edit.toast_text = Some(param.toast_text(&self.recipe));
                    self.speed_edit.toast_until =
                        Some(Instant::now() + Duration::from_millis(1200));
                }
            } else {
                self.canvas.suppress_scroll_zoom = false;
            }
        } else {
            self.canvas.suppress_scroll_zoom = false;
        }
    }

    fn sample_active_rgb_at_uv(&mut self, uv: [f32; 2]) -> Option<[f32; 3]> {
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);

        if self.tat_sample_cache.is_none()
            && let Some(rs) = &self.render_state
        {
            let renderer = rs.renderer.read();
            if let Some(p) = renderer.callback_resources.get::<RawrGpuPipeline>() {
                self.tat_sample_cache = p.readback_after_rgba16_srgb(&rs.device, &rs.queue);
            }
        }

        if let Some((w, h, rgba16)) = &self.tat_sample_cache
            && *w > 0
            && *h > 0
            && rgba16.len() >= (*w as usize) * (*h as usize) * 4
        {
            let cx = (u * (*w - 1) as f32).round() as i32;
            let cy = (v * (*h - 1) as f32).round() as i32;
            let mut sum = [0.0f64; 3];
            let mut count = 0u32;
            for dy in -2..=2 {
                let py = (cy + dy).clamp(0, *h as i32 - 1) as usize;
                for dx in -2..=2 {
                    let px = (cx + dx).clamp(0, *w as i32 - 1) as usize;
                    let base = (py * (*w as usize) + px) * 4;
                    sum[0] += f64::from(rgba16[base]) / 65535.0;
                    sum[1] += f64::from(rgba16[base + 1]) / 65535.0;
                    sum[2] += f64::from(rgba16[base + 2]) / 65535.0;
                    count += 1;
                }
            }
            if count > 0 {
                let inv = 1.0 / f64::from(count);
                return Some([
                    (sum[0] * inv).clamp(0.0, 1.0) as f32,
                    (sum[1] * inv).clamp(0.0, 1.0) as f32,
                    (sum[2] * inv).clamp(0.0, 1.0) as f32,
                ]);
            }
        }

        self.decoded
            .as_deref()
            .and_then(|img| sample_decoded_image_rgb_at_uv(img, [u, v]))
    }

    fn handle_canvas_action(&mut self, action: CanvasAction, ctx: &Context) {
        match action {
            CanvasAction::SampleWhiteBalance { uv } => {
                if let Some(rgb) = self.sample_active_rgb_at_uv(uv) {
                    let (new_temp, new_tint) = canvas::compute_wb_from_neutral_rgb(
                        rgb,
                        self.recipe.temperature,
                        self.recipe.tint,
                    );
                    self.recipe.temperature = new_temp;
                    self.recipe.tint = new_tint;
                    self.commit_with_label(tr("WB Eyedropper"));
                    self.gpu_dirty = true;
                    self.status_banner = Some(tr_format!(
                        "White Balance sampled: Temp {0}, Tint {1}",
                        format_args!("{:+.0}", new_temp),
                        format_args!("{:+.0}", new_tint)
                    ));
                }
            }
            CanvasAction::TargetedDrag {
                uv,
                target,
                delta,
                committed,
            } => {
                let rgb = match self.tat_drag_rgb {
                    Some(rgb) => Some(rgb),
                    None => {
                        let sampled = self.sample_active_rgb_at_uv(uv);
                        if !committed {
                            self.tat_drag_rgb = sampled;
                        }
                        sampled
                    }
                };
                if let Some(rgb) = rgb
                    && delta.abs() > 1e-6
                {
                    let changed = match target {
                        TatTarget::ToneCurve => {
                            let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                                .clamp(0.0, 1.0);
                            canvas::apply_tat_tone_curve(&mut self.recipe.tone_curve, luma, delta)
                        }
                        TatTarget::HslHue | TatTarget::HslSaturation | TatTarget::HslLuminance => {
                            let weights = canvas::hsl_band_weights_from_rgb(rgb);
                            canvas::apply_tat_hsl(&mut self.recipe.hsl, target, weights, delta)
                        }
                    };
                    if changed {
                        self.gpu_dirty = true;
                    }
                }
                if committed {
                    self.tat_drag_rgb = None;
                    self.commit_with_label(tr_format!("Targeted {0}", tr(target.label())));
                    self.gpu_dirty = true;
                }
            }
            CanvasAction::PickPointColor { uv } => {
                if let Some(rgb) = self.sample_active_rgb_at_uv(uv) {
                    if self.recipe.point_colors.len() >= 8 {
                        self.error = Some(tr("Maximum of 8 Point Color swatches reached.").into());
                    } else {
                        let swatch = canvas::rgb_to_point_color_swatch(rgb);
                        self.recipe.point_colors.push(swatch);
                        let idx = self.recipe.point_colors.len() - 1;
                        self.develop_state.selected_point_color = Some(idx);
                        self.canvas.tool = ActiveCanvasTool::PanZoom;
                        self.commit_with_label(tr("Add Point Color"));
                        self.gpu_dirty = true;
                        self.status_banner = Some(tr_format!(
                            "Added Point Color swatch #{0} (Hue {1} deg)",
                            idx + 1,
                            format_args!("{:.0}", self.recipe.point_colors[idx].src_hue_deg)
                        ));
                    }
                }
            }
            CanvasAction::PickLensBlurFocus { uv } => {
                let depth = self.sample_lens_blur_depth_at_uv(uv);
                self.recipe.lens_blur.focal_depth = depth;
                self.recipe.lens_blur.enabled = true;
                self.commit_with_label(tr("Lens Blur Focus"));
                self.gpu_dirty = true;
                self.status_banner = Some(tr_format!(
                    "Lens Blur focus depth set to {0}",
                    format_args!("{:.2}", depth)
                ));
            }
            CanvasAction::SolveGuidedUpright => {
                self.run_guided_upright_solver();
            }
            CanvasAction::RunAiObjectBox { box_uv } => {
                self.start_ai_object_box(box_uv, ctx);
            }
            CanvasAction::RunAiObjectPrompt {
                box_uv,
                points,
                brush_strokes,
                refine_active,
            } => {
                self.start_ai_object_prompt(box_uv, points, brush_strokes, refine_active, ctx);
            }
            CanvasAction::RunAiObjectRemove { strokes } => {
                self.start_ai_object_remove(strokes, ctx);
            }
        }
    }

    #[cfg(test)]
    fn save_ai_layer_cache(&self, kind: &str, img: &DecodedImage) -> Option<String> {
        save_ai_layer_cache_to_dir(&self.ai_cache_dir, self.selected.as_deref(), kind, img)
    }

    /// Resolves the highest-priority enabled non-destructive AI layer (`super_res` -> `remove`
    /// -> `denoise` -> original decoded base), reusing `preloaded` when its kind wins to avoid
    /// reading the same `.rawrai` cache file twice from disk.
    fn resolve_active_ai_decoded_with_preloaded(
        &self,
        preloaded: Option<(&str, Arc<DecodedImage>)>,
    ) -> Option<Arc<DecodedImage>> {
        let layers: [(&str, bool, Option<&str>, &str); 3] = [
            (
                "super_res",
                self.sidecar.ai_enhance.super_res_enabled,
                self.sidecar.ai_enhance.super_res_cache_file.as_deref(),
                "AI Super-Res 2x",
            ),
            (
                "remove",
                self.sidecar.ai_enhance.remove_enabled,
                self.sidecar.ai_enhance.remove_cache_file.as_deref(),
                "AI Remove",
            ),
            (
                "denoise",
                self.sidecar.ai_enhance.denoise_enabled,
                self.sidecar.ai_enhance.denoise_cache_file.as_deref(),
                "AI Denoise",
            ),
        ];
        for (kind, enabled, file_opt, label) in layers {
            if enabled && let Some(fname) = file_opt {
                if let Some((pre_kind, ref pre_img)) = preloaded
                    && pre_kind == kind
                {
                    return Some(Arc::clone(pre_img));
                }
                let cache_path = self.ai_cache_dir.join(fname);
                match rawr_ai::load_enhanced_image_cache(&cache_path) {
                    Ok(cached_img) => return Some(Arc::new(cached_img)),
                    Err(e) => {
                        tracing::warn!(
                            "Could not load cached {label} layer {}: {e}",
                            cache_path.display()
                        );
                    }
                }
            }
        }
        self.raw_original_decoded.clone()
    }

    fn enabled_ai_layer_specs(&self) -> Vec<(&'static str, PathBuf)> {
        let layers: [(&'static str, bool, Option<&str>); 3] = [
            (
                "super_res",
                self.sidecar.ai_enhance.super_res_enabled,
                self.sidecar.ai_enhance.super_res_cache_file.as_deref(),
            ),
            (
                "remove",
                self.sidecar.ai_enhance.remove_enabled,
                self.sidecar.ai_enhance.remove_cache_file.as_deref(),
            ),
            (
                "denoise",
                self.sidecar.ai_enhance.denoise_enabled,
                self.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            ),
        ];
        layers
            .into_iter()
            .filter_map(|(kind, enabled, file_opt)| {
                if enabled {
                    file_opt.map(|fname| (kind, self.ai_cache_dir.join(fname)))
                } else {
                    None
                }
            })
            .collect()
    }

    fn ai_layer_cache_filename(&self, kind: AiCacheLayerKind) -> Option<&str> {
        match kind {
            AiCacheLayerKind::Denoise => self.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            AiCacheLayerKind::Remove => self.sidecar.ai_enhance.remove_cache_file.as_deref(),
            AiCacheLayerKind::SuperRes => self.sidecar.ai_enhance.super_res_cache_file.as_deref(),
        }
    }

    fn set_ai_layer_enabled_flag(&mut self, kind: AiCacheLayerKind, enabled: bool) {
        match kind {
            AiCacheLayerKind::Denoise => self.sidecar.ai_enhance.denoise_enabled = enabled,
            AiCacheLayerKind::Remove => self.sidecar.ai_enhance.remove_enabled = enabled,
            AiCacheLayerKind::SuperRes => self.sidecar.ai_enhance.super_res_enabled = enabled,
        }
    }

    fn request_resolve_active_ai_layer(&mut self, ctx: &Context) {
        let specs = self.enabled_ai_layer_specs();
        if specs.is_empty() {
            self.pending_ai_cache_load = None;
            if let Some(orig) = self.raw_original_decoded.clone() {
                self.decoded = Some(orig);
                self.bump_compose_base_revision();
                self.render_image(true);
            }
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_ai_cache_load = Some(PendingAiCacheLoad {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            rx,
        });
        let ctx_bg = ctx.clone();
        rayon::spawn(move || {
            let loaded = load_first_ai_layer_from_specs(&specs);
            let _ = tx.send(AiCacheLoadOutcome {
                toggled_kind: None,
                result: Ok(loaded),
            });
            ctx_bg.request_repaint();
        });
    }

    fn spawn_toggle_ai_layer_on(&mut self, kind: AiCacheLayerKind, ctx: &Context) {
        let Some(fname) = self.ai_layer_cache_filename(kind) else {
            return;
        };
        let cache_path = self.ai_cache_dir.join(fname);
        self.set_ai_layer_enabled_flag(kind, true);
        self.persist();
        let specs = self.enabled_ai_layer_specs();
        let (tx, rx) = mpsc::channel();
        self.pending_ai_cache_load = Some(PendingAiCacheLoad {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            rx,
        });
        let ctx_bg = ctx.clone();
        rayon::spawn(move || {
            let result = match rawr_ai::load_enhanced_image_cache(&cache_path) {
                Ok(toggled_img) => {
                    let toggled_arc = Arc::new(toggled_img);
                    let mut winning = None;
                    for (spec_kind, spec_path) in &specs {
                        if *spec_kind == kind.as_str() {
                            winning = Some((*spec_kind, Arc::clone(&toggled_arc)));
                            break;
                        }
                        match rawr_ai::load_enhanced_image_cache(spec_path) {
                            Ok(higher_img) => {
                                winning = Some((*spec_kind, Arc::new(higher_img)));
                                break;
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "Could not load cached AI {spec_kind} layer {}: {e}",
                                    spec_path.display()
                                );
                            }
                        }
                    }
                    Ok(winning.or_else(|| Some((kind.as_str(), toggled_arc))))
                }
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(AiCacheLoadOutcome {
                toggled_kind: Some(kind),
                result,
            });
            ctx_bg.request_repaint();
        });
    }

    #[cfg(test)]
    fn apply_resolved_ai_layer(&mut self) {
        self.apply_resolved_ai_layer_with_preloaded(None);
    }

    fn apply_resolved_ai_layer_with_preloaded(
        &mut self,
        preloaded: Option<(&str, Arc<DecodedImage>)>,
    ) {
        if let Some(img) = self.resolve_active_ai_decoded_with_preloaded(preloaded) {
            self.decoded = Some(img);
            self.bump_compose_base_revision();
            self.render_image(true);
        }
    }

    fn accept_decoded_source(
        &mut self,
        raw_image: Arc<DecodedImage>,
        preloaded_ai: Option<(&'static str, Arc<DecodedImage>)>,
        ai_already_resolved: bool,
        ctx: &Context,
    ) {
        self.raw_original_decoded = Some(Arc::clone(&raw_image));
        if let Some(path) = &self.selected {
            let cache = self.catalog.prefetcher();
            cache.insert(path.clone(), Arc::clone(&raw_image));
            if let Some(i) = self.entries.iter().position(|e| &e.path == path) {
                let paths: Vec<_> = self.entries.iter().map(|e| e.path.clone()).collect();
                cache.prefetch_neighbors(&paths, i);
            }
        }
        let active = match preloaded_ai {
            Some((_, ai_img)) => ai_img,
            None => raw_image,
        };
        self.decoded = Some(active);
        self.bump_compose_base_revision();
        self.render_image(true);
        if !ai_already_resolved && !self.enabled_ai_layer_specs().is_empty() {
            self.request_resolve_active_ai_layer(ctx);
        }
    }

    fn accept_image(&mut self, image: Arc<DecodedImage>) {
        if let Some(path) = &self.selected {
            let cache = self.catalog.prefetcher();
            cache.insert(path.clone(), image.clone());
            if let Some(i) = self.entries.iter().position(|e| &e.path == path) {
                let paths: Vec<_> = self.entries.iter().map(|e| e.path.clone()).collect();
                cache.prefetch_neighbors(&paths, i);
            }
        }
        self.decoded = Some(image);
        self.bump_compose_base_revision();
        self.render_image(true);
    }

    fn render_image(&mut self, upload: bool) {
        let (Some(img), Some(rs)) = (&self.decoded, &self.render_state) else {
            return;
        };
        let mut renderer = rs.renderer.write();
        let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() else {
            return;
        };
        let preview = preview_recipe(&self.recipe, &self.develop_state, self.canvas.tool);
        let recipe = preview.as_ref().unwrap_or(&self.recipe);
        if self.gpu_lut != recipe.lut_path {
            let lut = recipe.lut_path.as_deref().and_then(|path| {
                Lut3D::from_file(Path::new(path))
                    .map_err(|e| self.error = Some(e.to_string()))
                    .ok()
            });
            p.set_cube_lut(&rs.device, &rs.queue, lut.as_ref());
            self.gpu_lut.clone_from(&recipe.lut_path);
        }
        if self.gpu_dcp != recipe.dcp_path {
            let mat = recipe.dcp_path.as_deref().and_then(|path| {
                load_matrix(Path::new(path))
                    .map_err(|e| self.error = Some(e))
                    .ok()
            });
            p.set_dcp_matrix(&rs.device, &rs.queue, mat);
            self.gpu_dcp.clone_from(&recipe.dcp_path);
        }
        p.set_proxy_mode(self.viewport_proxy_mode);
        if upload {
            p.load_decoded_image(&rs.device, &rs.queue, img, recipe, self.overlays);
        } else {
            p.update_develop(&rs.device, &rs.queue, recipe, self.overlays);
        }
        if self.tat_drag_rgb.is_none() {
            self.tat_sample_cache = None;
        }
        drop(renderer);
        self.gpu_dirty = false;
        self.bump_compose_base_revision();
    }

    fn set_viewport_proxy_mode(&mut self, mode: ViewportProxyMode, ctx: Option<&Context>) {
        self.viewport_proxy_mode = mode;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_proxy_mode(mode);
        }
        if mode == ViewportProxyMode::AlwaysFullRes {
            self.promote_active_proxy_to_full_res(ctx);
        }
    }

    fn promote_active_proxy_to_full_res(&mut self, ctx: Option<&Context>) {
        let (Some(img), Some(rs)) = (&self.decoded, &self.render_state) else {
            return;
        };
        let mut renderer = rs.renderer.write();
        let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() else {
            return;
        };
        if !p.is_active_image_proxy() {
            return;
        }
        let preview = preview_recipe(&self.recipe, &self.develop_state, self.canvas.tool);
        let recipe = preview.as_ref().unwrap_or(&self.recipe);
        if self.gpu_lut != recipe.lut_path {
            let lut = recipe.lut_path.as_deref().and_then(|path| {
                Lut3D::from_file(Path::new(path))
                    .map_err(|e| self.error = Some(e.to_string()))
                    .ok()
            });
            p.set_cube_lut(&rs.device, &rs.queue, lut.as_ref());
            self.gpu_lut.clone_from(&recipe.lut_path);
        }
        if self.gpu_dcp != recipe.dcp_path {
            let mat = recipe.dcp_path.as_deref().and_then(|path| {
                load_matrix(Path::new(path))
                    .map_err(|e| self.error = Some(e))
                    .ok()
            });
            p.set_dcp_matrix(&rs.device, &rs.queue, mat);
            self.gpu_dcp.clone_from(&recipe.dcp_path);
        }
        p.set_compare_mode(&rs.device, &rs.queue, self.canvas.compare);
        p.load_decoded_image_with_proxy_limit(
            &rs.device,
            &rs.queue,
            img,
            recipe,
            self.overlays,
            None,
        );
        if self.tat_drag_rgb.is_none() {
            self.tat_sample_cache = None;
        }
        self.gpu_dirty = false;
        if let Some(c) = ctx {
            c.request_repaint();
        }
    }

    fn reload(&mut self) {
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            match p.reload_shaders_from_disk(&rs.device) {
                Ok(()) => self.gpu_dirty = true,
                Err(e) => self.error = Some(e.to_string()),
            }
        }
    }

    fn sync_entry_from_sidecar(entry: &mut CatalogEntry, sidecar: &SidecarDocument) {
        let c = &sidecar.curation;
        entry.rating = c.rating;
        entry.flag = c.flag;
        entry.color_label = c.color_label;
        entry.title.clone_from(&c.title);
        entry.caption.clone_from(&c.caption);
        entry.creator.clone_from(&c.creator);
        entry.copyright.clone_from(&c.copyright);
        entry.keywords.clone_from(&c.keywords);
        entry.gps_lat = c.gps_lat;
        entry.gps_lon = c.gps_lon;
        entry.in_quick_collection = c.in_quick_collection;
        entry.is_edited =
            !sidecar.active_recipe().is_neutral() || !sidecar.virtual_copies.is_empty();
    }

    fn sync_active_entry_in_place(&mut self, path: &Path) {
        for entry in &mut self.entries {
            if entry.path == path {
                Self::sync_entry_from_sidecar(entry, &self.sidecar);
            }
        }
        for entry in &mut self.all {
            if entry.path == path {
                Self::sync_entry_from_sidecar(entry, &self.sidecar);
            }
        }
        self.catalog_dirty = true;
    }

    /// Flushes uncommitted debounced recipe edits to `.rawr.json`/`.xmp` and SQLite
    /// without running a heavy full catalog `refresh()`.
    fn persist_sidecar_if_dirty(&mut self) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        if self.sidecar.active_recipe() == &self.recipe {
            return;
        }
        if self.sidecar.active_recipe().geometry != self.recipe.geometry {
            for mask in &mut self.recipe.masks {
                if mask.has_ai_source() {
                    mask.ai_stale = true;
                }
            }
        }
        self.sidecar.active_recipe_mut().clone_from(&self.recipe);
        if let Err(e) = self.catalog.persist_sidecar(&path, &self.sidecar) {
            tracing::warn!(
                "Failed to persist uncommitted edits for {}: {e}",
                path.display()
            );
            self.error = Some(tr_format!(
                "Could not save edits for {0} - {1}",
                path.display(),
                e
            ));
        } else {
            self.sync_active_entry_in_place(&path);
        }
    }

    fn persist(&mut self) {
        if let Some(path) = self.selected.clone() {
            if let Err(e) = self.catalog.persist_sidecar(&path, &self.sidecar) {
                self.error = Some(tr_format!(
                    "Could not save edits for {0} - {1}",
                    path.display(),
                    e
                ));
            } else {
                self.sync_active_entry_in_place(&path);
            }
        }
    }

    fn commit(&mut self) {
        if self.sidecar.active_recipe() != &self.recipe {
            let label =
                rawr_core::describe_recipe_change(self.sidecar.active_recipe(), &self.recipe);
            self.commit_with_label(label);
        }
    }

    fn commit_with_label(&mut self, label: impl Into<String>) {
        self.commit_with_label_inner(label, true);
    }

    fn commit_with_label_preserving_preset(&mut self, label: impl Into<String>) {
        self.commit_with_label_inner(label, false);
    }

    fn commit_with_label_inner(&mut self, label: impl Into<String>, clear_preset_base: bool) {
        if self.sidecar.active_recipe() != &self.recipe {
            if self.sidecar.active_recipe().geometry != self.recipe.geometry {
                for mask in &mut self.recipe.masks {
                    if mask.has_ai_source() {
                        mask.ai_stale = true;
                    }
                }
            }
            if clear_preset_base {
                self.active_preset_base = None;
                self.develop_state.active_preset_id = None;
            }
            self.push_history_with_label(self.recipe.clone(), label.into());
            self.sidecar.active_recipe_mut().clone_from(&self.recipe);
            self.bump_compose_base_revision();
            self.persist();
        }
    }

    fn jump_to_history(&mut self, idx: usize) {
        if let Some(r) = self.history.jump_to(idx) {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
            self.recipe = r.clone();
            self.sidecar.active_recipe_mut().clone_from(r);
            self.reset_tool();
            self.gpu_dirty = true;
            self.bump_compose_base_revision();
            self.persist();
        }
    }

    fn compute_auto_tone(&mut self) {
        if self.selected.is_none() && self.decoded.is_none() {
            return;
        }
        let luma_hist = self.render_state.as_ref().and_then(|rs| {
            let renderer = rs.renderer.read();
            let p = renderer.callback_resources.get::<RawrGpuPipeline>()?;
            let hist = p.histogram();
            (hist.total_pixels > 0).then_some(hist.luma)
        });
        apply_auto_tone_to_recipe(&mut self.recipe, luma_hist.as_ref());
        self.commit_with_label(tr("Auto Tone"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr_format!(
            "Auto Tone applied (Exposure {0} EV, Contrast {1}).",
            format_args!("{:+.2}", self.recipe.exposure),
            format_args!("{:+.0}", self.recipe.contrast)
        ));
    }

    fn reset_all_develop_settings(&mut self) {
        if self.selected.is_none() && self.decoded.is_none() {
            return;
        }
        self.clear_active_preset();
        self.recipe.reset_adjustments();
        self.reset_tool();
        self.commit_with_label(tr("Reset All Settings"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr("All develop settings have been reset.").into());
    }

    fn activate_mask_tool(&mut self, kind: MaskToolKind) {
        if self.selected.is_none() && self.decoded.is_none() {
            return;
        }
        self.develop_state.active_tab = DevelopTab::Masks;
        let make_submask = |k: MaskToolKind| match k {
            MaskToolKind::Brush => SubMask::Brush {
                dabs: Vec::new(),
                auto_mask: false,
                op: MaskCombineOp::Add,
            },
            MaskToolKind::Linear => SubMask::LinearGradient {
                start: [0.5, 0.2],
                end: [0.5, 0.8],
                op: MaskCombineOp::Add,
            },
            MaskToolKind::Radial => SubMask::RadialGradient {
                center: [0.5, 0.5],
                radius: [0.3, 0.3],
                feather: 0.5,
                angle_rad: 0.0,
                invert_inner: false,
                op: MaskCombineOp::Add,
            },
        };
        let matches_kind = |sub: &SubMask, k: MaskToolKind| {
            matches!(
                (sub, k),
                (SubMask::Brush { .. }, MaskToolKind::Brush)
                    | (SubMask::LinearGradient { .. }, MaskToolKind::Linear)
                    | (SubMask::RadialGradient { .. }, MaskToolKind::Radial)
            )
        };

        let mask_idx = match self.develop_state.selected_mask {
            Some(i) if i < self.recipe.masks.len() => i,
            _ => {
                if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
                    self.error = Some(tr_format!(
                        "Maximum of {0} local masks reached.",
                        MAX_LOCAL_MASKS
                    ));
                    return;
                }
                let idx = self.recipe.masks.len();
                let base_name = match kind {
                    MaskToolKind::Brush => "Brush Mask",
                    MaskToolKind::Linear => "Linear Gradient",
                    MaskToolKind::Radial => "Radial Gradient",
                };
                self.recipe.masks.push(LocalMask {
                    id: format!("mask_{}", idx + 1),
                    name: format!("{base_name} {}", idx + 1),
                    enabled: true,
                    inverted: false,
                    opacity: 1.0,
                    sub_masks: vec![make_submask(kind)],
                    sub_mask_inverted: Vec::new(),
                    raster_feather: 0.0,
                    raster_expand: 0.0,
                    auto_group: None,
                    ai_stale: false,
                    base_adjustments: None,
                    adjustments: LocalAdjustments::default(),
                });
                self.develop_state.selected_mask = Some(idx);
                self.develop_state.active_submask = 0;
                self.commit();
                self.gpu_dirty = true;
                idx
            }
        };

        let sub_idx = if let Some(pos) = self.recipe.masks[mask_idx]
            .sub_masks
            .iter()
            .position(|s| matches_kind(s, kind))
        {
            pos
        } else {
            self.recipe.masks[mask_idx]
                .sub_masks
                .push(make_submask(kind));
            self.commit();
            self.gpu_dirty = true;
            self.recipe.masks[mask_idx].sub_masks.len() - 1
        };

        self.develop_state.selected_mask = Some(mask_idx);
        self.develop_state.active_submask = sub_idx;
        self.overlays.selected_mask_overlay = Some(mask_idx);
        self.canvas.tool = match kind {
            MaskToolKind::Brush => ActiveCanvasTool::MaskBrush {
                mask_idx,
                radius: self.develop_state.brush_radius,
                feather: self.develop_state.brush_feather,
                flow: self.develop_state.brush_flow,
            },
            MaskToolKind::Linear => ActiveCanvasTool::MaskLinear(mask_idx),
            MaskToolKind::Radial => ActiveCanvasTool::MaskRadial(mask_idx),
        };
    }

    fn spawn_bulk_edit<F>(&mut self, total: usize, work: F)
    where
        F: FnOnce(&CatalogService) -> BulkEditOutcome + Send + 'static,
    {
        if self.pending_bulk_edit.is_some() {
            self.status_banner = Some(tr("Bulk photo update already in progress...").to_owned());
            return;
        }
        let cache_root = self.catalog.cache_root().to_path_buf();
        let scope_sid = self.scope_session_id;
        let ctx_bg = self.last_ctx.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_bulk_edit = Some((scope_sid, rx));
        self.status_banner = Some(tr_format!("Updating {0} photos...", total));
        std::thread::spawn(move || {
            let outcome = match CatalogService::new(&cache_root) {
                Ok(svc) => work(&svc),
                Err(e) => BulkEditOutcome {
                    summary: tr_format!("Failed to update {0} photos.", total),
                    first_error: Some(tr_format!("Could not open catalog for bulk update: {0}", e)),
                    modified_paths: Vec::new(),
                },
            };
            let _ = tx.send(outcome);
            if let Some(ctx) = ctx_bg {
                ctx.request_repaint();
            }
        });
    }

    fn apply_quick_develop(&mut self, op: QuickDevelopOp) {
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        if targets.is_empty() {
            if self.decoded.is_some() {
                let label = apply_quick_develop_op(&mut self.recipe, &op);
                self.commit_with_label(label.clone());
                self.gpu_dirty = true;
                self.status_banner = Some(tr_format!("Quick Develop: {0}.", label));
            }
            return;
        }

        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if self.pending_bulk_edit.is_some() {
                self.status_banner =
                    Some(tr("Bulk photo update already in progress...").to_owned());
                return;
            }
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_label = String::new();
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                let label = apply_quick_develop_op(&mut self.recipe, &op);
                self.push_history_with_label(self.recipe.clone(), label.clone());
                self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                self.gpu_dirty = true;
                active_label = label;
                match self.catalog.persist_sidecar(&sel, &self.sidecar) {
                    Ok(()) => {
                        self.sync_active_entry_in_place(&sel);
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error = Some(tr_format!(
                            "Could not apply Quick Develop to {0} - {1}",
                            sel.display(),
                            e
                        ));
                    }
                }
                targets.retain(|p| p != &sel);
            }
            self.spawn_bulk_edit(total, move |svc| {
                let mut count = active_saved;
                let mut last_label = active_label;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    let mut doc = load_sidecar(&path);
                    last_label = apply_quick_develop_op(doc.active_recipe_mut(), &op);
                    if let Err(e) = svc.persist_sidecar(&path, &doc) {
                        if first_error.is_none() {
                            first_error = Some(tr_format!(
                                "Could not apply Quick Develop to {0} - {1}",
                                path.display(),
                                e
                            ));
                        }
                    } else {
                        count += 1;
                        modified_paths.push(path);
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!(
                        "Quick Develop ({0}) applied to {1} photo(s).",
                        last_label,
                        count
                    ),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }

        let mut count = 0usize;
        let mut last_label = String::new();
        for path in &targets {
            if self.selected.as_deref() == Some(path.as_path()) {
                last_label = apply_quick_develop_op(&mut self.recipe, &op);
                self.push_history_with_label(self.recipe.clone(), last_label.clone());
                self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                self.gpu_dirty = true;
                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                    self.error = Some(tr_format!(
                        "Could not apply Quick Develop to {0} - {1}",
                        path.display(),
                        e
                    ));
                } else {
                    count += 1;
                }
            } else {
                let mut doc = load_sidecar(path);
                last_label = apply_quick_develop_op(doc.active_recipe_mut(), &op);
                if let Err(e) = self.catalog.persist_sidecar(path, &doc) {
                    self.error = Some(tr_format!(
                        "Could not apply Quick Develop to {0} - {1}",
                        path.display(),
                        e
                    ));
                } else {
                    count += 1;
                }
            }
        }
        self.refresh();
        if count > 0 {
            self.status_banner = Some(tr_format!(
                "Quick Develop ({0}) applied to {1} photo(s).",
                last_label,
                count
            ));
        }
    }

    fn filmstrip_scope_label(&self) -> String {
        match &self.scope {
            CatalogScope::AllPhotos => tr("All Photos").to_owned(),
            CatalogScope::QuickCollection => tr("Quick Collection").to_owned(),
            CatalogScope::Folder(dir) | CatalogScope::FolderRecursive(dir) => {
                let name = dir
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| dir.display().to_string());
                tr_format!("Folder: {0}", name)
            }
            CatalogScope::Album(id) => tr_format!("Album: {0}", self.album_name(*id)),
            CatalogScope::SmartCollection(id) => {
                let name = self
                    .smart_collections
                    .iter()
                    .find(|s| s.id == *id)
                    .map(|s| s.name.as_str())
                    .unwrap_or(tr("Smart Album"));
                tr_format!("Smart: {0}", name)
            }
            CatalogScope::Person(id) => {
                if let Some(person) = self.people.iter().find(|p| p.id == *id) {
                    tr_format!("Person: {0}", person.name)
                } else {
                    tr_format!("Person #{0}", id)
                }
            }
            CatalogScope::PublishService(id) => {
                let name = self
                    .library_view_state
                    .publish_services
                    .iter()
                    .find(|s| s.id == *id)
                    .map(|s| s.name.as_str())
                    .unwrap_or(tr("Publish Service"));
                tr_format!("Publish: {0}", name)
            }
        }
    }

    fn undo_redo(&mut self, redo: bool) {
        let recipe = if redo {
            self.history.redo()
        } else {
            self.history.undo()
        };
        if let Some(recipe) = recipe {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
            self.recipe.clone_from(recipe);
            self.sidecar.active_recipe_mut().clone_from(recipe);
            self.reset_tool();
            self.gpu_dirty = true;
            self.bump_compose_base_revision();
            self.persist();
        }
    }

    fn handle_import_completion(&mut self, done: ImportCompletion, ctx: &Context) {
        let imported_count = done.imported_paths.len();
        if imported_count > 0 {
            if let Err(e) = self.catalog.index_paths(&done.imported_paths) {
                self.error = Some(tr_format!("Failed to index imported photos: {0}", e));
            }
            if let Some(album_id) = done.target_album_id {
                self.bump_albums_revision();
                if let Err(e) = self
                    .catalog
                    .add_photos_to_album(album_id, &done.imported_paths)
                {
                    self.error = Some(tr_format!("Failed to add imported photos to album: {0}", e));
                }
            }
            if !done.dest_dir.as_os_str().is_empty() && done.dest_dir.is_dir() {
                if self.import_dialog.options.mode != IngestMode::AddInPlace
                    && self.import_dialog.options.organization != FolderOrganization::Flat
                {
                    self.include_subfolders = true;
                }
                self.open(done.dest_dir.clone(), ctx);
                if let Some(album_id) = done.target_album_id {
                    self.set_scope(CatalogScope::Album(album_id));
                    self.refresh();
                    self.select(done.imported_paths.first().cloned(), ctx);
                }
            } else if let Some(album_id) = done.target_album_id {
                self.set_scope(CatalogScope::Album(album_id));
                self.mode = WorkspaceMode::Library;
                self.refresh();
                self.select(done.imported_paths.first().cloned(), ctx);
            } else {
                self.refresh();
            }
        } else {
            self.refresh();
        }

        if !done.errors.is_empty() {
            self.error = Some(tr_format!(
                "Import finished with {0} error(s): {1}",
                done.errors.len(),
                done.errors[0]
            ));
        }
        let mut msg = tr_format!("Imported {0} photo(s)", imported_count);
        if done.skipped_duplicates > 0 {
            msg.push_str(&tr_format!(
                " ({0} duplicate(s) skipped)",
                done.skipped_duplicates
            ));
        }
        msg.push('.');
        self.status_banner = Some(msg);
    }

    fn refresh_after_curation_change(&mut self, keywords_changed: bool) {
        if self.filter != CatalogFilter::default()
            || matches!(
                self.scope,
                CatalogScope::SmartCollection(_) | CatalogScope::QuickCollection
            )
            || self.mode == WorkspaceMode::Library
        {
            self.refresh();
        } else if keywords_changed {
            self.keyword_tree = build_keyword_tree(&self.all);
            if let Ok(facets) = self.catalog.query_facets(&self.scope) {
                self.facets = facets;
            }
        }
    }

    fn curate(&mut self, path: Option<&Path>, update: impl FnOnce(&mut PhotoCuration)) {
        if path.is_none() || path == self.selected.as_deref() {
            if self.selected.is_some() || self.decoded.is_some() {
                let keywords_before = self.sidecar.curation.keywords.clone();
                update(&mut self.sidecar.curation);
                let keywords_changed = self.sidecar.curation.keywords != keywords_before;
                self.persist();
                self.refresh_after_curation_change(keywords_changed);
            }
        } else if let Some(path) = path {
            match self.catalog.update_curation_quick(path, update) {
                Ok(_) => self.refresh(),
                Err(e) => self.error = Some(e.to_string()),
            }
        }
    }

    fn curate_selected(&mut self, update: impl Fn(&mut PhotoCuration) + Send + Sync + 'static) {
        let targets = self.ordered_selected_paths();
        if targets.is_empty() {
            if self.selected.is_some() || self.decoded.is_some() {
                let keywords_before = self.sidecar.curation.keywords.clone();
                update(&mut self.sidecar.curation);
                let keywords_changed = self.sidecar.curation.keywords != keywords_before;
                self.persist();
                self.refresh_after_curation_change(keywords_changed);
            }
            return;
        }
        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if self.pending_bulk_edit.is_some() {
                self.status_banner =
                    Some(tr("Bulk photo update already in progress...").to_owned());
                return;
            }
            let mut targets = targets;
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                update(&mut self.sidecar.curation);
                match self.catalog.persist_sidecar(&sel, &self.sidecar) {
                    Ok(()) => {
                        self.sync_active_entry_in_place(&sel);
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error = Some(tr_format!(
                            "Could not save curation for {0} - {1}",
                            sel.display(),
                            e
                        ));
                    }
                }
                targets.retain(|p| p != &sel);
            }
            self.spawn_bulk_edit(total, move |svc| {
                let mut count = active_saved;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    match svc.update_curation_quick(&path, &update) {
                        Ok(_) => {
                            count += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error = Some(tr_format!(
                                    "Could not save curation for {0} - {1}",
                                    path.display(),
                                    e
                                ));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!("Updated curation for {0} photo(s).", count),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        for path in &targets {
            if self.selected.as_deref() == Some(path.as_path()) {
                update(&mut self.sidecar.curation);
                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                    self.error = Some(tr_format!(
                        "Could not save curation for {0} - {1}",
                        path.display(),
                        e
                    ));
                }
            } else if let Err(e) = self.catalog.update_curation_quick(path, &update) {
                self.error = Some(e.to_string());
            }
        }
        self.refresh();
    }

    fn curate_active_or_selection(
        &mut self,
        update: impl Fn(&mut PhotoCuration) + Send + Sync + 'static,
    ) {
        if matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Survey)
            && self.selected_paths.len() > 1
        {
            self.curate_selected(update);
        } else {
            self.curate(None, update);
        }
    }

    fn paste(&mut self) {
        let mask = self.clipboard_mask;
        self.apply_paste_with_mask(&mask);
    }

    fn apply_paste_with_mask(&mut self, mask: &CopySyncMask) {
        let Some(clip) = self.clipboard.clone() else {
            return;
        };
        if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
            let targets = self.ordered_selected_paths();
            if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
                if self.pending_bulk_edit.is_some() {
                    self.status_banner =
                        Some(tr("Bulk photo update already in progress...").to_owned());
                    return;
                }
                let mut targets = targets;
                let mask = *mask;
                let total = targets.len();
                let mut active_saved = 0usize;
                let mut active_error = None;
                if let Some(sel) = self.selected.clone()
                    && targets.iter().any(|p| p == &sel)
                {
                    self.recipe.apply_selective(&clip, &mask);
                    self.push_history_with_label(
                        self.recipe.clone(),
                        tr("Paste Settings").to_owned(),
                    );
                    self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                    self.gpu_dirty = true;
                    match self.catalog.persist_sidecar(&sel, &self.sidecar) {
                        Ok(()) => {
                            self.sync_active_entry_in_place(&sel);
                            active_saved = 1;
                        }
                        Err(e) => {
                            active_error =
                                Some(tr_format!("Could not paste to {0} - {1}", sel.display(), e));
                        }
                    }
                    targets.retain(|p| p != &sel);
                }
                self.spawn_bulk_edit(total, move |svc| {
                    let mut count = active_saved;
                    let mut first_error = active_error;
                    let mut modified_paths = Vec::with_capacity(targets.len());
                    for path in targets {
                        let mut doc = load_sidecar(&path);
                        doc.active_recipe_mut().apply_selective(&clip, &mask);
                        match svc.persist_sidecar(&path, &doc) {
                            Ok(()) => {
                                count += 1;
                                modified_paths.push(path);
                            }
                            Err(e) => {
                                if first_error.is_none() {
                                    first_error = Some(tr_format!(
                                        "Could not paste to {0} - {1}",
                                        path.display(),
                                        e
                                    ));
                                }
                            }
                        }
                    }
                    BulkEditOutcome {
                        summary: tr_format!("Pasted develop settings to {0} photo(s).", count),
                        first_error,
                        modified_paths,
                    }
                });
                return;
            }
            let mut count = 0usize;
            for path in &targets {
                if self.selected.as_deref() == Some(path.as_path()) {
                    self.recipe.apply_selective(&clip, mask);
                    self.push_history_with_label(
                        self.recipe.clone(),
                        tr("Paste Settings").to_owned(),
                    );
                    self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                    if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                        self.error = Some(tr_format!(
                            "Could not paste to {0} - {1}",
                            path.display(),
                            e
                        ));
                    } else {
                        count += 1;
                    }
                    self.gpu_dirty = true;
                } else {
                    let mut doc = load_sidecar(path);
                    doc.active_recipe_mut().apply_selective(&clip, mask);
                    if let Err(e) = self.catalog.persist_sidecar(path, &doc) {
                        self.error = Some(tr_format!(
                            "Could not paste to {0} - {1}",
                            path.display(),
                            e
                        ));
                    } else {
                        count += 1;
                    }
                }
            }
            self.refresh();
            self.status_banner = Some(tr_format!(
                "Pasted develop settings to {0} photo(s).",
                count
            ));
        } else if self.selected.is_some() || self.decoded.is_some() {
            self.recipe.apply_selective(&clip, mask);
            let has_stale_ai = self.recipe.masks.iter().any(|m| m.ai_stale);
            self.commit();
            self.gpu_dirty = true;
            if has_stale_ai {
                self.pending_auto_update_ai_masks = true;
                self.status_banner =
                    Some(tr("Pasted develop settings - recomputing semantic AI masks...").into());
            } else {
                self.status_banner = Some(tr("Pasted develop settings.").into());
            }
        }
    }

    fn apply_sync_with_mask(&mut self, mask: &CopySyncMask) {
        let targets: Vec<PathBuf> =
            if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
                self.ordered_selected_paths()
                    .into_iter()
                    .filter(|p| Some(p) != self.selected.as_ref())
                    .collect()
            } else {
                self.all
                    .iter()
                    .filter(|e| Some(&e.path) != self.selected.as_ref())
                    .map(|e| e.path.clone())
                    .collect()
            };
        if targets.is_empty() {
            return;
        }
        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            let source_recipe = self.recipe.clone();
            let mask = *mask;
            let total = targets.len();
            self.spawn_bulk_edit(total, move |svc| {
                let mut count = 0usize;
                let mut first_error = None;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    let mut doc = load_sidecar(&path);
                    doc.active_recipe_mut()
                        .apply_selective(&source_recipe, &mask);
                    match svc.persist_sidecar(&path, &doc) {
                        Ok(()) => {
                            count += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error =
                                    Some(tr_format!("Could not sync {0} - {1}", path.display(), e));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!("Synced develop settings to {0} photo(s).", count),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        let mut count = 0usize;
        for path in &targets {
            let mut doc = load_sidecar(path);
            doc.active_recipe_mut().apply_selective(&self.recipe, mask);
            if let Err(e) = self.catalog.persist_sidecar(path, &doc) {
                self.error = Some(tr_format!("Could not sync {0} - {1}", path.display(), e));
            } else {
                count += 1;
            }
        }
        self.refresh();
        self.status_banner = Some(tr_format!(
            "Synced develop settings to {0} photo(s).",
            count
        ));
    }

    fn handle_copy_paste_action(&mut self, action: CopyPasteAction) {
        match action {
            CopyPasteAction::Copy(mask) => {
                self.clipboard_mask = mask;
                if self.selected.is_some() || self.decoded.is_some() {
                    self.clipboard = Some(self.recipe.clone());
                    self.status_banner = Some(tr("Copied develop settings to clipboard.").into());
                }
            }
            CopyPasteAction::Paste(mask) => {
                self.clipboard_mask = mask;
                self.apply_paste_with_mask(&mask);
            }
            CopyPasteAction::Sync(mask) => {
                self.clipboard_mask = mask;
                self.apply_sync_with_mask(&mask);
            }
        }
    }

    fn sync_folder(&mut self) {
        let targets: Vec<PathBuf> = self
            .all
            .iter()
            .filter(|e| Some(&e.path) != self.selected.as_ref())
            .map(|e| e.path.clone())
            .collect();
        let count = targets.len();
        if count == 0
            || !confirm(
                tr("Sync settings"),
                tr_format!(
                    "Apply the chosen settings to {0} other photos in the current scope, including hidden results? Any selected adjustments will replace the existing ones.",
                    count
                ),
            )
        {
            return;
        }
        self.sync_folder_targets(targets);
    }

    fn sync_folder_targets(&mut self, mut targets: Vec<PathBuf>) {
        if let Some(sel) = self.selected.clone() {
            targets.retain(|p| p != &sel);
        }
        let count = targets.len();
        if count == 0 {
            return;
        }
        let mask = self.clipboard_mask;
        if count > BULK_EDIT_ASYNC_THRESHOLD {
            if self.pending_bulk_edit.is_some() {
                self.status_banner =
                    Some(tr("Bulk photo update already in progress...").to_owned());
                return;
            }
            let source_recipe = self.recipe.clone();
            self.spawn_bulk_edit(count, move |svc| {
                let mut synced = 0usize;
                let mut first_error = None;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    let mut doc = load_sidecar(&path);
                    doc.active_recipe_mut()
                        .apply_selective(&source_recipe, &mask);
                    match svc.persist_sidecar(&path, &doc) {
                        Ok(()) => {
                            synced += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error =
                                    Some(tr_format!("Could not sync {0} - {1}", path.display(), e));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!("Synced settings to {0} photo(s).", synced),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        for path in &targets {
            let mut doc = load_sidecar(path);
            doc.active_recipe_mut().apply_selective(&self.recipe, &mask);
            if let Err(e) = self.catalog.persist_sidecar(path, &doc) {
                let name = path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                self.error = Some(tr_format!("Could not sync {0} - {1}", name, e));
            }
        }
        self.refresh();
        self.status_banner = Some(tr_format!("Synced settings to {0} photo(s).", count));
    }

    fn trash(&mut self, path: PathBuf, ctx: &Context) {
        if !confirm(
            tr("Move to Trash"),
            tr_format!(
                "Move {0} to the system Trash? Its sidecars will stay in the folder.",
                path.display()
            ),
        ) {
            return;
        }
        if let Err(e) = move_to_trash(&path) {
            self.error = Some(e.to_string());
            return;
        }
        let i = self
            .entries
            .iter()
            .position(|e| e.path == path)
            .unwrap_or_default();
        self.catalog.remove_indexed(&path);
        self.thumbs.invalidate(&path);
        self.selected_paths.remove(&path);
        self.survey_paths.retain(|p| p != &path);
        if self.candidate.as_ref() == Some(&path) {
            self.candidate = None;
        }
        self.refresh();
        if self.selected.as_ref() == Some(&path) {
            let next = self
                .entries
                .get(i)
                .or_else(|| self.entries.last())
                .map(|e| e.path.clone());
            self.select(next, ctx);
        }
    }

    fn trash_selected(&mut self, ctx: &Context) {
        let targets = self.ordered_selected_paths();
        if targets.is_empty() {
            return;
        }
        if targets.len() == 1 {
            self.trash(targets[0].clone(), ctx);
            return;
        }
        if !confirm(
            tr("Move to Trash"),
            tr_format!(
                "Move {0} selected photos to the system Trash? Their sidecars will stay in the folder.",
                targets.len()
            ),
        ) {
            return;
        }
        let mut trashed = 0usize;
        for path in &targets {
            match move_to_trash(path) {
                Ok(()) => {
                    self.catalog.remove_indexed(path);
                    self.thumbs.invalidate(path);
                    self.selected_paths.remove(path);
                    self.survey_paths.retain(|p| p != path);
                    if self.candidate.as_ref() == Some(path) {
                        self.candidate = None;
                    }
                    trashed += 1;
                }
                Err(e) => {
                    self.error = Some(tr_format!("Could not trash {0} - {1}", path.display(), e))
                }
            }
        }
        self.refresh();
        if self
            .selected
            .as_ref()
            .is_some_and(|sel| !self.entries.iter().any(|e| &e.path == sel))
        {
            self.select(self.entries.first().map(|e| e.path.clone()), ctx);
        }
        if trashed > 0 {
            self.status_banner = Some(tr_format!("Moved {0} photo(s) to Trash.", trashed));
        }
    }

    fn open_export(&mut self, all: bool) {
        let scope = if all || (self.selected.is_none() && self.decoded.is_none()) {
            ExportScope::AllFiltered
        } else if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
            ExportScope::Selected
        } else {
            ExportScope::Current
        };
        self.open_export_scope(scope);
    }

    fn open_export_scope(&mut self, scope: ExportScope) {
        self.flush_catalog_if_dirty();
        self.autosave_compose_if_dirty();
        if !self.export.is_running() {
            self.export.scope = scope;
        }
        self.export.open = true;
    }

    fn build_export_metadata(
        _path: Option<&Path>,
        entry: Option<&CatalogEntry>,
        sidecar: &SidecarDocument,
        decoded: Option<&DecodedImage>,
    ) -> ExportSourceMetadata {
        let non_empty = |s: &str| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_owned())
        };
        let keywords = if !sidecar.curation.keywords.is_empty() {
            sidecar.curation.keywords.clone()
        } else {
            entry.map(|e| e.keywords.clone()).unwrap_or_default()
        };
        ExportSourceMetadata {
            make: decoded.and_then(|d| non_empty(&d.metadata.make)),
            model: decoded
                .and_then(|d| non_empty(&d.metadata.model))
                .or_else(|| entry.and_then(|e| e.camera_model.clone())),
            lens: decoded
                .and_then(|d| d.metadata.lens.as_deref().and_then(non_empty))
                .or_else(|| entry.and_then(|e| e.lens.clone())),
            iso: decoded
                .and_then(|d| d.metadata.iso)
                .or_else(|| entry.and_then(|e| e.iso)),
            aperture: decoded
                .and_then(|d| d.metadata.aperture)
                .or_else(|| entry.and_then(|e| e.aperture)),
            focal_length_mm: decoded
                .and_then(|d| d.metadata.focal_length_mm)
                .or_else(|| entry.and_then(|e| e.focal_mm)),
            shutter_speed: decoded
                .and_then(|d| d.metadata.shutter_speed.as_deref().and_then(non_empty))
                .or_else(|| entry.and_then(|e| e.shutter.clone())),
            capture_date: decoded
                .and_then(|d| d.metadata.capture_date.as_deref().and_then(non_empty))
                .or_else(|| entry.and_then(|e| e.capture_date.clone())),
            title: sidecar
                .curation
                .title
                .clone()
                .or_else(|| entry.and_then(|e| e.title.clone())),
            caption: sidecar
                .curation
                .caption
                .clone()
                .or_else(|| entry.and_then(|e| e.caption.clone())),
            keywords,
            rating: sidecar.curation.rating,
            // Extracted lazily on the background export worker thread so the UI thread never blocks on EXIF disk I/O.
            source_exif_raw: None,
        }
    }

    #[cfg(test)]
    fn build_export_jobs(&self, scope: ExportScope, current_name: String) -> Vec<ExportJobTarget> {
        let entry_to_job = |e: &CatalogEntry| {
            let is_active = self.selected.as_ref() == Some(&e.path);
            let loaded_sidecar;
            let sidecar_ref = if is_active {
                &self.sidecar
            } else {
                loaded_sidecar = load_sidecar(&e.path);
                &loaded_sidecar
            };
            let recipe = if is_active {
                self.recipe.clone()
            } else {
                sidecar_ref.active_recipe().clone()
            };
            let metadata = Self::build_export_metadata(
                Some(&e.path),
                Some(e),
                sidecar_ref,
                is_active.then_some(self.decoded.as_deref()).flatten(),
            );
            ExportJobTarget {
                source_name: e.file_name.clone(),
                path: Some(e.path.clone()),
                in_memory: None,
                recipe,
                metadata: Some(metadata),
            }
        };
        match scope {
            ExportScope::AllFiltered => self.entries.iter().map(entry_to_job).collect(),
            ExportScope::Selected => self
                .ordered_selected_paths()
                .iter()
                .filter_map(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                })
                .map(entry_to_job)
                .collect(),
            ExportScope::Current => {
                let active_entry = self.selected.as_ref().and_then(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                });
                let metadata = Self::build_export_metadata(
                    self.selected.as_deref(),
                    active_entry,
                    &self.sidecar,
                    self.decoded.as_deref(),
                );
                vec![ExportJobTarget {
                    source_name: current_name,
                    path: self.selected.clone(),
                    in_memory: self.decoded.clone(),
                    recipe: self.recipe.clone(),
                    metadata: Some(metadata),
                }]
            }
        }
    }

    fn export_dialog(&mut self, ctx: &Context) {
        self.export.show_queue_panel(ctx);
        let (remaining_files, active_batches) = self.export.active_and_queued_counts();
        if active_batches > 0 || remaining_files > 0 {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        let name = self
            .selected
            .as_deref()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .or_else(|| {
                self.decoded
                    .as_ref()
                    .map(|img| img.metadata.display_name.clone())
            })
            .unwrap_or_default();
        let Some(scope) = self.export.show_export_window_scoped(
            ctx,
            &name,
            self.selected_paths.len(),
            self.entries.len(),
        ) else {
            return;
        };
        if scope == ExportScope::Current {
            let active_entry = self.selected.as_ref().and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.all.iter().find(|e| &e.path == p))
            });
            let metadata = Self::build_export_metadata(
                self.selected.as_deref(),
                active_entry,
                &self.sidecar,
                self.decoded.as_deref(),
            );
            let jobs = vec![ExportJobTarget {
                source_name: name,
                path: self.selected.clone(),
                in_memory: self.decoded.clone(),
                recipe: self.recipe.clone(),
                metadata: Some(metadata),
            }];
            self.export
                .start_export_batch(jobs, Arc::clone(&self.lens_db), ctx.clone());
            return;
        }
        if self.pending_export_prep.is_some() {
            self.status_banner =
                Some(tr("Export batch preparation already in progress...").to_owned());
            return;
        }
        let entries_snapshot: Vec<CatalogEntry> = match scope {
            ExportScope::AllFiltered => self.entries.clone(),
            ExportScope::Selected => self
                .ordered_selected_paths()
                .iter()
                .filter_map(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                        .cloned()
                })
                .collect(),
            ExportScope::Current => unreachable!(),
        };
        let active_path = self.selected.clone();
        let active_sidecar = self.sidecar.clone();
        let active_recipe = self.recipe.clone();
        let active_decoded = self.decoded.clone();
        let count = entries_snapshot.len();
        let (tx, rx) = mpsc::channel();
        self.pending_export_prep = Some(PendingExportPrep {
            settings: self.export.settings.clone(),
            include_compose_layers: self.export.include_compose_layers,
            rx,
        });
        self.status_banner = Some(tr_format!("Preparing {0} photo(s) for export...", count));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let jobs: Vec<ExportJobTarget> = entries_snapshot
                .par_iter()
                .map(|e| {
                    let is_active = active_path.as_ref() == Some(&e.path);
                    let loaded_sidecar;
                    let sidecar_ref = if is_active {
                        &active_sidecar
                    } else {
                        loaded_sidecar = load_sidecar(&e.path);
                        &loaded_sidecar
                    };
                    let recipe = if is_active {
                        active_recipe.clone()
                    } else {
                        sidecar_ref.active_recipe().clone()
                    };
                    let metadata = Self::build_export_metadata(
                        Some(&e.path),
                        Some(e),
                        sidecar_ref,
                        is_active.then_some(active_decoded.as_deref()).flatten(),
                    );
                    ExportJobTarget {
                        source_name: e.file_name.clone(),
                        path: Some(e.path.clone()),
                        in_memory: None,
                        recipe,
                        metadata: Some(metadata),
                    }
                })
                .collect();
            let _ = tx.send(jobs);
            ctx_bg.request_repaint();
        });
    }

    fn execute_batch_rename_previews(&mut self, previews: &[BatchRenamePreview]) {
        match execute_batch_rename(&self.catalog, previews) {
            Ok(pairs) => {
                let map: HashMap<PathBuf, PathBuf> = pairs.into_iter().collect();
                let mut renamed = 0usize;
                for (old, new) in &map {
                    if old != new {
                        self.thumbs.invalidate(old);
                        renamed += 1;
                    }
                }
                if let Some(sel) = &self.selected
                    && let Some(new_p) = map.get(sel)
                {
                    self.selected = Some(new_p.clone());
                }
                if let Some(cand) = &self.candidate
                    && let Some(new_p) = map.get(cand)
                {
                    self.candidate = Some(new_p.clone());
                }
                self.selected_paths = self
                    .selected_paths
                    .drain()
                    .map(|p| map.get(&p).cloned().unwrap_or(p))
                    .collect();
                for p in &mut self.survey_paths {
                    if let Some(new_p) = map.get(p) {
                        *p = new_p.clone();
                    }
                }
                if let Some(loaded) = &self.metadata_panel_state.loaded_path
                    && let Some(new_p) = map.get(loaded)
                {
                    self.metadata_panel_state.loaded_path = Some(new_p.clone());
                }
                self.bump_albums_revision();
                self.refresh();
                self.status_banner = Some(tr_format!("Renamed {0} photo(s).", renamed));
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn batch_rename_targets(&self) -> Vec<CatalogEntry> {
        if self.selected_paths.len() > 1 {
            self.ordered_selected_paths()
                .iter()
                .filter_map(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                        .cloned()
                })
                .collect()
        } else if let Some(sel) = &self.selected {
            self.entries
                .iter()
                .find(|e| &e.path == sel)
                .or_else(|| self.all.iter().find(|e| &e.path == sel))
                .cloned()
                .into_iter()
                .collect()
        } else {
            Vec::new()
        }
    }

    fn bump_albums_revision(&mut self) {
        self.albums_revision = self.albums_revision.wrapping_add(1).max(1);
    }

    fn refresh_cached_photo_album_ids(&mut self, path: &Path) {
        let rev = self.albums_revision;
        if let Some((cached_path, cached_rev)) = &self.photo_album_ids_cache_key
            && cached_path.as_path() == path
            && *cached_rev == rev
        {
            return;
        }
        let ids = self.catalog.albums_for_photo(path).unwrap_or_default();
        self.photo_album_ids.clear();
        self.photo_album_ids.extend(ids.iter().copied());
        self.photo_album_ids_vec = ids;
        self.photo_album_ids_cache_key = Some((path.to_path_buf(), rev));
    }

    fn album_name(&self, id: i64) -> String {
        self.albums
            .iter()
            .find(|a| a.id == id)
            .map(|a| a.name.clone())
            .unwrap_or_else(|| format!("#{id}"))
    }

    fn make_user_preset_id(&self, name: &str) -> String {
        let mut slug = String::new();
        let mut prev_sep = false;
        for ch in name.chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                prev_sep = false;
            } else if !slug.is_empty() && !prev_sep {
                slug.push('_');
                prev_sep = true;
            }
        }
        let slug = slug.trim_matches('_');
        let base = if slug.is_empty() {
            "user_preset".to_owned()
        } else {
            format!("user_{slug}")
        };
        if !self.develop_state.presets.iter().any(|p| p.id == base) {
            return base;
        }
        let mut suffix = 2usize;
        loop {
            let candidate = format!("{base}_{suffix}");
            if !self.develop_state.presets.iter().any(|p| p.id == candidate) {
                return candidate;
            }
            suffix += 1;
        }
    }

    fn import_presets_from_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        let report = rawr_core::import_presets_from_paths(paths, &self.presets_dir);
        self.reload_presets();
        let ok_count = report.imported.len();
        let adaptive_count = report.imported_adaptive.len();
        let total_ok = ok_count + adaptive_count;
        let fail_count = report.failed.len();

        if total_ok > 0 {
            self.error = None;
            self.status_banner = Some(if adaptive_count > 0 && ok_count == 0 && fail_count == 0 {
                if adaptive_count == 1 {
                    let p = &report.imported_adaptive[0];
                    tr_format!(
                        "Imported Adaptive preset \"{0}\" ({1} semantic mask layers).",
                        p.name,
                        p.layers.len()
                    )
                } else {
                    tr_format!("Imported {0} Adaptive Portrait presets.", adaptive_count)
                }
            } else if ok_count == 1 && adaptive_count == 0 && fail_count == 0 {
                let p = &report.imported[0];
                tr_format!("Imported preset \"{0}\" ({1}).", p.name, p.category)
            } else if fail_count == 0 {
                if adaptive_count > 0 {
                    tr_format!(
                        "Imported {0} presets + {1} adaptive preset(s).",
                        ok_count,
                        adaptive_count
                    )
                } else {
                    tr_format!("Imported {0} presets.", ok_count)
                }
            } else {
                tr_format!(
                    "Imported {0} preset(s) ({1} skipped).",
                    ok_count,
                    fail_count
                )
            });
        } else if fail_count > 0 {
            let first_err = &report.failed[0].1;
            self.error = Some(if fail_count == 1 {
                tr_format!("Failed to import preset: {0}", first_err)
            } else {
                tr_format!(
                    "Failed to import {0} preset files ({1})",
                    fail_count,
                    first_err
                )
            });
        } else {
            self.error = None;
            self.status_banner = Some(tr("No .xmp, .lrtemplate, or .json presets found.").into());
        }
    }

    #[cfg(test)]
    fn import_xmp_preset_from_path(&mut self, path: &Path) {
        self.import_presets_from_paths(&[path.to_path_buf()]);
    }

    fn library_action(&mut self, a: LibraryAction, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        if a.open_quick_start && !self.any_modal_open() {
            self.quick_start.show_guide();
        }
        if a.open_import_dialog {
            self.import_dialog
                .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
        }
        if a.open_folder_dialog {
            self.pick(true, ctx);
        }
        if let Some(path) = a.navigate_folder {
            self.open(path, ctx);
        }
        if let Some(scope) = a.set_scope {
            let mut recursive_dir: Option<PathBuf> = None;
            match &scope {
                CatalogScope::FolderRecursive(dir) => {
                    self.include_subfolders = true;
                    recursive_dir = Some(dir.clone());
                }
                CatalogScope::Folder(_) => {
                    self.include_subfolders = false;
                }
                _ => {}
            }
            self.set_scope(scope);
            self.refresh();
            if !self
                .entries
                .iter()
                .any(|e| Some(&e.path) == self.selected.as_ref())
            {
                self.select(self.entries.first().map(|e| e.path.clone()), ctx);
            }
            if let Some(dir) = recursive_dir {
                self.status_banner = Some(tr("Scanning subfolders...").to_owned());
                self.spawn_fs_rescan(
                    dir,
                    true,
                    FsRescanKind::Subfolders {
                        select_if_missing: true,
                    },
                    ctx,
                );
            }
        }
        if let Some(val) = a.toggle_include_subfolders {
            self.include_subfolders = val;
            if let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf) {
                let next_scope = if val {
                    CatalogScope::FolderRecursive(dir.clone())
                } else {
                    CatalogScope::Folder(dir.clone())
                };
                self.set_scope(next_scope);
                self.refresh();
                if !self
                    .entries
                    .iter()
                    .any(|e| Some(&e.path) == self.selected.as_ref())
                {
                    self.select(self.entries.first().map(|e| e.path.clone()), ctx);
                }
                if val {
                    self.status_banner = Some(tr("Scanning subfolders...").to_owned());
                    self.spawn_fs_rescan(
                        dir,
                        true,
                        FsRescanKind::Subfolders {
                            select_if_missing: true,
                        },
                        ctx,
                    );
                }
            }
        }
        if let Some(name) = a.create_album {
            match self.catalog.create_album(&name) {
                Ok(_) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner = Some(tr_format!("Created album \"{0}\".", name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some((id, new_name)) = a.rename_album {
            match self.catalog.rename_album(id, &new_name) {
                Ok(()) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner = Some(tr_format!("Renamed album to \"{0}\".", new_name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(id) = a.delete_album {
            let name = self.album_name(id);
            match self.catalog.delete_album(id) {
                Ok(()) => {
                    self.bump_albums_revision();
                    if self.scope == CatalogScope::Album(id) {
                        let next_scope = self.default_folder_scope();
                        self.set_scope(next_scope);
                    }
                    self.refresh();
                    self.status_banner = Some(tr_format!("Deleted album \"{0}\".", name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some((id, paths)) = a.add_to_album {
            let name = self.album_name(id);
            match self.catalog.add_photos_to_album(id, &paths) {
                Ok(n) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner =
                        Some(tr_format!("Added {0} photo(s) to \"{1}\".", n, name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some((id, paths)) = a.remove_from_album {
            let name = self.album_name(id);
            match self.catalog.remove_photos_from_album(id, &paths) {
                Ok(n) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner =
                        Some(tr_format!("Removed {0} photo(s) from \"{1}\".", n, name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if a.open_new_smart_collection {
            self.smart_collection_dialog.open_new();
        }
        if let Some(id) = a.open_edit_smart_collection
            && let Ok(Some(sc)) = self.catalog.get_smart_collection(id)
        {
            self.smart_collection_dialog.open_edit(&sc);
        }
        if let Some(id) = a.delete_smart_collection {
            match self.catalog.delete_smart_collection(id) {
                Ok(()) => {
                    if self.scope == CatalogScope::SmartCollection(id) {
                        let next_scope = self.default_folder_scope();
                        self.set_scope(next_scope);
                    }
                    self.refresh();
                    self.status_banner = Some(tr("Deleted smart album.").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if a.filter_changed {
            self.filter_entries();
            if !self
                .entries
                .iter()
                .any(|e| Some(&e.path) == self.selected.as_ref())
            {
                self.select(self.entries.first().map(|e| e.path.clone()), ctx);
            }
        }
        if let Some((path, ctrl, shift)) = a.click_photo {
            if shift {
                let anchor_idx = self
                    .selected
                    .as_ref()
                    .and_then(|sel| self.entries.iter().position(|e| &e.path == sel));
                let target_idx = self.entries.iter().position(|e| e.path == path);
                if let (Some(anchor), Some(target)) = (anchor_idx, target_idx) {
                    if !ctrl {
                        self.selected_paths.clear();
                    }
                    let (lo, hi) = if anchor <= target {
                        (anchor, target)
                    } else {
                        (target, anchor)
                    };
                    for entry in &self.entries[lo..=hi] {
                        self.selected_paths.insert(entry.path.clone());
                    }
                    self.set_active_photo(Some(path), ctx);
                } else {
                    self.select(Some(path), ctx);
                }
            } else if ctrl {
                if self.selected_paths.contains(&path) {
                    self.selected_paths.remove(&path);
                    if self.selected.as_ref() == Some(&path) {
                        let next = self
                            .entries
                            .iter()
                            .find(|e| self.selected_paths.contains(&e.path))
                            .map(|e| e.path.clone());
                        self.set_active_photo(next, ctx);
                    }
                } else {
                    self.selected_paths.insert(path.clone());
                    self.set_active_photo(Some(path), ctx);
                }
            } else {
                self.select(Some(path), ctx);
            }
        }
        if a.select_all_visible {
            self.selected_paths = self.entries.iter().map(|e| e.path.clone()).collect();
            if self
                .selected
                .as_ref()
                .is_none_or(|p| !self.selected_paths.contains(p))
            {
                self.set_active_photo(self.entries.first().map(|e| e.path.clone()), ctx);
            }
        }
        if a.clear_multi_selection {
            self.selected_paths.clear();
            if let Some(sel) = &self.selected {
                self.selected_paths.insert(sel.clone());
            }
        }
        if let Some(path) = a.open_in_develop {
            if Some(&path) != self.selected.as_ref() {
                self.select(Some(path), ctx);
            }
            self.set_mode(WorkspaceMode::Develop, ctx);
        } else if let Some(path) = a.select_photo
            && Some(&path) != self.selected.as_ref()
        {
            self.select(Some(path), ctx);
        }
        if let Some(path) = a.set_compare_secondary {
            self.candidate = Some(path);
            self.set_mode(WorkspaceMode::Compare, ctx);
        }
        if let Some((path, rating)) = a.quick_rate {
            self.curate(Some(&path), |c| c.rating = rating);
        }
        if let Some((path, flag)) = a.quick_flag {
            self.curate(Some(&path), |c| c.flag = flag);
        }
        if let Some(rating) = a.bulk_rate {
            self.curate_selected(move |c| c.rating = rating);
        }
        if let Some(flag) = a.bulk_flag {
            self.curate_selected(move |c| c.flag = flag);
        }
        if let Some(color) = a.bulk_color_label {
            self.curate_selected(move |c| c.color_label = color);
        }
        if let Some(path) = a.trash_photo {
            self.trash(path, ctx);
        }
        if a.bulk_trash {
            self.trash_selected(ctx);
        }
        if a.batch_export_selected {
            self.open_export_scope(ExportScope::Selected);
        } else if a.batch_export_filtered {
            self.open_export_scope(ExportScope::AllFiltered);
        }
        if a.open_batch_rename {
            self.batch_rename_dialog.open_dialog();
        }
        if a.open_copy_settings {
            self.copy_paste_dialog.open_copy(self.clipboard_mask);
        }
        if a.open_paste_settings && self.clipboard.is_some() {
            self.copy_paste_dialog.open_paste(self.clipboard_mask);
        }
        if a.open_sync_selected {
            let count = self
                .ordered_selected_paths()
                .iter()
                .filter(|p| Some(*p) != self.selected.as_ref())
                .count();
            self.copy_paste_dialog.open_sync(
                self.clipboard_mask,
                count,
                tr("selected photos").to_owned(),
            );
        }
        if a.open_survey_mode {
            let sel = self.ordered_selected_paths();
            if !sel.is_empty() {
                self.survey_paths = sel.into_iter().take(9).collect();
            }
            self.set_mode(WorkspaceMode::Survey, ctx);
        }
        if let Some(path) = a.remove_from_survey {
            self.survey_paths.retain(|p| p != &path);
            if self.selected.as_ref() == Some(&path) {
                self.set_active_photo(self.survey_paths.first().cloned(), ctx);
            }
        }
        if a.stack_selected {
            let paths = self.ordered_selected_paths();
            if paths.len() >= 2 {
                match self.catalog.stack_photos(&paths) {
                    Ok(_) => {
                        self.refresh();
                        self.status_banner = Some(tr_format!("Stacked {0} photos.", paths.len()));
                    }
                    Err(e) => self.error = Some(e.to_string()),
                }
            }
        }
        if let Some(paths) = a.unstack_paths {
            match self.catalog.unstack_photos(&paths) {
                Ok(()) => {
                    self.refresh();
                    self.status_banner = Some(tr("Unstacked photo(s).").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(path) = a.promote_stack_top {
            match self.catalog.promote_to_stack_top(&path) {
                Ok(()) => {
                    self.refresh();
                    self.status_banner = Some(tr("Promoted photo to top of stack.").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(stack_id) = a.toggle_stack_expand {
            if let Some(pos) = self
                .filter
                .expanded_stacks
                .iter()
                .position(|&id| id == stack_id)
            {
                self.filter.expanded_stacks.remove(pos);
            } else {
                self.filter.expanded_stacks.push(stack_id);
            }
            self.filter_entries();
        }
        if let Some((path, title, caption, keywords)) = a.update_metadata {
            self.curate(Some(&path), |c| {
                c.title = title;
                c.caption = caption;
                c.keywords = keywords;
            });
        }
        if a.toggle_metadata_panel {
            self.show_metadata_panel = !self.show_metadata_panel;
        }
        if let Some(op) = a.quick_develop {
            self.apply_quick_develop(op);
        }
        if a.toggle_auto_advance {
            self.auto_advance = !self.auto_advance;
        }
        if let Some(name) = a.create_subfolder
            && let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf)
        {
            match CatalogService::create_subfolder(&dir, &name) {
                Ok(created) => {
                    self.subfolders = CatalogService::list_subfolders(&dir);
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Created subfolder \"{0}\".",
                        created
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or(name)
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Failed to create subfolder: {0}", e)),
            }
        }
        if let Some((old_dir, new_name)) = a.rename_subfolder {
            match self.catalog.rename_subfolder(&old_dir, &new_name) {
                Ok(new_dir) => {
                    if let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf) {
                        self.subfolders = CatalogService::list_subfolders(&dir);
                    }
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Renamed subfolder to \"{0}\".",
                        new_dir
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or(new_name)
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Failed to rename subfolder: {0}", e)),
            }
        }
        if let Some(paths) = a.move_photos_to_folder
            && !paths.is_empty()
            && let Some(dest) = rfd::FileDialog::new()
                .set_title(tr("Move Photos to Folder"))
                .pick_folder()
        {
            self.move_photos_to_dest(&paths, &dest, ctx);
        }
        if a.sync_active_folder
            && let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf)
        {
            if self.pending_fs_rescan.is_some() {
                self.status_banner = Some(tr("Folder scan already in progress...").to_owned());
            } else {
                self.status_banner = Some(tr("Syncing folder...").to_owned());
                self.spawn_fs_rescan(dir, self.include_subfolders, FsRescanKind::SyncFolder, ctx);
            }
        }
        if a.open_auto_stack_dialog {
            self.auto_stack_dialog.open_dialog();
        }
        if let Some(paths) = a.build_smart_previews {
            self.build_smart_previews_for_paths(paths, ctx);
        }
        if let Some(path) = a.edit_in_external {
            self.edit_in_external_editor(path, ctx);
        }
        if a.run_ai_focus_cull {
            self.run_ai_focus_cull(ctx);
        }
        if a.run_duplicate_finder {
            self.run_duplicate_finder(ctx);
        }
        if a.open_tether_setup {
            self.tether_setup_dialog
                .open_with_dir(self.catalog.active_folder().map(Path::to_path_buf));
        }
        if a.toggle_secondary_window {
            self.secondary_window_open = !self.secondary_window_open;
        }
        if let Some(path) = a.set_reference_photo {
            self.reference_photo = Some(path);
            self.develop_state.reference_view_active = true;
            self.set_mode(WorkspaceMode::Develop, ctx);
        }
        if let Some(kw) = a.filter_keyword_path {
            if self.filter.keyword.as_deref() == Some(kw.as_str()) {
                self.filter.keyword = None;
            } else {
                self.filter.keyword = Some(kw);
            }
            self.filter_entries();
            if !self
                .entries
                .iter()
                .any(|e| Some(&e.path) == self.selected.as_ref())
            {
                self.select(self.entries.first().map(|e| e.path.clone()), ctx);
            }
        }
        if let Some(kw) = a.apply_keyword_slot {
            self.apply_keyword_to_selection(&kw);
        }
        if a.batch_ai_denoise_requested {
            self.start_batch_ai_denoise(ctx);
        }
        if a.cancel_batch_ai_denoise {
            self.cancel_batch_ai_denoise();
        }
        if let Some(path) = a.toggle_quick_collection {
            self.toggle_quick_collection_paths(&[path]);
        }
        if a.clear_quick_collection {
            self.clear_quick_collection();
        }
        if a.build_previews_requested {
            self.start_preview_build(ctx);
        }
        if a.cancel_build_previews {
            self.cancel_preview_build();
        }
        if let Some(preset) = a.apply_metadata_preset {
            self.apply_metadata_preset_to_selection(&preset);
        }
        if let Some(path) = a.paint_photo {
            self.apply_painter_to_photo(&path);
        }
        if let Some(name) = a.create_publish_service
            && let Some(dir) = rfd::FileDialog::new()
                .set_title(tr("Choose Publish Service Target Folder"))
                .pick_folder()
        {
            let json =
                serde_json::to_string(&self.export.settings).unwrap_or_else(|_| "{}".to_owned());
            match self.catalog.create_publish_service(&name, &dir, &json) {
                Ok(_) => {
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Created Publish Service \"{0}\" -> {1}",
                        name,
                        dir.display()
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Could not create Publish Service: {0}", e)),
            }
        }
        if let Some(id) = a.delete_publish_service {
            let name = self.publish_service_name(id);
            match self.catalog.delete_publish_service(id) {
                Ok(()) => {
                    if self.scope == CatalogScope::PublishService(id) {
                        self.set_scope(CatalogScope::AllPhotos);
                    }
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!("Deleted Publish Service \"{0}\".", name));
                }
                Err(e) => self.error = Some(tr_format!("Could not delete Publish Service: {0}", e)),
            }
        }
        if let Some((id, paths)) = a.add_to_publish_service {
            let target_paths = self.resolve_target_paths(paths);
            if !target_paths.is_empty() {
                let name = self.publish_service_name(id);
                match self
                    .catalog
                    .add_photos_to_publish_service(id, &target_paths)
                {
                    Ok(n) => {
                        self.refresh();
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Added {0} photo(s) to Publish Service \"{1}\".",
                            n,
                            name
                        ));
                    }
                    Err(e) => {
                        self.error = Some(tr_format!(
                            "Could not add photos to Publish Service: {0}",
                            e
                        ));
                    }
                }
            }
        }
        if let Some((id, paths)) = a.remove_from_publish_service {
            let target_paths = self.resolve_target_paths(paths);
            if !target_paths.is_empty() {
                let name = self.publish_service_name(id);
                match self
                    .catalog
                    .remove_photos_from_publish_service(id, &target_paths)
                {
                    Ok(n) => {
                        self.refresh();
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Removed {0} photo(s) from Publish Service \"{1}\".",
                            n,
                            name
                        ));
                    }
                    Err(e) => {
                        self.error = Some(tr_format!(
                            "Could not remove photos from Publish Service: {0}",
                            e
                        ));
                    }
                }
            }
        }
        if let Some(id) = a.run_publish_service {
            self.start_publish_service(id, ctx);
        }
        if a.open_web_gallery_dialog {
            self.open_web_gallery_dialog();
        }
    }

    fn toggle_quick_collection_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        // If any target is not yet in the Quick Collection, add all; otherwise remove all.
        let mut any_missing = false;
        for path in paths {
            let in_qc = if self.selected.as_deref() == Some(path.as_path()) {
                self.sidecar.curation.in_quick_collection
            } else {
                self.all
                    .iter()
                    .find(|e| &e.path == path)
                    .or_else(|| self.entries.iter().find(|e| &e.path == path))
                    .map(|e| e.in_quick_collection)
                    .unwrap_or_else(|| load_sidecar(path).curation.in_quick_collection)
            };
            if !in_qc {
                any_missing = true;
                break;
            }
        }
        let target_state = any_missing;
        for path in paths {
            if self.selected.as_deref() == Some(path.as_path()) {
                self.sidecar.curation.in_quick_collection = target_state;
                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                    self.error = Some(tr_format!(
                        "Could not update Quick Collection for {0} - {1}",
                        path.display(),
                        e
                    ));
                }
            } else if let Err(e) = self.catalog.update_curation_quick(path, |c| {
                c.in_quick_collection = target_state;
            }) {
                self.error = Some(e.to_string());
            }
            if let Err(e) = self.catalog.set_quick_collection(path, target_state) {
                self.error = Some(e.to_string());
            }
        }
        self.refresh();
        self.status_banner = Some(if target_state {
            tr_format!("Added {0} photo(s) to Quick Collection.", paths.len())
        } else {
            tr_format!("Removed {0} photo(s) from Quick Collection.", paths.len())
        });
    }

    fn clear_quick_collection(&mut self) {
        let qc_filter = CatalogFilter {
            collapse_stacks: false,
            ..Default::default()
        };
        let qc_paths: Vec<PathBuf> = match self
            .catalog
            .query_scope(&CatalogScope::QuickCollection, &qc_filter)
        {
            Ok(entries) => entries.into_iter().map(|e| e.path).collect(),
            Err(e) => {
                tracing::warn!("Failed to query Quick Collection before clearing: {e}");
                self.error = Some(tr_format!("Could not query Quick Collection: {0}", e));
                Vec::new()
            }
        };
        let mut sidecar_errors = 0usize;
        for path in &qc_paths {
            if self.selected.as_deref() == Some(path.as_path()) {
                self.sidecar.curation.in_quick_collection = false;
                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                    tracing::warn!(
                        "Failed to clear Quick Collection sidecar flag for {}: {e}",
                        path.display()
                    );
                    sidecar_errors += 1;
                }
            } else if let Err(e) = self.catalog.update_curation_quick(path, |c| {
                c.in_quick_collection = false;
            }) {
                tracing::warn!(
                    "Failed to clear Quick Collection flag for {}: {e}",
                    path.display()
                );
                sidecar_errors += 1;
            }
        }
        if self.sidecar.curation.in_quick_collection {
            self.sidecar.curation.in_quick_collection = false;
            if let Some(sel) = self.selected.clone()
                && let Err(e) = self.catalog.persist_sidecar(&sel, &self.sidecar)
            {
                tracing::warn!(
                    "Failed to clear active Quick Collection flag for {}: {e}",
                    sel.display()
                );
                sidecar_errors += 1;
            }
        }
        if let Err(e) = self.catalog.clear_quick_collection() {
            tracing::warn!("Failed to clear Quick Collection in catalog DB: {e}");
            self.error = Some(e.to_string());
        } else if sidecar_errors > 0 {
            self.error = Some(tr_format!(
                "Cleared Quick Collection, but {0} sidecar update(s) failed.",
                sidecar_errors
            ));
        }
        self.refresh();
        self.status_banner = Some(if sidecar_errors > 0 {
            tr_format!(
                "Cleared Quick Collection ({0} sidecar warning(s)).",
                sidecar_errors
            )
        } else {
            tr("Cleared Quick Collection.").to_owned()
        });
    }

    fn start_preview_build(&mut self, ctx: &Context) {
        if self.pending_preview_build.is_some() {
            return;
        }
        let targets: Vec<PathBuf> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| e.path.clone())
            .collect();
        if targets.is_empty() {
            self.status_banner =
                Some(tr("No photos in current view to build previews for.").to_owned());
            return;
        }
        let total = targets.len();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_preview_build = Some(PendingPreviewBuild {
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.library_view_state.preview_build_status = Some((0, total));
        let thumb_cache = self.catalog.thumbnail_cache().clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mut completed = 0usize;
            let mut cancelled = false;
            for (idx, path) in targets.into_iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    cancelled = true;
                    break;
                }
                if thumb_cache.get_or_generate(&path, 1600).is_some() {
                    completed += 1;
                }
                let _ = tx.send(PreviewBuildMsg::Progress(idx + 1, total));
                ctx.request_repaint();
            }
            let _ = tx.send(PreviewBuildMsg::Done {
                completed,
                total,
                cancelled,
            });
            ctx.request_repaint();
        });
    }

    fn cancel_preview_build(&mut self) {
        if let Some(job) = &self.pending_preview_build {
            job.cancel_flag.store(true, Ordering::Release);
        }
    }

    fn apply_metadata_preset_to_selection(&mut self, preset: &rawr_core::MetadataPreset) {
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        if targets.is_empty() {
            self.status_banner = Some(tr("Select a photo to apply a metadata preset.").to_owned());
            return;
        }
        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if self.pending_bulk_edit.is_some() {
                self.status_banner =
                    Some(tr("Bulk photo update already in progress...").to_owned());
                return;
            }
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                preset.apply_to(&mut self.sidecar.curation);
                match self.catalog.persist_sidecar(&sel, &self.sidecar) {
                    Ok(()) => {
                        self.sync_active_entry_in_place(&sel);
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error = Some(tr_format!(
                            "Could not apply metadata preset to {0} - {1}",
                            sel.display(),
                            e
                        ));
                    }
                }
                targets.retain(|p| p != &sel);
            }
            let preset = preset.clone();
            self.spawn_bulk_edit(total, move |svc| {
                let mut count = active_saved;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    match svc.update_curation_quick(&path, |c| {
                        preset.apply_to(c);
                    }) {
                        Ok(_) => {
                            count += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error = Some(tr_format!(
                                    "Could not apply metadata preset to {0} - {1}",
                                    path.display(),
                                    e
                                ));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!(
                        "Applied metadata preset \"{0}\" to {1} photo(s).",
                        preset.name,
                        count
                    ),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        let mut count = 0usize;
        for path in &targets {
            if self.selected.as_deref() == Some(path.as_path()) {
                preset.apply_to(&mut self.sidecar.curation);
                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                    self.error = Some(tr_format!(
                        "Could not apply metadata preset to {0} - {1}",
                        path.display(),
                        e
                    ));
                } else {
                    count += 1;
                }
            } else if let Err(e) = self.catalog.update_curation_quick(path, |c| {
                preset.apply_to(c);
            }) {
                self.error = Some(e.to_string());
            } else {
                count += 1;
            }
        }
        self.refresh();
        if count > 0 {
            self.status_banner = Some(tr_format!(
                "Applied metadata preset \"{0}\" to {1} photo(s).",
                preset.name,
                count
            ));
        }
    }

    fn apply_painter_to_photo(&mut self, path: &Path) {
        match self.library_view_state.painter_mode {
            PainterMode::Off => {}
            PainterMode::Rating => {
                let rating = self.library_view_state.painter_rating.min(5);
                self.curate(Some(path), |c| c.rating = rating);
                self.status_banner = Some(tr_format!("Painted {0}-star rating.", rating));
            }
            PainterMode::Flag => {
                let flag = self.library_view_state.painter_flag;
                self.curate(Some(path), |c| c.flag = flag);
                let label = match flag {
                    PickFlag::Picked => tr("Picked"),
                    PickFlag::Rejected => tr("Rejected"),
                    PickFlag::Unflagged => tr("Unflagged"),
                };
                self.status_banner = Some(tr_format!("Painted flag: {0}.", label));
            }
            PainterMode::Label => {
                let color = self.library_view_state.painter_label;
                self.curate(Some(path), |c| c.color_label = color);
                self.status_banner = Some(tr_format!(
                    "Painted color label: {0}.",
                    tr(color.to_xmp_str().unwrap_or("None"))
                ));
            }
            PainterMode::Keyword => {
                let kw = self.library_view_state.painter_keyword.trim().to_owned();
                if kw.is_empty() {
                    self.status_banner =
                        Some(tr("Enter a keyword in the Painter bar first.").to_owned());
                    return;
                }
                self.curate(Some(path), |c| {
                    if !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(&kw)) {
                        c.keywords.push(kw.clone());
                    }
                });
                self.status_banner = Some(tr_format!("Painted keyword \"{0}\".", kw));
            }
            PainterMode::Preset => {
                let Some(preset) = self
                    .develop_state
                    .presets
                    .get(self.library_view_state.painter_preset_idx)
                    .cloned()
                else {
                    self.status_banner =
                        Some(tr("No preset selected for Painter tool.").to_owned());
                    return;
                };
                if self.selected.as_deref() == Some(path) {
                    preset.apply_to(&mut self.recipe);
                    self.push_history_with_label(
                        self.recipe.clone(),
                        tr_format!("Paint Preset: {0}", preset.name),
                    );
                    self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                    self.gpu_dirty = true;
                    self.persist();
                } else {
                    let mut doc = load_sidecar(path);
                    preset.apply_to(doc.active_recipe_mut());
                    if let Err(e) = self.catalog.persist_sidecar(path, &doc) {
                        self.error = Some(tr_format!(
                            "Could not paint preset onto {0} - {1}",
                            path.display(),
                            e
                        ));
                        return;
                    }
                    self.refresh();
                }
                self.status_banner = Some(tr_format!("Painted preset \"{0}\".", preset.name));
            }
        }
    }

    fn start_batch_ai_denoise(&mut self, ctx: &Context) {
        if self.pending_batch_denoise.is_some() {
            return;
        }
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        targets.retain(|p| {
            !self.all.iter().any(|e| &e.path == p && e.is_video)
                && !self.entries.iter().any(|e| &e.path == p && e.is_video)
        });
        if targets.is_empty() {
            self.status_banner = Some(tr("No photos selected for Batch AI Denoise.").to_owned());
            return;
        }

        let strength = self.develop_state.ai_denoise_strength.clamp(0.0, 1.0);
        let selected_model = self.develop_state.selected_denoise_model;
        let model_manager = self.develop_state.model_manager.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let total_photos = targets.len();

        self.pending_batch_denoise = Some(PendingBatchDenoise {
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.set_batch_denoise_status(Some(tr_format!(
            "Batch Denoise 0/{0}: Starting...",
            total_photos
        )));
        self.error = None;

        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = std::fs::create_dir_all(&ai_cache_dir);
            let mut succeeded = 0usize;
            let mut failed = 0usize;
            let mut cancelled = false;
            let mut processed_paths = Vec::new();

            for (idx, path) in targets.into_iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    cancelled = true;
                    break;
                }
                let step = idx + 1;
                let file_name = path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let _ = tx.send(BatchDenoiseMsg::Progress(tr_format!(
                    "Batch Denoise {0}/{1}: {2}...",
                    step,
                    total_photos,
                    file_name
                )));
                ctx.request_repaint();

                let Ok(decoded) = DecodeChain::new().decode_path(&path) else {
                    failed += 1;
                    continue;
                };
                let progress_tx = tx.clone();
                let progress_ctx = ctx.clone();
                let progress_name = file_name.clone();
                match rawr_ai::denoise_decoded_image_with_selection(
                    &decoded,
                    strength,
                    selected_model,
                    &model_manager,
                    &cancel_flag,
                    |done, total| {
                        let _ = progress_tx.send(BatchDenoiseMsg::Progress(tr_format!(
                            "Batch Denoise {0}/{1}: {2} ({3}/{4})...",
                            step,
                            total_photos,
                            progress_name,
                            done,
                            total
                        )));
                        progress_ctx.request_repaint();
                    },
                ) {
                    Ok(denoised) => {
                        let fname = rawr_ai::cache_filename_for_media(&path, "denoise");
                        let cache_path = ai_cache_dir.join(&fname);
                        if rawr_ai::save_enhanced_image_cache(&cache_path, &denoised).is_ok() {
                            let mut doc = load_sidecar(&path);
                            doc.ai_enhance.denoise_cache_file = Some(fname);
                            doc.ai_enhance.denoise_model =
                                Some(denoised.metadata.decoder_backend.clone());
                            doc.ai_enhance.denoise_strength = strength;
                            doc.ai_enhance.denoise_enabled = true;
                            if save_sidecar(&path, &doc).is_ok() {
                                succeeded += 1;
                                processed_paths.push(path);
                            } else {
                                failed += 1;
                            }
                        } else {
                            failed += 1;
                        }
                    }
                    Err(AiError::Cancelled) => {
                        cancelled = true;
                        break;
                    }
                    Err(_) => {
                        failed += 1;
                    }
                }
            }

            let _ = tx.send(BatchDenoiseMsg::Done(BatchDenoiseSummary {
                succeeded,
                failed,
                cancelled,
                processed_paths,
            }));
            ctx.request_repaint();
        });
    }

    fn cancel_batch_ai_denoise(&mut self) {
        if let Some(job) = &self.pending_batch_denoise {
            job.cancel_flag.store(true, Ordering::Release);
            let msg = tr("Cancelling Batch AI Denoise...").to_owned();
            self.set_batch_denoise_status(Some(msg.clone()));
            self.status_banner = Some(msg);
        }
    }

    fn move_photos_to_dest(&mut self, paths: &[PathBuf], dest: &Path, ctx: &Context) {
        match self.catalog.move_photos_to_folder(paths, dest) {
            Ok(pairs) => {
                let map: HashMap<PathBuf, PathBuf> = pairs.into_iter().collect();
                for old in map.keys() {
                    self.thumbs.invalidate(old);
                }
                if let Some(sel) = &self.selected
                    && let Some(new_p) = map.get(sel)
                {
                    self.selected = Some(new_p.clone());
                }
                if let Some(cand) = &self.candidate
                    && let Some(new_p) = map.get(cand)
                {
                    self.candidate = Some(new_p.clone());
                }
                self.selected_paths = self
                    .selected_paths
                    .drain()
                    .map(|p| map.get(&p).cloned().unwrap_or(p))
                    .collect();
                for p in &mut self.survey_paths {
                    if let Some(new_p) = map.get(p) {
                        *p = new_p.clone();
                    }
                }
                if let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf) {
                    self.subfolders = CatalogService::list_subfolders(&dir);
                }
                self.refresh();
                if !self
                    .entries
                    .iter()
                    .any(|e| Some(&e.path) == self.selected.as_ref())
                {
                    self.select(self.entries.first().map(|e| e.path.clone()), ctx);
                }
                self.error = None;
                self.status_banner = Some(tr_format!(
                    "Moved {0} photo(s) to {1}.",
                    map.len(),
                    dest.display()
                ));
            }
            Err(e) => self.error = Some(tr_format!("Failed to move photos: {0}", e)),
        }
    }

    fn apply_keyword_to_selection(&mut self, keyword: &str) {
        let trimmed = keyword.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        if targets.is_empty() {
            return;
        }
        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if self.pending_bulk_edit.is_some() {
                self.status_banner =
                    Some(tr("Bulk photo update already in progress...").to_owned());
                return;
            }
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                if !self
                    .sidecar
                    .curation
                    .keywords
                    .iter()
                    .any(|k| k.eq_ignore_ascii_case(trimmed))
                {
                    self.sidecar.curation.keywords.push(trimmed.to_owned());
                }
                match self.catalog.persist_sidecar(&sel, &self.sidecar) {
                    Ok(()) => {
                        self.sync_active_entry_in_place(&sel);
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error =
                            Some(tr_format!("Could not tag {0} - {1}", sel.display(), e));
                    }
                }
                targets.retain(|p| p != &sel);
            }
            let kw = trimmed.to_owned();
            self.spawn_bulk_edit(total, move |svc| {
                let mut tagged = active_saved;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    match svc.update_curation_quick(&path, |c| {
                        if !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(&kw)) {
                            c.keywords.push(kw.clone());
                        }
                    }) {
                        Ok(_) => {
                            tagged += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error =
                                    Some(tr_format!("Could not tag {0} - {1}", path.display(), e));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!("Tagged \"{0}\" on {1} photo(s).", kw, tagged),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        let mut tagged = 0usize;
        for path in &targets {
            let add_kw = |c: &mut PhotoCuration| {
                if !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(trimmed)) {
                    c.keywords.push(trimmed.to_owned());
                }
            };
            if self.selected.as_deref() == Some(path.as_path()) {
                add_kw(&mut self.sidecar.curation);
                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                    self.error = Some(tr_format!("Could not tag {0} - {1}", path.display(), e));
                } else {
                    tagged += 1;
                }
            } else {
                match self.catalog.update_curation_quick(path, add_kw) {
                    Ok(_) => tagged += 1,
                    Err(e) => self.error = Some(e.to_string()),
                }
            }
        }
        self.refresh();
        if tagged > 0 {
            self.status_banner = Some(tr_format!(
                "Tagged \"{0}\" on {1} photo(s).",
                trimmed,
                tagged
            ));
        }
    }

    fn build_smart_previews_for_paths(&mut self, requested: Vec<PathBuf>, ctx: &Context) {
        if self.pending_smart_preview_build.is_some() {
            self.status_banner = Some(tr("Smart Preview build is already running...").into());
            return;
        }
        let targets: Vec<PathBuf> = if !requested.is_empty() {
            requested
        } else {
            let sel = self.ordered_selected_paths();
            if !sel.is_empty() {
                sel
            } else {
                self.entries
                    .iter()
                    .filter(|e| !e.is_video)
                    .map(|e| e.path.clone())
                    .collect()
            }
        };
        if targets.is_empty() {
            self.status_banner = Some(tr("No photos selected for Smart Previews.").into());
            return;
        }
        let cache_root = self.catalog.cache_root().to_path_buf();
        let total = targets.len();
        let (tx, rx) = mpsc::channel();
        self.pending_smart_preview_build = Some(rx);
        self.status_banner = Some(tr_format!("Building {0} Smart Preview(s)...", total));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let mut built_paths = Vec::with_capacity(targets.len());
            let mut failed = 0usize;
            for path in targets {
                match rawr_catalog::build_smart_preview(&cache_root, &path, 2560) {
                    Ok(_) => built_paths.push(path),
                    Err(e) => {
                        tracing::warn!("Smart Preview failed for {}: {e}", path.display());
                        failed += 1;
                    }
                }
            }
            let _ = tx.send(SmartPreviewBuildResult {
                built_paths,
                failed,
            });
            ctx_bg.request_repaint();
        });
    }

    fn edit_in_external_editor(&mut self, path: PathBuf, ctx: &Context) {
        if self.pending_external_edit.is_some() {
            self.status_banner = Some(tr("External editor export is already running...").into());
            return;
        }
        let decode_path = match self.catalog.resolve_editable_path(&path) {
            Some((resolved, _)) => resolved,
            None => path.clone(),
        };
        let is_active = self.selected.as_deref() == Some(path.as_path());
        let active_sidecar = is_active.then(|| self.sidecar.clone());
        let active_recipe = is_active.then(|| self.recipe.clone());
        let entry = self
            .all
            .iter()
            .find(|e| e.path == path)
            .or_else(|| self.entries.iter().find(|e| e.path == path))
            .cloned();
        let lens_db = Arc::clone(&self.lens_db);
        let (tx, rx) = mpsc::channel();
        self.pending_external_edit = Some(rx);
        self.error = None;
        self.status_banner = Some(tr("Rendering 16-bit TIFF for external editor...").into());
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let res: Result<ExternalEditResult, String> = (|| {
                let decoded = DecodeChain::new().decode_path(&decode_path).map_err(|e| {
                    tr_format!(
                        "Could not decode {0} for external editing: {1}",
                        path.display(),
                        e
                    )
                })?;
                let sidecar = active_sidecar.unwrap_or_else(|| load_sidecar(&path));
                let recipe = active_recipe.unwrap_or_else(|| sidecar.active_recipe().clone());
                let render_res = HeadlessGpu::with_lens_db(lens_db).ok().and_then(|mut gpu| {
                    gpu.pipeline.load_decoded_image_with_proxy_limit(
                        &gpu.device,
                        &gpu.queue,
                        &decoded,
                        &recipe,
                        OverlayOptions::default(),
                        None,
                    );
                    gpu.pipeline
                        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
                });
                let (w, h, rgba16_srgb) = match render_res {
                    Some(buf) => buf,
                    None => decoded_image_to_rgba16_srgb(&decoded).ok_or_else(|| {
                        tr("Failed to render 16-bit TIFF copy for external edit.").to_owned()
                    })?,
                };
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("photo");
                let edit_stem = format!("{stem}_Edit");
                let mut metadata = Self::build_export_metadata(
                    Some(&path),
                    entry.as_ref(),
                    &sidecar,
                    Some(&decoded),
                );
                metadata.source_exif_raw = extract_source_exif_bytes(&path);
                let settings = ExportSettings {
                    format: ExportFormat::Tiff16,
                    jpeg_quality: 95,
                    color_space: OutputColorSpace::Srgb,
                    resize: ResizeMode::Original,
                    sharpening: OutputSharpening::None,
                    metadata_policy: MetadataPolicy::KeepAll,
                    output_dir: parent.to_path_buf(),
                    filename_template: edit_stem.clone(),
                    embed_icc: true,
                    watermark: WatermarkSettings::default(),
                };
                let buf = RenderedImageBuffer {
                    width: w,
                    height: h,
                    rgba16_srgb,
                };
                let tif_path = export_rendered_image_with_metadata(
                    &buf,
                    &edit_stem,
                    1,
                    &settings,
                    Some(&metadata),
                )
                .map_err(|e| tr_format!("Edit In External failed: {0}", e))?;
                let open_warning = open_in_os_default(&tif_path)
                    .err()
                    .map(|e| tr_format!("could not launch external editor: {0}", e));
                Ok(ExternalEditResult {
                    original_path: path,
                    tif_path,
                    open_warning,
                })
            })();
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }

    fn run_ai_focus_cull(&mut self, ctx: &Context) {
        if self.pending_focus_cull.is_some() {
            self.status_banner = Some(tr("AI Focus & Blink analysis is already running...").into());
            return;
        }
        let cache = self.catalog.thumbnail_cache().clone();
        let candidates: Vec<(PathBuf, String)> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| (e.path.clone(), e.file_name.clone()))
            .collect();
        let count = candidates.len();
        let (tx, rx) = mpsc::channel();
        self.pending_focus_cull = Some((self.scope_session_id, rx));
        self.status_banner = Some(tr_format!(
            "Analyzing focus & blinks for {0} photo(s)...",
            count
        ));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let results: Vec<FocusCullEntry> = candidates
                .par_iter()
                .filter_map(|(path, file_name)| {
                    let thumb = cache.get_or_generate(path, 384)?;
                    let rgb8 = rgba8_to_rgb8(&thumb.rgba);
                    let q = rawr_ai::evaluate_photo_quality(&rgb8, thumb.width, thumb.height);
                    Some(FocusCullEntry {
                        path: path.clone(),
                        file_name: file_name.clone(),
                        focus_score: q.focus_score,
                        is_blurry: q.is_blurry,
                        possible_blink: q.possible_blink,
                    })
                })
                .collect();
            let _ = tx.send(results);
            ctx_bg.request_repaint();
        });
    }

    fn run_duplicate_finder(&mut self, ctx: &Context) {
        if self.pending_duplicate_scan.is_some() {
            self.status_banner = Some(tr("Duplicate scan is already running...").into());
            return;
        }
        let cache = self.catalog.thumbnail_cache().clone();
        let paths: Vec<PathBuf> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| e.path.clone())
            .collect();
        let count = paths.len();
        let (tx, rx) = mpsc::channel();
        self.pending_duplicate_scan = Some((self.scope_session_id, rx));
        self.status_banner = Some(tr_format!("Scanning {0} photo(s) for duplicates...", count));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let hashes: Vec<(PathBuf, u64)> = paths
                .par_iter()
                .filter_map(|path| {
                    let thumb = cache.get_or_generate(path, 384)?;
                    let rgb8 = rgba8_to_rgb8(&thumb.rgba);
                    let hash = rawr_ai::compute_dhash64(&rgb8, thumb.width, thumb.height);
                    Some((path.clone(), hash))
                })
                .collect();
            let groups = rawr_ai::group_visual_duplicates(&hashes, 8);
            let _ = tx.send(groups);
            ctx_bg.request_repaint();
        });
    }

    fn run_face_scan(&mut self, ctx: &Context) {
        if self.pending_face_scan.is_some() {
            return;
        }
        self.people_state.scanning = true;
        let cache = self.catalog.thumbnail_cache().clone();
        let model_manager = self.develop_state.model_manager.clone();
        let paths: Vec<PathBuf> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| e.path.clone())
            .collect();
        let (tx, rx) = mpsc::channel();
        self.pending_face_scan = Some((self.scope_session_id, rx));
        self.status_banner = Some(tr_format!(
            "Scanning {0} photo(s) for faces...",
            paths.len()
        ));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let per_photo: Vec<(Vec<(PathBuf, rawr_ai::DetectedFace)>, &'static str)> = paths
                .par_iter()
                .filter_map(|path| {
                    let thumb = cache.get_or_generate(path, 384)?;
                    let rgb8 = rgba8_to_rgb8(&thumb.rgba);
                    let (faces, engine) = rawr_ai::detect_faces_with_models(
                        &rgb8,
                        thumb.width,
                        thumb.height,
                        &model_manager,
                    );
                    let tagged = faces
                        .into_iter()
                        .map(|f| (path.clone(), f))
                        .collect::<Vec<_>>();
                    Some((tagged, engine))
                })
                .collect();
            let mut active_engine: Option<&'static str> = None;
            let mut detected = Vec::new();
            for (faces, engine) in per_photo {
                if active_engine.is_none() || engine.contains("ONNX") {
                    active_engine = Some(engine);
                }
                detected.extend(faces);
            }
            let face_count = detected.len();
            let clusters = rawr_ai::cluster_faces(&detected, 0.78)
                .into_iter()
                .map(|photos| FaceClusterPreview {
                    photos,
                    name_input: String::new(),
                })
                .collect();
            let _ = tx.send(FaceScanResult {
                clusters,
                face_count,
                active_engine,
            });
            ctx_bg.request_repaint();
        });
    }

    fn start_tether_session(
        &mut self,
        session_name: String,
        capture_dir: PathBuf,
        trigger_command: String,
        auto_develop: bool,
        ctx: &Context,
    ) {
        if let Err(e) = std::fs::create_dir_all(&capture_dir) {
            self.error = Some(tr_format!(
                "Could not prepare tether capture folder '{0}': {1}",
                capture_dir.display(),
                e
            ));
            return;
        }
        self.tether_seen.clear();
        if let Ok(read_dir) = std::fs::read_dir(&capture_dir) {
            for entry in read_dir.flatten() {
                let p = entry.path();
                if p.is_file() {
                    self.tether_seen.insert(p);
                }
            }
        }
        let (tx, rx) = mpsc::channel();
        let ctx_clone = ctx.clone();
        let watcher_res = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if let Ok(ev) = res {
                let mut sent = false;
                for p in ev.paths {
                    if is_supported_media(&p) {
                        let _ = tx.send(p);
                        sent = true;
                    }
                }
                if sent {
                    ctx_clone.request_repaint();
                }
            }
        });
        match watcher_res {
            Ok(mut watcher) => {
                if let Err(e) = watcher.watch(&capture_dir, RecursiveMode::NonRecursive) {
                    self.error = Some(tr_format!("Failed to watch tether folder: {0}", e));
                    return;
                }
                self.tether_watcher = Some(watcher);
                self.tether_rx = Some(rx);
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to initialize tether watcher: {0}", e));
                return;
            }
        }
        let available_preset_names = self.tether_state.available_preset_names.clone();
        let connected_camera = self.tether_state.connected_camera.clone();
        let camera_settings = self.tether_state.camera_settings.clone();
        let camera_choices = self.tether_state.camera_choices.clone();
        let apply_preset_on_capture = self.tether_state.apply_preset_on_capture.clone();
        self.stop_tether_live_view();
        self.tether_state = TetherSessionState {
            active: true,
            session_name: session_name.clone(),
            capture_dir: capture_dir.clone(),
            trigger_command,
            auto_develop,
            shot_count: 0,
            connected_camera,
            camera_settings,
            camera_choices,
            live_view_active: false,
            tether_status: None,
            apply_preset_on_capture,
            available_preset_names,
        };
        self.sync_preset_name_lists();
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Tether session \"{0}\" active - watching {1}.",
            session_name,
            capture_dir.display()
        ));
    }

    fn stop_tether_live_view(&mut self) {
        self.tether_state.live_view_active = false;
        self.tether_live_view_texture = None;
        self.tether_live_view_rx = None;
        self.tether_live_view_in_flight = false;
        self.tether_live_view_last_req = 0.0;
    }

    fn stop_tether_session(&mut self) {
        self.stop_tether_live_view();
        self.tether_state.active = false;
        self.tether_watcher = None;
        self.tether_rx = None;
        self.tether_seen.clear();
        self.pending_tether_detect = None;
        self.pending_tether_settings = None;
        self.pending_tether_config = None;
        self.pending_tether_capture = None;
        self.status_banner = Some(tr("Stopped tethered capture session.").into());
    }

    fn start_detect_tether_camera(&mut self, ctx: &Context) {
        if self.pending_tether_detect.is_some() {
            return;
        }
        self.tether_state.tether_status = Some(tr("Scanning for USB cameras...").to_owned());
        let (tx, rx) = mpsc::channel();
        self.pending_tether_detect = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let cams = rawr_platform::detect_tethered_cameras();
            let (settings, choices) = if let Some(cam) = cams.first() {
                let s = rawr_platform::read_tethered_camera_settings();
                let c = rawr_platform::read_tethered_camera_choices(cam).unwrap_or_default();
                (s, c)
            } else {
                (
                    rawr_platform::CameraSettings::default(),
                    rawr_platform::CameraConfigChoices::default(),
                )
            };
            let _ = tx.send((cams, settings, choices));
            ctx.request_repaint();
        });
    }

    fn start_refresh_tether_settings(&mut self, ctx: &Context) {
        if self.pending_tether_settings.is_some() {
            return;
        }
        self.tether_state.tether_status = Some(tr("Reading camera settings...").to_owned());
        let cam = self.tether_state.connected_camera.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_tether_settings = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let settings = rawr_platform::read_tethered_camera_settings();
            let choices = cam
                .as_ref()
                .and_then(|c| rawr_platform::read_tethered_camera_choices(c).ok());
            let _ = tx.send((settings, choices));
            ctx.request_repaint();
        });
    }

    fn start_set_tether_config(&mut self, key: String, value: String, ctx: &Context) {
        if self.pending_tether_config.is_some() {
            return;
        }
        let Some(cam) = self.tether_state.connected_camera.clone() else {
            return;
        };
        self.tether_state.tether_status = Some(tr_format!("Setting {0} = {1}...", key, value));
        let (tx, rx) = mpsc::channel();
        self.pending_tether_config = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = rawr_platform::set_tethered_camera_config(&cam, &key, &value)
                .map(|()| {
                    let updated = rawr_platform::read_tethered_camera_settings();
                    (key, value, updated)
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn start_tether_capture_usb(&mut self, ctx: &Context) {
        if self.pending_tether_capture.is_some() {
            return;
        }
        let capture_dir = self.tether_state.capture_dir.clone();
        let prefix = self.tether_state.session_name.clone();
        let camera = self.tether_state.connected_camera.clone();
        self.tether_state.tether_status = Some(tr("Capturing via USB...").to_owned());
        let (tx, rx) = mpsc::channel();
        self.pending_tether_capture = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = rawr_platform::trigger_tethered_capture_on_camera(
                camera.as_ref(),
                &capture_dir,
                &prefix,
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn trigger_tether_shutter_command(&mut self, ctx: &Context) {
        let cmd = self.tether_state.trigger_command.trim().to_owned();
        if cmd.is_empty() {
            if self.tether_state.connected_camera.is_some() {
                self.start_tether_capture_usb(ctx);
            } else {
                let msg = tr("No USB camera or shutter trigger command configured.").to_owned();
                self.tether_state.tether_status = Some(msg.clone());
                self.status_banner = Some(msg);
            }
            return;
        }
        if self.pending_tether_shutter.is_some() {
            return;
        }
        let cwd = self.tether_state.capture_dir.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_tether_shutter = Some(rx);
        self.tether_state.tether_status =
            Some(tr("Triggering tether shutter command...").to_owned());
        self.status_banner = Some(tr("Triggering tether shutter command...").into());
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            #[cfg(target_os = "windows")]
            let status_res = std::process::Command::new("cmd")
                .args(["/C", &cmd])
                .current_dir(&cwd)
                .status();
            #[cfg(not(target_os = "windows"))]
            let status_res = std::process::Command::new("sh")
                .args(["-c", &cmd])
                .current_dir(&cwd)
                .status();
            let outcome = match status_res {
                Ok(st) if st.success() => Ok(()),
                Ok(st) => Err(tr_format!(
                    "Tether shutter command exited with status {0}",
                    st
                )),
                Err(e) => Err(tr_format!(
                    "Failed to launch tether shutter command: {0}",
                    e
                )),
            };
            let _ = tx.send(outcome);
            ctx_bg.request_repaint();
        });
    }

    fn ingest_tether_capture(&mut self, path: PathBuf, ctx: &Context) {
        if !path.is_file() || !is_supported_media(&path) {
            return;
        }
        if !self.tether_seen.insert(path.clone()) {
            return;
        }
        if let Some(preset_name) = self.tether_state.apply_preset_on_capture.clone()
            && let Some(preset) = self
                .develop_state
                .presets
                .iter()
                .find(|p| p.name == preset_name)
                .cloned()
        {
            let mut doc = load_sidecar(&path);
            preset.apply_to(doc.active_recipe_mut());
            if let Err(e) = save_sidecar(&path, &doc) {
                tracing::warn!(
                    "Could not apply tether preset \"{preset_name}\" to {}: {e}",
                    path.display()
                );
            }
        }
        if let Err(e) = self.catalog.index_paths(std::slice::from_ref(&path)) {
            self.error = Some(tr_format!("Tether index failed: {0}", e));
            return;
        }
        self.tether_state.shot_count += 1;
        self.refresh();
        if self.tether_state.auto_develop {
            self.select(Some(path.clone()), ctx);
            self.set_mode(WorkspaceMode::Develop, ctx);
        }
        self.status_banner = Some(tr_format!(
            "Tether shot #{0}: {1}",
            self.tether_state.shot_count,
            path.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string())
        ));
    }

    fn osm_tile_backoff_duration(failures: u32) -> Duration {
        let exp = failures.saturating_sub(1).min(4);
        let secs = (30u64.saturating_mul(1u64 << exp)).min(300);
        Duration::from_secs(secs)
    }

    fn is_osm_tile_backed_off(&self, key: (u8, u32, u32), now: Instant) -> bool {
        self.osm_failed_tiles
            .get(&key)
            .is_some_and(|&(failed_at, failures)| {
                now.saturating_duration_since(failed_at) < Self::osm_tile_backoff_duration(failures)
            })
    }

    fn ensure_osm_worker_started(&mut self) -> mpsc::SyncSender<OsmTileRequest> {
        if let Some(tx) = &self.osm_req_tx {
            return tx.clone();
        }
        let (req_tx, req_rx) = mpsc::sync_channel::<OsmTileRequest>(OSM_QUEUE_CAP);
        let shared_rx = Arc::new(Mutex::new(req_rx));
        for worker_idx in 0..OSM_WORKER_THREADS {
            let rx_worker = Arc::clone(&shared_rx);
            let resp_tx = self.osm_tx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("rawr-osm-tile-{worker_idx}"))
                .spawn(move || {
                    loop {
                        let req = {
                            let Ok(guard) = rx_worker.lock() else {
                                break;
                            };
                            match guard.recv() {
                                Ok(r) => r,
                                Err(_) => break,
                            }
                        };
                        let color_img = req
                            .cache
                            .fetch_or_load_tile_png(req.z, req.x, req.y)
                            .ok()
                            .and_then(|png| {
                                let dyn_img = image::load_from_memory(&png).ok()?;
                                let rgba = dyn_img.to_rgba8();
                                let (w, h) = rgba.dimensions();
                                Some(egui::ColorImage::from_rgba_unmultiplied(
                                    [w as usize, h as usize],
                                    rgba.as_raw(),
                                ))
                            });
                        let _ = resp_tx.send((req.z, req.x, req.y, color_img));
                        req.ctx.request_repaint();
                    }
                });
        }
        self.osm_req_tx = Some(req_tx.clone());
        req_tx
    }

    fn spawn_module_export(
        &mut self,
        status: impl Into<String>,
        ctx: &Context,
        job: impl FnOnce(modules_view::PhotoRgbaLoader<'_>) -> Result<String, String> + Send + 'static,
    ) {
        if self.pending_module_export.is_some() {
            self.status_banner = Some(tr("A print/book export is already running...").to_owned());
            return;
        }
        let ai_cache_dir = self.ai_cache_dir.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let thumb_cache = self.catalog.thumbnail_cache().clone();
        let (tx, rx) = mpsc::channel();
        self.pending_module_export = Some(rx);
        self.error = None;
        self.status_banner = Some(status.into());
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let mut gpu_slot: Option<HeadlessGpu> = None;
            let mut loader = |path: &Path, max_edge: u32| {
                render_developed_photo_rgba8_with_gpu(
                    &mut gpu_slot,
                    path,
                    max_edge,
                    &ai_cache_dir,
                    &lens_db,
                    &thumb_cache,
                )
            };
            let res = job(&mut loader);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }

    fn handle_modules_action(&mut self, a: ModulesAction, ctx: &Context) {
        if a.scan_faces {
            self.run_face_scan(ctx);
        }
        if let Some((idx, name)) = a.confirm_face_cluster
            && idx < self.people_state.clusters.len()
        {
            let cluster = self.people_state.clusters.remove(idx);
            let mut unique_paths: Vec<PathBuf> = Vec::new();
            let mut seen = HashSet::new();
            for (p, _) in cluster.photos {
                if seen.insert(p.clone()) {
                    unique_paths.push(p);
                }
            }
            match self.catalog.create_or_get_person(&name) {
                Ok(person_id) => {
                    match self.catalog.tag_person_on_photos(person_id, &unique_paths) {
                        Ok(n) => {
                            self.refresh();
                            self.error = None;
                            self.status_banner =
                                Some(tr_format!("Tagged \"{0}\" on {1} photo(s).", name, n));
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(person_id) = a.open_person_scope {
            self.set_scope(CatalogScope::Person(person_id));
            self.refresh();
            self.set_mode(WorkspaceMode::Library, ctx);
        }
        if let Some((id, new_name)) = a.rename_person {
            match self.catalog.rename_person(id, &new_name) {
                Ok(()) => {
                    self.refresh();
                    self.status_banner = Some(tr_format!("Renamed person to \"{0}\".", new_name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(id) = a.delete_person {
            match self.catalog.delete_person(id) {
                Ok(()) => {
                    if self.scope == CatalogScope::Person(id) {
                        let next_scope = self.default_folder_scope();
                        self.set_scope(next_scope);
                    }
                    self.refresh();
                    self.status_banner = Some(tr("Deleted person.").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(id) = a.download_face_model {
            self.start_model_downloads(vec![ModelDownloadTarget::Face(id)], ctx);
        }
        if let Some(id) = a.delete_face_model
            && self.pending_face_download.is_none()
        {
            match self.develop_state.model_manager.delete_face_model(id) {
                Ok(()) => {
                    self.sync_face_model_status();
                    self.develop_state.invalidate_model_status_cache();
                    self.error = None;
                    self.status_banner = Some(tr_format!("Removed {0}.", tr(id.label())));
                }
                Err(e) => {
                    self.error = Some(tr_format!("Failed to delete {0}: {1}", tr(id.label()), e));
                }
            }
        }
        if !a.request_osm_tiles.is_empty() {
            let now = Instant::now();
            let req_tx = self.ensure_osm_worker_started();
            for (z, x, y) in a.request_osm_tiles {
                if self.map_state.osm_tile_textures.contains_key(&(z, x, y))
                    || self.osm_in_flight.contains(&(z, x, y))
                    || self.is_osm_tile_backed_off((z, x, y), now)
                {
                    continue;
                }
                if self.osm_in_flight.len() >= 16 {
                    break;
                }
                let req = OsmTileRequest {
                    z,
                    x,
                    y,
                    cache: self.osm_tile_cache.clone(),
                    ctx: ctx.clone(),
                };
                if req_tx.try_send(req).is_ok() {
                    self.osm_in_flight.insert((z, x, y));
                } else {
                    break;
                }
            }
        }
        if let Some((path, lat, lon)) = a.reverse_geocode_photo
            && self.pending_geocode.is_none()
        {
            self.map_state.reverse_geocode_busy = true;
            let (tx, rx) = mpsc::channel();
            self.pending_geocode = Some(rx);
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let res = rawr_catalog::reverse_geocode_nominatim(lat, lon).map(|r| (path, r));
                let _ = tx.send(res);
                ctx.request_repaint();
            });
        }
        if a.import_gpx
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Import GPX Tracklog (.gpx)"))
                .add_filter(tr("GPX Tracklog"), &["gpx"])
                .pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(xml) => match parse_gpx_track(&xml) {
                    Ok(track) => {
                        let matched =
                            geotag_entries_from_gpx(&self.catalog, &self.entries, &track, 300);
                        self.refresh();
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Loaded {0} GPX trackpoints; geotagged {1} photo(s).",
                            track.len(),
                            matched
                        ));
                    }
                    Err(e) => self.error = Some(tr_format!("Invalid GPX tracklog: {0}", e)),
                },
                Err(e) => self.error = Some(tr_format!("Could not read GPX file: {0}", e)),
            }
        }
        if let Some(path) = a.select_photo {
            self.select(Some(path), ctx);
        }
        if let Some((path, lat, lon)) = a.set_photo_gps {
            self.curate(Some(&path), |c| {
                c.gps_lat = lat;
                c.gps_lon = lon;
            });
            self.status_banner = Some(match (lat, lon) {
                (Some(la), Some(lo)) => tr_format!(
                    "Updated GPS coordinates ({0}, {1}).",
                    format_args!("{:.4}", la),
                    format_args!("{:.4}", lo)
                ),
                _ => tr("Cleared GPS coordinates.").to_owned(),
            });
        }
        if a.export_print_pdf {
            if self.pending_module_export.is_some() {
                self.status_banner =
                    Some(tr("A print/book export is already running...").to_owned());
            } else if let Some(out_path) = rfd::FileDialog::new()
                .set_title(tr("Export Print PDF"))
                .add_filter(tr("PDF Document"), &["pdf"])
                .set_file_name("contact_sheet.pdf")
                .save_file()
            {
                let print_state = self.print_state.clone();
                let entries = self.entries.clone();
                self.spawn_module_export(tr("Exporting Print PDF..."), ctx, move |loader| {
                    let pages = modules_view::compose_print_pages_pdf_with_loader(
                        &print_state,
                        &entries,
                        &out_path,
                        loader,
                    )?;
                    Ok(tr_format!(
                        "Exported {0}-page Print PDF to {1}.",
                        pages,
                        out_path.display()
                    ))
                });
            }
        }
        if a.pick_print_icc
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Select Printer / Paper ICC Profile"))
                .add_filter(tr("ICC Profile"), &["icc", "icm"])
                .pick_file()
        {
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            self.print_state.printer_icc_path = Some(path);
            self.error = None;
            self.status_banner = Some(tr_format!("Selected printer ICC profile: {0}", name));
        }
        if a.clear_print_icc {
            self.print_state.printer_icc_path = None;
            self.status_banner = Some(tr("Cleared printer ICC profile (using sRGB).").to_owned());
        }
        if a.export_print_tiff {
            if self.pending_module_export.is_some() {
                self.status_banner =
                    Some(tr("A print/book export is already running...").to_owned());
            } else if self.entries.is_empty() {
                self.error = Some(tr("No photos available to export print TIFF").to_owned());
            } else if let Some(out_path) = rfd::FileDialog::new()
                .set_title(tr("Export Print Sheet TIFF"))
                .add_filter(tr("TIFF Image"), &["tif", "tiff"])
                .set_file_name("print_sheet.tif")
                .save_file()
            {
                let print_state = self.print_state.clone();
                let entries = self.entries.clone();
                self.spawn_module_export(tr("Exporting Print Sheet TIFF..."), ctx, move |loader| {
                    let icc_bytes: Option<Vec<u8>> = match &print_state.printer_icc_path {
                        Some(icc_path) => std::fs::read(icc_path).map(Some).map_err(|e| {
                            tr_format!("Could not read printer ICC profile: {0}", e)
                        })?,
                        None => OutputColorSpace::Srgb.encode_icc_bytes().ok(),
                    };
                    let (w, h, rgba8) = modules_view::compose_print_sheet_rgba_with_loader(
                        &print_state,
                        &entries,
                        loader,
                    );
                    match rawr_export::write_print_tiff_rgba8_with_icc(
                        &out_path,
                        w,
                        h,
                        &rgba8,
                        print_state.dpi,
                        icc_bytes.as_deref(),
                    ) {
                        Ok(()) => Ok(tr_format!(
                            "Exported Print TIFF ({0} DPI) to {1}.",
                            print_state.dpi,
                            out_path.display()
                        )),
                        Err(e) => {
                            modules_view::export_print_sheet_tiff_with_loader(
                                &print_state,
                                &entries,
                                &out_path,
                                loader,
                            )
                            .map_err(|fallback_err| {
                                tr_format!(
                                    "Failed to export Print TIFF: {0} ({1})",
                                    e,
                                    fallback_err
                                )
                            })?;
                            Ok(tr_format!(
                                "Exported Print TIFF to {0}.",
                                out_path.display()
                            ))
                        }
                    }
                });
            }
        }
        if a.print_via_os_dialog {
            let seq = PRINT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_pdf =
                std::env::temp_dir().join(format!("rawr_print_{}_{seq}.pdf", std::process::id()));
            let print_state = self.print_state.clone();
            let entries = self.entries.clone();
            self.spawn_module_export(
                tr("Preparing print sheet for OS dialog..."),
                ctx,
                move |loader| {
                    modules_view::compose_print_pages_pdf_with_loader(
                        &print_state,
                        &entries,
                        &tmp_pdf,
                        loader,
                    )?;
                    rawr_platform::open_in_os_print_dialog(&tmp_pdf)
                        .map_err(|e| tr_format!("Could not open OS print dialog: {0}", e))
                },
            );
        }
        if a.print_direct_to_printer {
            let seq = PRINT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_pdf =
                std::env::temp_dir().join(format!("rawr_print_{}_{seq}.pdf", std::process::id()));
            let print_state = self.print_state.clone();
            let entries = self.entries.clone();
            self.spawn_module_export(
                tr("Sending print sheet to system printer..."),
                ctx,
                move |loader| {
                    modules_view::compose_print_pages_pdf_with_loader(
                        &print_state,
                        &entries,
                        &tmp_pdf,
                        loader,
                    )?;
                    rawr_platform::send_to_system_printer(&tmp_pdf)
                        .map_err(|e| tr_format!("Direct print failed: {0}", e))
                },
            );
        }
        if a.save_print_templates {
            match self.save_print_templates() {
                Ok(()) => {
                    self.error = None;
                    self.status_banner = Some(tr("Saved print templates.").to_owned());
                }
                Err(e) => self.error = Some(e),
            }
        }
        if a.export_book_pdf {
            if self.pending_module_export.is_some() {
                self.status_banner =
                    Some(tr("A print/book export is already running...").to_owned());
            } else if let Some(out_path) = rfd::FileDialog::new()
                .set_title(tr("Export Photo Book PDF"))
                .add_filter(tr("PDF Document"), &["pdf"])
                .set_file_name("photo_book.pdf")
                .save_file()
            {
                let book_state = self.book_state.clone();
                self.spawn_module_export(tr("Exporting Photo Book PDF..."), ctx, move |loader| {
                    let pages = modules_view::export_book_to_pdf_with_loader(
                        &book_state,
                        &out_path,
                        loader,
                    )?;
                    Ok(tr_format!(
                        "Exported {0}-page Photo Book PDF to {1}.",
                        pages,
                        out_path.display()
                    ))
                });
            }
        }
        if a.exit_slideshow {
            self.set_mode(WorkspaceMode::Library, ctx);
        }
        if a.export_slideshow_mp4 && !self.slideshow_state.exporting_mp4 {
            let slide_sources: Vec<PathBuf> = self
                .entries
                .iter()
                .filter(|e| !e.is_video)
                .map(|e| e.path.clone())
                .collect();
            if slide_sources.is_empty() {
                self.error = Some(tr("No photos available to export slideshow MP4.").to_owned());
            } else if let Some(out_mp4) = rfd::FileDialog::new()
                .set_title(tr("Export Slideshow MP4"))
                .add_filter(tr("MP4 Video"), &["mp4"])
                .set_file_name("slideshow.mp4")
                .save_file()
            {
                let duration_secs = self.slideshow_state.duration_secs;
                let ai_cache_dir = self.ai_cache_dir.clone();
                let lens_db = Arc::clone(&self.lens_db);
                let thumb_cache = self.catalog.thumbnail_cache().clone();
                let (tx, rx) = mpsc::channel();
                self.slideshow_export_rx = Some(rx);
                self.slideshow_state.exporting_mp4 = true;
                self.status_banner = Some(tr_format!(
                    "Exporting {0}-slide MP4 video...",
                    slide_sources.len()
                ));
                let ctx_export = ctx.clone();
                std::thread::spawn(move || {
                    struct TempDirCleanup(PathBuf);
                    impl Drop for TempDirCleanup {
                        fn drop(&mut self) {
                            let _ = std::fs::remove_dir_all(&self.0);
                        }
                    }

                    let stamp = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let temp_dir = std::env::temp_dir()
                        .join(format!("rawr_slideshow_mp4_{}_{stamp}", std::process::id()));
                    let res: SlideshowExportPayload = (|| {
                        std::fs::create_dir_all(&temp_dir).map_err(|e| {
                            tr_format!("Failed to create slideshow temp dir: {0}", e)
                        })?;
                        let _cleanup = TempDirCleanup(temp_dir.clone());
                        let mut gpu_slot: Option<HeadlessGpu> = None;
                        let mut slide_paths = Vec::with_capacity(slide_sources.len());
                        for (idx, photo_path) in slide_sources.iter().enumerate() {
                            if let Some((w, h, rgba8)) = render_developed_photo_rgba8_with_gpu(
                                &mut gpu_slot,
                                photo_path,
                                1920,
                                &ai_cache_dir,
                                &lens_db,
                                &thumb_cache,
                            ) && let Some(img) = image::RgbaImage::from_raw(w, h, rgba8)
                            {
                                let frame_path = temp_dir.join(format!("slide_{idx:04}.png"));
                                img.save(&frame_path).map_err(|e| {
                                    tr_format!("Failed to save slide frame {0}: {1}", idx, e)
                                })?;
                                slide_paths.push(frame_path);
                            }
                        }
                        if slide_paths.is_empty() {
                            return Err(tr("Failed to render any slideshow frames.").to_owned());
                        }
                        let count = slide_paths.len();
                        rawr_platform::export_slideshow_mp4(
                            &slide_paths,
                            duration_secs,
                            1920,
                            1080,
                            30,
                            &out_mp4,
                        )
                        .map_err(|e| e.to_string())?;
                        Ok((out_mp4, count))
                    })();
                    let _ = tx.send(res);
                    ctx_export.request_repaint();
                });
            }
        }
        if let Some((path, trim_in, trim_out)) = a.update_video_trim {
            self.curate(Some(&path), |c| {
                c.video_trim_in_sec = trim_in;
                c.video_trim_out_sec = trim_out;
            });
        }
        if let Some(path) = a.open_video_external
            && let Err(e) = open_in_os_default(&path)
        {
            self.error = Some(tr_format!("Could not open video externally: {0}", e));
        }
        if let Some((path, time_sec)) = a.seek_video_time {
            let clamped = time_sec.max(0.0);
            self.video_player.current_time_sec = clamped;
            if self.video_decode_in_flight {
                self.pending_video_seek = Some(f64::from(clamped));
            } else {
                self.request_video_frame(path, clamped, ctx);
            }
        }
        if let Some((path, time_sec)) = a.capture_video_still
            && self.video_still_rx.is_none()
        {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("video_still");
            let default_name = format!("{stem}_{:.1}s.png", time_sec.max(0.0));
            let mut dlg = rfd::FileDialog::new()
                .set_title(tr("Capture Video Still (PNG)"))
                .add_filter(tr("PNG Image"), &["png"])
                .set_file_name(&default_name);
            if let Some(parent) = path.parent() {
                dlg = dlg.set_directory(parent);
            }
            if let Some(out_path) = dlg.save_file() {
                let (tx, rx) = mpsc::channel();
                self.video_still_rx = Some(rx);
                self.video_player.status_message =
                    Some(tr("Capturing full-res still...").to_owned());
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let res = rawr_platform::capture_video_still(
                        &path,
                        f64::from(time_sec.max(0.0)),
                        &out_path,
                    )
                    .map(|()| out_path)
                    .map_err(|e| e.to_string());
                    let _ = tx.send(res);
                    ctx.request_repaint();
                });
            }
        }
        if let Some(path) = a.export_graded_video
            && !self.video_player.exporting
        {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("graded_video");
            let default_name = format!("{stem}_graded.mp4");
            let mut dlg = rfd::FileDialog::new()
                .set_title(tr("Export Graded MP4 Video"))
                .add_filter(tr("MP4 Video"), &["mp4"])
                .set_file_name(&default_name);
            if let Some(parent) = path.parent() {
                dlg = dlg.set_directory(parent);
            }
            if let Some(out_mp4) = dlg.save_file() {
                let trim_in = f64::from(
                    self.sidecar
                        .curation
                        .video_trim_in_sec
                        .unwrap_or(0.0)
                        .max(0.0),
                );
                let trim_out = self.sidecar.curation.video_trim_out_sec.map(f64::from);
                let apply_grade =
                    self.video_player.apply_develop_grade_on_export && !self.recipe.is_neutral();
                let recipe = self.recipe.clone();
                let lens_db = Arc::clone(&self.lens_db);
                let (tx, rx) = mpsc::channel();
                self.video_export_rx = Some(rx);
                self.video_player.exporting = true;
                self.video_player.status_message = Some(if apply_grade {
                    tr("Generating 3D LUT and exporting graded MP4...").to_owned()
                } else {
                    tr("Exporting trimmed MP4...").to_owned()
                });
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let temp_lut = if apply_grade {
                        generate_recipe_cube_lut_file(&recipe, &lens_db)
                    } else {
                        None
                    };
                    let res = rawr_platform::export_trimmed_graded_video(
                        &path,
                        trim_in,
                        trim_out,
                        temp_lut.as_deref(),
                        &out_mp4,
                    )
                    .map(|()| out_mp4)
                    .map_err(|e| e.to_string());
                    if let Some(lut_path) = temp_lut {
                        let _ = std::fs::remove_file(lut_path);
                    }
                    let _ = tx.send(res);
                    ctx.request_repaint();
                });
            }
        }
        if a.detect_tether_camera {
            self.start_detect_tether_camera(ctx);
        }
        if a.refresh_tether_settings {
            self.start_refresh_tether_settings(ctx);
        }
        if let Some((key, value)) = a.set_tether_config {
            self.start_set_tether_config(key, value, ctx);
        }
        if let Some(enabled) = a.toggle_tether_live_view {
            if enabled && self.tether_state.active && self.tether_state.connected_camera.is_some() {
                self.tether_state.live_view_active = true;
                self.tether_live_view_last_req = 0.0;
                self.tether_state.tether_status = Some(tr("Live View (EVF) active.").to_owned());
                if self.mode != WorkspaceMode::Develop {
                    self.set_mode(WorkspaceMode::Develop, ctx);
                }
            } else {
                self.stop_tether_live_view();
            }
        }
        if a.tether_capture_usb {
            self.start_tether_capture_usb(ctx);
        }
        if a.trigger_tether_shutter {
            self.trigger_tether_shutter_command(ctx);
        }
        if a.stop_tether {
            self.stop_tether_session();
        }
    }

    fn request_video_frame(&mut self, path: PathBuf, time_sec: f32, ctx: &Context) {
        let clamped = time_sec.max(0.0);
        if self.video_decode_in_flight || self.video_frame_rx.is_some() {
            self.pending_video_seek = Some(f64::from(clamped));
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.video_decode_in_flight = true;
        self.video_frame_rx = Some((path.clone(), rx));
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = rawr_platform::extract_video_frame_rgba(&path, f64::from(clamped), 1280)
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn show_secondary_window(&mut self, ctx: &Context) {
        if !self.secondary_window_open {
            return;
        }
        let active_entry = self.selected.as_ref().and_then(|p| {
            self.entries
                .iter()
                .find(|e| &e.path == p)
                .or_else(|| self.all.iter().find(|e| &e.path == p))
                .cloned()
        });
        let tex_id_and_size = active_entry.as_ref().and_then(|e| {
            self.thumbs
                .get_or_request(&e.path, self.catalog.thumbnail_cache(), ctx)
                .map(|t| (t.id(), t.resolution_vec2()))
        });
        let rating = self.sidecar.curation.rating;
        let flag = self.sidecar.curation.flag;

        let mut should_close = false;
        let mut secondary_viewport = egui::ViewportBuilder::default()
            .with_title(tr("RAWr - Secondary Display"))
            .with_inner_size([1024.0, 720.0]);
        if let Some(icon) = &self.app_icon {
            secondary_viewport = secondary_viewport.with_icon(Arc::clone(icon));
        }
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("rawr_secondary_display"),
            secondary_viewport,
            |ctx, _| {
                if ctx.input(|i| i.viewport().close_requested()) {
                    should_close = true;
                }
                egui::Panel::bottom("rawr_secondary_footer")
                    .exact_size(36.0)
                    .frame(
                        egui::Frame::new()
                            .fill(theme::BG_PANEL)
                            .inner_margin(egui::Margin::symmetric(14, 8)),
                    )
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            let title = active_entry
                                .as_ref()
                                .map(|e| e.file_name.as_str())
                                .unwrap_or(tr("No active photo"));
                            ui.label(
                                RichText::new(title)
                                    .size(12.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let flag_txt = match flag {
                                    PickFlag::Picked => tr("PICKED"),
                                    PickFlag::Rejected => tr("REJECTED"),
                                    PickFlag::Unflagged => tr("UNFLAGGED"),
                                };
                                let flag_col = match flag {
                                    PickFlag::Picked => Color32::from_rgb(34, 197, 94),
                                    PickFlag::Rejected => Color32::from_rgb(239, 68, 68),
                                    PickFlag::Unflagged => theme::TEXT_MUTED,
                                };
                                ui.label(
                                    RichText::new(flag_txt).size(11.0).strong().color(flag_col),
                                );
                                ui.separator();
                                let stars = if rating > 0 {
                                    "*".repeat(rating.min(5) as usize)
                                } else {
                                    tr("Unrated").to_owned()
                                };
                                ui.label(
                                    RichText::new(stars)
                                        .monospace()
                                        .size(12.0)
                                        .color(Color32::from_rgb(234, 179, 8)),
                                );
                            });
                        });
                    });
                egui::CentralPanel::default()
                    .frame(egui::Frame::new().fill(theme::BG_CANVAS))
                    .show(ctx, |ui| {
                        let rect = ui.available_rect_before_wrap();
                        let painter = ui.painter_at(rect);
                        if let Some((tex_id, tex_size)) = tex_id_and_size {
                            let fitted = fit_rect_aspect(rect.shrink(16.0), tex_size);
                            painter.image(
                                tex_id,
                                fitted,
                                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else {
                            painter.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                tr("Select a photo to preview on Secondary Display"),
                                FontId::proportional(14.0),
                                theme::TEXT_MUTED,
                            );
                        }
                    });
            },
        );
        if should_close {
            self.secondary_window_open = false;
        }
    }

    fn library(&mut self, ui: &mut Ui) -> LibraryAction {
        let mut a = library_view::render_dam_filter_bar(
            ui,
            &mut self.filter,
            &self.facets,
            &mut self.library_view_state,
            self.entries.len(),
            self.selected_paths.len(),
            self.show_metadata_panel,
        );
        if self.show_left_panel {
            let count = |flag| self.all.iter().filter(|e| e.flag == flag).count();
            a.merge(library_view::render_studio_sidebar(
                ui,
                &mut self.sidebar_state,
                &mut self.library_view_state,
                &self.scope,
                self.catalog.active_folder(),
                &self.subfolders,
                self.include_subfolders,
                self.all_indexed_count,
                &self.albums,
                &self.smart_collections,
                &self.people,
                &self.keyword_tree,
                self.all.len(),
                count(PickFlag::Picked),
                count(PickFlag::Rejected),
                self.selected_paths.len(),
            ));
        }
        if self.show_metadata_panel && self.show_right_panel {
            if let Some(sel) = self.selected.clone() {
                self.refresh_cached_photo_album_ids(&sel);
            } else {
                self.photo_album_ids_cache_key = None;
                self.photo_album_ids.clear();
                self.photo_album_ids_vec.clear();
            }
            let active_entry = self.selected.as_ref().and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.all.iter().find(|e| &e.path == p))
            });
            a.merge(library_view::render_library_right_panel(
                ui,
                &mut self.metadata_panel_state,
                &mut self.library_view_state,
                active_entry,
                &self.albums,
                &self.photo_album_ids_vec,
                &self.develop_state.presets,
                self.selected_paths.len().max(1),
            ));
        }
        self.render_side_panel_toggles(ui);
        a.merge(library_view::render_dam_grid(
            ui,
            &self.entries,
            self.selected.as_deref(),
            &self.selected_paths,
            &self.scope,
            &self.albums,
            &mut self.library_view_state,
            &mut self.thumb_size,
            &mut self.thumbs,
            self.catalog.thumbnail_cache(),
            self.clipboard.is_some(),
        ));
        a
    }

    fn survey(&mut self, ui: &mut Ui) -> LibraryAction {
        self.last_viewport_rect = Some(ui.available_rect_before_wrap());
        let survey_entries: Vec<CatalogEntry> = self
            .survey_paths
            .iter()
            .filter_map(|p| {
                self.all
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.entries.iter().find(|e| &e.path == p))
                    .cloned()
            })
            .collect();
        library_view::render_survey_view(
            ui,
            &survey_entries,
            self.selected.as_deref(),
            &mut self.thumbs,
            self.catalog.thumbnail_cache(),
        )
    }

    fn compare(&mut self, ui: &mut Ui) -> LibraryAction {
        self.last_viewport_rect = Some(ui.available_rect_before_wrap());
        let find =
            |path: &Option<PathBuf>| self.all.iter().find(|e| Some(&e.path) == path.as_ref());
        let primary = find(&self.selected);
        let secondary = find(&self.candidate);
        for entry in [primary, secondary].into_iter().flatten() {
            self.thumbs
                .get_or_request(&entry.path, self.catalog.thumbnail_cache(), ui.ctx());
        }
        library_view::render_compare_view(
            ui,
            primary,
            secondary,
            primary.and_then(|e| self.thumbs.get(&e.path)),
            secondary.and_then(|e| self.thumbs.get(&e.path)),
            &mut self.compare_zoom,
            &mut self.compare_pan,
        )
    }

    fn save_user_preset_action(&mut self, name: String, category: String) {
        let id = self.make_user_preset_id(&name);
        let preset = Preset {
            id,
            name: name.clone(),
            category,
            built_in: false,
            recipe: self.recipe.clone(),
            mask: CopySyncMask::default(),
        };
        match rawr_core::save_user_preset(&self.presets_dir, &preset) {
            Ok(_) => {
                self.error = None;
                self.reload_presets();
                self.status_banner = Some(tr_format!("Saved preset \"{0}\".", name));
            }
            Err(e) => self.error = Some(tr_format!("Failed to save preset: {0}", e)),
        }
    }

    fn delete_user_preset_action(&mut self, id: &str) {
        match rawr_core::delete_user_preset(&self.presets_dir, id) {
            Ok(_) => {
                if self.develop_state.active_preset_id.as_deref() == Some(id) {
                    self.active_preset_base = None;
                    self.develop_state.active_preset_id = None;
                }
                self.error = None;
                self.reload_presets();
                self.status_banner = Some(tr("Deleted user preset.").into());
            }
            Err(e) => self.error = Some(tr_format!("Failed to delete preset: {0}", e)),
        }
    }

    fn pick_and_import_xmp_preset(&mut self) {
        if let Some(paths) = rfd::FileDialog::new()
            .set_title(tr("Import Presets (.xmp, .lrtemplate, .zip, .json)"))
            .add_filter(
                tr("RAWr & XMP Presets"),
                &["xmp", "lrtemplate", "zip", "json"],
            )
            .add_filter(tr("XMP Develop Preset"), &["xmp"])
            .add_filter(tr("Legacy Template Preset"), &["lrtemplate"])
            .add_filter(tr("Preset Pack (.zip)"), &["zip"])
            .add_filter(tr("rawr JSON Preset"), &["json"])
            .pick_files()
        {
            self.import_presets_from_paths(&paths);
        }
    }

    fn pick_and_import_preset_folder(&mut self) {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title(tr("Import Preset Folder / Pack"))
            .pick_folder()
        {
            self.import_presets_from_paths(&[dir]);
        }
    }

    fn apply_preset_with_base(&mut self, preset: Preset) {
        let base = self
            .active_preset_base
            .as_ref()
            .map(|(b, _)| b.clone())
            .unwrap_or_else(|| self.recipe.clone());
        self.develop_state.preset_amount = 1.0;
        let mut next = base.clone();
        preset.apply_to_with_amount(&mut next, 1.0);
        self.active_preset_base = Some((base, preset.clone()));
        self.develop_state.active_preset_id = Some(preset.id.clone());
        self.recipe = next;
        self.commit_with_label_preserving_preset(tr_format!("Preset: {0}", preset.name));
        self.gpu_dirty = true;
    }

    fn apply_preset_amount(&mut self, commit: bool) {
        if let Some((base, preset)) = self.active_preset_base.clone() {
            let mut next = base;
            preset.apply_to_with_amount(&mut next, self.develop_state.preset_amount);
            self.recipe = next;
            self.gpu_dirty = true;
            if commit {
                let pct = (self.develop_state.preset_amount * 100.0).round();
                self.commit_with_label_preserving_preset(tr_format!(
                    "Preset: {0} ({1}%)",
                    preset.name,
                    format_args!("{:.0}", pct)
                ));
            }
        }
    }

    fn develop_left(&mut self, ui: &mut Ui) {
        if self.decoded.is_none() {
            return;
        }
        let ctx = ui.ctx().clone();
        let active_thumb = self.selected.as_deref().and_then(|p| {
            self.thumbs
                .get_or_request(p, self.catalog.thumbnail_cache(), &ctx)
                .cloned()
        });
        let mut out = develop_left_panel::render_develop_left_panel(
            ui,
            &mut self.develop_state,
            &self.sidecar,
            &self.history_labels,
            self.history.cursor(),
            active_thumb.as_ref(),
            self.canvas.effective_zoom_ratio(),
            self.canvas.pan_normalized(),
            self.clipboard.is_some(),
        );
        if let Some(preset_id) = out.apply_auto_retouch.take() {
            self.start_auto_retouch_preset(&preset_id, &ctx);
        }
        if let Some(preset_id) = out.apply_user_adaptive_preset.take() {
            self.start_user_adaptive_preset(&preset_id, &ctx);
        }
        if let Some(preset_id) = out.delete_user_adaptive_preset.take() {
            self.delete_user_adaptive_preset_action(&preset_id);
        }
        self.left_panel_action(out);
    }

    fn left_panel_action(&mut self, out: DevelopLeftOutput) {
        if let Some(z) = out.set_zoom {
            self.canvas.set_navigator_zoom(z);
        }
        if let Some(uv) = out.pan_to_normalized {
            self.canvas.pan_to_normalized(uv);
        }
        if let Some(preset) = out.apply_preset {
            self.apply_preset_with_base(preset);
        }
        if out.preset_amount_changed || out.preset_amount_committed {
            self.apply_preset_amount(out.preset_amount_committed);
        }
        if let Some((name, category)) = out.save_user_preset {
            self.save_user_preset_action(name, category);
        }
        if let Some(id) = out.delete_user_preset {
            self.delete_user_preset_action(&id);
        }
        if out.import_xmp_preset {
            self.pick_and_import_xmp_preset();
        }
        if out.import_preset_folder {
            self.pick_and_import_preset_folder();
        }
        if let Some(name) = out.create_snapshot_name {
            self.sidecar.add_snapshot(
                name,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            );
            self.persist();
        }
        if let Some(recipe) = out.restore_recipe {
            self.recipe = recipe;
            self.reset_tool();
            self.commit_with_label(tr("Restore Snapshot"));
            self.gpu_dirty = true;
        }
        if out.create_virtual_copy || out.switch_virtual_copy.is_some() {
            self.persist_sidecar_if_dirty();
            if let Some(id) = out.switch_virtual_copy {
                self.sidecar.active_copy_id = id;
            } else {
                self.sidecar.create_virtual_copy(tr_format!(
                    "Copy {0}",
                    self.sidecar.virtual_copies.len() + 1
                ));
            }
            self.reset_version();
            self.persist();
        }
        if let Some(idx) = out.jump_to_history {
            self.jump_to_history(idx);
        }
        if out.open_copy_settings {
            self.copy_paste_dialog.open_copy(self.clipboard_mask);
        }
        if out.paste_settings {
            self.paste();
        }
    }

    fn inspector(&mut self, ui: &mut Ui) {
        let Some(img) = &self.decoded else { return };
        self.develop_state.active_photo_is_bayer = rawr_ai::is_bayer_decoded(img);
        let (hist, has_lut, has_dcp) = self
            .render_state
            .as_ref()
            .and_then(|rs| {
                let renderer = rs.renderer.read();
                let p = renderer.callback_resources.get::<RawrGpuPipeline>()?;
                Some((
                    p.histogram().clone(),
                    p.has_cube_lut(),
                    p.dcp_matrix().is_some(),
                ))
            })
            .unwrap_or_default();
        let optics_info = self.lens_db.inspect_match(
            &OpticsQuery::from_metadata(&img.metadata),
            &self.recipe.optics,
        );
        let tab = self.develop_state.active_tab;
        self.develop_state.object_prompt_summary = self.canvas.object_prompt_summary();
        let out = egui::Panel::right("develop")
            .default_size(362.)
            .size_range(336.0..=480.)
            .resizable(true)
            .frame(egui::Frame::new().fill(theme::BG_PANEL).inner_margin(12))
            .show(ui, |ui| {
                ui.spacing_mut().button_padding = vec2(6., 4.);
                ui.spacing_mut().item_spacing = vec2(6., 5.);
                develop_panel::render_develop_inspector(
                    ui,
                    &mut self.develop_state,
                    &mut self.recipe,
                    &mut self.sidecar,
                    Some(&img.metadata),
                    &hist,
                    &mut self.overlays,
                    &mut self.canvas.tool,
                    has_lut,
                    has_dcp,
                    &self.lens_db,
                    &optics_info,
                    self.clipboard.is_some(),
                )
            })
            .inner;
        self.canvas.object_point_negative = self.develop_state.object_point_negative;
        if tab != self.develop_state.active_tab {
            self.canvas.tool = ActiveCanvasTool::PanZoom;
            self.overlays.selected_mask_overlay = None;
        }
        let ctx = ui.ctx().clone();
        self.panel_action(out, &ctx);
    }

    fn panel_action(&mut self, a: DevelopPanelOutput, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        self.gpu_dirty |= a.changed || a.overlays_changed;
        if a.committed {
            self.commit();
        }
        if a.curation_changed {
            let keywords_changed = self.selected.as_deref().is_some_and(|sel| {
                self.all
                    .iter()
                    .find(|e| e.path == sel)
                    .is_some_and(|e| e.keywords != self.sidecar.curation.keywords)
            });
            self.persist();
            self.refresh_after_curation_change(keywords_changed);
        }
        if a.load_lut_requested || a.load_dcp_requested {
            let lut = a.load_lut_requested;
            let (label, ext) = if lut {
                ("3D LUT", "cube")
            } else {
                (tr("Camera profile"), "dcp")
            };
            if let Some(path) = rfd::FileDialog::new().add_filter(label, &[ext]).pick_file() {
                let valid = if lut {
                    Lut3D::from_file(&path)
                        .map(|_| ())
                        .map_err(|e| e.to_string())
                } else {
                    load_matrix(&path).map(|_| ())
                };
                match valid {
                    Ok(()) => {
                        let name = Some(path.to_string_lossy().into_owned());
                        if lut {
                            self.recipe.lut_path = name;
                            self.gpu_lut = None;
                        } else {
                            self.recipe.dcp_path = name;
                            self.gpu_dcp = None;
                        }
                        self.commit();
                        self.gpu_dirty = true;
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }
        if a.clear_lut_requested || a.clear_dcp_requested {
            if a.clear_lut_requested {
                self.recipe.lut_path = None;
            }
            if a.clear_dcp_requested {
                self.recipe.dcp_path = None;
            }
            self.commit();
            self.gpu_dirty = true;
        }
        if let Some(name) = a.create_snapshot_name {
            self.sidecar.add_snapshot(
                name,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            );
            self.persist();
        }
        if let Some(recipe) = a.restore_recipe {
            self.recipe = recipe;
            self.reset_tool();
            self.commit();
            self.gpu_dirty = true;
        }
        if a.create_virtual_copy || a.switch_virtual_copy.is_some() {
            self.persist_sidecar_if_dirty();
            if let Some(id) = a.switch_virtual_copy {
                self.sidecar.active_copy_id = id;
            } else {
                self.sidecar.create_virtual_copy(tr_format!(
                    "Copy {0}",
                    self.sidecar.virtual_copies.len() + 1
                ));
            }
            self.reset_version();
            self.persist();
        }
        if a.copy_settings {
            self.clipboard = Some(self.recipe.clone());
        }
        if a.paste_settings {
            self.paste();
        }
        if a.sync_folder_settings {
            self.sync_folder();
        }
        if a.open_copy_settings_dialog {
            self.copy_paste_dialog.open_copy(self.clipboard_mask);
        }
        if a.open_paste_settings_dialog && self.clipboard.is_some() {
            self.copy_paste_dialog.open_paste(self.clipboard_mask);
        }
        if a.open_sync_folder_dialog {
            let count = self
                .all
                .iter()
                .filter(|e| Some(&e.path) != self.selected.as_ref())
                .count();
            self.copy_paste_dialog.open_sync(
                self.clipboard_mask,
                count,
                tr("current scope").to_owned(),
            );
        }
        if let Some(preset) = a.apply_preset {
            self.apply_preset_with_base(preset);
        }
        if a.preset_amount_changed || a.preset_amount_committed {
            self.apply_preset_amount(a.preset_amount_committed);
        }
        if let Some((name, category)) = a.save_user_preset {
            self.save_user_preset_action(name, category);
        }
        if let Some(id) = a.delete_user_preset {
            self.delete_user_preset_action(&id);
        }
        if a.import_xmp_preset {
            self.pick_and_import_xmp_preset();
        }
        if a.import_preset_folder {
            self.pick_and_import_preset_folder();
        }
        if a.auto_tone_requested {
            self.compute_auto_tone();
        }
        if a.reset_all_requested {
            self.reset_all_develop_settings();
        }
        if a.export_requested {
            self.open_export(false);
        }
        if a.reload_shaders_requested {
            self.reload();
        }
        if let Some(target) = a.generate_ai_mask {
            self.start_ai_mask(target, ctx);
        }
        if let Some(strength) = a.run_ai_denoise {
            self.start_ai_denoise(strength, ctx);
        }
        if a.cancel_ai_job {
            self.cancel_ai_job();
        }
        if let Some((kind, tier)) = a.download_ai_model {
            self.start_model_downloads(vec![ModelDownloadTarget::Catalog(kind, tier)], ctx);
        }
        if let Some(tier) = a.download_all_mask_models {
            self.start_download_all_mask_models(tier, ctx);
        }
        if let Some(id) = a.download_denoise_model {
            self.start_model_downloads(vec![ModelDownloadTarget::Denoise(id)], ctx);
        }
        if let Some(id) = a.download_gen_fill_model {
            self.start_model_downloads(vec![ModelDownloadTarget::GenerativeFill(id)], ctx);
        }
        if a.cancel_ai_download {
            self.cancel_model_downloads();
        }
        if let Some((kind, tier)) = a.import_ai_model {
            self.import_local_model(kind, tier);
        }
        if let Some(id) = a.import_denoise_model {
            self.import_local_denoise_model(id);
        }
        if let Some((kind, tier)) = a.delete_ai_model {
            self.delete_ai_model(kind, tier);
        }
        if let Some(id) = a.delete_denoise_model {
            self.delete_denoise_model(id);
        }
        if let Some(id) = a.delete_gen_fill_model {
            self.delete_generative_fill_model(id);
        }
        if a.load_lensfun_dir_requested {
            self.import_lens_profile_file();
        }
        if a.load_lcp_file_requested {
            self.pick_custom_lcp_file();
        }
        if a.clear_lcp_file_requested {
            self.recipe.optics.custom_lcp_path = None;
            if self.recipe.optics.profile_source == LensProfileSource::CustomLcp {
                self.recipe.optics.profile_source = LensProfileSource::Auto;
            }
            self.commit();
            self.gpu_dirty = true;
        }
        if a.update_lensfun_db_requested {
            self.start_lensfun_db_update(ctx);
        }
        if a.generate_lens_blur_depth {
            self.start_lens_blur_depth(ctx);
        }
        if a.run_auto_upright {
            self.run_auto_upright();
        }
        if a.solve_guided_upright {
            self.run_guided_upright_solver();
        }
        if let Some(part) = a.generate_people_mask {
            self.start_people_part_mask(part, ctx);
        }
        if let Some(preset_id) = a.apply_auto_retouch {
            self.start_auto_retouch_preset(&preset_id, ctx);
        }
        if let Some(preset_id) = a.apply_user_adaptive_preset {
            self.start_user_adaptive_preset(&preset_id, ctx);
        }
        if let Some(name) = a.save_user_adaptive_preset {
            self.save_user_adaptive_preset_action(name);
        }
        if let Some(id) = a.delete_user_adaptive_preset {
            self.delete_user_adaptive_preset_action(&id);
        }
        if a.scan_portrait_people {
            self.start_scan_portrait_people(ctx);
        }
        if a.update_stale_ai_masks {
            self.start_update_stale_ai_masks(ctx);
        }
        if a.run_auto_blemish_spots {
            self.start_auto_blemish_spots(ctx);
        }
        if a.suite_amount_changed || a.suite_amount_committed {
            self.apply_suite_amount(a.suite_amount_committed);
        }
        if a.run_super_resolution {
            self.start_super_resolution(ctx);
        }
        if let Some(strength) = a.run_remove_reflections {
            self.start_remove_reflections(strength, ctx);
        }
        if a.run_remove_bg_people {
            self.start_remove_bg_people(ctx);
        }
        if a.toggle_reference_view {
            self.toggle_reference_view();
        }
        if a.toggle_edr_window {
            self.toggle_edr_window();
        }
        if a.undo_object_prompt && self.canvas.undo_last_object_prompt() {
            if let Some(action) = self.canvas.current_object_prompt_action(true) {
                self.handle_canvas_action(action, ctx);
            } else {
                self.active_object_prompt_mask_id = None;
            }
        }
        if a.clear_object_prompt {
            self.canvas.clear_object_prompt();
            self.active_object_prompt_mask_id = None;
        }
        if let Some(enable) = a.toggle_ai_denoise_layer {
            if enable {
                self.spawn_toggle_ai_layer_on(AiCacheLayerKind::Denoise, ctx);
            } else {
                self.sidecar.ai_enhance.denoise_enabled = false;
                self.persist();
                self.request_resolve_active_ai_layer(ctx);
                self.error = None;
                self.status_banner =
                    Some(tr("AI Denoise layer disabled (showing active base).").to_owned());
            }
        }
        if a.clear_ai_denoise_layer {
            if let Some(fname) = self.sidecar.ai_enhance.denoise_cache_file.take() {
                let cache_path = self.ai_cache_dir.join(fname);
                if cache_path.exists() {
                    let _ = std::fs::remove_file(&cache_path);
                }
            }
            self.sidecar.ai_enhance.denoise_model = None;
            self.sidecar.ai_enhance.denoise_enabled = false;
            self.persist();
            self.request_resolve_active_ai_layer(ctx);
            self.error = None;
            self.status_banner =
                Some(tr("Cleared cached AI Denoise layer (restored original RAW).").to_owned());
        }
        if let Some(enable) = a.toggle_ai_remove_layer {
            if enable {
                self.spawn_toggle_ai_layer_on(AiCacheLayerKind::Remove, ctx);
            } else {
                self.sidecar.ai_enhance.remove_enabled = false;
                self.persist();
                self.request_resolve_active_ai_layer(ctx);
                self.error = None;
                self.status_banner = Some(tr("AI Remove layer disabled.").to_owned());
            }
        }
        if a.clear_ai_remove_layer {
            if let Some(fname) = self.sidecar.ai_enhance.remove_cache_file.take() {
                let cache_path = self.ai_cache_dir.join(fname);
                if cache_path.exists() {
                    let _ = std::fs::remove_file(&cache_path);
                }
            }
            self.sidecar.ai_enhance.remove_enabled = false;
            self.persist();
            self.request_resolve_active_ai_layer(ctx);
            self.error = None;
            self.status_banner = Some(tr("Cleared cached AI Remove layer.").to_owned());
        }
        if let Some(enable) = a.toggle_ai_super_res_layer {
            if enable {
                self.spawn_toggle_ai_layer_on(AiCacheLayerKind::SuperRes, ctx);
            } else {
                self.sidecar.ai_enhance.super_res_enabled = false;
                self.persist();
                self.request_resolve_active_ai_layer(ctx);
                self.error = None;
                self.status_banner = Some(tr("AI Super-Res 2x layer disabled.").to_owned());
            }
        }
        if a.clear_ai_super_res_layer {
            if let Some(fname) = self.sidecar.ai_enhance.super_res_cache_file.take() {
                let cache_path = self.ai_cache_dir.join(fname);
                if cache_path.exists() {
                    let _ = std::fs::remove_file(&cache_path);
                }
            }
            self.sidecar.ai_enhance.super_res_enabled = false;
            self.persist();
            self.request_resolve_active_ai_layer(ctx);
            self.error = None;
            self.status_banner = Some(tr("Cleared cached AI Super-Res 2x layer.").to_owned());
        }
        if a.save_enhanced_dng_requested {
            if self.pending_dng_export.is_some() {
                self.status_banner =
                    Some(tr("Enhanced DNG export already in progress...").to_owned());
            } else {
                let stem = self
                    .selected
                    .as_deref()
                    .and_then(Path::file_stem)
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("photo");
                let default_name = format!("{stem}-Enhanced.dng");
                let mut dlg = rfd::FileDialog::new()
                    .set_title(tr("Save Enhanced Linear DNG"))
                    .add_filter(tr("Adobe Linear DNG"), &["dng"])
                    .set_file_name(&default_name);
                if let Some(parent) = self.selected.as_deref().and_then(Path::parent) {
                    dlg = dlg.set_directory(parent);
                }
                if let Some(out_path) = dlg.save_file() {
                    self.save_enhanced_dng_to_path(&out_path, ctx);
                }
            }
        }
    }

    fn save_enhanced_dng_to_path(&mut self, out_path: &Path, ctx: &Context) {
        if self.pending_dng_export.is_some() {
            self.status_banner = Some(tr("Enhanced DNG export is already running...").to_owned());
            return;
        }
        let Some(img) = self.decoded.clone() else {
            self.error = Some(tr("No active photo loaded to save as Enhanced DNG.").to_owned());
            return;
        };
        let active_entry = self
            .selected
            .as_ref()
            .and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.all.iter().find(|e| &e.path == p))
            })
            .cloned();
        let selected_path = self.selected.clone();
        let sidecar = self.sidecar.clone();
        let out_path = out_path.to_path_buf();
        let (tx, rx) = mpsc::channel();
        self.pending_dng_export = Some(rx);
        self.error = None;
        self.status_banner = Some(tr("Saving Enhanced Linear DNG...").to_owned());
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let res: Result<PathBuf, String> = (|| {
                let converted;
                let linear_img: &DecodedImage = match &img.pixels {
                    DecodedPixels::LinearRec2020F16 { .. } => &img,
                    DecodedPixels::RawMosaic { .. } => {
                        converted = rawr_ai::denoise_decoded_image(&img, 0.0);
                        &converted
                    }
                };
                let DecodedPixels::LinearRec2020F16 { rgba_f16 } = &linear_img.pixels else {
                    return Err(tr("Failed to convert active image to Linear Rec.2020.").to_owned());
                };
                let mut meta = Self::build_export_metadata(
                    selected_path.as_deref(),
                    active_entry.as_ref(),
                    &sidecar,
                    Some(&img),
                );
                meta.source_exif_raw = selected_path.as_deref().and_then(extract_source_exif_bytes);
                rawr_export::write_linear_dng_from_linear_rec2020_f16(
                    &out_path,
                    linear_img.width,
                    linear_img.height,
                    rgba_f16,
                    Some(&meta),
                )
                .map(|()| out_path)
                .map_err(|e| tr_format!("Failed to save Enhanced DNG: {0}", e))
            })();
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }

    fn apply_updated_lens_db(&mut self, db: Arc<LensDatabase>) {
        self.develop_state.lensfun_profile_count = db.lens_count();
        self.lens_db = Arc::clone(&db);
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_lens_db(db);
        }
        self.gpu_dirty = true;
    }

    fn import_lens_profile_file(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(
                tr("Lens Profiles (Lensfun XML / Adobe LCP)"),
                &["xml", "lcp"],
            )
            .pick_file()
        else {
            return;
        };
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let target_subdir = if ext == "lcp" {
            self.profiles_dir.join("lcp")
        } else {
            self.profiles_dir.join("lensfun")
        };
        if let Err(e) = std::fs::create_dir_all(&target_subdir) {
            self.error = Some(tr_format!("Could not create profiles directory: {0}", e));
            return;
        }
        let Some(fname) = path.file_name() else {
            return;
        };
        let dest = target_subdir.join(fname);
        if let Err(e) = std::fs::copy(&path, &dest) {
            self.error = Some(tr_format!("Failed to copy lens profile: {0}", e));
            return;
        }
        let reloaded = Arc::new(LensDatabase::load_with_user_dirs(Some(&self.profiles_dir)));
        self.apply_updated_lens_db(reloaded);
        if ext == "lcp" {
            self.recipe.optics.custom_lcp_path = Some(dest.to_string_lossy().into_owned());
            self.commit();
        }
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Imported lens profile {0} ({1} cameras, {2} lenses).",
            fname.to_string_lossy(),
            self.lens_db.camera_count(),
            self.lens_db.lens_count()
        ));
    }

    fn pick_custom_lcp_file(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(tr("Adobe Lens Profile (.lcp)"), &["lcp"])
            .pick_file()
        else {
            return;
        };
        match rawr_optics::LcpProfile::load_file(&path) {
            Ok(prof) => {
                self.recipe.optics.custom_lcp_path = Some(path.to_string_lossy().into_owned());
                self.recipe.optics.profile_source = LensProfileSource::CustomLcp;
                self.commit();
                self.gpu_dirty = true;
                self.error = None;
                self.status_banner =
                    Some(tr_format!("Loaded Adobe .lcp profile: {0}", prof.lens_name));
            }
            Err(e) => {
                self.error = Some(e);
            }
        }
    }

    fn start_lensfun_db_update(&mut self, ctx: &Context) {
        if self.pending_lensfun_update.is_some() {
            return;
        }
        self.develop_state.lensfun_updating = true;
        let profiles_dir = self.profiles_dir.clone();
        let lensfun_dir = profiles_dir.join("lensfun");
        let (tx, rx) = mpsc::channel();
        self.pending_lensfun_update = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = download_lensfun_database(&lensfun_dir).map(|summary| {
                let db = LensDatabase::load_with_user_dirs(Some(&profiles_dir));
                (summary, db)
            });
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn mask_overlay(&mut self) {
        self.overlays.selected_mask_overlay =
            if self.overlays.selected_mask_overlay.is_some() || self.recipe.masks.is_empty() {
                None
            } else {
                Some(
                    self.develop_state
                        .selected_mask
                        .unwrap_or_default()
                        .min(self.recipe.masks.len() - 1),
                )
            };
    }

    fn any_modal_open(&self) -> bool {
        self.quick_start.open
            || self.shortcuts_overlay.open
            || self.export.open
            || self.web_gallery_dialog.open
            || self.import_dialog.open
            || self.copy_paste_dialog.open
            || self.batch_rename_dialog.open
            || self.smart_collection_dialog.open
            || self.auto_stack_dialog.open
            || self.ai_cull_dialog.open
            || self.tether_setup_dialog.open
            || self.focus_stack_dialog_open
    }

    fn close_top_modal(&mut self) {
        if self.quick_start.open {
            self.quick_start.open = false;
        } else if self.shortcuts_overlay.open {
            self.shortcuts_overlay.open = false;
        } else if self.focus_stack_dialog_open {
            self.focus_stack_dialog_open = false;
        } else if self.tether_setup_dialog.open {
            self.tether_setup_dialog.open = false;
        } else if self.ai_cull_dialog.open {
            self.ai_cull_dialog.open = false;
        } else if self.auto_stack_dialog.open {
            self.auto_stack_dialog.open = false;
        } else if self.smart_collection_dialog.open {
            self.smart_collection_dialog.open = false;
        } else if self.batch_rename_dialog.open {
            self.batch_rename_dialog.open = false;
        } else if self.copy_paste_dialog.open {
            self.copy_paste_dialog.open = false;
        } else if self.web_gallery_dialog.open {
            if !self.web_gallery_dialog.exporting {
                self.web_gallery_dialog.open = false;
            }
        } else if self.import_dialog.open {
            if !self.import_dialog.is_running() {
                self.import_dialog.open = false;
            }
        } else if self.export.open {
            self.export.open = false;
        }
    }

    fn shortcuts(&mut self, ctx: &Context) {
        let modal_open = self.any_modal_open();
        if (!modal_open || self.quick_start.open)
            && let Some(path) =
                ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_owned()))
        {
            self.open(path, ctx);
            return;
        }
        if modal_open {
            if self.shortcuts_overlay.open
                && ctx.input(|i| {
                    i.events.iter().any(|ev| match ev {
                        egui::Event::Key {
                            key: Key::Slash,
                            pressed: true,
                            modifiers,
                            ..
                        } if modifiers.shift || modifiers.command => true,
                        egui::Event::Key {
                            key: Key::Questionmark,
                            pressed: true,
                            ..
                        } => true,
                        _ => false,
                    })
                })
            {
                self.shortcuts_overlay.open = false;
                return;
            }
            if ctx.input(|i| i.key_pressed(Key::Escape))
                && !(self.quick_start.open && egui::Popup::is_any_open(ctx))
            {
                self.close_top_modal();
            }
            return;
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let events = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|ev| match ev {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        repeat,
                        ..
                    } if !modifiers.alt
                        && (!repeat || matches!(key, Key::ArrowLeft | Key::ArrowRight)) =>
                    {
                        Some((*key, modifiers.command, modifiers.shift))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        });
        for (key, cmd, shift) in events {
            match (key, cmd, shift) {
                // Shortcuts Cheat Sheet (? or Ctrl/Cmd+/)
                (Key::Questionmark, false, _)
                | (Key::Slash, true, _)
                | (Key::Slash, false, true) => {
                    self.shortcuts_overlay.open = !self.shortcuts_overlay.open;
                }

                // Panels & Focus (F5-F8, F11, Tab, Shift+Tab, Ctrl+Shift+F5)
                (Key::F5, true, true) => self.reload(),
                (Key::F5, false, false) => self.show_top_bar = !self.show_top_bar,
                (Key::F6, false, false) => self.show_filmstrip = !self.show_filmstrip,
                (Key::F7, false, false) => self.show_left_panel = !self.show_left_panel,
                (Key::F8, false, false) => self.show_right_panel = !self.show_right_panel,
                (Key::F11, false, false) => {
                    self.secondary_window_open = !self.secondary_window_open;
                }
                (Key::F12, false, false) if self.tether_state.active => {
                    if self.tether_state.connected_camera.is_some() {
                        self.start_tether_capture_usb(ctx);
                    } else if !self.tether_state.trigger_command.trim().is_empty() {
                        self.trigger_tether_shutter_command(ctx);
                    }
                }
                (Key::Tab, false, false) => {
                    if self.show_left_panel && self.show_right_panel {
                        self.show_left_panel = false;
                        self.show_right_panel = false;
                    } else {
                        self.show_left_panel = true;
                        self.show_right_panel = true;
                    }
                }
                (Key::Tab, false, true) => {
                    if self.show_top_bar
                        && self.show_filmstrip
                        && self.show_left_panel
                        && self.show_right_panel
                    {
                        self.show_top_bar = false;
                        self.show_filmstrip = false;
                        self.show_left_panel = false;
                        self.show_right_panel = false;
                    } else {
                        self.show_top_bar = true;
                        self.show_filmstrip = true;
                        self.show_left_panel = true;
                        self.show_right_panel = true;
                    }
                }

                // Import / Export / Batch / History
                (Key::I, true, true) if self.mode != WorkspaceMode::Compose => {
                    self.import_dialog
                        .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
                }
                (Key::A, true, false) if self.mode == WorkspaceMode::Library => {
                    self.selected_paths = self.entries.iter().map(|e| e.path.clone()).collect();
                    if self
                        .selected
                        .as_ref()
                        .is_none_or(|p| !self.selected_paths.contains(p))
                    {
                        self.set_active_photo(self.entries.first().map(|e| e.path.clone()), ctx);
                    }
                }
                (Key::D, true, false) if self.mode == WorkspaceMode::Library => {
                    self.selected_paths.clear();
                    if let Some(sel) = &self.selected {
                        self.selected_paths.insert(sel.clone());
                    }
                }
                (Key::O, true, _) => self.pick(shift, ctx),
                (Key::S, true, false) if self.mode == WorkspaceMode::Compose => {
                    self.save_compose_rawrcomp();
                }
                (Key::E, true, false) | (Key::E, true, true) => self.open_export(false),
                (Key::Z, true, _) if self.mode != WorkspaceMode::Compose => self.undo_redo(shift),
                (Key::C, true, true) if self.selected.is_some() || self.decoded.is_some() => {
                    self.copy_paste_dialog.open_copy(self.clipboard_mask);
                }
                (Key::V, true, true) => self.paste(),
                (Key::S, true, true) => {
                    let (count, scope_desc) =
                        if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
                            let c = self
                                .ordered_selected_paths()
                                .iter()
                                .filter(|p| Some(*p) != self.selected.as_ref())
                                .count();
                            (c, tr("selected photos").to_owned())
                        } else {
                            let c = self
                                .all
                                .iter()
                                .filter(|e| Some(&e.path) != self.selected.as_ref())
                                .count();
                            (c, tr("current scope").to_owned())
                        };
                    if count > 0 {
                        self.copy_paste_dialog
                            .open_sync(self.clipboard_mask, count, scope_desc);
                    }
                }
                (Key::R, true, true) => self.reset_all_develop_settings(),
                (Key::Quote, true, false) if self.selected.is_some() || self.decoded.is_some() => {
                    self.persist_sidecar_if_dirty();
                    self.sidecar.create_virtual_copy(tr_format!(
                        "Copy {0}",
                        self.sidecar.virtual_copies.len() + 1
                    ));
                    self.reset_version();
                    self.persist();
                    self.status_banner = Some(tr("Created virtual copy.").into());
                }
                (Key::G, true, false) => {
                    let paths = self.ordered_selected_paths();
                    if paths.len() >= 2 {
                        match self.catalog.stack_photos(&paths) {
                            Ok(_) => {
                                self.refresh();
                                self.status_banner =
                                    Some(tr_format!("Stacked {0} photos.", paths.len()));
                            }
                            Err(e) => self.error = Some(e.to_string()),
                        }
                    }
                }
                (Key::G, true, true) => {
                    let paths = self.ordered_selected_paths();
                    if !paths.is_empty() {
                        match self.catalog.unstack_photos(&paths) {
                            Ok(()) => {
                                self.refresh();
                                self.status_banner = Some(tr("Unstacked photo(s).").into());
                            }
                            Err(e) => self.error = Some(e.to_string()),
                        }
                    }
                }
                (Key::B, true, true) => {
                    self.set_scope(CatalogScope::QuickCollection);
                    self.refresh();
                    self.set_mode(WorkspaceMode::Library, ctx);
                }
                (Key::F2, false, false) => {
                    if !self.batch_rename_targets().is_empty() {
                        self.batch_rename_dialog.open_dialog();
                    }
                }

                // Shift-modified Develop & Culling Shortcuts
                (Key::O, false, true)
                    if self.mode == WorkspaceMode::Develop
                        && self.canvas.tool == ActiveCanvasTool::Crop =>
                {
                    self.canvas.crop_guide = self.canvas.crop_guide.next();
                }
                (Key::M, false, true) if self.mode == WorkspaceMode::Develop => {
                    self.activate_mask_tool(MaskToolKind::Radial);
                }
                (Key::R, false, true) if self.mode == WorkspaceMode::Develop => {
                    self.toggle_reference_view();
                }
                (Key::U, false, true) => {
                    if self.mode == WorkspaceMode::Develop {
                        self.compute_auto_tone();
                    } else if self.mode == WorkspaceMode::Library {
                        self.apply_quick_develop(QuickDevelopOp::AutoTone);
                    }
                }
                (Key::P, false, true) if self.mode != WorkspaceMode::Compose => {
                    if self.mode == WorkspaceMode::Develop {
                        self.overlays.focus_peaking ^= true;
                    } else {
                        self.curate_active_or_selection(|c| c.flag = PickFlag::Picked);
                        self.step(true, ctx);
                    }
                }
                (Key::S, false, true) if self.mode != WorkspaceMode::Compose => {
                    self.set_gamut_warning(!self.gamut_warning);
                }
                (Key::X, false, shift) if self.mode != WorkspaceMode::Compose => {
                    self.curate_active_or_selection(|c| c.flag = PickFlag::Rejected);
                    if self.auto_advance || shift {
                        self.step(true, ctx);
                    }
                }
                (
                    Key::Num0 | Key::Num1 | Key::Num2 | Key::Num3 | Key::Num4 | Key::Num5,
                    false,
                    shift,
                ) if self.mode != WorkspaceMode::Compose => {
                    let r = key as u8 - Key::Num0 as u8;
                    self.curate_active_or_selection(move |c| c.rating = r);
                    if self.auto_advance || shift {
                        self.step(true, ctx);
                    }
                }
                (Key::Num6 | Key::Num7 | Key::Num8 | Key::Num9, false, shift)
                    if self.mode != WorkspaceMode::Compose =>
                {
                    let color = match key {
                        Key::Num6 => ColorLabel::Red,
                        Key::Num7 => ColorLabel::Yellow,
                        Key::Num8 => ColorLabel::Green,
                        _ => ColorLabel::Blue,
                    };
                    self.curate_active_or_selection(move |c| c.color_label = color);
                    if self.auto_advance || shift {
                        self.step(true, ctx);
                    }
                }

                (_, true, _) | (_, _, true) => (),

                // Single-key darkroom workspace shortcuts (Compose owns single-key studio tools)
                (_, _, _) if self.mode == WorkspaceMode::Compose => (),
                (key, _, _) => match key {
                    Key::G => self.set_mode(WorkspaceMode::Library, ctx),
                    Key::D => self.set_mode(WorkspaceMode::Develop, ctx),
                    Key::C => self.set_mode(WorkspaceMode::Compare, ctx),
                    Key::N => self.set_mode(WorkspaceMode::Survey, ctx),
                    Key::E if self.mode == WorkspaceMode::Library => {
                        self.set_mode(WorkspaceMode::Develop, ctx);
                    }
                    Key::L => self.lights_out = (self.lights_out + 1) % 3,
                    Key::ArrowLeft | Key::ArrowRight if self.mode != WorkspaceMode::Slideshow => {
                        self.step(key == Key::ArrowRight, ctx);
                    }
                    Key::P => {
                        self.curate_active_or_selection(|c| c.flag = PickFlag::Picked);
                        if self.auto_advance {
                            self.step(true, ctx);
                        }
                    }
                    Key::U => {
                        self.curate_active_or_selection(|c| c.flag = PickFlag::Unflagged);
                        if self.auto_advance {
                            self.step(true, ctx);
                        }
                    }
                    Key::R if self.mode == WorkspaceMode::Develop => {
                        if self.canvas.tool == ActiveCanvasTool::Crop {
                            self.canvas.tool = ActiveCanvasTool::PanZoom;
                            self.commit();
                        } else {
                            self.develop_state.active_tab = DevelopTab::Edit;
                            self.canvas.tool = ActiveCanvasTool::Crop;
                            if self.develop_state.solo_mode {
                                self.develop_state.active_solo_section = "TRANSFORM";
                            }
                        }
                    }
                    Key::Q if self.mode == WorkspaceMode::Develop => {
                        if self.develop_state.active_tab == DevelopTab::Heal
                            && matches!(self.canvas.tool, ActiveCanvasTool::SpotHeal { .. })
                        {
                            self.canvas.tool = ActiveCanvasTool::PanZoom;
                        } else {
                            self.develop_state.active_tab = DevelopTab::Heal;
                            self.canvas.tool = ActiveCanvasTool::SpotHeal {
                                is_heal: self.develop_state.spot_is_heal,
                                radius: self.develop_state.spot_radius,
                                feather: self.develop_state.spot_feather,
                            };
                        }
                    }
                    Key::K if self.mode == WorkspaceMode::Develop => {
                        self.activate_mask_tool(MaskToolKind::Brush);
                    }
                    Key::M if self.mode == WorkspaceMode::Develop => {
                        self.activate_mask_tool(MaskToolKind::Linear);
                    }
                    Key::V if self.mode == WorkspaceMode::Develop => {
                        if self.selected.is_some() || self.decoded.is_some() {
                            self.recipe.bw.enabled ^= true;
                            self.commit();
                            self.gpu_dirty = true;
                        }
                    }
                    Key::Y if self.mode == WorkspaceMode::Develop => self.canvas.toggle_split(),
                    Key::Backslash if self.mode == WorkspaceMode::Develop => {
                        self.canvas.toggle_before_after();
                    }
                    Key::Z if self.mode == WorkspaceMode::Develop => self.canvas.toggle_fit(),
                    Key::Space if self.mode != WorkspaceMode::Slideshow => {
                        self.canvas.toggle_fit();
                    }
                    Key::J => self.overlays.show_clipping ^= true,
                    Key::A => self.overlays.visualize_spots ^= true,
                    Key::O => self.mask_overlay(),
                    Key::I => self.canvas.hud ^= true,
                    Key::B => {
                        let targets =
                            if matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Survey)
                                && !self.selected_paths.is_empty()
                            {
                                self.ordered_selected_paths()
                            } else {
                                self.selected.clone().into_iter().collect()
                            };
                        self.toggle_quick_collection_paths(&targets);
                    }
                    Key::Escape => {
                        if self.export.queue_popover_open() {
                            self.export.set_queue_popover_open(false);
                        } else if self.mode == WorkspaceMode::Library
                            && self.selected_paths.len() > 1
                        {
                            self.selected_paths.clear();
                            if let Some(sel) = &self.selected {
                                self.selected_paths.insert(sel.clone());
                            }
                        } else {
                            self.canvas.tool = ActiveCanvasTool::PanZoom;
                            self.commit();
                        }
                    }
                    _ => (),
                },
            }
        }
    }

    fn apply_language(&mut self, ctx: &Context) {
        crate::i18n::select(self.prefs.language.as_deref());
        crate::i18n::install_fonts(ctx, crate::i18n::current().code);
        crate::macos_menu::install_menu_bar(ctx.clone());
        self.save_preferences();
        ctx.request_repaint();
    }

    fn top_bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        #[cfg(target_os = "macos")]
        let (bar_height, bar_margin) = (
            38.0,
            egui::Margin {
                left: 78,
                right: 10,
                top: 4,
                bottom: 4,
            },
        );
        #[cfg(not(target_os = "macos"))]
        let (bar_height, bar_margin) = (34.0, egui::Margin::symmetric(10, 4));
        let strip = egui::Panel::top("top_bar")
            .exact_size(bar_height)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_TOPBAR)
                    .inner_margin(bar_margin),
            )
            .show(ui, |ui| {
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    if self.top_bar_icon.is_none()
                        && let Ok(icon) = image::load_from_memory(crate::APP_ICON_PNG)
                    {
                        let px = (22.0 * ui.ctx().pixels_per_point()).round().max(22.0) as u32;
                        let rgba = icon
                            .resize_exact(px, px, image::imageops::FilterType::Lanczos3)
                            .into_rgba8();
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [px as usize, px as usize],
                            &rgba,
                        );
                        self.top_bar_icon = Some(ui.ctx().load_texture(
                            "top_bar_app_icon",
                            image,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                    if let Some(icon) = &self.top_bar_icon {
                        ui.image((icon.id(), vec2(22.0, 22.0)));
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("RAWr")
                            .size(15.0)
                            .color(Color32::from_gray(224)),
                    );
                    ui.add_space(6.0);
                    if crate::i18n::picker(ui, &mut self.prefs.language) {
                        self.apply_language(&ctx);
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        ui.add_space(10.0);
                        let trigger = |ui: &mut Ui, label| {
                            studio_button(ui, label, 11.0, Color32::from_gray(156), Color32::WHITE)
                        };
                        egui::Popup::menu(&trigger(ui, tr("File")))
                            .show(|ui| self.file_menu(ui, &ctx));
                        egui::Popup::menu(&trigger(ui, tr("View"))).show(|ui| self.view_menu(ui));
                        egui::Popup::menu(&trigger(ui, tr("Proof"))).show(|ui| self.proof_menu(ui));
                        egui::Popup::menu(&trigger(ui, tr("More"))).show(|ui| self.more_menu(ui));
                        let running = self.export.is_running();
                        let can_export = running
                            || self.selected.is_some()
                            || self.decoded.is_some()
                            || !self.entries.is_empty();
                        if ui
                            .add_enabled_ui(can_export, |ui| trigger(ui, tr("Export")))
                            .inner
                            .on_hover_text("Ctrl/Cmd E")
                            .clicked()
                        {
                            self.open_export(false);
                        }
                        if self.export.has_background_activity_or_notice() {
                            ui.add_space(6.0);
                            self.export.render_top_bar_pill(ui);
                        }
                    }
                    #[cfg(target_os = "macos")]
                    if self.export.has_background_activity_or_notice() {
                        ui.add_space(10.0);
                        self.export.render_top_bar_pill(ui);
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let avail = ui.available_width();
                        let size = if avail < 640.0 {
                            11.0
                        } else if avail < 760.0 {
                            12.0
                        } else {
                            13.0
                        };
                        let modes = WorkspaceMode::PRIMARY
                            .into_iter()
                            .chain(WorkspaceMode::MODULES);
                        let needed = modes
                            .clone()
                            .map(|mode| {
                                ui.painter()
                                    .layout_no_wrap(
                                        tr(mode.label()).to_owned(),
                                        FontId::proportional(size),
                                        Color32::PLACEHOLDER,
                                    )
                                    .size()
                                    .x
                                    + 13.0
                            })
                            .sum::<f32>();
                        if needed > avail {
                            egui::ComboBox::from_id_salt("workspace_picker")
                                .width(avail.clamp(90.0, 180.0))
                                .selected_text(tr(self.mode.label()))
                                .show_ui(ui, |ui| {
                                    for mode in modes {
                                        if ui
                                            .selectable_label(mode == self.mode, tr(mode.label()))
                                            .clicked()
                                        {
                                            self.set_mode(mode, &ctx);
                                        }
                                    }
                                })
                                .response
                                .on_hover_text(tr("Workspaces"));
                        } else {
                            for (i, mode) in modes.rev().enumerate() {
                                let active = mode == self.mode;
                                let response = studio_button(
                                    ui,
                                    tr(mode.label()),
                                    size,
                                    Color32::from_gray(if active { 242 } else { 150 }),
                                    Color32::from_gray(if active { 242 } else { 216 }),
                                );
                                if response.clicked() {
                                    self.set_mode(mode, &ctx);
                                }
                                if let Some(key) = match mode {
                                    WorkspaceMode::Library => Some("G"),
                                    WorkspaceMode::Develop => Some("D"),
                                    WorkspaceMode::Compare => Some("C"),
                                    WorkspaceMode::Survey => Some("N"),
                                    _ => None,
                                } {
                                    response.on_hover_text(key);
                                }
                                if i + 1 < WorkspaceMode::ALL.len() {
                                    let (rule, _) = ui
                                        .allocate_exact_size(vec2(1.0, 13.0), egui::Sense::hover());
                                    ui.painter().rect_filled(rule, 0, Color32::from_gray(72));
                                }
                            }
                        }

                        #[cfg(target_os = "macos")]
                        {
                            let drag_size = ui.available_size();
                            if drag_size.x > 4.0 && drag_size.y > 4.0 {
                                let (_, drag_resp) = ui
                                    .allocate_exact_size(drag_size, egui::Sense::click_and_drag());
                                if drag_resp.drag_started_by(egui::PointerButton::Primary) {
                                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                                }
                                if drag_resp.double_clicked() {
                                    let is_max =
                                        ctx.input(|i| i.viewport().maximized).unwrap_or(false);
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(
                                        !is_max,
                                    ));
                                }
                            }
                        }
                    });
                });
            });
        let rect = strip.response.rect;
        ui.painter().hline(
            rect.x_range(),
            rect.bottom() - 0.5,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );
    }

    fn handle_mac_menu_command(&mut self, cmd: crate::macos_menu::MacMenuCommand, ctx: &Context) {
        use crate::macos_menu::MacMenuCommand;

        if self.quick_start.open {
            return;
        }
        if (ctx.egui_wants_keyboard_input() || self.any_modal_open())
            && matches!(
                cmd,
                MacMenuCommand::Import
                    | MacMenuCommand::OpenFolder
                    | MacMenuCommand::OpenRaw
                    | MacMenuCommand::TestRaw
                    | MacMenuCommand::Export
                    | MacMenuCommand::ExportWebGallery
                    | MacMenuCommand::ExportMultilayerPsd
                    | MacMenuCommand::HdrMerge
                    | MacMenuCommand::PanoramaStitch
                    | MacMenuCommand::FocusStackSelected
                    | MacMenuCommand::TetheredCapture
                    | MacMenuCommand::Undo
                    | MacMenuCommand::Redo
                    | MacMenuCommand::CopySettings
                    | MacMenuCommand::PasteSettings
                    | MacMenuCommand::ToggleFitZoom
                    | MacMenuCommand::CycleBeforeAfter
                    | MacMenuCommand::WorkspaceCompose
                    | MacMenuCommand::CreateProofCopy
            )
        {
            return;
        }

        match cmd {
            MacMenuCommand::Import => {
                self.import_dialog
                    .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
            }
            MacMenuCommand::OpenFolder => self.pick(true, ctx),
            MacMenuCommand::OpenRaw => self.pick(false, ctx),
            MacMenuCommand::TestRaw => self.test_raw(ctx),
            MacMenuCommand::Export => {
                let can_export = self.export.is_running()
                    || self.selected.is_some()
                    || self.decoded.is_some()
                    || !self.entries.is_empty();
                if can_export {
                    self.open_export(false);
                }
            }
            MacMenuCommand::ExportWebGallery => self.open_web_gallery_dialog(),
            MacMenuCommand::ExportMultilayerPsd => self.export_compose_multilayer_psd(ctx),
            MacMenuCommand::HdrMerge => {
                if self.pending_merge.is_none() {
                    self.start_hdr_merge(ctx);
                }
            }
            MacMenuCommand::PanoramaStitch => {
                if self.pending_merge.is_none() {
                    self.start_panorama_stitch(ctx);
                }
            }
            MacMenuCommand::FocusStackSelected => {
                self.focus_stack_dialog_open = true;
            }
            MacMenuCommand::TetheredCapture => {
                self.tether_setup_dialog
                    .open_with_dir(self.catalog.active_folder().map(Path::to_path_buf));
            }
            MacMenuCommand::Undo => {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.undo();
                } else {
                    self.undo_redo(false);
                }
            }
            MacMenuCommand::Redo => {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.redo();
                } else {
                    self.undo_redo(true);
                }
            }
            MacMenuCommand::CopySettings => {
                if self.selected.is_some() || self.decoded.is_some() {
                    self.copy_paste_dialog.open_copy(self.clipboard_mask);
                }
            }
            MacMenuCommand::PasteSettings => self.paste(),
            MacMenuCommand::ToggleClipping => {
                self.overlays.show_clipping = !self.overlays.show_clipping;
                self.gpu_dirty = true;
            }
            MacMenuCommand::ToggleFocusPeaking => {
                self.overlays.focus_peaking = !self.overlays.focus_peaking;
                self.gpu_dirty = true;
            }
            MacMenuCommand::ToggleVisualizeSpots => {
                self.overlays.visualize_spots = !self.overlays.visualize_spots;
                self.gpu_dirty = true;
            }
            MacMenuCommand::ToggleSelectedMask => {
                self.mask_overlay();
                self.gpu_dirty = true;
            }
            MacMenuCommand::TogglePhotoInfo => {
                self.canvas.hud = !self.canvas.hud;
            }
            MacMenuCommand::ToggleFitZoom => self.canvas.toggle_fit(),
            MacMenuCommand::CycleBeforeAfter => self.canvas.cycle_compare(),
            MacMenuCommand::ToggleTopBar => {
                self.show_top_bar = !self.show_top_bar;
                self.save_preferences();
            }
            MacMenuCommand::ToggleFilmstrip => {
                self.show_filmstrip = !self.show_filmstrip;
                self.save_preferences();
            }
            MacMenuCommand::ToggleLeftPanel => {
                self.show_left_panel = !self.show_left_panel;
                self.save_preferences();
            }
            MacMenuCommand::ToggleRightPanel => {
                self.show_right_panel = !self.show_right_panel;
                self.save_preferences();
            }
            MacMenuCommand::ToggleSecondaryDisplay => {
                self.secondary_window_open = !self.secondary_window_open;
            }
            MacMenuCommand::ToggleEdrWindow => self.toggle_edr_window(),
            MacMenuCommand::ToggleViewportProxyMode => {
                let next = match self.viewport_proxy_mode {
                    ViewportProxyMode::AutoProxy => ViewportProxyMode::AlwaysFullRes,
                    ViewportProxyMode::AlwaysFullRes => ViewportProxyMode::AutoProxy,
                };
                self.set_viewport_proxy_mode(next, Some(ctx));
            }
            MacMenuCommand::WorkspaceCompose => {
                self.set_mode(WorkspaceMode::Compose, ctx);
            }
            MacMenuCommand::SoftProofOff => self.set_soft_proof_space(None),
            MacMenuCommand::SoftProofSrgb => {
                self.set_soft_proof_space(Some(OutputColorSpace::Srgb));
            }
            MacMenuCommand::SoftProofDisplayP3 => {
                self.set_soft_proof_space(Some(OutputColorSpace::DisplayP3));
            }
            MacMenuCommand::SoftProofAdobeRgb => {
                self.set_soft_proof_space(Some(OutputColorSpace::AdobeRgb));
            }
            MacMenuCommand::SoftProofRec2020 => {
                self.set_soft_proof_space(Some(OutputColorSpace::Rec2020));
            }
            MacMenuCommand::SoftProofProPhoto => {
                self.set_soft_proof_space(Some(OutputColorSpace::ProPhotoRgb));
            }
            MacMenuCommand::SoftProofCustomIcc => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title(tr("Select Printer / Paper ICC Profile"))
                    .add_filter(tr("ICC Profile"), &["icc", "icm"])
                    .pick_file()
                {
                    self.set_soft_proof_custom_icc(&path);
                }
            }
            MacMenuCommand::ToggleGamutWarning => self.set_gamut_warning(!self.gamut_warning),
            MacMenuCommand::ToggleSimulatePaperInk => {
                self.soft_proof_simulate_paper_ink = !self.soft_proof_simulate_paper_ink;
                self.rebuild_active_soft_proof();
            }
            MacMenuCommand::CreateProofCopy => self.create_proof_copy(),
            MacMenuCommand::DisplayIccAuto => self.set_display_icc_auto(),
            MacMenuCommand::DisplayIccCustom => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title(tr("Select Monitor Display ICC Profile"))
                    .add_filter(tr("ICC Profile"), &["icc", "icm"])
                    .pick_file()
                {
                    self.set_display_icc_custom(&path);
                }
            }
            MacMenuCommand::DisplayIccStandard => self.clear_display_icc(),
            MacMenuCommand::ToggleShortcuts => {
                self.shortcuts_overlay.open = !self.shortcuts_overlay.open;
            }
            MacMenuCommand::ShowQuickStart => {
                if !self.any_modal_open() {
                    self.quick_start.show_guide();
                }
            }
        }
    }

    fn mac_menu_state(&self) -> crate::macos_menu::MacMenuState {
        let soft_proof_idx = match &self.soft_proof_target {
            SoftProofTarget::Off => 0,
            SoftProofTarget::Space(OutputColorSpace::Srgb) => 1,
            SoftProofTarget::Space(OutputColorSpace::DisplayP3) => 2,
            SoftProofTarget::Space(OutputColorSpace::AdobeRgb) => 3,
            SoftProofTarget::Space(OutputColorSpace::Rec2020) => 4,
            SoftProofTarget::Space(OutputColorSpace::ProPhotoRgb) => 5,
            SoftProofTarget::CustomIcc(_) => 6,
        };
        let display_icc_idx = match &self.display_icc {
            DisplayIccState::StandardSrgb => 0,
            DisplayIccState::AutoSystem(_) => 1,
            DisplayIccState::CustomIcc(_) => 2,
        };
        crate::macos_menu::MacMenuState {
            show_clipping: self.overlays.show_clipping,
            focus_peaking: self.overlays.focus_peaking,
            visualize_spots: self.overlays.visualize_spots,
            selected_mask_overlay: self.overlays.selected_mask_overlay.is_some(),
            photo_info_hud: self.canvas.hud,
            show_top_bar: self.show_top_bar,
            show_filmstrip: self.show_filmstrip,
            show_left_panel: self.show_left_panel,
            show_right_panel: self.show_right_panel,
            secondary_window_open: self.secondary_window_open,
            edr_window_open: self.edr_window.is_some(),
            viewport_auto_proxy: self.viewport_proxy_mode == ViewportProxyMode::AutoProxy,
            workspace_compose: self.mode == WorkspaceMode::Compose,
            gamut_warning: self.gamut_warning,
            simulate_paper_ink: self.soft_proof_simulate_paper_ink,
            soft_proof_idx,
            display_icc_idx,
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn file_menu(&mut self, ui: &mut Ui, ctx: &Context) {
        if ui.button(tr("Import...   Ctrl/Cmd Shift I")).clicked() {
            self.import_dialog
                .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
            ui.close();
        }
        if ui.button(tr("Open Folder...   Ctrl/Cmd Shift O")).clicked() {
            self.pick(true, ctx);
            ui.close();
        }
        if ui.button(tr("Open RAW...   Ctrl/Cmd O")).clicked() {
            self.pick(false, ctx);
            ui.close();
        }
        if ui
            .button(tr("Test RAW"))
            .on_hover_text(tr("Generate a 14-bit Bayer test image"))
            .clicked()
        {
            self.test_raw(ctx);
            ui.close();
        }
        ui.separator();
        let busy = self.pending_merge.is_some();
        if ui
            .add_enabled(!busy, egui::Button::new(tr("HDR Merge...")))
            .on_hover_text(tr(
                "Align and fuse 2+ exposure-bracketed photos into unbounded Linear Rec.2020 HDR",
            ))
            .clicked()
        {
            self.start_hdr_merge(ctx);
            ui.close();
        }
        if ui
            .add_enabled(!busy, egui::Button::new(tr("Panorama Stitch...")))
            .on_hover_text(tr(
                "Align, equalize, and feather-blend 2+ overlapping photos into a panorama",
            ))
            .clicked()
        {
            self.start_panorama_stitch(ctx);
            ui.close();
        }
        let fs_busy = self.focus_stack_rx.is_some();
        if ui
            .add_enabled(!fs_busy, egui::Button::new(tr("Focus Stack Selected...")))
            .on_hover_text(tr(
                "Align and Laplacian-fuse 2+ selected focus-bracketed photos into a Linear DNG",
            ))
            .clicked()
        {
            self.focus_stack_dialog_open = true;
            ui.close();
        }
        ui.separator();
        if ui
            .button(tr("Export Multi-Layer PSD..."))
            .on_hover_text(tr(
                "Export Compose layers, blend modes, and masks as a multi-layer PSD",
            ))
            .clicked()
        {
            self.export_compose_multilayer_psd(ctx);
            ui.close();
        }
        if busy || fs_busy {
            ui.label(tr("Merging..."));
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn more_menu(&mut self, ui: &mut Ui) {
        if matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
            let (can_undo, can_redo) = if self.mode == WorkspaceMode::Compose {
                (self.compose.can_undo(), self.compose.can_redo())
            } else {
                (self.history.can_undo(), self.history.can_redo())
            };
            if ui
                .add_enabled(can_undo, egui::Button::new(tr("Undo   Ctrl/Cmd Z")))
                .clicked()
            {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.undo();
                } else {
                    self.undo_redo(false);
                }
                ui.close();
            }
            if ui
                .add_enabled(can_redo, egui::Button::new(tr("Redo   Ctrl/Cmd Shift Z")))
                .clicked()
            {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.redo();
                } else {
                    self.undo_redo(true);
                }
                ui.close();
            }
            ui.separator();
        }
        let sec_label = if self.secondary_window_open {
            tr("Close Secondary Display   F11")
        } else {
            tr("Secondary Display   F11")
        };
        if ui
            .selectable_label(self.secondary_window_open, sec_label)
            .clicked()
        {
            self.secondary_window_open = !self.secondary_window_open;
            ui.close();
        }
        if ui.button(tr("Tethered Capture...")).clicked() {
            self.tether_setup_dialog
                .open_with_dir(self.catalog.active_folder().map(Path::to_path_buf));
            ui.close();
        }
        if ui.button(tr("Export Web Gallery...")).clicked() {
            self.open_web_gallery_dialog();
            ui.close();
        }
        if ui
            .add_enabled(!self.any_modal_open(), egui::Button::new(tr("Quick Start")))
            .clicked()
        {
            self.quick_start.show_guide();
            ui.close();
        }
        if ui.button(tr("Keyboard Shortcuts   ? / Ctrl+/")).clicked() {
            self.shortcuts_overlay.open = !self.shortcuts_overlay.open;
            ui.close();
        }
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .read()
                .callback_resources
                .get::<RawrGpuPipeline>()
        {
            ui.label(
                RichText::new(format!("GPU {:.1} ms", p.last_develop_ms()))
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            )
            .on_hover_text(p.adapter_label());
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn view_menu(&mut self, ui: &mut Ui) {
        if self.mode == WorkspaceMode::Develop {
            ui.checkbox(&mut self.overlays.show_clipping, tr("Clipping   J"));
            ui.checkbox(
                &mut self.overlays.focus_peaking,
                tr("Focus peaking   Shift P"),
            );
            ui.checkbox(
                &mut self.overlays.visualize_spots,
                tr("Visualize spots   A"),
            );
            let mut mask = self.overlays.selected_mask_overlay.is_some();
            if ui.checkbox(&mut mask, tr("Selected mask   O")).changed() {
                self.mask_overlay();
            }
            ui.checkbox(&mut self.canvas.hud, tr("Photo info   I"));
            ui.separator();
            if ui.button(tr("Fit / 100%   Space")).clicked() {
                self.canvas.toggle_fit();
                ui.close();
            }
            let view = match self.canvas.compare {
                CompareMode::After => tr("After"),
                CompareMode::Before => tr("Before"),
                CompareMode::Split => tr("Split"),
            };
            if ui
                .button(tr_format!("Before / after ({0})   \\", view))
                .clicked()
            {
                self.canvas.cycle_compare();
                ui.close();
            }
            ui.separator();
        }
        ui.label(
            RichText::new(tr("PANELS"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        if ui
            .checkbox(&mut self.show_top_bar, tr("Top Bar   F5"))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.show_filmstrip, tr("Filmstrip   F6"))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.show_left_panel, tr("Left Panel   F7"))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.show_right_panel, tr("Right Panel   F8"))
            .changed()
        {
            self.save_preferences();
        }
        ui.separator();
        let edr_open = self.edr_window.is_some();
        if ui
            .selectable_label(edr_open, tr("10-bit XDR / HDR Window"))
            .on_hover_text(tr_format!(
                "Toggle native 16-bit float XDR/EDR preview window ({0}, max {1}x)",
                self.edr_info.display_label,
                format_args!("{:.1}", self.edr_info.potential_headroom)
            ))
            .clicked()
        {
            self.toggle_edr_window();
            ui.close();
        }
        ui.separator();
        let mut auto_proxy = self.viewport_proxy_mode == ViewportProxyMode::AutoProxy;
        if ui
            .checkbox(&mut auto_proxy, tr("Fast Viewport Proxy (Auto 1:1 Full-Res)"))
            .on_hover_text(
                tr("Uses <=2560px GPU proxy at Fit-to-Screen (~80% less VRAM); automatically promotes to full native resolution at 1:1 zoom and Export"),
            )
            .changed()
        {
            let next = if auto_proxy {
                ViewportProxyMode::AutoProxy
            } else {
                ViewportProxyMode::AlwaysFullRes
            };
            let ctx = ui.ctx().clone();
            self.set_viewport_proxy_mode(next, Some(&ctx));
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn proof_menu(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(tr("SOFT PROOF TARGET   (S)"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        if ui
            .selectable_label(self.soft_proof_target == SoftProofTarget::Off, tr("Off"))
            .clicked()
        {
            self.set_soft_proof_space(None);
            ui.close();
        }
        for (space, label) in [
            (OutputColorSpace::Srgb, "sRGB"),
            (OutputColorSpace::DisplayP3, "Display P3"),
            (OutputColorSpace::AdobeRgb, "Adobe RGB"),
            (OutputColorSpace::Rec2020, "Rec.2020"),
            (OutputColorSpace::ProPhotoRgb, "ProPhoto RGB"),
        ] {
            if ui
                .selectable_label(
                    self.soft_proof_target == SoftProofTarget::Space(space),
                    label,
                )
                .clicked()
            {
                self.set_soft_proof_space(Some(space));
                ui.close();
            }
        }
        let custom_proof_label = match &self.soft_proof_target {
            SoftProofTarget::CustomIcc(name) => {
                tr_format!("Custom Printer .icc ({0})...", name)
            }
            _ => tr("Custom Printer .icc...").to_owned(),
        };
        if ui
            .selectable_label(
                matches!(self.soft_proof_target, SoftProofTarget::CustomIcc(_)),
                custom_proof_label,
            )
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Select Printer / Paper ICC Profile"))
                .add_filter(tr("ICC Profile"), &["icc", "icm"])
                .pick_file()
            {
                self.set_soft_proof_custom_icc(&path);
            }
            ui.close();
        }
        ui.separator();
        let mut gamut = self.gamut_warning;
        if ui
            .checkbox(&mut gamut, tr("Gamut Warning   Shift S"))
            .changed()
        {
            self.set_gamut_warning(gamut);
        }
        if ui
            .checkbox(
                &mut self.soft_proof_simulate_paper_ink,
                tr("Simulate Paper & Ink"),
            )
            .on_hover_text(tr(
                "Simulate matte paper white point and ink black point compression",
            ))
            .changed()
        {
            self.rebuild_active_soft_proof();
        }
        if self.soft_proof_target.is_active()
            && (self.selected.is_some() || self.decoded.is_some())
            && ui
                .button(tr("Create Proof Copy"))
                .on_hover_text(tr("Create a virtual copy for proof-specific adjustments"))
                .clicked()
        {
            self.create_proof_copy();
            ui.close();
        }
        ui.separator();
        ui.label(
            RichText::new(tr("MONITOR DISPLAY ICC"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        let auto_label = match &self.display_icc {
            DisplayIccState::AutoSystem(name) => {
                tr_format!("Auto System Profile ({0})", name)
            }
            _ => tr("Auto System Profile").to_owned(),
        };
        if ui
            .selectable_label(
                matches!(self.display_icc, DisplayIccState::AutoSystem(_)),
                auto_label,
            )
            .clicked()
        {
            self.set_display_icc_auto();
            ui.close();
        }
        let custom_mon_label = match &self.display_icc {
            DisplayIccState::CustomIcc(name) => {
                tr_format!("Load Monitor .icc ({0})...", name)
            }
            _ => tr("Load Monitor .icc...").to_owned(),
        };
        if ui
            .selectable_label(
                matches!(self.display_icc, DisplayIccState::CustomIcc(_)),
                custom_mon_label,
            )
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Select Monitor Display ICC Profile"))
                .add_filter(tr("ICC Profile"), &["icc", "icm"])
                .pick_file()
            {
                self.set_display_icc_custom(&path);
            }
            ui.close();
        }
        if ui
            .selectable_label(
                self.display_icc == DisplayIccState::StandardSrgb,
                tr("Standard sRGB (Off)"),
            )
            .clicked()
        {
            self.clear_display_icc();
            ui.close();
        }
        ui.separator();
        let edr_open = self.edr_window.is_some();
        if ui
            .selectable_label(edr_open, tr("10-bit XDR / HDR Window"))
            .on_hover_text(tr_format!(
                "Toggle native 16-bit float XDR/EDR preview window ({0})",
                self.edr_info.display_label
            ))
            .clicked()
        {
            self.toggle_edr_window();
            ui.close();
        }
    }

    fn develop(&mut self, ui: &mut Ui) {
        let previous_hover = self.develop_state.hover_preview_preset.take();
        if self.show_right_panel {
            self.inspector(ui);
        }
        if self.show_left_panel {
            self.develop_left(ui);
        }
        self.render_side_panel_toggles(ui);
        self.gpu_dirty |= previous_hover != self.develop_state.hover_preview_preset;
        let panel = egui::CentralPanel::default().frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        );
        panel.show(ui, |ui| {
            let canvas_rect = ui.available_rect_before_wrap();
            self.last_viewport_rect = Some(canvas_rect);
            let ctx = ui.ctx().clone();

            let active_video = self.selected.as_ref().and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p && e.is_video)
                    .or_else(|| self.all.iter().find(|e| &e.path == p && e.is_video))
                    .cloned()
            });
            if let Some(video_entry) = active_video {
                self.speed_edit.reset_active();
                self.canvas.suppress_scroll_zoom = false;

                if self.video_player.loaded_path.as_deref() != Some(video_entry.path.as_path()) {
                    let keep_grade = self.video_player.apply_develop_grade_on_export;
                    let init_time = self
                        .sidecar
                        .curation
                        .video_trim_in_sec
                        .unwrap_or(0.0)
                        .max(0.0);
                    self.video_player = VideoPlayerState {
                        loaded_path: Some(video_entry.path.clone()),
                        current_time_sec: init_time,
                        apply_develop_grade_on_export: keep_grade,
                        ..Default::default()
                    };
                    self.video_probe_rx = None;
                    self.video_frame_rx = None;
                    self.pending_video_seek = None;
                    self.video_decode_in_flight = false;
                    let probe_path = video_entry.path.clone();
                    let (ptx, prx) = mpsc::channel();
                    self.video_probe_rx = Some((probe_path.clone(), prx));
                    let ctx_probe = ctx.clone();
                    std::thread::spawn(move || {
                        let res =
                            rawr_platform::probe_video(&probe_path).map_err(|e| e.to_string());
                        let _ = ptx.send(res);
                        ctx_probe.request_repaint();
                    });
                    self.request_video_frame(video_entry.path.clone(), init_time, &ctx);
                }

                if self.video_player.playing {
                    let now = ctx.input(|i| i.time);
                    let dt = now - self.video_player.last_step_time_sec;
                    if dt >= 0.1 && self.video_frame_rx.is_none() {
                        let start_sec = self
                            .sidecar
                            .curation
                            .video_trim_in_sec
                            .unwrap_or(0.0)
                            .max(0.0);
                        let end_sec = self
                            .sidecar
                            .curation
                            .video_trim_out_sec
                            .or_else(|| {
                                self.video_player
                                    .probe
                                    .as_ref()
                                    .map(|p| p.duration_sec as f32)
                                    .filter(|d| d.is_finite() && *d > 0.0)
                            })
                            .unwrap_or(60.0)
                            .max(start_sec + 0.1);
                        let step = if self.video_player.last_step_time_sec > 0.0 {
                            (dt as f32).clamp(0.05, 0.25)
                        } else {
                            0.1
                        };
                        let mut next_t = self.video_player.current_time_sec + step;
                        if next_t > end_sec {
                            next_t = start_sec;
                        }
                        self.video_player.current_time_sec = next_t;
                        self.video_player.last_step_time_sec = now;
                        self.request_video_frame(video_entry.path.clone(), next_t, &ctx);
                    }
                    ctx.request_repaint_after(Duration::from_millis(100));
                }

                let mut mod_action = ModulesAction::default();
                ui.vertical_centered(|ui| {
                    ui.add_space(((canvas_rect.height() - 480.0) * 0.5).max(16.0));
                    mod_action = modules_view::render_video_panel(
                        ui,
                        &video_entry,
                        self.sidecar.curation.video_trim_in_sec,
                        self.sidecar.curation.video_trim_out_sec,
                        &mut self.video_player,
                    );
                });
                self.handle_modules_action(mod_action, &ctx);
                return;
            }

            if self.tether_state.active
                && self.tether_state.live_view_active
                && let Some(tex) = self.tether_live_view_texture.clone()
            {
                self.speed_edit.reset_active();
                self.canvas.suppress_scroll_zoom = false;
                let tex_size = tex.resolution_vec2();
                let pad = 16.0;
                let avail = (canvas_rect.size() - vec2(pad * 2.0, pad * 2.0)).max(vec2(64.0, 64.0));
                let scale = (avail.x / tex_size.x.max(1.0)).min(avail.y / tex_size.y.max(1.0));
                let draw_size = tex_size * scale;
                let img_rect = Rect::from_center_size(canvas_rect.center(), draw_size);
                let painter = ui.painter_at(canvas_rect);
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    img_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Outside,
                );
                let mut stop_clicked = false;
                egui::Area::new(egui::Id::unique("rawr_live_view_evf_badge"))
                    .fixed_pos(canvas_rect.left_top() + vec2(12.0, 12.0))
                    .order(egui::Order::Foreground)
                    .show(&ctx, |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(16, 18, 22, 215))
                            .corner_radius(CornerRadius::same(6))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(34, 197, 94)))
                            .inner_margin(egui::Margin::symmetric(10, 5))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 8.0;
                                    ui.label(
                                        RichText::new(tr("LIVE VIEW (EVF)"))
                                            .size(11.0)
                                            .strong()
                                            .color(Color32::from_rgb(134, 239, 172)),
                                    );
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr("Stop"))
                                                    .size(10.5)
                                                    .strong()
                                                    .color(Color32::WHITE),
                                            )
                                            .fill(Color32::from_rgb(185, 28, 28))
                                            .small(),
                                        )
                                        .clicked()
                                    {
                                        stop_clicked = true;
                                    }
                                });
                            });
                    });
                if stop_clicked {
                    self.stop_tether_live_view();
                }
                return;
            }

            let Some(img) = self.decoded.clone() else {
                self.speed_edit.reset_active();
                self.canvas.suppress_scroll_zoom = false;
                self.empty_canvas(ui);
                return;
            };

            let live_rect = if self.develop_state.reference_view_active
                && canvas_rect.width() >= 320.0
            {
                let split_x = canvas_rect.left() + (canvas_rect.width() * 0.40).round();
                let ref_rect =
                    Rect::from_min_max(canvas_rect.min, pos2(split_x - 1.0, canvas_rect.bottom()));
                let right_rect =
                    Rect::from_min_max(pos2(split_x + 1.0, canvas_rect.top()), canvas_rect.max);

                ui.painter().line_segment(
                    [
                        pos2(split_x, canvas_rect.top()),
                        pos2(split_x, canvas_rect.bottom()),
                    ],
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                );
                self.render_reference_pane(ui, ref_rect, &ctx);
                right_rect
            } else {
                canvas_rect
            };

            let canvas_hovered =
                ui.input(|i| i.pointer.hover_pos().is_some_and(|p| live_rect.contains(p)));
            self.handle_speed_edit(&ctx, canvas_hovered);

            let dimensions = self
                .render_state
                .as_ref()
                .and_then(|rs| {
                    rs.renderer
                        .read()
                        .callback_resources
                        .get::<RawrGpuPipeline>()
                        .and_then(RawrGpuPipeline::image_dimensions)
                })
                .unwrap_or((img.width, img.height));
            // Auto-scan people once when opening the Masks tab on a loaded photo,
            // and highlight hovered or selected person on the canvas.
            if self.mode == WorkspaceMode::Develop
                && self.develop_state.active_tab == DevelopTab::Masks
                && !self.develop_state.people_scanned_for_photo
                && self.pending_people_scan.is_none()
            {
                self.start_scan_portrait_people_inner(true, &ctx);
            }
            self.canvas.highlight_person_box = if self.mode == WorkspaceMode::Develop
                && self.develop_state.active_tab == DevelopTab::Masks
            {
                self.develop_state
                    .hovered_person
                    .or(self.develop_state.selected_person)
                    .and_then(|idx| {
                        self.develop_state
                            .detected_people
                            .iter()
                            .find(|p| p.index == idx)
                            .map(|p| (p.face_box_uv, tr_format!("Person {0}", p.index + 1)))
                    })
            } else {
                None
            };
            let edit = ui
                .scope_builder(egui::UiBuilder::new().max_rect(live_rect), |ui| {
                    self.canvas.show(
                        ui,
                        dimensions,
                        &img.metadata,
                        &mut self.recipe,
                        self.develop_state.active_submask,
                    )
                })
                .inner;
            if let Some(action) = self.canvas.take_action() {
                self.handle_canvas_action(action, &ctx);
            }
            if self.viewport_proxy_mode == ViewportProxyMode::AutoProxy
                && self.canvas.zoom() >= 0.95
            {
                self.promote_active_proxy_to_full_res(Some(&ctx));
            }
            self.gpu_dirty |= edit.changed && self.canvas.tool != ActiveCanvasTool::Crop;
            if edit.committed {
                self.commit();
            }

            let painter = ui.painter_at(live_rect);
            if let Some(proof_text) = self.proof_badge_text() {
                let border = if self.gamut_warning {
                    Color32::from_rgb(13, 224, 245)
                } else {
                    theme::ACCENT_INDIGO
                };
                canvas::paint_pill_badge(
                    &painter,
                    live_rect.right_bottom() + vec2(-12., -12.),
                    Align2::RIGHT_BOTTOM,
                    &proof_text,
                    border,
                );
            }
            if let Some(until) = self.speed_edit.toast_until {
                if Instant::now() < until {
                    if let Some(toast) = &self.speed_edit.toast_text {
                        canvas::paint_pill_badge(
                            &painter,
                            live_rect.center_bottom() + vec2(0., -18.),
                            Align2::CENTER_BOTTOM,
                            toast,
                            theme::ACCENT_INDIGO,
                        );
                    }
                    ctx.request_repaint_after(Duration::from_millis(120));
                } else {
                    self.speed_edit.toast_text = None;
                    self.speed_edit.toast_until = None;
                }
            }
            if let Some(job_label) = self
                .pending_merge
                .as_ref()
                .map(|j| j.label.as_str())
                .or_else(|| self.pending_ai.as_ref().map(|j| j.label.as_str()))
            {
                let top_offset = if self.canvas.tool != ActiveCanvasTool::PanZoom {
                    54.
                } else if self.canvas.hud {
                    80.
                } else {
                    14.
                };
                canvas::paint_pill_badge(
                    &painter,
                    live_rect.center_top() + vec2(0., top_offset),
                    Align2::CENTER_TOP,
                    job_label,
                    theme::ACCENT_INDIGO,
                );
            }
        });
    }

    fn render_reference_pane(&mut self, ui: &mut Ui, ref_rect: Rect, ctx: &Context) {
        let header_h = 34.0;
        let header_rect = Rect::from_min_max(
            ref_rect.min,
            pos2(
                ref_rect.right(),
                (ref_rect.top() + header_h).min(ref_rect.bottom()),
            ),
        );
        let stage_rect =
            Rect::from_min_max(pos2(ref_rect.left(), header_rect.bottom()), ref_rect.max);

        let painter = ui.painter_at(ref_rect);
        painter.rect_filled(header_rect, CornerRadius::ZERO, theme::BG_PANEL);
        painter.line_segment(
            [
                pos2(header_rect.left(), header_rect.bottom()),
                pos2(header_rect.right(), header_rect.bottom()),
            ],
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );

        let ref_name = self
            .reference_photo
            .as_deref()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| tr("No reference selected").to_owned());

        let mut close_clicked = false;
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(header_rect.shrink2(vec2(8.0, 4.0)))
                .layout(Layout::left_to_right(Align::Center)),
            |ui| {
                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr("REFERENCE"))
                                .size(9.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });
                ui.add_space(4.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button(tr("Close")).clicked() {
                        close_clicked = true;
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(&ref_name).size(11.0).color(theme::TEXT_MUTED),
                        )
                        .truncate(),
                    )
                    .on_hover_text(&ref_name);
                });
            },
        );
        if close_clicked {
            self.develop_state.reference_view_active = false;
        }

        let stage_painter = ui.painter_at(stage_rect);
        stage_painter.rect_filled(stage_rect, CornerRadius::ZERO, theme::BG_CANVAS);
        if let Some(ref_path) = self.reference_photo.clone() {
            if let Some(tex) =
                self.thumbs
                    .get_or_request(&ref_path, self.catalog.thumbnail_cache(), ctx)
            {
                let fitted = fit_rect_aspect(stage_rect.shrink(12.0), tex.resolution_vec2());
                stage_painter.image(
                    tex.id(),
                    fitted,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                stage_painter.rect_stroke(
                    fitted,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Outside,
                );
            } else {
                stage_painter.text(
                    stage_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("Loading reference preview..."),
                    FontId::proportional(11.5),
                    theme::TEXT_MUTED,
                );
            }
        } else {
            stage_painter.text(
                stage_rect.center(),
                Align2::CENTER_CENTER,
                tr("Right-click a photo in Library -> Set as Reference Photo"),
                FontId::proportional(11.5),
                theme::TEXT_MUTED,
            );
        }
    }

    fn empty_canvas(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.5 - 72.).max(0.));
            if let Some(merge) = &self.pending_merge {
                ui.spinner();
                ui.label(&merge.label);
                return;
            }
            if self.pending.is_some() {
                ui.spinner();
                ui.label(tr("Developing photo..."));
                return;
            }
            ui.label(
                RichText::new(tr("Drop a photo or folder here"))
                    .size(23.)
                    .strong(),
            );
            ui.add_space(4.);
            let hint = tr("Open a folder to cull a shoot, or a single photo to start editing.");
            ui.label(RichText::new(hint).color(theme::TEXT_MUTED));
            ui.add_space(16.);
            if ui
                .add_sized([164., 32.], egui::Button::new(tr("Open RAW")))
                .clicked()
            {
                self.pick(false, &ctx);
            }
            if ui.button(tr("Browse a folder")).clicked() {
                self.pick(true, &ctx);
            }
        });
    }

    fn paint_lights_out_overlay(&self, ctx: &Context) {
        if self.lights_out == 0 || self.mode == WorkspaceMode::Library {
            return;
        }
        let Some(vp) = self.last_viewport_rect else {
            return;
        };
        let screen = ctx.content_rect();
        let alpha = if self.lights_out == 1 { 165 } else { 245 };
        let mask_color = Color32::from_black_alpha(alpha);
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("rawr_lights_out_mask"),
        ));

        let bands = [
            Rect::from_min_max(screen.min, pos2(screen.right(), vp.top())),
            Rect::from_min_max(pos2(screen.left(), vp.bottom()), screen.max),
            Rect::from_min_max(pos2(screen.left(), vp.top()), pos2(vp.left(), vp.bottom())),
            Rect::from_min_max(
                pos2(vp.right(), vp.top()),
                pos2(screen.right(), vp.bottom()),
            ),
        ];
        for r in bands {
            if r.width() > 0.5 && r.height() > 0.5 {
                painter.rect_filled(r, 0.0, mask_color);
            }
        }
        canvas::paint_pill_badge(
            &painter,
            screen.right_bottom() + vec2(-12., -12.),
            Align2::RIGHT_BOTTOM,
            if self.lights_out == 1 {
                tr("Lights Dim (L)")
            } else {
                tr("Lights Out (L)")
            },
            Color32::from_white_alpha(40),
        );
    }

    fn render_panel_edge_toggles(&mut self, ui: &mut Ui) {
        if self.any_modal_open() || self.lights_out != 0 {
            return;
        }
        let mut changed = panel_rail(
            ui,
            egui::Panel::top("rawr_edge_toggle_top"),
            Vec2::UP,
            &mut self.show_top_bar,
            tr("Top Bar (F5)"),
        );
        if !matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Slideshow) {
            changed |= panel_rail(
                ui,
                egui::Panel::bottom("rawr_edge_toggle_bottom"),
                Vec2::DOWN,
                &mut self.show_filmstrip,
                tr("Filmstrip (F6)"),
            );
        }
        if changed {
            self.save_preferences();
        }
    }

    fn render_side_panel_toggles(&mut self, ui: &mut Ui) {
        if self.any_modal_open() || self.lights_out != 0 {
            return;
        }
        let mut changed = panel_rail(
            ui,
            egui::Panel::left("rawr_edge_toggle_left"),
            Vec2::LEFT,
            &mut self.show_left_panel,
            tr("Left Panel (F7)"),
        );
        if self.mode == WorkspaceMode::Develop || self.show_metadata_panel {
            changed |= panel_rail(
                ui,
                egui::Panel::right("rawr_edge_toggle_right"),
                Vec2::RIGHT,
                &mut self.show_right_panel,
                tr("Right Panel (F8)"),
            );
        }
        if changed {
            self.save_preferences();
        }
    }

    fn model_transfer(&self) -> Option<quick_start::Transfer> {
        let (mut label, fraction, flag) = if let Some(download) = &self.pending_download {
            let progress = self.develop_state.active_download?;
            let mb = progress.bytes_downloaded as f64 / 1_048_576.0;
            let name = download.target.display_name();
            let total = progress.total_bytes.filter(|&n| n > 0);
            let label = if let Some(gf) = &self.gen_fill_download_progress {
                if let Some(bytes) = total {
                    format!(
                        "{name} ({}/{})  {mb:.1} / {:.1} MB",
                        gf.file_index,
                        gf.file_count,
                        bytes as f64 / 1_048_576.0
                    )
                } else {
                    format!("{name} ({}/{})  {mb:.1} MB", gf.file_index, gf.file_count)
                }
            } else if let Some(bytes) = total {
                format!("{name}  {mb:.1} / {:.1} MB", bytes as f64 / 1_048_576.0)
            } else {
                format!("{name}  {mb:.1} MB")
            };
            let fraction = total.map(|bytes| progress.bytes_downloaded as f32 / bytes as f32);
            (label, fraction, &download.cancel_flag)
        } else {
            let download = self.pending_face_download.as_ref()?;
            (
                self.people_state.face_download_status.clone()?,
                None,
                &download.cancel_flag,
            )
        };
        let queued = self.pending_download_queue.len();
        if queued > 0 {
            label.push_str("  /  ");
            label.push_str(&tr_format!("{0} queued", queued));
        }
        Some(quick_start::Transfer {
            label,
            fraction,
            cancelling: flag.load(Ordering::Acquire),
        })
    }

    fn quick_start_action(&mut self, action: QuickStartAction, ctx: &Context) {
        use QuickStartAction::*;
        // A cancelled picker keeps the guide open. A successful pick closes it in open().
        if matches!(action, Import | Sample | Workspace(_) | Export | Shortcuts) {
            self.quick_start.open = false;
        }
        match action {
            OpenFolder => self.pick(true, ctx),
            OpenPhoto => self.pick(false, ctx),
            Import => self
                .import_dialog
                .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf)),
            Sample => self.test_raw(ctx),
            Workspace(mode) => self.set_mode(mode, ctx),
            Export => self.open_export(false),
            Shortcuts => self.shortcuts_overlay.open = true,
            Download(targets) => self.start_model_downloads(targets, ctx),
            CancelDownloads => self.cancel_model_downloads(),
        }
    }

    fn frame(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.last_viewport_rect = None;
        self.poll(&ctx);
        let previous = self.overlays;
        let cropping = self.canvas.tool == ActiveCanvasTool::Crop;
        self.shortcuts(&ctx);
        if self.show_top_bar {
            self.top_bar(ui);
        }
        let transfer = self.model_transfer();
        if let Some(transfer) = &transfer
            && !self.any_modal_open()
        {
            egui::Panel::bottom("model_transfer").show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.button(tr("AI Models...")).clicked() {
                        self.quick_start.show_models();
                    }
                    if transfer.show(ui) {
                        self.cancel_model_downloads();
                    }
                });
            });
        }
        let mut mod_action = ModulesAction::default();
        if self.tether_state.active {
            mod_action.merge(modules_view::render_tether_bar(ui, &mut self.tether_state));
        }
        if let Some(error) = &self.error {
            let close = egui::Panel::bottom("error")
                .show(ui, |ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let close = ui.button(tr("Dismiss")).clicked();
                        ui.add(
                            egui::Label::new(RichText::new(error).color(Color32::LIGHT_RED))
                                .truncate(),
                        )
                        .on_hover_text(error);
                        close
                    })
                    .inner
                })
                .inner;
            if close {
                if self.error == self.model_download_error {
                    self.model_download_error = None;
                }
                self.error = None;
            }
        }
        if let Some(status) = &self.status_banner {
            let close = egui::Panel::bottom("status_banner")
                .show(ui, |ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let close = ui.button(tr("Dismiss")).clicked();
                        ui.add(
                            egui::Label::new(
                                RichText::new(status).color(Color32::from_rgb(134, 239, 172)),
                            )
                            .truncate(),
                        )
                        .on_hover_text(status);
                        close
                    })
                    .inner
                })
                .inner;
            if close {
                self.status_banner = None;
            }
        }
        if self.show_filmstrip
            && !matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Slideshow)
            && (!self.entries.is_empty() || self.filter != CatalogFilter::default())
        {
            let scope_label = self.filmstrip_scope_label();
            let action = library_view::render_filmstrip_bar_with_filter(
                ui,
                &self.entries,
                self.selected.as_deref(),
                &mut self.thumbs,
                self.catalog.thumbnail_cache(),
                &scope_label,
                self.auto_advance,
                &mut self.filter,
                &self.selected_paths,
            );
            self.library_action(action, &ctx);
        }
        self.render_panel_edge_toggles(ui);
        match self.mode {
            WorkspaceMode::Develop => self.develop(ui),
            WorkspaceMode::Compose => self.compose_workspace(ui),
            WorkspaceMode::Library => {
                let a = self.library(ui);
                self.library_action(a, &ctx);
            }
            WorkspaceMode::Compare => {
                let a = self.compare(ui);
                self.library_action(a, &ctx);
            }
            WorkspaceMode::Survey => {
                let a = self.survey(ui);
                self.library_action(a, &ctx);
            }
            WorkspaceMode::People => {
                mod_action.merge(modules_view::render_people_view(
                    ui,
                    &mut self.people_state,
                    &self.people,
                    &self.entries,
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Map => {
                mod_action.merge(modules_view::render_map_view(
                    ui,
                    &mut self.map_state,
                    &self.entries,
                    self.selected.as_deref(),
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Print => {
                mod_action.merge(modules_view::render_print_view(
                    ui,
                    &mut self.print_state,
                    &self.entries,
                    self.selected.as_deref(),
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Book => {
                self.book_state
                    .populate_from_entries_if_empty(&self.entries);
                mod_action.merge(modules_view::render_book_view(
                    ui,
                    &mut self.book_state,
                    &self.entries,
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Slideshow => {
                self.slideshow_state.modal_open = self.any_modal_open();
                mod_action.merge(modules_view::render_slideshow_view(
                    ui,
                    &mut self.slideshow_state,
                    &self.entries,
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
        }
        self.handle_modules_action(mod_action, &ctx);
        self.gpu_dirty |=
            previous != self.overlays || cropping != (self.canvas.tool == ActiveCanvasTool::Crop);
        if self.gpu_dirty && matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
            self.render_image(false);
        }
        self.update_edr_window();
        self.export_dialog(&ctx);
        if self.web_gallery_dialog.open {
            let photo_count = self.web_gallery_target_count();
            let wg_action = web_gallery_dialog::render_web_gallery_dialog(
                &ctx,
                &mut self.web_gallery_dialog,
                photo_count,
            );
            if wg_action.choose_output_dir
                && let Some(dir) = rfd::FileDialog::new()
                    .set_title(tr("Choose Web Gallery Output Folder"))
                    .pick_folder()
            {
                self.web_gallery_dialog.output_dir = Some(dir);
                self.web_gallery_dialog.last_error = None;
            }
            if wg_action.start_export {
                self.start_web_gallery_export(&ctx);
            }
        }
        self.import_dialog.show(
            &ctx,
            &self.develop_state.presets,
            &self.albums,
            &mut self.thumbs,
            self.catalog.thumbnail_cache(),
        );
        if let Some(action) = self.copy_paste_dialog.show(&ctx) {
            self.handle_copy_paste_action(action);
        }
        if self.batch_rename_dialog.open {
            let targets = self.batch_rename_targets();
            if let Some(previews) = self.batch_rename_dialog.show(&ctx, &targets) {
                self.execute_batch_rename_previews(&previews);
            }
        }
        if let Some(action) = self.smart_collection_dialog.show(&ctx) {
            match action {
                SmartCollectionDialogAction::Create { name, rule } => {
                    match self.catalog.create_smart_collection(&name, &rule) {
                        Ok(_) => {
                            self.refresh();
                            self.status_banner =
                                Some(tr_format!("Created smart album \"{0}\".", name));
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                SmartCollectionDialogAction::Update { id, name, rule } => {
                    match self.catalog.update_smart_collection(id, &name, &rule) {
                        Ok(()) => {
                            self.refresh();
                            self.status_banner =
                                Some(tr_format!("Updated smart album \"{0}\".", name));
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
            }
        }
        if let Some(max_gap_secs) = self.auto_stack_dialog.show(&ctx, self.all.len()) {
            match self
                .catalog
                .auto_stack_by_capture_time(&self.all, max_gap_secs)
            {
                Ok(stacks) => {
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Auto-stacked into {0} stack(s) (<= {1}s gap).",
                        stacks,
                        max_gap_secs
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Auto-stack failed: {0}", e)),
            }
        }
        if let Some(cull_action) = self.ai_cull_dialog.show(&ctx) {
            match cull_action {
                AiCullDialogAction::RejectBlurry(mut paths) => {
                    let count = paths.len();
                    if count > BULK_EDIT_ASYNC_THRESHOLD {
                        if self.pending_bulk_edit.is_some() {
                            self.status_banner =
                                Some(tr("Bulk photo update already in progress...").to_owned());
                        } else {
                            let mut active_saved = 0usize;
                            let mut active_error = None;
                            if let Some(sel) = self.selected.clone()
                                && paths.iter().any(|p| p == &sel)
                            {
                                self.sidecar.curation.flag = PickFlag::Rejected;
                                match self.catalog.persist_sidecar(&sel, &self.sidecar) {
                                    Ok(()) => {
                                        self.sync_active_entry_in_place(&sel);
                                        active_saved = 1;
                                    }
                                    Err(e) => {
                                        active_error = Some(tr_format!(
                                            "Could not save rejection for {0} - {1}",
                                            sel.display(),
                                            e
                                        ));
                                    }
                                }
                                paths.retain(|p| p != &sel);
                            }
                            self.spawn_bulk_edit(count, move |svc| {
                                let mut rejected = active_saved;
                                let mut first_error = active_error;
                                let mut modified_paths = Vec::with_capacity(paths.len());
                                for path in paths {
                                    match svc.update_curation_quick(&path, |c| {
                                        c.flag = PickFlag::Rejected;
                                    }) {
                                        Ok(_) => {
                                            rejected += 1;
                                            modified_paths.push(path);
                                        }
                                        Err(e) => {
                                            if first_error.is_none() {
                                                first_error = Some(tr_format!(
                                                    "Could not save rejection for {0} - {1}",
                                                    path.display(),
                                                    e
                                                ));
                                            }
                                        }
                                    }
                                }
                                BulkEditOutcome {
                                    summary: tr_format!(
                                        "Flagged {0} blurry photo(s) as Rejected.",
                                        rejected
                                    ),
                                    first_error,
                                    modified_paths,
                                }
                            });
                        }
                    } else {
                        for path in &paths {
                            if self.selected.as_deref() == Some(path.as_path()) {
                                self.sidecar.curation.flag = PickFlag::Rejected;
                                if let Err(e) = self.catalog.persist_sidecar(path, &self.sidecar) {
                                    self.error = Some(tr_format!(
                                        "Could not save rejection for {0} - {1}",
                                        path.display(),
                                        e
                                    ));
                                }
                            } else if let Err(e) = self
                                .catalog
                                .update_curation_quick(path, |c| c.flag = PickFlag::Rejected)
                            {
                                self.error = Some(e.to_string());
                            }
                        }
                        self.refresh();
                        self.status_banner = Some(tr_format!(
                            "Flagged {0} blurry photo(s) as Rejected.",
                            count
                        ));
                    }
                }
                AiCullDialogAction::SelectPaths(paths) => {
                    self.selected_paths = paths.iter().cloned().collect();
                    let first = paths.first().cloned();
                    self.set_active_photo(first, &ctx);
                    self.status_banner = Some(tr_format!("Selected {0} photo(s).", paths.len()));
                }
            }
        }
        if let Some((session_name, capture_dir, trigger_cmd, auto_develop)) =
            self.tether_setup_dialog.show(&ctx)
        {
            self.start_tether_session(session_name, capture_dir, trigger_cmd, auto_develop, &ctx);
        }
        self.show_focus_stack_dialog(&ctx);
        self.show_secondary_window(&ctx);
        self.paint_lights_out_overlay(&ctx);
        self.shortcuts_overlay.show(&ctx);
        if self.quick_start.open {
            let has_photo = self.selected.is_some() || self.decoded.is_some();
            let previous_language = self.prefs.language.clone();
            let setup = quick_start::Setup {
                language: &mut self.prefs.language,
                develop: &mut self.develop_state,
                people: &self.people_state,
                transfer: transfer.as_ref(),
                error: self.model_download_error.as_deref(),
                can_export: has_photo || self.export.is_running() || !self.entries.is_empty(),
                can_try_sample: !has_photo && self.pending.is_none(),
            };
            if let Some(action) = self.quick_start.show(&ctx, setup) {
                self.quick_start_action(action, &ctx);
                ctx.request_repaint();
            }
            if previous_language != self.prefs.language {
                self.apply_language(&ctx);
            }
        }
        crate::macos_menu::sync_menu_state(&self.mac_menu_state());
        if self.config_dir.is_some()
            && !ctx.input(|i| i.pointer.any_down())
            && self.sync_preferences_from_state()
            && let Some(config_dir) = &self.config_dir
            && let Err(e) = self.prefs.save(config_dir)
        {
            tracing::warn!("Failed to persist preferences: {e}");
        }
    }
}

impl Drop for RawrApp {
    fn drop(&mut self) {
        if let Some(mut win) = self.edr_window.take() {
            win.close();
        }
        if let Some(job) = &self.pending_preview_build {
            job.cancel_flag.store(true, Ordering::Release);
        }
        if self.config_dir.is_some() {
            self.save_preferences();
        }
    }
}

fn save_ai_layer_cache_to_dir(
    ai_cache_dir: &Path,
    media_path: Option<&Path>,
    kind: &str,
    img: &DecodedImage,
) -> Option<String> {
    let media_path = media_path?;
    if let Err(e) = std::fs::create_dir_all(ai_cache_dir) {
        tracing::warn!("Failed to create AI cache dir: {e}");
    }
    let fname = rawr_ai::cache_filename_for_media(media_path, kind);
    let cache_path = ai_cache_dir.join(&fname);
    match rawr_ai::save_enhanced_image_cache(&cache_path, img) {
        Ok(()) => Some(fname),
        Err(e) => {
            tracing::warn!("Failed to save AI {kind} cache: {e}");
            None
        }
    }
}

fn load_first_ai_layer_from_specs(
    specs: &[(&'static str, PathBuf)],
) -> Option<(&'static str, Arc<DecodedImage>)> {
    for (kind, cache_path) in specs {
        match rawr_ai::load_enhanced_image_cache(cache_path) {
            Ok(cached_img) => return Some((*kind, Arc::new(cached_img))),
            Err(e) => {
                tracing::warn!(
                    "Could not load cached AI {kind} layer {}: {e}",
                    cache_path.display()
                );
            }
        }
    }
    None
}

fn load_active_ai_decoded_for_sidecar(
    sidecar: &SidecarDocument,
    ai_cache_dir: &Path,
) -> Option<DecodedImage> {
    let layers: [(bool, Option<&str>); 3] = [
        (
            sidecar.ai_enhance.super_res_enabled,
            sidecar.ai_enhance.super_res_cache_file.as_deref(),
        ),
        (
            sidecar.ai_enhance.remove_enabled,
            sidecar.ai_enhance.remove_cache_file.as_deref(),
        ),
        (
            sidecar.ai_enhance.denoise_enabled,
            sidecar.ai_enhance.denoise_cache_file.as_deref(),
        ),
    ];
    for (enabled, file_opt) in layers {
        if enabled && let Some(fname) = file_opt {
            let cache_path = ai_cache_dir.join(fname);
            if let Ok(cached) = rawr_ai::load_enhanced_image_cache(&cache_path) {
                return Some(cached);
            }
        }
    }
    None
}

/// Renders `path` with its committed `.rawr.json` Develop edits (including DCP/LUT, Lensfun
/// optics, local masks, crop, spots, and any enabled AI enhance layer) via a shared lazy
/// [`HeadlessGpu`], resized to `max_edge` as 8-bit sRGB RGBA. Falls back to [`ThumbnailCache`]
/// only if decoding or headless GPU rendering fails.
fn render_developed_photo_rgba8_with_gpu(
    gpu_slot: &mut Option<HeadlessGpu>,
    path: &Path,
    max_edge: u32,
    ai_cache_dir: &Path,
    lens_db: &Arc<LensDatabase>,
    thumb_cache: &ThumbnailCache,
) -> Option<(u32, u32, Vec<u8>)> {
    let clamped_edge = max_edge.max(1);
    let sidecar = load_sidecar(path);
    let mut recipe = sidecar.active_recipe().clone();

    let decoded = load_active_ai_decoded_for_sidecar(&sidecar, ai_cache_dir).or_else(|| {
        let decode_path = if path.is_file() {
            path.to_path_buf()
        } else {
            ai_cache_dir
                .parent()
                .and_then(|root| rawr_catalog::resolve_editable_path(root, path))
                .map(|(resolved, _)| resolved)
                .unwrap_or_else(|| path.to_path_buf())
        };
        DecodeChain::new().decode_path(&decode_path).ok()
    });

    if let Some(decoded) = decoded {
        if gpu_slot.is_none() {
            *gpu_slot = HeadlessGpu::with_lens_db(Arc::clone(lens_db)).ok();
        }
        if let Some(gpu) = gpu_slot.as_mut() {
            if recipe.dcp_path.is_none() {
                gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);
            }
            if recipe.lut_path.is_none() {
                gpu.pipeline.set_cube_lut(&gpu.device, &gpu.queue, None);
            }
            // Auto-recompute stale synced semantic AI masks before Publish/Web/Print/Book render.
            if recipe.masks.iter().any(|m| m.ai_stale && m.has_ai_source()) {
                let mut base_recipe = recipe.clone();
                base_recipe.masks.clear();
                if let Some((bw, bh, base_rgba16)) = gpu.pipeline.render_decoded_to_rgba16_srgb(
                    &gpu.device,
                    &gpu.queue,
                    &decoded,
                    &base_recipe,
                ) {
                    let models_dir = AppPaths::discover()
                        .map(|p| p.data_dir.join("models"))
                        .unwrap_or_else(|_| PathBuf::from("models"));
                    let models = ModelManager::new(models_dir);
                    rawr_ai::recompute_stale_ai_masks_for_recipe(
                        &base_rgba16,
                        bw,
                        bh,
                        &mut recipe,
                        AI_MASK_DIM,
                        &models,
                    );
                }
            }
            if let Some((w, h, rgba16)) = gpu.pipeline.render_decoded_to_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                &recipe,
            ) && w > 0
                && h > 0
                && rgba16.len() >= (w as usize) * (h as usize) * 4
            {
                let rgba8: Vec<u8> = rgba16
                    .iter()
                    .take((w as usize) * (h as usize) * 4)
                    .map(|&v| (v >> 8) as u8)
                    .collect();
                if w > clamped_edge || h > clamped_edge {
                    let scale = clamped_edge as f32 / w.max(h) as f32;
                    let dst_w = ((w as f32 * scale).round() as u32).max(1);
                    let dst_h = ((h as f32 * scale).round() as u32).max(1);
                    if let Some(img) = image::RgbaImage::from_raw(w, h, rgba8) {
                        let resized = image::imageops::resize(
                            &img,
                            dst_w,
                            dst_h,
                            image::imageops::FilterType::Triangle,
                        );
                        return Some((dst_w, dst_h, resized.into_raw()));
                    }
                } else {
                    return Some((w, h, rgba8));
                }
            }
        }
    }

    thumb_cache
        .get_or_generate(path, clamped_edge)
        .map(|t| (t.width, t.height, t.rgba))
}

/// Generates a temporary 17x17x17 Adobe `.cube` 3D LUT file baking the active
/// Develop `recipe`'s global tone/color look via the headless GPU pipeline.
/// Returns `None` gracefully if no headless GPU adapter is available.
fn generate_recipe_cube_lut_file(
    recipe: &EditRecipe,
    lens_db: &Arc<LensDatabase>,
) -> Option<PathBuf> {
    const N: usize = 17;
    let width = (N * N) as u32;
    let height = N as u32;
    let mut rgba_f16 = vec![0u16; (width as usize) * (height as usize) * 4];
    let one_f16 = f32_to_f16_bits(1.0);

    // Standard Adobe `.cube` ordering: R varies fastest, then G, then B slowest.
    for b_i in 0..N {
        let bf = b_i as f32 / (N - 1) as f32;
        for g_i in 0..N {
            let gf = g_i as f32 / (N - 1) as f32;
            for r_i in 0..N {
                let rf = r_i as f32 / (N - 1) as f32;
                let lin_srgb = [srgb_to_linear(rf), srgb_to_linear(gf), srgb_to_linear(bf)];
                let rec2020 = SRGB_TO_REC2020.mul_vec(lin_srgb);
                let x = g_i * N + r_i;
                let y = b_i;
                let idx = (y * (width as usize) + x) * 4;
                rgba_f16[idx] = f32_to_f16_bits(rec2020[0].max(0.0));
                rgba_f16[idx + 1] = f32_to_f16_bits(rec2020[1].max(0.0));
                rgba_f16[idx + 2] = f32_to_f16_bits(rec2020[2].max(0.0));
                rgba_f16[idx + 3] = one_f16;
            }
        }
    }

    let cube_img = DecodedImage {
        width,
        height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata: rawr_core::PhotoMetadata::default(),
    };

    // Strip spatial/geometric effects so the 3D LUT captures pure global color & tone.
    let mut lut_recipe = recipe.clone();
    lut_recipe.geometry = rawr_core::GeometrySettings::default();
    lut_recipe.optics = rawr_core::OpticsSettings::default();
    lut_recipe.masks.clear();
    lut_recipe.spots.clear();
    lut_recipe.red_eyes.clear();
    lut_recipe.lens_blur = rawr_core::LensBlurSettings::default();
    lut_recipe.effects = rawr_core::EffectsSettings::default();
    lut_recipe.detail = rawr_core::DetailSettings::default();
    lut_recipe.texture = 0.0;
    lut_recipe.clarity = 0.0;
    lut_recipe.dehaze = 0.0;

    let mut headless = HeadlessGpu::with_lens_db(Arc::clone(lens_db)).ok()?;
    let (rw, rh, rgba16) = headless.pipeline.render_decoded_to_rgba16_srgb(
        &headless.device,
        &headless.queue,
        &cube_img,
        &lut_recipe,
    )?;
    if rw != width || rh != height {
        return None;
    }

    let mut cube = String::with_capacity(N * N * N * 28 + 128);
    cube.push_str("TITLE \"rawr Develop Grade\"\n");
    cube.push_str(&format!("LUT_3D_SIZE {N}\n"));
    cube.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
    cube.push_str("DOMAIN_MAX 1.0 1.0 1.0\n");
    for b_i in 0..N {
        for g_i in 0..N {
            for r_i in 0..N {
                let x = g_i * N + r_i;
                let y = b_i;
                let idx = (y * (width as usize) + x) * 4;
                let r = f32::from(rgba16[idx]) / 65535.0;
                let g = f32::from(rgba16[idx + 1]) / 65535.0;
                let b = f32::from(rgba16[idx + 2]) / 65535.0;
                cube.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
            }
        }
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_path = std::env::temp_dir().join(format!(
        "rawr_video_grade_{}_{stamp}.cube",
        std::process::id()
    ));
    std::fs::write(&out_path, cube).ok()?;
    Some(out_path)
}

impl eframe::App for RawrApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.frame(ui);
    }

    fn on_exit(&mut self) {
        self.persist_sidecar_if_dirty();
        self.autosave_compose_if_dirty();
    }
}

fn rgba16_to_rgba8_downscaled(
    width: u32,
    height: u32,
    rgba16: &[u16],
    max_edge: u32,
) -> (u32, u32, Vec<u8>) {
    let mut rgba8 = Vec::with_capacity(rgba16.len());
    for &v in rgba16 {
        rgba8.push(((u32::from(v) * 255 + 32768) / 65535) as u8);
    }
    let longest = width.max(height);
    if longest <= max_edge || width == 0 || height == 0 {
        return (width, height, rgba8);
    }
    let scale = max_edge as f64 / longest as f64;
    let dst_w = ((width as f64 * scale).round() as u32).max(1);
    let dst_h = ((height as f64 * scale).round() as u32).max(1);
    if let Some(src) = image::RgbaImage::from_raw(width, height, rgba8) {
        let resized =
            image::imageops::resize(&src, dst_w, dst_h, image::imageops::FilterType::Triangle);
        return (dst_w, dst_h, resized.into_raw());
    }
    (width, height, Vec::new())
}

fn unique_focus_stack_dng_path(first_photo: &Path) -> PathBuf {
    let parent = first_photo
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let stem = first_photo
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "FocusStack".to_owned());
    let base = parent.join(format!("{stem}_FocusStack.dng"));
    if !base.exists() {
        return base;
    }
    for idx in 2..=9999u32 {
        let candidate = parent.join(format!("{stem}_FocusStack_{idx}.dng"));
        if !candidate.exists() {
            return candidate;
        }
    }
    parent.join(format!("{stem}_FocusStack_merged.dng"))
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        return if frac != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        if unbiased < -24 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        return sign | ((mant >> shift) as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    sign | h_exp | h_frac
}

fn decoded_image_to_rgba16_srgb(img: &DecodedImage) -> Option<(u32, u32, Vec<u16>)> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let mut out = vec![0u16; w * h * 4];
    match &img.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            if rgba_f16.len() < w * h * 4 {
                return None;
            }
            for i in 0..(w * h) {
                let b = i * 4;
                let lin_rec2020 = [
                    f16_bits_to_f32(rgba_f16[b]).max(0.0),
                    f16_bits_to_f32(rgba_f16[b + 1]).max(0.0),
                    f16_bits_to_f32(rgba_f16[b + 2]).max(0.0),
                ];
                let lin_srgb = REC2020_TO_SRGB.mul_vec(lin_rec2020);
                out[b] = (linear_to_srgb(lin_srgb[0]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                out[b + 1] = (linear_to_srgb(lin_srgb[1]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                out[b + 2] = (linear_to_srgb(lin_srgb[2]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                out[b + 3] = 65535;
            }
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            if samples.len() < w * h {
                return None;
            }
            for y in 0..h {
                for x in 0..w {
                    let mut sum = [0.0f32; 3];
                    let mut cnt = [0u32; 3];
                    for dy in -1i32..=1 {
                        let py = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        for dx in -1i32..=1 {
                            let px = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                            let ch = usize::from(cfa.color_at(px, py).min(2));
                            let bl = black_level[ch];
                            let wl = white_level[ch].max(bl + 1.0);
                            let norm =
                                ((f32::from(samples[py * w + px]) - bl) / (wl - bl)).max(0.0);
                            sum[ch] += norm * wb_coeffs[ch];
                            cnt[ch] += 1;
                        }
                    }
                    let cam = [
                        if cnt[0] > 0 {
                            sum[0] / cnt[0] as f32
                        } else {
                            0.0
                        },
                        if cnt[1] > 0 {
                            sum[1] / cnt[1] as f32
                        } else {
                            0.0
                        },
                        if cnt[2] > 0 {
                            sum[2] / cnt[2] as f32
                        } else {
                            0.0
                        },
                    ];
                    let lin_srgb = REC2020_TO_SRGB.mul_vec(cam_to_rec2020.mul_vec(cam));
                    let b = (y * w + x) * 4;
                    out[b] = (linear_to_srgb(lin_srgb[0]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out[b + 1] =
                        (linear_to_srgb(lin_srgb[1]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out[b + 2] =
                        (linear_to_srgb(lin_srgb[2]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out[b + 3] = 65535;
                }
            }
        }
    }
    Some((img.width, img.height, out))
}

fn rgba16_srgb_to_linear_rec2020_decoded(
    width: u32,
    height: u32,
    rgba16_srgb: &[u16],
    mut metadata: rawr_core::PhotoMetadata,
    engine_label: String,
) -> DecodedImage {
    let n = (width as usize).saturating_mul(height as usize);
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f32_to_f16_bits(1.0);
    for i in 0..n {
        let b = i * 4;
        if b + 2 >= rgba16_srgb.len() {
            break;
        }
        let srgb = [
            f32::from(rgba16_srgb[b]) / 65535.0,
            f32::from(rgba16_srgb[b + 1]) / 65535.0,
            f32::from(rgba16_srgb[b + 2]) / 65535.0,
        ];
        let lin_srgb = [
            srgb_to_linear(srgb[0]),
            srgb_to_linear(srgb[1]),
            srgb_to_linear(srgb[2]),
        ];
        let rec2020 = SRGB_TO_REC2020.mul_vec(lin_srgb);
        rgba_f16[b] = f32_to_f16_bits(rec2020[0].max(0.0));
        rgba_f16[b + 1] = f32_to_f16_bits(rec2020[1].max(0.0));
        rgba_f16[b + 2] = f32_to_f16_bits(rec2020[2].max(0.0));
        rgba_f16[b + 3] = one_f16;
    }
    metadata.width = width;
    metadata.height = height;
    metadata.decoder_backend = engine_label;
    DecodedImage {
        width,
        height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    }
}

fn rasterize_remove_strokes_r8(
    strokes: &[[f32; 3]],
    mask_w: u32,
    mask_h: u32,
    img_w: u32,
    img_h: u32,
) -> Vec<u8> {
    let mw = mask_w as usize;
    let mh = mask_h as usize;
    let mut mask = vec![0u8; mw * mh];
    let aspect = (img_w.max(1) as f32) / (img_h.max(1) as f32);

    for &[su, sv, radius] in strokes {
        let r = radius.clamp(0.005, 0.35);
        let r_sq = r * r;
        let ru = r / aspect.max(0.25);
        let x0 = ((su - ru) * mw as f32).floor().clamp(0.0, (mw - 1) as f32) as usize;
        let x1 = ((su + ru) * mw as f32).ceil().clamp(0.0, (mw - 1) as f32) as usize;
        let y0 = ((sv - r) * mh as f32).floor().clamp(0.0, (mh - 1) as f32) as usize;
        let y1 = ((sv + r) * mh as f32).ceil().clamp(0.0, (mh - 1) as f32) as usize;
        for y in y0..=y1 {
            let v = (y as f32 + 0.5) / mh as f32;
            let dv = v - sv;
            for x in x0..=x1 {
                let u = (x as f32 + 0.5) / mw as f32;
                let du = (u - su) * aspect;
                if du * du + dv * dv <= r_sq {
                    mask[y * mw + x] = 255;
                }
            }
        }
    }
    mask
}

fn rgba8_to_rgb8(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&[r, g, b]);
    }
    rgb
}

fn panel_rail(
    ui: &mut Ui,
    panel: egui::Panel,
    outward: Vec2,
    visible: &mut bool,
    label: &str,
) -> bool {
    panel
        .exact_size(10.0)
        .resizable(false)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::BG_SURFACE))
        .show(ui, |ui| {
            let center = ui.max_rect().center();
            let direction = if *visible { outward } else { -outward };
            let tangent = direction.rot90();
            let hit_size = direction.abs() * 10.0 + tangent.abs() * 48.0;
            let response = ui.interact(
                Rect::from_center_size(center, hit_size),
                ui.scope_id().with("toggle"),
                egui::Sense::click(),
            );
            let ink = if response.hovered() {
                Color32::WHITE
            } else {
                theme::TEXT_MUTED
            };
            let base = center - direction * 2.5;
            ui.painter().add(egui::Shape::convex_polygon(
                vec![
                    base - tangent * 5.0,
                    center + direction * 2.5,
                    base + tangent * 5.0,
                ],
                ink,
                Stroke::NONE,
            ));
            let verb = if *visible { tr("Hide") } else { tr("Show") };
            if response.on_hover_text(format!("{verb} {label}")).clicked() {
                *visible = !*visible;
                return true;
            }
            false
        })
        .inner
}

fn studio_button(
    ui: &mut Ui,
    label: &str,
    size: f32,
    idle: Color32,
    hover: Color32,
) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        FontId::proportional(size),
        Color32::PLACEHOLDER,
    );
    let (rect, response) =
        ui.allocate_exact_size(vec2(galley.size().x + 12.0, 26.0), egui::Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), label));
    let ink = if response.hovered() || response.has_focus() {
        hover
    } else {
        idle
    };
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, ink);
    response
}

fn fit_rect_aspect(bounds: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0
        || content_size.y <= 0.0
        || bounds.width() <= 0.0
        || bounds.height() <= 0.0
    {
        return bounds;
    }
    let scale = (bounds.width() / content_size.x).min(bounds.height() / content_size.y);
    Rect::from_center_size(bounds.center(), content_size * scale)
}

fn open_in_os_default(path: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", &path.to_string_lossy()])
            .spawn()?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(path).spawn()?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open").arg(path).spawn()?;
        Ok(())
    }
}

fn sample_decoded_image_rgb_at_uv(img: &DecodedImage, uv: [f32; 2]) -> Option<[f32; 3]> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let cx = (uv[0].clamp(0.0, 1.0) * (w - 1) as f32).round() as i32;
    let cy = (uv[1].clamp(0.0, 1.0) * (h - 1) as f32).round() as i32;

    let rec2020_lin = match &img.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            if rgba_f16.len() < w * h * 4 {
                return None;
            }
            let mut sum = [0.0f64; 3];
            let mut count = 0u32;
            for dy in -2..=2 {
                let py = (cy + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -2..=2 {
                    let px = (cx + dx).clamp(0, w as i32 - 1) as usize;
                    let base = (py * w + px) * 4;
                    sum[0] += f64::from(f16_bits_to_f32(rgba_f16[base]).max(0.0));
                    sum[1] += f64::from(f16_bits_to_f32(rgba_f16[base + 1]).max(0.0));
                    sum[2] += f64::from(f16_bits_to_f32(rgba_f16[base + 2]).max(0.0));
                    count += 1;
                }
            }
            if count == 0 {
                return None;
            }
            let inv = 1.0 / f64::from(count);
            [
                (sum[0] * inv) as f32,
                (sum[1] * inv) as f32,
                (sum[2] * inv) as f32,
            ]
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            if samples.len() < w * h {
                return None;
            }
            let mut ch_sum = [0.0f64; 3];
            let mut ch_cnt = [0u32; 3];
            for dy in -2..=2 {
                let py = (cy + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -2..=2 {
                    let px = (cx + dx).clamp(0, w as i32 - 1) as usize;
                    let ch = usize::from(cfa.color_at(px, py).min(2));
                    let bl = black_level[ch];
                    let wl = white_level[ch].max(bl + 1.0);
                    let norm = ((f32::from(samples[py * w + px]) - bl) / (wl - bl)).max(0.0);
                    ch_sum[ch] += f64::from(norm * wb_coeffs[ch]);
                    ch_cnt[ch] += 1;
                }
            }
            let cam_rgb = [
                if ch_cnt[0] > 0 {
                    (ch_sum[0] / f64::from(ch_cnt[0])) as f32
                } else {
                    0.0
                },
                if ch_cnt[1] > 0 {
                    (ch_sum[1] / f64::from(ch_cnt[1])) as f32
                } else {
                    0.0
                },
                if ch_cnt[2] > 0 {
                    (ch_sum[2] / f64::from(ch_cnt[2])) as f32
                } else {
                    0.0
                },
            ];
            cam_to_rec2020.mul_vec(cam_rgb)
        }
    };

    let srgb_lin = REC2020_TO_SRGB.mul_vec(rec2020_lin);
    Some([
        linear_to_srgb(srgb_lin[0]),
        linear_to_srgb(srgb_lin[1]),
        linear_to_srgb(srgb_lin[2]),
    ])
}

fn apply_auto_tone_to_recipe(recipe: &mut EditRecipe, luma_hist: Option<&[u32; 256]>) {
    if let Some(luma) = luma_hist {
        let total: u64 = luma.iter().map(|&c| u64::from(c)).sum();
        if total > 0 {
            let percentile = |target_frac: f64| -> f32 {
                let threshold = (total as f64 * target_frac).max(1.0) as u64;
                let mut acc = 0u64;
                for (i, &count) in luma.iter().enumerate() {
                    acc += u64::from(count);
                    if acc >= threshold {
                        return i as f32 / 255.0;
                    }
                }
                1.0
            };
            let p02 = percentile(0.02);
            let p50 = percentile(0.50);
            let p98 = percentile(0.98);
            let spread = (p98 - p02).clamp(0.05, 1.0);

            let exp_step = (0.48 - p50) * 2.8;
            let raw_exp = (recipe.exposure + exp_step).clamp(-1.5, 1.5);
            recipe.exposure = (raw_exp * 20.0).round() / 20.0;

            let contrast = ((0.68 - spread).clamp(0.0, 0.4) * 30.0 + 10.0).clamp(10.0, 22.0);
            recipe.contrast = contrast.round();

            let highlights = if p98 > 0.82 {
                (-(p98 - 0.80) * 125.0).clamp(-25.0, 0.0)
            } else {
                -10.0
            };
            recipe.highlights = highlights.round();

            let shadows = if p02 < 0.18 {
                ((0.20 - p02) * 100.0 + 15.0).clamp(15.0, 35.0)
            } else {
                18.0
            };
            recipe.shadows = shadows.round();

            let whites = ((0.96 - p98).max(0.0) * 80.0 + 5.0).clamp(5.0, 20.0);
            recipe.whites = whites.round();

            let blacks = (-p02 * 60.0).clamp(-15.0, 0.0);
            recipe.blacks = blacks.round();

            recipe.vibrance = 10.0;
            return;
        }
    }

    // Balanced neutral dynamic-range recovery fallback (headless or no GPU histogram yet)
    recipe.exposure = 0.20;
    recipe.contrast = 14.0;
    recipe.highlights = -18.0;
    recipe.shadows = 24.0;
    recipe.whites = 10.0;
    recipe.blacks = -8.0;
    recipe.vibrance = 10.0;
}

fn apply_quick_develop_op(recipe: &mut EditRecipe, op: &QuickDevelopOp) -> String {
    match op {
        QuickDevelopOp::ExposureDelta(delta) => {
            recipe.exposure = (recipe.exposure + delta).clamp(-5.0, 5.0);
            tr_format!("Exposure {0} EV", format_args!("{:+.2}", delta))
        }
        QuickDevelopOp::ContrastDelta(delta) => {
            recipe.contrast = (recipe.contrast + delta).clamp(-100.0, 100.0);
            tr_format!("Contrast {0}", format_args!("{:+.0}", delta))
        }
        QuickDevelopOp::TempDelta(delta) => {
            recipe.temperature = (recipe.temperature + delta).clamp(-100.0, 100.0);
            tr_format!("Temp {0}", format_args!("{:+.0}", delta))
        }
        QuickDevelopOp::VibranceDelta(delta) => {
            recipe.vibrance = (recipe.vibrance + delta).clamp(-100.0, 100.0);
            tr_format!("Vibrance {0}", format_args!("{:+.0}", delta))
        }
        QuickDevelopOp::ApplyPreset(preset) => {
            preset.apply_to(recipe);
            tr_format!("Preset: {0}", preset.name)
        }
        QuickDevelopOp::AutoTone => {
            apply_auto_tone_to_recipe(recipe, None);
            tr("Auto Tone").to_owned()
        }
        QuickDevelopOp::ToggleBw => {
            recipe.bw.enabled = !recipe.bw.enabled;
            if recipe.bw.enabled {
                tr("Black & White").to_owned()
            } else {
                tr("Color").to_owned()
            }
        }
        QuickDevelopOp::ResetAll => {
            recipe.reset_adjustments();
            tr("Reset All Settings").to_owned()
        }
    }
}

fn preview_recipe(
    recipe: &EditRecipe,
    state: &DevelopPanelState,
    tool: ActiveCanvasTool,
) -> Option<EditRecipe> {
    let crop = tool == ActiveCanvasTool::Crop;
    if !crop && state.hover_preview_preset.is_none() {
        return None;
    }
    let mut temporary = recipe.clone();
    if let Some(preset) = &state.hover_preview_preset {
        preset.apply_to_with_amount(&mut temporary, state.preset_amount);
    }
    // Keep the entire photograph stationary while dragging the crop frame.
    if crop {
        temporary.geometry.crop_rect = [0., 0., 1., 1.];
    }
    Some(temporary)
}

fn detect_nvidia_gpu(vendor: u32, name: &str) -> bool {
    vendor == 0x10DE || name.to_ascii_lowercase().contains("nvidia")
}

fn load_matrix(path: &Path) -> Result<Mat3, String> {
    DcpProfile::from_file(path)
        .map_err(|e| e.to_string())?
        .camera_to_rec2020()
        .ok_or_else(|| tr("No usable DCP color matrix").to_owned())
}

fn confirm(title: &str, description: String) -> bool {
    rfd::MessageDialog::new()
        .set_title(title)
        .set_description(description)
        .set_buttons(rfd::MessageButtons::OkCancel)
        .show()
        == rfd::MessageDialogResult::Ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, Pos2, RawInput, Shape};

    fn test_app(name: &str, run: impl FnOnce(&mut RawrApp, &Path)) {
        let root = std::env::temp_dir().join(format!(
            "rawr_{name}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let folder = root.join("shoot");
        std::fs::create_dir_all(&folder).unwrap();
        let catalog = CatalogService::new(&root.join("cache")).unwrap();
        let mut app = RawrApp::with_catalog(catalog, None);
        app.data_dir = root.join("data");
        app.presets_dir = root.join("presets");
        app.ai_cache_dir = root.join("ai_enhance");
        app.develop_state.model_manager = ModelManager::new(root.join("models"));
        app.osm_tile_cache = OsmTileCache::new(root.join("map_tiles"));
        app.reload_presets();
        app.reload_metadata_presets();
        run(&mut app, &folder);
        drop(app);
        for attempt in 0..20 {
            match std::fs::remove_dir_all(&root) {
                Ok(()) => break,
                Err(_) if attempt < 19 => {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(_) => break,
            }
        }
    }

    #[test]
    fn sidecar_edits_versions_navigation_and_undo() {
        test_app("sidecars", |app, folder| {
            let ctx = Context::default();
            let a = folder.join("a.jpg");
            let b = folder.join("b.jpg");
            std::fs::write(&a, []).unwrap();
            std::fs::write(&b, []).unwrap();
            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.mode, WorkspaceMode::Library);
            assert_eq!(app.selected.as_ref(), Some(&a));
            app.curate(None, |c| c.rating = 4);
            app.recipe.exposure = 1.;
            app.commit();
            app.panel_action(
                DevelopPanelOutput {
                    create_snapshot_name: Some("Light".into()),
                    create_virtual_copy: true,
                    ..Default::default()
                },
                &ctx,
            );
            app.recipe.exposure = 2.;
            app.commit();
            app.undo_redo(false);
            assert_eq!(load_sidecar(&a).active_recipe().exposure, 1.);
            app.undo_redo(true);
            app.step(true, &ctx);
            assert_eq!(app.selected.as_ref(), Some(&b));
            assert_eq!(app.recipe.exposure, 0.);
            app.step(false, &ctx);
            assert_eq!(app.recipe.exposure, 2.);
            assert_eq!(app.sidecar.master.exposure, 1.);
            assert_eq!(app.sidecar.snapshots.len(), 1);
            assert_eq!(app.sidecar.curation.rating, 4);
            app.filter.min_rating = 4;
            app.filter_entries();
            app.step(true, &ctx);
            assert_eq!(app.selected.as_ref(), Some(&a));
            app.catalog
                .prefetcher()
                .insert(b.clone(), Arc::new(generate_synthetic_bayer_raw(64, 64)));
            app.open(b, &ctx);
            assert_eq!(app.mode, WorkspaceMode::Develop);
            assert!(app.decoded.is_some());
            assert_eq!(app.entries.len(), 2);
        });
    }

    #[test]
    fn preview_is_transient_and_does_not_change_crop_or_history() {
        let mut state = DevelopPanelState::default();
        let mut recipe = EditRecipe::default();
        recipe.geometry.crop_rect = [0.1, 0.2, 0.9, 0.7];
        let history = HistoryStack::new(recipe.clone(), 8);
        state.hover_preview_preset = Some(state.presets[0].clone());
        let preview = preview_recipe(&recipe, &state, ActiveCanvasTool::Crop).unwrap();
        assert_ne!(preview, recipe);
        assert!(!preview.geometry.is_cropped());
        state.hover_preview_preset = None;
        assert!(preview_recipe(&recipe, &state, ActiveCanvasTool::PanZoom).is_none());
        assert_eq!(&recipe, history.current());
        assert!(!history.can_undo());
    }

    #[test]
    fn culling_shortcuts_ignore_focused_text_fields() {
        test_app("keyboard", |app, _| {
            let ctx = Context::default();
            app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 64)));
            let input = |key| RawInput {
                events: vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..Default::default()
            };
            ctx.run_ui(input(Key::Num4), |ui| {
                app.shortcuts(ui.ctx());
                ui.text_edit_singleline(&mut app.develop_state.new_snapshot_name)
                    .request_focus();
            })
            .textures_delta
            .clear();
            assert_eq!(app.sidecar.curation.rating, 4);
            ctx.run_ui(input(Key::X), |ui| {
                assert!(ui.ctx().egui_wants_keyboard_input());
                app.shortcuts(ui.ctx());
                ui.text_edit_singleline(&mut app.develop_state.new_snapshot_name);
            })
            .textures_delta
            .clear();
            assert_eq!(app.sidecar.curation.flag, PickFlag::Unflagged);
        });
    }

    #[test]
    fn filmstrip_can_clear_a_filter_that_matches_nothing() {
        test_app("filmstrip_clear", |app, folder| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let photo = folder.join("unflagged.png");
            image::RgbImage::new(16, 16).save(&photo).unwrap();
            app.open(photo.clone(), &ctx);
            let frame = |app: &mut RawrApp, click: Option<Pos2>| {
                let mut input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024., 700.))),
                    ..Default::default()
                };
                if let Some(pos) = click {
                    input.events.push(Event::PointerMoved(pos));
                    for pressed in [true, false] {
                        input.events.push(Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: Modifiers::NONE,
                        });
                    }
                }
                let mut output = ctx.run_ui(input, |ui| app.frame(ui));
                output.textures_delta.clear();
                output.shapes
            };
            let header = |app: &mut RawrApp| {
                frame(app, None)
                    .into_iter()
                    .find_map(|s| match s.shape {
                        Shape::Text(t) if t.galley.text() == "Filter :" => {
                            Some(t.pos + t.galley.rect.center().to_vec2())
                        }
                        _ => None,
                    })
                    .expect("filmstrip filter controls must remain reachable")
            };
            let picked = header(app) + vec2(30., 0.);
            frame(app, Some(picked));
            assert_eq!(app.filter.flag, Some(PickFlag::Picked));
            assert!(app.entries.is_empty());
            let picked = header(app) + vec2(30., 0.);
            frame(app, Some(picked));
            assert_eq!(app.filter.flag, None);
            assert_eq!(app.entries.len(), 1);
            assert_eq!(app.selected, Some(photo));
        });
    }

    fn is_matching_shadow(rect: Rect, label: &str, other: Rect, title: &str, ink: Color32) -> bool {
        ink == Color32::from_black_alpha(190)
            && title == label
            && other == rect.translate(vec2(1.0, 1.0))
    }

    #[test]
    fn localized_workspace_switcher_fits_the_minimum_window() {
        test_app("localized_layout", |app, _| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            crate::i18n::install_fonts(&ctx, "en");
            for language in &crate::i18n::LANGUAGES {
                let code = language.code;
                crate::i18n::select(Some(code));
                for width in [860.0, 1440.0] {
                    let screen = Rect::from_min_size(Pos2::ZERO, vec2(width, 560.0));
                    let mut output = ctx.run_ui(
                        RawInput {
                            screen_rect: Some(screen),
                            ..Default::default()
                        },
                        |ui| app.top_bar(ui),
                    );
                    output.textures_delta.clear();
                    let mut labels = Vec::new();
                    for clipped in output.shapes {
                        if let Shape::Text(text) = clipped.shape {
                            let rect = text.galley.rect.translate(text.pos.to_vec2());
                            let label = text.galley.text();
                            assert!(
                                screen.expand(1.0).contains_rect(rect),
                                "{code} {width} {label} {rect:?}"
                            );
                            for (previous, other) in &labels {
                                assert!(
                                    !rect.shrink(1.0).intersects(*previous),
                                    "{code} {width} {label} overlaps {other}"
                                );
                            }
                            labels.push((rect, label.to_owned()));
                        }
                    }
                    assert!(
                        labels.iter().any(|(_, s)| s == tr(app.mode.label())),
                        "{code} {width} {labels:?}"
                    );
                    assert!(
                        labels.iter().any(|(_, s)| s == &code.to_uppercase()),
                        "{code} picker missing"
                    );
                }
            }
        });
    }

    #[test]
    fn language_changes_preserve_edits_and_survive_restart() {
        test_app("language", |app, folder| {
            let ctx = Context::default();
            app.config_dir = Some(folder.to_owned());
            theme::apply_darkroom_theme(&ctx);
            crate::i18n::install_fonts(&ctx, "en");
            app.recipe.exposure = 1.25;
            let mut frame = |events| {
                let mut output = ctx.run_ui(
                    RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(860., 560.))),
                        events,
                        ..Default::default()
                    },
                    |ui| app.top_bar(ui),
                );
                output.textures_delta.clear();
                output.shapes
            };
            for label in ["EN", "Deutsch"] {
                frame(vec![]);
                let pos = frame(vec![])
                    .into_iter()
                    .find_map(|s| match s.shape {
                        Shape::Text(t) if t.galley.text() == label => {
                            Some(t.pos + t.galley.rect.center().to_vec2())
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("missing language control {label}"));
                for pressed in [true, false] {
                    frame(vec![
                        Event::PointerMoved(pos),
                        Event::PointerButton {
                            pos,
                            pressed,
                            button: egui::PointerButton::Primary,
                            modifiers: Modifiers::NONE,
                        },
                    ]);
                }
            }
            assert_eq!(tr("Language"), "Sprache");
            assert_eq!(AppPreferences::load(folder).language.as_deref(), Some("de"));
            app.compose.add_group_layer();
            let index = app
                .compose
                .doc
                .layers
                .iter()
                .position(|layer| layer.name == "Gruppe")
                .expect("new layer names should follow the selected language");
            app.compose.doc.layers[index].name = "Summer {1}".to_owned();
            app.compose.duplicate_selected_layer();
            assert_eq!(app.compose.doc.layers[index + 1].name, "Summer {1} Kopie");
            for (code, expected) in [("ja", "日本語"), ("uk", "Українська"), ("en", "English")]
            {
                app.prefs.language = Some(code.to_owned());
                app.apply_language(&ctx);
                assert_eq!(crate::i18n::current().name, expected);
                assert_eq!(AppPreferences::load(folder).language.as_deref(), Some(code));
                assert_eq!(app.recipe.exposure, 1.25);
                assert_eq!(app.compose.doc.layers[index].name, "Summer {1}");
                assert_eq!(app.compose.doc.layers[index + 1].name, "Summer {1} Kopie");
            }
            app.prefs.language = None;
            app.apply_language(&ctx);
            assert_eq!(AppPreferences::load(folder).language, None);
        });
    }

    #[test]
    fn workspaces_fit_laptop_and_desktop_widths() {
        test_app("layout", |app, _| {
            let mut image = generate_synthetic_bayer_raw(96, 64);
            image.metadata.display_name = "long filename ".repeat(20);
            app.decoded = Some(Arc::new(image));
            for size in [vec2(1024., 700.), vec2(1440., 900.)] {
                let ctx = Context::default();
                theme::apply_darkroom_theme(&ctx);
                // Keep the live map layout, but avoid network writes racing test cleanup.
                let tile = ctx.load_texture(
                    "map tile",
                    egui::ColorImage::filled([1, 1], theme::BG_CANVAS),
                    Default::default(),
                );
                for z in 1..=2 {
                    for x in 0..1 << z {
                        for y in 0..1 << z {
                            app.map_state
                                .osm_tile_textures
                                .insert((z, x, y), tile.clone());
                        }
                    }
                }
                for mode in WorkspaceMode::ALL {
                    app.mode = mode;
                    let tabs: &[DevelopTab] = if mode == WorkspaceMode::Develop {
                        &[
                            DevelopTab::Edit,
                            DevelopTab::Masks,
                            DevelopTab::Heal,
                            DevelopTab::Presets,
                            DevelopTab::History,
                        ]
                    } else {
                        &[DevelopTab::Edit]
                    };
                    for &tab in tabs {
                        app.develop_state.active_tab = tab;
                        let frame = || RawInput {
                            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                            ..Default::default()
                        };
                        ctx.run_ui(frame(), |ui| app.frame(ui))
                            .textures_delta
                            .clear();
                        let mut output = ctx.run_ui(frame(), |ui| app.frame(ui));
                        output.textures_delta.clear();
                        let mut top_labels = HashMap::new();
                        let mut text_rects: Vec<(Rect, String, Color32)> = Vec::new();
                        for shape in output.shapes {
                            if let Shape::Text(text) = shape.shape {
                                let rect = text.galley.rect.translate(text.pos.to_vec2());
                                if !shape.clip_rect.intersects(rect) {
                                    continue;
                                }
                                let label = text.galley.text();
                                if label.is_empty() {
                                    continue;
                                }
                                for (other, title, color) in &text_rects {
                                    // Only the matching one-point HUD shadow may overlap its text.
                                    if mode == WorkspaceMode::Develop
                                        && is_matching_shadow(rect, label, *other, title, *color)
                                    {
                                        continue;
                                    }
                                    // Map attribution pill renders as a foreground HUD badge over
                                    // background graticule degree labels (`... deg`) at narrow widths.
                                    let is_map_hud_over_graticule = mode == WorkspaceMode::Map
                                        && ((label == "\u{a9} OpenStreetMap contributors"
                                            && title.ends_with(" deg"))
                                            || (title == "\u{a9} OpenStreetMap contributors"
                                                && label.ends_with(" deg")));
                                    if is_map_hud_over_graticule {
                                        continue;
                                    }
                                    assert!(
                                        !rect.shrink(1.).intersects(other.shrink(1.)),
                                        "Overlapping labels {label} and {title} at {rect:?} and {other:?} ({mode:?} {tab:?} {size:?})"
                                    );
                                }
                                text_rects.push((rect, label.to_owned(), text.fallback_color));
                                if rect.center().y < 34.0 {
                                    assert!(rect.top() >= 0.0 && rect.bottom() <= 34.0);
                                    assert!(top_labels.insert(label.to_owned(), rect).is_none());
                                }
                                assert!(
                                    rect.left() >= shape.clip_rect.left() - 1.
                                        && rect.right() <= shape.clip_rect.right() + 1.,
                                    "{mode:?} {tab:?} {size:?} {:?} at {rect:?} clip {:?}",
                                    text.galley.text(),
                                    shape.clip_rect
                                );
                            }
                        }
                        let mut right = 0.0;
                        #[cfg(not(target_os = "macos"))]
                        let left_labels: &[&str] =
                            &["RAWr", "File", "View", "Proof", "More", "Export"];
                        #[cfg(target_os = "macos")]
                        let left_labels: &[&str] = &["RAWr"];
                        for label in left_labels
                            .iter()
                            .copied()
                            .chain(WorkspaceMode::ALL.map(WorkspaceMode::label))
                        {
                            let rect = top_labels
                                .get(label)
                                .unwrap_or_else(|| panic!("missing {label} at {size:?}"));
                            assert!(rect.left() > right, "out-of-order {label} at {size:?}");
                            right = rect.right();
                        }
                        // Outer margin plus the final button's half-gap to the divider.
                        assert!(
                            (right - (size.x - 16.0)).abs() < 1.0,
                            "workspace switcher not right aligned at {size:?}: {right}"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn albums_smart_collections_stacks_and_metadata_workflow() {
        test_app("dam_workflow", |app, folder| {
            let ctx = Context::default();
            let a = folder.join("a_sunset.jpg");
            let b = folder.join("b_portrait.jpg");
            let c = folder.join("c_street.jpg");
            for p in [&a, &b, &c] {
                std::fs::write(p, []).unwrap();
            }

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.entries.len(), 3);
            assert_eq!(app.all_indexed_count, 3);
            assert!(
                app.smart_collections.len() >= 3,
                "seeded default smart albums should be present"
            );

            // Create an album and add 2 multi-selected photos
            app.library_action(
                LibraryAction {
                    create_album: Some("Portfolio Picks".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.albums.len(), 1);
            let album_id = app.albums[0].id;

            app.library_action(
                LibraryAction {
                    add_to_album: Some((album_id, vec![a.clone(), b.clone()])),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.albums[0].photo_count, 2);

            // Switch to Album scope -> sees only the 2 photos
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::Album(album_id)),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 2);

            // Switch back to folder scope & update metadata/keywords on `a`
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::Folder(folder.to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            app.library_action(
                LibraryAction {
                    update_metadata: Some((
                        a.clone(),
                        Some("Alpine Glow".to_owned()),
                        Some("Shot at dusk".to_owned()),
                        vec!["landscape".to_owned(), "golden hour".to_owned()],
                    )),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.facets.keywords.contains(&"landscape".to_owned()));
            assert!(app.facets.keywords.contains(&"golden hour".to_owned()));
            let saved_a = load_sidecar(&a);
            assert_eq!(saved_a.curation.title.as_deref(), Some("Alpine Glow"));
            assert_eq!(saved_a.curation.caption.as_deref(), Some("Shot at dusk"));
            assert_eq!(
                saved_a.curation.keywords,
                vec!["landscape".to_owned(), "golden hour".to_owned()]
            );

            // Filter by keyword facet
            app.filter.keyword = Some("landscape".to_owned());
            app.library_action(
                LibraryAction {
                    filter_changed: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 1);
            assert_eq!(app.entries[0].path, a);
            app.filter.keyword = None;
            app.filter_entries();

            // Rate `a` 5 stars and verify the seeded "5 Stars" smart collection scope matches it
            app.curate(Some(&a), |c| {
                c.rating = 5;
                c.flag = PickFlag::Picked;
            });
            let five_star_sc = app
                .smart_collections
                .iter()
                .find(|s| s.rule.min_rating == 5)
                .expect("seeded 5-star smart collection")
                .id;
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::SmartCollection(five_star_sc)),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 1);
            assert_eq!(app.entries[0].path, a);

            // Return to folder scope, multi-select `a` & `b`, stack them, and test collapse/expand
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::Folder(folder.to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            app.library_action(
                LibraryAction {
                    click_photo: Some((a.clone(), false, false)),
                    ..Default::default()
                },
                &ctx,
            );
            app.library_action(
                LibraryAction {
                    click_photo: Some((b.clone(), true, false)),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.selected_paths.len(), 2);

            app.library_action(
                LibraryAction {
                    stack_selected: true,
                    ..Default::default()
                },
                &ctx,
            );
            // Collapsed by default: 3 photos with a 2-photo stack => 2 visible grid items
            assert_eq!(app.entries.len(), 2);
            let stack_id = app.entries[0].stack_id.expect("stack_id assigned");
            assert_eq!(app.entries[0].stack_count, 2);

            // Expand stack -> all 3 items visible
            app.library_action(
                LibraryAction {
                    toggle_stack_expand: Some(stack_id),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 3);

            // Collapse again
            app.library_action(
                LibraryAction {
                    toggle_stack_expand: Some(stack_id),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 2);
        });
    }

    #[test]
    fn user_preset_save_delete_and_xmp_import_workflow() {
        test_app("presets_workflow", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("shot.jpg");
            std::fs::write(&photo, []).unwrap();
            app.open(folder.to_owned(), &ctx);
            app.mode = WorkspaceMode::Develop;

            let initial_count = app.develop_state.presets.len();
            assert!(initial_count >= 5);

            // Customize recipe and save a user preset via DevelopPanelOutput
            app.recipe.exposure = 0.85;
            app.recipe.contrast = 24.0;
            app.recipe.vibrance = 18.0;
            app.panel_action(
                DevelopPanelOutput {
                    save_user_preset: Some(("Warm Dusk".to_owned(), "My Looks".to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.error.is_none());
            assert_eq!(app.develop_state.presets.len(), initial_count + 1);
            let saved = app
                .develop_state
                .presets
                .iter()
                .find(|p| p.name == "Warm Dusk")
                .expect("saved user preset")
                .clone();
            assert!(!saved.built_in);
            assert_eq!(saved.category, "My Looks");
            assert!((saved.recipe.exposure - 0.85).abs() < 1e-4);

            // Import an XMP develop preset via helper
            let xmp_path = folder.join("Cine_Mood.xmp");
            let xmp_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:Name="Cine Mood"
   crs:Group="Cinema"
   crs:Exposure2012="+0.50"
   crs:Contrast2012="+30"
   crs:Clarity2012="+15"
   crs:GrainAmount="20"/>
 </rdf:RDF>
</x:xmpmeta>"#;
            std::fs::write(&xmp_path, xmp_xml).unwrap();

            app.import_xmp_preset_from_path(&xmp_path);
            assert!(app.error.is_none());
            assert_eq!(app.develop_state.presets.len(), initial_count + 2);
            let imported = app
                .develop_state
                .presets
                .iter()
                .find(|p| p.name == "Cine Mood")
                .expect("imported XMP preset")
                .clone();
            assert_eq!(imported.category, "Cinema");
            assert!((imported.recipe.exposure - 0.50).abs() < 1e-4);
            assert!((imported.recipe.contrast - 30.0).abs() < 1e-4);

            // Apply imported preset to a neutral recipe and verify changes
            app.recipe = EditRecipe::default();
            imported.apply_to(&mut app.recipe);
            assert!((app.recipe.exposure - 0.50).abs() < 1e-4);
            assert!((app.recipe.clarity - 15.0).abs() < 1e-4);
            assert!((app.recipe.effects.grain_amount - 20.0).abs() < 1e-4);

            // Delete both user presets
            app.panel_action(
                DevelopPanelOutput {
                    delete_user_preset: Some(saved.id),
                    ..Default::default()
                },
                &ctx,
            );
            app.panel_action(
                DevelopPanelOutput {
                    delete_user_preset: Some(imported.id),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.develop_state.presets.len(), initial_count);
        });
    }

    #[test]
    fn multi_select_copy_paste_survey_and_batch_rename_workflow() {
        test_app("batch_workflow", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("IMG_001.jpg");
            let p2 = folder.join("IMG_002.jpg");
            let p3 = folder.join("IMG_003.jpg");
            for p in [&p1, &p2, &p3] {
                std::fs::write(p, b"jpg").unwrap();
            }

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.entries.len(), 3);

            // Create album containing all 3 photos to verify batch rename preserves album links
            app.library_action(
                LibraryAction {
                    create_album: Some("Trip".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            let album_id = app.albums[0].id;
            app.library_action(
                LibraryAction {
                    add_to_album: Some((album_id, vec![p1.clone(), p2.clone(), p3.clone()])),
                    ..Default::default()
                },
                &ctx,
            );

            // Edit p1: change exposure + straighten, then selective Copy (light only, no geometry)
            app.select(Some(p1.clone()), &ctx);
            app.recipe.exposure = 1.25;
            app.recipe.geometry.straighten_deg = 3.5;
            app.commit();

            let light_only = CopySyncMask {
                light: true,
                ..CopySyncMask::all_disabled()
            };
            app.handle_copy_paste_action(CopyPasteAction::Copy(light_only));

            // Shift-select p1..=p3 and paste selective mask to all selected photos
            app.library_action(
                LibraryAction {
                    click_photo: Some((p1.clone(), false, false)),
                    ..Default::default()
                },
                &ctx,
            );
            app.library_action(
                LibraryAction {
                    click_photo: Some((p3.clone(), false, true)),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.selected_paths.len(), 3);

            app.handle_copy_paste_action(CopyPasteAction::Paste(light_only));
            for p in [&p2, &p3] {
                let sc = load_sidecar(p);
                assert!((sc.active_recipe().exposure - 1.25).abs() < 1e-4);
                assert!((sc.active_recipe().geometry.straighten_deg).abs() < 1e-4);
            }

            // Enter Survey mode with the 3 selected photos and dismiss p2
            app.library_action(
                LibraryAction {
                    open_survey_mode: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.mode, WorkspaceMode::Survey);
            assert_eq!(app.survey_paths, vec![p1.clone(), p2.clone(), p3.clone()]);
            app.library_action(
                LibraryAction {
                    remove_from_survey: Some(p2.clone()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.survey_paths, vec![p1.clone(), p3.clone()]);

            // Batch Rename all 3 selected photos and verify disk paths, selection, survey, & album
            app.mode = WorkspaceMode::Library;
            let targets = app.batch_rename_targets();
            assert_eq!(targets.len(), 3);
            let previews = rawr_catalog::preview_batch_rename(&targets, "Tokyo_{seq:04}", 1);
            assert!(previews.iter().all(|p| !p.conflict));
            app.execute_batch_rename_previews(&previews);
            assert!(app.error.is_none());

            let r1 = folder.join("Tokyo_0001.jpg");
            let r2 = folder.join("Tokyo_0002.jpg");
            let r3 = folder.join("Tokyo_0003.jpg");
            assert!(r1.exists() && r2.exists() && r3.exists());
            assert!(!p1.exists() && !p2.exists() && !p3.exists());
            assert_eq!(app.survey_paths, vec![r1.clone(), r3.clone()]);
            assert!(app.selected_paths.contains(&r1));
            assert!(app.selected_paths.contains(&r2));
            assert!(app.selected_paths.contains(&r3));

            // Album membership preserved across rename
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::Album(album_id)),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 3);
            assert!(app.entries.iter().any(|e| e.path == r1));
            assert!(app.entries.iter().any(|e| e.path == r3));
        });
    }

    #[test]
    fn speed_edit_scroll_adjusts_and_commits_on_key_release() {
        test_app("speed_edit", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("shot.jpg");
            std::fs::write(&photo, []).unwrap();
            app.open(folder.to_owned(), &ctx);
            app.mode = WorkspaceMode::Develop;
            app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
            let canvas_pos = egui::pos2(300., 300.);

            let run_frame = |app: &mut RawrApp, events: Vec<Event>| {
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                    events,
                    ..Default::default()
                };
                ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
            };

            let key_ev = |key: Key, pressed: bool| Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            };
            let wheel_ev = |dy: f32| Event::MouseWheel {
                unit: egui::MouseWheelUnit::Line,
                delta: vec2(0.0, dy),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Wheel,
                modifiers: Modifiers::NONE,
            };

            // Prime layout and hover over Develop canvas.
            run_frame(app, vec![Event::PointerMoved(canvas_pos)]);
            assert!(!app.history.can_undo());

            // Hold E and scroll +3 steps -> +0.30 EV, not committed until key release.
            run_frame(
                app,
                vec![
                    Event::PointerMoved(canvas_pos),
                    key_ev(Key::E, true),
                    wheel_ev(3.0),
                ],
            );
            assert!((app.recipe.exposure - 0.30).abs() < 1e-4);
            assert!(app.canvas.suppress_scroll_zoom);
            assert!(
                app.speed_edit
                    .toast_text
                    .as_deref()
                    .is_some_and(|t| t.contains("Exposure") && t.contains("+0.30 EV"))
            );
            assert!(!app.history.can_undo());

            // Release E -> commits single undo entry + persists sidecar.
            run_frame(
                app,
                vec![Event::PointerMoved(canvas_pos), key_ev(Key::E, false)],
            );
            assert!(!app.canvas.suppress_scroll_zoom);
            assert!(app.history.can_undo());
            assert!((load_sidecar(&photo).active_recipe().exposure - 0.30).abs() < 1e-4);

            // Test W (Temperature), T (Contrast), H (Highlights), S (Shadows) + clamping.
            for (key, steps, check) in [
                (
                    Key::W,
                    2.0,
                    (|r: &EditRecipe| (r.temperature - 8.0).abs() < 1e-4)
                        as fn(&EditRecipe) -> bool,
                ),
                (Key::T, -3.0, |r: &EditRecipe| {
                    (r.contrast + 12.0).abs() < 1e-4
                }),
                (Key::H, 4.0, |r: &EditRecipe| {
                    (r.highlights - 20.0).abs() < 1e-4
                }),
                (Key::S, 30.0, |r: &EditRecipe| {
                    (r.shadows - 100.0).abs() < 1e-4
                }),
            ] {
                run_frame(
                    app,
                    vec![
                        Event::PointerMoved(canvas_pos),
                        key_ev(key, true),
                        wheel_ev(steps),
                    ],
                );
                assert!(check(&app.recipe), "speed edit failed for {key:?}");
                run_frame(
                    app,
                    vec![Event::PointerMoved(canvas_pos), key_ev(key, false)],
                );
            }
        });
    }

    #[test]
    fn ai_raster_mask_inserts_into_recipe_selects_and_commits() {
        test_app("ai_mask", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("landscape.jpg");
            std::fs::write(&photo, []).unwrap();
            app.open(folder.to_owned(), &ctx);
            app.mode = WorkspaceMode::Develop;

            let generated = GeneratedMask {
                target: AiMaskTarget::Sky,
                width: 16,
                height: 12,
                alpha_r8: vec![200u8; 16 * 12],
                engine_label: "Test".to_owned(),
                elapsed_ms: 1.0,
            };
            app.apply_generated_ai_mask(generated, None);

            assert_eq!(app.recipe.masks.len(), 1);
            assert_eq!(app.recipe.masks[0].name, "AI Sky");
            assert_eq!(app.develop_state.selected_mask, Some(0));
            assert_eq!(app.overlays.selected_mask_overlay, Some(0));
            assert!(app.history.can_undo());
            assert!(matches!(
                app.recipe.masks[0].sub_masks[0],
                rawr_core::SubMask::Raster {
                    width: 16,
                    height: 12,
                    op: MaskCombineOp::Add,
                    ..
                }
            ));
            let saved = load_sidecar(&photo);
            assert_eq!(saved.active_recipe().masks.len(), 1);
            assert_eq!(saved.active_recipe().masks[0].name, "AI Sky");
        });
    }

    #[test]
    fn people_mask_status_localizes_the_part_and_person_number() {
        crate::i18n::select(Some("ja"));
        let label = RawrApp::people_mask_label(PeopleMaskPart::FaceSkin, Some(1));
        assert!(label.contains("顔の肌"));
        assert!(label.contains(&tr_format!("Person {0}", 2)));
        assert_eq!(
            RawrApp::people_mask_label(PeopleMaskPart::FaceSkin, None),
            "顔の肌"
        );
        crate::i18n::select(Some("en"));
    }

    #[test]
    fn localized_proof_badge_includes_the_gamut_warning_and_keeps_profile_name() {
        test_app("proof_locale", |app, _| {
            crate::i18n::select(Some("ja"));
            app.soft_proof_target = SoftProofTarget::CustomIcc("Photo {1}.icc".into());
            app.soft_proof_simulate_paper_ink = true;
            app.gamut_warning = true;
            let badge = app.proof_badge_text().unwrap();
            assert!(badge.contains("Photo {1}.icc"));
            assert!(badge.contains(tr("  |  PAPER & INK")));
            assert!(badge.contains(tr("GAMUT WARNING")));
            assert!(!badge.contains("SOFT PROOF"));
        });
    }

    #[test]
    fn soft_proof_and_gamut_warning_state_transitions() {
        test_app("soft_proof", |app, _| {
            assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
            assert!(!app.gamut_warning);
            assert!(app.proof_badge_text().is_none());

            // Enable Adobe RGB soft proofing
            app.set_soft_proof_space(Some(OutputColorSpace::AdobeRgb));
            assert_eq!(
                app.soft_proof_target,
                SoftProofTarget::Space(OutputColorSpace::AdobeRgb)
            );
            assert!(!app.gamut_warning);
            assert_eq!(
                app.proof_badge_text().as_deref(),
                Some("SOFT PROOF: Adobe RGB")
            );

            // Toggle Gamut Warning on via Shift+S path
            app.set_gamut_warning(true);
            assert!(app.gamut_warning);
            assert_eq!(
                app.proof_badge_text().as_deref(),
                Some("SOFT PROOF: Adobe RGB  \u{b7}  GAMUT WARNING")
            );

            // Turn Soft Proof off -> clears Gamut Warning as well
            app.set_soft_proof_space(None);
            assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
            assert!(!app.gamut_warning);
            assert!(app.proof_badge_text().is_none());

            // Enabling Gamut Warning from Off auto-enables sRGB soft proof
            app.set_gamut_warning(true);
            assert_eq!(
                app.soft_proof_target,
                SoftProofTarget::Space(OutputColorSpace::Srgb)
            );
            assert!(app.gamut_warning);
            assert_eq!(
                app.proof_badge_text().as_deref(),
                Some("SOFT PROOF: sRGB  \u{b7}  GAMUT WARNING")
            );
        });
    }

    #[test]
    fn model_download_queue_deduplicates_and_rechecks_installed_files() {
        test_app("model_queue", |app, _| {
            use ModelDownloadTarget::{Catalog, Denoise, Face};
            let ctx = Context::default();
            let dir = app.develop_state.model_manager.models_dir.clone();
            std::fs::create_dir_all(&dir).unwrap();
            let installed = Catalog(AiModelKind::SkySegmentation, ModelTier::Standard);
            std::fs::write(dir.join(installed.default_filename()), [1]).unwrap();
            let active = Catalog(AiModelKind::NeuralDenoise, ModelTier::Standard);
            let (tx, rx) = mpsc::channel();
            app.pending_download = Some(PendingModelDownload {
                target: active,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                rx,
            });
            let denoise = Denoise(DenoiseModelId::RawForgeTreeNet);
            let face = Face(FaceModelId::YuNetDetector);
            let portrait = Catalog(AiModelKind::PeopleSegment, ModelTier::Standard);
            app.start_model_downloads(
                vec![
                    installed,
                    active,
                    Denoise(DenoiseModelId::ScunetPsnr),
                    Denoise(DenoiseModelId::Auto),
                    Denoise(DenoiseModelId::BuiltinNlm),
                    denoise,
                    face,
                    portrait,
                    Catalog(AiModelKind::PeopleSegment, ModelTier::NvidiaCuda),
                ],
                &ctx,
            );
            app.start_model_downloads(vec![face, denoise], &ctx);
            assert_eq!(app.pending_download_queue, [denoise, face, portrait]);

            // Simulate files installed externally while the first worker was busy.
            for target in [active, denoise, face, portrait] {
                std::fs::write(dir.join(target.default_filename()), [1]).unwrap();
            }
            let path = dir.join(active.default_filename());
            tx.send(ModelDownloadMsg::Done(Ok(path))).unwrap();
            app.poll(&ctx);
            assert!(app.pending_download_queue.is_empty());
            assert!(app.pending_download.is_none());
            assert!(app.pending_face_download.is_none());
            assert!(app.model_download_error.is_none());
        });
    }

    #[test]
    fn model_download_queue_stops_on_face_failure_and_cancellation() {
        test_app("model_queue_stop", |app, _| {
            let ctx = Context::default();
            let (tx, rx) = mpsc::channel();
            let id = FaceModelId::YuNetDetector;
            app.pending_face_download = Some(PendingFaceDownload {
                id,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                rx,
            });
            app.start_download_all_mask_models(ModelTier::Standard, &ctx);
            assert_eq!(app.pending_download_queue.len(), 6);
            tx.send(FaceDownloadMsg::Done(Err(AiError::Http("offline".into()))))
                .unwrap();
            app.poll(&ctx);
            assert!(app.pending_face_download.is_none());
            assert!(app.pending_download_queue.is_empty());
            assert!(
                app.model_download_error
                    .as_deref()
                    .is_some_and(|s| s.contains("YuNet") && s.contains("offline"))
            );

            let (tx, rx) = mpsc::channel();
            let cancel_flag = Arc::new(AtomicBool::new(false));
            app.pending_face_download = Some(PendingFaceDownload {
                id,
                cancel_flag: Arc::clone(&cancel_flag),
                rx,
            });
            app.start_download_all_mask_models(ModelTier::Standard, &ctx);
            app.cancel_model_downloads();
            assert!(cancel_flag.load(Ordering::Acquire));
            assert!(app.pending_download_queue.is_empty());
            tx.send(FaceDownloadMsg::Done(Err(AiError::Cancelled)))
                .unwrap();
            app.poll(&ctx);
            assert!(app.pending_face_download.is_none());
            assert!(app.people_state.face_download_status.is_none());
            assert!(app.pending_download.is_none());
        });
    }

    #[test]
    fn onnx_model_import_delete_and_ui_status_wiring() {
        assert!(detect_nvidia_gpu(0x10DE, "Generic Adapter"));
        assert!(detect_nvidia_gpu(0, "NVIDIA GeForce RTX 5070 Ti"));
        assert!(!detect_nvidia_gpu(0x1002, "AMD Radeon RX 7900 XTX"));

        test_app("onnx_models", |app, folder| {
            let models_dir = folder.join("models");
            app.develop_state.model_manager = ModelManager::new(models_dir);
            app.mode = WorkspaceMode::Develop;
            app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));

            assert!(
                !app.develop_state
                    .model_manager
                    .is_installed(AiModelKind::NeuralDenoise)
            );
            assert!(app.develop_state.active_download.is_none());

            // Empty file import fails cleanly into `app.error`.
            let empty_file = folder.join("empty.onnx");
            std::fs::write(&empty_file, []).unwrap();
            app.import_local_model_from_path(
                AiModelKind::NeuralDenoise,
                ModelTier::Standard,
                &empty_file,
            );
            assert!(app.error.is_some());
            assert!(
                !app.develop_state
                    .model_manager
                    .is_installed(AiModelKind::NeuralDenoise)
            );

            // Non-empty model file imports cleanly into Standard tier and updates status banner.
            let dummy_payload = vec![0xABu8; 4096];
            let local_onnx = folder.join("custom_scunet.onnx");
            std::fs::write(&local_onnx, &dummy_payload).unwrap();
            app.import_local_model_from_path(
                AiModelKind::NeuralDenoise,
                ModelTier::Standard,
                &local_onnx,
            );
            assert!(app.error.is_none());
            assert!(
                app.develop_state
                    .model_manager
                    .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::Standard)
            );
            assert_eq!(
                app.develop_state
                    .model_manager
                    .installed_size_bytes_for_tier(AiModelKind::NeuralDenoise, ModelTier::Standard),
                Some(dummy_payload.len() as u64)
            );
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("SCUNet-PSNR"))
            );

            // Also import an HQ NvidiaCuda model (NAFNet-SIDD-width64) and verify tier resolution.
            app.import_local_model_from_path(
                AiModelKind::NeuralDenoise,
                ModelTier::NvidiaCuda,
                &local_onnx,
            );
            assert!(
                app.develop_state
                    .model_manager
                    .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda)
            );
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("NAFNet-SIDD-width64"))
            );

            // Verify Masks tab with expanded ONNX Models drawer, NVIDIA tier switcher, live download
            // progress bar scoped by (kind, tier), and status banner fit cleanly at 1280x800.
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            app.develop_state.is_nvidia_gpu = true;
            app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
            app.develop_state.active_tab = DevelopTab::Masks;
            app.develop_state.open_onnx_drawer_once = true;
            app.develop_state.active_download = Some(DownloadProgress {
                kind: AiModelKind::SkySegmentation,
                tier: ModelTier::NvidiaCuda,
                denoise_model: None,
                bytes_downloaded: 1_572_864,
                total_bytes: Some(4_194_304),
            });
            let frame = || RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                ..Default::default()
            };
            ctx.run_ui(frame(), |ui| app.frame(ui))
                .textures_delta
                .clear();
            let mut output = ctx.run_ui(frame(), |ui| app.frame(ui));
            output.textures_delta.clear();
            let mut text_rects: Vec<(Rect, String, Color32)> = Vec::new();
            let mut saw_progress = false;
            let mut saw_onnx_badge = false;
            let mut saw_nvidia_hint = false;
            let mut saw_birefnet = false;
            for shape in output.shapes {
                if let Shape::Text(text) = shape.shape {
                    let rect = text.galley.rect.translate(text.pos.to_vec2());
                    if !shape.clip_rect.intersects(rect) {
                        continue;
                    }
                    let label = text.galley.text();
                    if label.is_empty() {
                        continue;
                    }
                    if label.contains("1.5 / 4.0 MB") {
                        saw_progress = true;
                    }
                    if label == "ONNX GPU Ready" || label == "Installed" {
                        saw_onnx_badge = true;
                    }
                    if label.contains("NVIDIA GPU detected") {
                        saw_nvidia_hint = true;
                    }
                    if label.contains("BEN2 (FP16)") {
                        saw_birefnet = true;
                    }
                    for (other, title, color) in &text_rects {
                        if is_matching_shadow(rect, label, *other, title, *color) {
                            continue;
                        }
                        assert!(
                            !rect.shrink(1.).intersects(other.shrink(1.)),
                            "Overlapping ONNX drawer labels {label} and {title} at {rect:?} and {other:?}"
                        );
                    }
                    text_rects.push((rect, label.to_owned(), text.fallback_color));
                    assert!(
                        rect.left() >= shape.clip_rect.left() - 1.
                            && rect.right() <= shape.clip_rect.right() + 1.,
                        "Clipped ONNX drawer label {label:?} at {rect:?} vs clip {:?}",
                        shape.clip_rect
                    );
                }
            }
            assert!(
                saw_progress,
                "expected live download progress text in ONNX drawer"
            );
            assert!(
                saw_onnx_badge,
                "expected installed ONNX status badge in drawer"
            );
            assert!(
                saw_nvidia_hint,
                "expected NVIDIA GPU detected hint in drawer"
            );
            assert!(
                saw_birefnet,
                "expected BEN2 (FP16) card when NvidiaCuda tier is active"
            );

            // Delete removes installed weights in both tiers and updates status banner cleanly.
            app.develop_state.active_download = None;
            app.delete_ai_model(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda);
            assert!(app.error.is_none());
            assert!(
                !app.develop_state
                    .model_manager
                    .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda)
            );
            app.delete_ai_model(AiModelKind::NeuralDenoise, ModelTier::Standard);
            assert!(app.error.is_none());
            assert!(
                !app.develop_state
                    .model_manager
                    .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::Standard)
            );
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Removed") && s.contains("Built-in Fallback"))
            );
        });
    }

    #[test]
    #[ignore]
    fn capture_offscreen_screenshots() {
        use rawr_gpu::wgpu;
        let out_dir = PathBuf::from(std::env::var("RAWR_SHOTS_DIR").unwrap_or_else(|_| {
            std::env::temp_dir()
                .join("rawr_shots")
                .to_string_lossy()
                .into_owned()
        }));
        let demo_dir = PathBuf::from(std::env::var("RAWR_DEMO_DIR").unwrap_or_else(|_| {
            out_dir
                .parent()
                .unwrap_or(Path::new("."))
                .join("demo_shoot")
                .to_string_lossy()
                .into_owned()
        }));
        std::fs::create_dir_all(&out_dir).unwrap();

        let width: u32 = 1440;
        let height: u32 = 900;
        let wgpu_cfg = egui_wgpu::WgpuConfiguration::default();
        let instance = pollster::block_on(wgpu_cfg.wgpu_setup.new_instance());
        let render_state = pollster::block_on(egui_wgpu::RenderState::create(
            &wgpu_cfg,
            &instance,
            None,
            egui_wgpu::RendererOptions::default(),
        ))
        .expect("headless RenderState");

        let info = render_state.adapter.get_info();
        let is_nvidia = detect_nvidia_gpu(info.vendor, &info.name);
        let adapter_label = format!("{} ({:?})", info.name, info.backend);
        let pipeline = RawrGpuPipeline::new(
            &render_state.device,
            render_state.target_format,
            adapter_label,
        );
        render_state
            .renderer
            .write()
            .callback_resources
            .insert(pipeline);

        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);

        let cache_dir = out_dir.join("_cache");
        let work_demo = out_dir.join("_demo_work");
        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::remove_dir_all(&work_demo);
        std::fs::create_dir_all(&work_demo).unwrap();
        for entry in std::fs::read_dir(&demo_dir)
            .expect("missing demo_shoot dir")
            .flatten()
        {
            let src = entry.path();
            if src.is_file() {
                let dst = work_demo.join(entry.file_name());
                std::fs::copy(&src, &dst).unwrap();
            }
        }

        let catalog = CatalogService::new(&cache_dir).unwrap();
        let mut app = RawrApp::with_catalog(catalog, Some(render_state.clone()));
        app.presets_dir = out_dir.join("_presets");
        app.reload_presets();
        app.develop_state.is_nvidia_gpu = is_nvidia;
        if is_nvidia {
            app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
        }

        let target_tex = render_state
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rawr_screenshot_target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: render_state.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut sim_time = 1.0_f64;
        let mut render_and_save = |app: &mut RawrApp, file_name: &str, warmup_frames: usize| {
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [width, height],
                pixels_per_point: 1.0,
            };
            for _ in 0..warmup_frames {
                sim_time += 0.15;
                let raw_input = RawInput {
                    time: Some(sim_time),
                    screen_rect: Some(Rect::from_min_size(
                        Pos2::ZERO,
                        vec2(width as f32, height as f32),
                    )),
                    ..Default::default()
                };
                let mut full_output = ctx.run_ui(raw_input, |ui| app.frame(ui));
                let tris = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

                // Ensure GPU histogram finishes so the histogram graph is populated
                {
                    let mut renderer = render_state.renderer.write();
                    if let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() {
                        p.poll_histogram(&render_state.device, true);
                    }
                    for (id, deltas) in &full_output.textures_delta.set {
                        for delta in deltas {
                            renderer.update_texture(
                                &render_state.device,
                                &render_state.queue,
                                *id,
                                delta,
                            );
                        }
                    }
                }

                let mut encoder =
                    render_state
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("rawr_shot_encoder"),
                        });
                let extra_cmds = {
                    let mut renderer = render_state.renderer.write();
                    renderer.update_buffers(
                        &render_state.device,
                        &render_state.queue,
                        &mut encoder,
                        &tris,
                        &screen,
                    )
                };
                {
                    let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rawr_shot_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.067,
                                    g: 0.067,
                                    b: 0.075,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    let mut rpass = rpass.forget_lifetime();
                    let renderer = render_state.renderer.read();
                    renderer.render(&mut rpass, &tris, &screen);
                }
                let mut submits = extra_cmds;
                submits.push(encoder.finish());
                render_state.queue.submit(submits);

                {
                    let mut renderer = render_state.renderer.write();
                    for id in &full_output.textures_delta.free {
                        renderer.free_texture(id);
                    }
                }
                full_output.textures_delta.clear();
            }

            // Copy offscreen target texture -> CPU PNG
            let unpadded_bpr = width * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let staging = render_state.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rawr_shot_readback"),
                size: u64::from(padded_bpr) * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut copy_enc =
                render_state
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rawr_shot_copy"),
                    });
            copy_enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            render_state.queue.submit(Some(copy_enc.finish()));

            let ready = Arc::new(AtomicBool::new(false));
            let ready_c = Arc::clone(&ready);
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        ready_c.store(true, Ordering::Release);
                    }
                });
            let _ = render_state.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            assert!(ready.load(Ordering::Acquire), "screenshot map failed");

            let view = staging.slice(..).get_mapped_range().unwrap();
            let mut rgba = Vec::with_capacity((width * height * 4) as usize);
            let is_bgra = matches!(
                render_state.target_format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            );
            for y in 0..height as usize {
                let row =
                    &view[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
                let (pixels, _) = row.as_chunks::<4>();
                if is_bgra {
                    for &[b, g, r, _] in pixels {
                        rgba.extend_from_slice(&[r, g, b, 255]);
                    }
                } else {
                    for &[r, g, b, _] in pixels {
                        rgba.extend_from_slice(&[r, g, b, 255]);
                    }
                }
            }
            drop(view);
            staging.unmap();

            let path = out_dir.join(file_name);
            image::RgbaImage::from_raw(width, height, rgba)
                .unwrap()
                .save(&path)
                .unwrap();
            println!("CAPTURED: {}", path.display());
        };

        // Load isolated copy of demo folder + hero sunset photo
        let hero = work_demo.join("DSC00412_Alpine_Sunset.png");
        assert!(hero.is_file(), "missing demo hero at {:?}", hero);
        app.open(hero.clone(), &ctx);

        // Wait for background decode of hero & thumbnails
        for _ in 0..40 {
            app.poll(&ctx);
            if app.decoded.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(app.decoded.is_some(), "hero photo failed to decode");
        // Warm up thumbnails for filmstrip + library grid
        for entry in &app.entries {
            let _ = app
                .catalog
                .thumbnail_cache()
                .get_or_generate(&entry.path, 384);
            app.thumbs
                .get_or_request(&entry.path, app.catalog.thumbnail_cache(), &ctx);
        }
        std::thread::sleep(Duration::from_millis(300));
        app.thumbs.poll_uploads(&ctx);
        app.render_image(true);

        // Apply an expressive golden-hour grade in distinct history steps so the
        // Left Develop Panel's History & Snapshots sections show a rich studio workflow
        app.sidecar.curation.rating = 5;
        app.sidecar.curation.flag = PickFlag::Picked;
        app.sidecar.curation.color_label = ColorLabel::Red;
        app.recipe.temperature = 28.0;
        app.recipe.tint = 8.0;
        app.commit_with_label("Temp +28, Tint +8");
        app.recipe.exposure = 0.45;
        app.commit();
        app.recipe.contrast = 26.0;
        app.commit();
        app.recipe.highlights = -35.0;
        app.commit();
        app.recipe.shadows = 38.0;
        app.commit();
        app.recipe.clarity = 22.0;
        app.recipe.vibrance = 30.0;
        app.commit_with_label("Clarity +22, Vibrance +30");
        app.recipe.effects.vignette_amount = -18.0;
        app.commit();
        app.sidecar
            .add_snapshot("Golden Hour Master", 1_700_000_000);
        app.persist();
        app.refresh();
        app.render_image(false);

        // 1. Develop View (3-pane studio darkroom layout: Left Navigator/Presets/Snapshots/History,
        //    Center Canvas, Right Histogram/Tool Strip/Basic panel, Bottom Filmstrip Header)
        render_and_save(&mut app, "01_develop_view.png", 4);

        // 2. Develop View - Before / After Split Curtain
        app.canvas.compare = CompareMode::Split;
        render_and_save(&mut app, "02_develop_split.png", 2);
        app.canvas.compare = CompareMode::After;

        // 3. Develop View - Masks Tab + AI Sky Mask Overlay + NVIDIA CUDA ONNX Models Drawer
        app.develop_state.active_tab = DevelopTab::Masks;
        app.develop_state.open_onnx_drawer_once = true;
        let readback = {
            render_state
                .renderer
                .read()
                .callback_resources
                .get::<RawrGpuPipeline>()
                .and_then(|p| {
                    p.readback_after_rgba16_srgb(&render_state.device, &render_state.queue)
                })
        };
        if let Some((w, h, rgba16)) = readback {
            let sky_mask = rawr_ai::generate_semantic_mask_with_models(
                &rgba16,
                w,
                h,
                rawr_ai::AiMaskTarget::Sky,
                AI_MASK_DIM,
                &app.develop_state.model_manager,
            );
            app.recipe.masks.push(rawr_core::LocalMask {
                id: "mask_ai_sky".to_owned(),
                name: "AI Sky".to_owned(),
                enabled: true,
                inverted: false,
                opacity: 1.0,
                sub_masks: vec![sky_mask.into_submask(rawr_core::MaskCombineOp::Add)],
                sub_mask_inverted: Vec::new(),
                raster_feather: 0.0,
                raster_expand: 0.0,
                auto_group: None,
                ai_stale: false,
                base_adjustments: None,
                adjustments: rawr_core::LocalAdjustments {
                    exposure: -0.45,
                    temperature: 14.0,
                    saturation: 18.0,
                    ..Default::default()
                },
            });
            app.develop_state.selected_mask = Some(0);
            app.overlays.selected_mask_overlay = Some(0);
            app.render_image(false);
        }
        render_and_save(&mut app, "03_masks_nvidia_onnx.png", 4);
        app.overlays.selected_mask_overlay = None;
        app.develop_state.active_tab = DevelopTab::Edit;
        app.render_image(false);

        // 4. Library DAM View (Portfolio Picks album, Smart Albums, 2-photo stack,
        //    2 selected photos showing multi-select ribbon, and Keywords & Metadata inspector)
        app.mode = WorkspaceMode::Library;
        let album_id = app.catalog.create_album("Portfolio Picks").unwrap();
        let all_paths: Vec<PathBuf> = app.entries.iter().map(|e| e.path.clone()).collect();
        if all_paths.len() >= 2 {
            let _ = app.catalog.add_photos_to_album(album_id, &all_paths[..2]);
        }
        if all_paths.len() >= 4 {
            let _ = app.catalog.stack_photos(&all_paths[2..4]);
        }
        app.curate(Some(&hero), |c| {
            c.title = Some("Alpine Sunset Glow".to_owned());
            c.caption = Some("Golden hour ridge light captured in the high Alps.".to_owned());
            c.keywords = vec![
                "landscape".to_owned(),
                "sunset".to_owned(),
                "alpine".to_owned(),
            ];
        });
        app.refresh();
        app.selected_paths.clear();
        for p in app.entries.iter().take(2) {
            app.selected_paths.insert(p.path.clone());
        }
        app.show_metadata_panel = true;
        app.status_banner = None;
        for _ in 0..3 {
            app.thumbs.poll_uploads(&ctx);
            std::thread::sleep(Duration::from_millis(80));
        }
        render_and_save(&mut app, "04_library_grid.png", 4);

        // 5. Export Photos Dialog with Text Watermark enabled over Develop View
        app.show_metadata_panel = false;
        app.selected_paths.clear();
        app.selected_paths.insert(hero.clone());
        app.mode = WorkspaceMode::Develop;
        app.export.settings.color_space = OutputColorSpace::DisplayP3;
        app.export.settings.filename_template = "{orig}_{date}_{seq:04}".to_owned();
        app.export.settings.watermark.mode = rawr_export::WatermarkMode::Text;
        app.export.settings.watermark.text = "\u{a9} rawr Studio".to_owned();
        app.open_export(false);
        render_and_save(&mut app, "05_export_dialog.png", 6);
        app.export.open = false;

        // 6. Import Photos Wizard over Library with demo shoot scanned into candidates
        app.mode = WorkspaceMode::Library;
        app.import_dialog
            .open_with_defaults(Some(out_dir.join("_imported_dest")));
        app.import_dialog.options.organization = FolderOrganization::ByDateYmd;
        app.import_dialog.options.target_album_id = Some(album_id);
        app.import_dialog.keywords_input = "alpine, golden hour, portfolio".to_owned();
        app.import_dialog.selected_preset_id =
            app.develop_state.presets.first().map(|p| p.id.clone());
        app.import_dialog.start_scan(work_demo.clone(), ctx.clone());
        for _ in 0..60 {
            app.poll(&ctx);
            if !app.import_dialog.scanning && !app.import_dialog.candidates.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        for c in &app.import_dialog.candidates {
            let _ = app.catalog.thumbnail_cache().get_or_generate(&c.path, 384);
            app.thumbs
                .get_or_request(&c.path, app.catalog.thumbnail_cache(), &ctx);
        }
        std::thread::sleep(Duration::from_millis(150));
        app.thumbs.poll_uploads(&ctx);
        render_and_save(&mut app, "06_import_wizard.png", 5);
        app.import_dialog.open = false;

        // 7. Survey Mode comparing 4 shots side-by-side
        app.survey_paths = all_paths.into_iter().take(4).collect();
        app.set_mode(WorkspaceMode::Survey, &ctx);
        for _ in 0..3 {
            app.thumbs.poll_uploads(&ctx);
            std::thread::sleep(Duration::from_millis(60));
        }
        render_and_save(&mut app, "07_survey_mode.png", 4);

        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::remove_dir_all(&work_demo);
        let _ = std::fs::remove_dir_all(out_dir.join("_presets"));
    }

    #[test]
    fn studio_shortcuts_panels_lights_out_history_jump_and_auto_advance() {
        test_app("studio_poweruser", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("DSC_001.jpg");
            let p2 = folder.join("DSC_002.jpg");
            let p3 = folder.join("DSC_003.jpg");
            for p in [&p1, &p2, &p3] {
                std::fs::write(p, b"jpg").unwrap();
            }
            app.open(folder.to_owned(), &ctx);
            app.mode = WorkspaceMode::Develop;
            app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));

            let send_key = |app: &mut RawrApp, key: Key, modifiers: Modifiers| {
                let press = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                    events: vec![Event::Key {
                        key,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers,
                    }],
                    ..Default::default()
                };
                ctx.run_ui(press, |ui| app.shortcuts(ui.ctx()))
                    .textures_delta
                    .clear();
                let release = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                    events: vec![Event::Key {
                        key,
                        physical_key: None,
                        pressed: false,
                        repeat: false,
                        modifiers: Modifiers::NONE,
                    }],
                    ..Default::default()
                };
                ctx.run_ui(release, |ui| app.shortcuts(ui.ctx()))
                    .textures_delta
                    .clear();
            };

            // F5-F8 individual panel toggles
            assert!(
                app.show_top_bar
                    && app.show_filmstrip
                    && app.show_left_panel
                    && app.show_right_panel
            );
            send_key(app, Key::F5, Modifiers::NONE);
            assert!(!app.show_top_bar);
            send_key(app, Key::F5, Modifiers::NONE);
            assert!(app.show_top_bar);

            send_key(app, Key::F6, Modifiers::NONE);
            assert!(!app.show_filmstrip);
            send_key(app, Key::F6, Modifiers::NONE);
            assert!(app.show_filmstrip);

            send_key(app, Key::F7, Modifiers::NONE);
            assert!(!app.show_left_panel);
            // Tab restores both side panels if either is hidden
            send_key(app, Key::Tab, Modifiers::NONE);
            assert!(app.show_left_panel && app.show_right_panel);
            // Tab hides both side panels when both are visible
            send_key(app, Key::Tab, Modifiers::NONE);
            assert!(!app.show_left_panel && !app.show_right_panel);
            send_key(app, Key::Tab, Modifiers::NONE);
            assert!(app.show_left_panel && app.show_right_panel);

            send_key(app, Key::F8, Modifiers::NONE);
            assert!(!app.show_right_panel);
            send_key(app, Key::F8, Modifiers::NONE);
            assert!(app.show_right_panel);

            // Shift+Tab toggles ALL 4 panels
            send_key(app, Key::Tab, Modifiers::SHIFT);
            assert!(
                !app.show_top_bar
                    && !app.show_filmstrip
                    && !app.show_left_panel
                    && !app.show_right_panel
            );
            send_key(app, Key::Tab, Modifiers::SHIFT);
            assert!(
                app.show_top_bar
                    && app.show_filmstrip
                    && app.show_left_panel
                    && app.show_right_panel
            );

            // Lights Out (L) cycles 0 -> 1 -> 2 -> 0
            assert_eq!(app.lights_out, 0);
            send_key(app, Key::L, Modifiers::NONE);
            assert_eq!(app.lights_out, 1);
            send_key(app, Key::L, Modifiers::NONE);
            assert_eq!(app.lights_out, 2);
            send_key(app, Key::L, Modifiers::NONE);
            assert_eq!(app.lights_out, 0);

            // R toggles Crop tool
            send_key(app, Key::R, Modifiers::NONE);
            assert_eq!(app.canvas.tool, ActiveCanvasTool::Crop);
            send_key(app, Key::R, Modifiers::NONE);
            assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);

            // V toggles Black & White and records a labeled history step
            assert!(!app.recipe.bw.enabled);
            send_key(app, Key::V, Modifiers::NONE);
            assert!(app.recipe.bw.enabled);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Black & White")
            );

            // Y toggles Split compare; \ toggles Before/After
            send_key(app, Key::Y, Modifiers::NONE);
            assert_eq!(app.canvas.compare, CompareMode::Split);
            send_key(app, Key::Y, Modifiers::NONE);
            assert_eq!(app.canvas.compare, CompareMode::After);
            send_key(app, Key::Backslash, Modifiers::NONE);
            assert_eq!(app.canvas.compare, CompareMode::Before);
            send_key(app, Key::Backslash, Modifiers::NONE);
            assert_eq!(app.canvas.compare, CompareMode::After);

            // Shift+U triggers Auto Tone with history label "Auto Tone"
            send_key(app, Key::U, Modifiers::SHIFT);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Auto Tone")
            );
            assert!(app.recipe.contrast >= 10.0 && app.recipe.shadows >= 15.0);
            assert_eq!(app.history.entries().len(), app.history_labels.len());

            // Clickable History jump back to index 0 (Initial Open) & forward to Auto Tone
            let auto_idx = app.history.cursor();
            assert!(auto_idx >= 2);
            app.jump_to_history(0);
            assert_eq!(app.history.cursor(), 0);
            assert!(!app.recipe.bw.enabled);
            assert!((app.recipe.exposure).abs() < 1e-4);
            app.jump_to_history(auto_idx);
            assert_eq!(app.history.cursor(), auto_idx);
            assert!(app.recipe.bw.enabled);

            // ? / Ctrl+/ toggles Shortcuts Overlay and Esc closes it
            assert!(!app.shortcuts_overlay.open);
            send_key(app, Key::Slash, Modifiers::SHIFT);
            assert!(app.shortcuts_overlay.open);
            send_key(app, Key::Escape, Modifiers::NONE);
            assert!(!app.shortcuts_overlay.open);
            send_key(app, Key::Slash, Modifiers::COMMAND);
            assert!(app.shortcuts_overlay.open);
            send_key(app, Key::Slash, Modifiers::COMMAND);
            assert!(!app.shortcuts_overlay.open);

            // Auto-Advance culling: Shift+5 rates p1 5 stars and advances to p2
            assert_eq!(app.selected.as_ref(), Some(&p1));
            send_key(app, Key::Num5, Modifiers::SHIFT);
            assert_eq!(load_sidecar(&p1).curation.rating, 5);
            assert_eq!(app.selected.as_ref(), Some(&p2));

            // Enabling auto_advance makes plain P pick p2 and advance to p3
            app.auto_advance = true;
            send_key(app, Key::P, Modifiers::NONE);
            assert_eq!(load_sidecar(&p2).curation.flag, PickFlag::Picked);
            assert_eq!(app.selected.as_ref(), Some(&p3));
        });
    }

    #[test]
    fn library_quick_develop_multi_select_updates_all_selected_sidecars() {
        test_app("quick_develop", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("QD_001.jpg");
            let p2 = folder.join("QD_002.jpg");
            let p3 = folder.join("QD_003.jpg");
            for p in [&p1, &p2, &p3] {
                std::fs::write(p, b"jpg").unwrap();
            }

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.mode, WorkspaceMode::Library);

            // Multi-select p1 and p2 (leave p3 unselected)
            app.library_action(
                LibraryAction {
                    click_photo: Some((p1.clone(), false, false)),
                    ..Default::default()
                },
                &ctx,
            );
            app.library_action(
                LibraryAction {
                    click_photo: Some((p2.clone(), true, false)),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.selected_paths.len(), 2);

            // Exposure +1/3 EV across multi-selection
            app.library_action(
                LibraryAction {
                    quick_develop: Some(QuickDevelopOp::ExposureDelta(1.0 / 3.0)),
                    ..Default::default()
                },
                &ctx,
            );
            assert!((load_sidecar(&p1).active_recipe().exposure - 1.0 / 3.0).abs() < 1e-4);
            assert!((load_sidecar(&p2).active_recipe().exposure - 1.0 / 3.0).abs() < 1e-4);
            assert!((load_sidecar(&p3).active_recipe().exposure).abs() < 1e-4);
            assert!((app.recipe.exposure - 1.0 / 3.0).abs() < 1e-4);
            assert_eq!(app.history.entries().len(), app.history_labels.len());

            // Toggle B&W + Temp nudge across multi-selection
            app.library_action(
                LibraryAction {
                    quick_develop: Some(QuickDevelopOp::ToggleBw),
                    ..Default::default()
                },
                &ctx,
            );
            app.library_action(
                LibraryAction {
                    quick_develop: Some(QuickDevelopOp::TempDelta(12.0)),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(load_sidecar(&p1).active_recipe().bw.enabled);
            assert!(load_sidecar(&p2).active_recipe().bw.enabled);
            assert!((load_sidecar(&p1).active_recipe().temperature - 12.0).abs() < 1e-4);
            assert!((load_sidecar(&p2).active_recipe().temperature - 12.0).abs() < 1e-4);
            assert!(!load_sidecar(&p3).active_recipe().bw.enabled);

            // Auto Tone across multi-selection
            app.library_action(
                LibraryAction {
                    quick_develop: Some(QuickDevelopOp::AutoTone),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(load_sidecar(&p1).active_recipe().contrast >= 10.0);
            assert!(load_sidecar(&p2).active_recipe().contrast >= 10.0);

            // Reset All across multi-selection
            app.library_action(
                LibraryAction {
                    quick_develop: Some(QuickDevelopOp::ResetAll),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(load_sidecar(&p1).active_recipe().is_neutral());
            assert!(load_sidecar(&p2).active_recipe().is_neutral());
            assert!(app.recipe.is_neutral());
        });
    }

    #[test]
    fn quick_start_only_appears_on_an_empty_first_launch() {
        test_app("quick_start_launch", |app, folder| {
            let ctx = Context::default();
            let config = folder.with_file_name("config");
            app.config_dir = Some(config.clone());
            app.start_session(AppPreferences::load(&config), &ctx, None);
            assert!(app.quick_start.open);
            assert_eq!(app.mode, WorkspaceMode::Library);
            app.close_top_modal();
            app.save_preferences();

            app.start_session(AppPreferences::load(&config), &ctx, None);
            assert!(!app.quick_start.open);

            let fresh_config = folder.with_file_name("fresh");
            app.config_dir = Some(fresh_config.clone());
            app.start_session(
                AppPreferences::load(&fresh_config),
                &ctx,
                Some(folder.into()),
            );
            assert!(!app.quick_start.open);
            assert_eq!(app.catalog.active_folder(), Some(folder));
        });
    }

    #[test]
    fn quick_start_opens_the_requested_workspace_or_dialog() {
        test_app("quick_start_actions", |app, _| {
            let ctx = Context::default();
            let launch = |app: &mut RawrApp, action| {
                app.library_action(
                    LibraryAction {
                        open_quick_start: true,
                        ..Default::default()
                    },
                    &ctx,
                );
                assert!(app.quick_start.open);
                app.quick_start_action(action, &ctx);
                assert!(!app.quick_start.open);
            };
            launch(app, QuickStartAction::Import);
            assert!(app.import_dialog.open);
            app.close_top_modal();
            launch(app, QuickStartAction::Shortcuts);
            assert!(app.shortcuts_overlay.open);
            app.close_top_modal();
            launch(app, QuickStartAction::Workspace(WorkspaceMode::Library));
            assert_eq!(app.mode, WorkspaceMode::Library);
            launch(app, QuickStartAction::Sample);
            assert_eq!(app.mode, WorkspaceMode::Develop);
            let start = Instant::now();
            while app.pending.is_some() && start.elapsed() < Duration::from_secs(10) {
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(app.decoded.is_some() && app.selected.is_none());
            launch(app, QuickStartAction::Workspace(WorkspaceMode::Compose));
            assert_eq!(app.mode, WorkspaceMode::Compose);
            launch(app, QuickStartAction::Export);
            assert!(app.export.open);
            assert_eq!(app.export.scope, ExportScope::Current);
        });
    }

    #[test]
    fn quick_start_blocks_background_actions_and_handles_escape_and_drop() {
        use crate::macos_menu::MacMenuCommand;

        #[derive(Debug)]
        struct DroppedFolder(PathBuf);
        impl egui::DroppedFile for DroppedFolder {
            fn path(&self) -> &Path {
                &self.0
            }

            fn bytes(&self) -> Result<Vec<u8>, String> {
                unreachable!("folder drops only need a path")
            }
        }

        test_app("quick_start_modal", |app, folder| {
            let ctx = Context::default();
            let key_input = |key| RawInput {
                events: vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..Default::default()
            };
            app.shortcuts_overlay.open = true;
            app.handle_mac_menu_command(MacMenuCommand::ShowQuickStart, &ctx);
            assert!(!app.quick_start.open);
            app.close_top_modal();
            app.handle_mac_menu_command(MacMenuCommand::ShowQuickStart, &ctx);
            assert!(app.quick_start.open && app.any_modal_open());
            app.handle_mac_menu_command(MacMenuCommand::ToggleShortcuts, &ctx);
            assert!(!app.shortcuts_overlay.open);
            ctx.run_ui(key_input(Key::F5), |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            assert!(app.show_top_bar);
            ctx.run_ui(key_input(Key::Escape), |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            assert!(!app.any_modal_open());

            app.quick_start.show_guide();
            let dropped = RawInput {
                dropped_files: vec![Arc::new(DroppedFolder(folder.into()))],
                ..Default::default()
            };
            ctx.run_ui(dropped, |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            assert!(!app.quick_start.open);
            assert_eq!(app.catalog.active_folder(), Some(folder));
        });
    }

    #[test]
    fn app_preferences_persist_and_restore_across_sessions() {
        let root = std::env::temp_dir().join(format!(
            "rawr_prefs_session_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let folder = root.join("shoot");
        let config_dir = root.join("config");
        let custom_lensfun_dir = root.join("custom_lensfun");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::create_dir_all(&custom_lensfun_dir).unwrap();
        let photo = folder.join("IMG_0100.jpg");
        std::fs::write(&photo, b"jpg").unwrap();

        let ctx = Context::default();

        // Session 1: configure preferences, open folder, drop app (auto-persists on Drop).
        {
            let catalog = CatalogService::new(&root.join("cache_1")).unwrap();
            let mut app = RawrApp::with_catalog(catalog, None);
            app.config_dir = Some(config_dir.clone());
            app.include_subfolders = true;
            app.thumb_size = 256.0;
            app.show_metadata_panel = true;
            app.develop_state.solo_mode = true;
            app.auto_advance = true;
            app.show_left_panel = false;
            app.show_right_panel = false;
            app.show_filmstrip = false;
            app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
            assert!(app.export.apply_preset_by_id("builtin_client_proof_2560"));
            app.prefs.lensfun_dir = Some(custom_lensfun_dir.clone());
            app.open(folder.clone(), &ctx);
            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_fs_rescan.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_fs_rescan.is_none());
        }

        // Verify preferences.json was written inside the temp config dir.
        let loaded_prefs = AppPreferences::load(&config_dir);
        assert_eq!(loaded_prefs.last_folder.as_ref(), Some(&folder));
        assert!(loaded_prefs.include_subfolders);
        assert!((loaded_prefs.thumb_size - 256.0).abs() < 1e-4);
        assert!(loaded_prefs.show_metadata_panel);
        assert!(loaded_prefs.solo_mode);
        assert!(loaded_prefs.auto_advance);
        assert!(!loaded_prefs.show_left_panel);
        assert!(!loaded_prefs.show_right_panel);
        assert!(!loaded_prefs.show_filmstrip);
        assert_eq!(
            loaded_prefs.preferred_ai_tier.as_deref(),
            Some("nvidia_cuda")
        );
        assert_eq!(
            loaded_prefs.default_export_preset_id.as_deref(),
            Some("builtin_client_proof_2560")
        );
        assert_eq!(loaded_prefs.lensfun_dir.as_ref(), Some(&custom_lensfun_dir));

        // Session 2: restore preferences and verify auto-open of last_folder & UI state.
        {
            let catalog = CatalogService::new(&root.join("cache_2")).unwrap();
            let mut app = RawrApp::with_catalog(catalog, None);
            app.config_dir = Some(config_dir.clone());
            app.start_session(loaded_prefs, &ctx, None);
            assert!(!app.quick_start.open);
            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_fs_rescan.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_fs_rescan.is_none());

            assert_eq!(app.catalog.active_folder(), Some(folder.as_path()));
            assert_eq!(app.entries.len(), 1);
            assert!(app.include_subfolders);
            assert!((app.thumb_size - 256.0).abs() < 1e-4);
            assert!(app.show_metadata_panel);
            assert!(app.develop_state.solo_mode);
            assert!(app.auto_advance);
            assert!(!app.show_left_panel);
            assert!(!app.show_right_panel);
            assert!(!app.show_filmstrip);
            assert_eq!(
                app.develop_state.model_manager.preferred_tier,
                ModelTier::NvidiaCuda
            );
            assert_eq!(
                app.export.active_preset_id.as_deref(),
                Some("builtin_client_proof_2560")
            );
            assert_eq!(app.prefs.lensfun_dir.as_ref(), Some(&custom_lensfun_dir));
        }

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn canvas_wb_eyedropper_tat_and_crop_guide_shortcuts() {
        test_app("canvas_tools", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("studio.jpg");
            std::fs::write(&photo, b"jpg").unwrap();
            app.open(folder.to_owned(), &ctx);
            app.mode = WorkspaceMode::Develop;

            // Build a 16x16 headless LinearRec2020F16 image with a strong cool/blue tint
            // (0x2C00 = 0.0625, 0x3A00 = 0.75 in IEEE-754 half float).
            let mut rgba_f16 = Vec::with_capacity(16 * 16 * 4);
            for _ in 0..(16 * 16) {
                rgba_f16.extend_from_slice(&[0x2C00u16, 0x2C00u16, 0x3A00u16, 0x3C00u16]);
            }
            app.decoded = Some(Arc::new(DecodedImage {
                width: 16,
                height: 16,
                pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
                metadata: rawr_core::PhotoMetadata {
                    display_name: "studio.jpg".to_owned(),
                    width: 16,
                    height: 16,
                    ..Default::default()
                },
            }));

            let run_frame = |app: &mut RawrApp, events: Vec<Event>| {
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                    events,
                    ..Default::default()
                };
                ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
            };
            let key_ev = |key: Key, pressed: bool, modifiers: Modifiers| Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            };

            // Tap W (press + release without scrolling) toggles WB Eyedropper
            assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);
            run_frame(app, vec![key_ev(Key::W, true, Modifiers::NONE)]);
            run_frame(app, vec![key_ev(Key::W, false, Modifiers::NONE)]);
            assert_eq!(app.canvas.tool, ActiveCanvasTool::WbEyedropper);

            // Second W tap toggles back to PanZoom
            run_frame(app, vec![key_ev(Key::W, true, Modifiers::NONE)]);
            run_frame(app, vec![key_ev(Key::W, false, Modifiers::NONE)]);
            assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);

            // WB Eyedropper action warms up the blue-tinted image and commits history
            app.handle_canvas_action(CanvasAction::SampleWhiteBalance { uv: [0.5, 0.5] }, &ctx);
            assert!(
                app.recipe.temperature > 15.0,
                "expected positive temperature correction for cool patch, got {}",
                app.recipe.temperature
            );
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("WB Eyedropper")
            );
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("White Balance sampled"))
            );

            // Targeted Adjustment Tool (HSL Saturation) boosts Blue band on this blue image
            app.handle_canvas_action(
                CanvasAction::TargetedDrag {
                    uv: [0.5, 0.5],
                    target: TatTarget::HslSaturation,
                    delta: 20.0,
                    committed: false,
                },
                &ctx,
            );
            assert!(app.tat_drag_rgb.is_some());
            assert!(app.recipe.hsl.saturation[5] > 10.0);
            app.handle_canvas_action(
                CanvasAction::TargetedDrag {
                    uv: [0.5, 0.5],
                    target: TatTarget::HslSaturation,
                    delta: 0.0,
                    committed: true,
                },
                &ctx,
            );
            assert!(app.tat_drag_rgb.is_none());
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Targeted HSL Sat")
            );

            // Targeted Adjustment Tool (Tone Curve) adjusts parametric curve and commits
            app.handle_canvas_action(
                CanvasAction::TargetedDrag {
                    uv: [0.5, 0.5],
                    target: TatTarget::ToneCurve,
                    delta: 18.0,
                    committed: true,
                },
                &ctx,
            );
            let tc = &app.recipe.tone_curve;
            let tc_sum = tc.parametric_shadows
                + tc.parametric_darks
                + tc.parametric_lights
                + tc.parametric_highlights;
            assert!(tc_sum > 10.0, "expected tone curve shift, got {tc_sum}");
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Targeted Tone Curve")
            );

            // R enters Crop tool; Shift+O cycles CropGuideOverlay without toggling mask overlay
            run_frame(app, vec![key_ev(Key::R, true, Modifiers::NONE)]);
            run_frame(app, vec![key_ev(Key::R, false, Modifiers::NONE)]);
            assert_eq!(app.canvas.tool, ActiveCanvasTool::Crop);
            assert_eq!(
                app.canvas.crop_guide,
                canvas::CropGuideOverlay::RuleOfThirds
            );
            run_frame(app, vec![key_ev(Key::O, true, Modifiers::SHIFT)]);
            run_frame(app, vec![key_ev(Key::O, false, Modifiers::SHIFT)]);
            assert_eq!(app.canvas.crop_guide, canvas::CropGuideOverlay::GoldenRatio);
            assert!(app.overlays.selected_mask_overlay.is_none());
        });
    }

    #[test]
    fn export_job_populates_source_metadata_from_sidecar() {
        test_app("export_metadata", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("DSC_0001.jpg");
            let p2 = folder.join("DSC_0002.jpg");
            std::fs::write(&p1, b"jpg").unwrap();
            std::fs::write(&p2, b"jpg").unwrap();
            app.open(folder.to_owned(), &ctx);

            // Populate sidecar curation metadata for both photos
            app.curate(Some(&p1), |c| {
                c.title = Some("Dawn Ridge".to_owned());
                c.caption = Some("First light over the summit".to_owned());
                c.keywords = vec!["mountain".to_owned(), "sunrise".to_owned()];
                c.rating = 5;
            });
            app.curate(Some(&p2), |c| {
                c.title = Some("Valley Mist".to_owned());
                c.caption = Some("Fog rolling through pines".to_owned());
                c.keywords = vec!["forest".to_owned()];
                c.rating = 4;
            });

            // Attach decoded camera EXIF metadata for active photo p1
            let mut decoded = generate_synthetic_bayer_raw(32, 32);
            decoded.metadata.make = "SONY".to_owned();
            decoded.metadata.model = "ILCE-7RM5".to_owned();
            decoded.metadata.lens = Some("FE 24-70mm F2.8 GM II".to_owned());
            decoded.metadata.iso = Some(400);
            decoded.metadata.aperture = Some(2.8);
            decoded.metadata.focal_length_mm = Some(50.0);
            decoded.metadata.shutter_speed = Some("1/500s".to_owned());
            decoded.metadata.capture_date = Some("2026:05:12 06:14:22".to_owned());
            app.decoded = Some(Arc::new(decoded));

            // Current scope uses live decoded EXIF + sidecar curation
            let current_jobs = app.build_export_jobs(ExportScope::Current, "DSC_0001.jpg".into());
            assert_eq!(current_jobs.len(), 1);
            let m1 = current_jobs[0]
                .metadata
                .as_ref()
                .expect("Current export job should populate ExportSourceMetadata");
            assert_eq!(m1.make.as_deref(), Some("SONY"));
            assert_eq!(m1.model.as_deref(), Some("ILCE-7RM5"));
            assert_eq!(m1.lens.as_deref(), Some("FE 24-70mm F2.8 GM II"));
            assert_eq!(m1.iso, Some(400));
            assert_eq!(m1.aperture, Some(2.8));
            assert_eq!(m1.focal_length_mm, Some(50.0));
            assert_eq!(m1.shutter_speed.as_deref(), Some("1/500s"));
            assert_eq!(m1.capture_date.as_deref(), Some("2026:05:12 06:14:22"));
            assert_eq!(m1.title.as_deref(), Some("Dawn Ridge"));
            assert_eq!(m1.caption.as_deref(), Some("First light over the summit"));
            assert_eq!(m1.keywords, vec!["mountain", "sunrise"]);
            assert_eq!(m1.rating, 5);

            // AllFiltered scope populates metadata for every photo from its sidecar
            let all_jobs = app.build_export_jobs(ExportScope::AllFiltered, "DSC_0001.jpg".into());
            assert_eq!(all_jobs.len(), 2);
            let job2 = all_jobs
                .iter()
                .find(|j| j.path.as_ref() == Some(&p2))
                .expect("p2 job");
            let m2 = job2
                .metadata
                .as_ref()
                .expect("Batch export job should populate ExportSourceMetadata");
            assert_eq!(m2.title.as_deref(), Some("Valley Mist"));
            assert_eq!(m2.caption.as_deref(), Some("Fog rolling through pines"));
            assert_eq!(m2.keywords, vec!["forest"]);
            assert_eq!(m2.rating, 4);

            // Selected scope populates metadata for selected photos
            app.selected_paths.insert(p1.clone());
            app.selected_paths.insert(p2.clone());
            let selected_jobs = app.build_export_jobs(ExportScope::Selected, "DSC_0001.jpg".into());
            assert_eq!(selected_jobs.len(), 2);
            assert!(selected_jobs.iter().all(|j| j.metadata.is_some()));
        });
    }

    #[test]
    fn batch_import_xmp_and_lrtemplate_pack_and_preset_amount_scaling() {
        test_app("preset_pack_amount", |app, folder| {
            let ctx = Context::default();
            let pack_dir = folder.join("MyPresetPack");
            let filmic_dir = pack_dir.join("Filmic");
            let vintage_dir = pack_dir.join("Vintage");
            std::fs::create_dir_all(&filmic_dir).unwrap();
            std::fs::create_dir_all(&vintage_dir).unwrap();

            // 1. Modern .xmp preset with Point Curve + 3-Way Color Grading (uses subfolder as category)
            let xmp_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:Name="Golden Curve"
   crs:Exposure2012="+0.80"
   crs:Contrast2012="+20"
   crs:ColorGradeShadowHue="210"
   crs:ColorGradeShadowSat="30"
   crs:ColorGradeMidtoneHue="120"
   crs:ColorGradeMidtoneSat="10"
   crs:ColorGradeHighlightHue="40"
   crs:ColorGradeHighlightSat="20"
   crs:ColorGradeBlending="70"
   crs:ColorGradeBalance="+20">
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 12</rdf:li>
     <rdf:li>128, 154</rdf:li>
     <rdf:li>255, 245</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;
            std::fs::write(filmic_dir.join("Golden_Curve.xmp"), xmp_xml).unwrap();

            // 2. Legacy .lrtemplate preset with Lua Tone Curve + Split Toning
            let lrtemplate_src = r#"s = {
    id = "split-toned-pack-01",
    internalName = "Split Toned",
    title = "Split Toned",
    type = "Develop",
    value = {
        settings = {
            Exposure2012 = -0.40,
            Contrast2012 = 30,
            ToneCurvePV2012 = {
                0, 10,
                128, 112,
                255, 250,
            },
            SplitToningShadowHue = 220,
            SplitToningShadowSaturation = 24,
            SplitToningHighlightHue = 45,
            SplitToningHighlightSaturation = 18,
            SplitToningBalance = -10,
        },
    },
    version = 0,
}"#;
            std::fs::write(vintage_dir.join("Split_Toned.lrtemplate"), lrtemplate_src).unwrap();

            let initial_count = app.develop_state.presets.len();
            app.import_presets_from_paths(std::slice::from_ref(&pack_dir));

            assert!(app.error.is_none(), "unexpected error: {:?}", app.error);
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Imported 2")),
                "status_banner was {:?}",
                app.status_banner
            );
            assert_eq!(app.develop_state.presets.len(), initial_count + 2);

            let xmp_preset = app
                .develop_state
                .presets
                .iter()
                .find(|p| p.name == "Golden Curve")
                .expect("imported XMP preset")
                .clone();
            assert_eq!(xmp_preset.category, "Filmic");
            assert_eq!(xmp_preset.recipe.tone_curve.master_points.len(), 3);
            assert!((xmp_preset.recipe.color_grading.shadows.hue_deg - 210.0).abs() < 1e-3);
            assert!((xmp_preset.recipe.color_grading.shadows.saturation - 30.0).abs() < 1e-3);

            let lr_preset = app
                .develop_state
                .presets
                .iter()
                .find(|p| p.name == "Split Toned")
                .expect("imported lrtemplate preset")
                .clone();
            assert_eq!(lr_preset.category, "Vintage");
            assert_eq!(lr_preset.recipe.tone_curve.master_points.len(), 3);
            assert!((lr_preset.recipe.color_grading.shadows.hue_deg - 220.0).abs() < 1e-3);
            assert!((lr_preset.recipe.color_grading.shadows.saturation - 24.0).abs() < 1e-3);
            assert!((lr_preset.recipe.color_grading.highlights.hue_deg - 45.0).abs() < 1e-3);
            assert!((lr_preset.recipe.color_grading.highlights.saturation - 18.0).abs() < 1e-3);

            // Seed a non-neutral base recipe before applying presets
            app.recipe = EditRecipe::default();
            app.recipe.exposure = 0.25;
            app.recipe.geometry.straighten_deg = 1.5;
            app.commit();

            // Apply XMP preset via Right Presets panel output
            app.panel_action(
                DevelopPanelOutput {
                    apply_preset: Some(xmp_preset.clone()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(
                app.develop_state.active_preset_id.as_deref(),
                Some(xmp_preset.id.as_str())
            );
            assert!((app.develop_state.preset_amount - 1.0).abs() < 1e-6);
            assert!((app.recipe.exposure - 0.80).abs() < 1e-4);
            assert!((app.recipe.contrast - 20.0).abs() < 1e-4);
            assert!((app.recipe.geometry.straighten_deg - 1.5).abs() < 1e-4);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Preset: Golden Curve")
            );

            let orig_mid = xmp_preset.recipe.tone_curve.master_points[1];
            let orig_x = orig_mid[0];
            let orig_y = orig_mid[1];

            // Scale Amount down to 50% (0.5) via Right panel and commit
            app.develop_state.preset_amount = 0.5;
            app.panel_action(
                DevelopPanelOutput {
                    preset_amount_changed: true,
                    preset_amount_committed: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!((app.recipe.exposure - 0.40).abs() < 1e-4);
            assert!((app.recipe.contrast - 10.0).abs() < 1e-4);
            assert!((app.recipe.color_grading.shadows.saturation - 15.0).abs() < 1e-3);
            assert!((app.recipe.color_grading.blending - 60.0).abs() < 1e-3);
            assert!((app.recipe.color_grading.balance - 10.0).abs() < 1e-3);
            let mid_50 = app.recipe.tone_curve.master_points[1];
            let expected_y_50 = (orig_x + (orig_y - orig_x) * 0.5).clamp(0.0, 1.0);
            assert!((mid_50[0] - orig_x).abs() < 1e-4);
            assert!((mid_50[1] - expected_y_50).abs() < 1e-4);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Preset: Golden Curve (50%)")
            );
            assert!(app.active_preset_base.is_some());

            // Scale Amount up to 150% (1.5) via Left panel and commit
            app.develop_state.preset_amount = 1.5;
            app.left_panel_action(DevelopLeftOutput {
                preset_amount_changed: true,
                preset_amount_committed: true,
                ..Default::default()
            });
            assert!((app.recipe.exposure - 1.20).abs() < 1e-4);
            assert!((app.recipe.contrast - 30.0).abs() < 1e-4);
            assert!((app.recipe.color_grading.shadows.saturation - 45.0).abs() < 1e-3);
            assert!((app.recipe.color_grading.blending - 80.0).abs() < 1e-3);
            assert!((app.recipe.color_grading.balance - 30.0).abs() < 1e-3);
            let mid_150 = app.recipe.tone_curve.master_points[1];
            let expected_y_150 = (orig_x + (orig_y - orig_x) * 1.5).clamp(0.0, 1.0);
            assert!((mid_150[0] - orig_x).abs() < 1e-4);
            assert!((mid_150[1] - expected_y_150).abs() < 1e-4);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Preset: Golden Curve (150%)")
            );

            // Live hover preview respects preset_amount
            app.develop_state.preset_amount = 0.5;
            app.develop_state.hover_preview_preset = Some(xmp_preset.clone());
            let hovered =
                preview_recipe(&app.recipe, &app.develop_state, ActiveCanvasTool::PanZoom)
                    .expect("hover preview recipe");
            assert!((hovered.exposure - 0.40).abs() < 1e-4);
            app.develop_state.hover_preview_preset = None;

            // Switching to the .lrtemplate preset resets Amount to 100% and preserves original base
            app.left_panel_action(DevelopLeftOutput {
                apply_preset: Some(lr_preset.clone()),
                ..Default::default()
            });
            assert!((app.develop_state.preset_amount - 1.0).abs() < 1e-6);
            assert_eq!(
                app.develop_state.active_preset_id.as_deref(),
                Some(lr_preset.id.as_str())
            );
            assert!((app.recipe.exposure - (-0.40)).abs() < 1e-4);
            assert!((app.recipe.contrast - 30.0).abs() < 1e-4);
            assert!(
                (app.active_preset_base.as_ref().unwrap().0.exposure - 0.25).abs() < 1e-4,
                "original base recipe should be preserved across preset switches"
            );
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Preset: Split Toned")
            );

            // Committing a non-preset Develop edit clears active_preset_base & active_preset_id
            app.recipe.clarity = 18.0;
            app.commit();
            assert!(app.active_preset_base.is_none());
            assert!(app.develop_state.active_preset_id.is_none());
        });
    }

    #[test]
    fn develop_power_point_color_lens_blur_guided_upright_reference_and_hdr() {
        test_app("develop_power", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("DSC_1001.png");
            let p2 = folder.join("DSC_1002.png");
            let img1 = image::RgbImage::from_fn(64, 64, |x, y| {
                if x < 32 {
                    image::Rgb([220, 60, 40])
                } else if y < 32 {
                    image::Rgb([40, 180, 90])
                } else {
                    image::Rgb([60, 110, 220])
                }
            });
            img1.save(&p1).unwrap();
            img1.save(&p2).unwrap();

            app.open(folder.to_owned(), &ctx);
            app.set_mode(WorkspaceMode::Develop, &ctx);
            // Provide a deterministic decoded image immediately for headless canvas actions
            let decoded = DecodeChain::new().decode_path(&p1).unwrap();
            app.decoded = Some(Arc::new(decoded));

            // 1. Point Color eyedropper samples pixel, appends swatch, selects it, commits history
            app.handle_canvas_action(CanvasAction::PickPointColor { uv: [0.25, 0.25] }, &ctx);
            assert_eq!(app.recipe.point_colors.len(), 1);
            assert_eq!(app.develop_state.selected_point_color, Some(0));
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Add Point Color")
            );
            assert_eq!(load_sidecar(&p1).active_recipe().point_colors.len(), 1);

            // 2. Lens Blur depth map + click-to-focus picker
            let mut depth_alpha = vec![0u8; 32 * 32];
            for y in 0..32 {
                for x in 0..32 {
                    depth_alpha[y * 32 + x] = ((y * 255) / 31) as u8;
                }
            }
            app.apply_lens_blur_depth(GeneratedMask {
                target: AiMaskTarget::Depth,
                width: 32,
                height: 32,
                alpha_r8: depth_alpha,
                engine_label: "TestDepth".to_owned(),
                elapsed_ms: 2.0,
            });
            assert!(app.develop_state.has_lens_blur_depth);
            assert!(app.recipe.lens_blur.enabled);

            app.handle_canvas_action(CanvasAction::PickLensBlurFocus { uv: [0.5, 0.75] }, &ctx);
            assert!((app.recipe.lens_blur.focal_depth - 0.75).abs() < 0.08);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Lens Blur Focus")
            );

            // 3. Guided Upright + Auto Upright
            app.recipe.geometry.upright_guides = vec![rawr_core::UprightGuide::default()];
            app.handle_canvas_action(CanvasAction::SolveGuidedUpright, &ctx);
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Draw 2-4 reference lines along straight architectural edges")
            );
            app.recipe.geometry.upright_guides = vec![
                rawr_core::UprightGuide {
                    start: [0.15, 0.55],
                    end: [0.85, 0.45],
                },
                rawr_core::UprightGuide {
                    start: [0.25, 0.15],
                    end: [0.20, 0.85],
                },
                rawr_core::UprightGuide {
                    start: [0.75, 0.15],
                    end: [0.80, 0.85],
                },
            ];
            app.handle_canvas_action(CanvasAction::SolveGuidedUpright, &ctx);
            assert_eq!(
                app.history_labels.last().map(String::as_str),
                Some("Guided Upright")
            );
            assert!(
                app.recipe.geometry.straighten_deg.abs() > 0.5
                    || app.recipe.geometry.perspective_v.abs() > 0.5
            );

            app.panel_action(
                DevelopPanelOutput {
                    run_auto_upright: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Auto Upright"))
            );

            // 4. HDR Edit mode commits cleanly into sidecar
            app.recipe.hdr_edit = true;
            app.commit_with_label("HDR Edit Mode");
            let saved = load_sidecar(&p1);
            assert!(saved.active_recipe().hdr_edit);

            // 5. Split Reference View toggle via Shift+R and panel action + headless render
            assert!(!app.develop_state.reference_view_active);
            app.panel_action(
                DevelopPanelOutput {
                    toggle_reference_view: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.develop_state.reference_view_active);
            assert_eq!(app.reference_photo.as_ref(), Some(&p2));

            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                ..Default::default()
            };
            ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();

            // Shift+R toggles Reference View off
            let shift_r = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events: vec![Event::Key {
                    key: Key::R,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::SHIFT,
                }],
                ..Default::default()
            };
            ctx.run_ui(shift_r, |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            assert!(!app.develop_state.reference_view_active);

            // 6. AI Object Box + AI People Part + AI Object Remove + Super Resolution workers
            app.handle_canvas_action(
                CanvasAction::RunAiObjectBox {
                    box_uv: [0.2, 0.2, 0.8, 0.8],
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.recipe.masks.iter().any(|m| m.name == "AI Object"));

            app.panel_action(
                DevelopPanelOutput {
                    generate_people_mask: Some(PeopleMaskPart::FaceSkin),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.recipe.masks.iter().any(|m| m.name == "AI Face Skin"));

            // Automatic Single-Feature Retouch Mask ("Smooth Skin")
            app.develop_state.retouch_strength = 0.75;
            app.panel_action(
                DevelopPanelOutput {
                    apply_auto_retouch: Some("retouch_smooth_skin".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            let smooth_mask = app
                .recipe
                .masks
                .iter()
                .find(|m| m.name == "Auto: Smooth Skin")
                .expect("Smooth Skin automatic retouch mask created");
            assert!(
                smooth_mask.adjustments.skin_smooth > 30.0
                    && smooth_mask.adjustments.texture < -10.0,
                "Smooth Skin mask should carry scaled skin_smooth & negative texture: {:?}",
                smooth_mask.adjustments
            );
            assert_eq!(smooth_mask.auto_group, None);

            // Adaptive Portrait Suite ("Polished Portrait"), then switch to "Glamour Portrait"
            // and verify suite replacement preserves earlier unrelated masks.
            app.develop_state.retouch_strength = 1.0;
            app.panel_action(
                DevelopPanelOutput {
                    apply_auto_retouch: Some("adaptive_polished_portrait".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            let polished_face = app
                .recipe
                .masks
                .iter()
                .find(|m| {
                    m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
                        && m.name == "Retouch: Face Skin"
                })
                .expect("Polished Portrait suite creates Retouch: Face Skin");
            assert!((polished_face.adjustments.skin_smooth - 54.0).abs() < 1e-3);

            app.panel_action(
                DevelopPanelOutput {
                    apply_auto_retouch: Some("adaptive_glamour_portrait".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            let suite_face_masks: Vec<_> = app
                .recipe
                .masks
                .iter()
                .filter(|m| {
                    m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
                        && m.name.starts_with("Retouch: Face Skin")
                })
                .collect();
            assert_eq!(
                suite_face_masks.len(),
                1,
                "Switching Adaptive Portrait suite must replace prior suite masks cleanly"
            );
            assert!(
                (suite_face_masks[0].adjustments.skin_smooth - 70.0).abs() < 1e-3,
                "Glamour Portrait face smoothing should replace Polished Portrait"
            );
            assert!(
                app.recipe
                    .masks
                    .iter()
                    .any(|m| m.name == "Auto: Smooth Skin"),
                "Switching Adaptive Portrait suite must preserve non-suite masks"
            );

            // Live post-apply Suite Amount rescaling (50% halves Glamour 70 -> 35)
            app.develop_state.suite_amount = 0.5;
            app.panel_action(
                DevelopPanelOutput {
                    suite_amount_changed: true,
                    suite_amount_committed: true,
                    ..Default::default()
                },
                &ctx,
            );
            let rescaled_face = app
                .recipe
                .masks
                .iter()
                .find(|m| {
                    m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
                        && m.name.starts_with("Retouch: Face Skin")
                })
                .expect("Glamour face mask present");
            assert!(
                (rescaled_face.adjustments.skin_smooth - 35.0).abs() < 1e-3,
                "Live Suite Amount 50% should rescale skin_smooth to 35.0, got {}",
                rescaled_face.adjustments.skin_smooth
            );

            // Geometry change marks semantic AI masks stale, and Update AI Masks recomputes them
            app.recipe.geometry.straighten_deg = 2.0;
            app.commit();
            assert!(
                app.recipe.masks.iter().any(|m| m.ai_stale),
                "Geometry change must flag semantic AI masks as stale"
            );
            app.panel_action(
                DevelopPanelOutput {
                    update_stale_ai_masks: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(
                app.recipe.masks.iter().all(|m| !m.ai_stale),
                "Update AI Masks should recompute and clear ai_stale on all semantic masks"
            );

            // Save custom User Adaptive Preset & reapply cleanly
            app.panel_action(
                DevelopPanelOutput {
                    save_user_adaptive_preset: Some("Studio Custom".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.develop_state.user_adaptive_presets.len(), 1);
            let custom_id = app.develop_state.user_adaptive_presets[0].id.clone();
            app.panel_action(
                DevelopPanelOutput {
                    apply_user_adaptive_preset: Some(custom_id.clone()),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Studio Custom"))
            );
            app.panel_action(
                DevelopPanelOutput {
                    delete_user_adaptive_preset: Some(custom_id),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.develop_state.user_adaptive_presets.is_empty());

            // Scan portrait people & Under-Eyes retouch
            app.panel_action(
                DevelopPanelOutput {
                    scan_portrait_people: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            app.panel_action(
                DevelopPanelOutput {
                    apply_auto_retouch: Some("retouch_under_eyes".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(
                app.recipe
                    .masks
                    .iter()
                    .any(|m| m.name == "Auto: Under-Eyes")
            );

            app.handle_canvas_action(
                CanvasAction::RunAiObjectRemove {
                    strokes: vec![[0.5, 0.5, 0.08]],
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("AI Object Removal complete"))
            );

            app.panel_action(
                DevelopPanelOutput {
                    run_super_resolution: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..100 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let upscaled = app.decoded.as_ref().expect("upscaled image");
            assert_eq!((upscaled.width, upscaled.height), (128, 128));
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Super Resolution 2x"))
            );
        });
    }

    #[test]
    fn studio_workflow_smart_previews_auto_stack_keywords_focus_cull_and_duplicates() {
        test_app("studio_workflow", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("BURST_001.png");
            let p2 = folder.join("BURST_002.png");
            let p3 = folder.join("BLUR_003.png");

            // p1 & p2 are identical sharp high-contrast checkerboards (visual duplicates);
            // p3 is a flat smooth low-contrast frame (blurry).
            let sharp = image::RgbImage::from_fn(96, 96, |x, y| {
                if ((x / 4) + (y / 4)) % 2 == 0 {
                    image::Rgb([240, 240, 240])
                } else {
                    image::Rgb([20, 20, 20])
                }
            });
            let flat = image::RgbImage::from_fn(96, 96, |_, _| image::Rgb([128, 128, 128]));
            sharp.save(&p1).unwrap();
            sharp.save(&p2).unwrap();
            flat.save(&p3).unwrap();

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.entries.len(), 3);

            // 1. Disk subfolder creation, rename, and folder sync
            app.library_action(
                LibraryAction {
                    create_subfolder: Some("Selects".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            let selects_dir = folder.join("Selects");
            assert!(selects_dir.is_dir());

            app.library_action(
                LibraryAction {
                    rename_subfolder: Some((selects_dir.clone(), "Finals".to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            let finals_dir = folder.join("Finals");
            assert!(finals_dir.is_dir() && !selects_dir.exists());

            app.library_action(
                LibraryAction {
                    sync_active_folder: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..100 {
                app.poll(&ctx);
                if app.pending_fs_rescan.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_fs_rescan.is_none());
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Synced folder"))
            );

            // 2. Hierarchical keyword tagging + keyword tree + filter toggle
            app.select(Some(p1.clone()), &ctx);
            app.library_action(
                LibraryAction {
                    apply_keyword_slot: Some("Nature > Mountains".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(!app.keyword_tree.is_empty());
            assert_eq!(app.keyword_tree[0].name, "Nature");

            app.library_action(
                LibraryAction {
                    filter_keyword_path: Some("Nature > Mountains".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 1);
            assert_eq!(app.entries[0].path, p1);
            // Toggle off keyword filter
            app.library_action(
                LibraryAction {
                    filter_keyword_path: Some("Nature > Mountains".to_owned()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.entries.len(), 3);

            // 3. Smart Previews: build proxy, delete master on disk, verify offline editing resolves proxy
            app.library_action(
                LibraryAction {
                    build_smart_previews: Some(vec![p1.clone()]),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..100 {
                app.poll(&ctx);
                if app.pending_smart_preview_build.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_smart_preview_build.is_none());
            assert!(app.catalog.has_smart_preview(&p1));
            let saved_sp_entry = app.entries.iter().find(|e| e.path == p1).unwrap();
            assert!(saved_sp_entry.has_smart_preview);

            // Remove master file from disk and ensure Develop decodes offline Smart Preview
            std::fs::remove_file(&p1).unwrap();
            let resolved = app.catalog.resolve_editable_path(&p1);
            assert!(resolved.as_ref().is_some_and(|(_, is_proxy)| *is_proxy));
            app.select(Some(p1.clone()), &ctx);
            app.set_mode(WorkspaceMode::Develop, &ctx);
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Editing offline Smart Preview")
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.decoded.is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.decoded.is_some());
            // Restore p1 on disk and re-sync folder for subsequent culling & duplicate checks
            sharp.save(&p1).unwrap();
            app.catalog.sync_folder(folder).unwrap();
            app.refresh();
            app.set_mode(WorkspaceMode::Library, &ctx);

            // 4. Auto-Stack by capture time (all 3 created within 1 second -> 1 stack)
            app.library_action(
                LibraryAction {
                    open_auto_stack_dialog: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.auto_stack_dialog.open);
            let stacks = app
                .catalog
                .auto_stack_by_capture_time(&app.all, 10)
                .unwrap();
            assert!(stacks >= 1);
            app.refresh();
            // Unstack so all 3 entries are visible for focus cull & duplicate finder
            let all_paths: Vec<PathBuf> = app.all.iter().map(|e| e.path.clone()).collect();
            app.catalog.unstack_photos(&all_paths).unwrap();
            app.refresh();
            assert_eq!(app.entries.len(), 3);

            // 5. AI Focus / Blink Culling
            app.library_action(
                LibraryAction {
                    run_ai_focus_cull: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..100 {
                app.poll(&ctx);
                if app.pending_focus_cull.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_focus_cull.is_none());
            assert!(app.ai_cull_dialog.open);
            assert_eq!(app.ai_cull_dialog.focus_entries.len(), 3);
            let sharp_score = app
                .ai_cull_dialog
                .focus_entries
                .iter()
                .find(|e| e.path == p1)
                .unwrap()
                .focus_score;
            let flat_entry = app
                .ai_cull_dialog
                .focus_entries
                .iter()
                .find(|e| e.path == p3)
                .unwrap();
            assert!(sharp_score > flat_entry.focus_score);
            assert!(flat_entry.is_blurry);

            // 6. Visual Duplicate Finder (p1 & p2 share identical dHash)
            app.library_action(
                LibraryAction {
                    run_duplicate_finder: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..100 {
                app.poll(&ctx);
                if app.pending_duplicate_scan.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_duplicate_scan.is_none());
            assert!(app.ai_cull_dialog.open);
            assert!(
                app.ai_cull_dialog
                    .duplicate_groups
                    .iter()
                    .any(|g| g.contains(&p1) && g.contains(&p2)),
                "expected p1 & p2 to be grouped as visual duplicates, got {:?}",
                app.ai_cull_dialog.duplicate_groups
            );
        });
    }

    #[test]
    fn specialized_modules_people_map_print_book_slideshow_and_tether() {
        test_app("specialized_modules", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("PORTRAIT_01.png");
            let p2 = folder.join("LANDSCAPE_02.png");
            let sample = image::RgbImage::from_fn(64, 48, |x, y| {
                image::Rgb([(x * 4) as u8, (y * 5) as u8, 140])
            });
            sample.save(&p1).unwrap();
            sample.save(&p2).unwrap();

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.entries.len(), 2);

            // 1. People module: confirm cluster -> creates person, tags photos, opens Person scope
            app.set_mode(WorkspaceMode::People, &ctx);
            app.people_state.clusters.push(FaceClusterPreview {
                photos: vec![(p1.clone(), [0.25, 0.2, 0.75, 0.7])],
                name_input: "Alice".to_owned(),
            });
            app.handle_modules_action(
                ModulesAction {
                    confirm_face_cluster: Some((0, "Alice".to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.people_state.clusters.is_empty());
            assert_eq!(app.people.len(), 1);
            assert_eq!(app.people[0].name, "Alice");
            let alice_id = app.people[0].id;

            app.handle_modules_action(
                ModulesAction {
                    open_person_scope: Some(alice_id),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.mode, WorkspaceMode::Library);
            assert_eq!(app.scope, CatalogScope::Person(alice_id));
            assert_eq!(app.filmstrip_scope_label(), "Person: Alice");
            assert_eq!(app.entries.len(), 1);
            assert_eq!(app.entries[0].path, p1);

            // Restore folder scope & test rename_person
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::Folder(folder.to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            app.handle_modules_action(
                ModulesAction {
                    rename_person: Some((alice_id, "Alice M.".to_owned())),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.people[0].name, "Alice M.");

            // 2. Map module: set GPS coordinates manually & persist to sidecar + catalog
            app.set_mode(WorkspaceMode::Map, &ctx);
            app.handle_modules_action(
                ModulesAction {
                    set_photo_gps: Some((p1.clone(), Some(35.6762), Some(139.6503))),
                    ..Default::default()
                },
                &ctx,
            );
            let mapped = app.entries.iter().find(|e| e.path == p1).unwrap();
            assert!((mapped.gps_lat.unwrap() - 35.6762).abs() < 1e-4);
            assert!((mapped.gps_lon.unwrap() - 139.6503).abs() < 1e-4);

            // 3. Print module: compose real Print PDF & Print TIFF cleanly
            app.set_mode(WorkspaceMode::Print, &ctx);
            let print_pdf = folder.join("contact.pdf");
            let pages =
                modules_view::compose_print_pages_pdf(&app.print_state, &app.entries, &print_pdf)
                    .unwrap();
            assert_eq!(pages, 1);
            assert!(print_pdf.is_file());
            assert!(std::fs::read(&print_pdf).unwrap().starts_with(b"%PDF-1.4"));

            let print_tif = folder.join("contact.tif");
            modules_view::export_print_sheet_tiff(&app.print_state, &app.entries, &print_tif)
                .unwrap();
            assert!(print_tif.is_file());

            // 4. Book module: auto-populate & export real multi-page Book PDF
            app.set_mode(WorkspaceMode::Book, &ctx);
            app.book_state.populate_from_entries_if_empty(&app.entries);
            assert!(app.book_state.pages.len() >= 2);
            let book_pdf = folder.join("book.pdf");
            let book_pages = modules_view::export_book_to_pdf(&app.book_state, &book_pdf).unwrap();
            assert_eq!(book_pages, app.book_state.pages.len());
            assert!(std::fs::read(&book_pdf).unwrap().starts_with(b"%PDF-1.4"));

            // 5. Slideshow module: enter & exit cleanly back to Library
            app.set_mode(WorkspaceMode::Slideshow, &ctx);
            assert_eq!(app.mode, WorkspaceMode::Slideshow);
            app.handle_modules_action(
                ModulesAction {
                    exit_slideshow: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.mode, WorkspaceMode::Library);

            // 6. Tethered Capture: start session, ingest incoming photo, auto-open in Develop, stop
            let tether_dir = folder.join("tether_in");
            app.start_tether_session(
                "Studio A".to_owned(),
                tether_dir.clone(),
                String::new(),
                true,
                &ctx,
            );
            assert!(app.tether_state.active);
            let shot = tether_dir.join("TETHER_001.png");
            sample.save(&shot).unwrap();
            app.ingest_tether_capture(shot.clone(), &ctx);
            assert_eq!(app.tether_state.shot_count, 1);
            assert_eq!(app.mode, WorkspaceMode::Develop);
            assert_eq!(app.selected.as_ref(), Some(&shot));
            app.handle_modules_action(
                ModulesAction {
                    stop_tether: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(!app.tether_state.active);

            // 7. Secondary Display toggle via F11 shortcut
            assert!(!app.secondary_window_open);
            let f11_press = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events: vec![Event::Key {
                    key: Key::F11,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..Default::default()
            };
            let f11_release = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events: vec![Event::Key {
                    key: Key::F11,
                    physical_key: None,
                    pressed: false,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..Default::default()
            };
            ctx.run_ui(f11_press.clone(), |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            ctx.run_ui(f11_release.clone(), |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            assert!(app.secondary_window_open);
            ctx.run_ui(f11_press, |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            ctx.run_ui(f11_release, |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            assert!(!app.secondary_window_open);
        });
    }

    #[test]
    fn persistent_ai_denoise_cache_toggle_reload_and_enhanced_dng() {
        test_app("ai_denoise_cache", |app, folder| {
            let ctx = Context::default();
            let photo_a = folder.join("RAW_A.png");
            let photo_b = folder.join("RAW_B.png");
            let img_a = image::RgbImage::from_fn(48, 36, |x, y| {
                let noise = (((x * 37 + y * 53) % 19) as i32 - 9) * 3;
                let base = if x < 24 { 70 } else { 190 };
                let v = (base + noise).clamp(0, 255) as u8;
                image::Rgb([v, v, v])
            });
            let img_b = image::RgbImage::from_fn(48, 36, |_, _| image::Rgb([110, 120, 130]));
            img_a.save(&photo_a).unwrap();
            img_b.save(&photo_b).unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(photo_a.clone()), &ctx);
            app.set_mode(WorkspaceMode::Develop, &ctx);

            for _ in 0..80 {
                app.poll(&ctx);
                if app.decoded.is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.decoded.is_some());
            assert!(app.raw_original_decoded.is_some());
            let original_backend = app
                .raw_original_decoded
                .as_ref()
                .unwrap()
                .metadata
                .decoder_backend
                .clone();

            // Run AI Denoise (offline built-in NLM fallback in test environment).
            app.develop_state.selected_denoise_model = DenoiseModelId::BuiltinNlm;
            app.develop_state.ai_denoise_strength = 0.65;
            app.panel_action(
                DevelopPanelOutput {
                    run_ai_denoise: Some(0.65),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..120 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.sidecar.ai_enhance.denoise_enabled);
            let cache_fname = app
                .sidecar
                .ai_enhance
                .denoise_cache_file
                .clone()
                .expect("denoise cache filename persisted");
            let cache_path = app.ai_cache_dir.join(&cache_fname);
            assert!(cache_path.is_file(), "expected cached .rawrai file on disk");
            assert!(
                app.decoded
                    .as_ref()
                    .unwrap()
                    .metadata
                    .decoder_backend
                    .contains("Denoised")
            );

            // Non-destructive toggle OFF restores original RAW without deleting cache file.
            app.panel_action(
                DevelopPanelOutput {
                    toggle_ai_denoise_layer: Some(false),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(!app.sidecar.ai_enhance.denoise_enabled);
            assert!(cache_path.is_file());
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                original_backend
            );

            // Non-destructive toggle ON swaps back to cached denoised buffer via background load.
            app.panel_action(
                DevelopPanelOutput {
                    toggle_ai_denoise_layer: Some(true),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai_cache_load.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_ai_cache_load.is_none());
            assert!(app.sidecar.ai_enhance.denoise_enabled);
            assert!(
                app.decoded
                    .as_ref()
                    .unwrap()
                    .metadata
                    .decoder_backend
                    .contains("Denoised")
            );

            // Switch away to photo_b and back to photo_a: cached AI Denoise reloads cleanly!
            app.set_active_photo(Some(photo_b.clone()), &ctx);
            for _ in 0..80 {
                app.poll(&ctx);
                if app.decoded.is_some() && app.pending_ai_cache_load.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(!app.sidecar.ai_enhance.denoise_enabled);

            app.set_active_photo(Some(photo_a.clone()), &ctx);
            for _ in 0..80 {
                app.poll(&ctx);
                if app.decoded.is_some() && app.pending_ai_cache_load.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.sidecar.ai_enhance.denoise_enabled);
            assert_eq!(
                app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
                Some(cache_fname.as_str())
            );
            assert!(
                app.decoded
                    .as_ref()
                    .unwrap()
                    .metadata
                    .decoder_backend
                    .contains("Denoised")
            );
            assert_eq!(
                app.raw_original_decoded
                    .as_ref()
                    .unwrap()
                    .metadata
                    .decoder_backend,
                original_backend
            );

            // Save Enhanced Linear DNG writes a valid TIFF/DNG file.
            let enhanced_dng = folder.join("RAW_A-Enhanced.dng");
            app.save_enhanced_dng_to_path(&enhanced_dng, &ctx);
            for _ in 0..100 {
                app.poll(&ctx);
                if app.pending_dng_export.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_dng_export.is_none());
            assert!(enhanced_dng.is_file());
            let dng_bytes = std::fs::read(&enhanced_dng).unwrap();
            assert!(dng_bytes.starts_with(b"II*\0"));

            // Clear AI Denoise layer removes cache file and restores original RAW.
            app.panel_action(
                DevelopPanelOutput {
                    clear_ai_denoise_layer: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(!cache_path.exists());
            assert!(!app.sidecar.ai_enhance.denoise_enabled);
            assert!(app.sidecar.ai_enhance.denoise_cache_file.is_none());
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                original_backend
            );
        });
    }

    #[test]
    fn panel_edge_disclosure_chevrons_render_and_restore_hidden_panels() {
        test_app("panel_edge_toggles", |app, _| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 48)));
            app.mode = WorkspaceMode::Develop;
            app.show_left_panel = false;
            app.show_right_panel = false;
            app.show_filmstrip = false;
            app.show_top_bar = false;

            let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0));
            let base_input = || RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            };

            // Warm-up frame so egui lays out edge chevron Areas cleanly.
            ctx.run_ui(base_input(), |ui| app.frame(ui))
                .textures_delta
                .clear();
            let mut out = ctx.run_ui(base_input(), |ui| app.frame(ui));
            out.textures_delta.clear();

            // Vector chevron polygons have 3 vertices near each screen edge (no missing-glyph text).
            let mut left_center = None;
            let mut right_center = None;
            let mut bottom_center = None;
            let mut top_center = None;
            for shape in out.shapes {
                if let Shape::Path(path) = shape.shape
                    && path.closed
                    && path.points.len() == 3
                {
                    let cx = path.points.iter().map(|p| p.x).sum::<f32>() / 3.0;
                    let cy = path.points.iter().map(|p| p.y).sum::<f32>() / 3.0;
                    let center = pos2(cx, cy);
                    if cx < 40.0 && (cy - screen.center().y).abs() < 60.0 {
                        left_center = Some(center);
                    } else if cx > screen.right() - 40.0 && (cy - screen.center().y).abs() < 60.0 {
                        right_center = Some(center);
                    } else if cy > screen.bottom() - 40.0 && (cx - screen.center().x).abs() < 60.0 {
                        bottom_center = Some(center);
                    } else if cy < 40.0 && (cx - screen.center().x).abs() < 60.0 {
                        top_center = Some(center);
                    }
                }
            }
            let left_pos = left_center.expect("expected left vector chevron when hidden");
            let right_pos = right_center.expect("expected right vector chevron when hidden");
            let bottom_pos = bottom_center.expect("expected bottom vector chevron when hidden");
            let top_pos = top_center.expect("expected top vector chevron when hidden");

            // Click helper for an egui widget at `pos`.
            let click_at = |app: &mut RawrApp, pos: Pos2| {
                let mut down = base_input();
                down.events.push(Event::PointerMoved(pos));
                down.events.push(Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                });
                ctx.run_ui(down, |ui| app.frame(ui)).textures_delta.clear();

                let mut up = base_input();
                up.events.push(Event::PointerMoved(pos));
                up.events.push(Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                });
                ctx.run_ui(up, |ui| app.frame(ui)).textures_delta.clear();
            };

            click_at(app, left_pos);
            assert!(
                app.show_left_panel,
                "left chevron should restore left panel"
            );

            click_at(app, right_pos);
            assert!(
                app.show_right_panel,
                "right chevron should restore right panel"
            );

            click_at(app, bottom_pos);
            assert!(
                app.show_filmstrip,
                "bottom chevron should restore filmstrip"
            );

            click_at(app, top_pos);
            assert!(app.show_top_bar, "top chevron should restore top bar");
        });
    }

    #[test]
    fn batch_ai_denoise_queue_and_osm_tile_cache_upload() {
        test_app("batch_denoise_and_osm", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("BATCH_1.png");
            let p2 = folder.join("BATCH_2.png");
            let img = image::RgbImage::from_fn(32, 24, |x, y| {
                image::Rgb([(x * 7) as u8, (y * 9) as u8, 120])
            });
            img.save(&p1).unwrap();
            img.save(&p2).unwrap();

            app.open(folder.to_owned(), &ctx);
            app.selected_paths = [p1.clone(), p2.clone()].into_iter().collect();
            app.develop_state.selected_denoise_model = DenoiseModelId::BuiltinNlm;
            app.develop_state.ai_denoise_strength = 0.5;

            app.library_action(
                LibraryAction {
                    batch_ai_denoise_requested: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.pending_batch_denoise.is_some());
            assert!(app.sidebar_state.batch_denoise_status.is_some());
            assert_eq!(
                app.sidebar_state.batch_denoise_status,
                app.metadata_panel_state.batch_denoise_status
            );

            for _ in 0..160 {
                app.poll(&ctx);
                if app.pending_batch_denoise.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_batch_denoise.is_none());
            assert!(app.sidebar_state.batch_denoise_status.is_none());
            assert!(app.metadata_panel_state.batch_denoise_status.is_none());
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("2 photo(s) enhanced"))
            );

            for p in [&p1, &p2] {
                let doc = load_sidecar(p);
                assert!(doc.ai_enhance.denoise_enabled);
                let fname = doc
                    .ai_enhance
                    .denoise_cache_file
                    .expect("batch denoise cache file");
                assert!(app.ai_cache_dir.join(fname).is_file());
            }

            // Cached OSM PNG tile uploads cleanly into MapViewState::osm_tile_textures without network.
            let tile_path = app.osm_tile_cache.tile_path(2, 1, 1);
            std::fs::create_dir_all(tile_path.parent().unwrap()).unwrap();
            image::RgbaImage::from_pixel(16, 16, image::Rgba([30, 60, 90, 255]))
                .save(&tile_path)
                .unwrap();

            app.handle_modules_action(
                ModulesAction {
                    request_osm_tiles: vec![(2, 1, 1)],
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.map_state.osm_tile_textures.contains_key(&(2, 1, 1)) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.map_state.osm_tile_textures.contains_key(&(2, 1, 1)));
            assert!(!app.osm_in_flight.contains(&(2, 1, 1)));
        });
    }

    #[test]
    fn no_missing_unicode_glyphs_in_app_sources() {
        const FORBIDDEN: [char; 5] = [
            '\u{25B8}', // black right-pointing small triangle
            '\u{25C2}', // black left-pointing small triangle
            '\u{25B4}', // black up-pointing small triangle
            '\u{25BE}', // black down-pointing small triangle
            '\u{2713}', // check mark
        ];
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for file in [
            "app.rs",
            "compose_view.rs",
            "develop_panel.rs",
            "library_view.rs",
            "macos_edr.rs",
            "macos_menu.rs",
            "modules_view.rs",
            "quick_start.rs",
            "web_gallery_dialog.rs",
        ] {
            let path = src_dir.join(file);
            let content = std::fs::read_to_string(&path).expect("read app source file");
            for (line_idx, line) in content.lines().enumerate() {
                // Skip this test's own comment line if it ever mentions escaped names; check code chars.
                for ch in FORBIDDEN {
                    assert!(
                        !line.contains(ch),
                        "forbidden missing-font glyph U+{:04X} found in {file}:{}: {line}",
                        ch as u32,
                        line_idx + 1
                    );
                }
            }
        }
    }

    #[test]
    fn no_utf8_mojibake_in_workspace_sources() {
        // Guard against Windows-1252/ANSI double-encoding of UTF-8 source files (for example
        // from PowerShell 5.1 Get-Content/Set-Content without explicit UTF-8 encoding).
        const MOJIBAKE_PATTERNS: [&str; 4] = [
            "\u{00C2}\u{00B7}",         // double-encoded middle dot
            "\u{00E2}\u{20AC}\u{2014}", // double-encoded em dash
            "\u{00E2}\u{20AC}\u{2013}", // double-encoded en dash
            "\u{00E2}\u{20AC}\u{00A2}", // double-encoded bullet
        ];

        fn scan_dir(dir: &Path) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    scan_dir(&path);
                } else if matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("rs" | "wgsl")
                ) {
                    let content = std::fs::read_to_string(&path).expect("read UTF-8 source file");
                    for (line_idx, line) in content.lines().enumerate() {
                        for pat in MOJIBAKE_PATTERNS {
                            assert!(
                                !line.contains(pat),
                                "UTF-8 mojibake sequence found in {}:{}",
                                path.display(),
                                line_idx + 1
                            );
                        }
                        if let Some(c1) = line
                            .chars()
                            .find(|&c| ('\u{0080}'..='\u{009F}').contains(&c))
                        {
                            panic!(
                                "Unexpected C1 control char U+{:04X} (likely UTF-8 mojibake) in {}:{}",
                                c1 as u32,
                                path.display(),
                                line_idx + 1
                            );
                        }
                    }
                }
            }
        }

        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        scan_dir(&workspace_root.join("crates"));
        scan_dir(&workspace_root.join("shaders"));
    }

    #[test]
    fn quick_collection_toggle_shortcuts_and_filter_lock() {
        test_app("quick_collection_and_filter_lock", |app, folder| {
            let ctx = Context::default();
            let sub = folder.join("sub");
            std::fs::create_dir_all(&sub).unwrap();
            let p1 = folder.join("QC_01.png");
            let p2 = folder.join("QC_02.png");
            let p3 = sub.join("SUB_01.png");
            let img = image::RgbImage::from_pixel(16, 16, image::Rgb([110, 130, 150]));
            img.save(&p1).unwrap();
            img.save(&p2).unwrap();
            img.save(&p3).unwrap();

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.library_view_state.quick_collection_count, 0);

            // Toggle Quick Collection via LibraryAction
            app.library_action(
                LibraryAction {
                    toggle_quick_collection: Some(p1.clone()),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.library_view_state.quick_collection_count, 1);
            assert!(load_sidecar(&p1).curation.in_quick_collection);

            // Switch to QuickCollection scope
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::QuickCollection),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.scope, CatalogScope::QuickCollection);
            assert_eq!(app.entries.len(), 1);
            assert_eq!(app.entries[0].path, p1);
            assert_eq!(app.filmstrip_scope_label(), "Quick Collection");

            // Clear Quick Collection clears both SQLite and sidecar
            app.library_action(
                LibraryAction {
                    clear_quick_collection: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.library_view_state.quick_collection_count, 0);
            assert!(!load_sidecar(&p1).curation.in_quick_collection);

            // Filter Lock preserves CatalogFilter across folder navigation
            app.filter.min_rating = 4;
            app.filter.flag = Some(PickFlag::Picked);
            app.library_view_state.filter_locked = true;
            app.open(sub.clone(), &ctx);
            assert_eq!(app.filter.min_rating, 4);
            assert_eq!(app.filter.flag, Some(PickFlag::Picked));

            // Unlocking filter restores normal reset on folder navigation
            app.library_view_state.filter_locked = false;
            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.filter.min_rating, 0);
            assert_eq!(app.filter.flag, None);
        });
    }

    #[test]
    fn persistent_ai_remove_and_super_res_layer_priority() {
        test_app("ai_layer_priority", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("LAYERS.png");
            image::RgbImage::from_pixel(24, 24, image::Rgb([80, 120, 160]))
                .save(&photo)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(photo.clone()), &ctx);

            let mut orig = generate_synthetic_bayer_raw(24, 24);
            orig.metadata.decoder_backend = "RAW_ORIG".to_owned();
            let mut denoise_img = generate_synthetic_bayer_raw(24, 24);
            denoise_img.metadata.decoder_backend = "LAYER_DENOISE".to_owned();
            let mut remove_img = generate_synthetic_bayer_raw(24, 24);
            remove_img.metadata.decoder_backend = "LAYER_REMOVE".to_owned();
            let mut sr_img = generate_synthetic_bayer_raw(48, 48);
            sr_img.metadata.decoder_backend = "LAYER_SR2X".to_owned();

            app.raw_original_decoded = Some(Arc::new(orig));

            let f_denoise = app.save_ai_layer_cache("denoise", &denoise_img).unwrap();
            let f_remove = app.save_ai_layer_cache("remove", &remove_img).unwrap();
            let f_sr = app.save_ai_layer_cache("super_res", &sr_img).unwrap();

            app.sidecar.ai_enhance.denoise_cache_file = Some(f_denoise.clone());
            app.sidecar.ai_enhance.denoise_enabled = true;
            app.sidecar.ai_enhance.remove_cache_file = Some(f_remove.clone());
            app.sidecar.ai_enhance.remove_enabled = true;
            app.sidecar.ai_enhance.super_res_cache_file = Some(f_sr.clone());
            app.sidecar.ai_enhance.super_res_enabled = true;
            app.persist();

            // Priority 1: super_res wins when all 3 enabled
            app.apply_resolved_ai_layer();
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                "LAYER_SR2X"
            );

            // Disable super_res -> falls back to remove asynchronously
            app.panel_action(
                DevelopPanelOutput {
                    toggle_ai_super_res_layer: Some(false),
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai_cache_load.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_ai_cache_load.is_none());
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                "LAYER_REMOVE"
            );

            // Clear remove -> deletes cache file and falls back to denoise asynchronously
            let remove_path = app.ai_cache_dir.join(&f_remove);
            assert!(remove_path.is_file());
            app.panel_action(
                DevelopPanelOutput {
                    clear_ai_remove_layer: true,
                    ..Default::default()
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai_cache_load.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_ai_cache_load.is_none());
            assert!(!remove_path.exists());
            assert!(app.sidecar.ai_enhance.remove_cache_file.is_none());
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                "LAYER_DENOISE"
            );

            // Disable denoise -> falls back to original RAW
            app.panel_action(
                DevelopPanelOutput {
                    toggle_ai_denoise_layer: Some(false),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                "RAW_ORIG"
            );

            // Clear super_res deletes its cache file too
            let sr_path = app.ai_cache_dir.join(&f_sr);
            assert!(sr_path.is_file());
            app.panel_action(
                DevelopPanelOutput {
                    clear_ai_super_res_layer: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(!sr_path.exists());
            assert!(app.sidecar.ai_enhance.super_res_cache_file.is_none());
        });
    }

    #[test]
    fn print_templates_disk_persistence_roundtrip() {
        test_app("print_templates_persist", |app, _| {
            let ctx = Context::default();
            app.print_state.dpi = 300;
            app.print_state.margin_inches = 0.75;
            app.print_state.identity_plate = "Studio Archive".to_owned();
            let tpl = PrintTemplate::from_state("Gallery 300dpi".to_owned(), &app.print_state);
            app.print_state.saved_templates = vec![tpl.clone()];

            app.handle_modules_action(
                ModulesAction {
                    save_print_templates: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.print_templates_path().is_file());

            app.print_state.saved_templates.clear();
            app.load_print_templates();
            assert_eq!(app.print_state.saved_templates, vec![tpl]);
        });
    }

    #[test]
    fn render_developed_photo_rgba8_with_gpu_applies_develop_exposure_edit() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "rawr_wave3_gpu_dev_render_{}_{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let photo = dir.join("exposure_test.jpg");
        let img = image::RgbImage::from_pixel(64, 48, image::Rgb([72, 72, 72]));
        img.save(&photo).unwrap();

        let ai_cache_dir = dir.join("ai_enhance");
        std::fs::create_dir_all(&ai_cache_dir).unwrap();
        let thumb_cache = ThumbnailCache::new(&dir);
        let lens_db = Arc::new(LensDatabase::default());
        let mut gpu_slot: Option<HeadlessGpu> = None;

        let mean_luma = |rgba: &[u8]| -> f64 {
            let px = rgba.len() / 4;
            let sum: u64 = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
                .sum();
            sum as f64 / (px.max(1) as f64 * 3.0)
        };

        // Neutral 0.0 EV render
        let (nw, nh, neutral_rgba) = render_developed_photo_rgba8_with_gpu(
            &mut gpu_slot,
            &photo,
            64,
            &ai_cache_dir,
            &lens_db,
            &thumb_cache,
        )
        .expect("neutral render should succeed");
        assert_eq!((nw, nh), (64, 48));
        let neutral_mean = mean_luma(&neutral_rgba);

        // Save sidecar with +2.0 EV Develop exposure edit
        let mut doc = load_sidecar(&photo);
        doc.active_recipe_mut().exposure = 2.0;
        save_sidecar(&photo, &doc).unwrap();

        let (bw, bh, bright_rgba) = render_developed_photo_rgba8_with_gpu(
            &mut gpu_slot,
            &photo,
            64,
            &ai_cache_dir,
            &lens_db,
            &thumb_cache,
        )
        .expect("edited render should succeed");
        assert_eq!((bw, bh), (64, 48));
        let bright_mean = mean_luma(&bright_rgba);

        let _ = std::fs::remove_dir_all(&dir);

        if gpu_slot.is_some() {
            assert!(
                bright_mean > neutral_mean + 30.0,
                "expected +2.0 EV GPU render ({bright_mean:.1}) to be much brighter than neutral ({neutral_mean:.1})"
            );
        }
    }

    #[test]
    fn soft_proof_paper_ink_and_proof_copy_workflow() {
        test_app("soft_proof_pro", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("proof_target.png");
            let img = image::RgbImage::from_pixel(32, 24, image::Rgb([120, 140, 160]));
            img.save(&photo).unwrap();

            app.open(folder.to_owned(), &ctx);
            app.mode = WorkspaceMode::Develop;
            app.decoded = Some(Arc::new(
                DecodeChain::new()
                    .decode_path(&photo)
                    .expect("decode test png"),
            ));

            let run_frame = |app: &mut RawrApp, events: Vec<Event>| {
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                    events,
                    ..Default::default()
                };
                ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
            };
            let key_ev = |key: Key, pressed: bool| Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            };

            // Tap S (press + release without scroll) toggles Soft Proofing On (sRGB) -> Off
            assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
            run_frame(app, vec![key_ev(Key::S, true)]);
            run_frame(app, vec![key_ev(Key::S, false)]);
            assert_eq!(
                app.soft_proof_target,
                SoftProofTarget::Space(OutputColorSpace::Srgb)
            );

            run_frame(app, vec![key_ev(Key::S, true)]);
            run_frame(app, vec![key_ev(Key::S, false)]);
            assert_eq!(app.soft_proof_target, SoftProofTarget::Off);

            // Selecting Adobe RGB remembers last_soft_proof_space across S toggles
            app.set_soft_proof_space(Some(OutputColorSpace::AdobeRgb));
            assert_eq!(app.last_soft_proof_space, OutputColorSpace::AdobeRgb);
            app.toggle_soft_proof();
            assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
            app.toggle_soft_proof();
            assert_eq!(
                app.soft_proof_target,
                SoftProofTarget::Space(OutputColorSpace::AdobeRgb)
            );

            // Toggle Simulate Paper & Ink and rebuild 33^3 proof LUT
            assert!(!app.soft_proof_simulate_paper_ink);
            app.soft_proof_simulate_paper_ink = true;
            app.rebuild_active_soft_proof();
            assert_eq!(
                app.proof_badge_text().as_deref(),
                Some("SOFT PROOF: Adobe RGB  |  PAPER & INK")
            );
            assert!(app.error.is_none());

            // Create Proof Copy creates and activates a named virtual copy and persists sidecar
            assert!(app.sidecar.virtual_copies.is_empty());
            app.create_proof_copy();
            assert_eq!(app.sidecar.virtual_copies.len(), 1);
            assert_eq!(app.sidecar.virtual_copies[0].name, "Proof Copy (Adobe RGB)");
            assert_eq!(
                app.sidecar.active_copy_id.as_deref(),
                Some(app.sidecar.virtual_copies[0].id.as_str())
            );
            assert_eq!(app.status_banner.as_deref(), Some("Created Proof Copy"));

            let reloaded = load_sidecar(&photo);
            assert_eq!(reloaded.virtual_copies.len(), 1);
            assert_eq!(reloaded.virtual_copies[0].name, "Proof Copy (Adobe RGB)");
        });
    }

    #[test]
    fn refresh_publish_services_tracks_dirty_status_transitions() {
        test_app("publish_services_dirty_tracking", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("PUB_01.png");
            let p2 = folder.join("PUB_02.png");
            let img = image::RgbImage::from_pixel(16, 16, image::Rgb([120, 140, 160]));
            img.save(&p1).unwrap();
            img.save(&p2).unwrap();

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.entries.len(), 2);

            let out_dir = folder.join("published_exports");
            std::fs::create_dir_all(&out_dir).unwrap();
            let service_id = app
                .catalog
                .create_publish_service("Client Delivery", &out_dir, "{}")
                .unwrap();

            // Add both photos via LibraryAction and switch to PublishService scope
            app.library_action(
                LibraryAction {
                    add_to_publish_service: Some((service_id, vec![p1.clone(), p2.clone()])),
                    set_scope: Some(CatalogScope::PublishService(service_id)),
                    ..Default::default()
                },
                &ctx,
            );

            assert_eq!(app.scope, CatalogScope::PublishService(service_id));
            assert_eq!(app.filmstrip_scope_label(), "Publish: Client Delivery");
            assert_eq!(
                app.library_view_state.active_publish_service_id,
                Some(service_id)
            );
            assert_eq!(app.library_view_state.active_publish_pending_count, 2);
            assert_eq!(
                app.library_view_state.active_publish_statuses.get(&p1),
                Some(&PublishItemStatus::NewToPublish)
            );
            assert_eq!(
                app.library_view_state.active_publish_statuses.get(&p2),
                Some(&PublishItemStatus::NewToPublish)
            );
            assert_eq!(
                app.library_view_state
                    .publish_services
                    .iter()
                    .find(|s| s.id == service_id)
                    .map(|s| s.pending_count),
                Some(2)
            );

            // Simulate publishing p1: status transitions NewToPublish -> UpToDate
            let out_p1 = out_dir.join("PUB_01.jpg");
            std::fs::write(&out_p1, b"published jpeg").unwrap();
            let initial_hash = compute_recipe_hash(load_sidecar(&p1).active_recipe());
            app.catalog
                .mark_publish_item_published(service_id, &p1, &initial_hash, &out_p1, 1_750_000_001)
                .unwrap();
            app.refresh_publish_services();

            assert_eq!(
                app.library_view_state.active_publish_statuses.get(&p1),
                Some(&PublishItemStatus::UpToDate)
            );
            assert_eq!(
                app.library_view_state.active_publish_statuses.get(&p2),
                Some(&PublishItemStatus::NewToPublish)
            );
            assert_eq!(app.library_view_state.active_publish_pending_count, 1);
            assert_eq!(
                app.library_view_state
                    .publish_services
                    .iter()
                    .find(|s| s.id == service_id)
                    .map(|s| s.pending_count),
                Some(1)
            );

            // Edit p1 in Develop (sidecar change) -> status transitions UpToDate -> ModifiedToRepublish
            let mut doc = load_sidecar(&p1);
            doc.active_recipe_mut().exposure = 0.75;
            app.catalog.persist_sidecar(&p1, &doc).unwrap();
            app.refresh_publish_services();

            assert_eq!(
                app.library_view_state.active_publish_statuses.get(&p1),
                Some(&PublishItemStatus::ModifiedToRepublish)
            );
            assert_eq!(app.library_view_state.active_publish_pending_count, 2);
            assert_eq!(
                app.library_view_state
                    .publish_services
                    .iter()
                    .find(|s| s.id == service_id)
                    .map(|s| s.pending_count),
                Some(2)
            );

            // Switching out of PublishService scope clears active publish statuses
            app.library_action(
                LibraryAction {
                    set_scope: Some(CatalogScope::AllPhotos),
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(app.library_view_state.active_publish_service_id, None);
            assert_eq!(app.library_view_state.active_publish_pending_count, 0);
            assert!(app.library_view_state.active_publish_statuses.is_empty());
        });
    }

    #[test]
    fn mac_menu_commands_update_app_and_menu_state() {
        use crate::macos_menu::MacMenuCommand;

        test_app("mac_menu_dispatch", |app, _folder| {
            let ctx = Context::default();

            let initial = app.mac_menu_state();
            assert!(!initial.show_clipping);
            assert!(!initial.focus_peaking);
            assert!(!initial.visualize_spots);
            assert!(!initial.gamut_warning);
            assert!(!initial.simulate_paper_ink);
            assert_eq!(initial.soft_proof_idx, 0);
            assert_eq!(initial.display_icc_idx, 0);

            app.handle_mac_menu_command(MacMenuCommand::ToggleClipping, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleFocusPeaking, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleVisualizeSpots, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::TogglePhotoInfo, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleFilmstrip, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleSecondaryDisplay, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::SoftProofDisplayP3, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleGamutWarning, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleSimulatePaperInk, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::ToggleShortcuts, &ctx);

            let updated = app.mac_menu_state();
            assert!(updated.show_clipping);
            assert!(updated.focus_peaking);
            assert!(updated.visualize_spots);
            assert_eq!(updated.photo_info_hud, !initial.photo_info_hud);
            assert_eq!(updated.show_filmstrip, !initial.show_filmstrip);
            assert!(updated.secondary_window_open);
            assert_eq!(updated.soft_proof_idx, 2);
            assert!(updated.gamut_warning);
            assert!(updated.simulate_paper_ink);
            assert!(app.shortcuts_overlay.open);

            app.handle_mac_menu_command(MacMenuCommand::SoftProofOff, &ctx);
            app.handle_mac_menu_command(MacMenuCommand::DisplayIccStandard, &ctx);
            let cleared = app.mac_menu_state();
            assert_eq!(cleared.soft_proof_idx, 0);
            assert_eq!(cleared.display_icc_idx, 0);
        });
    }

    #[test]
    fn ai_object_prompt_creates_and_refines_mask_in_place() {
        test_app("ai_object_prompt_refine", |app, _folder| {
            let ctx = Context::default();
            let image = generate_synthetic_bayer_raw(96, 64);
            app.decoded = Some(Arc::new(image));
            app.canvas.tool = ActiveCanvasTool::AiObjectPoints;

            let p_pos = rawr_core::ObjectPromptPoint {
                uv: [0.5, 0.5],
                positive: true,
            };
            let p_neg = rawr_core::ObjectPromptPoint {
                uv: [0.15, 0.15],
                positive: false,
            };

            // 1. Initial prompt creates a new "AI Object" mask with AiMaskSource::ObjectPrompt.
            app.handle_canvas_action(
                CanvasAction::RunAiObjectPrompt {
                    box_uv: None,
                    points: vec![p_pos],
                    brush_strokes: Vec::new(),
                    refine_active: false,
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert_eq!(app.recipe.masks.len(), 1);
            let first_id = app.recipe.masks[0].id.clone();
            assert_eq!(app.recipe.masks[0].name, "AI Object");
            assert_eq!(
                app.active_object_prompt_mask_id.as_deref(),
                Some(first_id.as_str())
            );
            assert_eq!(app.canvas.tool, ActiveCanvasTool::AiObjectPoints);
            assert!(matches!(
                app.recipe.masks[0].sub_masks[0].ai_source(),
                Some(rawr_core::AiMaskSource::ObjectPrompt {
                    box_uv: None,
                    points,
                    brush_strokes,
                }) if points == &[p_pos] && brush_strokes.is_empty()
            ));

            // 2. Second prompt with refine_active=true updates the SAME mask in-place.
            let stroke = vec![[0.42, 0.45], [0.58, 0.55]];
            app.handle_canvas_action(
                CanvasAction::RunAiObjectPrompt {
                    box_uv: Some([0.25, 0.25, 0.75, 0.75]),
                    points: vec![p_pos, p_neg],
                    brush_strokes: vec![stroke.clone()],
                    refine_active: true,
                },
                &ctx,
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert_eq!(
                app.recipe.masks.len(),
                1,
                "refinement prompt must update the active AI Object mask in-place"
            );
            assert_eq!(app.recipe.masks[0].id, first_id);
            assert!(matches!(
                app.recipe.masks[0].sub_masks[0].ai_source(),
                Some(rawr_core::AiMaskSource::ObjectPrompt {
                    box_uv: Some(_),
                    points,
                    brush_strokes,
                }) if points == &[p_pos, p_neg] && brush_strokes == &[stroke]
            ));

            // 3. Clearing the prompt session detaches active_object_prompt_mask_id.
            app.panel_action(
                DevelopPanelOutput {
                    clear_object_prompt: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.active_object_prompt_mask_id.is_none());
            assert_eq!(app.canvas.object_prompt_summary(), (false, 0, 0));
        });
    }

    #[test]
    fn background_export_pill_and_queue_popover_fit_at_laptop_and_desktop_widths() {
        test_app("export_top_bar_pill_layout", |app, _folder| {
            let image = generate_synthetic_bayer_raw(96, 64);
            app.decoded = Some(Arc::new(image));
            app.export.set_queue_popover_open(true);
            assert!(app.export.has_background_activity_or_notice());

            for size in [vec2(1024., 700.), vec2(1440., 900.)] {
                let ctx = Context::default();
                theme::apply_darkroom_theme(&ctx);
                let frame = || RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                    ..Default::default()
                };
                ctx.run_ui(frame(), |ui| app.frame(ui))
                    .textures_delta
                    .clear();
                let mut output = ctx.run_ui(frame(), |ui| app.frame(ui));
                output.textures_delta.clear();

                let mut top_rects: Vec<(Rect, String)> = Vec::new();
                let mut saw_pill = false;
                let mut saw_popover = false;
                for shape in output.shapes {
                    if let Shape::Text(text) = shape.shape {
                        let rect = text.galley.rect.translate(text.pos.to_vec2());
                        if !shape.clip_rect.intersects(rect) {
                            continue;
                        }
                        let label = text.galley.text();
                        if rect.center().y < 34.0 {
                            if label == "Export Queue" {
                                saw_pill = true;
                            }
                            for (other, other_label) in &top_rects {
                                assert!(
                                    !rect.shrink(1.0).intersects(other.shrink(1.0)),
                                    "Top bar label overlap: {label:?} and {other_label:?} at {size:?}"
                                );
                            }
                            top_rects.push((rect, label.to_owned()));
                        } else if label == "Export Queue" {
                            saw_popover = true;
                        }
                    }
                }
                assert!(saw_pill, "expected top-bar export pill at {size:?}");
                assert!(
                    saw_popover,
                    "expected floating Export Queue popover at {size:?}"
                );
            }
        });
    }

    #[test]
    fn viewport_proxy_mode_toggle_and_idle_fs_poll_behavior() {
        use crate::macos_menu::MacMenuCommand;

        test_app("viewport_proxy_and_idle_fs_poll", |app, folder| {
            let ctx = Context::default();

            assert_eq!(app.viewport_proxy_mode, ViewportProxyMode::AutoProxy);
            assert!(app.mac_menu_state().viewport_auto_proxy);
            assert!(!app.fs_wake_registered);

            // First poll registers the event-driven filesystem watcher wake callback.
            app.open(folder.to_owned(), &ctx);
            app.poll(&ctx);
            assert!(app.fs_wake_registered);
            assert_eq!(app.catalog.active_folder(), Some(folder));

            // Toggling via MacMenuCommand switches AutoProxy <-> AlwaysFullRes and syncs MacMenuState.
            app.handle_mac_menu_command(MacMenuCommand::ToggleViewportProxyMode, &ctx);
            assert_eq!(app.viewport_proxy_mode, ViewportProxyMode::AlwaysFullRes);
            assert!(!app.mac_menu_state().viewport_auto_proxy);

            app.handle_mac_menu_command(MacMenuCommand::ToggleViewportProxyMode, &ctx);
            assert_eq!(app.viewport_proxy_mode, ViewportProxyMode::AutoProxy);
            assert!(app.mac_menu_state().viewport_auto_proxy);
        });
    }

    #[test]
    fn compose_workspace_switch_ai_sky_mask_and_multilayer_psd_roundtrip() {
        use crate::macos_menu::MacMenuCommand;

        test_app("compose_sky_and_psd_roundtrip", |app, _folder| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let image = generate_synthetic_bayer_raw(96, 64);
            app.decoded = Some(Arc::new(image));
            app.bump_compose_base_revision();

            // Switch into Compose via macOS menu command & verify MacMenuState sync.
            app.handle_mac_menu_command(MacMenuCommand::WorkspaceCompose, &ctx);
            assert_eq!(app.mode, WorkspaceMode::Compose);
            assert!(app.mac_menu_state().workspace_compose);

            // Render one frame so Compose lazily syncs the Smart RAW base image.
            let raw_input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            ctx.run_ui(raw_input, |ui| app.frame(ui))
                .textures_delta
                .clear();
            assert!(
                app.compose
                    .is_base_synced(app.selected.as_deref(), app.compose_base_revision),
                "Compose base should sync lazily on entering WorkspaceMode::Compose"
            );

            // Trigger one-click AI Sky Replacement through ComposeViewOutput and poll until done.
            app.handle_compose_output(
                ComposeViewOutput {
                    request_ai_sky_replacement: Some(BuiltinSkyPreset::GoldenSunset),
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.compose_ai_rx.is_some());
            let deadline = Instant::now() + Duration::from_secs(15);
            while app.compose_ai_rx.is_some() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for Compose AI Sky Replacement"
                );
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                app.error.is_none(),
                "unexpected error after AI Sky Replacement: {:?}",
                app.error
            );
            assert!(
                app.compose.doc.layers.len() >= 2,
                "expected Smart RAW base + AI Sky layer, got {}",
                app.compose.doc.layers.len()
            );
            let sky_layer = app
                .compose
                .doc
                .layers
                .iter()
                .find(|l| matches!(l.kind, rawr_core::ComposeLayerKind::SkyReplacement(_)))
                .expect("AI Sky Replacement layer must be present");
            assert!(
                sky_layer.mask.is_some(),
                "AI Sky Replacement layer must carry an attached AI sky mask"
            );

            // Extract multi-layer PSD payload, encode -> decode, and re-import into Compose.
            let (w, h, layers, merged_rgb8) = app
                .compose
                .render_layers_for_psd()
                .expect("render_layers_for_psd should succeed");
            assert_eq!((w, h), (96, 64));
            assert!(layers.len() >= 2);
            let psd_inputs: Vec<PsdLayerInput> = layers
                .into_iter()
                .map(|l| PsdLayerInput {
                    name: l.name,
                    visible: l.visible,
                    opacity: l.opacity,
                    fill_opacity: l.fill_opacity,
                    clipping: l.clipping,
                    blend_mode_key: l.blend_mode_key,
                    rgba8: l.rgba8,
                    mask_r8: l.mask_r8,
                    mask_inverted: l.mask_inverted,
                })
                .collect();
            let icc = OutputColorSpace::Srgb.encode_icc_bytes().ok();
            let psd_bytes = rawr_export::encode_psd_multilayer_rgba8(
                w,
                h,
                &psd_inputs,
                &merged_rgb8,
                icc.as_deref(),
                None,
            )
            .expect("encode_psd_multilayer_rgba8 should succeed");
            let decoded_psd = rawr_export::decode_psd_multilayer_rgba8(&psd_bytes)
                .expect("decode_psd_multilayer_rgba8 should succeed");
            assert_eq!((decoded_psd.width, decoded_psd.height), (w, h));
            assert_eq!(decoded_psd.layers.len(), psd_inputs.len());

            let mut reimported = ComposeWorkspaceState::new();
            let initial_layers = reimported.doc.layers.len();
            reimported.import_decoded_psd_layers(
                decoded_psd.width,
                decoded_psd.height,
                decoded_psd.layers,
            );
            assert_eq!(
                reimported.doc.layers.len(),
                initial_layers + psd_inputs.len(),
                "re-imported PSD layers must preserve all exported layers"
            );

            // Verify explicit GPU release action updates status cleanly.
            app.handle_compose_output(
                ComposeViewOutput {
                    release_gpu_memory: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Released Compose GPU memory")
            );
        });
    }

    #[test]
    fn focus_stack_requires_two_photos_and_merges_bracket_cleanly() {
        test_app("focus_stack_workflow", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("focus_near.png");
            let p2 = folder.join("focus_far.png");

            // Frame 1 sharp on the left, smooth on the right; Frame 2 sharp on the right.
            let mut img1 = image::RgbImage::new(64, 48);
            let mut img2 = image::RgbImage::new(64, 48);
            for y in 0..48u32 {
                for x in 0..64u32 {
                    let checker = if ((x / 2) + (y / 2)) % 2 == 0 {
                        220u8
                    } else {
                        40u8
                    };
                    if x < 32 {
                        img1.put_pixel(x, y, image::Rgb([checker, checker, checker]));
                        img2.put_pixel(x, y, image::Rgb([128, 128, 128]));
                    } else {
                        img1.put_pixel(x, y, image::Rgb([128, 128, 128]));
                        img2.put_pixel(x, y, image::Rgb([checker, checker, checker]));
                    }
                }
            }
            img1.save(&p1).unwrap();
            img2.save(&p2).unwrap();

            app.open(folder.to_owned(), &ctx);
            assert_eq!(app.entries.len(), 2);

            // Selecting fewer than 2 photos sets a clear status banner and does not launch.
            app.select(Some(p1.clone()), &ctx);
            app.start_focus_stack(&ctx);
            assert!(app.focus_stack_rx.is_none());
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Select 2 or more photos in Library/Filmstrip to Focus Stack")
            );

            // Verify direct focus stack merge on decoded frames.
            let decoded_frames = vec![
                DecodeChain::new().decode_path(&p1).unwrap(),
                DecodeChain::new().decode_path(&p2).unwrap(),
            ];
            let merged_direct = rawr_merge::focus_stack::merge_focus_stack_decoded(
                &decoded_frames,
                &FocusStackOptions::default(),
            )
            .expect("merge_focus_stack_decoded should succeed on 2 frames");
            assert_eq!((merged_direct.width, merged_direct.height), (64, 48));
            assert!(
                merged_direct
                    .metadata
                    .decoder_backend
                    .contains("Focus Stack"),
                "expected Focus Stack backend label, got {}",
                merged_direct.metadata.decoder_backend
            );

            // Selecting both photos launches background Focus Stack, writes Linear DNG, refreshes & opens it.
            app.selected_paths.insert(p1.clone());
            app.selected_paths.insert(p2.clone());
            app.start_focus_stack(&ctx);
            assert!(app.focus_stack_rx.is_some());
            let deadline = Instant::now() + Duration::from_secs(15);
            while app.focus_stack_rx.is_some() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for Focus Stack background job"
                );
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                app.error.is_none(),
                "Focus Stack reported unexpected error: {:?}",
                app.error
            );
            let out_path = app
                .selected
                .clone()
                .expect("Focus Stack should select and open the merged Linear DNG");
            assert!(out_path.exists(), "merged Linear DNG must exist on disk");
            assert!(
                out_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("_FocusStack") && n.ends_with(".dng")),
                "unexpected focus stack output filename: {}",
                out_path.display()
            );
            assert!(
                app.entries.iter().any(|e| e.path == out_path),
                "catalog should be refreshed with the merged Focus Stack photo"
            );
        });
    }

    #[test]
    fn compose_shortcuts_do_not_corrupt_ratings_or_flags_and_autosave_on_leave() {
        test_app("compose_shortcuts_and_autosave", |app, folder| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let p1 = folder.join("compose_shot_1.png");
            let p2 = folder.join("compose_shot_2.png");
            image::RgbImage::from_pixel(64, 48, image::Rgb([110, 140, 180]))
                .save(&p1)
                .unwrap();
            image::RgbImage::from_pixel(64, 48, image::Rgb([180, 120, 90]))
                .save(&p2)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p1.clone()), &ctx);
            app.curate_active_or_selection(|c| {
                c.rating = 4;
                c.flag = PickFlag::Picked;
            });
            assert_eq!(load_sidecar(&p1).curation.rating, 4);
            assert_eq!(load_sidecar(&p1).curation.flag, PickFlag::Picked);

            let decoded = DecodeChain::new().decode_path(&p1).unwrap();
            app.decoded = Some(Arc::new(decoded));
            app.set_mode(WorkspaceMode::Compose, &ctx);

            let raw_input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            ctx.run_ui(raw_input, |ui| app.frame(ui))
                .textures_delta
                .clear();
            assert_eq!(app.mode, WorkspaceMode::Compose);

            // Pressing 0, 1, X, Shift+P, Shift+S, G, D in Compose must NOT corrupt rating/flag or leave Compose.
            for (key, modifiers) in [
                (Key::Num0, Modifiers::NONE),
                (Key::Num1, Modifiers::NONE),
                (Key::X, Modifiers::NONE),
                (Key::P, Modifiers::SHIFT),
                (Key::S, Modifiers::SHIFT),
                (Key::G, Modifiers::NONE),
                (Key::D, Modifiers::NONE),
            ] {
                let mut input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                    ..Default::default()
                };
                input.events.push(egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                });
                ctx.run_ui(input, |ui| {
                    app.shortcuts(ui.ctx());
                })
                .textures_delta
                .clear();
            }
            assert_eq!(app.mode, WorkspaceMode::Compose);
            assert_eq!(app.selected.as_ref(), Some(&p1));
            assert_eq!(
                load_sidecar(&p1).curation.rating,
                4,
                "Compose shortcuts must not overwrite star rating"
            );
            assert_eq!(
                load_sidecar(&p1).curation.flag,
                PickFlag::Picked,
                "Compose shortcuts must not overwrite pick/reject flag"
            );
            assert!(
                !app.gamut_warning,
                "Shift+S in Compose must not toggle gamut warning"
            );

            // Add a non-default Compose edit so needs_autosave() becomes true.
            app.compose.add_solid_fill_layer();
            assert!(app.compose.needs_autosave());
            let sidecar_path = ComposeDocument::sidecar_path_for(&p1);
            assert!(!sidecar_path.exists());

            // Leaving Compose must auto-save .rawrcomp, release GPU resources, AND preserve layers in memory.
            app.set_mode(WorkspaceMode::Develop, &ctx);
            assert_eq!(app.mode, WorkspaceMode::Develop);
            assert!(
                sidecar_path.exists(),
                "leaving Compose must auto-save .rawrcomp sidecar"
            );
            assert!(!app.compose.needs_autosave());
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Released Compose GPU memory")
            );
            assert!(
                app.compose.doc.layers.len() >= 2,
                "leaving Compose must preserve ComposeDocument layers in memory"
            );
            let loaded_comp = ComposeDocument::load_from_path(&sidecar_path)
                .expect("auto-saved .rawrcomp must be readable");
            assert_eq!(loaded_comp.layers.len(), app.compose.doc.layers.len());
        });
    }

    #[test]
    fn focus_stack_options_dialog_renders_and_starts_stack() {
        test_app("focus_stack_options_dialog", |app, folder| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let p1 = folder.join("fs_dlg_1.png");
            let p2 = folder.join("fs_dlg_2.png");
            image::RgbImage::from_pixel(48, 36, image::Rgb([90, 120, 150]))
                .save(&p1)
                .unwrap();
            image::RgbImage::from_pixel(48, 36, image::Rgb([150, 120, 90]))
                .save(&p2)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.selected_paths.insert(p1.clone());
            app.selected_paths.insert(p2.clone());

            // Triggering open_focus_stack via ComposeViewOutput opens the options dialog without auto-starting.
            app.handle_compose_output(
                ComposeViewOutput {
                    open_focus_stack: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.focus_stack_dialog_open);
            assert!(app.focus_stack_rx.is_none());

            // Render a frame with the Focus Stack Options modal open.
            let raw_input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            ctx.run_ui(raw_input, |ui| app.frame(ui))
                .textures_delta
                .clear();
            assert!(app.focus_stack_dialog_open);

            // Customize options and start focus stack directly via start_focus_stack_with_options.
            app.focus_stack_options.align_frames = true;
            app.focus_stack_options.compensate_breathing = true;
            app.focus_stack_options.use_pyramid_fusion = true;
            app.focus_stack_options.smooth_radius = 4;
            app.focus_stack_options.sharpness_power = 3.5;
            app.focus_stack_dialog_open = false;

            app.start_focus_stack_with_options(app.focus_stack_options.clone(), &ctx);
            assert!(app.focus_stack_rx.is_some());
            let deadline = Instant::now() + Duration::from_secs(15);
            while app.focus_stack_rx.is_some() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for Focus Stack with custom options"
                );
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                app.error.is_none(),
                "unexpected Focus Stack error: {:?}",
                app.error
            );
            assert!(
                app.selected.as_ref().is_some_and(|p| p.exists()),
                "merged Focus Stack DNG should be selected and present on disk"
            );
        });
    }

    #[test]
    fn focus_stack_modal_blocks_shortcuts_and_closes_on_escape() {
        test_app("focus_stack_modal_escape", |app, folder| {
            let ctx = Context::default();
            theme::apply_darkroom_theme(&ctx);
            let p1 = folder.join("modal_guard.png");
            image::RgbImage::from_pixel(32, 24, image::Rgb([100, 120, 140]))
                .save(&p1)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p1.clone()), &ctx);
            assert_eq!(load_sidecar(&p1).curation.rating, 0);

            app.focus_stack_dialog_open = true;
            assert!(
                app.any_modal_open(),
                "focus_stack_dialog_open must be recognized by any_modal_open()"
            );

            // Pressing a rating shortcut ('5') behind the open modal must be blocked.
            let mut rate_input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            rate_input.events.push(egui::Event::Key {
                key: Key::Num5,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            });
            ctx.run_ui(rate_input, |ui| {
                app.shortcuts(ui.ctx());
            })
            .textures_delta
            .clear();
            assert!(app.focus_stack_dialog_open);
            assert_eq!(
                load_sidecar(&p1).curation.rating,
                0,
                "background shortcuts must not fire while Focus Stack modal is open"
            );

            // Pressing Escape must close the Focus Stack modal cleanly.
            let mut esc_input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            esc_input.events.push(egui::Event::Key {
                key: Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            });
            ctx.run_ui(esc_input, |ui| {
                app.shortcuts(ui.ctx());
            })
            .textures_delta
            .clear();
            assert!(
                !app.focus_stack_dialog_open,
                "Escape must close focus_stack_dialog_open via close_top_modal()"
            );
            assert!(!app.any_modal_open());
        });
    }

    #[test]
    fn stale_photo_session_id_drops_late_ai_and_compose_results() {
        test_app("stale_session_drops_async", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("SESSION_A.png");
            let p2 = folder.join("SESSION_B.png");
            image::RgbImage::from_pixel(32, 24, image::Rgb([90, 110, 130]))
                .save(&p1)
                .unwrap();
            image::RgbImage::from_pixel(32, 24, image::Rgb([130, 110, 90]))
                .save(&p2)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p1.clone()), &ctx);
            let old_session = app.photo_session_id;

            // Simulate switching to p2 before a stale AI mask and stale Compose sky result arrive.
            app.select(Some(p2.clone()), &ctx);
            assert_ne!(app.photo_session_id, old_session);
            assert_eq!(app.selected.as_ref(), Some(&p2));
            assert!(app.recipe.masks.is_empty());
            let initial_compose_layers = app.compose.doc.layers.len();

            let (ai_tx, ai_rx) = mpsc::channel();
            let stale_mask = GeneratedMask {
                width: 8,
                height: 8,
                alpha_r8: vec![255; 64],
                target: AiMaskTarget::Subject,
                engine_label: "Test".to_owned(),
                elapsed_ms: 1.0,
            };
            ai_tx
                .send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                    generated: stale_mask,
                    custom_name: Some("Stale Mask".to_owned()),
                    source: None,
                    replace_mask_id: None,
                })))
                .unwrap();
            app.pending_ai = Some(PendingAiJob {
                session_id: old_session,
                target_path: Some(p1.clone()),
                label: "Stale AI".to_owned(),
                cancel_flag: None,
                rx: ai_rx,
            });

            let (comp_tx, comp_rx) = mpsc::channel();
            comp_tx
                .send(ComposeAiTaskResult::SkyReplacement {
                    preset: BuiltinSkyPreset::GoldenSunset,
                    mask: ComposeLayerMask::new(8, 8, vec![255; 64]),
                    engine_label: "Test".to_owned(),
                    elapsed_ms: 1.0,
                })
                .unwrap();
            app.compose_ai_rx = Some((old_session, Some(p1.clone()), comp_rx));

            app.poll(&ctx);

            assert!(app.pending_ai.is_none());
            assert!(app.compose_ai_rx.is_none());
            assert!(
                app.recipe.masks.is_empty(),
                "stale AI result must not mutate newly selected photo recipe"
            );
            assert_eq!(
                app.compose.doc.layers.len(),
                initial_compose_layers,
                "stale Compose AI result must not mutate Compose layers for newly selected photo"
            );
        });
    }

    #[test]
    fn persist_sidecar_if_dirty_flushes_on_photo_switch_and_exit() {
        test_app("persist_dirty_switch_exit", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("DIRTY_A.png");
            let p2 = folder.join("DIRTY_B.png");
            image::RgbImage::from_pixel(32, 24, image::Rgb([80, 90, 100]))
                .save(&p1)
                .unwrap();
            image::RgbImage::from_pixel(32, 24, image::Rgb([100, 90, 80]))
                .save(&p2)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p1.clone()), &ctx);

            // Modify recipe without calling commit() (simulates uncommitted debounced drag).
            app.recipe.exposure = 1.35;
            assert_ne!(app.sidecar.active_recipe().exposure, 1.35);

            // Switching active photo must flush dirty edits to p1's sidecar first.
            app.set_active_photo(Some(p2.clone()), &ctx);
            assert!((load_sidecar(&p1).active_recipe().exposure - 1.35).abs() < 1e-4);

            // Modify p2 without committing, then invoke eframe::App::on_exit.
            app.recipe.contrast = 28.0;
            eframe::App::on_exit(app);
            assert!((load_sidecar(&p2).active_recipe().contrast - 28.0).abs() < 1e-4);
        });
    }

    #[test]
    fn modals_include_web_gallery_and_escape_hides_running_export() {
        test_app("modals_web_gallery_and_export", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("MODAL_A.png");
            image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
                .save(&p1)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p1), &ctx);

            // Web Gallery modal must be reported by any_modal_open and closed by close_top_modal.
            app.open_web_gallery_dialog();
            assert!(app.web_gallery_dialog.open);
            assert!(app.any_modal_open());
            app.close_top_modal();
            assert!(!app.web_gallery_dialog.open);
            assert!(!app.any_modal_open());

            // Export modal must hide on Escape / close_top_modal even while an export is running.
            let export_out = folder.join("export_out");
            std::fs::create_dir_all(&export_out).unwrap();
            app.export.settings.output_dir = export_out;
            app.export.open = true;
            let sample_img = Arc::new(generate_synthetic_bayer_raw(64, 48));
            let jobs: Vec<ExportJobTarget> = (0..4)
                .map(|i| ExportJobTarget {
                    source_name: format!("MODAL_{i}.png"),
                    path: None,
                    in_memory: Some(Arc::clone(&sample_img)),
                    recipe: EditRecipe::default(),
                    metadata: None,
                })
                .collect();
            app.export
                .start_export_batch(jobs, Arc::clone(&app.lens_db), ctx.clone());
            assert!(app.any_modal_open());
            app.close_top_modal();
            assert!(
                !app.export.open,
                "Escape/close_top_modal must hide export window even while export runs in background"
            );
            // Wait for background export worker to finish before tempdir cleanup
            // (allow extra headroom for software adapters like Windows WARP in CI).
            let deadline = Instant::now() + Duration::from_secs(60);
            while app.export.is_running() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
    }

    #[test]
    fn osm_failed_tiles_exponential_backoff_prevents_immediate_retry() {
        test_app("osm_failed_backoff", |app, _folder| {
            let ctx = Context::default();
            let key = (5u8, 10u32, 12u32);

            assert_eq!(
                RawrApp::osm_tile_backoff_duration(1),
                Duration::from_secs(30)
            );
            assert_eq!(
                RawrApp::osm_tile_backoff_duration(2),
                Duration::from_secs(60)
            );
            assert_eq!(
                RawrApp::osm_tile_backoff_duration(3),
                Duration::from_secs(120)
            );
            assert_eq!(
                RawrApp::osm_tile_backoff_duration(4),
                Duration::from_secs(240)
            );
            assert_eq!(
                RawrApp::osm_tile_backoff_duration(5),
                Duration::from_secs(300)
            );
            assert_eq!(
                RawrApp::osm_tile_backoff_duration(10),
                Duration::from_secs(300)
            );

            // Simulate a failed tile response arriving through osm_tx -> poll().
            app.osm_in_flight.insert(key);
            app.osm_tx.send((key.0, key.1, key.2, None)).unwrap();
            app.poll(&ctx);

            assert!(!app.osm_in_flight.contains(&key));
            assert_eq!(app.osm_failed_tiles.get(&key).map(|(_, c)| *c), Some(1));
            assert!(app.is_osm_tile_backed_off(key, Instant::now()));

            // Re-requesting the failed tile immediately must NOT enqueue it into osm_in_flight.
            app.handle_modules_action(
                ModulesAction {
                    request_osm_tiles: vec![key],
                    ..Default::default()
                },
                &ctx,
            );
            assert!(
                !app.osm_in_flight.contains(&key),
                "failed OSM tile must stay backed off instead of retrying immediately"
            );
        });
    }

    #[test]
    fn apply_auto_retouch_batch_generates_strictly_unique_mask_ids() {
        test_app("retouch_unique_mask_ids", |app, _folder| {
            let make_mask = |name: &str| LocalMask {
                id: String::new(),
                name: name.to_owned(),
                enabled: true,
                inverted: false,
                opacity: 1.0,
                sub_masks: Vec::new(),
                sub_mask_inverted: Vec::new(),
                raster_feather: 0.0,
                raster_expand: 0.0,
                auto_group: None,
                ai_stale: false,
                base_adjustments: None,
                adjustments: LocalAdjustments::default(),
            };

            app.apply_auto_retouch_batch(
                "Batch 1",
                None,
                vec![make_mask("Skin"), make_mask("Eyes")],
                &[],
                "Test",
                1.0,
            );
            assert_eq!(app.recipe.masks.len(), 2);

            // Delete the first mask so len() shrinks while mask #2's id remains in self.recipe.masks.
            app.recipe.masks.remove(0);
            assert_eq!(app.recipe.masks.len(), 1);

            // Applying another batch must never collide with existing IDs or within the batch.
            app.apply_auto_retouch_batch(
                "Batch 2",
                None,
                vec![make_mask("Skin"), make_mask("Teeth"), make_mask("Lips")],
                &[],
                "Test",
                1.0,
            );
            assert_eq!(app.recipe.masks.len(), 4);
            let unique_ids: HashSet<&str> =
                app.recipe.masks.iter().map(|m| m.id.as_str()).collect();
            assert_eq!(
                unique_ids.len(),
                app.recipe.masks.len(),
                "all retouch mask IDs must be strictly unique, got {:?}",
                app.recipe
                    .masks
                    .iter()
                    .map(|m| m.id.as_str())
                    .collect::<Vec<_>>()
            );
        });
    }

    #[test]
    fn scope_session_id_drops_stale_background_scan_results() {
        test_app("scope_session_stale_scans", |app, folder| {
            let ctx = Context::default();
            let dir_a = folder.join("folder_a");
            let dir_b = folder.join("folder_b");
            std::fs::create_dir_all(&dir_a).unwrap();
            std::fs::create_dir_all(&dir_b).unwrap();
            let photo_a = dir_a.join("A.png");
            let photo_b = dir_b.join("B.png");
            image::RgbImage::from_pixel(32, 32, image::Rgb([120, 140, 160]))
                .save(&photo_a)
                .unwrap();
            image::RgbImage::from_pixel(32, 32, image::Rgb([60, 80, 100]))
                .save(&photo_b)
                .unwrap();

            app.open(dir_a.clone(), &ctx);
            let old_sid = app.scope_session_id;

            // 1. Switching folders bumps scope_session_id and cancels active scans.
            let (face_tx, face_rx) = mpsc::channel();
            let (focus_tx, focus_rx) = mpsc::channel();
            let (dup_tx, dup_rx) = mpsc::channel();
            app.pending_face_scan = Some((old_sid, face_rx));
            app.people_state.scanning = true;
            app.pending_focus_cull = Some((old_sid, focus_rx));
            app.pending_duplicate_scan = Some((old_sid, dup_rx));

            app.open(dir_b.clone(), &ctx);
            assert!(app.scope_session_id > old_sid);
            assert!(app.pending_face_scan.is_none());
            assert!(app.pending_focus_cull.is_none());
            assert!(app.pending_duplicate_scan.is_none());
            assert!(!app.people_state.scanning);

            // 2. Even if stale-tagged receivers are still polled after a session bump,
            //    poll() must drop their completions without mutating UI state.
            let (stale_face_tx, stale_face_rx) = mpsc::channel();
            let (stale_focus_tx, stale_focus_rx) = mpsc::channel();
            let (stale_dup_tx, stale_dup_rx) = mpsc::channel();
            stale_face_tx
                .send(FaceScanResult {
                    clusters: vec![FaceClusterPreview {
                        photos: vec![(photo_a.clone(), [0.1, 0.1, 0.4, 0.4])],
                        name_input: String::new(),
                    }],
                    face_count: 1,
                    active_engine: Some("StaleEngine"),
                })
                .unwrap();
            stale_focus_tx
                .send(vec![FocusCullEntry {
                    path: photo_a.clone(),
                    file_name: "A.png".to_owned(),
                    focus_score: 0.1,
                    is_blurry: true,
                    possible_blink: false,
                }])
                .unwrap();
            stale_dup_tx.send(vec![vec![photo_a.clone()]]).unwrap();
            drop((face_tx, focus_tx, dup_tx));

            app.pending_face_scan = Some((old_sid, stale_face_rx));
            app.pending_focus_cull = Some((old_sid, stale_focus_rx));
            app.pending_duplicate_scan = Some((old_sid, stale_dup_rx));
            app.poll(&ctx);

            assert!(app.pending_face_scan.is_none());
            assert!(app.pending_focus_cull.is_none());
            assert!(app.pending_duplicate_scan.is_none());
            assert!(
                app.people_state.clusters.is_empty(),
                "stale face scan must not populate people_state.clusters"
            );
            assert!(
                !app.ai_cull_dialog.open,
                "stale focus cull or duplicate scan must not open ai_cull_dialog"
            );
        });
    }

    #[test]
    fn session_reset_clears_pending_merge_and_compose_psd_import() {
        test_app("session_reset_clears_pending_jobs", |app, _folder| {
            let (_merge_tx, merge_rx) = mpsc::channel::<DecodeResult>();
            app.pending_merge = Some(PendingMergeJob {
                session_id: app.photo_session_id,
                label: "Merging HDR...".to_owned(),
                rx: merge_rx,
            });
            app.cancel_active_photo_async_jobs();
            assert!(
                app.pending_merge.is_none(),
                "cancel_active_photo_async_jobs must clear pending_merge"
            );

            let (_merge_tx2, merge_rx2) = mpsc::channel::<DecodeResult>();
            let (_psd_tx, psd_rx) = mpsc::channel::<Result<DecodedPsdDocument, String>>();
            app.pending_merge = Some(PendingMergeJob {
                session_id: app.photo_session_id,
                label: "Stitching Panorama...".to_owned(),
                rx: merge_rx2,
            });
            app.pending_compose_psd_import = Some((app.photo_session_id, psd_rx));
            app.reset_version();
            assert!(
                app.pending_merge.is_none(),
                "reset_version must clear pending_merge"
            );
            assert!(
                app.pending_compose_psd_import.is_none(),
                "reset_version must clear pending_compose_psd_import"
            );
        });
    }

    #[test]
    fn close_top_modal_blocks_closing_active_web_gallery_export() {
        test_app("close_top_modal_web_gallery_exporting", |app, _folder| {
            app.open_web_gallery_dialog();
            app.web_gallery_dialog.exporting = true;
            assert!(app.web_gallery_dialog.open);

            app.close_top_modal();
            assert!(
                app.web_gallery_dialog.open,
                "Escape/close_top_modal must not close Web Gallery dialog while export is active"
            );

            app.web_gallery_dialog.exporting = false;
            app.close_top_modal();
            assert!(
                !app.web_gallery_dialog.open,
                "Escape/close_top_modal must close Web Gallery dialog once export finishes"
            );
        });
    }

    #[test]
    fn flush_catalog_if_dirty_runs_on_non_develop_modes_and_export_open() {
        test_app("flush_catalog_dirty_modes_export", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("FLUSH_A.png");
            image::RgbImage::from_pixel(32, 24, image::Rgb([110, 120, 130]))
                .save(&p1)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p1), &ctx);
            app.set_mode(WorkspaceMode::Develop, &ctx);

            for target_mode in [
                WorkspaceMode::Map,
                WorkspaceMode::Print,
                WorkspaceMode::Book,
                WorkspaceMode::Slideshow,
                WorkspaceMode::People,
                WorkspaceMode::Compare,
                WorkspaceMode::Survey,
            ] {
                app.set_mode(WorkspaceMode::Develop, &ctx);
                app.catalog_dirty = true;
                app.set_mode(target_mode, &ctx);
                assert!(
                    !app.catalog_dirty,
                    "switching from Develop to {target_mode:?} must flush catalog_dirty"
                );
            }

            app.set_mode(WorkspaceMode::Develop, &ctx);
            app.catalog_dirty = true;
            app.open_export_scope(ExportScope::AllFiltered);
            assert!(
                !app.catalog_dirty,
                "open_export_scope(AllFiltered) must flush catalog_dirty"
            );

            app.catalog_dirty = true;
            app.open_web_gallery_dialog();
            assert!(
                !app.catalog_dirty,
                "open_web_gallery_dialog must flush catalog_dirty"
            );
        });
    }

    #[test]
    fn open_in_memory_develop_clears_compose_session_buffers() {
        test_app("open_in_memory_clears_compose", |app, _folder| {
            app.compose
                .set_base_rgba8(64, 48, vec![255; 64 * 48 * 4], None, 42);
            app.compose.edit_mask_mode = true;
            assert!(app.compose.base_rgba8_slice().is_some());

            let img = Arc::new(generate_synthetic_bayer_raw(32, 24));
            app.open_in_memory_develop(img);

            assert!(app.compose.base_rgba8_slice().is_none());
            assert!(!app.compose.edit_mask_mode);
        });
    }

    #[test]
    fn geocode_result_only_updates_last_geocode_place_for_selected_photo() {
        test_app("geocode_selected_photo_guard", |app, folder| {
            let ctx = Context::default();
            let p1 = folder.join("GEO_A.png");
            let p2 = folder.join("GEO_B.png");
            image::RgbImage::from_pixel(24, 24, image::Rgb([90, 100, 110]))
                .save(&p1)
                .unwrap();
            image::RgbImage::from_pixel(24, 24, image::Rgb([110, 100, 90]))
                .save(&p2)
                .unwrap();

            app.open(folder.to_owned(), &ctx);
            app.select(Some(p2.clone()), &ctx);
            app.map_state.last_geocode_place = None;

            let (tx, rx) = mpsc::channel();
            tx.send(Ok((
                p1.clone(),
                ReverseGeocodeResult {
                    display_name: "Paris, France".to_owned(),
                    city: Some("Paris".to_owned()),
                    state: None,
                    country: Some("France".to_owned()),
                },
            )))
            .unwrap();
            app.pending_geocode = Some(rx);
            app.poll(&ctx);

            assert!(
                app.map_state.last_geocode_place.is_none(),
                "geocode completion for non-selected photo must not overwrite last_geocode_place"
            );
            assert!(
                load_sidecar(&p1)
                    .curation
                    .keywords
                    .iter()
                    .any(|k| k == "Paris"),
                "geocode completion must still persist keywords onto the target photo"
            );
        });
    }

    #[test]
    fn bulk_edit_over_threshold_runs_asynchronously_and_refreshes() {
        test_app("bulk_edit_async_over_20", |app, folder| {
            let ctx = Context::default();
            let mut paths = Vec::new();
            for i in 0..22 {
                let p = folder.join(format!("BULK_{i:02}.png"));
                image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
                    .save(&p)
                    .unwrap();
                paths.push(p);
            }

            app.open(folder.to_owned(), &ctx);
            app.selected_paths = paths.iter().cloned().collect();
            app.select(Some(paths[0].clone()), &ctx);
            app.selected_paths = paths.iter().cloned().collect();

            app.curate_selected(|c| c.rating = 5);
            assert!(
                app.pending_bulk_edit.is_some(),
                "mutating > 20 photos must offload to pending_bulk_edit"
            );
            assert!(
                app.status_banner
                    .as_deref()
                    .is_some_and(|s| s.contains("Updating 22 photos"))
            );

            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_bulk_edit.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_bulk_edit.is_none());
            assert!(
                app.entries.iter().all(|e| e.rating == 5),
                "all 22 photos must reflect rating 5 after bulk edit completes"
            );
        });
    }

    #[test]
    fn bulk_edit_persists_active_synchronously_reloads_switched_target_and_preserves_dirty_flag() {
        test_app("bulk_edit_active_and_dirty_flag", |app, folder| {
            let ctx = Context::default();
            let folder_a = folder.join("folder_a");
            let folder_b = folder.join("folder_b");
            std::fs::create_dir_all(&folder_a).unwrap();
            std::fs::create_dir_all(&folder_b).unwrap();

            let mut paths = Vec::new();
            for i in 0..22 {
                let p = folder_a.join(format!("BULK_R3_{i:02}.png"));
                image::RgbImage::from_pixel(16, 16, image::Rgb([70, 80, 90]))
                    .save(&p)
                    .unwrap();
                paths.push(p);
            }
            let b0 = folder_b.join("B_00.png");
            image::RgbImage::from_pixel(16, 16, image::Rgb([90, 80, 70]))
                .save(&b0)
                .unwrap();

            app.open(folder_a.clone(), &ctx);
            app.select(Some(paths[0].clone()), &ctx);
            app.selected_paths = paths.iter().cloned().collect();

            // Active photo p0 must be persisted synchronously before background edit finishes,
            // and a follow-up edit to p0 must NOT be clobbered by the background thread.
            app.curate_selected(|c| c.rating = 5);
            assert!(app.pending_bulk_edit.is_some());
            assert_eq!(load_sidecar(&paths[0]).curation.rating, 5);

            // Follow-up edit on active photo p0 while bulk edit is still in flight.
            app.curate(None, |c| c.rating = 3);
            assert_eq!(load_sidecar(&paths[0]).curation.rating, 3);

            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_bulk_edit.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_bulk_edit.is_none());
            assert_eq!(
                load_sidecar(&paths[0]).curation.rating,
                3,
                "background bulk edit must not clobber follow-up UI edits on active photo"
            );
            assert!(
                paths[1..]
                    .iter()
                    .all(|p| load_sidecar(p).curation.rating == 5),
                "non-active targets must still receive rating 5"
            );

            // Switched-to target reload: simulate switching to paths[5] while a bulk recipe edit
            // modifies paths[5] on disk; poll() must reload sidecar/recipe/history/gpu_dirty.
            app.select(Some(paths[5].clone()), &ctx);
            app.gpu_dirty = false;
            let mut updated_doc = load_sidecar(&paths[5]);
            updated_doc.active_recipe_mut().exposure = 1.25;
            app.catalog
                .persist_sidecar(&paths[5], &updated_doc)
                .unwrap();
            let (tx, rx) = mpsc::channel();
            tx.send(BulkEditOutcome {
                summary: "Bulk recipe test".to_owned(),
                first_error: None,
                modified_paths: vec![paths[5].clone()],
            })
            .unwrap();
            app.pending_bulk_edit = Some((app.scope_session_id, rx));
            app.poll(&ctx);
            assert!(app.pending_bulk_edit.is_none());
            assert!((app.recipe.exposure - 1.25).abs() < 1e-4);
            assert!((app.sidecar.active_recipe().exposure - 1.25).abs() < 1e-4);
            assert!(app.gpu_dirty);
            assert!(app.history.can_undo());

            // Switching to Folder B: a stale bulk edit finishing from Folder A must NOT swallow
            // Folder B's legitimate FS watcher dirty flag.
            app.open(folder_b.clone(), &ctx);
            let old_sid = app.scope_session_id - 1;
            let _ = app.catalog.take_fs_dirty();
            let woken = Arc::new(AtomicBool::new(false));
            let woken_cb = Arc::clone(&woken);
            app.catalog.set_fs_wake_callback(Some(Arc::new(move || {
                woken_cb.store(true, Ordering::Release);
            })));
            app.fs_wake_registered = true;
            image::RgbImage::from_pixel(16, 16, image::Rgb([120, 110, 100]))
                .save(folder_b.join("B_01.png"))
                .unwrap();
            for _ in 0..200 {
                if woken.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(
                woken.load(Ordering::Acquire),
                "FS watcher should signal dirty for new file in Folder B"
            );

            let (tx_stale, rx_stale) = mpsc::channel();
            tx_stale
                .send(BulkEditOutcome {
                    summary: "Stale Folder A bulk edit".to_owned(),
                    first_error: None,
                    modified_paths: vec![paths[1].clone()],
                })
                .unwrap();
            app.pending_bulk_edit = Some((old_sid, rx_stale));
            app.poll(&ctx);
            assert!(app.pending_bulk_edit.is_none());
            assert!(
                app.catalog.take_fs_dirty(),
                "stale bulk edit from Folder A must not swallow Folder B's fs_dirty flag"
            );
        });
    }

    #[test]
    fn ai_job_completion_clears_pending_cache_load_and_toggle_on_is_optimistic() {
        test_app("ai_cache_load_races", |app, folder| {
            let ctx = Context::default();
            let photo = folder.join("AI_RACE.png");
            image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
                .save(&photo)
                .unwrap();
            app.open(folder.to_owned(), &ctx);
            app.select(Some(photo.clone()), &ctx);

            let make_img = |backend: &str| {
                Arc::new(DecodedImage {
                    width: 4,
                    height: 4,
                    pixels: DecodedPixels::LinearRec2020F16 {
                        rgba_f16: vec![0x3C00; 4 * 4 * 4],
                    },
                    metadata: rawr_core::PhotoMetadata {
                        display_name: "AI_RACE.png".to_owned(),
                        width: 4,
                        height: 4,
                        decoder_backend: backend.to_owned(),
                        ..Default::default()
                    },
                })
            };

            // 1. AiJobResult completion must clear pending_ai_cache_load so an older cache load
            //    cannot revert the newly finished AI result.
            let (_stale_tx, stale_rx) = mpsc::channel();
            app.pending_ai_cache_load = Some(PendingAiCacheLoad {
                session_id: app.photo_session_id,
                target_path: Some(photo.clone()),
                rx: stale_rx,
            });
            let (ai_tx, ai_rx) = mpsc::channel();
            ai_tx
                .send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                    image: make_img("Fresh Denoised"),
                    cache_file: None,
                    strength: 0.5,
                })))
                .unwrap();
            app.pending_ai = Some(PendingAiJob {
                session_id: app.photo_session_id,
                target_path: Some(photo.clone()),
                label: "Denoising".to_owned(),
                cancel_flag: None,
                rx: ai_rx,
            });
            app.poll(&ctx);
            assert!(
                app.pending_ai_cache_load.is_none(),
                "AiJobResult::Denoise must clear pending_ai_cache_load"
            );
            assert_eq!(
                app.decoded.as_ref().unwrap().metadata.decoder_backend,
                "Fresh Denoised"
            );

            // 2. Rapid consecutive toggles on different AI layers set enabled flags optimistically
            //    so the first toggle is not dropped when the second replaces pending_ai_cache_load.
            let valid_denoise = make_img("Cached Denoise");
            rawr_ai::save_enhanced_image_cache(
                &app.ai_cache_dir.join("denoise_test.rawrai"),
                &valid_denoise,
            )
            .unwrap();
            let valid_sr = make_img("Cached SuperRes");
            rawr_ai::save_enhanced_image_cache(&app.ai_cache_dir.join("sr_test.rawrai"), &valid_sr)
                .unwrap();
            app.sidecar.ai_enhance.denoise_cache_file = Some("denoise_test.rawrai".to_owned());
            app.sidecar.ai_enhance.denoise_enabled = false;
            app.sidecar.ai_enhance.super_res_cache_file = Some("sr_test.rawrai".to_owned());
            app.sidecar.ai_enhance.super_res_enabled = false;

            app.spawn_toggle_ai_layer_on(AiCacheLayerKind::Denoise, &ctx);
            assert!(
                app.sidecar.ai_enhance.denoise_enabled,
                "denoise_enabled must be set optimistically before background load completes"
            );
            app.spawn_toggle_ai_layer_on(AiCacheLayerKind::SuperRes, &ctx);
            assert!(
                app.sidecar.ai_enhance.denoise_enabled && app.sidecar.ai_enhance.super_res_enabled,
                "rapid consecutive toggles must retain both enabled flags"
            );
            for _ in 0..80 {
                app.poll(&ctx);
                if app.pending_ai_cache_load.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.sidecar.ai_enhance.denoise_enabled);
            assert!(app.sidecar.ai_enhance.super_res_enabled);

            // 3. Toggling on a missing/corrupt AI cache file reverts the optimistic flag on Err.
            app.sidecar.ai_enhance.remove_cache_file = Some("missing_layer.rawrai".to_owned());
            app.sidecar.ai_enhance.remove_enabled = false;
            app.spawn_toggle_ai_layer_on(AiCacheLayerKind::Remove, &ctx);
            assert!(app.sidecar.ai_enhance.remove_enabled);
            for _ in 0..80 {
                app.poll(&ctx);
                if !app.sidecar.ai_enhance.remove_enabled {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(
                !app.sidecar.ai_enhance.remove_enabled,
                "failed cache load must revert optimistic enabled flag"
            );

            // 4. Mid-decode Batch AI Denoise: pending decode completion with active_ai_layer=None
            //    while an AI layer is enabled must trigger request_resolve_active_ai_layer.
            app.pending_ai_cache_load = None;
            let (dec_tx, dec_rx) = mpsc::channel();
            dec_tx
                .send(Ok(DecodedPhotoBundle {
                    raw_image: make_img("Raw Base"),
                    active_ai_layer: None,
                }))
                .unwrap();
            app.pending = Some((app.photo_session_id, dec_rx));
            app.poll(&ctx);
            assert!(
                app.pending_ai_cache_load.is_some(),
                "decode completion with enabled AI layer and active_ai_layer=None must resolve AI layer"
            );
        });
    }

    #[test]
    fn bulk_sync_folder_keyword_and_metadata_preset_offload_over_threshold() {
        test_app("bulk_sync_kw_meta_offload", |app, folder| {
            let ctx = Context::default();
            let mut paths = Vec::new();
            for i in 0..22 {
                let p = folder.join(format!("OFFLOAD_{i:02}.png"));
                image::RgbImage::from_pixel(16, 16, image::Rgb([60, 70, 80]))
                    .save(&p)
                    .unwrap();
                paths.push(p);
            }

            app.open(folder.to_owned(), &ctx);
            app.select(Some(paths[0].clone()), &ctx);
            app.selected_paths = paths.iter().cloned().collect();

            // 1. apply_keyword_to_selection > threshold
            app.apply_keyword_to_selection("Landscape");
            assert!(
                app.pending_bulk_edit.is_some(),
                "keyword tagging > 20 photos must offload to pending_bulk_edit"
            );
            assert!(
                load_sidecar(&paths[0])
                    .curation
                    .keywords
                    .iter()
                    .any(|k| k == "Landscape"),
                "active photo must be tagged synchronously"
            );
            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_bulk_edit.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_bulk_edit.is_none());
            assert!(
                paths.iter().all(|p| {
                    load_sidecar(p)
                        .curation
                        .keywords
                        .iter()
                        .any(|k| k == "Landscape")
                }),
                "all 22 photos must receive the bulk keyword"
            );

            // 2. apply_metadata_preset_to_selection > threshold
            let preset = rawr_core::MetadataPreset {
                id: "studio".to_owned(),
                name: "Studio Preset".to_owned(),
                creator: "Jane Doe".to_owned(),
                copyright: "2026 Studio".to_owned(),
                caption_prefix: String::new(),
                keywords: vec!["Studio".to_owned()],
            };
            app.selected_paths = paths.iter().cloned().collect();
            app.apply_metadata_preset_to_selection(&preset);
            assert!(
                app.pending_bulk_edit.is_some(),
                "metadata preset > 20 photos must offload to pending_bulk_edit"
            );
            assert_eq!(
                load_sidecar(&paths[0]).curation.creator.as_deref(),
                Some("Jane Doe")
            );
            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_bulk_edit.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_bulk_edit.is_none());
            assert!(
                paths
                    .iter()
                    .all(|p| load_sidecar(p).curation.creator.as_deref() == Some("Jane Doe")),
                "all 22 photos must receive the metadata preset"
            );

            // 3. sync_folder_targets > threshold
            app.recipe.exposure = 0.75;
            app.clipboard_mask = CopySyncMask::default();
            app.sync_folder_targets(paths[1..].to_vec());
            assert!(
                app.pending_bulk_edit.is_some(),
                "sync_folder > 20 photos must offload to pending_bulk_edit"
            );
            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_bulk_edit.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_bulk_edit.is_none());
            assert!(
                paths[1..]
                    .iter()
                    .all(|p| (load_sidecar(p).active_recipe().exposure - 0.75).abs() < 1e-4),
                "all 21 synced photos must receive exposure 0.75"
            );
        });
    }

    #[test]
    fn open_with_include_subfolders_offloads_scan_and_guards_double_launches() {
        test_app("open_subfolders_and_guards", |app, folder| {
            let ctx = Context::default();
            let sub = folder.join("nested");
            std::fs::create_dir_all(&sub).unwrap();
            let top_photo = folder.join("TOP.png");
            let sub_photo = sub.join("NESTED.png");
            image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
                .save(&top_photo)
                .unwrap();
            image::RgbImage::from_pixel(16, 16, image::Rgb([100, 90, 80]))
                .save(&sub_photo)
                .unwrap();

            // open() with include_subfolders=true offloads recursive scan to pending_fs_rescan.
            app.include_subfolders = true;
            app.open(folder.to_owned(), &ctx);
            assert!(
                app.pending_fs_rescan.is_some(),
                "open() with include_subfolders must spawn background fs rescan"
            );
            assert_eq!(app.scope, CatalogScope::FolderRecursive(folder.to_owned()));

            // Low #1 guard: sync_active_folder while scan in progress must not replace it.
            app.library_action(
                LibraryAction {
                    sync_active_folder: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Folder scan already in progress...")
            );

            for _ in 0..200 {
                app.poll(&ctx);
                if app.pending_fs_rescan.is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            assert!(app.pending_fs_rescan.is_none());
            assert_eq!(
                app.entries.len(),
                2,
                "background recursive scan must index both top-level and nested photos"
            );

            // Low #2 guard: save_enhanced_dng_requested while export in progress must bail
            // BEFORE opening any native file dialog.
            let (_dng_tx, dng_rx) = mpsc::channel();
            app.pending_dng_export = Some(dng_rx);
            app.panel_action(
                DevelopPanelOutput {
                    save_enhanced_dng_requested: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert_eq!(
                app.status_banner.as_deref(),
                Some("Enhanced DNG export already in progress...")
            );
        });
    }
}
