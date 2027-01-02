//! Folder-first darkroom shell. The selected sidecar owns committed edits.
//! A working recipe drives interactive previews until the next commit.

mod ai_enhance_merge;
mod ai_masks;
mod ai_matting;
mod ai_models;
mod ai_relight;
mod ai_retouch;
mod astro;
pub(crate) use astro::run_batch as run_astro_batch;
mod atmosphere;
mod batch_denoise;
mod batch_history;
mod brush_save;
mod bursts;
mod client_review;
mod color_anchors;
mod color_proof;
mod compose_actions;
mod compose_ai;
mod cross_frame;
mod decode_gpu;
mod develop_actions;
mod develop_presets_optics;
mod edit_commit;
mod export_actions;
mod follow_subject;
mod history_branches;
mod library_actions;
mod library_batch;
mod library_tools;
mod light_mapping;
mod live_masks;
mod modules_actions;
mod modules_tether_map;
mod navigation;
mod object_edit;
mod personal_style;
mod pixel_review;
mod poll;
mod poll_ai;
mod poll_jobs;
mod poll_media;
mod portable_shoot;
mod publish_gallery;
mod relocation;
mod sensor_dust;
mod session;
mod shoot_tools;
mod smart_fusion;
mod studio;
mod sync_review;
mod time_brush;
mod types;
mod ui_develop_view;
mod ui_frame;
mod ui_shortcuts_menus;
mod ui_topbar_menus;
mod updates;
#[cfg(not(target_os = "macos"))]
mod window_frame;
mod workflow_panels;

#[cfg(test)]
mod tests;

pub(crate) use types::{ModelDownloadTarget, SpeedEditParam};

use crate::batch_dialogs::{
    AiCullResultsDialogState, AutoStackDialogState, BatchRenameDialogState, CopyPasteDialogState,
    FocusCullEntry, SmartCollectionDialogState, TetherSetupDialogState,
};
use crate::canvas::Canvas;
use crate::compose_view::ComposeWorkspaceState;
use crate::develop_panel::DevelopPanelState;
use crate::export_dialog::ExportDialogState;
use crate::i18n::tr;
use crate::import_dialog::ImportDialogState;
use crate::library_view::{
    LibrarySidebarState, LibraryViewState, MetadataPanelState, ThumbnailTextureStore, WorkspaceMode,
};
use crate::macos_edr::{self, DisplayEdrInfo, NativeEdrWindow};
use crate::modules_view::{
    BookViewState, MapViewState, PeopleViewState, PrintViewState, SlideshowState,
    TetherSessionState, VideoPlayerState,
};
use crate::quick_start;
use crate::shortcuts_overlay::ShortcutsOverlayState;
use crate::theme;
use crate::web_gallery_dialog::WebGalleryDialogState;
use egui::{Context, Rect, Ui, Vec2};
use notify::RecommendedWatcher;
use rawr_ai::{GenerativeFillDownloadProgress, HostHardwareSpec, ModelTier};
use rawr_catalog::{
    Album, CatalogEntry, CatalogFilter, CatalogScope, CatalogService, ExifFacets, KeywordNode,
    OsmTileCache, PersonRecord, SmartCollection,
};
use rawr_color::OutputColorSpace;
use rawr_core::{CopySyncMask, EditRecipe, HistoryStack, Preset, SidecarDocument};
use rawr_decode::DecodedImage;
use rawr_export::DecodedPsdDocument;
use rawr_gpu::{OverlayOptions, RawrGpuPipeline, ViewportProxyMode};
use rawr_merge::FocusStackOptions;
use rawr_optics::{LensDatabase, LensfunUpdateSummary};
use rawr_platform::{AppPaths, AppPreferences, PrefsLoadError};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;
use types::{
    ComposeAiTaskResult, DeferredAiLayerCommit, DisplayIccState, DuplicateGroups,
    ExternalEditResult, FaceScanResult, FsRescanResult, GeocodeResult, MAX_HISTORY_ENTRIES,
    OsmTilePayload, OsmTileRequest, PendingAiCacheLoad, PendingAiJob, PendingBatchDenoise,
    PendingBulkEdit, PendingComposeGenFill, PendingExportPrep, PendingFaceDownload,
    PendingMergeJob, PendingModelDownload, PendingPreviewBuild, PendingPublishJob,
    PhotoDecodeResult, PublishStatusSnapshot, SlideshowExportPayload, SmartPreviewBuildResult,
    SoftProofTarget, SpeedEditState, TetherConfigPayload, TetherDetectPayload,
    TetherLiveViewPayload, TetherSettingsPayload, VideoFramePayload, VideoProbePayload,
    WebGalleryJobMsg,
};

pub struct RawrApp {
    render_state: Option<egui_wgpu::RenderState>,
    app_icon: Option<Arc<egui::IconData>>,
    top_bar_icon: Option<egui::TextureHandle>,
    catalog: CatalogService,
    config_dir: Option<PathBuf>,
    data_dir: PathBuf,
    prefs: AppPreferences,
    updater: updates::Updater,
    studio: studio::Studio,
    navigation: navigation::Navigation,
    bursts: bursts::Bursts,
    cross_frame: Option<cross_frame::Session>,
    light_mapping: light_mapping::LightMapping,
    personal_style: personal_style::PersonalStyle,
    time_brush: time_brush::TimeBrush,
    smart_fusion: smart_fusion::SmartFusion,
    astro: astro::Astro,
    portable_shoot: portable_shoot::PortableShoot,
    client_review: client_review::ClientReview,
    history_branches: history_branches::HistoryBranches,
    sensor_dust: sensor_dust::SensorDust,
    follow_subject: follow_subject::FollowSubject,
    atmosphere: atmosphere::Atmosphere,
    object_edit: object_edit::ObjectEdit,
    pixel_review: Option<pixel_review::Review>,
    batch_history: batch_history::BatchHistory,
    prefs_load_error: Option<String>,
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
    raw_original_is_proxy: bool,
    lens_blur_depth: Option<(rawr_core::GeometrySettings, rawr_core::RelightDepth)>,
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
    pending_ai_commit: Option<DeferredAiLayerCommit>,
    /// Receivers of cancelled/superseded AI jobs retained until completion so any newly
    /// written uncommitted `.rawrai` generation file is cleaned up instead of leaked.
    stale_ai_receivers: Vec<(Option<PathBuf>, mpsc::Receiver<types::AiJobMsg>)>,
    active_object_prompt_mask_id: Option<String>,
    queued_object_prompt: Option<rawr_ai::ObjectPromptInput>,
    pending_people_scan: Option<(
        u64,
        Option<PathBuf>,
        mpsc::Receiver<Vec<rawr_ai::DetectedPerson>>,
    )>,
    pending_auto_update_ai_masks: bool,
    pending_batch_denoise: Option<PendingBatchDenoise>,
    pending_relocation: Option<relocation::PendingRelocation>,
    batch_commit: Arc<std::sync::Mutex<()>>,
    active_photo_workers: Arc<AtomicUsize>,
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
    pending_bulk_edit: Option<PendingBulkEdit>,
    pending_smart_preview_build: Option<mpsc::Receiver<SmartPreviewBuildResult>>,
    pending_external_edit: Option<mpsc::Receiver<Result<ExternalEditResult, String>>>,
    pending_module_export: Option<mpsc::Receiver<Result<String, String>>>,
    pending_dng_export: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    pending_export_prep: Option<PendingExportPrep>,
    pending_tether_shutter: Option<mpsc::Receiver<Result<(), String>>>,
    pending_download: Option<PendingModelDownload>,
    pending_download_queue: VecDeque<ModelDownloadTarget>,
    pending_face_download: Option<PendingFaceDownload>,
    pending_gen_fill_delete: Option<mpsc::Receiver<(String, Result<(), String>)>>,
    gen_fill_download_progress: Option<GenerativeFillDownloadProgress>,
    model_download_error: Option<String>,
    sidecar: SidecarDocument,
    sidecar_dirty: bool,
    pending_brush_save: Option<brush_save::PendingBrushSave>,
    brush_writer: Option<brush_save::BrushWriter>,
    sidecar_load_error: Option<String>,
    pending_photo_switch: Option<Option<PathBuf>>,
    pending_selection_paths: Option<HashSet<PathBuf>>,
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
    sync_review: Option<sync_review::Review>,
    shoot_review: Option<shoot_tools::Review>,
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
    pending_tether_captures: VecDeque<PathBuf>,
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
    pending_publish: Option<PendingPublishJob>,
    publish_status_revision: u64,
    pending_publish_status_refresh:
        Option<(u64, Arc<AtomicBool>, mpsc::Receiver<PublishStatusSnapshot>)>,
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
    tat_sample_cache: Option<rawr_gpu::ColorSampleTile>,
    pending_anchor: Option<color_anchors::Pending>,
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
        let (prefs, prefs_load_error) = match AppPreferences::load_checked(&paths.config_dir) {
            Ok(p) => (p, None),
            Err(PrefsLoadError::Missing) => (AppPreferences::default(), None),
            Err(err) => {
                tracing::error!("{err}");
                (AppPreferences::default(), Some(err.to_string()))
            }
        };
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
        app.prefs_load_error = prefs_load_error.clone();
        if let Some(err) = prefs_load_error {
            app.error = Some(err);
        }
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
        app.updater.schedule(&cc.egui_ctx);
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
        let mut catalog = catalog;
        catalog.set_ai_cache_dir(ai_cache_dir.clone());
        let mut import_dialog = ImportDialogState::new();
        import_dialog.options.ai_cache_dir = Some(ai_cache_dir.clone());
        let mut app = Self {
            render_state,
            app_icon: None,
            top_bar_icon: None,
            catalog,
            config_dir: None,
            data_dir,
            prefs: AppPreferences::default(),
            updater: updates::Updater::default(),
            studio: studio::Studio::default(),
            navigation: Default::default(),
            bursts: Default::default(),
            cross_frame: None,
            light_mapping: Default::default(),
            personal_style: Default::default(),
            time_brush: Default::default(),
            smart_fusion: Default::default(),
            astro: Default::default(),
            portable_shoot: Default::default(),
            client_review: Default::default(),
            history_branches: Default::default(),
            sensor_dust: Default::default(),
            follow_subject: Default::default(),
            atmosphere: Default::default(),
            object_edit: Default::default(),
            pixel_review: None,
            batch_history: Default::default(),
            prefs_load_error: None,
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
            raw_original_is_proxy: false,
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
            pending_ai_commit: None,
            stale_ai_receivers: Vec::new(),
            active_object_prompt_mask_id: None,
            queued_object_prompt: None,
            pending_people_scan: None,
            pending_auto_update_ai_masks: false,
            pending_batch_denoise: None,
            pending_relocation: None,
            batch_commit: Default::default(),
            active_photo_workers: Arc::new(AtomicUsize::new(0)),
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
            pending_gen_fill_delete: None,
            gen_fill_download_progress: None,
            model_download_error: None,
            sidecar: SidecarDocument::default(),
            sidecar_dirty: false,
            pending_brush_save: None,
            brush_writer: None,
            sidecar_load_error: None,
            pending_photo_switch: None,
            pending_selection_paths: None,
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
            import_dialog,
            copy_paste_dialog: CopyPasteDialogState::new(),
            sync_review: None,
            shoot_review: None,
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
            pending_tether_captures: VecDeque::new(),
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
            publish_status_revision: 0,
            pending_publish_status_refresh: None,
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
            pending_anchor: None,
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
}

impl Drop for RawrApp {
    fn drop(&mut self) {
        if self.pending_brush_save.is_some()
            && let Err(error) = self.persist_sidecar_if_dirty()
        {
            tracing::error!(%error, "Could not finish saving brush edits on shutdown");
        }
        if let Some(writer) = self.brush_writer.take() {
            writer.shutdown();
        }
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

impl eframe::App for RawrApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.frame(ui);
    }

    fn on_exit(&mut self) {
        if !self.drain_branch_save() {
            tracing::error!("Could not save editing branches on exit");
        }
        self.updater = Default::default();
        self.astro = Default::default();
        self.shoot_review = None;
        self.sync_review = None;
        self.bursts = Default::default();
        self.personal_style.cancel();
        self.cancel_relocation();
        self.import_dialog.cancel_ingest();
        if let Err(error) = self.persist_sidecar_if_dirty() {
            tracing::error!(%error, "Could not save edits on exit");
        }
        let _ = self.autosave_compose_if_dirty();
        self.cancel_active_photo_async_jobs();
        if let Some(job) = self.pending_batch_denoise.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        if let Some(job) = self.pending_preview_build.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        if let Some(job) = self.pending_publish.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        if let Some((_, cancel, _)) = self.pending_publish_status_refresh.take() {
            cancel.store(true, Ordering::Release);
        }
        self.batch_rename_dialog.cancel_pending_preview();
        self.cancel_model_downloads();
        self.export.cancel_all_batches();
    }
}

fn detect_nvidia_gpu(vendor: u32, name: &str) -> bool {
    vendor == 0x10DE || name.to_ascii_lowercase().contains("nvidia")
}
