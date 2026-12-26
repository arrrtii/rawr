//! Library Grid, Folder Browser, Filter/Sort Bar, Bottom Filmstrip, and Side-by-Side
//! Compare View for `rawr` (Phase 1 fast culling & folder-first catalog workflow).

use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, ColorImage, CornerRadius, FontId, Margin, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use rawr_catalog::{
    Album, CatalogEntry, CatalogFilter, CatalogScope, ExifFacets, KeywordNode, PersonRecord,
    PublishItemStatus, PublishServiceRecord, SmartCollection, SortField, ThumbnailCache,
    ThumbnailRgba, builtin_keyword_sets,
};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

const COLOR_PICKED: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_REJECTED: Color32 = Color32::from_rgb(239, 68, 68);
const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_STAR_OFF: Color32 = Color32::from_gray(96);
const COLOR_EDITED: Color32 = Color32::from_rgb(129, 140, 248);
const COLOR_QUICK_COLLECTION: Color32 = Color32::from_rgb(245, 245, 250);
const COLOR_LOCK_AMBER: Color32 = Color32::from_rgb(217, 119, 6);
const COLOR_BADGE_SP: Color32 = Color32::from_rgb(52, 211, 153);
const COLOR_BADGE_VID: Color32 = Color32::from_rgb(251, 191, 36);
const COLOR_BADGE_GPS: Color32 = Color32::from_rgb(56, 189, 248);
const COLOR_PUBLISH_NEW: Color32 = Color32::from_rgb(34, 211, 238);
const COLOR_PUBLISH_MOD: Color32 = Color32::from_rgb(245, 158, 11);
const COLOR_PUBLISH_OK: Color32 = Color32::from_rgb(52, 211, 153);

const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
const MAX_UPLOADS_PER_FRAME: usize = 24;
/// Maximum number of concurrent background Rayon thumbnail decode jobs.
const MAX_IN_FLIGHT_THUMBS: usize = 24;
/// Maximum number of Library/Filmstrip/Compare thumbnail textures kept resident in GPU memory.
pub const MAX_THUMBNAIL_TEXTURES: usize = 300;

/// Top-level workspace layout mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkspaceMode {
    Library,
    #[default]
    Develop,
    Compose,
    Compare,
    Survey,
    People,
    Map,
    Print,
    Book,
    Slideshow,
}

impl WorkspaceMode {
    pub const PRIMARY: [Self; 5] = [
        Self::Library,
        Self::Develop,
        Self::Compose,
        Self::Compare,
        Self::Survey,
    ];
    pub const MODULES: [Self; 5] = [
        Self::People,
        Self::Map,
        Self::Print,
        Self::Book,
        Self::Slideshow,
    ];
    pub const ALL: [Self; 10] = [
        Self::Library,
        Self::Develop,
        Self::Compose,
        Self::Compare,
        Self::Survey,
        Self::People,
        Self::Map,
        Self::Print,
        Self::Book,
        Self::Slideshow,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Library => "Library",
            Self::Develop => "Develop",
            Self::Compose => "Compose",
            Self::Compare => "Compare",
            Self::Survey => "Survey",
            Self::People => "People",
            Self::Map => "Map",
            Self::Print => "Print",
            Self::Book => "Book",
            Self::Slideshow => "Slideshow",
        }
    }
}

/// Asynchronous bounded LRU GPU texture cache for Library Grid, Filmstrip, and Compare thumbnails.
pub struct ThumbnailTextureStore {
    textures: HashMap<PathBuf, (TextureHandle, u64)>,
    access_clock: u64,
    max_textures: usize,
    in_flight: HashSet<PathBuf>,
    generation: Arc<AtomicU64>,
    has_deferred: bool,
    tx: Sender<(u64, PathBuf, Option<ThumbnailRgba>)>,
    rx: Receiver<(u64, PathBuf, Option<ThumbnailRgba>)>,
}

impl Default for ThumbnailTextureStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ThumbnailTextureStore {
    pub fn new() -> Self {
        Self::with_capacity(MAX_THUMBNAIL_TEXTURES)
    }

    pub fn with_capacity(max_textures: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            textures: HashMap::new(),
            access_clock: 0,
            max_textures,
            in_flight: HashSet::new(),
            generation: Arc::new(AtomicU64::new(0)),
            has_deferred: false,
            tx,
            rx,
        }
    }

    fn evict_if_over_capacity(&mut self) {
        while self.textures.len() > self.max_textures {
            let Some(oldest_key) = self
                .textures
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(path, _)| path.clone())
            else {
                break;
            };
            self.textures.remove(&oldest_key);
        }
    }

    /// Drains completed background thumbnail decodes and uploads them to egui GPU textures.
    pub fn poll_uploads(&mut self, ctx: &egui::Context) {
        let current_gen = self.generation.load(Ordering::Acquire);
        let mut uploaded = 0usize;
        let mut freed_slots = 0usize;
        while uploaded < MAX_UPLOADS_PER_FRAME {
            let Ok((msg_gen, path, maybe_thumb)) = self.rx.try_recv() else {
                break;
            };
            if msg_gen != current_gen {
                continue;
            }
            if self.in_flight.remove(&path) {
                freed_slots += 1;
            }
            let Some(thumb) = maybe_thumb else {
                continue;
            };
            let image = ColorImage::from_rgba_unmultiplied(
                [thumb.width as usize, thumb.height as usize],
                &thumb.rgba,
            );
            let tex_name = format!("rawr_thumb:{}", thumb.path.display());
            let handle = ctx.load_texture(tex_name, image, TextureOptions::LINEAR);
            self.access_clock = self.access_clock.saturating_add(1);
            self.textures
                .insert(thumb.path, (handle, self.access_clock));
            self.evict_if_over_capacity();
            uploaded += 1;
        }
        if uploaded == MAX_UPLOADS_PER_FRAME || (freed_slots > 0 && self.has_deferred) {
            self.has_deferred = false;
            ctx.request_repaint();
        }
    }

    /// Returns a cached texture immediately, or dispatches a background `rayon` task to
    /// extract/load a 384px thumbnail from `cache` and requests repaint upon completion.
    pub fn get_or_request(
        &mut self,
        path: &Path,
        cache: &ThumbnailCache,
        ctx: &egui::Context,
    ) -> Option<&TextureHandle> {
        if self.textures.contains_key(path) {
            self.access_clock = self.access_clock.saturating_add(1);
            let ts = self.access_clock;
            if let Some((handle, last_used)) = self.textures.get_mut(path) {
                *last_used = ts;
                return Some(&*handle);
            }
        }
        if !self.in_flight.contains(path) {
            if self.in_flight.len() >= MAX_IN_FLIGHT_THUMBS {
                self.has_deferred = true;
                return None;
            }
            let owned_path = path.to_path_buf();
            self.in_flight.insert(owned_path.clone());
            let cache_clone = cache.clone();
            let tx = self.tx.clone();
            let ctx_clone = ctx.clone();
            let generation = Arc::clone(&self.generation);
            let expected_gen = generation.load(Ordering::Acquire);
            rayon::spawn(move || {
                if generation.load(Ordering::Acquire) != expected_gen {
                    return;
                }
                let thumb = cache_clone.get_or_generate(&owned_path, 384);
                if generation.load(Ordering::Acquire) != expected_gen {
                    return;
                }
                let _ = tx.send((expected_gen, owned_path, thumb));
                ctx_clone.request_repaint();
            });
        }
        None
    }

    /// Returns an already-uploaded texture handle without dispatching a new load.
    pub fn get(&self, path: &Path) -> Option<&TextureHandle> {
        self.textures.get(path).map(|(handle, _)| handle)
    }

    /// Number of thumbnail textures currently resident in GPU memory.
    #[allow(dead_code)]
    pub fn cached_texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of background thumbnail decode jobs currently in flight.
    #[allow(dead_code)]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Invalidates a single photo thumbnail so it will be regenerated on next view.
    pub fn invalidate(&mut self, path: &Path) {
        self.textures.remove(path);
        self.in_flight.remove(path);
    }

    /// Clears all cached textures and pending request tracking (e.g. on folder change),
    /// incrementing the generation counter so any stale in-flight Rayon tasks abort cleanly.
    pub fn clear(&mut self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.textures.clear();
        self.in_flight.clear();
        self.has_deferred = false;
        while self.rx.try_recv().is_ok() {}
    }
}

/// Spray-Can Painter mode for rapid click-to-paint batch edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PainterMode {
    #[default]
    Off,
    Rating,
    Flag,
    Label,
    Keyword,
    Preset,
}

impl PainterMode {
    #[cfg(test)]
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Rating,
        Self::Flag,
        Self::Label,
        Self::Keyword,
        Self::Preset,
    ];

    pub const ACTIVE: [Self; 5] = [
        Self::Rating,
        Self::Flag,
        Self::Label,
        Self::Keyword,
        Self::Preset,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Rating => "Rating",
            Self::Flag => "Flag",
            Self::Label => "Label",
            Self::Keyword => "Keyword",
            Self::Preset => "Preset",
        }
    }
}

/// Persistent UI state for Library pro workflow tools: Quick Collection count,
/// Filter Lock, background preview builder status, Metadata Presets, and Painter tool.
#[derive(Debug, Clone)]
pub struct LibraryViewState {
    pub quick_collection_count: usize,
    pub filter_locked: bool,
    pub preview_build_status: Option<(usize, usize)>,
    pub metadata_presets: Vec<rawr_core::MetadataPreset>,
    pub selected_metadata_preset_idx: usize,
    pub painter_mode: PainterMode,
    pub painter_rating: u8,
    pub painter_flag: PickFlag,
    pub painter_label: ColorLabel,
    pub painter_keyword: String,
    pub painter_preset_idx: usize,
    pub available_preset_names: Vec<String>,
    pub publish_services: Vec<PublishServiceRecord>,
    pub active_publish_service_id: Option<i64>,
    pub active_publish_pending_count: usize,
    pub active_publish_statuses: HashMap<PathBuf, PublishItemStatus>,
    pub publish_running: Option<(usize, usize)>,
    pub new_publish_name: String,
    pub show_new_publish_form: bool,
}

impl Default for LibraryViewState {
    fn default() -> Self {
        Self {
            quick_collection_count: 0,
            filter_locked: false,
            preview_build_status: None,
            metadata_presets: rawr_core::builtin_metadata_presets(),
            selected_metadata_preset_idx: 0,
            painter_mode: PainterMode::Off,
            painter_rating: 5,
            painter_flag: PickFlag::Picked,
            painter_label: ColorLabel::Green,
            painter_keyword: String::new(),
            painter_preset_idx: 0,
            available_preset_names: Vec::new(),
            publish_services: Vec::new(),
            active_publish_service_id: None,
            active_publish_pending_count: 0,
            active_publish_statuses: HashMap::new(),
            publish_running: None,
            new_publish_name: String::new(),
            show_new_publish_form: false,
        }
    }
}

/// Rapid non-destructive Develop nudges & actions triggered from the Library Quick Develop panel.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum QuickDevelopOp {
    ExposureDelta(f32),
    ContrastDelta(f32),
    TempDelta(f32),
    VibranceDelta(f32),
    ApplyPreset(rawr_core::Preset),
    AutoTone,
    ToggleBw,
    ResetAll,
}

/// User interactions emitted by the Library, Filmstrip, Compare, and Survey UI panels.
#[derive(Debug, Default, Clone)]
pub struct LibraryAction {
    pub open_quick_start: bool,
    pub open_folder_dialog: bool,
    pub navigate_folder: Option<PathBuf>,
    pub select_photo: Option<PathBuf>,
    pub open_in_develop: Option<PathBuf>,
    pub set_compare_secondary: Option<PathBuf>,
    pub filter_changed: bool,
    pub quick_rate: Option<(PathBuf, u8)>,
    pub quick_flag: Option<(PathBuf, PickFlag)>,
    pub trash_photo: Option<PathBuf>,
    pub batch_export_filtered: bool,

    // -- DAM / Import / Scope -------------------------------------------------
    pub open_import_dialog: bool,
    pub set_scope: Option<CatalogScope>,
    pub toggle_include_subfolders: Option<bool>,

    // -- Albums ---------------------------------------------------------------
    pub create_album: Option<String>,
    pub rename_album: Option<(i64, String)>,
    pub delete_album: Option<i64>,
    pub add_to_album: Option<(i64, Vec<PathBuf>)>,
    pub remove_from_album: Option<(i64, Vec<PathBuf>)>,

    // -- Smart Collections ----------------------------------------------------
    pub open_new_smart_collection: bool,
    pub open_edit_smart_collection: Option<i64>,
    pub delete_smart_collection: Option<i64>,

    // -- Multi-Select & Bulk Operations ---------------------------------------
    pub click_photo: Option<(PathBuf, bool, bool)>,
    pub select_all_visible: bool,
    pub clear_multi_selection: bool,
    pub bulk_rate: Option<u8>,
    pub bulk_flag: Option<PickFlag>,
    pub bulk_color_label: Option<ColorLabel>,
    pub bulk_trash: bool,
    pub batch_export_selected: bool,
    pub open_batch_rename: bool,
    pub open_copy_settings: bool,
    pub open_paste_settings: bool,
    pub open_sync_selected: bool,
    pub open_survey_mode: bool,
    pub remove_from_survey: Option<PathBuf>,

    // -- Photo Stacks ---------------------------------------------------------
    pub stack_selected: bool,
    pub unstack_paths: Option<Vec<PathBuf>>,
    pub promote_stack_top: Option<PathBuf>,
    pub toggle_stack_expand: Option<i64>,

    // -- Keywords & Metadata Inspector ----------------------------------------
    #[allow(clippy::type_complexity)]
    pub update_metadata: Option<(PathBuf, Option<String>, Option<String>, Vec<String>)>,
    pub toggle_metadata_panel: bool,

    // -- Quick Develop & Filmstrip Poweruser Controls -------------------------
    pub quick_develop: Option<QuickDevelopOp>,
    pub toggle_auto_advance: bool,

    // -- Studio File Management, AI Culling, Smart Previews & Keywords --------
    pub create_subfolder: Option<String>,
    pub rename_subfolder: Option<(PathBuf, String)>,
    pub move_photos_to_folder: Option<Vec<PathBuf>>,
    pub sync_active_folder: bool,
    pub open_auto_stack_dialog: bool,
    /// Paths to build Smart Previews for; an empty `Vec` targets the active selection / view.
    pub build_smart_previews: Option<Vec<PathBuf>>,
    pub edit_in_external: Option<PathBuf>,
    pub run_ai_focus_cull: bool,
    pub run_duplicate_finder: bool,
    pub open_tether_setup: bool,
    pub toggle_secondary_window: bool,
    pub set_reference_photo: Option<PathBuf>,
    pub filter_keyword_path: Option<String>,
    pub apply_keyword_slot: Option<String>,

    // -- Batch AI Denoise -----------------------------------------------------
    pub batch_ai_denoise_requested: bool,
    pub cancel_batch_ai_denoise: bool,

    // -- Quick Collection, Preview Builder, Metadata Presets & Painter Tool ---
    pub toggle_quick_collection: Option<PathBuf>,
    pub clear_quick_collection: bool,
    pub build_previews_requested: bool,
    pub cancel_build_previews: bool,
    pub apply_metadata_preset: Option<rawr_core::MetadataPreset>,
    pub paint_photo: Option<PathBuf>,

    // -- Publish Services & Web Gallery ---------------------------------------
    pub create_publish_service: Option<String>,
    pub delete_publish_service: Option<i64>,
    /// Target service ID and photo paths to add; an empty `Vec` targets the active selection/photo.
    pub add_to_publish_service: Option<(i64, Vec<PathBuf>)>,
    pub remove_from_publish_service: Option<(i64, Vec<PathBuf>)>,
    pub run_publish_service: Option<i64>,
    pub open_web_gallery_dialog: bool,
}

impl LibraryAction {
    /// Merges another `LibraryAction` into `self` (later non-None actions take precedence).
    pub fn merge(&mut self, other: Self) {
        self.open_quick_start |= other.open_quick_start;
        self.open_folder_dialog |= other.open_folder_dialog;
        if other.navigate_folder.is_some() {
            self.navigate_folder = other.navigate_folder;
        }
        if other.select_photo.is_some() {
            self.select_photo = other.select_photo;
        }
        if other.open_in_develop.is_some() {
            self.open_in_develop = other.open_in_develop;
        }
        if other.set_compare_secondary.is_some() {
            self.set_compare_secondary = other.set_compare_secondary;
        }
        self.filter_changed |= other.filter_changed;
        if other.quick_rate.is_some() {
            self.quick_rate = other.quick_rate;
        }
        if other.quick_flag.is_some() {
            self.quick_flag = other.quick_flag;
        }
        if other.trash_photo.is_some() {
            self.trash_photo = other.trash_photo;
        }
        self.batch_export_filtered |= other.batch_export_filtered;

        self.open_import_dialog |= other.open_import_dialog;
        if other.set_scope.is_some() {
            self.set_scope = other.set_scope;
        }
        if other.toggle_include_subfolders.is_some() {
            self.toggle_include_subfolders = other.toggle_include_subfolders;
        }

        if other.create_album.is_some() {
            self.create_album = other.create_album;
        }
        if other.rename_album.is_some() {
            self.rename_album = other.rename_album;
        }
        if other.delete_album.is_some() {
            self.delete_album = other.delete_album;
        }
        if other.add_to_album.is_some() {
            self.add_to_album = other.add_to_album;
        }
        if other.remove_from_album.is_some() {
            self.remove_from_album = other.remove_from_album;
        }

        self.open_new_smart_collection |= other.open_new_smart_collection;
        if other.open_edit_smart_collection.is_some() {
            self.open_edit_smart_collection = other.open_edit_smart_collection;
        }
        if other.delete_smart_collection.is_some() {
            self.delete_smart_collection = other.delete_smart_collection;
        }

        if other.click_photo.is_some() {
            self.click_photo = other.click_photo;
        }
        self.select_all_visible |= other.select_all_visible;
        self.clear_multi_selection |= other.clear_multi_selection;
        if other.bulk_rate.is_some() {
            self.bulk_rate = other.bulk_rate;
        }
        if other.bulk_flag.is_some() {
            self.bulk_flag = other.bulk_flag;
        }
        if other.bulk_color_label.is_some() {
            self.bulk_color_label = other.bulk_color_label;
        }
        self.bulk_trash |= other.bulk_trash;
        self.batch_export_selected |= other.batch_export_selected;
        self.open_batch_rename |= other.open_batch_rename;
        self.open_copy_settings |= other.open_copy_settings;
        self.open_paste_settings |= other.open_paste_settings;
        self.open_sync_selected |= other.open_sync_selected;
        self.open_survey_mode |= other.open_survey_mode;
        if other.remove_from_survey.is_some() {
            self.remove_from_survey = other.remove_from_survey;
        }

        self.stack_selected |= other.stack_selected;
        if other.unstack_paths.is_some() {
            self.unstack_paths = other.unstack_paths;
        }
        if other.promote_stack_top.is_some() {
            self.promote_stack_top = other.promote_stack_top;
        }
        if other.toggle_stack_expand.is_some() {
            self.toggle_stack_expand = other.toggle_stack_expand;
        }

        if other.update_metadata.is_some() {
            self.update_metadata = other.update_metadata;
        }
        self.toggle_metadata_panel |= other.toggle_metadata_panel;

        if other.quick_develop.is_some() {
            self.quick_develop = other.quick_develop;
        }
        self.toggle_auto_advance |= other.toggle_auto_advance;

        if other.create_subfolder.is_some() {
            self.create_subfolder = other.create_subfolder;
        }
        if other.rename_subfolder.is_some() {
            self.rename_subfolder = other.rename_subfolder;
        }
        if other.move_photos_to_folder.is_some() {
            self.move_photos_to_folder = other.move_photos_to_folder;
        }
        self.sync_active_folder |= other.sync_active_folder;
        self.open_auto_stack_dialog |= other.open_auto_stack_dialog;
        if other.build_smart_previews.is_some() {
            self.build_smart_previews = other.build_smart_previews;
        }
        if other.edit_in_external.is_some() {
            self.edit_in_external = other.edit_in_external;
        }
        self.run_ai_focus_cull |= other.run_ai_focus_cull;
        self.run_duplicate_finder |= other.run_duplicate_finder;
        self.open_tether_setup |= other.open_tether_setup;
        self.toggle_secondary_window |= other.toggle_secondary_window;
        if other.set_reference_photo.is_some() {
            self.set_reference_photo = other.set_reference_photo;
        }
        if other.filter_keyword_path.is_some() {
            self.filter_keyword_path = other.filter_keyword_path;
        }
        if other.apply_keyword_slot.is_some() {
            self.apply_keyword_slot = other.apply_keyword_slot;
        }
        self.batch_ai_denoise_requested |= other.batch_ai_denoise_requested;
        self.cancel_batch_ai_denoise |= other.cancel_batch_ai_denoise;
        if other.toggle_quick_collection.is_some() {
            self.toggle_quick_collection = other.toggle_quick_collection;
        }
        self.clear_quick_collection |= other.clear_quick_collection;
        self.build_previews_requested |= other.build_previews_requested;
        self.cancel_build_previews |= other.cancel_build_previews;
        if other.apply_metadata_preset.is_some() {
            self.apply_metadata_preset = other.apply_metadata_preset;
        }
        if other.paint_photo.is_some() {
            self.paint_photo = other.paint_photo;
        }
        if other.create_publish_service.is_some() {
            self.create_publish_service = other.create_publish_service;
        }
        if other.delete_publish_service.is_some() {
            self.delete_publish_service = other.delete_publish_service;
        }
        if other.add_to_publish_service.is_some() {
            self.add_to_publish_service = other.add_to_publish_service;
        }
        if other.remove_from_publish_service.is_some() {
            self.remove_from_publish_service = other.remove_from_publish_service;
        }
        if other.run_publish_service.is_some() {
            self.run_publish_service = other.run_publish_service;
        }
        self.open_web_gallery_dialog |= other.open_web_gallery_dialog;
    }
}

fn summary_row(ui: &mut egui::Ui, label: &str, count: usize, value_color: Color32) {
    let row_size = Vec2::new(ui.available_width(), ui.spacing().interact_size.y);
    ui.allocate_ui_with_layout(row_size, egui::Layout::right_to_left(Align::Center), |ui| {
        ui.label(
            RichText::new(count.to_string())
                .monospace()
                .strong()
                .size(11.5)
                .color(value_color),
        );
        ui.with_layout(egui::Layout::left_to_right(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new(label).size(11.5).color(theme::TEXT_MUTED))
                    .truncate(),
            );
        });
    });
}

/// Standalone filmstrip for callers that supply a single selection and no shared filter.
#[cfg_attr(not(test), allow(dead_code, reason = "Single-selection filmstrip API"))]
pub fn render_filmstrip_bar(
    ui: &mut egui::Ui,
    entries: &[CatalogEntry],
    selected_path: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    scope_label: &str,
    auto_advance: bool,
) -> LibraryAction {
    let key = ui.make_persistent_id("rawr_filmstrip_filter");
    let mut filter = ui.data_mut(|d| d.get_temp::<CatalogFilter>(key).unwrap_or_default());
    let action = render_filmstrip_bar_with_filter(
        ui,
        entries,
        selected_path,
        thumbs,
        cache,
        scope_label,
        auto_advance,
        &mut filter,
        &HashSet::new(),
    );
    if action.filter_changed {
        ui.data_mut(|d| d.insert_temp(key, filter));
    }
    action
}

fn filmstrip_preset(filter: &CatalogFilter) -> &'static str {
    if !filter.search_text.is_empty()
        || filter.camera_model.is_some()
        || filter.lens.is_some()
        || filter.keyword.is_some()
        || filter.capture_date.is_some()
        || filter.color_label.is_some()
    {
        return "Custom Filter";
    }
    match (filter.flag, filter.min_rating, filter.edited_only) {
        (None, 0, false) => "All",
        (Some(PickFlag::Picked), 0, false) => "Picked",
        (None, 1, false) => "Rated",
        (None, 0, true) => "Edited",
        _ => "Custom Filter",
    }
}

fn reset_catalog_filters(filter: &mut CatalogFilter) {
    filter.min_rating = 0;
    filter.flag = None;
    filter.color_label = None;
    filter.edited_only = false;
    filter.search_text.clear();
    filter.camera_model = None;
    filter.lens = None;
    filter.keyword = None;
    filter.capture_date = None;
}

fn paint_vector_flag(painter: &egui::Painter, center: Pos2, flag: PickFlag, ink: Color32) {
    let p = |x, y| center + Vec2::new(x, y);
    let stroke = Stroke::new(1.0, ink);
    painter.line_segment([p(-4.5, -6.0), p(-4.5, 6.0)], stroke);
    let points = vec![p(-4.5, -5.0), p(4.5, -5.0), p(4.5, 1.0), p(-4.5, 1.0)];
    let filled = flag == PickFlag::Picked;
    painter.add(egui::Shape::convex_polygon(
        points,
        if filled { ink } else { Color32::TRANSPARENT },
        stroke,
    ));
    if flag == PickFlag::Rejected {
        painter.line_segment([p(-2.0, -4.0), p(2.0, 0.0)], stroke);
        painter.line_segment([p(-2.0, 0.0), p(2.0, -4.0)], stroke);
    }
}

fn filmstrip_filters(ui: &mut egui::Ui, filter: &mut CatalogFilter) -> bool {
    let mut changed = false;
    ui.spacing_mut().item_spacing.x = 1.0;
    ui.spacing_mut().interact_size.y = 18.0;
    ui.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
    ui.spacing_mut().icon_width = 10.0;
    let preset = filmstrip_preset(filter);
    egui::ComboBox::from_id_salt("rawr_strip_preset")
        .width(100.0)
        .selected_text(RichText::new(tr(preset)).size(10.5))
        .show_ui(ui, |ui| {
            for name in ["All", "Picked", "Rated", "Edited"] {
                if ui
                    .selectable_label(preset == name, RichText::new(tr(name)).size(11.0))
                    .clicked()
                    && preset != name
                {
                    reset_catalog_filters(filter);
                    filter.flag = (name == "Picked").then_some(PickFlag::Picked);
                    filter.min_rating = u8::from(name == "Rated");
                    filter.edited_only = name == "Edited";
                    changed = true;
                }
            }
        });
    ui.add_space(6.0);
    for label in ColorLabel::ALL
        .into_iter()
        .rev()
        .filter(|l| *l != ColorLabel::None)
    {
        let (rect, response) = ui.allocate_exact_size(Vec2::new(13.0, 18.0), Sense::click());
        let square = Rect::from_center_size(rect.center(), Vec2::splat(8.0));
        let [r, g, b] = label.rgb();
        let active = filter.color_label == Some(label);
        ui.painter().rect(
            square,
            0,
            Color32::from_rgb(r, g, b),
            Stroke::new(1.0, theme::BG_DEEP),
            StrokeKind::Outside,
        );
        if active || response.hovered() {
            ui.painter().rect_stroke(
                square.expand(1.0),
                0,
                Stroke::new(
                    if active { 1.5 } else { 1.0 },
                    if active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_MUTED
                    },
                ),
                StrokeKind::Outside,
            );
        }
        if response
            .on_hover_text(tr(label.to_xmp_str().unwrap_or_default()))
            .clicked()
        {
            filter.color_label = (!active).then_some(label);
            changed = true;
        }
    }
    ui.add_space(6.0);
    for star in (1..=5).rev() {
        let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 18.0), Sense::click());
        let ink = if response.hovered() {
            Color32::WHITE
        } else if filter.min_rating >= star {
            COLOR_STAR_ON
        } else {
            COLOR_STAR_OFF
        };
        crate::widgets::paint_five_point_star(ui.painter(), rect.center(), 6.0, ink, true);
        if response
            .on_hover_text(tr_format!(
                "At least {0} stars (click again to clear)",
                star
            ))
            .clicked()
        {
            filter.min_rating = if filter.min_rating == star { 0 } else { star };
            changed = true;
        }
    }
    ui.label(RichText::new(">=").size(10.5).color(theme::TEXT_MUTED));
    ui.add_space(6.0);
    for flag in [PickFlag::Rejected, PickFlag::Unflagged, PickFlag::Picked] {
        let (rect, response) = ui.allocate_exact_size(Vec2::new(16.0, 18.0), Sense::click());
        let active = filter.flag == Some(flag);
        let ink = if active {
            Color32::WHITE
        } else if response.hovered() {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        paint_vector_flag(ui.painter(), rect.center(), flag, ink);
        if response.on_hover_text(tr(flag.label())).clicked() {
            filter.flag = (!active).then_some(flag);
            changed = true;
        }
    }
    ui.add_space(4.0);
    ui.label(
        RichText::new(tr("Filter :"))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );
    changed
}

fn paint_slide_badges(painter: &egui::Painter, well: Rect, entry: &CatalogEntry) {
    let mut center = well.right_bottom() - Vec2::splat(7.5);
    let ink = theme::TEXT_PRIMARY;
    let stroke = Stroke::new(1.0, ink);
    let bg = Color32::from_black_alpha(185);
    if entry.in_quick_collection {
        painter.circle_filled(center, 5.0, bg);
        painter.circle_filled(center, 2.5, ink);
        center.x -= 13.0;
    }
    if entry.is_edited {
        // CatalogEntry records edits but does not distinguish crops.
        painter.rect_filled(Rect::from_center_size(center, Vec2::splat(12.0)), 1, bg);
        let p = |x, y| center + Vec2::new(x, y);
        painter.add(egui::Shape::line(
            vec![p(-2.5, -4.5), p(-2.5, 2.5), p(4.5, 2.5)],
            stroke,
        ));
        painter.add(egui::Shape::line(
            vec![p(-4.5, -2.5), p(2.5, -2.5), p(2.5, 4.5)],
            stroke,
        ));
        center.x -= 14.0;
        painter.rect_filled(Rect::from_center_size(center, Vec2::splat(12.0)), 1, bg);
        let p = |x, y| center + Vec2::new(x, y);
        painter.line_segment([p(-4.5, -2.0), p(0.0, -2.0)], stroke);
        painter.line_segment([p(-2.0, -4.5), p(-2.0, 0.0)], stroke);
        painter.line_segment([p(-3.0, 4.5), p(3.0, -4.5)], stroke);
        painter.line_segment([p(0.5, 2.5), p(4.5, 2.5)], stroke);
    }
}

fn paint_slide(
    ui: &egui::Ui,
    response: &egui::Response,
    entry: &CatalogEntry,
    index: usize,
    texture: Option<&TextureHandle>,
    active: bool,
    selected: bool,
) {
    let painter = ui.painter();
    let rect = response.rect;
    let mat = if active {
        theme::SLIDE_MAT_ACTIVE
    } else if selected {
        Color32::from_gray(138)
    } else {
        let base = if response.hovered() {
            Color32::from_gray(98)
        } else {
            theme::SLIDE_MAT_IDLE
        };
        if entry.color_label == ColorLabel::None {
            base
        } else {
            let [r, g, b] = entry.color_label.rgb();
            base.lerp_to_gamma(Color32::from_rgb(r, g, b), 0.22)
        }
    };
    painter.rect(
        rect,
        0,
        mat,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    let light = active || selected;
    let ink = if light {
        theme::BORDER_HAIRLINE
    } else {
        theme::TEXT_PRIMARY
    };
    painter.text(
        rect.left_top() + Vec2::new(5.0, 8.0),
        Align2::LEFT_CENTER,
        index.to_string(),
        FontId::proportional(9.5),
        if light { ink } else { Color32::from_gray(180) },
    );
    let well = Rect::from_min_max(
        rect.left_top() + Vec2::new(4.0, 15.0),
        rect.right_bottom() - Vec2::new(4.0, 14.0),
    );
    painter.rect_filled(well, 0, Color32::from_gray(20));
    if let Some(tex) = texture {
        let tint = if entry.flag == PickFlag::Rejected {
            Color32::from_white_alpha(110)
        } else {
            Color32::WHITE
        };
        painter.image(
            tex.id(),
            aspect_fit_rect(well, tex.resolution_vec2()),
            UV_FULL,
            tint,
        );
    } else {
        painter.text(
            well.center(),
            Align2::CENTER_CENTER,
            "...",
            FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );
    }
    paint_slide_badges(painter, well, entry);
    let y = rect.bottom() - 7.0;
    for i in 0..entry.rating.min(5) {
        painter.circle_filled(
            Pos2::new(rect.left() + 6.0 + 4.0 * f32::from(i), y),
            1.1,
            ink,
        );
    }
    if entry.flag != PickFlag::Unflagged {
        let p = |x, dy| Pos2::new(rect.right() - 9.0 + x, y + dy);
        let stroke = Stroke::new(1.25, ink);
        if entry.flag == PickFlag::Picked {
            painter.add(egui::Shape::line(
                vec![p(-3.0, 0.0), p(-1.0, 2.0), p(3.5, -2.5)],
                stroke,
            ));
        } else {
            painter.line_segment([p(-2.5, -2.5), p(2.5, 2.5)], stroke);
            painter.line_segment([p(-2.5, 2.5), p(2.5, -2.5)], stroke);
        }
    }
}

fn filmstrip_readout(
    ui: &mut egui::Ui,
    scope: &str,
    position: usize,
    total: usize,
    selected: usize,
    filename: &str,
) {
    let status = tr_format!(
        "   {0} of {1} photos / {2} selected / ",
        position,
        total,
        selected
    );
    let font = FontId::proportional(10.5);
    let rect = ui.available_rect_before_wrap();
    if rect.width() < 1.0 {
        return;
    }
    let painter = ui.painter_at(rect);
    let counts = painter.layout_no_wrap(status.clone(), font.clone(), theme::TEXT_MUTED);
    let flexible = (rect.width() - counts.size().x).max(0.0);
    let mut x = rect.left();
    let mut draw = |text: &str, color: Color32, width: f32| {
        let mut job =
            egui::text::LayoutJob::simple_singleline(text.to_owned(), font.clone(), color);
        job.wrap = egui::text::TextWrapping::truncate_at_width(width);
        job.wrap.overflow_character = Some('.');
        let galley = painter.layout_job(job);
        let size = galley.size();
        painter.galley(Pos2::new(x, rect.center().y - size.y * 0.5), galley, color);
        x += size.x;
        x
    };
    let end = draw(scope, theme::TEXT_MUTED, flexible * 0.55);
    draw(&status, theme::TEXT_MUTED, counts.size().x);
    draw(
        filename,
        theme::TEXT_PRIMARY,
        (rect.right() - end - counts.size().x).max(0.0),
    );
    ui.allocate_rect(rect, Sense::hover())
        .on_hover_text(format!("{scope}{status}{filename}"));
}

/// Filmstrip sharing the catalog's curation filters and complete multi-selection.
#[allow(clippy::too_many_arguments)]
pub fn render_filmstrip_bar_with_filter(
    ui: &mut egui::Ui,
    entries: &[CatalogEntry],
    selected_path: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    scope_label: &str,
    auto_advance: bool,
    filter: &mut CatalogFilter,
    selected_paths: &HashSet<PathBuf>,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    let ctx = ui.ctx().clone();
    egui::Panel::bottom("rawr_filmstrip")
        .exact_size(120.0)
        .frame(egui::Frame::new().fill(theme::BG_DEEP))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let (header, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 24.0), Sense::hover());
            ui.painter()
                .rect_filled(header, 0, theme::BG_SECTION_HEADER);
            for y in [header.top() + 0.5, header.bottom() - 0.5] {
                ui.painter().hline(
                    header.x_range(),
                    y,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                );
            }
            let inner = header.shrink2(Vec2::new(8.0, 1.0));
            let mut right = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("strip_filters")
                    .max_rect(inner)
                    .layout(egui::Layout::right_to_left(Align::Center)),
            );
            action.filter_changed = filmstrip_filters(&mut right, filter);
            let mut left = inner;
            left.max.x = (right.min_rect().left() - 10.0).max(inner.left());
            let mut row = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("strip_controls")
                    .max_rect(left)
                    .layout(egui::Layout::left_to_right(Align::Center)),
            );
            row.shrink_clip_rect(left);
            row.spacing_mut().item_spacing.x = 4.0;
            row.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
            row.spacing_mut().interact_size.y = 16.0;
            for (number, tip) in [
                ("1", tr("Primary display")),
                ("2", tr("Toggle secondary display")),
            ] {
                let (rect, response) =
                    row.allocate_exact_size(Vec2::new(18.0, 16.0), Sense::click());
                row.painter().rect(
                    rect,
                    2,
                    if response.hovered() {
                        theme::BG_SURFACE_HOVER
                    } else {
                        theme::BG_CONTROL
                    },
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );
                row.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    number,
                    FontId::proportional(10.5),
                    theme::TEXT_PRIMARY,
                );
                if response.on_hover_text(tip).clicked() {
                    if number == "2" {
                        action.toggle_secondary_window = true;
                    } else {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    }
                }
            }

            // Also support the standalone API, whose input is not filtered by the catalog.
            let shown: Vec<_> = entries
                .iter()
                .filter(|e| {
                    e.rating >= filter.min_rating
                        && filter.flag.is_none_or(|f| f == e.flag)
                        && filter.color_label.is_none_or(|c| c == e.color_label)
                        && (!filter.edited_only || e.is_edited)
                })
                .collect();
            let active = selected_path.and_then(|path| shown.iter().position(|e| e.path == path));
            let previous = active.and_then(|i| i.checked_sub(1));
            let next = active.map_or(0, |i| i + 1);
            for (index, label, tip) in [
                (previous, "<", tr("Previous photo")),
                (Some(next), ">", tr("Next photo")),
            ] {
                let target = index.and_then(|i| shown.get(i));
                if row
                    .add_enabled(
                        target.is_some(),
                        egui::Button::new(RichText::new(label).size(12.0)).frame(false),
                    )
                    .on_hover_text(tip)
                    .clicked()
                {
                    action.select_photo = target.map(|e| e.path.clone());
                }
            }
            let advance = egui::Button::new(RichText::new(tr("Auto-Advance")).size(10.5).color(
                if auto_advance {
                    theme::TEXT_ON_SELECTED
                } else {
                    theme::TEXT_MUTED
                },
            ))
            .fill(if auto_advance {
                theme::BG_SELECTED_ROW
            } else {
                theme::BG_CONTROL
            })
            .corner_radius(2);
            if row
                .add(advance)
                .on_hover_text(tr(
                    "Auto-advance to next photo after rating or flagging (or hold Shift)",
                ))
                .clicked()
            {
                action.toggle_auto_advance = true;
            }
            row.add_space(3.0);
            let count = selected_paths.len().max(usize::from(active.is_some()));
            filmstrip_readout(
                &mut row,
                scope_label,
                active.map_or(0, |i| i + 1),
                shown.len(),
                count,
                active.map_or("", |i| shown[i].file_name.as_str()),
            );

            if shown.is_empty() {
                ui.centered_and_justified(|ui| {
                    let msg = if filmstrip_preset(filter) == "All" {
                        tr("Filmstrip empty - open a folder in Library to browse & cull shoots")
                    } else {
                        tr("No matching photos - choose All to clear filters")
                    };
                    ui.label(RichText::new(msg).size(11.5).color(theme::TEXT_MUTED));
                });
                return;
            }

            const CELL: Vec2 = Vec2::new(104.0, 84.0);
            const STRIDE: f32 = CELL.x + 4.0;
            let mut scroll = ScrollArea::horizontal()
                .id_salt("rawr_filmstrip_scroll")
                .auto_shrink([false, false]);
            if (selection_changed(ui, "filmstrip_selection", selected_path)
                || action.filter_changed)
                && let Some(i) = active
            {
                scroll = scroll.horizontal_scroll_offset(
                    (i as f32 * STRIDE + 6.0 + CELL.x * 0.5 - ui.available_width() * 0.5).max(0.0),
                );
            }
            scroll.show_viewport(ui, |ui, viewport| {
                let origin = ui.min_rect().min + Vec2::new(6.0, 4.0);
                ui.set_min_size(Vec2::new(shown.len() as f32 * STRIDE + 8.0, CELL.y + 4.0));
                let first = ((viewport.left() - 6.0) / STRIDE).floor().max(0.0) as usize;
                let end = ((viewport.right() / STRIDE).ceil() as usize).min(shown.len());
                for (i, entry) in shown.iter().enumerate().take(end).skip(first) {
                    let rect =
                        Rect::from_min_size(origin + Vec2::new(i as f32 * STRIDE, 0.0), CELL);
                    let response =
                        ui.interact(rect, ui.scope_id().with(&entry.path), Sense::click());
                    let tex = thumbs.get_or_request(&entry.path, cache, &ctx);
                    paint_slide(
                        ui,
                        &response,
                        entry,
                        i + 1,
                        tex,
                        active == Some(i),
                        selected_paths.contains(&entry.path),
                    );
                    let resp = response.on_hover_text(tr_format!(
                        "{0}\n{1}  |  {2} stars",
                        entry.file_name,
                        tr(entry.flag.label()),
                        entry.rating
                    ));
                    if resp.double_clicked() {
                        action.open_in_develop = Some(entry.path.clone());
                    } else if resp.clicked() {
                        action.select_photo = Some(entry.path.clone());
                    }
                    attach_photo_context_menu(&resp, entry, &mut action);
                }
            });
        });
    action
}

/// Side-by-side synchronized pan/zoom comparison of two candidate shots with quick culling controls.
pub fn render_compare_view(
    ui: &mut egui::Ui,
    primary_entry: Option<&CatalogEntry>,
    secondary_entry: Option<&CatalogEntry>,
    primary_tex: Option<&TextureHandle>,
    secondary_tex: Option<&TextureHandle>,
    sync_zoom: &mut f32,
    sync_pan: &mut Vec2,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    *sync_zoom = sync_zoom.clamp(1.0, 8.0);

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(10)),
        )
        .show(ui, |ui| {
            // Synchronized zoom toolbar
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("SIDE-BY-SIDE COMPARE"))
                        .strong()
                        .size(11.5)
                        .color(Color32::WHITE),
                );
                ui.separator();

                for (label, z) in [(tr("Fit"), 1.0f32), ("150%", 1.5), ("200%", 2.0), ("400%", 4.0)] {
                    let active = (*sync_zoom - z).abs() < 0.05;
                    if ui.selectable_label(active, label).clicked() {
                        *sync_zoom = z;
                        if (z - 1.0).abs() < 0.01 {
                            *sync_pan = Vec2::ZERO;
                        }
                    }
                }
                if ui.small_button(tr("Reset Pan")).clicked() {
                    *sync_zoom = 1.0;
                    *sync_pan = Vec2::ZERO;
                }

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.add(egui::Label::new(
                        RichText::new(tr_format!("Sync Zoom: {0}%  |  Scroll to zoom, drag to pan both frames", format_args!("{:.0}", *sync_zoom * 100.0)))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    ).truncate());
                });
            });
            ui.add_space(6.0);

            let total_rect = ui.available_rect_before_wrap();
            let gap = 10.0;
            let half_w = ((total_rect.width() - gap) * 0.5).max(120.0);
            let left_rect =
                Rect::from_min_size(total_rect.min, Vec2::new(half_w, total_rect.height()));
            let right_rect = Rect::from_min_size(
                Pos2::new(total_rect.left() + half_w + gap, total_rect.top()),
                Vec2::new(half_w, total_rect.height()),
            );

            ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
                render_compare_pane(
                    ui,
                    tr("SELECT (PRIMARY)"),
                    theme::ACCENT_INDIGO,
                    primary_entry,
                    primary_tex,
                    sync_zoom,
                    sync_pan,
                    tr("Select a photo in Library or Filmstrip to inspect here."),
                    &mut action,
                );
            });

            ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
                render_compare_pane(
                    ui,
                    tr("CANDIDATE (SECONDARY)"),
                    Color32::from_rgb(100, 116, 139),
                    secondary_entry,
                    secondary_tex,
                    sync_zoom,
                    sync_pan,
                    tr("Right-click any photo in Library or Filmstrip -> Set as Compare Candidate."),
                    &mut action,
                );
            });
        });

    action
}

#[allow(clippy::too_many_arguments)]
fn render_compare_pane(
    ui: &mut egui::Ui,
    role_badge: &str,
    badge_color: Color32,
    entry: Option<&CatalogEntry>,
    tex: Option<&TextureHandle>,
    sync_zoom: &mut f32,
    sync_pan: &mut Vec2,
    empty_hint: &str,
    action: &mut LibraryAction,
) {
    let ctx = ui.ctx().clone();
    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_min_size(ui.available_size());

            // Top pane header
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(badge_color.gamma_multiply(0.28))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(6, 2))
                    .stroke(Stroke::new(1.0, badge_color))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(role_badge)
                                .size(10.0)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });

                if let Some(e) = entry {
                    ui.add_sized(
                        [ui.available_width() - 84., 20.],
                        egui::Label::new(RichText::new(&e.file_name).strong().size(12.)).truncate(),
                    )
                    .on_hover_text(&e.file_name);
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button(tr("Develop")).clicked() {
                            action.open_in_develop = Some(e.path.clone());
                        }
                    });
                }
            });
            ui.add_space(6.0);

            // Synchronized zoom/pan viewport
            let controls_reserve = 36.0;
            let view_h = (ui.available_height() - controls_reserve).max(100.0);
            let view_size = Vec2::new(ui.available_width().max(80.0), view_h);
            let (view_rect, response) = ui.allocate_exact_size(view_size, Sense::click_and_drag());

            let painter = ui.painter();
            painter.rect(
                view_rect,
                CornerRadius::same(6),
                theme::BG_CANVAS,
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // Synchronized pointer pan & zoom
            if response.dragged() {
                *sync_pan += response.drag_delta();
            }
            if response.double_clicked() {
                if *sync_zoom > 1.05 {
                    *sync_zoom = 1.0;
                    *sync_pan = Vec2::ZERO;
                } else {
                    *sync_zoom = 2.5;
                }
            }
            if response.hovered() {
                let (scroll_y, pinch) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                let factor = if (pinch - 1.0).abs() > 1e-4 {
                    pinch
                } else if scroll_y.abs() > 0.1 {
                    (scroll_y * 0.0025).exp()
                } else {
                    1.0
                };
                if (factor - 1.0).abs() > 1e-4 {
                    let old_z = *sync_zoom;
                    let new_z = (old_z * factor).clamp(1.0, 8.0);
                    if (new_z - 1.0).abs() < 0.02 {
                        *sync_zoom = 1.0;
                        *sync_pan = Vec2::ZERO;
                    } else {
                        let ratio = new_z / old_z;
                        *sync_pan *= ratio;
                        *sync_zoom = new_z;
                    }
                }
            }

            if let Some(handle) = tex {
                let base_fit = aspect_fit_rect(view_rect.shrink(4.0), handle.resolution_vec2());
                let scaled_size = base_fit.size() * *sync_zoom;
                let max_pan_x = ((scaled_size.x - view_rect.width()) * 0.5).max(0.0);
                let max_pan_y = ((scaled_size.y - view_rect.height()) * 0.5).max(0.0);
                sync_pan.x = sync_pan.x.clamp(-max_pan_x, max_pan_x);
                sync_pan.y = sync_pan.y.clamp(-max_pan_y, max_pan_y);

                let img_rect = Rect::from_center_size(view_rect.center() + *sync_pan, scaled_size);
                let clipped = ui.painter().with_clip_rect(view_rect.shrink(1.0));
                clipped.image(handle.id(), img_rect, UV_FULL, Color32::WHITE);
            } else {
                let hint = if entry.is_some() {
                    tr("Loading preview...")
                } else {
                    empty_hint
                };
                let galley = painter.layout(
                    hint.to_owned(),
                    FontId::proportional(12.0),
                    theme::TEXT_MUTED,
                    (view_rect.width() - 16.).max(1.),
                );
                painter.galley(
                    view_rect.center() - galley.size() * 0.5,
                    galley,
                    theme::TEXT_MUTED,
                );
            }

            ui.add_space(6.0);

            // Bottom quick-cull strip under frame
            if let Some(e) = entry {
                ui.horizontal(|ui| {
                    let picked = e.flag == PickFlag::Picked;
                    let rejected = e.flag == PickFlag::Rejected;

                    let pick_text = RichText::new(tr("Pick")).size(11.5).color(if picked {
                        COLOR_PICKED
                    } else {
                        theme::TEXT_PRIMARY
                    });
                    if ui.selectable_label(picked, pick_text).clicked() {
                        let next = if picked {
                            PickFlag::Unflagged
                        } else {
                            PickFlag::Picked
                        };
                        action.quick_flag = Some((e.path.clone(), next));
                    }

                    let rej_text = RichText::new(tr("Reject")).size(11.5).color(if rejected {
                        COLOR_REJECTED
                    } else {
                        theme::TEXT_PRIMARY
                    });
                    if ui.selectable_label(rejected, rej_text).clicked() {
                        let next = if rejected {
                            PickFlag::Unflagged
                        } else {
                            PickFlag::Rejected
                        };
                        action.quick_flag = Some((e.path.clone(), next));
                    }

                    ui.separator();

                    for star in 1u8..=5 {
                        let active = e.rating >= star;
                        if rating_button(ui, active).clicked() {
                            let next = if e.rating == star { 0 } else { star };
                            action.quick_rate = Some((e.path.clone(), next));
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format_file_size(e.file_size))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });
            }
        });
}

fn attach_photo_context_menu(
    response: &egui::Response,
    entry: &CatalogEntry,
    action: &mut LibraryAction,
) {
    response.context_menu(|ui| {
        if ui.button(tr("Open in Develop")).clicked() {
            action.open_in_develop = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Set as Compare Candidate")).clicked() {
            action.set_compare_secondary = Some(entry.path.clone());
            ui.close();
        }
        let qc_label = if entry.in_quick_collection {
            tr("Remove from Quick Collection (B)")
        } else {
            tr("Add to Quick Collection (B)")
        };
        if ui.button(qc_label).clicked() {
            action.toggle_quick_collection = Some(entry.path.clone());
            ui.close();
        }
        ui.separator();
        if ui
            .button(RichText::new(tr("Flag: Pick")).color(COLOR_PICKED))
            .clicked()
        {
            action.quick_flag = Some((entry.path.clone(), PickFlag::Picked));
            ui.close();
        }
        if ui
            .button(RichText::new(tr("Flag: Reject")).color(COLOR_REJECTED))
            .clicked()
        {
            action.quick_flag = Some((entry.path.clone(), PickFlag::Rejected));
            ui.close();
        }
        if ui.button(tr("Unflagged")).clicked() {
            action.quick_flag = Some((entry.path.clone(), PickFlag::Unflagged));
            ui.close();
        }
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Rate:"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            for star in 0u8..=5 {
                let label = star.to_string();
                if ui.small_button(label).clicked() {
                    action.quick_rate = Some((entry.path.clone(), star));
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui
            .button(RichText::new(tr("Move to Trash")).color(COLOR_REJECTED))
            .clicked()
        {
            action.trash_photo = Some(entry.path.clone());
            ui.close();
        }
    });
}

fn draw_corner_badge(painter: &egui::Painter, top_left: Pos2, text: &str, color: Color32) {
    let rect = Rect::from_min_size(top_left, Vec2::new(18.0, 18.0));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_black_alpha(185));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, color),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(11.0),
        color,
    );
}

fn aspect_fit_rect(container: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0 || content_size.y <= 0.0 {
        return container;
    }
    let scale = (container.width() / content_size.x).min(container.height() / content_size.y);
    let fitted = content_size * scale.max(0.001);
    Rect::from_center_size(container.center(), fitted)
}

fn truncate_path(path: &Path, max_chars: usize) -> String {
    let s = path.display().to_string();
    let count = s.chars().count();
    if count <= max_chars || max_chars < 6 {
        return s;
    }
    let tail: String = s.chars().skip(count - (max_chars - 3)).collect();
    format!("...{tail}")
}

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn selection_changed(ui: &egui::Ui, id: &str, path: Option<&Path>) -> bool {
    let key = ui.make_persistent_id(id);
    ui.data_mut(|d| {
        let old = d.get_temp::<PathBuf>(key);
        if old.as_deref() == path {
            return false;
        }
        if let Some(path) = path {
            d.insert_temp(key, path.to_owned());
        } else {
            d.remove::<PathBuf>(key);
        }
        true
    })
}

fn rating_button(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(16., 20.), Sense::click());
    let tint = if active {
        COLOR_STAR_ON
    } else if response.hovered() {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    crate::widgets::paint_five_point_star(ui.painter(), rect.center(), 6., tint, active);
    response
}

// -----------------------------------------------------------------------------
// DAM Library Sidebar, EXIF Filter Bar, Multi-Select Grid, Metadata Inspector,
// and Multi-Photo Survey Mode
// -----------------------------------------------------------------------------

/// Persistent UI state for inline text inputs inside the DAM Library sidebar
/// (creating/renaming albums and subfolders).
#[derive(Debug, Default, Clone)]
pub struct LibrarySidebarState {
    pub creating_album: bool,
    pub new_album_name: String,
    pub focus_new_album: bool,
    pub renaming_album_id: Option<i64>,
    pub rename_album_buf: String,
    pub focus_rename_album: bool,
    pub adding_subfolder: bool,
    pub new_subfolder_name: String,
    pub focus_new_subfolder: bool,
    pub renaming_subfolder: Option<(PathBuf, String)>,
    pub focus_rename_subfolder: bool,
    pub batch_denoise_status: Option<String>,
}

fn sidebar_header(
    ui: &mut egui::Ui,
    id: &str,
    title: &str,
    default_open: bool,
    tools: impl FnOnce(&mut egui::Ui) -> bool,
) -> bool {
    let id = ui.make_persistent_id(id);
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        id,
        default_open,
    );
    let (bar, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 23.0), Sense::hover());
    ui.painter().rect_filled(bar, 0, theme::BG_SECTION_HEADER);
    ui.painter().hline(
        bar.x_range(),
        bar.bottom() - 0.5,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
    );
    let mut buttons = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(id)
            .max_rect(bar.shrink2(Vec2::new(4.0, 1.0)))
            .layout(egui::Layout::right_to_left(Align::Center)),
    );
    buttons.spacing_mut().item_spacing.x = 4.0;
    buttons.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
    if tools(&mut buttons) {
        state.set_open(true);
    }
    let mut label = bar;
    label.max.x = buttons.min_rect().left() - 3.0;
    let response = ui.interact(label, id, Sense::click());
    if response.clicked() {
        state.toggle(ui);
    }
    state.store(ui.ctx());
    let ink = if response.hovered() {
        Color32::WHITE
    } else {
        theme::TEXT_PRIMARY
    };
    let painter = ui.painter_at(label);
    crate::widgets::paint_disclosure_triangle(
        &painter,
        label.left_center() + Vec2::new(10.0, 0.0),
        8.0,
        state.is_open(),
        ink,
    );
    painter.text(
        label.left_center() + Vec2::new(21.0, 0.0),
        Align2::LEFT_CENTER,
        title,
        FontId::proportional(10.5),
        ink,
    );
    state.is_open()
}

/// Extended Studio DAM left sidebar adding disk subfolder creation/rename/sync,
/// People tagging scope, hierarchical Keyword tree filtering, and one-click
/// Studio Tools above the culling Summary.
#[allow(clippy::too_many_arguments)]
pub fn render_studio_sidebar(
    ui: &mut egui::Ui,
    sidebar_state: &mut LibrarySidebarState,
    view_state: &mut LibraryViewState,
    active_scope: &CatalogScope,
    active_folder: Option<&Path>,
    subfolders: &[PathBuf],
    include_subfolders: bool,
    all_indexed_count: usize,
    albums: &[Album],
    smart_collections: &[SmartCollection],
    people: &[PersonRecord],
    keyword_tree: &[KeywordNode],
    total_count: usize,
    picked_count: usize,
    rejected_count: usize,
    selected_count: usize,
) -> LibraryAction {
    let mut action = LibraryAction::default();

    egui::Panel::left("rawr_folder_sidebar")
        .default_size(248.0)
        .size_range(200.0..=360.0)
        .resizable(true)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(10))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            // Top primary actions: Import Photos & Open Folder
            let full_w = ui.available_width();
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(tr("Import Photos..."))
                            .strong()
                            .size(12.5)
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO)
                    .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER))
                    .min_size(Vec2::new(full_w, 28.0)),
                )
                .on_hover_text(tr("Copy or move photos from an SD card or folder into your library"))
                .clicked()
            {
                action.open_import_dialog = true;
            }
            ui.add_space(4.0);
            if ui
                .add(
                    egui::Button::new(RichText::new(tr("Open Folder...")).size(12.0))
                        .min_size(Vec2::new(full_w, 25.0)),
                )
                .on_hover_text(tr("Browse a photo folder directly on disk without importing"))
                .clicked()
            {
                action.open_folder_dialog = true;
            }

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);

            // Scrollable navigation sections: Catalog, Folders, Albums, Smart Albums, People, Keywords
            let extra_denoise_h = if sidebar_state.batch_denoise_status.is_some() {
                68.0
            } else {
                32.0
            };
            let scroll_max_h = (ui.available_height() - (278.0 + extra_denoise_h)).max(120.0);
            ScrollArea::vertical()
                .id_salt("rawr_dam_sidebar_scroll")
                .max_height(scroll_max_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if sidebar_header(ui, "rawr_sidebar_catalog", tr("CATALOG"), true, |_| false) {
                        let all_active = matches!(active_scope, CatalogScope::AllPhotos);
                        if sidebar_scope_row(ui, tr("All Photos"), all_indexed_count, all_active).clicked() {
                            action.set_scope = Some(CatalogScope::AllPhotos);
                        }

                        ui.add_space(2.0);
                        let qc_active = matches!(active_scope, CatalogScope::QuickCollection);
                        let qc_resp = sidebar_scope_row(
                            ui,
                            tr("Quick Collection (B)"),
                            view_state.quick_collection_count,
                            qc_active,
                        );
                        if qc_resp.clicked() {
                            action.set_scope = Some(CatalogScope::QuickCollection);
                        }
                        qc_resp.context_menu(|ui| {
                            if ui
                                .add_enabled(
                                    view_state.quick_collection_count > 0,
                                    egui::Button::new(tr("Clear Quick Collection")),
                                )
                                .clicked()
                            {
                                action.clear_quick_collection = true;
                                ui.close();
                            }
                        });
                        if view_state.quick_collection_count > 0 {
                            ui.horizontal(|ui| {
                                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr("Clear")).size(10.0).color(theme::TEXT_MUTED),
                                            )
                                            .small(),
                                        )
                                        .on_hover_text(tr("Clear all photos from Quick Collection"))
                                        .clicked()
                                    {
                                        action.clear_quick_collection = true;
                                    }
                                });
                            });
                        }
                    }
                    ui.add_space(3.0);
                    if sidebar_header(ui, "rawr_sidebar_folders", tr("FOLDERS"), true, |ui| {
                        if active_folder.is_none() {
                            return false;
                        }
                        let add = ui
                            .small_button("+")
                            .on_hover_text(tr("Create a new subfolder inside the active folder"))
                            .clicked();
                        if add {
                            sidebar_state.adding_subfolder = !sidebar_state.adding_subfolder;
                            if sidebar_state.adding_subfolder {
                                sidebar_state.new_subfolder_name.clear();
                                sidebar_state.focus_new_subfolder = true;
                            }
                        }
                        if ui
                            .small_button(tr("Sync"))
                            .on_hover_text(tr("Re-scan active folder on disk to index new or removed files"))
                            .clicked()
                        {
                            action.sync_active_folder = true;
                        }
                        add
                    }) {
                        if let Some(folder) = active_folder {
                            if sidebar_state.adding_subfolder {
                                ui.horizontal(|ui| {
                                    let input_w = (ui.available_width() - 62.0).max(80.0);
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut sidebar_state.new_subfolder_name)
                                            .hint_text(tr("Subfolder name..."))
                                            .desired_width(input_w),
                                    );
                                    if sidebar_state.focus_new_subfolder {
                                        resp.request_focus();
                                        sidebar_state.focus_new_subfolder = false;
                                    }
                                    let enter =
                                        resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));

                                    let add_clicked = ui.small_button(tr("Add")).clicked();
                                    let cancel_clicked = ui.small_button("x").clicked();

                                    if enter || add_clicked {
                                        let trimmed = sidebar_state.new_subfolder_name.trim().to_owned();
                                        if !trimmed.is_empty() {
                                            action.create_subfolder = Some(trimmed);
                                            sidebar_state.new_subfolder_name.clear();
                                            sidebar_state.adding_subfolder = false;
                                        }
                                    } else if esc || cancel_clicked {
                                        sidebar_state.new_subfolder_name.clear();
                                        sidebar_state.adding_subfolder = false;
                                    }
                                });
                                ui.add_space(4.0);
                            }

                            let folder_active = matches!(
                                active_scope,
                                CatalogScope::Folder(p) | CatalogScope::FolderRecursive(p) if p == folder
                            );
                            let folder_name = folder
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| folder.display().to_string());

                            let card_stroke = Stroke::new(1.0, theme::BORDER_HAIRLINE);
                            let card_fill = if folder_active {
                                Color32::from_gray(68)
                            } else {
                                theme::BG_CANVAS
                            };
                            let card_resp = egui::Frame::new()
                                .fill(card_fill)
                                .corner_radius(2)
                                .inner_margin(Margin::symmetric(8, 6))
                                .stroke(card_stroke)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(&folder_name)
                                            .strong()
                                            .size(12.0)
                                            .color(Color32::WHITE),
                                    );
                                    ui.label(
                                        RichText::new(truncate_path(folder, 30))
                                            .size(10.0)
                                            .monospace()
                                            .color(theme::TEXT_MUTED),
                                    );
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_text(folder.display().to_string());

                            if card_resp.clicked() && !folder_active {
                                let scope = if include_subfolders {
                                    CatalogScope::FolderRecursive(folder.to_path_buf())
                                } else {
                                    CatalogScope::Folder(folder.to_path_buf())
                                };
                                action.set_scope = Some(scope);
                            }

                            ui.add_space(4.0);
                            let mut inc = include_subfolders;
                            if ui
                                .checkbox(&mut inc, RichText::new(tr("Include Subfolders")).size(11.5))
                                .on_hover_text(tr("Show photos from nested subfolders recursively in the grid"))
                                .changed()
                            {
                                action.toggle_include_subfolders = Some(inc);
                            }

                            if let Some(parent) = folder.parent()
                                && ui
                                    .selectable_label(
                                        false,
                                        RichText::new(tr("..  (Parent Folder)")).size(11.5),
                                    )
                                    .on_hover_text(parent.display().to_string())
                                    .clicked()
                            {
                                action.navigate_folder = Some(parent.to_path_buf());
                            }

                            if !subfolders.is_empty() {
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(tr_format!("Subfolders ({0})", subfolders.len()))
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                let render_subs =
                                    |ui: &mut egui::Ui,
                                     sidebar_state: &mut LibrarySidebarState,
                                     action: &mut LibraryAction| {
                                        for sub in subfolders {
                                            let name = sub
                                                .file_name()
                                                .map(|n| n.to_string_lossy().into_owned())
                                                .unwrap_or_else(|| sub.display().to_string());

                                            let is_renaming = sidebar_state
                                                .renaming_subfolder
                                                .as_ref()
                                                .is_some_and(|(p, _)| p == sub);
                                            if is_renaming {
                                                let mut clear_rename = false;
                                                if let Some((_, ref mut buf)) =
                                                    sidebar_state.renaming_subfolder
                                                {
                                                    ui.horizontal(|ui| {
                                                        let input_w =
                                                            (ui.available_width() - 56.0).max(80.0);
                                                        let resp = ui.add(
                                                            egui::TextEdit::singleline(buf)
                                                                .desired_width(input_w),
                                                        );
                                                        if sidebar_state.focus_rename_subfolder {
                                                            resp.request_focus();
                                                            sidebar_state.focus_rename_subfolder = false;
                                                        }
                                                        let enter = resp.lost_focus()
                                                            && ui
                                                                .input(|i| i.key_pressed(egui::Key::Enter));
                                                        let esc =
                                                            ui.input(|i| i.key_pressed(egui::Key::Escape));
                                                        let ok_clicked = ui.small_button("OK").clicked();
                                                        let cancel_clicked = ui.small_button("x").clicked();

                                                        if enter || ok_clicked {
                                                            let trimmed = buf.trim().to_owned();
                                                            if !trimmed.is_empty() {
                                                                action.rename_subfolder =
                                                                    Some((sub.clone(), trimmed));
                                                            }
                                                            clear_rename = true;
                                                        } else if esc || cancel_clicked {
                                                            clear_rename = true;
                                                        }
                                                    });
                                                }
                                                if clear_rename {
                                                    sidebar_state.renaming_subfolder = None;
                                                }
                                            } else {
                                                let sub_active = matches!(
                                                    active_scope,
                                                    CatalogScope::Folder(p) | CatalogScope::FolderRecursive(p) if p == sub
                                                );
                                                let sub_resp = ui
                                                    .selectable_label(
                                                        sub_active,
                                                        RichText::new(format!(">  {name}"))
                                                            .size(11.5)
                                                            .color(if sub_active {
                                                                theme::TEXT_ON_SELECTED
                                                            } else {
                                                                theme::TEXT_PRIMARY
                                                            }),
                                                    )
                                                    .on_hover_text(sub.display().to_string());
                                                if sub_resp.clicked() {
                                                    action.navigate_folder = Some(sub.clone());
                                                }
                                                sub_resp.context_menu(|ui| {
                                                    if ui.button(tr("Rename Subfolder")).clicked() {
                                                        sidebar_state.renaming_subfolder =
                                                            Some((sub.clone(), name.clone()));
                                                        sidebar_state.focus_rename_subfolder = true;
                                                        ui.close();
                                                    }
                                                });
                                            }
                                        }
                                    };
                                if subfolders.len() > 6 {
                                    ScrollArea::vertical()
                                        .id_salt("rawr_dam_subfolder_list")
                                        .max_height(132.0)
                                        .auto_shrink([false, true])
                                        .show(ui, |ui| render_subs(ui, sidebar_state, &mut action));
                                } else {
                                    render_subs(ui, sidebar_state, &mut action);
                                }
                            }
                        } else {
                            egui::Frame::new()
                                .fill(theme::BG_CANVAS)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(tr("No folder open"))
                                            .strong()
                                            .size(11.5)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.label(
                                        RichText::new(tr("Open a folder or import photos to begin."))
                                            .size(10.5)
                                            .color(theme::TEXT_MUTED),
                                    );
                                });
                        }
                    }
                    ui.add_space(3.0);
                    if sidebar_header(ui, "rawr_sidebar_albums", tr("ALBUMS"), true, |ui| {
                        let add = ui
                            .small_button("+")
                            .on_hover_text(tr("Create a new album"))
                            .clicked();
                        if add {
                            sidebar_state.creating_album = !sidebar_state.creating_album;
                            if sidebar_state.creating_album {
                                sidebar_state.new_album_name.clear();
                                sidebar_state.focus_new_album = true;
                            }
                        }
                        add
                    }) {
                        if sidebar_state.creating_album {
                            ui.horizontal(|ui| {
                                let input_w = (ui.available_width() - 62.0).max(80.0);
                                let resp = ui.add(
                                    egui::TextEdit::singleline(&mut sidebar_state.new_album_name)
                                        .hint_text(tr("Album name..."))
                                        .desired_width(input_w),
                                );
                                if sidebar_state.focus_new_album {
                                    resp.request_focus();
                                    sidebar_state.focus_new_album = false;
                                }
                                let enter =
                                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));

                                let add_clicked = ui.small_button(tr("Add")).clicked();
                                let cancel_clicked = ui.small_button("x").clicked();

                                if enter || add_clicked {
                                    let trimmed = sidebar_state.new_album_name.trim().to_owned();
                                    if !trimmed.is_empty() {
                                        action.create_album = Some(trimmed);
                                        sidebar_state.new_album_name.clear();
                                        sidebar_state.creating_album = false;
                                    }
                                } else if esc || cancel_clicked {
                                    sidebar_state.new_album_name.clear();
                                    sidebar_state.creating_album = false;
                                }
                            });
                            ui.add_space(3.0);
                        }

                        if albums.is_empty() && !sidebar_state.creating_album {
                            ui.label(
                                RichText::new(tr("No albums yet"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            for album in albums {
                                if sidebar_state.renaming_album_id == Some(album.id) {
                                    ui.horizontal(|ui| {
                                        let input_w = (ui.available_width() - 56.0).max(80.0);
                                        let resp = ui.add(
                                            egui::TextEdit::singleline(&mut sidebar_state.rename_album_buf)
                                                .desired_width(input_w),
                                        );
                                        if sidebar_state.focus_rename_album {
                                            resp.request_focus();
                                            sidebar_state.focus_rename_album = false;
                                        }
                                        let enter = resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                                        let ok_clicked = ui.small_button("OK").clicked();
                                        let cancel_clicked = ui.small_button("x").clicked();

                                        if enter || ok_clicked {
                                            let trimmed = sidebar_state.rename_album_buf.trim().to_owned();
                                            if !trimmed.is_empty() {
                                                action.rename_album = Some((album.id, trimmed));
                                            }
                                            sidebar_state.renaming_album_id = None;
                                            sidebar_state.rename_album_buf.clear();
                                        } else if esc || cancel_clicked {
                                            sidebar_state.renaming_album_id = None;
                                            sidebar_state.rename_album_buf.clear();
                                        }
                                    });
                                } else {
                                    let is_active = *active_scope == CatalogScope::Album(album.id);
                                    let resp =
                                        sidebar_scope_row(ui, &album.name, album.photo_count, is_active);
                                    if resp.clicked() {
                                        action.set_scope = Some(CatalogScope::Album(album.id));
                                    }
                                    resp.context_menu(|ui| {
                                        if ui.button(tr("Rename Album")).clicked() {
                                            sidebar_state.renaming_album_id = Some(album.id);
                                            sidebar_state.rename_album_buf = album.name.clone();
                                            sidebar_state.focus_rename_album = true;
                                            ui.close();
                                        }
                                        if ui
                                            .button(RichText::new(tr("Delete Album")).color(COLOR_REJECTED))
                                            .clicked()
                                        {
                                            action.delete_album = Some(album.id);
                                            ui.close();
                                        }
                                    });
                                }
                            }
                        }
                    }
                    ui.add_space(3.0);
                    if sidebar_header(ui, "rawr_sidebar_smart", tr("SMART COLLECTIONS"), true, |ui| {
                        action.open_new_smart_collection = ui
                            .small_button("+")
                            .on_hover_text(tr("Create a new rule-based Smart Album"))
                            .clicked();
                        action.open_new_smart_collection
                    }) {
                        if smart_collections.is_empty() {
                            ui.label(
                                RichText::new(tr("No smart albums"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            for sc in smart_collections {
                                let is_active = *active_scope == CatalogScope::SmartCollection(sc.id);
                                let resp = sidebar_scope_row(ui, &sc.name, sc.photo_count, is_active);
                                if resp.clicked() {
                                    action.set_scope = Some(CatalogScope::SmartCollection(sc.id));
                                }
                                resp.context_menu(|ui| {
                                    if ui.button(tr("Edit Rules...")).clicked() {
                                        action.open_edit_smart_collection = Some(sc.id);
                                        ui.close();
                                    }
                                    if ui
                                        .button(RichText::new(tr("Delete Smart Album")).color(COLOR_REJECTED))
                                        .clicked()
                                    {
                                        action.delete_smart_collection = Some(sc.id);
                                        ui.close();
                                    }
                                });
                            }
                        }
                    }
                    ui.add_space(3.0);
                    if sidebar_header(
                        ui,
                        "rawr_sidebar_people",
                        &tr_format!("PEOPLE ({0})", people.len()),
                        !people.is_empty(),
                        |_| false,
                    ) {
                        if people.is_empty() {
                            ui.label(
                                RichText::new(tr("No tagged people yet"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            for person in people {
                                let is_active = *active_scope == CatalogScope::Person(person.id);
                                if sidebar_scope_row(ui, &person.name, person.photo_count, is_active)
                                    .clicked()
                                {
                                    action.set_scope = Some(CatalogScope::Person(person.id));
                                }
                            }
                        }
                    }
                    ui.add_space(3.0);
                    if sidebar_header(
                        ui,
                        "rawr_sidebar_publish_services",
                        tr("PUBLISH SERVICES"),
                        true,
                        |ui| {
                            if ui
                                .small_button("+")
                                .on_hover_text(tr("Create a new Hard Drive Publish Service"))
                                .clicked()
                            {
                                view_state.show_new_publish_form = !view_state.show_new_publish_form;
                                if view_state.show_new_publish_form {
                                    view_state.new_publish_name.clear();
                                }
                            }
                            view_state.show_new_publish_form
                        },
                    ) {
                        if view_state.show_new_publish_form {
                            ui.horizontal(|ui| {
                                let input_w = (ui.available_width() - 78.0).max(72.0);
                                let resp = ui.add(
                                    egui::TextEdit::singleline(&mut view_state.new_publish_name)
                                        .hint_text(tr("Hard Drive service name..."))
                                        .desired_width(input_w),
                                );
                                let enter =
                                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                                let create_clicked = ui.small_button(tr("Create")).clicked();
                                let cancel_clicked = ui.small_button("x").clicked();

                                if enter || create_clicked {
                                    let trimmed = view_state.new_publish_name.trim().to_owned();
                                    if !trimmed.is_empty() {
                                        action.create_publish_service = Some(trimmed);
                                        view_state.new_publish_name.clear();
                                        view_state.show_new_publish_form = false;
                                    }
                                } else if esc || cancel_clicked {
                                    view_state.new_publish_name.clear();
                                    view_state.show_new_publish_form = false;
                                }
                            });
                            ui.add_space(3.0);
                        }

                        if view_state.publish_services.is_empty() && !view_state.show_new_publish_form {
                            ui.label(
                                RichText::new(tr("No publish services"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            let is_running = view_state.publish_running.is_some();
                            for svc in &view_state.publish_services {
                                let is_active = *active_scope == CatalogScope::PublishService(svc.id);
                                let resp = sidebar_publish_service_row(ui, svc, is_active);
                                if resp.clicked() {
                                    action.set_scope = Some(CatalogScope::PublishService(svc.id));
                                }
                                resp.context_menu(|ui| {
                                    if ui
                                        .add_enabled(!is_running, egui::Button::new(tr("Publish Pending")))
                                        .clicked()
                                    {
                                        action.run_publish_service = Some(svc.id);
                                        ui.close();
                                    }
                                    if ui
                                        .add_enabled(selected_count > 0, egui::Button::new(tr("Add Selected")))
                                        .clicked()
                                    {
                                        action.add_to_publish_service = Some((svc.id, Vec::new()));
                                        ui.close();
                                    }
                                    if ui
                                        .button(RichText::new(tr("Delete Service")).color(COLOR_REJECTED))
                                        .clicked()
                                    {
                                        action.delete_publish_service = Some(svc.id);
                                        ui.close();
                                    }
                                });
                            }
                        }
                    }
                    ui.add_space(3.0);
                    if sidebar_header(
                        ui,
                        "rawr_sidebar_keyword_hierarchy",
                        tr("KEYWORD HIERARCHY"),
                        !keyword_tree.is_empty(),
                        |_| false,
                    ) {
                        if keyword_tree.is_empty() {
                            ui.label(
                                RichText::new(tr("No keywords indexed"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            render_keyword_tree_nodes(ui, keyword_tree, 0, &mut action);
                        }
                    }
                });

            // -- STUDIO TOOLS -------------------------------------------------
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);

            ui.label(
                RichText::new(tr("STUDIO TOOLS"))
                    .size(10.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(4.0);

            let tools_gap = 4.0;
            let tool_w = ((ui.available_width() - tools_gap) * 0.5).max(74.0);
            let tool_size = Vec2::new(tool_w, 22.0);
            egui::Grid::new("rawr_studio_tools_grid")
                .num_columns(2)
                .max_col_width(tool_w)
                .spacing([tools_gap, 4.0])
                .show(ui, |ui| {
                    if ui
                        .add_sized(
                            tool_size,
                            egui::Button::new(RichText::new(tr("Auto-Stack...")).size(10.5)).truncate(),
                        )
                        .on_hover_text(tr("Automatically group burst shots by capture time gap"))
                        .clicked()
                    {
                        action.open_auto_stack_dialog = true;
                    }
                    if ui
                        .add_sized(
                            tool_size,
                            egui::Button::new(RichText::new(tr("Focus Cull")).size(10.5)).truncate(),
                        )
                        .on_hover_text(tr("Analyze sharpness and possible eye blinks across photos"))
                        .clicked()
                    {
                        action.run_ai_focus_cull = true;
                    }
                    ui.end_row();

                    if ui
                        .add_sized(
                            tool_size,
                            egui::Button::new(RichText::new(tr("Duplicates")).size(10.5)).truncate(),
                        )
                        .on_hover_text(tr("Find near-duplicate and burst-similar photos"))
                        .clicked()
                    {
                        action.run_duplicate_finder = true;
                    }
                    if ui
                        .add_sized(
                            tool_size,
                            egui::Button::new(RichText::new(tr("Smart Previews")).size(10.5)).truncate(),
                        )
                        .on_hover_text(
                            tr("Build offline 2560px Smart Previews for selected or visible photos"),
                        )
                        .clicked()
                    {
                        action.build_smart_previews = Some(Vec::new());
                    }
                    ui.end_row();

                    if ui
                        .add_sized(
                            tool_size,
                            egui::Button::new(RichText::new(tr("Tether...")).size(10.5)).truncate(),
                        )
                        .on_hover_text(tr("Configure live tethered capture session"))
                        .clicked()
                    {
                        action.open_tether_setup = true;
                    }
                    if ui
                        .add_sized(
                            tool_size,
                            egui::Button::new(RichText::new(tr("2nd Monitor")).size(10.5)).truncate(),
                        )
                        .on_hover_text(tr("Toggle secondary full-screen preview monitor window"))
                        .clicked()
                    {
                        action.toggle_secondary_window = true;
                    }
                    ui.end_row();
                });

            ui.add_space(4.0);
            render_batch_ai_denoise_controls(
                ui,
                selected_count,
                sidebar_state.batch_denoise_status.as_deref(),
                &mut action,
            );

            // -- SUMMARY & BATCH EXPORT ---------------------------------------
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);

            ui.label(
                RichText::new(tr("SUMMARY"))
                    .size(10.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(4.0);

            let unflagged = total_count.saturating_sub(picked_count + rejected_count);
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    summary_row(ui, tr("Total Photos"), total_count, theme::TEXT_PRIMARY);
                    summary_row(ui, tr("Picked"), picked_count, COLOR_PICKED);
                    summary_row(ui, tr("Rejected"), rejected_count, COLOR_REJECTED);
                    summary_row(ui, tr("Unflagged"), unflagged, theme::TEXT_MUTED);
                });

            ui.add_space(8.0);
            if selected_count > 1 {
                if ui
                    .add(
                        egui::Button::new(tr_format!("Export Selected ({0})...", selected_count))
                            .min_size(Vec2::new(ui.available_width(), 28.0)),
                    )
                    .clicked()
                {
                    action.batch_export_selected = true;
                }
            } else if ui
                .add_enabled(
                    total_count > 0,
                    egui::Button::new(tr("Batch Export Filtered..."))
                        .min_size(Vec2::new(ui.available_width(), 28.0)),
                )
                .clicked()
            {
                action.batch_export_filtered = true;
            }
        });

    action
}

fn render_keyword_tree_nodes(
    ui: &mut egui::Ui,
    nodes: &[KeywordNode],
    depth: usize,
    action: &mut LibraryAction,
) {
    for node in nodes {
        if node.children.is_empty() {
            if sidebar_scope_row(ui, &node.name, node.count, false)
                .on_hover_text(tr_format!("Filter by keyword: {0}", node.full_path))
                .clicked()
            {
                action.filter_keyword_path = Some(node.full_path.clone());
            }
        } else {
            let id = ui.make_persistent_id(("rawr_kw_tree_node", &node.full_path));
            let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                depth == 0,
            );
            let show_res = state.show_header(ui, |ui| {
                if sidebar_scope_row(ui, &node.name, node.count, false)
                    .on_hover_text(tr_format!("Filter by keyword branch: {0}", node.full_path))
                    .clicked()
                {
                    action.filter_keyword_path = Some(node.full_path.clone());
                }
            });
            show_res.body(|ui| {
                render_keyword_tree_nodes(ui, &node.children, depth + 1, action);
            });
        }
    }
}

fn sidebar_scope_row(ui: &mut egui::Ui, label: &str, count: usize, active: bool) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 24.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let bg = if active {
            Color32::from_gray(68)
        } else if response.hovered() {
            theme::BG_SURFACE
        } else {
            Color32::TRANSPARENT
        };
        let stroke = if active {
            Stroke::new(1.0, theme::BORDER_SUBTLE)
        } else {
            Stroke::NONE
        };
        if bg != Color32::TRANSPARENT || stroke != Stroke::NONE {
            painter.rect(rect, CornerRadius::same(2), bg, stroke, StrokeKind::Inside);
        }

        // Right-aligned count pill
        let count_str = count.to_string();
        let pill_w = (count_str.len() as f32 * 6.5 + 12.0).max(24.0);
        let pill_rect = Rect::from_min_max(
            Pos2::new(rect.right() - pill_w - 5.0, rect.top() + 4.0),
            Pos2::new(rect.right() - 5.0, rect.bottom() - 4.0),
        );
        painter.rect_filled(
            pill_rect,
            CornerRadius::same(2),
            if active {
                theme::BG_SELECTED_ROW
            } else {
                theme::BG_CONTROL
            },
        );
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            &count_str,
            FontId::monospace(10.0),
            if active {
                theme::TEXT_ON_SELECTED
            } else {
                theme::TEXT_MUTED
            },
        );

        // Truncated left label
        let text_max_w = (pill_rect.left() - rect.left() - 14.0).max(24.0);
        let text_color = if active {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let mut job = egui::text::LayoutJob::simple_singleline(
            label.to_owned(),
            FontId::proportional(11.8),
            text_color,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(text_max_w);
        let galley = painter.layout_job(job);
        let text_y = rect.center().y - galley.size().y * 0.5;
        painter.galley(Pos2::new(rect.left() + 8.0, text_y), galley, text_color);
    }

    response.on_hover_text(format!("{label} ({count})"))
}

fn sidebar_publish_service_row(
    ui: &mut egui::Ui,
    svc: &PublishServiceRecord,
    active: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 24.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let bg = if active {
            Color32::from_gray(68)
        } else if response.hovered() {
            theme::BG_SURFACE
        } else {
            Color32::TRANSPARENT
        };
        let stroke = if active {
            Stroke::new(1.0, theme::BORDER_SUBTLE)
        } else {
            Stroke::NONE
        };
        if bg != Color32::TRANSPARENT || stroke != Stroke::NONE {
            painter.rect(rect, CornerRadius::same(2), bg, stroke, StrokeKind::Inside);
        }

        // Right-aligned total count pill
        let count_str = svc.total_count.to_string();
        let pill_w = (count_str.len() as f32 * 6.5 + 12.0).max(24.0);
        let pill_rect = Rect::from_min_max(
            Pos2::new(rect.right() - pill_w - 5.0, rect.top() + 4.0),
            Pos2::new(rect.right() - 5.0, rect.bottom() - 4.0),
        );
        painter.rect_filled(
            pill_rect,
            CornerRadius::same(2),
            if active {
                theme::BG_SELECTED_ROW
            } else {
                theme::BG_CONTROL
            },
        );
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            &count_str,
            FontId::monospace(10.0),
            if active {
                theme::TEXT_ON_SELECTED
            } else {
                theme::TEXT_MUTED
            },
        );

        let mut text_right = pill_rect.left() - 6.0;

        // Compact amber pending badge ("{pending}!") when pending_count > 0
        if svc.pending_count > 0 {
            let pending_str = format!("{}!", svc.pending_count);
            let pending_w = (pending_str.len() as f32 * 6.2 + 10.0).max(22.0);
            let pending_rect = Rect::from_min_max(
                Pos2::new(text_right - pending_w, rect.top() + 4.0),
                Pos2::new(text_right, rect.bottom() - 4.0),
            );
            painter.rect_filled(pending_rect, CornerRadius::same(2), COLOR_LOCK_AMBER);
            painter.text(
                pending_rect.center(),
                Align2::CENTER_CENTER,
                &pending_str,
                FontId::monospace(9.5),
                Color32::WHITE,
            );
            text_right = pending_rect.left() - 6.0;
        }

        // Truncated left service name
        let text_max_w = (text_right - rect.left() - 8.0).max(24.0);
        let text_color = if active {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let mut job = egui::text::LayoutJob::simple_singleline(
            svc.name.clone(),
            FontId::proportional(11.8),
            text_color,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(text_max_w);
        let galley = painter.layout_job(job);
        let text_y = rect.center().y - galley.size().y * 0.5;
        painter.galley(Pos2::new(rect.left() + 8.0, text_y), galley, text_color);
    }

    response.on_hover_text(tr_format!(
        "{0}\nTarget: {1}\nPending: {2} / Total: {3}",
        svc.name,
        svc.target_dir.display(),
        svc.pending_count,
        svc.total_count
    ))
}

/// Rich DAM Library filter bar with text search, flag pills, star rating, color
/// labels, EXIF/Keyword facets, stack collapse toggle, filter lock, painter toggle,
/// background preview builder, sort controls, metadata inspector toggle, and export trigger.
#[allow(clippy::too_many_arguments)]
pub fn render_dam_filter_bar(
    ui: &mut egui::Ui,
    filter: &mut CatalogFilter,
    facets: &ExifFacets,
    view_state: &mut LibraryViewState,
    shown_count: usize,
    selected_count: usize,
    show_metadata_panel: bool,
) -> LibraryAction {
    let mut action = LibraryAction::default();

    egui::Panel::top("rawr_library_filter_bar")
        .min_size(64.0)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::symmetric(12, 6))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;

            // Row 1: Search, Curation Filters, Reset, Sort, Info, Count & Export
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.spacing_mut().button_padding.x = 5.0;

                // Search box
                let search_w = if ui.available_width() < 1120.0 {
                    136.0
                } else {
                    185.0
                };
                let search_resp = ui.add(
                    egui::TextEdit::singleline(&mut filter.search_text)
                        .hint_text(tr("Search name, camera, keyword..."))
                        .desired_width(search_w),
                );
                if search_resp.changed() {
                    action.filter_changed = true;
                }
                if !filter.search_text.is_empty() && ui.small_button("x").clicked() {
                    filter.search_text.clear();
                    action.filter_changed = true;
                }

                ui.separator();

                // Pick/Reject flag pills
                let flag_choices = [
                    (None, tr("All")),
                    (Some(PickFlag::Picked), tr("Picked")),
                    (Some(PickFlag::Unflagged), tr("Unflagged")),
                    (Some(PickFlag::Rejected), tr("Rejected")),
                ];
                for (flag_opt, label) in flag_choices {
                    let selected = filter.flag == flag_opt;
                    let text = if selected {
                        RichText::new(label).size(11.5).strong().color(theme::TEXT_ON_SELECTED)
                    } else {
                        RichText::new(label).size(11.5).color(theme::TEXT_MUTED)
                    };
                    if ui.selectable_label(selected, text).clicked() && !selected {
                        filter.flag = flag_opt;
                        action.filter_changed = true;
                    }
                }

                ui.separator();

                // Minimum 5-star rating filter
                ui.add(
                    egui::Label::new(RichText::new(tr("Rating")).size(11.0).color(theme::TEXT_MUTED))
                        .extend(),
                );
                for star in 1u8..=5 {
                    let active = filter.min_rating >= star;
                    if rating_button(ui, active)
                        .on_hover_text(tr_format!("Filter >= {0} stars (click active to clear)", star))
                        .clicked()
                    {
                        filter.min_rating = if filter.min_rating == star { 0 } else { star };
                        action.filter_changed = true;
                    }
                }

                ui.separator();

                // Color label filter swatches
                for label in ColorLabel::ALL {
                    let selected = filter.color_label == Some(label)
                        || (label == ColorLabel::None && filter.color_label.is_none());
                    let (swatch_rect, resp) =
                        ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                    let center = swatch_rect.center();
                    if label == ColorLabel::None {
                        ui.painter().circle_stroke(
                            center,
                            5.5,
                            Stroke::new(
                                if selected { 2.0 } else { 1.0 },
                                if selected {
                                    Color32::WHITE
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ),
                        );
                    } else {
                        let [r, g, b] = label.rgb();
                        ui.painter()
                            .circle_filled(center, 5.5, Color32::from_rgb(r, g, b));
                        if selected {
                            ui.painter().circle_stroke(
                                center,
                                7.5,
                                Stroke::new(1.5, Color32::WHITE),
                            );
                        }
                    }
                    let tip = label.to_xmp_str().map(tr).unwrap_or(tr("All Colors"));
                    if resp.on_hover_text(tip).clicked() {
                        let next = if label == ColorLabel::None || filter.color_label == Some(label)
                        {
                            None
                        } else {
                            Some(label)
                        };
                        if filter.color_label != next {
                            filter.color_label = next;
                            action.filter_changed = true;
                        }
                    }
                }

                ui.separator();

                // Edited-only toggle
                if ui
                    .selectable_label(filter.edited_only, RichText::new(tr("Edited")).size(11.5))
                    .clicked()
                {
                    filter.edited_only = !filter.edited_only;
                    action.filter_changed = true;
                }

                // Reset all active filters (including EXIF/keyword)
                if filmstrip_preset(filter) != "All" && ui.small_button(tr("Reset")).clicked() {
                    reset_catalog_filters(filter);
                    action.filter_changed = true;
                }

                ui.separator();

                // Sort field & Asc/Desc toggle
                egui::ComboBox::from_id_salt("rawr_dam_library_sort")
                    .width(108.0)
                    .selected_text(tr(filter.sort_by.label()))
                    .show_ui(ui, |ui| {
                        for field in SortField::ALL {
                            if ui
                                .selectable_value(&mut filter.sort_by, field, tr(field.label()))
                                .changed()
                            {
                                action.filter_changed = true;
                            }
                        }
                    });

                let dir_label = if filter.sort_desc { tr("Desc") } else { tr("Asc") };
                if ui
                    .small_button(dir_label)
                    .on_hover_text(tr("Toggle sort order (ascending / descending)"))
                    .clicked()
                {
                    filter.sort_desc = !filter.sort_desc;
                    action.filter_changed = true;
                }

                ui.separator();

                // Info inspector toggle, shown count, and Export action
                if ui
                    .selectable_label(
                        show_metadata_panel,
                        RichText::new(tr("Info"))
                            .size(11.5)
                            .color(if show_metadata_panel {
                                theme::TEXT_ON_SELECTED
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .on_hover_text(tr("Toggle Metadata & Keywords inspector panel"))
                    .clicked()
                {
                    action.toggle_metadata_panel = true;
                }

                let count_text = if selected_count > 1 {
                    tr_format!("{0} shown ({1} sel)", shown_count, selected_count)
                } else {
                    tr_format!("{0} shown", shown_count)
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(count_text)
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    )
                    .extend(),
                );

                let export_enabled = if selected_count > 1 {
                    true
                } else {
                    shown_count > 0
                };
                let export_tip = if selected_count > 1 {
                    tr("Batch export selected photos")
                } else {
                    tr("Batch export currently filtered photos")
                };
                if ui
                    .add_enabled(export_enabled, egui::Button::new(tr("Export...")).small())
                    .on_hover_text(export_tip)
                    .clicked()
                {
                    if selected_count > 1 {
                        action.batch_export_selected = true;
                    } else {
                        action.batch_export_filtered = true;
                    }
                }
            });

            // Row 2: EXIF & Keyword Facets + Stack collapse control
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    RichText::new("EXIF")
                        .size(10.5)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );

                if exif_facet_combo(
                    ui,
                    "rawr_facet_camera",
                    tr("All Cameras"),
                    &mut filter.camera_model,
                    &facets.cameras,
                    128.0,
                ) {
                    action.filter_changed = true;
                }
                if exif_facet_combo(
                    ui,
                    "rawr_facet_lens",
                    tr("All Lenses"),
                    &mut filter.lens,
                    &facets.lenses,
                    128.0,
                ) {
                    action.filter_changed = true;
                }
                if exif_facet_combo(
                    ui,
                    "rawr_facet_keyword",
                    tr("All Keywords"),
                    &mut filter.keyword,
                    &facets.keywords,
                    112.0,
                ) {
                    action.filter_changed = true;
                }
                if exif_facet_combo(
                    ui,
                    "rawr_facet_date",
                    tr("All Dates"),
                    &mut filter.capture_date,
                    &facets.dates,
                    102.0,
                ) {
                    action.filter_changed = true;
                }

                ui.separator();

                let stacks_label = if filter.collapse_stacks {
                    tr("Stacks: Collapsed")
                } else {
                    tr("Stacks: Expanded")
                };
                if ui
                    .selectable_label(
                        !filter.collapse_stacks,
                        RichText::new(stacks_label).size(11.0),
                    )
                    .on_hover_text(tr("Collapse or expand all photo stacks in the grid"))
                    .clicked()
                {
                    filter.collapse_stacks = !filter.collapse_stacks;
                    action.filter_changed = true;
                }

                ui.separator();

                // Filter Lock toggle
                let lock_label = if view_state.filter_locked {
                    tr("Locked")
                } else {
                    tr("Lock")
                };
                let lock_btn = egui::Button::new(
                    RichText::new(lock_label)
                        .size(11.0)
                        .strong()
                        .color(if view_state.filter_locked {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        }),
                )
                .small()
                .fill(if view_state.filter_locked {
                    COLOR_LOCK_AMBER
                } else {
                    theme::BG_SURFACE
                })
                .stroke(Stroke::new(
                    1.0,
                    if view_state.filter_locked {
                        COLOR_LOCK_AMBER
                    } else {
                        theme::BORDER_HAIRLINE
                    },
                ));
                if ui
                    .add(lock_btn)
                    .on_hover_text(tr("Lock filter settings across folder and collection switches"))
                    .clicked()
                {
                    view_state.filter_locked = !view_state.filter_locked;
                }

                // Painter tool toggle
                let painter_active = view_state.painter_mode != PainterMode::Off;
                let painter_btn = egui::Button::new(
                    RichText::new(tr("Painter"))
                        .size(11.0)
                        .strong()
                        .color(if painter_active {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        }),
                )
                .small()
                .fill(if painter_active {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_SURFACE
                })
                .stroke(Stroke::new(
                    1.0,
                    if painter_active {
                        theme::ACCENT_INDIGO_HOVER
                    } else {
                        theme::BORDER_HAIRLINE
                    },
                ));
                if ui
                    .add(painter_btn)
                    .on_hover_text(
                        tr("Toggle spray-can Painter tool to click-paint ratings, flags, labels, keywords, or presets"),
                    )
                    .clicked()
                {
                    view_state.painter_mode = if painter_active {
                        PainterMode::Off
                    } else {
                        PainterMode::Rating
                    };
                }

                ui.separator();

                // Background 1:1 / Standard Preview Builder
                if let Some((done, total)) = view_state.preview_build_status {
                    egui::Frame::new()
                        .fill(theme::ACCENT_INDIGO.gamma_multiply(0.22))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(7, 2))
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.7)))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(tr_format!("Previews {0}/{1}", done, total))
                                    .monospace()
                                    .size(10.5)
                                    .color(Color32::WHITE),
                            );
                        });
                    if ui
                        .small_button(tr("Cancel"))
                        .on_hover_text(tr("Cancel background preview generation"))
                        .clicked()
                    {
                        action.cancel_build_previews = true;
                    }
                } else if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Build Previews"))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .small()
                        .fill(theme::BG_SURFACE)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                    )
                    .on_hover_text(
                        tr("Pre-generate high-res standard previews for visible photos in background"),
                    )
                    .clicked()
                {
                    action.build_previews_requested = true;
                }

                // Active Publish Service action button
                if let Some(svc_id) = view_state.active_publish_service_id {
                    ui.separator();
                    if let Some((done, total)) = view_state.publish_running {
                        ui.add_enabled(
                            false,
                            egui::Button::new(
                                RichText::new(tr_format!("Publishing {0}/{1}", done, total))
                                    .monospace()
                                    .size(10.5)
                                    .color(Color32::WHITE),
                            )
                            .small()
                            .fill(theme::ACCENT_INDIGO.gamma_multiply(0.45))
                            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.7))),
                        );
                    } else {
                        let pending = view_state.active_publish_pending_count;
                        let pub_label = if pending > 0 {
                            tr_format!("Publish ({0})", pending)
                        } else {
                            tr("Publish All").to_owned()
                        };
                        let pub_btn = egui::Button::new(
                            RichText::new(pub_label)
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .small()
                        .fill(theme::ACCENT_INDIGO)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                        if ui
                            .add(pub_btn)
                            .on_hover_text(
                                tr("Export new and modified photos to this Publish Service folder"),
                            )
                            .clicked()
                        {
                            action.run_publish_service = Some(svc_id);
                        }
                    }
                }

                // Static HTML Web Gallery export entry
                ui.separator();
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Web Gallery..."))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .small()
                        .fill(theme::BG_SURFACE)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                    )
                    .on_hover_text(tr("Export visible/selected photos as a static HTML Web Gallery"))
                    .clicked()
                {
                    action.open_web_gallery_dialog = true;
                }
            });
        });

    action
}

fn exif_facet_combo(
    ui: &mut egui::Ui,
    id_salt: &str,
    all_label: &str,
    current: &mut Option<String>,
    options: &[String],
    width: f32,
) -> bool {
    let mut changed = false;
    let selected_text = current.as_deref().unwrap_or(all_label);
    egui::ComboBox::from_id_salt(id_salt)
        .width(width)
        .truncate()
        .selected_text(selected_text)
        .show_ui(ui, |ui| {
            if ui.selectable_label(current.is_none(), all_label).clicked() && current.is_some() {
                *current = None;
                changed = true;
            }
            for opt in options {
                let is_selected = current.as_deref() == Some(opt.as_str());
                if ui.selectable_label(is_selected, opt).clicked() && !is_selected {
                    *current = Some(opt.clone());
                    changed = true;
                }
            }
        });
    changed
}

/// Full DAM virtualized Library Grid with multi-selection ribbon, Ctrl/Shift
/// click semantics, Painter batch-spray bar, photo stack pills, and rich
/// album/stack/sync context menus.
#[allow(clippy::too_many_arguments)]
pub fn render_dam_grid(
    ui: &mut egui::Ui,
    entries: &[CatalogEntry],
    active_path: Option<&Path>,
    selected_paths: &HashSet<PathBuf>,
    active_scope: &CatalogScope,
    albums: &[Album],
    view_state: &mut LibraryViewState,
    thumb_size: &mut f32,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    has_clipboard: bool,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    let ctx = ui.ctx().clone();

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(12)),
        )
        .show(ui, |ui| {
            // Grid density controls header
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Grid Size"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::Slider::new(thumb_size, 140.0..=320.0)
                        .show_value(false)
                        .step_by(4.0),
                );
                ui.label(
                    RichText::new(format!("{} px", *thumb_size as i32))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.add(egui::Label::new(
                        RichText::new(
                            tr("Ctrl/Shift-click multi-select  |  Double-click Develop  |  P/X Flag  |  1-5 Rate"),
                        )
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    ).truncate());
                });
            });
            ui.add_space(6.0);

            // Spray-Can Painter bar when active
            if view_state.painter_mode != PainterMode::Off {
                render_painter_strip(ui, view_state);
                ui.add_space(6.0);
            }

            let painter_active = view_state.painter_mode != PainterMode::Off;

            // Multi-select action ribbon when 2+ photos are selected
            if selected_paths.len() > 1 {
                let any_stacked = entries
                    .iter()
                    .any(|e| selected_paths.contains(&e.path) && e.stack_id.is_some());

                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO.gamma_multiply(0.16))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 6))
                    .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.65)))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            egui::Frame::new()
                                .fill(theme::ACCENT_INDIGO)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(8, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(tr_format!("{0} selected", selected_paths.len()))
                                            .size(11.0)
                                            .strong()
                                            .color(Color32::WHITE),
                                    );
                                });

                            if ui.small_button(tr("All")).clicked() {
                                action.select_all_visible = true;
                            }
                            if ui.small_button(tr("Clear")).clicked() {
                                action.clear_multi_selection = true;
                            }

                            ui.separator();

                            if ui
                                .small_button(RichText::new(tr("Pick")).color(COLOR_PICKED))
                                .clicked()
                            {
                                action.bulk_flag = Some(PickFlag::Picked);
                            }
                            if ui
                                .small_button(RichText::new(tr("Reject")).color(COLOR_REJECTED))
                                .clicked()
                            {
                                action.bulk_flag = Some(PickFlag::Rejected);
                            }

                            ui.menu_button(tr("Rate"), |ui| {
                                for star in 0u8..=5 {
                                    let label = if star == 0 {
                                        tr("Clear Rating (0)").to_owned()
                                    } else {
                                        tr_format!("{0} Stars", star)
                                    };
                                    if ui.button(label).clicked() {
                                        action.bulk_rate = Some(star);
                                        ui.close();
                                    }
                                }
                            });

                            ui.menu_button(tr("Label"), |ui| {
                                for color in ColorLabel::ALL {
                                    let label = color.to_xmp_str().map(tr).unwrap_or(tr("None"));
                                    if ui.button(label).clicked() {
                                        action.bulk_color_label = Some(color);
                                        ui.close();
                                    }
                                }
                            });

                            ui.separator();

                            if ui.small_button(tr("Rename...")).clicked() {
                                action.open_batch_rename = true;
                            }
                            if ui.small_button(tr("Stack")).clicked() {
                                action.stack_selected = true;
                            }
                            if any_stacked && ui.small_button(tr("Unstack")).clicked() {
                                action.unstack_paths =
                                    Some(ordered_selection_paths(entries, selected_paths));
                            }

                            ui.menu_button(tr("Add to Album"), |ui| {
                                if albums.is_empty() {
                                    ui.add_enabled(false, egui::Button::new(tr("No albums yet")));
                                } else {
                                    for album in albums {
                                        if ui.button(&album.name).clicked() {
                                            action.add_to_album = Some((
                                                album.id,
                                                ordered_selection_paths(entries, selected_paths),
                                            ));
                                            ui.close();
                                        }
                                    }
                                }
                            });

                            if ui.small_button(tr("Survey")).clicked() {
                                action.open_survey_mode = true;
                            }
                            if ui.small_button(tr("Sync Edits...")).clicked() {
                                action.open_sync_selected = true;
                            }
                            if ui.small_button(tr("Export Selected...")).clicked() {
                                action.batch_export_selected = true;
                            }
                            if ui
                                .small_button(RichText::new(tr("Trash")).color(COLOR_REJECTED))
                                .clicked()
                            {
                                action.bulk_trash = true;
                            }
                        });
                    });
                ui.add_space(8.0);
            }

            if entries.is_empty() {
                let avail = ui.available_rect_before_wrap();
                let card = Rect::from_center_size(avail.center(), Vec2::new(avail.width().min(500.0), 184.0));
                ui.painter().rect(
                    card,
                    CornerRadius::same(10),
                    theme::BG_PANEL,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(card.shrink(18.0)), |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(tr("No photos to display"))
                                .strong()
                                .size(16.0)
                                .color(Color32::WHITE),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                tr("Import from an SD card, open a folder on disk, or relax active filters."),
                            )
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                        );
                        ui.add_space(12.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr("  Import Photos...  ")).color(Color32::WHITE),
                                    )
                                    .fill(theme::ACCENT_INDIGO),
                                )
                                .clicked()
                            {
                                action.open_import_dialog = true;
                            }
                            if ui.button(tr("  Open Folder...  ")).clicked() {
                                action.open_folder_dialog = true;
                            }
                            if ui.button(tr("Quick Start")).clicked() {
                                action.open_quick_start = true;
                            }
                        });
                    });
                });
                return;
            }

            let gap = 10.0;
            ui.spacing_mut().item_spacing.y = gap;
            let desired_card_w = thumb_size.clamp(140.0, 320.0);
            let avail_w = (ui.available_width() - 14.0).max(desired_card_w);
            let cols = ((avail_w + gap) / (desired_card_w + gap))
                .floor()
                .max(1.0) as usize;
            let card_w = ((avail_w - gap * (cols.saturating_sub(1) as f32)) / (cols as f32))
                .max(110.0);
            let thumb_h = (card_w * 0.72).round();
            let card_h = GRID_HEADER_H + thumb_h + 26.0;
            let num_rows = entries.len().div_ceil(cols);

            let mut grid = ScrollArea::vertical();
            if selection_changed(ui, "dam_grid_selection", active_path)
                && let Some(i) = entries
                    .iter()
                    .position(|e| Some(e.path.as_path()) == active_path)
            {
                let top = (i / cols) as f32 * (card_h + gap);
                grid = grid.vertical_scroll_offset(
                    (top - (ui.available_height() - card_h) * 0.5).max(0.0),
                );
            }
            grid.id_salt("rawr_dam_grid_scroll")
                .auto_shrink([false, false])
                .show_rows(ui, card_h, num_rows, |ui, row_range| {
                    ui.spacing_mut().item_spacing = Vec2::new(gap, gap);
                    for row in row_range {
                        let start = row * cols;
                        let end = (start + cols).min(entries.len());
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for (offset, entry) in entries[start..end].iter().enumerate() {
                                let is_primary = active_path.is_some_and(|p| p == entry.path.as_path());
                                let is_multi = selected_paths.contains(&entry.path);
                                let publish_status =
                                    view_state.active_publish_statuses.get(&entry.path).copied();
                                let tex = thumbs.get_or_request(&entry.path, cache, &ctx);
                                let card = ui
                                    .scope(|ui| {
                                        render_dam_grid_card(
                                            ui,
                                            entry,
                                            entries,
                                            tex,
                                            is_primary,
                                            is_multi,
                                            painter_active,
                                            publish_status,
                                            &view_state.publish_services,
                                            view_state.active_publish_service_id,
                                            selected_paths,
                                            active_scope,
                                            albums,
                                            has_clipboard,
                                            Vec2::new(card_w, card_h),
                                            thumb_h,
                                            &mut action,
                                        )
                                    })
                                    .response
                                    .rect;
                                paint_grid_title(
                                    ui.painter(),
                                    card,
                                    start + offset + 1,
                                    entry,
                                    is_primary || is_multi,
                                );
                            }
                        });
                    }
                });
        });

    action
}

fn render_painter_strip(ui: &mut egui::Ui, view_state: &mut LibraryViewState) {
    egui::Frame::new()
        .fill(theme::ACCENT_INDIGO.gamma_multiply(0.14))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 5))
        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.70)))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;

                ui.label(
                    RichText::new(tr("PAINT:"))
                        .size(10.5)
                        .strong()
                        .color(theme::ACCENT_INDIGO_HOVER),
                );

                for mode in PainterMode::ACTIVE {
                    let selected = view_state.painter_mode == mode;
                    let btn = egui::Button::new(
                        RichText::new(tr(mode.label()))
                            .size(11.0)
                            .strong()
                            .color(if selected {
                                Color32::WHITE
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .small()
                    .fill(if selected {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_SURFACE
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if selected {
                            theme::ACCENT_INDIGO_HOVER
                        } else {
                            theme::BORDER_HAIRLINE
                        },
                    ));
                    if ui.add(btn).clicked() {
                        view_state.painter_mode = mode;
                    }
                }

                ui.separator();

                match view_state.painter_mode {
                    PainterMode::Off => {}
                    PainterMode::Rating => {
                        for star in 0u8..=5 {
                            let label = if star == 0 {
                                "0".to_owned()
                            } else {
                                format!("{star}*")
                            };
                            let selected = view_state.painter_rating == star;
                            let btn = egui::Button::new(RichText::new(label).size(11.0).color(
                                if selected {
                                    Color32::WHITE
                                } else {
                                    COLOR_STAR_ON
                                },
                            ))
                            .small()
                            .fill(if selected {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_SURFACE
                            });
                            if ui.add(btn).clicked() {
                                view_state.painter_rating = star;
                            }
                        }
                    }
                    PainterMode::Flag => {
                        for (flag, label, tint) in [
                            (PickFlag::Picked, tr("Pick"), COLOR_PICKED),
                            (PickFlag::Unflagged, tr("Unflag"), theme::TEXT_MUTED),
                            (PickFlag::Rejected, tr("Reject"), COLOR_REJECTED),
                        ] {
                            let selected = view_state.painter_flag == flag;
                            let btn = egui::Button::new(
                                RichText::new(label).size(11.0).strong().color(if selected {
                                    Color32::WHITE
                                } else {
                                    tint
                                }),
                            )
                            .small()
                            .fill(if selected {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_SURFACE
                            });
                            if ui.add(btn).clicked() {
                                view_state.painter_flag = flag;
                            }
                        }
                    }
                    PainterMode::Label => {
                        for label in ColorLabel::ALL {
                            let selected = view_state.painter_label == label;
                            let (swatch_rect, resp) =
                                ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                            let center = swatch_rect.center();
                            if label == ColorLabel::None {
                                ui.painter().circle_stroke(
                                    center,
                                    5.5,
                                    Stroke::new(
                                        if selected { 2.0 } else { 1.0 },
                                        if selected {
                                            Color32::WHITE
                                        } else {
                                            theme::TEXT_MUTED
                                        },
                                    ),
                                );
                            } else {
                                let [r, g, b] = label.rgb();
                                ui.painter()
                                    .circle_filled(center, 5.5, Color32::from_rgb(r, g, b));
                                if selected {
                                    ui.painter().circle_stroke(
                                        center,
                                        7.5,
                                        Stroke::new(1.5, Color32::WHITE),
                                    );
                                }
                            }
                            let tip = label.to_xmp_str().map(tr).unwrap_or(tr("None"));
                            if resp.on_hover_text(tip).clicked() {
                                view_state.painter_label = label;
                            }
                        }
                    }
                    PainterMode::Keyword => {
                        ui.add(
                            egui::TextEdit::singleline(&mut view_state.painter_keyword)
                                .hint_text(tr("keyword..."))
                                .desired_width(132.0),
                        );
                    }
                    PainterMode::Preset => {
                        if view_state.available_preset_names.is_empty() {
                            ui.label(
                                RichText::new(tr("No presets"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            if view_state.painter_preset_idx
                                >= view_state.available_preset_names.len()
                            {
                                view_state.painter_preset_idx = 0;
                            }
                            let current = view_state.available_preset_names
                                [view_state.painter_preset_idx]
                                .as_str();
                            egui::ComboBox::from_id_salt("rawr_painter_preset_combo")
                                .width(136.0)
                                .truncate()
                                .selected_text(current)
                                .show_ui(ui, |ui| {
                                    for (idx, name) in
                                        view_state.available_preset_names.iter().enumerate()
                                    {
                                        ui.selectable_value(
                                            &mut view_state.painter_preset_idx,
                                            idx,
                                            name,
                                        );
                                    }
                                });
                        }
                    }
                }

                ui.separator();

                ui.label(
                    RichText::new(tr("Click thumbnails to paint"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Done")).size(11.0).color(Color32::WHITE),
                        )
                        .small()
                        .fill(theme::BG_CONTROL),
                    )
                    .clicked()
                {
                    view_state.painter_mode = PainterMode::Off;
                }
            });
        });
}

const GRID_HEADER_H: f32 = 24.0;

fn paint_grid_title(
    painter: &egui::Painter,
    rect: Rect,
    index: usize,
    entry: &CatalogEntry,
    selected: bool,
) {
    let center = rect.left_top() + Vec2::new(7.0, GRID_HEADER_H * 0.5);
    let ink = if selected {
        theme::TEXT_ON_SELECTED
    } else {
        theme::TEXT_PRIMARY
    };
    let number = painter.text(
        center,
        Align2::LEFT_CENTER,
        index.to_string(),
        FontId::monospace(10.0),
        if selected {
            ink
        } else {
            Color32::from_gray(180)
        },
    );
    let mut right = rect.right() - 7.0;
    if entry.color_label != ColorLabel::None {
        let [r, g, b] = entry.color_label.rgb();
        let swatch = Rect::from_center_size(Pos2::new(right - 4.0, center.y), Vec2::splat(8.0));
        painter.rect(
            swatch,
            0,
            Color32::from_rgb(r, g, b),
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Outside,
        );
        right -= 15.0;
    }
    let left = number.right() + 8.0;
    let mut name = egui::text::LayoutJob::simple_singleline(
        entry.file_name.clone(),
        FontId::proportional(11.5),
        ink,
    );
    name.wrap = egui::text::TextWrapping::truncate_at_width((right - left).max(0.0));
    name.wrap.overflow_character = Some('.');
    let galley = painter.layout_job(name);
    painter.galley(
        Pos2::new(left, center.y - galley.size().y * 0.5),
        galley,
        ink,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_dam_grid_card(
    ui: &mut egui::Ui,
    entry: &CatalogEntry,
    all_entries: &[CatalogEntry],
    tex: Option<&TextureHandle>,
    is_primary: bool,
    is_multi: bool,
    painter_active: bool,
    publish_status: Option<PublishItemStatus>,
    publish_services: &[PublishServiceRecord],
    active_publish_service_id: Option<i64>,
    selected_paths: &HashSet<PathBuf>,
    active_scope: &CatalogScope,
    albums: &[Album],
    has_clipboard: bool,
    card_size: Vec2,
    thumb_h: f32,
    action: &mut LibraryAction,
) {
    let (rect, response) = ui.allocate_exact_size(card_size, Sense::click());
    let painter = ui.painter();
    let multi_active = selected_paths.len() > 1;

    let bg = if is_primary {
        Color32::from_gray(184)
    } else if is_multi {
        Color32::from_gray(138)
    } else if response.hovered() {
        theme::BG_SURFACE_HOVER
    } else {
        theme::BORDER_SUBTLE
    };
    let border = if painter_active && response.hovered() {
        Stroke::new(2.0, Color32::WHITE)
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };
    painter.rect(rect, 0, bg, border, StrokeKind::Inside);

    let thumb_rect = Rect::from_min_size(
        rect.left_top() + Vec2::new(6.0, GRID_HEADER_H),
        Vec2::new(card_size.x - 12.0, thumb_h),
    );
    painter.rect_filled(thumb_rect, 0, Color32::from_gray(20));

    let tint = if entry.flag == PickFlag::Rejected {
        Color32::from_rgba_unmultiplied(255, 255, 255, 115)
    } else {
        Color32::WHITE
    };

    if let Some(handle) = tex {
        let fit = aspect_fit_rect(thumb_rect.shrink(2.0), handle.resolution_vec2());
        painter.image(handle.id(), fit, UV_FULL, tint);
    } else {
        painter.text(
            thumb_rect.center(),
            Align2::CENTER_CENTER,
            tr("Loading..."),
            FontId::proportional(10.5),
            theme::TEXT_MUTED,
        );
    }

    if painter_active && response.hovered() {
        painter.rect_stroke(
            thumb_rect,
            0,
            Stroke::new(2.0, Color32::WHITE),
            StrokeKind::Inside,
        );
    }

    // Top-left Pick / Reject badge
    let has_flag_badge = entry.flag != PickFlag::Unflagged;
    match entry.flag {
        PickFlag::Picked => {
            draw_corner_badge(
                painter,
                Pos2::new(thumb_rect.left() + 5.0, thumb_rect.top() + 5.0),
                "P",
                COLOR_PICKED,
            );
        }
        PickFlag::Rejected => {
            draw_corner_badge(
                painter,
                Pos2::new(thumb_rect.left() + 5.0, thumb_rect.top() + 5.0),
                "X",
                COLOR_REJECTED,
            );
        }
        PickFlag::Unflagged => {}
    }

    // Stack pill badge (top-left beside flag badge)
    let stack_left = thumb_rect.left() + if has_flag_badge { 27.0 } else { 5.0 };
    let stack_pill_rect = if entry.stack_count > 1 && entry.stack_rank == 0 {
        let text = format!("x{}", entry.stack_count);
        let pill = stack_pill_bounds(Pos2::new(stack_left, thumb_rect.top() + 5.0), &text);
        let hovered = response.hover_pos().is_some_and(|p| pill.contains(p));
        draw_stack_pill(painter, pill, &text, true, hovered);
        Some(pill)
    } else if entry.stack_id.is_some() && entry.stack_rank > 0 {
        let text = format!("#{}", entry.stack_rank + 1);
        let pill = stack_pill_bounds(Pos2::new(stack_left, thumb_rect.top() + 5.0), &text);
        let hovered = response.hover_pos().is_some_and(|p| pill.contains(p));
        draw_stack_pill(painter, pill, &text, false, hovered);
        Some(pill)
    } else {
        None
    };

    // Top-right selection checkmark badge (when multi-selected), Quick Collection dot & Edited dot
    let show_check = (is_multi && !is_primary) || (is_multi && multi_active);
    if show_check {
        let check_center = Pos2::new(thumb_rect.right() - 12.0, thumb_rect.top() + 12.0);
        draw_selection_check(painter, check_center, is_primary);
    }

    let mut right_dot_x = if show_check {
        thumb_rect.right() - 28.0
    } else {
        thumb_rect.right() - 9.0
    };

    if entry.in_quick_collection {
        let qc_center = Pos2::new(right_dot_x, thumb_rect.top() + 9.0);
        painter.circle_filled(qc_center, 4.5, COLOR_QUICK_COLLECTION);
        painter.circle_stroke(qc_center, 4.5, Stroke::new(1.0, theme::BG_CANVAS));
        if response
            .hover_pos()
            .is_some_and(|p| p.distance(qc_center) <= 8.0)
        {
            response
                .clone()
                .on_hover_text(tr("In Quick Collection (B)"));
        }
        right_dot_x -= 13.0;
    }

    if entry.is_edited {
        let dot_center = Pos2::new(right_dot_x, thumb_rect.top() + 9.0);
        painter.circle_filled(dot_center, 4.5, COLOR_EDITED);
        painter.circle_stroke(dot_center, 4.5, Stroke::new(1.0, theme::BG_CANVAS));
    }

    // Bottom-right subtle metadata pills: SP (Smart Preview), VID (Video), GPS (Geotagged)
    let mut badge_right = thumb_rect.right() - 5.0;
    let badge_bottom = thumb_rect.bottom() - 5.0;
    for (present, label, color) in [
        (entry.gps_lat.is_some(), "GPS", COLOR_BADGE_GPS),
        (entry.is_video, "VID", COLOR_BADGE_VID),
        (entry.has_smart_preview, "SP", COLOR_BADGE_SP),
    ] {
        if present {
            let pill_w = (label.len() as f32 * 5.8 + 8.0).max(20.0);
            let pill_rect = Rect::from_min_max(
                Pos2::new(badge_right - pill_w, badge_bottom - 14.0),
                Pos2::new(badge_right, badge_bottom),
            );
            draw_card_tag_pill(painter, pill_rect, label, color);
            badge_right = pill_rect.left() - 4.0;
        }
    }

    // Bottom-left Publish Service status pill: NEW (cyan), MOD (amber), PUB (green)
    if let Some(status) = publish_status {
        let (pub_label, pub_color) = match status {
            PublishItemStatus::NewToPublish => (tr("NEW"), COLOR_PUBLISH_NEW),
            PublishItemStatus::ModifiedToRepublish => ("MOD", COLOR_PUBLISH_MOD),
            PublishItemStatus::UpToDate => ("PUB", COLOR_PUBLISH_OK),
        };
        let pill_w = (pub_label.len() as f32 * 5.8 + 8.0).max(24.0);
        let pill_rect = Rect::from_min_max(
            Pos2::new(thumb_rect.left() + 5.0, badge_bottom - 14.0),
            Pos2::new(thumb_rect.left() + 5.0 + pill_w, badge_bottom),
        );
        draw_card_tag_pill(painter, pill_rect, pub_label, pub_color);
    }

    // Keep the entire rating hit area below the image well.
    let stars_y = thumb_rect.bottom() + 6.0;
    let light = is_primary || is_multi;
    for i in 0..5 {
        let lit = i < entry.rating;
        let center = Pos2::new(rect.left() + 14.0 + 12.0 * f32::from(i), stars_y + 7.0);
        crate::widgets::paint_five_point_star(
            painter,
            center,
            5.0,
            match (light, lit) {
                (true, true) => theme::TEXT_ON_SELECTED,
                (true, false) => Color32::from_gray(95),
                (false, true) => COLOR_STAR_ON,
                (false, false) => Color32::from_gray(114),
            },
            lit,
        );
    }

    painter.text(
        Pos2::new(rect.right() - 8.0, stars_y + 1.0),
        Align2::RIGHT_TOP,
        format_file_size(entry.file_size),
        FontId::monospace(9.5),
        if light {
            theme::TEXT_ON_SELECTED
        } else {
            theme::TEXT_MUTED
        },
    );

    // Click & double-click interactions
    if painter_active {
        if response.clicked() {
            action.paint_photo = Some(entry.path.clone());
        }
    } else if response.double_clicked() {
        let on_stack_pill = response
            .interact_pointer_pos()
            .zip(stack_pill_rect)
            .is_some_and(|(p, r)| r.contains(p));
        if !on_stack_pill {
            action.open_in_develop = Some(entry.path.clone());
        }
    } else if response.clicked() {
        let pointer_pos = response.interact_pointer_pos();
        if let (Some(pos), Some(pill)) = (pointer_pos, stack_pill_rect)
            && pill.contains(pos)
            && let Some(sid) = entry.stack_id
        {
            action.toggle_stack_expand = Some(sid);
        } else {
            if let Some(pos) = pointer_pos
                && pos.y >= stars_y - 2.0
                && pos.y <= rect.bottom()
                && pos.x >= rect.left() + 6.0
                && pos.x <= rect.left() + 70.0
            {
                let star_idx =
                    (((pos.x - (rect.left() + 8.0)) / 12.0).floor() as i32 + 1).clamp(1, 5) as u8;
                let new_rating = if entry.rating == star_idx {
                    0
                } else {
                    star_idx
                };
                action.quick_rate = Some((entry.path.clone(), new_rating));
            }
            let (ctrl, shift) = ui
                .ctx()
                .input(|i| (i.modifiers.command || i.modifiers.ctrl, i.modifiers.shift));
            action.click_photo = Some((entry.path.clone(), ctrl, shift));
        }
    }

    attach_dam_context_menu(
        &response,
        entry,
        all_entries,
        selected_paths,
        active_scope,
        albums,
        publish_services,
        active_publish_service_id,
        has_clipboard,
        action,
    );
}

#[allow(clippy::too_many_arguments)]
fn attach_dam_context_menu(
    response: &egui::Response,
    entry: &CatalogEntry,
    all_entries: &[CatalogEntry],
    selected_paths: &HashSet<PathBuf>,
    active_scope: &CatalogScope,
    albums: &[Album],
    publish_services: &[PublishServiceRecord],
    active_publish_service_id: Option<i64>,
    has_clipboard: bool,
    action: &mut LibraryAction,
) {
    response.context_menu(|ui| {
        // Compute target paths lazily only when the context menu is actually open.
        let target_paths: Vec<PathBuf> =
            if selected_paths.contains(&entry.path) && selected_paths.len() > 1 {
                ordered_selection_paths(all_entries, selected_paths)
            } else {
                vec![entry.path.clone()]
            };
        let bulk_target = target_paths.len() > 1;
        if ui.button(tr("Open in Develop")).clicked() {
            action.open_in_develop = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Set as Compare Candidate")).clicked() {
            action.set_compare_secondary = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Set as Reference Photo (Develop)")).clicked() {
            action.set_reference_photo = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Edit in External Editor...")).clicked() {
            action.edit_in_external = Some(entry.path.clone());
            ui.close();
        }
        if selected_paths.len() >= 2
            && ui
                .button(tr_format!("Survey Selected ({0})", selected_paths.len()))
                .clicked()
        {
            action.open_survey_mode = true;
            ui.close();
        }

        ui.separator();

        if ui.button(tr("Build Smart Preview(s)")).clicked() {
            action.build_smart_previews = Some(target_paths.clone());
            ui.close();
        }
        if ui.button(tr("Move to Folder...")).clicked() {
            action.move_photos_to_folder = Some(target_paths.clone());
            ui.close();
        }

        ui.separator();

        let qc_label = if entry.in_quick_collection {
            tr("Remove from Quick Collection (B)")
        } else {
            tr("Add to Quick Collection (B)")
        };
        if ui.button(qc_label).clicked() {
            action.toggle_quick_collection = Some(entry.path.clone());
            ui.close();
        }

        ui.menu_button(tr("Add to Album"), |ui| {
            if albums.is_empty() {
                ui.add_enabled(false, egui::Button::new(tr("No albums yet")));
            } else {
                for album in albums {
                    if ui.button(&album.name).clicked() {
                        action.add_to_album = Some((album.id, target_paths.clone()));
                        ui.close();
                    }
                }
            }
        });
        if let CatalogScope::Album(album_id) = *active_scope
            && ui.button(tr("Remove from Album")).clicked()
        {
            action.remove_from_album = Some((album_id, target_paths.clone()));
            ui.close();
        }

        if !publish_services.is_empty() {
            ui.menu_button(tr("Add to Publish Service"), |ui| {
                for svc in publish_services {
                    if ui.button(&svc.name).clicked() {
                        action.add_to_publish_service = Some((svc.id, target_paths.clone()));
                        ui.close();
                    }
                }
            });
        }
        if let Some(svc_id) = active_publish_service_id
            && ui.button(tr("Remove from Publish Service")).clicked()
        {
            action.remove_from_publish_service = Some((svc_id, target_paths.clone()));
            ui.close();
        }

        ui.separator();

        if selected_paths.len() >= 2
            && ui
                .button(tr_format!("Stack Selected ({0})", selected_paths.len()))
                .clicked()
        {
            action.stack_selected = true;
            ui.close();
        }
        if entry.stack_id.is_some() && ui.button(tr("Unstack")).clicked() {
            action.unstack_paths = Some(target_paths.clone());
            ui.close();
        }
        if entry.stack_id.is_some()
            && entry.stack_rank > 0
            && ui.button(tr("Promote to Top of Stack")).clicked()
        {
            action.promote_stack_top = Some(entry.path.clone());
            ui.close();
        }

        ui.separator();

        if ui.button(tr("Copy Settings...")).clicked() {
            action.open_copy_settings = true;
            ui.close();
        }
        if ui
            .add_enabled(has_clipboard, egui::Button::new(tr("Paste Settings...")))
            .clicked()
        {
            action.open_paste_settings = true;
            ui.close();
        }
        if ui.button(tr("Batch Rename...")).clicked() {
            action.open_batch_rename = true;
            ui.close();
        }

        ui.separator();

        if ui
            .button(RichText::new(tr("Flag as Picked (P)")).color(COLOR_PICKED))
            .clicked()
        {
            if bulk_target {
                action.bulk_flag = Some(PickFlag::Picked);
            } else {
                action.quick_flag = Some((entry.path.clone(), PickFlag::Picked));
            }
            ui.close();
        }
        if ui
            .button(RichText::new(tr("Flag as Rejected (X)")).color(COLOR_REJECTED))
            .clicked()
        {
            if bulk_target {
                action.bulk_flag = Some(PickFlag::Rejected);
            } else {
                action.quick_flag = Some((entry.path.clone(), PickFlag::Rejected));
            }
            ui.close();
        }
        if ui.button(tr("Clear Flag (U)")).clicked() {
            if bulk_target {
                action.bulk_flag = Some(PickFlag::Unflagged);
            } else {
                action.quick_flag = Some((entry.path.clone(), PickFlag::Unflagged));
            }
            ui.close();
        }
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Rate:"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            for star in 0u8..=5 {
                if ui.small_button(star.to_string()).clicked() {
                    if bulk_target {
                        action.bulk_rate = Some(star);
                    } else {
                        action.quick_rate = Some((entry.path.clone(), star));
                    }
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui
            .button(RichText::new(tr("Move to Trash...")).color(COLOR_REJECTED))
            .clicked()
        {
            if bulk_target {
                action.bulk_trash = true;
            } else {
                action.trash_photo = Some(entry.path.clone());
            }
            ui.close();
        }
    });
}

fn stack_pill_bounds(top_left: Pos2, text: &str) -> Rect {
    let w = (text.len() as f32 * 6.5 + 10.0).max(24.0);
    Rect::from_min_size(top_left, Vec2::new(w, 18.0))
}

fn draw_stack_pill(painter: &egui::Painter, rect: Rect, text: &str, is_cover: bool, hovered: bool) {
    let fill = if hovered {
        theme::ACCENT_INDIGO.gamma_multiply(0.85)
    } else if is_cover {
        Color32::from_black_alpha(195)
    } else {
        Color32::from_black_alpha(165)
    };
    let stroke_col = if hovered {
        Color32::WHITE
    } else if is_cover {
        theme::ACCENT_INDIGO_HOVER
    } else {
        theme::TEXT_MUTED
    };
    painter.rect_filled(rect, CornerRadius::same(4), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, stroke_col),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(10.0),
        if is_cover || hovered {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        },
    );
}

fn draw_card_tag_pill(painter: &egui::Painter, rect: Rect, text: &str, color: Color32) {
    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_black_alpha(190));
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, color.gamma_multiply(0.85)),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(8.5),
        color,
    );
}

fn draw_selection_check(painter: &egui::Painter, center: Pos2, is_primary: bool) {
    let fill = if is_primary {
        theme::TEXT_ON_SELECTED
    } else {
        theme::BG_SELECTED_ROW
    };
    let ink = if is_primary {
        Color32::WHITE
    } else {
        theme::TEXT_ON_SELECTED
    };
    painter.circle_filled(center, 7.5, fill);
    painter.circle_stroke(center, 7.5, Stroke::new(1.0, theme::BG_CANVAS));
    let p0 = Pos2::new(center.x - 3.4, center.y + 0.2);
    let p1 = Pos2::new(center.x - 0.8, center.y + 2.8);
    let p2 = Pos2::new(center.x + 3.6, center.y - 2.6);
    painter.add(egui::Shape::line(vec![p0, p1, p2], Stroke::new(1.6, ink)));
}

fn ordered_selection_paths(
    entries: &[CatalogEntry],
    selected_paths: &HashSet<PathBuf>,
) -> Vec<PathBuf> {
    let mut ordered = Vec::with_capacity(selected_paths.len());
    let mut seen = HashSet::with_capacity(selected_paths.len());
    for entry in entries {
        if selected_paths.contains(&entry.path) && seen.insert(entry.path.clone()) {
            ordered.push(entry.path.clone());
        }
    }
    if ordered.len() < selected_paths.len() {
        let mut remainder: Vec<PathBuf> = selected_paths
            .iter()
            .filter(|p| !seen.contains(*p))
            .cloned()
            .collect();
        remainder.sort();
        ordered.extend(remainder);
    }
    ordered
}

/// Persistent editable buffers for the right-hand Metadata & Keywords inspector.
#[derive(Debug, Default, Clone)]
pub struct MetadataPanelState {
    pub loaded_path: Option<PathBuf>,
    pub title_buf: String,
    pub caption_buf: String,
    pub new_keyword_buf: String,
    pub active_keyword_set_idx: usize,
    pub batch_denoise_status: Option<String>,
}

/// Right-hand Library Inspector featuring studio Quick Develop (presets, Auto Tone, B&W,
/// Reset, and compact Exposure/Temp/Contrast/Vibrance nudges) alongside Metadata, EXIF, Keywords,
/// and Album membership.
#[allow(clippy::too_many_arguments)]
pub fn render_library_right_panel(
    ui: &mut egui::Ui,
    state: &mut MetadataPanelState,
    view_state: &mut LibraryViewState,
    entry: Option<&CatalogEntry>,
    albums: &[Album],
    photo_album_ids: &[i64],
    presets: &[rawr_core::Preset],
    selected_count: usize,
) -> LibraryAction {
    let mut action = LibraryAction::default();

    // Sync editable buffers when the inspected photo changes
    let current_path = entry.map(|e| e.path.as_path());
    if state.loaded_path.as_deref() != current_path {
        state.loaded_path = current_path.map(Path::to_path_buf);
        state.title_buf = entry.and_then(|e| e.title.clone()).unwrap_or_default();
        state.caption_buf = entry.and_then(|e| e.caption.clone()).unwrap_or_default();
        state.new_keyword_buf.clear();
    }

    egui::Panel::right("rawr_library_metadata")
        .default_size(264.0)
        .size_range(220.0..=340.0)
        .resizable(true)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(10))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("LIBRARY INSPECTOR"))
                        .size(11.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("x")
                        .on_hover_text(tr("Close Library Inspector panel"))
                        .clicked()
                    {
                        action.toggle_metadata_panel = true;
                    }
                });
            });
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);

            let Some(e) = entry else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new(tr(
                            "Select a photo for Quick Develop, EXIF, keywords, and albums.",
                        ))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                    );
                });
                return;
            };

            let mut keywords = e.keywords.clone();
            let mut commit_metadata = false;

            ScrollArea::vertical()
                .id_salt("rawr_metadata_inspector_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // -- QUICK DEVELOP ----------------------------------------
                    egui::CollapsingHeader::new(
                        RichText::new(tr("QUICK DEVELOP"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    )
                    .id_salt("rawr_library_quick_develop")
                    .default_open(true)
                    .show_unindented(ui, |ui| {
                        render_quick_develop_section(
                            ui,
                            e,
                            presets,
                            selected_count,
                            state.batch_denoise_status.as_deref(),
                            &mut action,
                        );
                    });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    // -- METADATA & KEYWORDS ----------------------------------
                    ui.label(
                        RichText::new(tr("METADATA & KEYWORDS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    // -- FILE & EXIF SUMMARY ----------------------------------
                    egui::Frame::new()
                        .fill(theme::BG_CANVAS)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(8))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&e.file_name)
                                        .strong()
                                        .size(12.5)
                                        .color(Color32::WHITE),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&e.file_name);

                            ui.add_space(4.0);
                            meta_kv_row(ui, tr("Size"), &format_file_size(e.file_size));
                            if let Some(date) = e.capture_date.as_deref()
                                && !date.trim().is_empty()
                            {
                                meta_kv_row(ui, tr("Captured"), date);
                            }
                            if let Some(cam) = e.camera_model.as_deref()
                                && !cam.trim().is_empty()
                            {
                                meta_kv_row(ui, tr("Camera"), cam);
                            }
                            if let Some(lens) = e.lens.as_deref()
                                && !lens.trim().is_empty()
                            {
                                meta_kv_row(ui, tr("Lens"), lens);
                            }

                            let mut exposure_parts: Vec<String> = Vec::new();
                            if let Some(iso) = e.iso {
                                exposure_parts.push(format!("ISO {iso}"));
                            }
                            if let Some(ap) = e.aperture {
                                exposure_parts.push(format!("f/{ap:.1}"));
                            }
                            if let Some(shutter) = e.shutter.as_deref()
                                && !shutter.trim().is_empty()
                            {
                                exposure_parts.push(shutter.to_owned());
                            }
                            if let Some(focal) = e.focal_mm {
                                exposure_parts.push(format!("{focal:.0}mm"));
                            }
                            if !exposure_parts.is_empty() {
                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new(exposure_parts.join("  |  "))
                                        .monospace()
                                        .size(10.5)
                                        .color(theme::ACCENT_INDIGO_HOVER),
                                );
                            }
                        });

                    ui.add_space(10.0);

                    // -- METADATA PRESET --------------------------------------
                    ui.label(
                        RichText::new(tr("METADATA PRESET"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    let has_meta_presets = !view_state.metadata_presets.is_empty();
                    if has_meta_presets
                        && view_state.selected_metadata_preset_idx
                            >= view_state.metadata_presets.len()
                    {
                        view_state.selected_metadata_preset_idx = 0;
                    }
                    let selected_preset_label = view_state
                        .metadata_presets
                        .get(view_state.selected_metadata_preset_idx)
                        .map(|p| p.name.as_str())
                        .unwrap_or(tr("No presets"));

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let combo_w = (ui.available_width() - 56.0).max(90.0);
                        egui::ComboBox::from_id_salt("rawr_metadata_preset_combo")
                            .width(combo_w)
                            .truncate()
                            .selected_text(selected_preset_label)
                            .show_ui(ui, |ui| {
                                for (idx, preset) in view_state.metadata_presets.iter().enumerate()
                                {
                                    ui.selectable_value(
                                        &mut view_state.selected_metadata_preset_idx,
                                        idx,
                                        &preset.name,
                                    );
                                }
                            });
                        if ui
                            .add_enabled(
                                has_meta_presets,
                                egui::Button::new(RichText::new(tr("Apply")).size(11.0)).small(),
                            )
                            .on_hover_text(tr(
                                "Apply selected IPTC/XMP metadata preset to the active selection",
                            ))
                            .clicked()
                        {
                            action.apply_metadata_preset = view_state
                                .metadata_presets
                                .get(view_state.selected_metadata_preset_idx)
                                .cloned();
                        }
                    });

                    if let Some(creator) = e.creator.as_deref().filter(|s| !s.trim().is_empty()) {
                        ui.add_space(3.0);
                        meta_kv_muted_row(ui, tr("Creator"), creator);
                    }
                    if let Some(copyright) = e.copyright.as_deref().filter(|s| !s.trim().is_empty())
                    {
                        ui.add_space(2.0);
                        meta_kv_muted_row(ui, tr("Copyright"), copyright);
                    }

                    ui.add_space(10.0);

                    // -- TITLE & CAPTION --------------------------------------
                    ui.label(
                        RichText::new(tr("DESCRIPTION"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    let title_dirty = clean_optional_text(&state.title_buf)
                        != clean_optional_text(e.title.as_deref().unwrap_or(""));
                    let caption_dirty = clean_optional_text(&state.caption_buf)
                        != clean_optional_text(e.caption.as_deref().unwrap_or(""));
                    let text_dirty = title_dirty || caption_dirty;

                    ui.label(
                        RichText::new(tr("Title"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    let title_resp = ui.add(
                        egui::TextEdit::singleline(&mut state.title_buf)
                            .hint_text(tr("Add title..."))
                            .desired_width(ui.available_width()),
                    );
                    if title_resp.lost_focus()
                        && (ui.input(|i| i.key_pressed(egui::Key::Enter)) || title_dirty)
                    {
                        commit_metadata = true;
                    }

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr("Caption"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    let caption_resp = ui.add(
                        egui::TextEdit::multiline(&mut state.caption_buf)
                            .hint_text(tr("Add caption or notes..."))
                            .desired_rows(3)
                            .desired_width(ui.available_width()),
                    );
                    if caption_resp.lost_focus() && caption_dirty {
                        commit_metadata = true;
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(text_dirty, egui::Button::new(tr("Save Metadata")).small())
                            .clicked()
                        {
                            commit_metadata = true;
                        }
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // -- KEYWORDS ---------------------------------------------
                    ui.label(
                        RichText::new(tr("KEYWORDS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    if keywords.is_empty() {
                        ui.label(
                            RichText::new(tr("No keywords yet"))
                                .size(11.0)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        let mut remove_idx: Option<usize> = None;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                            for (idx, kw) in keywords.iter().enumerate() {
                                let btn = egui::Button::new(
                                    RichText::new(format!("{kw} x"))
                                        .size(11.0)
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .fill(theme::BG_SURFACE)
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .corner_radius(CornerRadius::same(10));
                                if ui
                                    .add(btn)
                                    .on_hover_text(tr("Click to remove keyword"))
                                    .clicked()
                                {
                                    remove_idx = Some(idx);
                                }
                            }
                        });
                        if let Some(idx) = remove_idx {
                            keywords.remove(idx);
                            commit_metadata = true;
                        }
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let kw_w = (ui.available_width() - 32.0).max(80.0);
                        let kw_resp = ui.add(
                            egui::TextEdit::singleline(&mut state.new_keyword_buf)
                                .hint_text(tr("Add keyword..."))
                                .desired_width(kw_w),
                        );
                        let enter =
                            kw_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let add_clicked = ui
                            .small_button("+")
                            .on_hover_text(tr("Add keyword (comma-separated supported)"))
                            .clicked();
                        if enter || add_clicked {
                            let added = append_keywords(&mut keywords, &state.new_keyword_buf);
                            state.new_keyword_buf.clear();
                            if added {
                                commit_metadata = true;
                            }
                            if enter {
                                kw_resp.request_focus();
                            }
                        }
                    });

                    // -- KEYWORD SETS (9-slot quick-tagger) -------------------
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(tr("KEYWORD SETS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    let keyword_sets = builtin_keyword_sets();
                    if !keyword_sets.is_empty() {
                        if state.active_keyword_set_idx >= keyword_sets.len() {
                            state.active_keyword_set_idx = 0;
                        }
                        let active_set = &keyword_sets[state.active_keyword_set_idx];
                        egui::ComboBox::from_id_salt("rawr_keyword_set_combo")
                            .width(ui.available_width())
                            .truncate()
                            .selected_text(&active_set.name)
                            .show_ui(ui, |ui| {
                                for (idx, set) in keyword_sets.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut state.active_keyword_set_idx,
                                        idx,
                                        &set.name,
                                    );
                                }
                            });

                        ui.add_space(5.0);
                        let active_set = &keyword_sets[state.active_keyword_set_idx];
                        let slot_gap = 4.0;
                        let slot_w = ((ui.available_width() - slot_gap * 2.0) / 3.0).max(56.0);
                        egui::Grid::new("rawr_keyword_set_slots_grid")
                            .num_columns(3)
                            .spacing([slot_gap, 4.0])
                            .show(ui, |ui| {
                                ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                                for (slot_idx, slot) in active_set.slots.iter().enumerate() {
                                    let short_label =
                                        slot.rsplit('>').next().map(str::trim).unwrap_or(slot);
                                    let already_tagged =
                                        keywords.iter().any(|k| k.eq_ignore_ascii_case(slot));
                                    let btn = egui::Button::new(
                                        RichText::new(short_label).size(9.5).color(
                                            if already_tagged {
                                                Color32::WHITE
                                            } else {
                                                theme::TEXT_PRIMARY
                                            },
                                        ),
                                    )
                                    .truncate()
                                    .fill(if already_tagged {
                                        theme::ACCENT_INDIGO.gamma_multiply(0.45)
                                    } else {
                                        theme::BG_SURFACE
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if already_tagged {
                                            theme::ACCENT_INDIGO
                                        } else {
                                            theme::BORDER_HAIRLINE
                                        },
                                    ));
                                    if ui
                                        .add_sized([slot_w, 22.0], btn)
                                        .on_hover_text(tr_format!(
                                            "Quick-tag: {0} (slot {1})",
                                            slot,
                                            slot_idx + 1
                                        ))
                                        .clicked()
                                    {
                                        action.apply_keyword_slot = Some(slot.clone());
                                    }
                                    if (slot_idx + 1) % 3 == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // -- ALBUMS MEMBERSHIP ------------------------------------
                    ui.label(
                        RichText::new(tr("ALBUMS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    if albums.is_empty() {
                        ui.label(
                            RichText::new(tr("No albums created yet"))
                                .size(11.0)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        for album in albums {
                            let mut is_member = photo_album_ids.contains(&album.id);
                            if ui.checkbox(&mut is_member, &album.name).changed() {
                                if is_member {
                                    action.add_to_album = Some((album.id, vec![e.path.clone()]));
                                } else {
                                    action.remove_from_album =
                                        Some((album.id, vec![e.path.clone()]));
                                }
                            }
                        }
                    }
                });

            if commit_metadata {
                action.update_metadata = Some((
                    e.path.clone(),
                    clean_optional_text(&state.title_buf),
                    clean_optional_text(&state.caption_buf),
                    keywords,
                ));
            }
        });

    action
}

fn render_quick_develop_section(
    ui: &mut egui::Ui,
    entry: &CatalogEntry,
    presets: &[rawr_core::Preset],
    selected_count: usize,
    batch_denoise_status: Option<&str>,
    action: &mut LibraryAction,
) {
    egui::Frame::new()
        .fill(theme::BG_CANVAS)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            // Target badge: multi-select count or active photo name
            if selected_count > 1 {
                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO.gamma_multiply(0.24))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(6, 2))
                    .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.75)))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr_format!("Applies to {0} selected", selected_count))
                                .size(10.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });
            } else {
                ui.add(
                    egui::Label::new(
                        RichText::new(&entry.file_name)
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    )
                    .truncate(),
                )
                .on_hover_text(&entry.file_name);
            }

            ui.add_space(5.0);

            // Saved Preset ComboBox
            ui.label(
                RichText::new(tr("Saved Preset"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("rawr_quick_dev_preset")
                .width(ui.available_width())
                .truncate()
                .selected_text(if presets.is_empty() {
                    tr("No presets")
                } else {
                    tr("Apply preset...")
                })
                .show_ui(ui, |ui| {
                    if presets.is_empty() {
                        ui.add_enabled(false, egui::Button::new(tr("No presets available")));
                    } else {
                        for preset in presets {
                            let label = format!("{} - {}", preset.category, preset.name);
                            if ui.selectable_label(false, label).clicked() {
                                action.quick_develop =
                                    Some(QuickDevelopOp::ApplyPreset(preset.clone()));
                            }
                        }
                    }
                });

            ui.add_space(6.0);

            // Row of quick action buttons: Auto Tone | B&W | Reset
            let gap = 4.0;
            let row_w = ui.available_width();
            let auto_w = ((row_w - gap * 2.0) * 0.44).max(62.0);
            let small_w = ((row_w - gap * 2.0 - auto_w) * 0.5).max(38.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);

                if ui
                    .add_sized(
                        [auto_w, 22.0],
                        egui::Button::new(
                            RichText::new(tr("Auto Tone"))
                                .size(10.5)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO),
                    )
                    .on_hover_text(tr("Apply smart Auto Tone"))
                    .clicked()
                {
                    action.quick_develop = Some(QuickDevelopOp::AutoTone);
                }

                if ui
                    .add_sized(
                        [small_w, 22.0],
                        egui::Button::new(RichText::new(tr("B&W")).size(10.5)),
                    )
                    .on_hover_text(tr("Toggle Black & White"))
                    .clicked()
                {
                    action.quick_develop = Some(QuickDevelopOp::ToggleBw);
                }

                if ui
                    .add_sized(
                        [small_w, 22.0],
                        egui::Button::new(RichText::new(tr("Reset")).size(10.5)),
                    )
                    .on_hover_text(tr("Reset all Develop settings"))
                    .clicked()
                {
                    action.quick_develop = Some(QuickDevelopOp::ResetAll);
                }
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);

            // Compact Quick Develop nudge grid
            let mut nudge_row = |label: &str, buttons: &[(&str, QuickDevelopOp, &str)]| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                    ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        for (btn_label, op, tip) in buttons.iter().rev() {
                            if ui
                                .add(
                                    egui::Button::new(RichText::new(*btn_label).size(10.0)).small(),
                                )
                                .on_hover_text(*tip)
                                .clicked()
                            {
                                action.quick_develop = Some(op.clone());
                            }
                        }
                    });
                });
            };

            nudge_row(
                tr("Exposure"),
                &[
                    (
                        "-1",
                        QuickDevelopOp::ExposureDelta(-1.0),
                        tr("Exposure -1 EV"),
                    ),
                    (
                        "-1/3",
                        QuickDevelopOp::ExposureDelta(-1.0 / 3.0),
                        tr("Exposure -1/3 EV"),
                    ),
                    (
                        "+1/3",
                        QuickDevelopOp::ExposureDelta(1.0 / 3.0),
                        tr("Exposure +1/3 EV"),
                    ),
                    (
                        "+1",
                        QuickDevelopOp::ExposureDelta(1.0),
                        tr("Exposure +1 EV"),
                    ),
                ],
            );
            nudge_row(
                tr("Temp"),
                &[
                    (
                        tr("Cool"),
                        QuickDevelopOp::TempDelta(-12.0),
                        tr("Cooler White Balance"),
                    ),
                    (
                        tr("Warm"),
                        QuickDevelopOp::TempDelta(12.0),
                        tr("Warmer White Balance"),
                    ),
                ],
            );
            nudge_row(
                tr("Contrast"),
                &[
                    (
                        "-",
                        QuickDevelopOp::ContrastDelta(-15.0),
                        tr("Decrease Contrast"),
                    ),
                    (
                        "+",
                        QuickDevelopOp::ContrastDelta(15.0),
                        tr("Increase Contrast"),
                    ),
                ],
            );
            nudge_row(
                tr("Vibrance"),
                &[
                    (
                        "-",
                        QuickDevelopOp::VibranceDelta(-15.0),
                        tr("Decrease Vibrance"),
                    ),
                    (
                        "+",
                        QuickDevelopOp::VibranceDelta(15.0),
                        tr("Increase Vibrance"),
                    ),
                ],
            );

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(5.0);
            render_batch_ai_denoise_controls(ui, selected_count, batch_denoise_status, action);
        });
}

fn render_batch_ai_denoise_controls(
    ui: &mut egui::Ui,
    selected_count: usize,
    batch_denoise_status: Option<&str>,
    action: &mut LibraryAction,
) {
    let can_start = selected_count >= 1 && batch_denoise_status.is_none();
    let btn_label = tr_format!("Batch AI Denoise ({0})", selected_count);
    let btn = egui::Button::new(
        RichText::new(btn_label)
            .size(11.0)
            .strong()
            .color(if can_start {
                Color32::WHITE
            } else {
                theme::TEXT_MUTED
            }),
    )
    .fill(if can_start {
        theme::ACCENT_INDIGO
    } else {
        theme::BG_CONTROL
    })
    .stroke(Stroke::new(
        1.0,
        if can_start {
            theme::ACCENT_INDIGO_HOVER
        } else {
            theme::BORDER_HAIRLINE
        },
    ))
    .min_size(Vec2::new(ui.available_width(), 24.0));

    if ui
        .add_enabled(can_start, btn)
        .on_hover_text(
            tr("Run your selected AI Denoise model (Auto: RawNIND Bayer / TreeNet Standard) across all selected photos and save non-destructive cached layers"),
        )
        .clicked()
    {
        action.batch_ai_denoise_requested = true;
    }

    if let Some(status) = batch_denoise_status {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(6, 4))
            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.6)))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.spinner();
                    let label_w = (ui.available_width() - 56.0).max(40.0);
                    ui.add_sized(
                        [label_w, 16.0],
                        egui::Label::new(
                            RichText::new(status).size(10.5).color(theme::TEXT_PRIMARY),
                        )
                        .truncate(),
                    )
                    .on_hover_text(status);

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let cancel_btn = egui::Button::new(
                            RichText::new(tr("Cancel"))
                                .size(10.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(185, 28, 28))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(220, 38, 38)))
                        .small();
                        if ui.add(cancel_btn).clicked() {
                            action.cancel_batch_ai_denoise = true;
                        }
                    });
                });
            });
    }
}

fn meta_kv_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new(value).size(10.5).color(theme::TEXT_PRIMARY))
                    .truncate(),
            )
            .on_hover_text(value);
        });
    });
}

fn meta_kv_muted_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new(value).size(10.5).color(theme::TEXT_MUTED))
                    .truncate(),
            )
            .on_hover_text(value);
        });
    });
}

fn clean_optional_text(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn append_keywords(keywords: &mut Vec<String>, raw_input: &str) -> bool {
    let mut added = false;
    for part in raw_input.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let exists = keywords
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed));
        if !exists {
            keywords.push(trimmed.to_owned());
            added = true;
        }
    }
    added
}

/// Multi-photo Survey Mode comparing 2-9 candidate shots side-by-side to narrow
/// down a burst until the strongest frame remains.
pub fn render_survey_view(
    ui: &mut egui::Ui,
    survey_entries: &[CatalogEntry],
    active_path: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    let ctx = ui.ctx().clone();
    let shown = &survey_entries[..survey_entries.len().min(9)];

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(10)),
        )
        .show(ui, |ui| {
            // Top Survey toolbar
            ui.horizontal(|ui| {
                let header = if survey_entries.len() > shown.len() {
                    tr_format!("SURVEY MODE ({0} of {1} photos)", shown.len(), survey_entries.len())
                } else {
                    tr_format!("SURVEY MODE ({0} photos)", shown.len())
                };
                ui.label(
                    RichText::new(header)
                        .strong()
                        .size(11.5)
                        .color(Color32::WHITE),
                );
                ui.separator();
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            tr("Narrow down a burst - click x to dismiss candidates, P/X to flag, 1-5 to rate, double-click to Develop"),
                        )
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                    )
                    .truncate(),
                );
            });
            ui.add_space(8.0);

            if shown.is_empty() {
                let avail = ui.available_rect_before_wrap();
                let card = Rect::from_center_size(avail.center(), Vec2::new(420.0, 140.0));
                ui.painter().rect(
                    card,
                    CornerRadius::same(10),
                    theme::BG_PANEL,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(card.shrink(18.0)), |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(14.0);
                        ui.label(
                            RichText::new(tr("No photos in Survey"))
                                .strong()
                                .size(15.0)
                                .color(Color32::WHITE),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                tr("Select 2-9 photos in Library Grid and click Survey to compare a burst side-by-side."),
                            )
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                        );
                    });
                });
                return;
            }

            let (cols, rows) = survey_grid_dims(shown.len());
            let avail = ui.available_rect_before_wrap();
            let gap = 8.0;
            let tile_w =
                ((avail.width() - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(120.0);
            let tile_h =
                ((avail.height() - gap * (rows.saturating_sub(1) as f32)) / rows as f32).max(120.0);

            for (idx, entry) in shown.iter().enumerate() {
                let col = idx % cols;
                let row = idx / cols;
                let tile_min = Pos2::new(
                    avail.left() + col as f32 * (tile_w + gap),
                    avail.top() + row as f32 * (tile_h + gap),
                );
                let tile_rect = Rect::from_min_size(tile_min, Vec2::new(tile_w, tile_h));
                let is_active = active_path.is_some_and(|p| p == entry.path.as_path());
                let tex = thumbs.get_or_request(&entry.path, cache, &ctx);

                ui.scope_builder(egui::UiBuilder::new().max_rect(tile_rect), |ui| {
                    render_survey_tile(ui, entry, tex, is_active, &mut action);
                });
            }
        });

    action
}

fn survey_grid_dims(count: usize) -> (usize, usize) {
    match count {
        0 | 1 => (1, 1),
        2 => (2, 1),
        3..=4 => (2, 2),
        5..=6 => (3, 2),
        _ => (3, 3),
    }
}

fn render_survey_tile(
    ui: &mut egui::Ui,
    entry: &CatalogEntry,
    tex: Option<&TextureHandle>,
    is_active: bool,
    action: &mut LibraryAction,
) {
    let border = if is_active {
        Stroke::new(2.0, theme::ACCENT_INDIGO)
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };

    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(6))
        .stroke(border)
        .show(ui, |ui| {
            let inner_size = ui.available_size();
            ui.set_min_size(inner_size);
            ui.set_max_size(inner_size);

            // Tile header: filename + Develop + dismiss x
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let name_w = (ui.available_width() - 88.0).max(40.0);
                ui.add_sized(
                    [name_w, 18.0],
                    egui::Label::new(RichText::new(&entry.file_name).strong().size(11.5).color(
                        if entry.flag == PickFlag::Rejected {
                            theme::TEXT_MUTED
                        } else {
                            Color32::WHITE
                        },
                    ))
                    .truncate(),
                )
                .on_hover_text(&entry.file_name);

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("x")
                        .on_hover_text(tr("Dismiss from Survey"))
                        .clicked()
                    {
                        action.remove_from_survey = Some(entry.path.clone());
                    }
                    if ui
                        .small_button(tr("Develop"))
                        .on_hover_text(tr("Open this candidate in Develop"))
                        .clicked()
                    {
                        action.open_in_develop = Some(entry.path.clone());
                    }
                });
            });

            ui.add_space(4.0);

            // Aspect-fit image area
            let footer_reserve = 28.0;
            let img_h = (ui.available_height() - footer_reserve).max(48.0);
            let img_size = Vec2::new(ui.available_width().max(48.0), img_h);
            let (img_rect, img_resp) = ui.allocate_exact_size(img_size, Sense::click());
            let painter = ui.painter();

            painter.rect_filled(img_rect, CornerRadius::same(4), theme::BG_CANVAS);

            let tint = if entry.flag == PickFlag::Rejected {
                Color32::from_rgba_unmultiplied(255, 255, 255, 115)
            } else {
                Color32::WHITE
            };
            if let Some(handle) = tex {
                let fit = aspect_fit_rect(img_rect.shrink(3.0), handle.resolution_vec2());
                painter.image(handle.id(), fit, UV_FULL, tint);
            } else {
                painter.text(
                    img_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("Loading..."),
                    FontId::proportional(11.0),
                    theme::TEXT_MUTED,
                );
            }

            if entry.color_label != ColorLabel::None {
                let [r, g, b] = entry.color_label.rgb();
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(img_rect.left() + 3.0, img_rect.top() + 2.0),
                        Pos2::new(img_rect.right() - 3.0, img_rect.top() + 5.0),
                    ),
                    CornerRadius::same(1),
                    Color32::from_rgb(r, g, b),
                );
            }

            match entry.flag {
                PickFlag::Picked => {
                    draw_corner_badge(
                        painter,
                        Pos2::new(img_rect.left() + 6.0, img_rect.top() + 6.0),
                        "P",
                        COLOR_PICKED,
                    );
                }
                PickFlag::Rejected => {
                    draw_corner_badge(
                        painter,
                        Pos2::new(img_rect.left() + 6.0, img_rect.top() + 6.0),
                        "X",
                        COLOR_REJECTED,
                    );
                }
                PickFlag::Unflagged => {}
            }

            if img_resp.double_clicked() {
                action.open_in_develop = Some(entry.path.clone());
            } else if img_resp.clicked() {
                action.select_photo = Some(entry.path.clone());
            }

            ui.add_space(4.0);

            // Bottom quick-cull strip: Pick P / Reject X / 1-5 Stars
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let picked = entry.flag == PickFlag::Picked;
                let rejected = entry.flag == PickFlag::Rejected;

                if ui
                    .selectable_label(
                        picked,
                        RichText::new("P").strong().size(11.0).color(if picked {
                            COLOR_PICKED
                        } else {
                            theme::TEXT_MUTED
                        }),
                    )
                    .on_hover_text(tr("Pick (P)"))
                    .clicked()
                {
                    let next = if picked {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Picked
                    };
                    action.quick_flag = Some((entry.path.clone(), next));
                }

                if ui
                    .selectable_label(
                        rejected,
                        RichText::new("X").strong().size(11.0).color(if rejected {
                            COLOR_REJECTED
                        } else {
                            theme::TEXT_MUTED
                        }),
                    )
                    .on_hover_text(tr("Reject (X)"))
                    .clicked()
                {
                    let next = if rejected {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Rejected
                    };
                    action.quick_flag = Some((entry.path.clone(), next));
                }

                ui.separator();

                for star in 1u8..=5 {
                    let active = entry.rating >= star;
                    if rating_button(ui, active).clicked() {
                        let next = if entry.rating == star { 0 } else { star };
                        action.quick_rate = Some((entry.path.clone(), next));
                    }
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_action_merge_covers_all_dam_fields() {
        let p1 = PathBuf::from("a.arw");
        let p2 = PathBuf::from("b.arw");

        let mut base = LibraryAction::default();
        let other = LibraryAction {
            open_quick_start: true,
            open_folder_dialog: true,
            navigate_folder: Some(PathBuf::from("dir")),
            select_photo: Some(p1.clone()),
            open_in_develop: Some(p1.clone()),
            set_compare_secondary: Some(p2.clone()),
            filter_changed: true,
            quick_rate: Some((p1.clone(), 4)),
            quick_flag: Some((p1.clone(), PickFlag::Picked)),
            trash_photo: Some(p2.clone()),
            batch_export_filtered: true,
            open_import_dialog: true,
            set_scope: Some(CatalogScope::AllPhotos),
            toggle_include_subfolders: Some(true),
            create_album: Some("Best Of".to_owned()),
            rename_album: Some((1, "Favorites".to_owned())),
            delete_album: Some(2),
            add_to_album: Some((3, vec![p1.clone()])),
            remove_from_album: Some((3, vec![p2.clone()])),
            open_new_smart_collection: true,
            open_edit_smart_collection: Some(4),
            delete_smart_collection: Some(5),
            click_photo: Some((p1.clone(), true, false)),
            select_all_visible: true,
            clear_multi_selection: true,
            bulk_rate: Some(5),
            bulk_flag: Some(PickFlag::Rejected),
            bulk_color_label: Some(ColorLabel::Purple),
            bulk_trash: true,
            batch_export_selected: true,
            open_batch_rename: true,
            open_copy_settings: true,
            open_paste_settings: true,
            open_sync_selected: true,
            open_survey_mode: true,
            remove_from_survey: Some(p2.clone()),
            stack_selected: true,
            unstack_paths: Some(vec![p1.clone(), p2.clone()]),
            promote_stack_top: Some(p2.clone()),
            toggle_stack_expand: Some(9),
            update_metadata: Some((
                p1.clone(),
                Some("Sunset".to_owned()),
                Some("Coastline".to_owned()),
                vec!["landscape".to_owned()],
            )),
            toggle_metadata_panel: true,
            quick_develop: Some(QuickDevelopOp::AutoTone),
            toggle_auto_advance: true,
            create_subfolder: Some("Selects".to_owned()),
            rename_subfolder: Some((PathBuf::from("day1"), "Day_01".to_owned())),
            move_photos_to_folder: Some(vec![p1.clone()]),
            sync_active_folder: true,
            open_auto_stack_dialog: true,
            build_smart_previews: Some(vec![p1.clone(), p2.clone()]),
            edit_in_external: Some(p1.clone()),
            run_ai_focus_cull: true,
            run_duplicate_finder: true,
            open_tether_setup: true,
            toggle_secondary_window: true,
            set_reference_photo: Some(p2.clone()),
            filter_keyword_path: Some("Europe > Alps".to_owned()),
            apply_keyword_slot: Some("Golden Hour".to_owned()),
            batch_ai_denoise_requested: true,
            cancel_batch_ai_denoise: true,
            toggle_quick_collection: Some(p1.clone()),
            clear_quick_collection: true,
            build_previews_requested: true,
            cancel_build_previews: true,
            apply_metadata_preset: rawr_core::builtin_metadata_presets().into_iter().next(),
            paint_photo: Some(p2.clone()),
            create_publish_service: Some("Client Proofs".to_owned()),
            delete_publish_service: Some(11),
            add_to_publish_service: Some((12, vec![p1.clone()])),
            remove_from_publish_service: Some((12, vec![p2.clone()])),
            run_publish_service: Some(12),
            open_web_gallery_dialog: true,
        };

        base.merge(other);
        assert!(base.open_quick_start);
        assert!(base.open_import_dialog);
        assert_eq!(base.set_scope, Some(CatalogScope::AllPhotos));
        assert_eq!(base.toggle_include_subfolders, Some(true));
        assert_eq!(base.create_album.as_deref(), Some("Best Of"));
        assert_eq!(base.rename_album, Some((1, "Favorites".to_owned())));
        assert_eq!(base.delete_album, Some(2));
        assert_eq!(base.add_to_album, Some((3, vec![p1.clone()])));
        assert_eq!(base.remove_from_album, Some((3, vec![p2.clone()])));
        assert!(base.open_new_smart_collection);
        assert_eq!(base.open_edit_smart_collection, Some(4));
        assert_eq!(base.delete_smart_collection, Some(5));
        assert_eq!(base.click_photo, Some((p1.clone(), true, false)));
        assert!(base.select_all_visible);
        assert!(base.clear_multi_selection);
        assert_eq!(base.bulk_rate, Some(5));
        assert_eq!(base.bulk_flag, Some(PickFlag::Rejected));
        assert_eq!(base.bulk_color_label, Some(ColorLabel::Purple));
        assert!(base.bulk_trash);
        assert!(base.batch_export_selected);
        assert!(base.open_batch_rename);
        assert!(base.open_copy_settings);
        assert!(base.open_paste_settings);
        assert!(base.open_sync_selected);
        assert!(base.open_survey_mode);
        assert_eq!(base.remove_from_survey, Some(p2.clone()));
        assert!(base.stack_selected);
        assert_eq!(base.unstack_paths, Some(vec![p1.clone(), p2.clone()]));
        assert_eq!(base.promote_stack_top, Some(p2.clone()));
        assert_eq!(base.toggle_stack_expand, Some(9));
        assert_eq!(
            base.update_metadata,
            Some((
                p1.clone(),
                Some("Sunset".to_owned()),
                Some("Coastline".to_owned()),
                vec!["landscape".to_owned()],
            ))
        );
        assert!(base.toggle_metadata_panel);
        assert!(matches!(base.quick_develop, Some(QuickDevelopOp::AutoTone)));
        assert!(base.toggle_auto_advance);
        assert_eq!(base.create_subfolder.as_deref(), Some("Selects"));
        assert_eq!(
            base.rename_subfolder,
            Some((PathBuf::from("day1"), "Day_01".to_owned()))
        );
        assert_eq!(base.move_photos_to_folder, Some(vec![p1.clone()]));
        assert!(base.sync_active_folder);
        assert!(base.open_auto_stack_dialog);
        assert_eq!(
            base.build_smart_previews,
            Some(vec![p1.clone(), p2.clone()])
        );
        assert_eq!(base.edit_in_external, Some(p1.clone()));
        assert!(base.run_ai_focus_cull);
        assert!(base.run_duplicate_finder);
        assert!(base.open_tether_setup);
        assert!(base.toggle_secondary_window);
        assert_eq!(base.set_reference_photo, Some(p2.clone()));
        assert_eq!(base.filter_keyword_path.as_deref(), Some("Europe > Alps"));
        assert_eq!(base.apply_keyword_slot.as_deref(), Some("Golden Hour"));
        assert!(base.batch_ai_denoise_requested);
        assert!(base.cancel_batch_ai_denoise);
        assert_eq!(base.toggle_quick_collection, Some(p1.clone()));
        assert!(base.clear_quick_collection);
        assert!(base.build_previews_requested);
        assert!(base.cancel_build_previews);
        assert!(base.apply_metadata_preset.is_some());
        assert_eq!(base.paint_photo, Some(p2.clone()));
        assert_eq!(
            base.create_publish_service.as_deref(),
            Some("Client Proofs")
        );
        assert_eq!(base.delete_publish_service, Some(11));
        assert_eq!(base.add_to_publish_service, Some((12, vec![p1])));
        assert_eq!(base.remove_from_publish_service, Some((12, vec![p2])));
        assert_eq!(base.run_publish_service, Some(12));
        assert!(base.open_web_gallery_dialog);
    }

    fn filmstrip_test_entries() -> Vec<CatalogEntry> {
        let folder = PathBuf::from("/shoot");
        (0..3)
            .map(|i| CatalogEntry {
                path: folder.join(format!("DSC_{i:04}.ARW")),
                folder: folder.clone(),
                file_name: format!("DSC_{i:04}.ARW"),
                file_size: 28_000_000,
                mtime_unix: 1_700_000_000 + i as i64,
                rating: i as u8,
                flag: PickFlag::Unflagged,
                color_label: ColorLabel::None,
                is_edited: false,
                camera_model: Some("Sony A7 IV".to_owned()),
                lens: None,
                iso: Some(200),
                aperture: Some(2.8),
                focal_mm: Some(50.0),
                shutter: Some("1/250s".to_owned()),
                capture_date: Some("2026-06-01".to_owned()),
                keywords: Vec::new(),
                title: None,
                caption: None,
                creator: None,
                copyright: None,
                in_quick_collection: false,
                stack_id: None,
                stack_rank: 0,
                stack_count: 1,
                gps_lat: None,
                gps_lon: None,
                capture_timestamp_unix: None,
                is_video: false,
                has_smart_preview: false,
            })
            .collect()
    }

    #[test]
    fn filmstrip_header_fits_and_controls_work_at_both_widths() {
        let mut entries = filmstrip_test_entries();
        entries[0].is_edited = true;
        entries[0].in_quick_collection = true;
        entries[1].file_name = "long_filename_".repeat(40);
        entries[2].color_label = ColorLabel::Red;
        let selected = HashSet::from([entries[0].path.clone(), entries[1].path.clone()]);
        let cache_dir = std::env::temp_dir().join(format!("rawr_strip_{}", std::process::id()));
        let cache = ThumbnailCache::new(&cache_dir);
        for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
            let ctx = egui::Context::default();
            theme::apply_darkroom_theme(&ctx);
            let mut thumbs = ThumbnailTextureStore::new();
            let mut filter = CatalogFilter::default();
            let mut frame = |filter: &mut CatalogFilter, click: Option<Pos2>| {
                let mut input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                    ..Default::default()
                };
                if let Some(pos) = click {
                    input.events.push(egui::Event::PointerMoved(pos));
                    for pressed in [true, false] {
                        input.events.push(egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        });
                    }
                }
                let mut action = LibraryAction::default();
                let mut output = ctx.run_ui(input, |ui| {
                    action = render_filmstrip_bar_with_filter(
                        ui,
                        &entries,
                        Some(entries[1].path.as_path()),
                        &mut thumbs,
                        &cache,
                        &"long_folder_".repeat(40),
                        false,
                        filter,
                        &selected,
                    );
                });
                output.textures_delta.clear();
                (output.shapes, action)
            };
            let (shapes, _) = frame(&mut filter, None);
            let mut labels: Vec<(&str, Rect)> = Vec::new();
            let mut mats = Vec::new();
            let mut colors = Vec::new();
            for shape in &shapes {
                match &shape.shape {
                    egui::Shape::Text(t) if t.pos.y < size.y - 96.0 => {
                        let rect = t.galley.rect.translate(t.pos.to_vec2());
                        let label = t.galley.text();
                        assert!(
                            shape.clip_rect.expand(1.0).contains_rect(rect),
                            "{label} at {rect:?} outside {:?}",
                            shape.clip_rect
                        );
                        for (other, bounds) in &labels {
                            assert!(
                                !rect.shrink(1.0).intersects(bounds.shrink(1.0)),
                                "{label} overlaps {other} at {size:?}"
                            );
                        }
                        labels.push((label, rect));
                    }
                    egui::Shape::Rect(r) if r.rect.size() == Vec2::new(104.0, 84.0) => {
                        mats.push(r.fill)
                    }
                    egui::Shape::Rect(r) if r.rect.size() == Vec2::splat(8.0) => {
                        colors.push(r.rect.center())
                    }
                    _ => {}
                }
            }
            assert_eq!(mats.len(), 3);
            assert_eq!(mats[0], Color32::from_gray(138));
            assert_eq!(mats[1], theme::SLIDE_MAT_ACTIVE);
            assert_ne!(mats[2], theme::SLIDE_MAT_IDLE);
            assert_eq!(colors.len(), 5);
            assert!(
                labels
                    .iter()
                    .any(|(s, _)| s.contains("2 of 3 photos / 2 selected"))
            );
            let center = |s: &str| labels.iter().find(|(t, _)| *t == s).unwrap().1.center();
            assert!(
                frame(&mut filter, Some(center("2")))
                    .1
                    .toggle_secondary_window
            );
            assert!(
                frame(&mut filter, Some(center("Auto-Advance")))
                    .1
                    .toggle_auto_advance
            );
            assert_eq!(
                frame(&mut filter, Some(center(">")))
                    .1
                    .select_photo
                    .as_ref(),
                Some(&entries[2].path)
            );
            let flag = center("Filter :") + Vec2::new(30.0, 0.0);
            assert!(frame(&mut filter, Some(flag)).1.filter_changed);
            assert_eq!(filter.flag, Some(PickFlag::Picked));
            assert!(frame(&mut filter, Some(flag)).1.filter_changed);
            assert_eq!(filter.flag, None);
            let star = center(">=") + Vec2::new(45.0, 0.0);
            assert!(frame(&mut filter, Some(star)).1.filter_changed);
            assert_eq!(filter.min_rating, 3);
            assert!(frame(&mut filter, Some(star)).1.filter_changed);
            assert_eq!(filter.min_rating, 0);
            assert!(frame(&mut filter, Some(colors[4])).1.filter_changed);
            assert_eq!(filter.color_label, Some(ColorLabel::Red));
        }
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn small_grid_mount_keeps_long_title_and_badges_separate() {
        let mut entries = filmstrip_test_entries();
        let entry = &mut entries[0];
        entry.file_name = "long_camera_filename_".repeat(30);
        entry.flag = PickFlag::Picked;
        entry.stack_count = 123;
        entry.has_smart_preview = true;
        entry.is_video = true;
        entry.gps_lat = Some(50.0);
        entry.in_quick_collection = true;
        entry.is_edited = true;
        entry.color_label = ColorLabel::Blue;
        let mut view = LibraryViewState::default();
        view.active_publish_statuses
            .insert(entry.path.clone(), PublishItemStatus::ModifiedToRepublish);
        let selected = HashSet::from([entries[0].path.clone(), entries[1].path.clone()]);
        let cache_dir = std::env::temp_dir().join(format!("rawr_grid_{}", std::process::id()));
        let cache = ThumbnailCache::new(&cache_dir);
        let mut thumbs = ThumbnailTextureStore::new();
        for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
            let ctx = egui::Context::default();
            theme::apply_darkroom_theme(&ctx);
            let mut width = 140.0;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                    ..Default::default()
                },
                |ui| {
                    render_dam_grid(
                        ui,
                        &entries,
                        Some(&entries[0].path),
                        &selected,
                        &CatalogScope::AllPhotos,
                        &[],
                        &mut view,
                        &mut width,
                        &mut thumbs,
                        &cache,
                        false,
                    );
                },
            );
            output.textures_delta.clear();
            let card = output
                .shapes
                .iter()
                .find_map(|shape| match &shape.shape {
                    egui::Shape::Rect(r)
                        if r.fill == Color32::from_gray(184) && r.rect.width() >= width =>
                    {
                        Some(r.rect)
                    }
                    _ => None,
                })
                .expect("active grid mount");
            let mut labels = HashMap::new();
            for shape in &output.shapes {
                if let egui::Shape::Text(t) = &shape.shape {
                    let rect = t.galley.rect.translate(t.pos.to_vec2());
                    if card.contains(rect.center()) {
                        assert!(
                            card.contains_rect(rect),
                            "label {} exceeds card",
                            t.galley.text()
                        );
                        for (name, other) in &labels {
                            assert!(
                                !rect.shrink(1.0).intersects(*other),
                                "{} overlaps {name}",
                                t.galley.text()
                            );
                        }
                        labels.insert(t.galley.text(), rect);
                    }
                }
            }
            for label in [
                "1",
                &entries[0].file_name,
                "P",
                "x123",
                "MOD",
                "SP",
                "GPS",
                "VID",
            ] {
                assert!(labels.contains_key(label), "missing {label} at {size:?}");
            }
        }
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn quick_develop_and_filmstrip_bar_render_cleanly_headless() {
        let ctx = egui::Context::default();
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_lv_qd_test_cache_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();
        let mut meta_state = MetadataPanelState::default();
        let mut view_state = LibraryViewState::default();
        let presets = rawr_core::builtin_presets();

        let entries = filmstrip_test_entries();
        let albums = vec![Album {
            id: 1,
            name: "Selects".to_owned(),
            photo_count: 1,
        }];

        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
            ..Default::default()
        };

        // Render Quick Develop right panel (multi-selected) + Filmstrip bar with Auto-Advance ON
        ctx.run_ui(raw_input, |ui| {
            let right_act = render_library_right_panel(
                ui,
                &mut meta_state,
                &mut view_state,
                Some(&entries[1]),
                &albums,
                &[1],
                &presets,
                3,
            );
            assert!(right_act.quick_develop.is_none());

            let strip_act = render_filmstrip_bar(
                ui,
                &entries,
                Some(entries[1].path.as_path()),
                &mut thumbs,
                &cache,
                "Folder: shoot",
                true,
            );
            assert!(!strip_act.toggle_auto_advance);
        })
        .textures_delta
        .clear();

        // Verify QuickDevelopOp variants merge properly
        let mut a = LibraryAction::default();
        a.merge(LibraryAction {
            quick_develop: Some(QuickDevelopOp::ExposureDelta(1.0 / 3.0)),
            ..Default::default()
        });
        assert!(
            matches!(a.quick_develop, Some(QuickDevelopOp::ExposureDelta(d)) if (d - 1.0 / 3.0).abs() < 1e-6)
        );
        a.merge(LibraryAction {
            quick_develop: Some(QuickDevelopOp::ApplyPreset(presets[0].clone())),
            toggle_auto_advance: true,
            ..Default::default()
        });
        assert!(matches!(
            a.quick_develop,
            Some(QuickDevelopOp::ApplyPreset(_))
        ));
        assert!(a.toggle_auto_advance);

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn survey_grid_dims_match_spec() {
        assert_eq!(survey_grid_dims(1), (1, 1));
        assert_eq!(survey_grid_dims(2), (2, 1));
        assert_eq!(survey_grid_dims(3), (2, 2));
        assert_eq!(survey_grid_dims(4), (2, 2));
        assert_eq!(survey_grid_dims(5), (3, 2));
        assert_eq!(survey_grid_dims(6), (3, 2));
        assert_eq!(survey_grid_dims(7), (3, 3));
        assert_eq!(survey_grid_dims(8), (3, 3));
        assert_eq!(survey_grid_dims(9), (3, 3));
    }

    #[test]
    fn append_keywords_deduplicates_case_insensitively() {
        let mut kws = vec!["Portrait".to_owned()];
        assert!(append_keywords(&mut kws, "portrait, studio, , Street "));
        assert_eq!(kws, vec!["Portrait", "studio", "Street"]);
        assert!(!append_keywords(&mut kws, "STUDIO, portrait"));
    }

    #[test]
    fn dam_panels_and_survey_render_cleanly_headless() {
        let ctx = egui::Context::default();
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_lv_test_cache_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();
        let mut sidebar_state = LibrarySidebarState {
            creating_album: true,
            new_album_name: "Selects".to_owned(),
            ..Default::default()
        };
        let mut meta_state = MetadataPanelState::default();
        let mut view_state = LibraryViewState::default();
        let mut filter = CatalogFilter::default();
        let mut thumb_size = 200.0;

        let folder = PathBuf::from("/shoot");
        let entries: Vec<CatalogEntry> = (0..4)
            .map(|i| CatalogEntry {
                path: folder.join(format!("IMG_{i:04}.ARW")),
                folder: folder.clone(),
                file_name: format!("IMG_{i:04}.ARW"),
                file_size: 24_000_000,
                mtime_unix: 1_700_000_000 + i as i64,
                rating: (i % 5) as u8,
                flag: if i == 0 {
                    PickFlag::Picked
                } else if i == 3 {
                    PickFlag::Rejected
                } else {
                    PickFlag::Unflagged
                },
                color_label: if i == 1 {
                    ColorLabel::Blue
                } else {
                    ColorLabel::None
                },
                is_edited: i % 2 == 0,
                camera_model: Some("Sony A7 IV".to_owned()),
                lens: Some("FE 35mm F1.4 GM".to_owned()),
                iso: Some(400),
                aperture: Some(2.0),
                focal_mm: Some(35.0),
                shutter: Some("1/500s".to_owned()),
                capture_date: Some("2026-05-01".to_owned()),
                keywords: vec!["street".to_owned(), "golden hour".to_owned()],
                title: Some("Evening Light".to_owned()),
                caption: Some("Handheld test shot".to_owned()),
                creator: None,
                copyright: None,
                in_quick_collection: false,
                stack_id: if i < 2 { Some(10) } else { None },
                stack_rank: if i < 2 { i } else { 0 },
                stack_count: if i < 2 { 2 } else { 1 },
                gps_lat: if i == 0 { Some(46.0207) } else { None },
                gps_lon: if i == 0 { Some(7.7491) } else { None },
                capture_timestamp_unix: Some(1_700_000_000 + i as i64),
                is_video: i == 2,
                has_smart_preview: i % 2 == 0,
            })
            .collect();

        let albums = vec![Album {
            id: 1,
            name: "Portfolio".to_owned(),
            photo_count: 2,
        }];
        let smart_collections = vec![SmartCollection {
            id: 1,
            name: "5 Stars".to_owned(),
            rule: rawr_catalog::SmartCollectionRule {
                min_rating: 5,
                ..Default::default()
            },
            photo_count: 1,
        }];
        let facets = ExifFacets {
            cameras: vec!["Sony A7 IV".to_owned()],
            lenses: vec!["FE 35mm F1.4 GM".to_owned()],
            keywords: vec!["golden hour".to_owned(), "street".to_owned()],
            dates: vec!["2026-05-01".to_owned()],
        };
        let mut selected = HashSet::new();
        selected.insert(entries[0].path.clone());
        selected.insert(entries[1].path.clone());
        let scope = CatalogScope::Folder(folder.clone());
        let subfolders = vec![folder.join("day1"), folder.join("day2")];

        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
            ..Default::default()
        };

        // Frame 1: Full DAM Library layout (sidebar + filter bar + metadata panel + multi-select grid)
        ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_studio_sidebar(
                ui,
                &mut sidebar_state,
                &mut view_state,
                &scope,
                Some(folder.as_path()),
                &subfolders,
                false,
                4,
                &albums,
                &smart_collections,
                &[],
                &[],
                entries.len(),
                1,
                1,
                selected.len(),
            );
            let _ = render_dam_filter_bar(
                ui,
                &mut filter,
                &facets,
                &mut view_state,
                entries.len(),
                selected.len(),
                true,
            );
            let _ = render_library_right_panel(
                ui,
                &mut meta_state,
                &mut view_state,
                Some(&entries[0]),
                &albums,
                &[1],
                &[],
                selected.len(),
            );
            let _ = render_dam_grid(
                ui,
                &entries,
                Some(entries[0].path.as_path()),
                &selected,
                &scope,
                &albums,
                &mut view_state,
                &mut thumb_size,
                &mut thumbs,
                &cache,
                true,
            );
        })
        .textures_delta
        .clear();

        // Frame 2: Survey Mode with 4 candidates
        ctx.run_ui(raw_input, |ui| {
            let _ = render_survey_view(
                ui,
                &entries,
                Some(entries[0].path.as_path()),
                &mut thumbs,
                &cache,
            );
        })
        .textures_delta
        .clear();

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn studio_sidebar_people_keywords_tools_render_cleanly_headless() {
        let ctx = egui::Context::default();
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_lv_studio_test_cache_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();
        let folder = PathBuf::from("/studio_shoot");
        let subfolders = vec![folder.join("ceremony"), folder.join("portraits")];

        let mut sidebar_state = LibrarySidebarState {
            adding_subfolder: true,
            new_subfolder_name: "reception".to_owned(),
            renaming_subfolder: Some((subfolders[1].clone(), "portraits_v2".to_owned())),
            batch_denoise_status: Some("Denoising 2/4 - A001.ARW...".to_owned()),
            ..Default::default()
        };
        let mut meta_state = MetadataPanelState {
            active_keyword_set_idx: 1,
            batch_denoise_status: Some("Denoising 2/4 - A001.ARW...".to_owned()),
            ..Default::default()
        };
        let mut view_state = LibraryViewState::default();
        let mut thumb_size = 200.0;

        let entries = vec![
            CatalogEntry {
                path: folder.join("A001.ARW"),
                folder: folder.clone(),
                file_name: "A001.ARW".to_owned(),
                file_size: 32_000_000,
                mtime_unix: 1_750_000_000,
                rating: 5,
                flag: PickFlag::Picked,
                color_label: ColorLabel::Green,
                is_edited: true,
                camera_model: Some("Sony A7RV".to_owned()),
                lens: Some("FE 85mm F1.4 GM".to_owned()),
                iso: Some(200),
                aperture: Some(1.4),
                focal_mm: Some(85.0),
                shutter: Some("1/1000".to_owned()),
                capture_date: Some("2026-08-15".to_owned()),
                keywords: vec![
                    "Europe > Alps > Matterhorn".to_owned(),
                    "Portrait".to_owned(),
                ],
                title: Some("Alpine Portrait".to_owned()),
                caption: None,
                creator: None,
                copyright: None,
                in_quick_collection: false,
                stack_id: None,
                stack_rank: 0,
                stack_count: 1,
                gps_lat: Some(45.9763),
                gps_lon: Some(7.6586),
                capture_timestamp_unix: Some(1_750_000_000),
                is_video: false,
                has_smart_preview: true,
            },
            CatalogEntry {
                path: folder.join("CLIP_001.MP4"),
                folder: folder.clone(),
                file_name: "CLIP_001.MP4".to_owned(),
                file_size: 95_000_000,
                mtime_unix: 1_750_000_010,
                rating: 3,
                flag: PickFlag::Unflagged,
                color_label: ColorLabel::None,
                is_edited: false,
                camera_model: None,
                lens: None,
                iso: None,
                aperture: None,
                focal_mm: None,
                shutter: None,
                capture_date: Some("2026-08-15".to_owned()),
                keywords: vec!["Europe > Alps".to_owned()],
                title: None,
                caption: None,
                creator: None,
                copyright: None,
                in_quick_collection: false,
                stack_id: None,
                stack_rank: 0,
                stack_count: 1,
                gps_lat: None,
                gps_lon: None,
                capture_timestamp_unix: Some(1_750_000_010),
                is_video: true,
                has_smart_preview: false,
            },
        ];

        let people = vec![
            PersonRecord {
                id: 1,
                name: "Elena".to_owned(),
                photo_count: 12,
            },
            PersonRecord {
                id: 2,
                name: "Marcus".to_owned(),
                photo_count: 7,
            },
        ];
        let keyword_tree = rawr_catalog::build_keyword_tree(&entries);
        let albums = vec![Album {
            id: 1,
            name: "Deliverables".to_owned(),
            photo_count: 2,
        }];
        let scope = CatalogScope::Person(1);
        let selected: HashSet<PathBuf> = [entries[0].path.clone()].into_iter().collect();

        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
            ..Default::default()
        };

        let mut output = ctx.run_ui(raw_input, |ui| {
            let side_act = render_studio_sidebar(
                ui,
                &mut sidebar_state,
                &mut view_state,
                &scope,
                Some(folder.as_path()),
                &subfolders,
                false,
                2,
                &albums,
                &[],
                &people,
                &keyword_tree,
                entries.len(),
                1,
                0,
                selected.len(),
            );
            assert!(!side_act.open_auto_stack_dialog);
            assert!(side_act.filter_keyword_path.is_none());

            let right_act = render_library_right_panel(
                ui,
                &mut meta_state,
                &mut view_state,
                Some(&entries[0]),
                &albums,
                &[1],
                &[],
                selected.len(),
            );
            assert!(right_act.apply_keyword_slot.is_none());

            let grid_act = render_dam_grid(
                ui,
                &entries,
                Some(entries[0].path.as_path()),
                &selected,
                &scope,
                &albums,
                &mut view_state,
                &mut thumb_size,
                &mut thumbs,
                &cache,
                true,
            );
            assert!(grid_act.set_reference_photo.is_none());
        });
        assert!(!output.shapes.is_empty());
        output.textures_delta.clear();

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn pro_workflow_controls_render_cleanly_headless() {
        let defaults = LibraryViewState::default();
        assert_eq!(defaults.painter_mode, PainterMode::Off);
        assert_eq!(defaults.painter_rating, 5);
        assert_eq!(defaults.painter_flag, PickFlag::Picked);
        assert_eq!(defaults.painter_label, ColorLabel::Green);
        assert!(!defaults.metadata_presets.is_empty());
        for mode in PainterMode::ALL {
            assert!(mode.label().is_ascii());
            assert!(!mode.label().is_empty());
        }

        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_lv_pro_test_cache_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();
        let mut sidebar_state = LibrarySidebarState::default();
        let mut meta_state = MetadataPanelState::default();
        let mut filter = CatalogFilter::default();
        let mut thumb_size = 180.0;

        let folder = PathBuf::from("/pro_shoot");
        let entries = vec![
            CatalogEntry {
                path: folder.join("PRO_0001.ARW"),
                folder: folder.clone(),
                file_name: "PRO_0001.ARW".to_owned(),
                file_size: 42_000_000,
                mtime_unix: 1_760_000_000,
                rating: 4,
                flag: PickFlag::Picked,
                color_label: ColorLabel::Green,
                is_edited: true,
                camera_model: Some("Sony A1".to_owned()),
                lens: Some("FE 50mm F1.2 GM".to_owned()),
                iso: Some(100),
                aperture: Some(1.4),
                focal_mm: Some(50.0),
                shutter: Some("1/1000s".to_owned()),
                capture_date: Some("2026-09-01".to_owned()),
                keywords: vec!["editorial".to_owned()],
                title: Some("Lead Frame".to_owned()),
                caption: Some("Quick Collection candidate".to_owned()),
                creator: Some("Jane Doe".to_owned()),
                copyright: Some("All Rights Reserved 2026".to_owned()),
                in_quick_collection: true,
                stack_id: None,
                stack_rank: 0,
                stack_count: 1,
                gps_lat: None,
                gps_lon: None,
                capture_timestamp_unix: Some(1_760_000_000),
                is_video: false,
                has_smart_preview: true,
            },
            CatalogEntry {
                path: folder.join("PRO_0002.ARW"),
                folder: folder.clone(),
                file_name: "PRO_0002.ARW".to_owned(),
                file_size: 40_000_000,
                mtime_unix: 1_760_000_010,
                rating: 3,
                flag: PickFlag::Unflagged,
                color_label: ColorLabel::None,
                is_edited: false,
                camera_model: Some("Sony A1".to_owned()),
                lens: None,
                iso: Some(200),
                aperture: Some(2.0),
                focal_mm: Some(50.0),
                shutter: Some("1/500s".to_owned()),
                capture_date: Some("2026-09-01".to_owned()),
                keywords: Vec::new(),
                title: None,
                caption: None,
                creator: None,
                copyright: None,
                in_quick_collection: false,
                stack_id: None,
                stack_rank: 0,
                stack_count: 1,
                gps_lat: None,
                gps_lon: None,
                capture_timestamp_unix: Some(1_760_000_010),
                is_video: false,
                has_smart_preview: false,
            },
        ];

        let facets = ExifFacets::default();
        let selected: HashSet<PathBuf> = [entries[0].path.clone()].into_iter().collect();
        let scope = CatalogScope::QuickCollection;

        let mut view_state = LibraryViewState {
            quick_collection_count: 1,
            filter_locked: true,
            preview_build_status: Some((3, 12)),
            painter_mode: PainterMode::Rating,
            painter_keyword: "selects".to_owned(),
            available_preset_names: vec!["Warm Film".to_owned(), "Crisp B&W".to_owned()],
            ..Default::default()
        };

        for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
            for mode in PainterMode::ALL {
                view_state.painter_mode = mode;
                view_state.preview_build_status = if mode == PainterMode::Off {
                    None
                } else {
                    Some((3, 12))
                };
                let raw_input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(raw_input, |ui| {
                    let side_act = render_studio_sidebar(
                        ui,
                        &mut sidebar_state,
                        &mut view_state,
                        &scope,
                        Some(folder.as_path()),
                        &[],
                        false,
                        2,
                        &[],
                        &[],
                        &[],
                        &[],
                        entries.len(),
                        1,
                        0,
                        selected.len(),
                    );
                    assert!(!side_act.clear_quick_collection);

                    let bar_act = render_dam_filter_bar(
                        ui,
                        &mut filter,
                        &facets,
                        &mut view_state,
                        entries.len(),
                        selected.len(),
                        true,
                    );
                    assert!(!bar_act.build_previews_requested);
                    assert!(!bar_act.cancel_build_previews);

                    let right_act = render_library_right_panel(
                        ui,
                        &mut meta_state,
                        &mut view_state,
                        Some(&entries[0]),
                        &[],
                        &[],
                        &[],
                        selected.len(),
                    );
                    assert!(right_act.apply_metadata_preset.is_none());

                    let grid_act = render_dam_grid(
                        ui,
                        &entries,
                        Some(entries[0].path.as_path()),
                        &selected,
                        &scope,
                        &[],
                        &mut view_state,
                        &mut thumb_size,
                        &mut thumbs,
                        &cache,
                        false,
                    );
                    assert!(grid_act.paint_photo.is_none());
                });
                assert!(!output.shapes.is_empty());
                output.textures_delta.clear();
            }
        }

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn publish_services_and_web_gallery_render_cleanly_headless() {
        fn collect_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
            for clipped in shapes {
                match &clipped.shape {
                    egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                    egui::Shape::Vec(v) => {
                        for s in v {
                            if let egui::Shape::Text(t) = s {
                                out.push(t.galley.text().to_owned());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_lv_pub_test_cache_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();
        let mut sidebar_state = LibrarySidebarState::default();
        let mut filter = CatalogFilter::default();
        let mut thumb_size = 180.0;

        let folder = PathBuf::from("/publish_shoot");
        let entries: Vec<CatalogEntry> = (0..3)
            .map(|i| CatalogEntry {
                path: folder.join(format!("PUB_{i:04}.ARW")),
                folder: folder.clone(),
                file_name: format!("PUB_{i:04}.ARW"),
                file_size: 28_000_000,
                mtime_unix: 1_770_000_000 + i as i64,
                rating: 4,
                flag: PickFlag::Picked,
                color_label: ColorLabel::None,
                is_edited: i == 1,
                camera_model: Some("Sony A7RV".to_owned()),
                lens: None,
                iso: Some(100),
                aperture: Some(2.0),
                focal_mm: Some(50.0),
                shutter: Some("1/500s".to_owned()),
                capture_date: Some("2026-10-01".to_owned()),
                keywords: Vec::new(),
                title: None,
                caption: None,
                creator: None,
                copyright: None,
                in_quick_collection: false,
                stack_id: None,
                stack_rank: 0,
                stack_count: 1,
                gps_lat: None,
                gps_lon: None,
                capture_timestamp_unix: None,
                is_video: false,
                has_smart_preview: true,
            })
            .collect();

        let mut statuses = HashMap::new();
        statuses.insert(entries[0].path.clone(), PublishItemStatus::NewToPublish);
        statuses.insert(
            entries[1].path.clone(),
            PublishItemStatus::ModifiedToRepublish,
        );
        statuses.insert(entries[2].path.clone(), PublishItemStatus::UpToDate);

        let mut view_state = LibraryViewState {
            publish_services: vec![PublishServiceRecord {
                id: 7,
                name: "Client Delivery".to_owned(),
                target_dir: PathBuf::from("/exports/client_delivery"),
                export_settings_json: "{}".to_owned(),
                total_count: 3,
                pending_count: 2,
            }],
            active_publish_service_id: Some(7),
            active_publish_pending_count: 2,
            active_publish_statuses: statuses,
            publish_running: None,
            new_publish_name: "Web Proofs".to_owned(),
            show_new_publish_form: true,
            ..Default::default()
        };

        let facets = ExifFacets::default();
        let selected: HashSet<PathBuf> = [entries[0].path.clone()].into_iter().collect();
        let scope = CatalogScope::PublishService(7);

        for (size, check_sidebar_below_fold) in [
            (Vec2::new(1024.0, 700.0), false),
            (Vec2::new(1440.0, 1100.0), true),
        ] {
            let raw_input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            let mut output = ctx.run_ui(raw_input, |ui| {
                let side_act = render_studio_sidebar(
                    ui,
                    &mut sidebar_state,
                    &mut view_state,
                    &scope,
                    Some(folder.as_path()),
                    &[],
                    false,
                    3,
                    &[],
                    &[],
                    &[],
                    &[],
                    entries.len(),
                    3,
                    0,
                    selected.len(),
                );
                assert!(side_act.create_publish_service.is_none());

                let bar_act = render_dam_filter_bar(
                    ui,
                    &mut filter,
                    &facets,
                    &mut view_state,
                    entries.len(),
                    selected.len(),
                    false,
                );
                assert!(!bar_act.open_web_gallery_dialog);
                assert!(bar_act.run_publish_service.is_none());

                let grid_act = render_dam_grid(
                    ui,
                    &entries,
                    Some(entries[0].path.as_path()),
                    &selected,
                    &scope,
                    &[],
                    &mut view_state,
                    &mut thumb_size,
                    &mut thumbs,
                    &cache,
                    false,
                );
                assert!(grid_act.add_to_publish_service.is_none());
            });

            let mut texts = Vec::new();
            collect_texts(&output.shapes, &mut texts);
            output.textures_delta.clear();

            for expected in ["Publish (2)", "Web Gallery...", "NEW", "MOD", "PUB"] {
                assert!(
                    texts.iter().any(|t| t == expected),
                    "expected '{expected}' at {size:?}, got: {texts:?}"
                );
            }
            if check_sidebar_below_fold {
                for expected in ["PUBLISH SERVICES", "Create", "Client Delivery", "2!"] {
                    assert!(
                        texts.iter().any(|t| t == expected),
                        "expected '{expected}' at {size:?}, got: {texts:?}"
                    );
                }
            }
        }

        // Also verify Publishing progress pill state renders cleanly (run 2 frames so top panel
        // settles its wrapped height after shrinking back from 1440px to 1024px).
        view_state.publish_running = Some((1, 2));
        let mut texts = Vec::new();
        for _ in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 700.0))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(raw_input, |ui| {
                let _ = render_dam_filter_bar(
                    ui,
                    &mut filter,
                    &facets,
                    &mut view_state,
                    entries.len(),
                    selected.len(),
                    false,
                );
            });
            texts.clear();
            collect_texts(&output.shapes, &mut texts);
            output.textures_delta.clear();
        }
        assert!(
            texts.iter().any(|t| t == "Publishing 1/2"),
            "expected 'Publishing 1/2', got: {texts:?}"
        );

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn thumbnail_store_enforces_lru_cap_and_clears_failed_in_flight() {
        let ctx = egui::Context::default();
        let cap = 4usize;
        let mut store = ThumbnailTextureStore::with_capacity(cap);
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_thumb_lru_test_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);

        let paths: Vec<PathBuf> = (0..(cap + 5))
            .map(|i| PathBuf::from(format!("/virtual/photo_{i:03}.dng")))
            .collect();

        for p in &paths {
            store.in_flight.insert(p.clone());
            let thumb = ThumbnailRgba {
                path: p.clone(),
                width: 2,
                height: 2,
                rgba: vec![128u8; 16],
            };
            let cur_gen = store.generation.load(Ordering::Acquire);
            store.tx.send((cur_gen, p.clone(), Some(thumb))).unwrap();
        }
        store.poll_uploads(&ctx);

        assert!(store.cached_texture_count() <= cap);
        assert_eq!(store.cached_texture_count(), cap);
        assert_eq!(store.in_flight_count(), 0);

        // Oldest 5 entries (0..5) must have been evicted; newest 4 (5..9) must remain.
        for p in &paths[..5] {
            assert!(
                store.get(p).is_none(),
                "expected oldest thumbnail {:?} to be evicted",
                p
            );
        }
        for p in &paths[5..] {
            assert!(
                store.get(p).is_some(),
                "expected recent thumbnail {:?} to stay cached",
                p
            );
        }

        // Touch the oldest surviving entry (paths[5]) via get_or_request so paths[6] becomes LRU.
        assert!(store.get_or_request(&paths[5], &cache, &ctx).is_some());
        let extra = PathBuf::from("/virtual/photo_extra.dng");
        store.in_flight.insert(extra.clone());
        let cur_gen = store.generation.load(Ordering::Acquire);
        store
            .tx
            .send((
                cur_gen,
                extra.clone(),
                Some(ThumbnailRgba {
                    path: extra.clone(),
                    width: 2,
                    height: 2,
                    rgba: vec![200u8; 16],
                }),
            ))
            .unwrap();
        store.poll_uploads(&ctx);

        assert_eq!(store.cached_texture_count(), cap);
        assert!(store.get(&paths[5]).is_some());
        assert!(store.get(&paths[6]).is_none());
        assert!(store.get(&extra).is_some());

        // A failed thumbnail decode (None) must still remove the path from in_flight.
        let failed_path = PathBuf::from("/virtual/corrupt.raw");
        store.in_flight.insert(failed_path.clone());
        assert_eq!(store.in_flight_count(), 1);
        let cur_gen = store.generation.load(Ordering::Acquire);
        store.tx.send((cur_gen, failed_path.clone(), None)).unwrap();
        store.poll_uploads(&ctx);

        assert_eq!(store.in_flight_count(), 0);
        assert!(store.get(&failed_path).is_none());
        assert_eq!(store.cached_texture_count(), cap);

        // Generation counter drops stale results sent after clear() (folder switch).
        let stale_gen = store.generation.load(Ordering::Acquire);
        store.clear();
        let new_gen = store.generation.load(Ordering::Acquire);
        assert_eq!(new_gen, stale_gen + 1);
        let stale_path = PathBuf::from("/virtual/old_folder.dng");
        store
            .tx
            .send((
                stale_gen,
                stale_path.clone(),
                Some(ThumbnailRgba {
                    path: stale_path.clone(),
                    width: 2,
                    height: 2,
                    rgba: vec![99u8; 16],
                }),
            ))
            .unwrap();
        store.poll_uploads(&ctx);
        assert!(
            store.get(&stale_path).is_none(),
            "stale-generation thumbnail must be ignored after clear()"
        );

        // Concurrent in-flight requests are capped at MAX_IN_FLIGHT_THUMBS.
        for i in 0..(MAX_IN_FLIGHT_THUMBS + 10) {
            let p = PathBuf::from(format!("/virtual/cap_{i}.dng"));
            store.in_flight.insert(p);
            if store.in_flight.len() == MAX_IN_FLIGHT_THUMBS {
                break;
            }
        }
        let overflow = PathBuf::from("/virtual/overflow_should_defer.dng");
        assert!(store.get_or_request(&overflow, &cache, &ctx).is_none());
        assert_eq!(store.in_flight_count(), MAX_IN_FLIGHT_THUMBS);
        assert!(store.has_deferred);

        let _ = std::fs::remove_dir_all(&temp_cache);
    }
}
