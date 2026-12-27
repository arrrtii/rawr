//! Typed user interaction commands emitted by Library, Filmstrip, Compare, and Survey panels.

use super::QuickDevelopOp;
use rawr_catalog::CatalogScope;
use rawr_core::{ColorLabel, PickFlag};
use std::path::PathBuf;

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
