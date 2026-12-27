use rawr_ai::FaceModelId;
use std::path::PathBuf;

/// User interactions emitted by People, Map, Print, Book, Slideshow, Video, and Tether UI.
#[derive(Debug, Default)]
pub struct ModulesAction {
    // ── People ───────────────────────────────────────────────────────────────
    pub scan_faces: bool,
    pub confirm_face_cluster: Option<(usize, String)>,
    pub open_person_scope: Option<i64>,
    pub rename_person: Option<(i64, String)>,
    pub delete_person: Option<i64>,
    pub download_face_model: Option<FaceModelId>,
    pub delete_face_model: Option<FaceModelId>,

    // ── Map ──────────────────────────────────────────────────────────────────
    pub import_gpx: bool,
    pub select_photo: Option<PathBuf>,
    pub set_photo_gps: Option<(PathBuf, Option<f64>, Option<f64>)>,
    pub request_osm_tiles: Vec<(u8, u32, u32)>,
    pub reverse_geocode_photo: Option<(PathBuf, f64, f64)>,

    // ── Print ────────────────────────────────────────────────────────────────
    pub export_print_pdf: bool,
    pub export_print_tiff: bool,
    pub print_via_os_dialog: bool,
    pub print_direct_to_printer: bool,
    pub pick_print_icc: bool,
    pub clear_print_icc: bool,
    pub save_print_templates: bool,

    // ── Book ─────────────────────────────────────────────────────────────────
    pub export_book_pdf: bool,

    // ── Slideshow ────────────────────────────────────────────────────────────
    pub exit_slideshow: bool,
    pub export_slideshow_mp4: bool,

    // ── Video ────────────────────────────────────────────────────────────────
    pub update_video_trim: Option<(PathBuf, Option<f32>, Option<f32>)>,
    pub open_video_external: Option<PathBuf>,
    pub seek_video_time: Option<(PathBuf, f32)>,
    pub capture_video_still: Option<(PathBuf, f32)>,
    pub export_graded_video: Option<PathBuf>,

    // ── Tether ───────────────────────────────────────────────────────────────
    pub trigger_tether_shutter: bool,
    pub stop_tether: bool,
    pub detect_tether_camera: bool,
    pub refresh_tether_settings: bool,
    pub tether_capture_usb: bool,
    pub set_tether_config: Option<(String, String)>,
    pub toggle_tether_live_view: Option<bool>,
}

impl ModulesAction {
    /// Merges another `ModulesAction` into `self` (later non-None actions win).
    pub fn merge(&mut self, other: Self) {
        self.scan_faces |= other.scan_faces;
        if other.confirm_face_cluster.is_some() {
            self.confirm_face_cluster = other.confirm_face_cluster;
        }
        if other.open_person_scope.is_some() {
            self.open_person_scope = other.open_person_scope;
        }
        if other.rename_person.is_some() {
            self.rename_person = other.rename_person;
        }
        if other.delete_person.is_some() {
            self.delete_person = other.delete_person;
        }
        if other.download_face_model.is_some() {
            self.download_face_model = other.download_face_model;
        }
        if other.delete_face_model.is_some() {
            self.delete_face_model = other.delete_face_model;
        }

        self.import_gpx |= other.import_gpx;
        if other.select_photo.is_some() {
            self.select_photo = other.select_photo;
        }
        if other.set_photo_gps.is_some() {
            self.set_photo_gps = other.set_photo_gps;
        }
        if !other.request_osm_tiles.is_empty() {
            self.request_osm_tiles.extend(other.request_osm_tiles);
        }
        if other.reverse_geocode_photo.is_some() {
            self.reverse_geocode_photo = other.reverse_geocode_photo;
        }

        self.export_print_pdf |= other.export_print_pdf;
        self.export_print_tiff |= other.export_print_tiff;
        self.print_via_os_dialog |= other.print_via_os_dialog;
        self.print_direct_to_printer |= other.print_direct_to_printer;
        self.pick_print_icc |= other.pick_print_icc;
        self.clear_print_icc |= other.clear_print_icc;
        self.save_print_templates |= other.save_print_templates;
        self.export_book_pdf |= other.export_book_pdf;
        self.exit_slideshow |= other.exit_slideshow;
        self.export_slideshow_mp4 |= other.export_slideshow_mp4;

        if other.update_video_trim.is_some() {
            self.update_video_trim = other.update_video_trim;
        }
        if other.open_video_external.is_some() {
            self.open_video_external = other.open_video_external;
        }
        if other.seek_video_time.is_some() {
            self.seek_video_time = other.seek_video_time;
        }
        if other.capture_video_still.is_some() {
            self.capture_video_still = other.capture_video_still;
        }
        if other.export_graded_video.is_some() {
            self.export_graded_video = other.export_graded_video;
        }

        self.trigger_tether_shutter |= other.trigger_tether_shutter;
        self.stop_tether |= other.stop_tether;
        self.detect_tether_camera |= other.detect_tether_camera;
        self.refresh_tether_settings |= other.refresh_tether_settings;
        self.tether_capture_usb |= other.tether_capture_usb;
        if other.set_tether_config.is_some() {
            self.set_tether_config = other.set_tether_config;
        }
        if other.toggle_tether_live_view.is_some() {
            self.toggle_tether_live_view = other.toggle_tether_live_view;
        }
    }
}
