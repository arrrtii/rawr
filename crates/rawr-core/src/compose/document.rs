use super::{
    BlendMode, COMPOSE_SCHEMA_VERSION, ComposeLayer, ComposeLayerKind, LiquifyMesh, RetouchStroke,
    SmartFilter, VectorShapeKind,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Non-destructive canvas crop, straighten angle, explicit canvas dimensions, and studio guides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CanvasCropSpec {
    /// Normalized crop rectangle `[x_min, y_min, x_max, y_max]` in `[0..1]` UV space.
    pub crop_uv: Option<[f32; 4]>,
    /// Clockwise straighten angle in degrees.
    pub straighten_deg: f32,
    /// Optional explicit canvas dimensions `[width, height]` in pixels.
    pub canvas_size_override: Option<[u32; 2]>,
    /// Horizontal guide positions in normalized `[0..1]` V coordinates.
    pub guides_h: Vec<f32>,
    /// Vertical guide positions in normalized `[0..1]` U coordinates.
    pub guides_v: Vec<f32>,
    /// Whether interactive drag/crop tools snap to active guides.
    pub snap_to_guides: bool,
}

impl Default for CanvasCropSpec {
    fn default() -> Self {
        Self {
            crop_uv: None,
            straighten_deg: 0.0,
            canvas_size_override: None,
            guides_h: Vec::new(),
            guides_v: Vec::new(),
            snap_to_guides: true,
        }
    }
}

impl CanvasCropSpec {
    /// Returns `true` when no crop, straighten rotation, size override, or guides are set.
    pub fn is_identity(&self) -> bool {
        self.crop_uv.is_none()
            && self.straighten_deg.abs() <= 1e-6
            && self.canvas_size_override.is_none()
            && self.guides_h.is_empty()
            && self.guides_v.is_empty()
    }

    /// Returns `true` when a crop rectangle, non-zero straighten angle, or explicit canvas
    /// size override requires geometric pixel resampling.
    ///
    /// Ignores visual ruler guides (`guides_h`, `guides_v`, `snap_to_guides`) so placing
    /// guides never triggers expensive full-resolution crop or mask buffer copies.
    pub fn has_geometry_transform(&self) -> bool {
        self.crop_uv.is_some()
            || self.straighten_deg.abs() > 1e-4
            || self.canvas_size_override.is_some()
    }
}

/// Complete non-destructive `.rawrcomp` layer compositor sidecar document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComposeDocument {
    pub schema_version: u32,
    pub base_photo_path: Option<PathBuf>,
    pub layers: Vec<ComposeLayer>,
    pub liquify: LiquifyMesh,
    pub retouch_strokes: Vec<RetouchStroke>,
    #[serde(default)]
    pub canvas: CanvasCropSpec,
}

impl Default for ComposeDocument {
    fn default() -> Self {
        Self {
            schema_version: COMPOSE_SCHEMA_VERSION,
            base_photo_path: None,
            layers: vec![ComposeLayer::smart_raw_base()],
            liquify: LiquifyMesh::default(),
            retouch_strokes: Vec::new(),
            canvas: CanvasCropSpec::default(),
        }
    }
}

impl ComposeDocument {
    /// Returns the sidecar path `<photo>.rawrcomp` associated with `photo_path`.
    pub fn sidecar_path_for(photo_path: &Path) -> PathBuf {
        let mut os = photo_path.as_os_str().to_os_string();
        os.push(".rawrcomp");
        PathBuf::from(os)
    }

    /// Serializes this document to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserializes a document from JSON.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Inspects any existing `.rawrcomp` file at `path` to confirm it is readable, valid JSON,
    /// and within `COMPOSE_SCHEMA_VERSION`. Returns `Ok(())` when `path` does not exist yet.
    fn inspect_existing_file(path: &Path) -> io::Result<()> {
        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err),
        };
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                format!(
                    "refusing to overwrite non-regular Compose sidecar {}",
                    path.display()
                ),
            ));
        }
        Self::load_from_path(path).map(|_| ())
    }

    /// Atomically saves this document to `path` via a sibling temporary file and rename.
    ///
    /// Revalidates any existing file at `path` immediately before replacing it so an
    /// externally corrupted or future-version `.rawrcomp` is never silently overwritten.
    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        if let Err(err) = Self::inspect_existing_file(path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing to automatically overwrite unreadable/corrupt or unsupported .rawrcomp ({err})"
                ),
            ));
        }
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        crate::catalog_types::atomic_write_bytes(path, &payload)
    }

    /// Explicit recovery save: durably backs up any existing unreadable, corrupt, or
    /// unsupported-version `.rawrcomp` via `rawr_platform::backup_corrupt_file` (failing
    /// closed if backup fails) before atomically writing this document.
    pub fn save_to_path_with_recovery(&self, path: &Path) -> io::Result<()> {
        if Self::inspect_existing_file(path).is_err() {
            rawr_platform::backup_corrupt_file(path)?;
        }
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        crate::catalog_types::atomic_write_bytes(path, &payload)
    }

    /// Loads a [`ComposeDocument`] from `path`, rejecting malformed JSON and unsupported
    /// future schema versions (`schema_version > COMPOSE_SCHEMA_VERSION`).
    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let doc: Self = serde_json::from_str(&raw)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        if doc.schema_version > COMPOSE_SCHEMA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "unsupported Compose document schema version {} (max supported: {})",
                    doc.schema_version, COMPOSE_SCHEMA_VERSION
                ),
            ));
        }
        Ok(doc)
    }

    /// Returns a cloned document with all pixel-unit dimensions scaled by `scale_factor`
    /// (for full-resolution export parity relative to preview resolution).
    pub fn scaled_for_resolution(&self, scale_factor: f32) -> Self {
        let s = if scale_factor.is_finite() && scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        };
        if (s - 1.0).abs() <= 1e-6 {
            return self.clone();
        }

        let mut out = self.clone();
        for layer in &mut out.layers {
            if let Some(mask) = &mut layer.mask {
                mask.feather_px *= s;
            }
            for filter in &mut layer.filters {
                match filter {
                    SmartFilter::GaussianBlur { radius_px }
                    | SmartFilter::MotionBlur { radius_px, .. }
                    | SmartFilter::HighPass { radius_px }
                    | SmartFilter::UnsharpMask { radius_px, .. }
                    | SmartFilter::SurfaceBlur { radius_px, .. } => {
                        *radius_px *= s;
                    }
                    SmartFilter::RadialBlur { .. } => {}
                }
            }
            layer.effects = layer.effects.scaled(s);
            match &mut layer.kind {
                ComposeLayerKind::Text(spec) => {
                    spec.font_size_px *= s;
                    spec.letter_spacing *= s;
                    spec.stroke_width_px *= s;
                    spec.shadow_offset_px[0] *= s;
                    spec.shadow_offset_px[1] *= s;
                }
                ComposeLayerKind::Shape {
                    kind,
                    stroke_width_px,
                    ..
                } => {
                    *stroke_width_px *= s;
                    if let VectorShapeKind::Line { thickness_px, .. } = kind {
                        *thickness_px *= s;
                    }
                }
                _ => {}
            }
        }
        for stroke in &mut out.retouch_strokes {
            if let Some(mask) = &mut stroke.selection_mask {
                mask.feather_px *= s;
            }
        }
        out
    }

    /// Returns `true` when the document contains any non-default layers, transforms, masks,
    /// smart filters, layer effects, blend-if ramps, canvas crops/guides, liquify warps,
    /// or retouch strokes.
    pub fn has_non_default_edits(&self) -> bool {
        if !self.liquify.is_identity()
            || !self.retouch_strokes.is_empty()
            || !self.canvas.is_identity()
        {
            return true;
        }
        if self.layers.len() != 1 {
            return true;
        }
        let base = &self.layers[0];
        base.kind != ComposeLayerKind::SmartRawBase
            || !base.visible
            || base.blend_mode != BlendMode::Normal
            || (base.opacity - 1.0).abs() > 1e-6
            || (base.fill_opacity - 1.0).abs() > 1e-6
            || base.clip_to_below
            || !base.transform.is_identity()
            || base.mask.is_some()
            || !base.filters.is_empty()
            || !base.effects.is_empty()
            || !base.blend_if.is_identity()
            || base.parent_group_id.is_some()
            || base.liquify.as_ref().is_some_and(|m| !m.is_identity())
    }
}
