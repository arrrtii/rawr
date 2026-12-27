//! Neural face detection and identity recognition model catalog (YuNet + SFace).

use super::download::{evict_session_if_enabled, part_path_for};
use super::{AiError, AiModelKind, FaceModelId, FaceModelSpec, ModelManager, ModelTier};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use tracing::info;

impl ModelManager {
    /// Returns the catalog of downloadable ONNX neural face detection & recognition models.
    pub fn face_catalog() -> Vec<FaceModelSpec> {
        vec![
            FaceModelSpec {
                id: FaceModelId::YuNetDetector,
                name: "YuNet Face Detector (ONNX)".to_owned(),
                filename: "face_detection_yunet_2023mar.onnx".to_owned(),
                approx_size_mb: 1,
                description: "Lightweight real-time ONNX neural face detector (OpenCV Zoo YuNet 2023mar, ~0.23 MB)."
                    .to_owned(),
                download_url: "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
                    .to_owned(),
                license: "MIT".to_owned(),
            },
            FaceModelSpec {
                id: FaceModelId::SFaceRecognizer,
                name: "SFace 128-D Recognizer (ONNX)".to_owned(),
                filename: "face_recognition_sface_2021dec.onnx".to_owned(),
                approx_size_mb: 37,
                description: "128-D neural face identity embedding extractor for accurate People clustering (OpenCV Zoo SFace 2021dec, ~36.9 MB)."
                    .to_owned(),
                download_url: "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"
                    .to_owned(),
                license: "Apache-2.0".to_owned(),
            },
        ]
    }

    /// Returns the catalog specification for a specific [`FaceModelId`].
    pub fn face_spec(id: FaceModelId) -> FaceModelSpec {
        Self::face_catalog()
            .into_iter()
            .find(|spec| spec.id == id)
            .expect("all FaceModelId variants are registered in ModelManager::face_catalog")
    }

    /// Returns the expected filesystem path for a face model inside `models_dir`.
    pub fn face_model_path(&self, id: FaceModelId) -> PathBuf {
        self.models_dir.join(Self::face_spec(id).filename)
    }

    /// Returns `true` if the `.onnx` weight file for `id` exists on disk.
    pub fn is_face_model_installed(&self, id: FaceModelId) -> bool {
        self.face_model_path(id).is_file()
    }

    /// Returns the on-disk size in bytes of an installed face model, if present.
    pub fn installed_face_size_bytes(&self, id: FaceModelId) -> Option<u64> {
        fs::metadata(self.face_model_path(id))
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len())
    }

    /// Streams and downloads the ONNX weights for a neural face model into `models_dir`.
    pub fn download_face_model(
        &self,
        id: FaceModelId,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(u64, Option<u64>),
    ) -> Result<PathBuf, AiError> {
        let spec = Self::face_spec(id);
        let final_path = self.face_model_path(id);
        self.download_url_to_path(
            &spec.name,
            &spec.download_url,
            &final_path,
            AiModelKind::PeopleSegment,
            ModelTier::Standard,
            None,
            cancel,
            |p| on_progress(p.bytes_downloaded, p.total_bytes),
        )
    }

    /// Imports a local `.onnx` file into `models_dir` for a neural face model.
    pub fn import_local_face_model(
        &self,
        id: FaceModelId,
        source_path: &Path,
    ) -> Result<PathBuf, AiError> {
        let spec = Self::face_spec(id);
        let dest_path = self.face_model_path(id);
        self.import_file_to_path(&spec.name, source_path, &dest_path)
    }

    /// Deletes the installed `.onnx` file for a neural face model and evicts its cached session.
    pub fn delete_face_model(&self, id: FaceModelId) -> Result<(), AiError> {
        let spec = Self::face_spec(id);
        let path = self.face_model_path(id);
        evict_session_if_enabled(&path);

        let part_path = part_path_for(&path);
        if part_path.exists() {
            let _ = fs::remove_file(&part_path);
        }

        if path.exists() {
            fs::remove_file(&path)?;
            info!("Deleted {} model at {}", spec.name, path.display());
        }
        Ok(())
    }
}
