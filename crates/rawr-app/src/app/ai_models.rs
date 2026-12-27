use super::RawrApp;
use super::types::{
    FaceDownloadMsg, ModelDownloadMsg, ModelDownloadTarget, PendingFaceDownload,
    PendingModelDownload,
};
use crate::i18n::tr;
use egui::Context;
use rawr_ai::{
    AiError, AiModelKind, DenoiseModelId, DownloadProgress, FaceModelId,
    GenerativeFillDownloadProgress, GenerativeFillModelId, ModelManager, ModelTier,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

impl RawrApp {
    pub(super) fn sync_face_model_status(&mut self) {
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

    pub(super) fn start_model_downloads(
        &mut self,
        targets: Vec<ModelDownloadTarget>,
        ctx: &Context,
    ) {
        if self.pending_gen_fill_delete.is_some() {
            self.error = Some(
                tr("Cannot start model downloads while a Generative Fill pack is being deleted; please wait.")
                    .to_owned(),
            );
            return;
        }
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

    pub(super) fn start_next_model_download(&mut self, ctx: &Context) {
        if self.pending_download.is_some()
            || self.pending_face_download.is_some()
            || self.pending_gen_fill_delete.is_some()
        {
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

    pub(super) fn finish_model_download(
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

    pub(super) fn delete_generative_fill_model(
        &mut self,
        id: GenerativeFillModelId,
        ctx: &Context,
    ) {
        if self.pending_download.is_some()
            || self.pending_face_download.is_some()
            || self.pending_gen_fill_delete.is_some()
        {
            return;
        }
        let spec = ModelManager::generative_fill_spec(id);
        let name = spec.name.clone();
        let mgr = self.develop_state.model_manager.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_gen_fill_delete = Some(rx);
        self.status_banner = Some(tr_format!("Removing {0}...", name));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let res = mgr
                .delete_generative_fill_model(id)
                .map_err(|e| e.to_string());
            let _ = tx.send((name, res));
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn start_download_all_mask_models(&mut self, tier: ModelTier, ctx: &Context) {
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

    pub(super) fn cancel_model_downloads(&mut self) {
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

    pub(super) fn import_local_denoise_model(&mut self, id: DenoiseModelId) {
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

    pub(super) fn delete_denoise_model(&mut self, id: DenoiseModelId) {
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

    pub(super) fn import_local_model(&mut self, kind: AiModelKind, tier: ModelTier) {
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

    pub(super) fn import_local_model_from_path(
        &mut self,
        kind: AiModelKind,
        tier: ModelTier,
        path: &Path,
    ) {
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

    pub(super) fn delete_ai_model(&mut self, kind: AiModelKind, tier: ModelTier) {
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
}
