//! Multi-file local AI Generative Fill model pack catalog and `stable-diffusion.cpp` runtime lookup.

use super::download::{
    evict_gen_fill_dir_if_enabled, evict_session_if_enabled, with_gen_fill_load_lock_if_enabled,
};
use super::zip_extract::{
    extract_zip_to_versioned_dir_verified, resolve_active_version_dir, with_runtime_activation_lock,
};
use super::{
    AiError, GenerativeFillBackend, GenerativeFillDownloadProgress, GenerativeFillModelId,
    GenerativeFillModelSpec, GenerativeFillPackFile, ModelManager,
};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::info;

/// Companion Object Removal v2 LoRA for `FLUX.1 Fill [dev]` (`lrzjason/ObjectRemovalFluxFill`, ~86 MB).
pub const FLUX_OBJECT_REMOVAL_LORA_REL_PATH: &str = "loras/object_removal_v2.safetensors";
pub const FLUX_OBJECT_REMOVAL_LORA_NAME: &str = "object_removal_v2";
pub const FLUX_OBJECT_REMOVAL_LORA_URL: &str = "https://huggingface.co/lrzjason/ObjectRemovalFluxFill/resolve/main/removal_timestep_alpha-2-1740.safetensors";

impl ModelManager {
    /// Returns the catalog of optional downloadable local AI Generative Fill packs.
    ///
    /// - [`GenerativeFillModelId::OnnxRealisticVisionV51`] (Default): Pure ONNX Runtime FP16
    ///   photorealistic 9-channel inpainting pack (~2.0 GB), zero external runtime required.
    /// - [`GenerativeFillModelId::SdCppFlux1FillQ4`] (Optional HQ): Quantized FLUX.1 Fill [dev]
    ///   Q4_K_S GGUF + CLIP-L + T5-XXL Q4 + VAE (~9.8 GB) powered by an optional on-demand
    ///   `stable-diffusion.cpp` (`sd-cli`) runtime binary downloaded into `models_dir`.
    pub fn generative_fill_catalog() -> Vec<GenerativeFillModelSpec> {
        const RV_BASE: &str = "https://huggingface.co/RanaLLC/Realistic_Vision_V5.1-inpainting-onnx-fp16/resolve/main";
        vec![
            GenerativeFillModelSpec {
                id: GenerativeFillModelId::OnnxRealisticVisionV51,
                backend: GenerativeFillBackend::Onnx,
                name: "Realistic Vision V5.1 Inpaint (ONNX FP16)".to_owned(),
                subdir: "gen_fill/realistic_vision_v51_inpaint".to_owned(),
                approx_size_mb: 2036 + crate::safety::SAFETY_CHECKER_APPROX_MB,
                description: "Default local Generative Fill pack running directly inside RAWr's ONNX Runtime GPU engine (no external runtime required; includes mandatory local NSFW safety filter).".to_owned(),
                license: "CreativeML OpenRAIL-M".to_owned(),
                files: vec![
                    GenerativeFillPackFile {
                        relative_path: "tokenizer/vocab.json".to_owned(),
                        download_url: format!("{RV_BASE}/tokenizer/vocab.json"),
                        approx_size_mb: 1,
                        allow_text_content_type: true,
                    },
                    GenerativeFillPackFile {
                        relative_path: "tokenizer/merges.txt".to_owned(),
                        download_url: format!("{RV_BASE}/tokenizer/merges.txt"),
                        approx_size_mb: 1,
                        allow_text_content_type: true,
                    },
                    GenerativeFillPackFile {
                        relative_path: "text_encoder/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/text_encoder/model.onnx"),
                        approx_size_mb: 235,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "vae_encoder/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/vae_encoder/model.onnx"),
                        approx_size_mb: 65,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "vae_decoder/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/vae_decoder/model.onnx"),
                        approx_size_mb: 95,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "unet/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/unet/model.onnx"),
                        approx_size_mb: 1640,
                        allow_text_content_type: false,
                    },
                ],
            },
            GenerativeFillModelSpec {
                id: GenerativeFillModelId::SdCppFlux1FillQ4,
                backend: GenerativeFillBackend::SdCppGguf,
                name: "FLUX.1 Fill [dev] Q4 GGUF (Optional HQ)".to_owned(),
                subdir: "gen_fill/flux1_fill_q4".to_owned(),
                approx_size_mb: 9840 + crate::safety::SAFETY_CHECKER_APPROX_MB,
                description: "Optional studio-grade FLUX.1 Fill GGUF pack + on-demand stable-diffusion.cpp GPU engine (Vulkan/Metal) stored inside RAWr's models folder (includes mandatory local NSFW safety filter).".to_owned(),
                license: "FLUX.1 [dev] Non-Commercial".to_owned(),
                files: vec![
                    GenerativeFillPackFile {
                        relative_path: "clip_l.safetensors".to_owned(),
                        download_url: "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors".to_owned(),
                        approx_size_mb: 235,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "ae.safetensors".to_owned(),
                        download_url: "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors".to_owned(),
                        approx_size_mb: 320,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "t5-v1_1-xxl-encoder-Q4_K_M.gguf".to_owned(),
                        download_url: "https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q4_K_M.gguf".to_owned(),
                        approx_size_mb: 2762,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "flux1-fill-dev-Q4_K_S.gguf".to_owned(),
                        download_url: "https://huggingface.co/YarvixPA/FLUX.1-Fill-dev-gguf/resolve/main/flux1-fill-dev-Q4_K_S.gguf".to_owned(),
                        approx_size_mb: 6495,
                        allow_text_content_type: false,
                    },
                ],
            },
        ]
    }

    /// Returns the catalog descriptor for a [`GenerativeFillModelId`].
    pub fn generative_fill_spec(id: GenerativeFillModelId) -> GenerativeFillModelSpec {
        Self::generative_fill_catalog()
            .into_iter()
            .find(|spec| spec.id == id)
            .expect("all GenerativeFillModelId variants are registered in generative_fill_catalog")
    }

    /// Returns the root directory for a generative fill pack inside `models_dir`.
    pub fn generative_fill_dir(&self, id: GenerativeFillModelId) -> PathBuf {
        self.models_dir.join(Self::generative_fill_spec(id).subdir)
    }

    /// Returns the path of the shared mandatory ONNX NSFW image safety checker model.
    pub fn generative_fill_safety_path(&self) -> PathBuf {
        self.models_dir.join(crate::safety::SAFETY_CHECKER_REL_PATH)
    }

    fn sdcpp_runtime_versions_dir(&self) -> PathBuf {
        self.models_dir.join("gen_fill").join("sdcpp_bin_versions")
    }

    fn sdcpp_runtime_active_pointer(&self) -> PathBuf {
        self.models_dir.join("gen_fill").join("sdcpp_bin.active")
    }

    /// Returns the active directory where RAWr stores the optional `stable-diffusion.cpp` runtime binary.
    pub fn sdcpp_runtime_dir(&self) -> PathBuf {
        if let Some(active) = resolve_active_version_dir(
            &self.sdcpp_runtime_versions_dir(),
            &self.sdcpp_runtime_active_pointer(),
        ) {
            return active;
        }
        self.models_dir.join("gen_fill").join("sdcpp_bin")
    }

    /// Searches RAWr's managed `sdcpp_bin` directory (and then `PATH`) for `sd-cli` / `sd`.
    pub fn find_sdcpp_executable(&self) -> Option<PathBuf> {
        let exe_names: &[&str] = if cfg!(target_os = "windows") {
            &["sd-cli.exe", "sd.exe"]
        } else {
            &["sd-cli", "sd"]
        };

        let managed = self.sdcpp_runtime_dir();
        if let Some(found) = find_executable_in_dir(&managed, exe_names, 3) {
            return Some(found);
        }

        if let Some(path_var) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_var) {
                for name in exe_names {
                    let cand = dir.join(name);
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
        None
    }

    /// Returns the pinned official `stable-diffusion.cpp` release archive `(filename, url, approx_mb)`
    /// for the current host OS and architecture (Vulkan on Windows/Linux for universal NVIDIA/AMD/Intel
    /// GPU support; Metal on Apple Silicon macOS).
    pub fn sdcpp_runtime_download_for_host() -> Option<(&'static str, &'static str, u32)> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Some((
                "sd-master-a70c685-bin-win-vulkan-x64.zip",
                concat!(
                    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1346-a70c685/",
                    "sd-master-a70c685-bin-win-vulkan-x64.zip"
                ),
                23,
            ))
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Some((
                "sd-master-a70c685-bin-Darwin-macOS-26.7.3-arm64.zip",
                concat!(
                    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1346-a70c685/",
                    "sd-master-a70c685-bin-Darwin-macOS-26.7.3-arm64.zip"
                ),
                48,
            ))
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            Some((
                "sd-master-a70c685-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                concat!(
                    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1346-a70c685/",
                    "sd-master-a70c685-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
                ),
                39,
            ))
        }
        #[cfg(not(any(
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "x86_64")
        )))]
        {
            None
        }
    }

    /// Returns `true` when every required weight file, the mandatory local NSFW image safety
    /// checker (when built with `onnx`), and runtime binary for `SdCppGguf` are installed on disk.
    pub fn is_generative_fill_installed(&self, id: GenerativeFillModelId) -> bool {
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        let weights_ok = spec
            .files
            .iter()
            .all(|f| root.join(&f.relative_path).is_file());
        if !weights_ok {
            return false;
        }
        if cfg!(feature = "onnx") && !self.generative_fill_safety_path().is_file() {
            return false;
        }
        match spec.backend {
            GenerativeFillBackend::Onnx => true,
            GenerativeFillBackend::SdCppGguf => self.find_sdcpp_executable().is_some(),
        }
    }

    /// Returns `true` when the FLUX.1 Fill Q4 GGUF weights and `sd-cli` runtime binary are
    /// installed on disk and ready for Generative Object Removal.
    pub fn is_flux_fill_remove_ready(&self) -> bool {
        let spec = Self::generative_fill_spec(GenerativeFillModelId::SdCppFlux1FillQ4);
        let root = self.models_dir.join(&spec.subdir);
        spec.files
            .iter()
            .all(|f| root.join(&f.relative_path).is_file())
            && self.find_sdcpp_executable().is_some()
    }

    /// Returns the directory containing FLUX.1 Fill LoRA adapters (`gen_fill/flux1_fill_q4/loras`).
    pub fn flux_object_removal_lora_dir(&self) -> PathBuf {
        self.generative_fill_dir(GenerativeFillModelId::SdCppFlux1FillQ4)
            .join("loras")
    }

    /// Returns the filesystem path to the dedicated FLUX.1 Fill Object Removal v2 LoRA.
    pub fn flux_object_removal_lora_path(&self) -> PathBuf {
        self.generative_fill_dir(GenerativeFillModelId::SdCppFlux1FillQ4)
            .join(FLUX_OBJECT_REMOVAL_LORA_REL_PATH)
    }

    /// Returns `true` when the dedicated FLUX.1 Fill Object Removal v2 LoRA weights are installed.
    pub fn is_flux_object_removal_lora_installed(&self) -> bool {
        let p = self.flux_object_removal_lora_path();
        p.is_file() && fs::metadata(&p).is_ok_and(|m| m.len() > 1024 * 1024)
    }

    /// Returns the total on-disk size in bytes of an installed generative fill pack, if complete.
    pub fn installed_generative_fill_size_bytes(&self, id: GenerativeFillModelId) -> Option<u64> {
        if !self.is_generative_fill_installed(id) {
            return None;
        }
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        let mut total = 0u64;
        for f in &spec.files {
            if let Ok(meta) = fs::metadata(root.join(&f.relative_path))
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
        if let Ok(meta) = fs::metadata(self.generative_fill_safety_path())
            && meta.is_file()
        {
            total = total.saturating_add(meta.len());
        }
        if spec.backend == GenerativeFillBackend::SdCppGguf {
            total = total.saturating_add(dir_size_bytes(&self.sdcpp_runtime_dir()));
        }
        Some(total)
    }

    /// Resolves the best installed generative fill pack, preferring `preferred`, or falling back
    /// to any other installed pack.
    pub fn resolve_generative_fill(
        &self,
        preferred: GenerativeFillModelId,
    ) -> Option<GenerativeFillModelSpec> {
        if self.is_generative_fill_installed(preferred) {
            return Some(Self::generative_fill_spec(preferred));
        }
        for id in GenerativeFillModelId::ALL {
            if id != preferred && self.is_generative_fill_installed(id) {
                return Some(Self::generative_fill_spec(id));
            }
        }
        None
    }

    /// Streams and downloads all missing files for a generative fill pack (skipping files
    /// already present on disk so interrupted multi-GB downloads resume cleanly).
    pub fn download_generative_fill_model(
        &self,
        id: GenerativeFillModelId,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(GenerativeFillDownloadProgress),
    ) -> Result<PathBuf, AiError> {
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        fs::create_dir_all(&root)?;

        let need_sdcpp_bin = spec.backend == GenerativeFillBackend::SdCppGguf
            && self.find_sdcpp_executable().is_none();
        let safety_dest = self.generative_fill_safety_path();
        let need_safety_model = cfg!(feature = "onnx")
            && !(safety_dest.is_file() && fs::metadata(&safety_dest).is_ok_and(|m| m.len() > 1024));
        let need_remove_lora = id == GenerativeFillModelId::SdCppFlux1FillQ4
            && !self.is_flux_object_removal_lora_installed();
        let file_count = spec.files.len()
            + usize::from(need_sdcpp_bin)
            + usize::from(need_safety_model)
            + usize::from(need_remove_lora);
        let mut step_idx = 0usize;

        if need_sdcpp_bin {
            step_idx += 1;
            let (archive_name, archive_url, _) = Self::sdcpp_runtime_download_for_host()
                .ok_or_else(|| {
                    AiError::InvalidModel(
                        "No prebuilt stable-diffusion.cpp binary is available for this platform; install sd-cli on PATH.".to_owned(),
                    )
                })?;
            fs::create_dir_all(&self.models_dir)?;
            let archive_path = self
                .models_dir
                .join(format!(".{archive_name}.{}.download", std::process::id()));
            let label = format!("stable-diffusion.cpp ({archive_name})");
            self.download_raw_url_to_path(
                &label,
                archive_url,
                &archive_path,
                false,
                cancel,
                |bytes_downloaded, total_bytes| {
                    on_progress(GenerativeFillDownloadProgress {
                        model_id: id,
                        file_index: step_idx,
                        file_count,
                        file_label: label.clone(),
                        bytes_downloaded,
                        total_bytes,
                    });
                },
            )?;
            let exe_names: &[&str] = if cfg!(target_os = "windows") {
                &["sd-cli.exe", "sd.exe"]
            } else {
                &["sd-cli", "sd"]
            };
            let versions_root = self.sdcpp_runtime_versions_dir();
            let active_pointer = self.sdcpp_runtime_active_pointer();
            let extract_res = extract_zip_to_versioned_dir_verified(
                &archive_path,
                &versions_root,
                &active_pointer,
                |staged_dir| {
                    let Some(exe_path) = find_executable_in_dir(staged_dir, exe_names, 3) else {
                        return Err(AiError::InvalidModel(
                            "Extracted stable-diffusion.cpp archive did not contain sd-cli/sd executable"
                                .to_owned(),
                        ));
                    };
                    validate_native_executable(&exe_path)?;
                    Ok(())
                },
            );
            let _ = fs::remove_file(&archive_path);
            extract_res?;
        }

        let mut download_res = Ok(());
        for pack_file in &spec.files {
            step_idx += 1;
            if cancel.load(Ordering::Acquire) {
                download_res = Err(AiError::Cancelled);
                break;
            }
            let dest = root.join(&pack_file.relative_path);
            if dest.is_file() && fs::metadata(&dest).is_ok_and(|m| m.len() > 1024) {
                continue;
            }
            if let Some(parent) = dest.parent()
                && let Err(e) = fs::create_dir_all(parent)
            {
                download_res = Err(AiError::Io(e));
                break;
            }
            let label = pack_file.relative_path.clone();
            // Stream the download into a staged `.part` file outside the load lock, then
            // promote into `dest` and bump cache invalidation atomically under the load lock
            // so concurrent cold-start loaders never read half-updated pack files.
            match self.download_raw_url_to_staged_part(
                &format!("{} ({})", spec.name, label),
                &pack_file.download_url,
                &dest,
                pack_file.allow_text_content_type,
                cancel,
                |bytes_downloaded, total_bytes| {
                    on_progress(GenerativeFillDownloadProgress {
                        model_id: id,
                        file_index: step_idx,
                        file_count,
                        file_label: label.clone(),
                        bytes_downloaded,
                        total_bytes,
                    });
                },
            ) {
                Ok((part_path, bytes_downloaded)) => {
                    let promote_res = with_gen_fill_load_lock_if_enabled(|| {
                        evict_gen_fill_dir_if_enabled(&root);
                        evict_session_if_enabled(&dest);
                        let res = rawr_platform::replace_file_atomically(&part_path, &dest)
                            .map_err(AiError::Io);
                        if res.is_err() {
                            let _ = fs::remove_file(&part_path);
                        }
                        evict_gen_fill_dir_if_enabled(&root);
                        res
                    });
                    if let Err(e) = promote_res {
                        download_res = Err(e);
                        break;
                    }
                    info!(
                        "Installed {} ({} bytes) at {}",
                        label,
                        bytes_downloaded,
                        dest.display()
                    );
                }
                Err(e) => {
                    download_res = Err(e);
                    break;
                }
            }
        }
        download_res?;

        if need_safety_model {
            step_idx += 1;
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            if let Some(parent) = safety_dest.parent() {
                fs::create_dir_all(parent)?;
            }
            let label = "NSFW Safety Filter (nsfw_safety_fp16.onnx)".to_owned();
            let (part_path, bytes_downloaded) = self.download_raw_url_to_staged_part(
                &label,
                crate::safety::SAFETY_CHECKER_URL,
                &safety_dest,
                false,
                cancel,
                |bytes_downloaded, total_bytes| {
                    on_progress(GenerativeFillDownloadProgress {
                        model_id: id,
                        file_index: step_idx,
                        file_count,
                        file_label: label.clone(),
                        bytes_downloaded,
                        total_bytes,
                    });
                },
            )?;
            with_gen_fill_load_lock_if_enabled(|| {
                evict_session_if_enabled(&safety_dest);
                let res = rawr_platform::replace_file_atomically(&part_path, &safety_dest)
                    .map_err(AiError::Io);
                if res.is_err() {
                    let _ = fs::remove_file(&part_path);
                }
                res
            })?;
            info!(
                "Installed {} ({} bytes) at {}",
                label,
                bytes_downloaded,
                safety_dest.display()
            );
        }

        if need_remove_lora {
            step_idx += 1;
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            let lora_dest = self.flux_object_removal_lora_path();
            if let Some(parent) = lora_dest.parent() {
                fs::create_dir_all(parent)?;
            }
            let label = format!("Object Removal LoRA ({FLUX_OBJECT_REMOVAL_LORA_REL_PATH})");
            let (part_path, bytes) = self.download_raw_url_to_staged_part(
                &label,
                FLUX_OBJECT_REMOVAL_LORA_URL,
                &lora_dest,
                false,
                cancel,
                |bytes_downloaded, total_bytes| {
                    on_progress(GenerativeFillDownloadProgress {
                        model_id: id,
                        file_index: step_idx,
                        file_count,
                        file_label: label.clone(),
                        bytes_downloaded,
                        total_bytes,
                    });
                },
            )?;
            rawr_platform::replace_file_atomically(&part_path, &lora_dest).map_err(|e| {
                let _ = fs::remove_file(&part_path);
                AiError::Io(e)
            })?;
            info!(
                "Installed {label} ({bytes} bytes) at {}",
                lora_dest.display()
            );
        }

        Ok(root)
    }

    /// Deletes a generative fill pack (and its managed `sdcpp_bin` runtime when deleting the
    /// `SdCppGguf` pack, plus the shared NSFW safety model if no other pack remains installed)
    /// and evicts any cached ONNX sessions inside it.
    pub fn delete_generative_fill_model(&self, id: GenerativeFillModelId) -> Result<(), AiError> {
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        with_gen_fill_load_lock_if_enabled(|| {
            evict_gen_fill_dir_if_enabled(&root);
            for f in &spec.files {
                let p = root.join(&f.relative_path);
                evict_session_if_enabled(&p);
            }
            if root.exists() {
                fs::remove_dir_all(&root)?;
                info!("Deleted {} pack at {}", spec.name, root.display());
            }
            evict_gen_fill_dir_if_enabled(&root);
            if spec.backend == GenerativeFillBackend::SdCppGguf {
                let pointer = self.sdcpp_runtime_active_pointer();
                with_runtime_activation_lock(&pointer, || {
                    let legacy_bin_dir = self.models_dir.join("gen_fill").join("sdcpp_bin");
                    if legacy_bin_dir.exists() {
                        fs::remove_dir_all(&legacy_bin_dir)?;
                    }
                    let versions_dir = self.sdcpp_runtime_versions_dir();
                    if versions_dir.exists() {
                        fs::remove_dir_all(&versions_dir)?;
                    }
                    if pointer.exists() {
                        fs::remove_file(&pointer)?;
                    }
                    Ok(())
                })?;
            }
            let other_pack_installed = GenerativeFillModelId::ALL
                .into_iter()
                .any(|other| other != id && self.is_generative_fill_installed(other));
            if !other_pack_installed {
                let safety_path = self.generative_fill_safety_path();
                evict_session_if_enabled(&safety_path);
                if safety_path.exists() {
                    fs::remove_file(&safety_path)?;
                    info!(
                        "Deleted shared Generative Fill NSFW safety model at {}",
                        safety_path.display()
                    );
                }
            }
            Ok(())
        })
    }
}

#[cfg(any(target_os = "windows", test))]
fn validate_pe_executable(
    file: &mut File,
    file_len: u64,
    expected_machine: u16,
) -> std::io::Result<bool> {
    use std::io::Seek;

    let mut dos_hdr = [0u8; 64];
    file.read_exact(&mut dos_hdr)?;
    let e_lfanew = u32::from_le_bytes([dos_hdr[60], dos_hdr[61], dos_hdr[62], dos_hdr[63]]) as u64;
    if &dos_hdr[..2] != b"MZ" || e_lfanew < 64 || e_lfanew.saturating_add(24) > file_len {
        return Ok(false);
    }
    file.seek(std::io::SeekFrom::Start(e_lfanew))?;
    let mut pe_coff = [0u8; 24];
    file.read_exact(&mut pe_coff)?;
    let machine = u16::from_le_bytes([pe_coff[4], pe_coff[5]]);
    let characteristics = u16::from_le_bytes([pe_coff[22], pe_coff[23]]);
    const IMAGE_FILE_EXECUTABLE_IMAGE: u16 = 0x0002;
    const IMAGE_FILE_DLL: u16 = 0x2000;
    Ok(&pe_coff[..4] == b"PE\0\0"
        && machine == expected_machine
        && (characteristics & IMAGE_FILE_EXECUTABLE_IMAGE) != 0
        && (characteristics & IMAGE_FILE_DLL) == 0)
}

#[cfg(any(target_os = "linux", test))]
fn validate_elf64_executable(
    file: &mut File,
    file_len: u64,
    expected_machine: u16,
) -> std::io::Result<bool> {
    use std::io::Seek;

    let mut elf = [0u8; 64];
    file.read_exact(&mut elf)?;
    if &elf[..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Ok(false);
    }
    let e_type = u16::from_le_bytes([elf[16], elf[17]]);
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    if e_machine != expected_machine {
        return Ok(false);
    }
    if e_type == 2 {
        // ET_EXEC (non-PIE executable)
        return Ok(true);
    }
    if e_type != 3 {
        return Ok(false);
    }
    // ET_DYN can be either a PIE executable or a shared library (.so). Require a valid
    // program header table containing PT_INTERP (p_type == 3) so shared libraries are rejected.
    let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap_or([0; 8]));
    let e_phentsize = u16::from_le_bytes([elf[54], elf[55]]) as u64;
    let e_phnum = u16::from_le_bytes([elf[56], elf[57]]) as u64;
    if e_phoff < 64 || e_phentsize < 56 || e_phnum == 0 {
        return Ok(false);
    }
    let ph_table_bytes = match e_phentsize.checked_mul(e_phnum) {
        Some(n) => n,
        None => return Ok(false),
    };
    if e_phoff.saturating_add(ph_table_bytes) > file_len {
        return Ok(false);
    }
    const PT_INTERP: u32 = 3;
    for i in 0..e_phnum.min(64) {
        let offset = e_phoff.saturating_add(i.saturating_mul(e_phentsize));
        file.seek(std::io::SeekFrom::Start(offset))?;
        let mut p_type_bytes = [0u8; 4];
        file.read_exact(&mut p_type_bytes)?;
        if u32::from_le_bytes(p_type_bytes) == PT_INTERP {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(any(target_os = "macos", test))]
fn validate_macho64_slice(
    file: &mut File,
    offset: u64,
    file_len: u64,
    expected_cpu: u32,
) -> std::io::Result<bool> {
    use std::io::Seek;

    if offset.saturating_add(16) > file_len {
        return Ok(false);
    }
    file.seek(std::io::SeekFrom::Start(offset))?;
    let mut hdr = [0u8; 16];
    file.read_exact(&mut hdr)?;
    let magic_be = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    match magic_be {
        // 64-bit Mach-O little-endian on disk (MH_CIGAM_64 in BE bytes)
        0xCFFA_EDFE => {
            let cputype = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
            let filetype = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
            Ok(cputype == expected_cpu && filetype == 2) // MH_EXECUTE
        }
        // 64-bit Mach-O big-endian
        0xFEED_FACF => {
            let cputype = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
            let filetype = u32::from_be_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
            Ok(cputype == expected_cpu && filetype == 2)
        }
        _ => Ok(false),
    }
}

#[cfg(any(target_os = "macos", test))]
fn validate_macho64_executable(
    file: &mut File,
    file_len: u64,
    expected_cpu: u32,
) -> std::io::Result<bool> {
    use std::io::Seek;

    let mut hdr = [0u8; 16];
    file.read_exact(&mut hdr)?;
    let magic_be = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    match magic_be {
        0xCFFA_EDFE | 0xFEED_FACF => validate_macho64_slice(file, 0, file_len, expected_cpu),
        // Universal / Fat Mach-O (32-bit fat_arch table, big-endian)
        0xCAFE_BABE => {
            let nfat = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]).min(16) as usize;
            file.seek(std::io::SeekFrom::Start(8))?;
            let mut slices = Vec::with_capacity(nfat);
            for _ in 0..nfat {
                let mut arch = [0u8; 20];
                if file.read_exact(&mut arch).is_err() {
                    break;
                }
                let cputype = u32::from_be_bytes([arch[0], arch[1], arch[2], arch[3]]);
                let offset = u32::from_be_bytes([arch[8], arch[9], arch[10], arch[11]]) as u64;
                let size = u32::from_be_bytes([arch[12], arch[13], arch[14], arch[15]]) as u64;
                if cputype == expected_cpu && size >= 16 && offset.saturating_add(size) <= file_len
                {
                    slices.push(offset);
                }
            }
            for slice_offset in slices {
                if validate_macho64_slice(file, slice_offset, file_len, expected_cpu)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

fn validate_native_executable(path: &Path) -> Result<(), AiError> {
    let meta = fs::metadata(path)?;
    if meta.len() < 4096 {
        return Err(AiError::InvalidModel(format!(
            "Extracted runtime executable '{}' is implausibly small ({} bytes)",
            path.display(),
            meta.len()
        )));
    }
    let mut file = File::open(path)?;

    #[cfg(target_os = "windows")]
    let valid_binary = {
        let expected_machine = if cfg!(target_arch = "aarch64") {
            0xAA64
        } else {
            0x8664
        };
        validate_pe_executable(&mut file, meta.len(), expected_machine)?
    };

    #[cfg(target_os = "linux")]
    let valid_binary = {
        let expected_machine: u16 = if cfg!(target_arch = "aarch64") {
            183
        } else {
            62
        };
        validate_elf64_executable(&mut file, meta.len(), expected_machine)?
    };

    #[cfg(target_os = "macos")]
    let valid_binary = {
        let expected_cpu: u32 = if cfg!(target_arch = "aarch64") {
            0x0100_000C // CPU_TYPE_ARM64
        } else {
            0x0100_0007 // CPU_TYPE_X86_64
        };
        validate_macho64_executable(&mut file, meta.len(), expected_cpu)?
    };

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    let valid_binary = {
        let _ = &mut file;
        true
    };

    if !valid_binary {
        return Err(AiError::InvalidModel(format!(
            "Extracted runtime executable '{}' is not a valid host-architecture executable",
            path.display()
        )));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(AiError::InvalidModel(format!(
                "Extracted runtime executable '{}' is not marked executable",
                path.display()
            )));
        }
    }

    Ok(())
}

fn find_executable_in_dir(dir: &Path, names: &[&str], max_depth: usize) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for name in names {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    if max_depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir()
            && let Some(found) = find_executable_in_dir(&p, names, max_depth - 1)
        {
            return Some(found);
        }
    }
    None
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total = total.saturating_add(dir_size_bytes(&p));
        } else if let Ok(meta) = entry.metadata() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicU64;

    static EXEC_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_temp_bin(label: &str, bytes: &[u8]) -> PathBuf {
        let seq = EXEC_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rawr_exec_val_{label}_{}_{seq}.bin",
            std::process::id()
        ));
        let mut f = File::create(&p).unwrap();
        f.write_all(bytes).unwrap();
        p
    }

    #[test]
    fn elf64_rejects_shared_library_without_pt_interp_and_accepts_pie_and_et_exec() {
        // Shared library: ET_DYN (3) with PT_LOAD (1) only — must be rejected.
        let mut so = vec![0u8; 4096];
        so[0..4].copy_from_slice(b"\x7fELF");
        so[4] = 2; // ELFCLASS64
        so[5] = 1; // ELFDATA2LSB
        so[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        so[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        so[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
        so[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
        so[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
        so[64..68].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        let so_path = write_temp_bin("so", &so);
        let mut f = File::open(&so_path).unwrap();
        assert!(!validate_elf64_executable(&mut f, so.len() as u64, 62).unwrap());
        let _ = fs::remove_file(&so_path);

        // PIE executable: ET_DYN (3) with PT_INTERP (3) — must be accepted.
        let mut pie = so.clone();
        pie[64..68].copy_from_slice(&3u32.to_le_bytes()); // PT_INTERP
        let pie_path = write_temp_bin("pie", &pie);
        let mut f = File::open(&pie_path).unwrap();
        assert!(validate_elf64_executable(&mut f, pie.len() as u64, 62).unwrap());
        let _ = fs::remove_file(&pie_path);

        // ET_EXEC (2) static executable — must be accepted.
        let mut exec = vec![0u8; 4096];
        exec[0..4].copy_from_slice(b"\x7fELF");
        exec[4] = 2;
        exec[5] = 1;
        exec[16..18].copy_from_slice(&2u16.to_le_bytes());
        exec[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
        let exec_path = write_temp_bin("exec", &exec);
        let mut f = File::open(&exec_path).unwrap();
        assert!(validate_elf64_executable(&mut f, exec.len() as u64, 183).unwrap());
        let _ = fs::remove_file(&exec_path);
    }

    #[test]
    fn fat_macho_validates_inner_slice_filetype_is_mh_execute() {
        const CPU_ARM64: u32 = 0x0100_000C;
        let build_fat = |inner_filetype: u32| {
            let mut buf = vec![0u8; 4096];
            buf[0..4].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
            buf[4..8].copy_from_slice(&1u32.to_be_bytes()); // nfat = 1
            // fat_arch[0] at offset 8
            buf[8..12].copy_from_slice(&CPU_ARM64.to_be_bytes());
            buf[16..20].copy_from_slice(&512u32.to_be_bytes()); // offset = 512
            buf[20..24].copy_from_slice(&1024u32.to_be_bytes()); // size = 1024
            // Inner 64-bit Mach-O LE header at offset 512
            buf[512..516].copy_from_slice(&0xCFFA_EDFEu32.to_be_bytes());
            buf[516..520].copy_from_slice(&CPU_ARM64.to_le_bytes());
            buf[524..528].copy_from_slice(&inner_filetype.to_le_bytes());
            buf
        };

        let dylib = build_fat(6); // MH_DYLIB — must reject
        let dylib_path = write_temp_bin("fat_dylib", &dylib);
        let mut f = File::open(&dylib_path).unwrap();
        assert!(!validate_macho64_executable(&mut f, dylib.len() as u64, CPU_ARM64).unwrap());
        let _ = fs::remove_file(&dylib_path);

        let exe = build_fat(2); // MH_EXECUTE — must accept
        let exe_path = write_temp_bin("fat_exe", &exe);
        let mut f = File::open(&exe_path).unwrap();
        assert!(validate_macho64_executable(&mut f, exe.len() as u64, CPU_ARM64).unwrap());
        let _ = fs::remove_file(&exe_path);
    }

    #[test]
    fn pe_validator_rejects_dll_and_accepts_executable() {
        let build_pe = |characteristics: u16| {
            let mut buf = vec![0u8; 4096];
            buf[0..2].copy_from_slice(b"MZ");
            buf[60..64].copy_from_slice(&128u32.to_le_bytes());
            buf[128..132].copy_from_slice(b"PE\0\0");
            buf[132..134].copy_from_slice(&0x8664u16.to_le_bytes());
            buf[150..152].copy_from_slice(&characteristics.to_le_bytes());
            buf
        };

        let dll = build_pe(0x2002); // EXECUTABLE_IMAGE | DLL
        let dll_path = write_temp_bin("pe_dll", &dll);
        let mut f = File::open(&dll_path).unwrap();
        assert!(!validate_pe_executable(&mut f, dll.len() as u64, 0x8664).unwrap());
        let _ = fs::remove_file(&dll_path);

        let exe = build_pe(0x0002); // EXECUTABLE_IMAGE
        let exe_path = write_temp_bin("pe_exe", &exe);
        let mut f = File::open(&exe_path).unwrap();
        assert!(validate_pe_executable(&mut f, exe.len() as u64, 0x8664).unwrap());
        let _ = fs::remove_file(&exe_path);
    }
}
