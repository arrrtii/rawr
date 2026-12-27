//! Local offline AI semantic masking, neural object removal, object/people selection,
//! 2x super resolution, smart quality/duplicate/face culling, edge-preserving Non-Local Means
//! denoising, hardware-accelerated ONNX Runtime inference, and opt-in ONNX model management for `rawr`.

pub mod cache;
pub mod clip_bpe;
pub mod culling;
pub mod denoise;
pub mod distractions;
pub mod gen_fill;
pub mod host_spec;
pub mod inpaint;
pub mod masks;
pub mod models;
pub mod object_people;
#[cfg(feature = "onnx")]
pub mod onnx_engine;
pub mod upscale;

pub use cache::{cache_filename_for_media, load_enhanced_image_cache, save_enhanced_image_cache};
pub use culling::{
    DetectedFace, PhotoQualityScore, cluster_faces, compute_dhash64, detect_faces,
    detect_faces_with_models, evaluate_photo_quality, group_visual_duplicates, hamming_distance,
};
pub use denoise::{
    denoise_decoded_image, denoise_decoded_image_with_models,
    denoise_decoded_image_with_models_progress, denoise_decoded_image_with_selection,
    is_bayer_decoded,
};
pub use distractions::{
    BackgroundPeopleMask, detect_background_people_mask, remove_background_people,
    remove_window_reflections,
};
pub use gen_fill::{
    GenerativeFillCandidate, GenerativeFillProgress, GenerativeFillRequest, GenerativeFillResult,
    generative_fill,
};
pub use host_spec::{GenerativeFillAutoProfile, HostHardwareSpec};
pub use inpaint::{InpaintResult, inpaint_object_removal};
pub use masks::{
    AiMaskTarget, GeneratedMask, generate_semantic_mask, generate_semantic_mask_with_models,
};
pub use models::{
    AiError, AiExecutionProvider, AiModelKind, DenoiseModelId, DenoiseModelSpec,
    DenoisePipelineKind, DownloadProgress, FaceModelId, FaceModelSpec, GenerativeFillBackend,
    GenerativeFillDownloadProgress, GenerativeFillModelId, GenerativeFillModelSpec,
    GenerativeFillPackFile, InputNormalization, ModelManager, ModelSpec, ModelTier,
};
pub use object_people::{
    DetectedPerson, ObjectPromptInput, PeopleMaskPart, detect_face_blemish_spots,
    detect_portrait_people, generate_object_box_mask, generate_object_prompt_mask,
    generate_people_part_mask, generate_people_parts_batch, generate_people_parts_batch_for_person,
    generate_under_eyes_mask, mask_coverage_fraction, recompute_ai_mask_from_source,
    recompute_stale_ai_masks_for_recipe, union_generated_masks,
};
pub use rawr_core::ObjectPromptPoint;
pub use upscale::super_resolution_2x;

#[cfg(feature = "onnx")]
pub use onnx_engine::{
    clear_all_cached_sessions, evict_cached_session, evict_idle_sessions, loaded_session_stats,
};

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn evict_cached_session(_path: &std::path::Path) {}

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn evict_idle_sessions(_max_idle: std::time::Duration) -> usize {
    0
}

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn clear_all_cached_sessions() -> usize {
    0
}

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn loaded_session_stats() -> (usize, u64) {
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use rawr_color::{agx_tonemap_rec2020, linear_to_srgb};
    use rawr_core::{MaskCombineOp, PhotoMetadata, SubMask};
    use rawr_decode::{DecodedImage, DecodedPixels, generate_synthetic_bayer_raw};
    use std::path::PathBuf;

    fn to_u16(v: f32) -> u16 {
        (v.clamp(0.0, 1.0) * 65535.0).round() as u16
    }

    #[test]
    fn sky_mask_segments_top_sky_and_excludes_dark_ground() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let (r, g, b) = if v < 0.45 {
                    // Bright sunset sky gradient (cool blue zenith -> warm golden horizon).
                    let t = v / 0.45;
                    (0.32 + 0.62 * t, 0.50 + 0.28 * t, 0.88 - 0.35 * t)
                } else {
                    // Dark textured ground below horizon.
                    let tex = 0.04 * ((x * 7 + y * 13) % 5) as f32 * 0.25;
                    (0.10 + tex, 0.13 + tex * 1.1, 0.08 + tex * 0.7)
                };
                // Add a bright patch deep in the ground to verify BFS blocks below-horizon leaks.
                let (r, g, b) = if v > 0.70 && u > 0.65 && u < 0.85 {
                    (0.95, 0.95, 0.95)
                } else {
                    (r, g, b)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mask = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::Sky, 160);
        assert_eq!(mask.width, w);
        assert_eq!(mask.height, h);
        assert_eq!(mask.alpha_r8.len(), (w * h) as usize);

        let top_rows = (h as f32 * 0.40) as usize;
        let bot_start = (h as f32 * 0.50) as usize;

        let top_avg = mask.alpha_r8[..top_rows * w as usize]
            .iter()
            .map(|&a| a as f32)
            .sum::<f32>()
            / (top_rows * w as usize) as f32;

        let bot_slice = &mask.alpha_r8[bot_start * w as usize..];
        let bot_avg = bot_slice.iter().map(|&a| a as f32).sum::<f32>() / bot_slice.len() as f32;

        assert!(
            top_avg > 180.0,
            "expected top sky alpha avg > 180, got {top_avg:.1}"
        );
        assert!(
            bot_avg < 60.0,
            "expected bottom ground alpha avg < 60, got {bot_avg:.1}"
        );

        let sub = mask.into_submask(MaskCombineOp::Add);
        assert!(matches!(sub, SubMask::Raster { .. }));
        assert_eq!(sub.label(), "AI Sky");
    }

    #[test]
    fn sky_mask_segments_synthetic_bayer_sunset() {
        let raw = generate_synthetic_bayer_raw(192, 128);
        // Convert synthetic Bayer RAW to Linear Rec.2020 via zero-strength path, then AgX sRGB.
        let lin = denoise_decoded_image(&raw, 0.0);
        let DecodedPixels::LinearRec2020F16 { rgba_f16 } = &lin.pixels else {
            panic!("expected LinearRec2020F16");
        };

        let mut rgba16_srgb = vec![0u16; (lin.width * lin.height * 4) as usize];
        for i in 0..(lin.width * lin.height) as usize {
            let base = i * 4;
            let rec = [
                f16::from_bits(rgba_f16[base]).to_f32(),
                f16::from_bits(rgba_f16[base + 1]).to_f32(),
                f16::from_bits(rgba_f16[base + 2]).to_f32(),
            ];
            let tm = agx_tonemap_rec2020(rec);
            rgba16_srgb[base] = to_u16(linear_to_srgb(tm[0]));
            rgba16_srgb[base + 1] = to_u16(linear_to_srgb(tm[1]));
            rgba16_srgb[base + 2] = to_u16(linear_to_srgb(tm[2]));
            rgba16_srgb[base + 3] = 65535;
        }

        let mask =
            generate_semantic_mask(&rgba16_srgb, lin.width, lin.height, AiMaskTarget::Sky, 192);
        let mw = mask.width as usize;
        let mh = mask.height as usize;

        let sky_end = (mh as f32 * 0.34) as usize;
        let ground_start = (mh as f32 * 0.50) as usize;
        let top_avg = mask.alpha_r8[..sky_end * mw]
            .iter()
            .map(|&a| a as f32)
            .sum::<f32>()
            / (sky_end * mw) as f32;
        let bot_slice = &mask.alpha_r8[ground_start * mw..];
        let bot_avg = bot_slice.iter().map(|&a| a as f32).sum::<f32>() / bot_slice.len() as f32;

        assert!(
            top_avg > 180.0,
            "expected synthetic sunset sky avg > 180, got {top_avg:.1}"
        );
        assert!(
            bot_avg < 50.0,
            "expected synthetic non-sky bottom avg < 50, got {bot_avg:.1}"
        );
    }

    #[test]
    fn subject_and_background_masks_are_complementary() {
        let w = 160u32;
        let h = 160u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let dy = (y as f32 / h as f32) - 0.5;
            for x in 0..w {
                let dx = (x as f32 / w as f32) - 0.5;
                let dist = (dx * dx + dy * dy).sqrt();
                let (r, g, b) = if dist < 0.24 {
                    // Vibrant warm centered subject with slight shading.
                    let shade = 1.0 - dist * 0.8;
                    (0.88 * shade, 0.24 * shade, 0.18 * shade)
                } else {
                    // Uniform cool-neutral studio backdrop.
                    (0.48, 0.50, 0.52)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let subject = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::Subject, 160);
        let background = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::Background, 160);

        assert_eq!(subject.alpha_r8.len(), background.alpha_r8.len());
        for (&s, &b) in subject.alpha_r8.iter().zip(background.alpha_r8.iter()) {
            assert_eq!(
                s as u16 + b as u16,
                255,
                "subject ({s}) + background ({b}) must equal 255"
            );
        }

        // Verify center alpha > 160 and corner alpha < 80.
        let cx = (w / 2) as usize;
        let cy = (h / 2) as usize;
        let mut center_sum = 0.0f32;
        let mut center_cnt = 0.0f32;
        for y in (cy - 12)..=(cy + 12) {
            for x in (cx - 12)..=(cx + 12) {
                center_sum += subject.alpha_r8[y * w as usize + x] as f32;
                center_cnt += 1.0;
            }
        }
        let center_avg = center_sum / center_cnt;

        let mut corner_sum = 0.0f32;
        let mut corner_cnt = 0.0f32;
        for y in 0..16 {
            for x in 0..16 {
                corner_sum += subject.alpha_r8[y * w as usize + x] as f32;
                corner_cnt += 1.0;
            }
        }
        let corner_avg = corner_sum / corner_cnt;

        assert!(
            center_avg > 160.0,
            "expected center subject alpha > 160, got {center_avg:.1}"
        );
        assert!(
            corner_avg < 80.0,
            "expected corner backdrop alpha < 80, got {corner_avg:.1}"
        );
    }

    #[test]
    fn depth_mask_produces_continuous_range() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let (r, g, b) = if v < 0.35 {
                    // Distant hazy blue sky.
                    (0.55, 0.68, 0.90)
                } else if v < 0.65 {
                    // Mid-ground soft hills.
                    (0.35, 0.42, 0.50)
                } else {
                    // Near crisp high-contrast textured foreground.
                    let pat = if ((x / 3) + (y / 3)) % 2 == 0 {
                        0.28
                    } else {
                        0.06
                    };
                    (0.32 + pat, 0.22 + pat * 0.8, 0.12 + pat * 0.5)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let depth = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::Depth, 160);
        let min_v = *depth.alpha_r8.iter().min().unwrap();
        let max_v = *depth.alpha_r8.iter().max().unwrap();

        let top_avg = depth.alpha_r8[..(25 * w as usize)]
            .iter()
            .map(|&a| a as f32)
            .sum::<f32>()
            / (25 * w as usize) as f32;
        let bot_start = (h as usize - 25) * w as usize;
        let bot_avg = depth.alpha_r8[bot_start..]
            .iter()
            .map(|&a| a as f32)
            .sum::<f32>()
            / (25 * w as usize) as f32;

        // Distinct intermediate values confirm a continuous depth gradient, not binary.
        let mut seen = [false; 256];
        for &a in &depth.alpha_r8 {
            seen[a as usize] = true;
        }
        let unique_levels = seen.iter().filter(|&&b| b).count();

        assert!(
            max_v.saturating_sub(min_v) > 150,
            "expected wide depth range, got [{min_v}, {max_v}]"
        );
        assert!(
            unique_levels >= 30,
            "expected continuous depth levels (>= 30), got {unique_levels}"
        );
        assert!(
            bot_avg > top_avg + 90.0,
            "expected near foreground ({bot_avg:.1}) closer than distant sky ({top_avg:.1})"
        );
    }

    #[test]
    fn nlm_denoise_reduces_synthetic_noise_while_preserving_edge() {
        let w = 64u32;
        let h = 64u32;
        let mut rgba_f16 = vec![0u16; (w * h * 4) as usize];
        let one_f16 = f16::from_f32(1.0).to_bits();

        // Deterministic PRNG (xorshift32) for zero-mean synthetic sensor noise.
        let mut state = 0x1234_5678u32;
        let mut next_noise = || -> f32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let u = (state as f32) / (u32::MAX as f32); // [0, 1]
            (u - 0.5) * 0.12 // [-0.06, +0.06]
        };

        // Left half: base 0.15 + noise; Right half: base 0.75 + noise (sharp vertical step at x = 32).
        let mut noisy_luma = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let base = if x < w / 2 { 0.15 } else { 0.75 };
                let r = (base + next_noise()).max(0.0);
                let g = (base + next_noise()).max(0.0);
                let b = (base + next_noise()).max(0.0);
                let idx = (y * w + x) as usize;
                noisy_luma[idx] = (r + g + b) / 3.0;
                rgba_f16[idx * 4] = f16::from_f32(r).to_bits();
                rgba_f16[idx * 4 + 1] = f16::from_f32(g).to_bits();
                rgba_f16[idx * 4 + 2] = f16::from_f32(b).to_bits();
                rgba_f16[idx * 4 + 3] = one_f16;
            }
        }

        let input = DecodedImage {
            width: w,
            height: h,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata: PhotoMetadata {
                display_name: "NoisyStep.exr".to_owned(),
                width: w,
                height: h,
                decoder_backend: "synthetic".to_owned(),
                ..Default::default()
            },
        };

        let out = denoise_decoded_image(&input, 0.75);
        assert!(out.metadata.decoder_backend.contains("AI/NLM Denoised"));
        let DecodedPixels::LinearRec2020F16 { rgba_f16: out_rgba } = &out.pixels else {
            panic!("expected LinearRec2020F16 output");
        };

        let denoised_luma: Vec<f32> = (0..(w * h) as usize)
            .map(|i| {
                let r = f16::from_bits(out_rgba[i * 4]).to_f32();
                let g = f16::from_bits(out_rgba[i * 4 + 1]).to_f32();
                let b = f16::from_bits(out_rgba[i * 4 + 2]).to_f32();
                (r + g + b) / 3.0
            })
            .collect();

        let region_variance = |buf: &[f32], x0: usize, x1: usize, y0: usize, y1: usize| -> f32 {
            let mut vals = Vec::new();
            for y in y0..y1 {
                for x in x0..x1 {
                    vals.push(buf[y * w as usize + x]);
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32
        };

        // Measure variance inside the flat right region (well away from edge & borders).
        let var_before = region_variance(&noisy_luma, 38, 58, 8, 56);
        let var_after = region_variance(&denoised_luma, 38, 58, 8, 56);

        assert!(
            var_after < var_before * 0.5,
            "expected >50% variance reduction: before={var_before:.6}, after={var_after:.6}"
        );

        // Verify the sharp step edge across x=31 -> x=32 remains crisp (~0.60 jump).
        let mut left_edge = 0.0f32;
        let mut right_edge = 0.0f32;
        let mut rows = 0.0f32;
        for y in 8..56 {
            left_edge += denoised_luma[y * w as usize + 31];
            right_edge += denoised_luma[y * w as usize + 32];
            rows += 1.0;
        }
        let step_contrast = (right_edge - left_edge) / rows;
        assert!(
            step_contrast > 0.50,
            "expected sharp step edge (> 0.50), got {step_contrast:.3}"
        );

        // Cooperative cancellation before work begins returns AiError::Cancelled cleanly.
        let mgr = ModelManager::new(PathBuf::from("nonexistent_denoise_cancel_dir"));
        let cancel = std::sync::atomic::AtomicBool::new(true);
        let cancelled =
            denoise_decoded_image_with_models_progress(&input, 0.75, &mgr, &cancel, |_, _| {});
        assert!(matches!(cancelled, Err(AiError::Cancelled)));
    }

    #[test]
    fn model_manager_lists_expected_models() {
        assert_eq!(AiModelKind::ALL.len(), 9);
        assert!(AiModelKind::ALL.contains(&AiModelKind::HumanParsing));
        assert_eq!(
            AiModelKind::HumanParsing.label(),
            "AI Human / Clothes Parsing"
        );

        let std_catalog = ModelManager::catalog_for_tier(ModelTier::Standard);
        assert_eq!(std_catalog.len(), 9);
        assert_eq!(std_catalog, ModelManager::catalog());

        let std_filenames: Vec<&str> = std_catalog.iter().map(|s| s.filename.as_str()).collect();
        assert!(std_filenames.contains(&"birefnet_lite_fp16.onnx"));
        assert!(std_filenames.contains(&"segformer_b2_ade_fp16.onnx"));
        assert!(std_filenames.contains(&"depth_anything_v2_small_fp16.onnx"));
        assert!(std_filenames.contains(&"scunet_psnr.onnx"));
        assert!(std_filenames.contains(&"lama_512.onnx"));
        assert!(std_filenames.contains(&"mobile_sam_image_encoder.onnx"));
        assert!(std_filenames.contains(&"face_parsing_fp16.onnx"));
        assert!(std_filenames.contains(&"segformer_b2_clothes_fp16.onnx"));
        assert!(std_filenames.contains(&"realesrgan_x2_compact.onnx"));

        let cuda_catalog = ModelManager::catalog_for_tier(ModelTier::NvidiaCuda);
        assert_eq!(cuda_catalog.len(), 9);

        let cuda_filenames: Vec<&str> = cuda_catalog.iter().map(|s| s.filename.as_str()).collect();
        assert!(cuda_filenames.contains(&"ben2_fp16.onnx"));
        assert!(cuda_filenames.contains(&"segformer_b5_ade_fp16.onnx"));
        assert!(cuda_filenames.contains(&"depth_anything_v2_base_fp16.onnx"));
        assert!(cuda_filenames.contains(&"nafnet_sidd_w64.onnx"));
        assert!(cuda_filenames.contains(&"lama_big_fp16.onnx"));
        assert!(cuda_filenames.contains(&"mobile_sam_image_encoder.onnx"));
        assert!(cuda_filenames.contains(&"face_parsing_fp16.onnx"));
        assert!(cuda_filenames.contains(&"segformer_b2_clothes_fp16.onnx"));
        assert!(cuda_filenames.contains(&"realesrgan_x2_fp16.onnx"));

        for tier in ModelTier::ALL {
            assert!(!tier.label().is_empty());
            assert!(!tier.short_label().is_empty());
            for spec in ModelManager::catalog_for_tier(tier) {
                assert_eq!(spec.tier, tier);
                assert!(
                    spec.download_url.starts_with("https://huggingface.co/"),
                    "expected Hugging Face URL, got {}",
                    spec.download_url
                );
                assert!(spec.input_width > 0 && spec.input_height > 0);
                assert!(spec.recommended_tile_size > 0);
                assert!(!spec.license.is_empty());
                if spec.kind == AiModelKind::ObjectSelect {
                    let companions = spec.companion_downloads();
                    assert_eq!(companions.len(), 1);
                    assert_eq!(companions[0].0, "sam_mask_decoder_single.onnx");
                    assert!(companions[0].1.starts_with("https://huggingface.co/"));
                } else {
                    assert!(spec.companion_downloads().is_empty());
                }
            }
        }

        // Verify tier-specific normalizations & tile sizes.
        assert_eq!(
            ModelManager::spec_for_tier(AiModelKind::SubjectSegmentation, ModelTier::Standard)
                .normalization,
            InputNormalization::ImageNet
        );
        assert_eq!(
            ModelManager::spec_for_tier(AiModelKind::SubjectSegmentation, ModelTier::NvidiaCuda)
                .normalization,
            InputNormalization::ImageNet
        );
        assert_eq!(
            ModelManager::spec_for_tier(AiModelKind::SkySegmentation, ModelTier::NvidiaCuda)
                .input_width,
            640
        );
        assert_eq!(
            ModelManager::spec_for_tier(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda)
                .recommended_tile_size,
            512
        );

        let tmp_dir = PathBuf::from("nonexistent_rawr_models_test_dir_12345");
        let mgr = ModelManager::new(tmp_dir.clone()).with_preferred_tier(ModelTier::NvidiaCuda);
        assert_eq!(mgr.preferred_tier, ModelTier::NvidiaCuda);
        for kind in AiModelKind::ALL {
            assert!(!mgr.is_installed(kind));
            assert_eq!(mgr.installed_size_bytes(kind), None);
            assert_eq!(mgr.resolve_installed(kind), None);
            let p = mgr.model_path(kind);
            assert!(p.starts_with(&tmp_dir));
            assert_eq!(p.extension().and_then(|e| e.to_str()), Some("onnx"));
        }

        // Verify companion file requirement & cleanup for MobileSAM ObjectSelect + legacy fallback resolution.
        let unique = format!(
            "rawr_ai_companion_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        let models_dir = root.join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let test_mgr = ModelManager::new(models_dir.clone());

        let enc_path = models_dir.join("mobile_sam_image_encoder.onnx");
        let dec_path = models_dir.join("sam_mask_decoder_single.onnx");
        std::fs::write(&enc_path, b"encoder-bytes-12345").unwrap();
        // Encoder alone is NOT considered installed until companion decoder is present.
        assert!(!test_mgr.is_installed(AiModelKind::ObjectSelect));
        assert_eq!(test_mgr.resolve_installed(AiModelKind::ObjectSelect), None);

        std::fs::write(&dec_path, b"decoder-bytes-67890").unwrap();
        assert!(test_mgr.is_installed(AiModelKind::ObjectSelect));
        assert_eq!(
            test_mgr.installed_size_bytes(AiModelKind::ObjectSelect),
            Some((b"encoder-bytes-12345".len() + b"decoder-bytes-67890".len()) as u64)
        );
        assert!(
            test_mgr
                .resolve_installed(AiModelKind::ObjectSelect)
                .is_some()
        );
        test_mgr.delete_model(AiModelKind::ObjectSelect).unwrap();
        assert!(!enc_path.exists());
        assert!(!dec_path.exists());
        assert!(!test_mgr.is_installed(AiModelKind::ObjectSelect));

        // Legacy on-disk weights still resolve with their original normalization.
        let legacy_rmbg = models_dir.join("rmbg_1_4_quant.onnx");
        std::fs::write(&legacy_rmbg, b"legacy-rmbg-weights").unwrap();
        let (legacy_spec, legacy_path) = test_mgr
            .resolve_installed(AiModelKind::SubjectSegmentation)
            .expect("legacy rmbg_1_4_quant.onnx should resolve");
        assert_eq!(legacy_path, legacy_rmbg);
        assert_eq!(legacy_spec.normalization, InputNormalization::ZeroCentered);

        let _ = std::fs::remove_dir_all(&root);

        let provider = AiExecutionProvider::recommended_for_host();
        assert!(!provider.label().is_empty());
        assert_eq!(
            AiExecutionProvider::TensorRtRtx.label(),
            "TensorRT-RTX (GPU)"
        );
    }

    #[test]
    fn model_manager_import_delete_and_fallback() {
        let unique = format!(
            "rawr_ai_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        let models_dir = root.join("models");
        let source_file = root.join("custom_sky.onnx");
        std::fs::create_dir_all(&root).unwrap();
        // Write dummy non-empty bytes (valid for import, invalid ONNX to verify graceful fallback).
        std::fs::write(&source_file, b"not-a-real-onnx-protobuf-payload-123456").unwrap();

        let mgr = ModelManager::new(models_dir.clone());
        assert!(!mgr.is_installed(AiModelKind::SkySegmentation));

        // Empty file should be rejected by import_local_model.
        let empty_file = root.join("empty.onnx");
        std::fs::write(&empty_file, b"").unwrap();
        assert!(matches!(
            mgr.import_local_model(AiModelKind::SkySegmentation, &empty_file),
            Err(AiError::InvalidModel(_))
        ));

        // Valid non-empty file imports cleanly.
        let installed = mgr
            .import_local_model(AiModelKind::SkySegmentation, &source_file)
            .unwrap();
        assert!(mgr.is_installed(AiModelKind::SkySegmentation));
        assert_eq!(installed, mgr.model_path(AiModelKind::SkySegmentation));
        assert_eq!(
            mgr.installed_size_bytes(AiModelKind::SkySegmentation),
            Some(b"not-a-real-onnx-protobuf-payload-123456".len() as u64)
        );

        // Cross-tier resolution falls back to installed Standard model when preferred_tier is NvidiaCuda.
        let cuda_mgr = mgr.clone().with_preferred_tier(ModelTier::NvidiaCuda);
        assert!(!cuda_mgr.is_installed(AiModelKind::SkySegmentation));
        let (resolved_spec, resolved_path) = cuda_mgr
            .resolve_installed(AiModelKind::SkySegmentation)
            .expect("should resolve Standard tier fallback");
        assert_eq!(resolved_spec.tier, ModelTier::Standard);
        assert_eq!(resolved_path, installed);

        // Installing the NvidiaCuda tier takes priority over Standard.
        let cuda_installed = cuda_mgr
            .import_local_model_for_tier(
                AiModelKind::SkySegmentation,
                ModelTier::NvidiaCuda,
                &source_file,
            )
            .unwrap();
        let (pref_spec, pref_path) = cuda_mgr
            .resolve_installed(AiModelKind::SkySegmentation)
            .expect("should resolve preferred NvidiaCuda tier");
        assert_eq!(pref_spec.tier, ModelTier::NvidiaCuda);
        assert_eq!(pref_path, cuda_installed);
        cuda_mgr
            .delete_model_for_tier(AiModelKind::SkySegmentation, ModelTier::NvidiaCuda)
            .unwrap();

        // Pre-cancelled download returns AiError::Cancelled without touching network.
        let cancel = std::sync::atomic::AtomicBool::new(true);
        let dl = mgr.download_model(AiModelKind::DepthEstimation, &cancel, |_| {});
        assert!(matches!(dl, Err(AiError::Cancelled)));

        // Calling generate_semantic_mask_with_models with invalid ONNX weights gracefully
        // falls back to the built-in CV engine instead of panicking.
        let w = 64u32;
        let h = 48u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            let is_sky = y < h / 2;
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(if is_sky { 0.45 } else { 0.12 });
                rgba16[idx + 1] = to_u16(if is_sky { 0.65 } else { 0.14 });
                rgba16[idx + 2] = to_u16(if is_sky { 0.92 } else { 0.09 });
                rgba16[idx + 3] = 65535;
            }
        }
        let mask_corrupt_fallback =
            generate_semantic_mask_with_models(&rgba16, w, h, AiMaskTarget::Sky, 64, &mgr);
        assert_eq!(mask_corrupt_fallback.width, w);
        assert_eq!(mask_corrupt_fallback.height, h);
        assert!(mask_corrupt_fallback.engine_label.contains("Offline"));

        // Delete removes file cleanly and falls back when uninstalled.
        mgr.delete_model(AiModelKind::SkySegmentation).unwrap();
        assert!(!mgr.is_installed(AiModelKind::SkySegmentation));
        assert_eq!(mgr.installed_size_bytes(AiModelKind::SkySegmentation), None);

        let mask_uninstalled =
            generate_semantic_mask_with_models(&rgba16, w, h, AiMaskTarget::Sky, 64, &mgr);
        assert!(mask_uninstalled.engine_label.contains("Offline"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "onnx")]
    fn encode_varint(out: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut byte = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if val == 0 {
                break;
            }
        }
    }

    #[cfg(feature = "onnx")]
    fn pb_varint(out: &mut Vec<u8>, field_num: u32, val: u64) {
        encode_varint(out, (field_num as u64) << 3);
        encode_varint(out, val);
    }

    #[cfg(feature = "onnx")]
    fn pb_bytes(out: &mut Vec<u8>, field_num: u32, data: &[u8]) {
        encode_varint(out, ((field_num as u64) << 3) | 2);
        encode_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    /// Builds a valid minimal ONNX ModelProto (IR v7, opset 13) executing `y = Sigmoid(x)`
    /// with the specified `elem_type` (`1` = `FLOAT`, `10` = `FLOAT16`) and `dims`.
    #[cfg(feature = "onnx")]
    fn build_minimal_sigmoid_onnx_model_typed(elem_type: u64, dims: &[u64]) -> Vec<u8> {
        let make_value_info = |name: &str, dims: &[u64]| -> Vec<u8> {
            let mut shape = Vec::new();
            for &d in dims {
                let mut dim = Vec::new();
                pb_varint(&mut dim, 1, d); // Dimension.dim_value = d
                pb_bytes(&mut shape, 1, &dim); // TensorShapeProto.dim
            }
            let mut tensor_type = Vec::new();
            pb_varint(&mut tensor_type, 1, elem_type); // TensorProto.DataType
            pb_bytes(&mut tensor_type, 2, &shape); // TypeProto.Tensor.shape

            let mut type_proto = Vec::new();
            pb_bytes(&mut type_proto, 1, &tensor_type); // TypeProto.tensor_type

            let mut vi = Vec::new();
            pb_bytes(&mut vi, 1, name.as_bytes()); // ValueInfoProto.name
            pb_bytes(&mut vi, 2, &type_proto); // ValueInfoProto.type
            vi
        };

        // NodeProto: input=["x"], output=["y"], op_type="Sigmoid"
        let mut node = Vec::new();
        pb_bytes(&mut node, 1, b"x");
        pb_bytes(&mut node, 2, b"y");
        pb_bytes(&mut node, 4, b"Sigmoid");

        // GraphProto
        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &node); // graph.node
        pb_bytes(&mut graph, 2, b"sigmoid_graph"); // graph.name
        pb_bytes(&mut graph, 11, &make_value_info("x", dims)); // graph.input
        pb_bytes(&mut graph, 12, &make_value_info("y", dims)); // graph.output

        // OperatorSetIdProto: domain="", version=13
        let mut opset = Vec::new();
        pb_varint(&mut opset, 2, 13);

        // ModelProto: ir_version=7, producer_name="rawr-ai-test", graph, opset_import
        let mut model = Vec::new();
        pb_varint(&mut model, 1, 7);
        pb_bytes(&mut model, 2, b"rawr-ai-test");
        pb_bytes(&mut model, 7, &graph);
        pb_bytes(&mut model, 8, &opset);
        model
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn onnx_runtime_executes_minimal_in_memory_graph() {
        let model_bytes = build_minimal_sigmoid_onnx_model_typed(1, &[1, 1, 4, 4]);
        let (mut session, active_provider) = onnx_engine::build_session_from_memory(&model_bytes)
            .expect("failed to build ONNX session from in-memory protobuf");
        assert!(!onnx_engine::session_expects_fp16_input(&session));

        println!(
            "ONNX Runtime executed minimal FP32 Sigmoid graph on provider: {}",
            active_provider.label()
        );

        let input_vals: Vec<f32> = (-8..8).map(|i| i as f32 * 0.5).collect();
        let input_tensor = onnx_engine::create_input_tensor_for_session(
            &session,
            [1, 1, 4, 4],
            input_vals.clone(),
        )
        .expect("failed to construct FP32 input tensor");

        let outputs = session
            .run(ort::inputs![input_tensor])
            .expect("ONNX session inference failed");
        assert_eq!(outputs.len(), 1);

        let (shape, out_vals) = onnx_engine::extract_tensor_as_f32(&outputs[0])
            .expect("failed to extract output float32 tensor");
        assert_eq!(shape, vec![1, 1, 4, 4]);
        assert_eq!(out_vals.len(), 16);

        // CoreML (Apple Neural Engine / Metal GPU) evaluates ops in FP16 internally
        // even for FP32 graphs, so allow FP16 tolerance on CoreML while keeping 1e-5 elsewhere.
        let tol = if active_provider == AiExecutionProvider::CoreML {
            2e-3
        } else {
            1e-5
        };

        for (i, (&x, &y)) in input_vals.iter().zip(out_vals.iter()).enumerate() {
            let expected = 1.0 / (1.0 + (-x).exp());
            assert!(
                (y - expected).abs() < tol,
                "element {i} mismatch for x={x}: got {y}, expected {expected} (tol={tol})"
            );
        }
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn onnx_runtime_executes_fp16_in_memory_graph() {
        // TensorProto::DataType::FLOAT16 = 10
        let model_bytes = build_minimal_sigmoid_onnx_model_typed(10, &[1, 3, 4, 4]);
        let (mut session, active_provider) = onnx_engine::build_session_from_memory(&model_bytes)
            .expect("failed to build FP16 ONNX session from in-memory protobuf");
        assert!(
            onnx_engine::session_expects_fp16_input(&session),
            "expected session to advertise Float16 input tensor"
        );

        println!(
            "ONNX Runtime executed minimal FP16 Sigmoid graph on provider: {}",
            active_provider.label()
        );

        let input_vals: Vec<f32> = (0..48).map(|i| (i as f32 - 24.0) * 0.125).collect();
        let input_tensor = onnx_engine::create_input_tensor_for_session(
            &session,
            [1, 3, 4, 4],
            input_vals.clone(),
        )
        .expect("failed to construct FP16 input tensor");

        let outputs = session
            .run(ort::inputs![input_tensor])
            .expect("ONNX FP16 session inference failed");
        assert_eq!(outputs.len(), 1);

        let (shape, out_vals) = onnx_engine::extract_tensor_as_f32(&outputs[0])
            .expect("failed to extract output float16 tensor as f32");
        assert_eq!(shape, vec![1, 3, 4, 4]);
        assert_eq!(out_vals.len(), 48);

        for (i, (&x, &y)) in input_vals.iter().zip(out_vals.iter()).enumerate() {
            let expected = 1.0 / (1.0 + (-x).exp());
            assert!(
                (y - expected).abs() < 2e-3,
                "FP16 element {i} mismatch for x={x}: got {y}, expected {expected}"
            );
        }
    }

    #[test]
    fn inpaint_object_removal_erases_bright_bar_smoothly() {
        let w = 96u32;
        let h = 64u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        let mut mask_r8 = vec![0u8; (w * h) as usize];

        // Smooth blue-gray horizontal gradient background with a bright white synthetic bar in center.
        for y in 0..h {
            let v = y as f32 / (h - 1) as f32;
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let bg_r = 0.18 + 0.14 * u;
                let bg_g = 0.24 + 0.10 * v;
                let bg_b = 0.34 + 0.08 * u;

                let in_bar = (42..54).contains(&x) && (18..46).contains(&y);
                let (r, g, b) = if in_bar {
                    mask_r8[(y * w + x) as usize] = 255;
                    (0.98, 0.96, 0.94)
                } else {
                    (bg_r, bg_g, bg_b)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mgr = ModelManager::new(PathBuf::from("nonexistent_inpaint_models_dir"));
        let res = inpaint_object_removal(&rgba16, w, h, &mask_r8, w, h, &mgr);
        assert_eq!(res.width, w);
        assert_eq!(res.height, h);
        assert_eq!(res.rgba16_srgb.len(), rgba16.len());
        assert!(res.engine_label.contains("Inpaint"));

        // Verify the bright bar interior now matches the surrounding gradient closely.
        let mut max_err = 0.0f32;
        let mut mean_err = 0.0f32;
        let mut count = 0.0f32;
        for y in 20..44 {
            let v = y as f32 / (h - 1) as f32;
            for x in 44..52 {
                let u = x as f32 / (w - 1) as f32;
                let bg = [0.18 + 0.14 * u, 0.24 + 0.10 * v, 0.34 + 0.08 * u];
                let idx = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    let out_v = res.rgba16_srgb[idx + c] as f32 / 65535.0;
                    let err = (out_v - bg[c]).abs();
                    max_err = max_err.max(err);
                    mean_err += err;
                    count += 1.0;
                }
            }
        }
        mean_err /= count;
        assert!(
            mean_err < 0.05 && max_err < 0.12,
            "expected smooth bar removal: mean_err={mean_err:.4}, max_err={max_err:.4}"
        );

        // Distant unmasked pixel must remain bit-exact.
        let corner_idx = (2 * w + 2) as usize * 4;
        assert_eq!(
            &res.rgba16_srgb[corner_idx..corner_idx + 4],
            &rgba16[corner_idx..corner_idx + 4]
        );
    }

    #[test]
    fn object_box_mask_isolates_colored_rectangle_inside_box() {
        let w = 128u32;
        let h = 128u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        // Cool slate background with a crisp vibrant crimson rectangle inside [0.30..0.70, 0.28..0.72].
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let in_rect = (0.30..=0.70).contains(&u) && (0.28..=0.72).contains(&v);
                let (r, g, b) = if in_rect {
                    (0.88, 0.16, 0.18)
                } else {
                    (0.20, 0.32, 0.45)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mgr = ModelManager::new(PathBuf::from("nonexistent_obj_models_dir"));
        // Draw slightly loose user box around the rectangle.
        let mask = generate_object_box_mask(&rgba16, w, h, [0.22, 0.20, 0.78, 0.80], 128, &mgr);
        assert_eq!(mask.width, w);
        assert_eq!(mask.height, h);

        let mut inside_sum = 0.0f32;
        let mut inside_cnt = 0.0f32;
        let mut outside_sum = 0.0f32;
        let mut outside_cnt = 0.0f32;

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let a = mask.alpha_r8[(y * w + x) as usize] as f32;
                if (0.34..=0.66).contains(&u) && (0.32..=0.68).contains(&v) {
                    inside_sum += a;
                    inside_cnt += 1.0;
                } else if u < 0.20 || u > 0.80 || v < 0.18 || v > 0.82 {
                    outside_sum += a;
                    outside_cnt += 1.0;
                }
            }
        }

        let inside_avg = inside_sum / inside_cnt;
        let outside_avg = outside_sum / outside_cnt;
        assert!(
            inside_avg > 180.0,
            "expected colored rectangle core alpha > 180, got {inside_avg:.1}"
        );
        assert!(
            outside_avg < 15.0,
            "expected outside-box alpha < 15, got {outside_avg:.1}"
        );
    }

    #[test]
    fn people_part_masks_cover_all_ten_variants_cleanly() {
        let w = 120u32;
        let h = 160u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        // Synthetic studio portrait: neutral gray backdrop, hair crown, skin face oval,
        // eyebrows, eyes with white sclera + dark iris, smiling red lips + bright white teeth,
        // neck/body skin, and navy torso clothes.
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let dx_face = (u - 0.50) / 0.16;
                let dy_face = (v - 0.34) / 0.18;
                let in_face = dx_face * dx_face + dy_face * dy_face <= 1.0;

                let dx_hair = (u - 0.50) / 0.22;
                let dy_hair = (v - 0.24) / 0.18;
                let in_hair = dx_hair * dx_hair + dy_hair * dy_hair <= 1.0 && !in_face && v < 0.38;

                let in_left_brow =
                    ((u - 0.44) / 0.040).powi(2) + ((v - 0.275) / 0.012).powi(2) <= 1.0;
                let in_right_brow =
                    ((u - 0.56) / 0.040).powi(2) + ((v - 0.275) / 0.012).powi(2) <= 1.0;

                let in_left_eye =
                    ((u - 0.44) / 0.036).powi(2) + ((v - 0.31) / 0.018).powi(2) <= 1.0;
                let in_right_eye =
                    ((u - 0.56) / 0.036).powi(2) + ((v - 0.31) / 0.018).powi(2) <= 1.0;
                let in_left_iris =
                    ((u - 0.44) / 0.014).powi(2) + ((v - 0.31) / 0.012).powi(2) <= 1.0;
                let in_right_iris =
                    ((u - 0.56) / 0.014).powi(2) + ((v - 0.31) / 0.012).powi(2) <= 1.0;

                let in_teeth = ((u - 0.50) / 0.036).powi(2) + ((v - 0.42) / 0.011).powi(2) <= 1.0;
                let in_lips =
                    ((u - 0.50) / 0.055).powi(2) + ((v - 0.42) / 0.024).powi(2) <= 1.0 && !in_teeth;
                let in_beard = ((u - 0.50) / 0.11).powi(2) + ((v - 0.475) / 0.045).powi(2) <= 1.0
                    && !in_lips
                    && !in_teeth
                    && v > 0.43;
                let in_neck = (0.44..=0.56).contains(&u) && (0.50..=0.60).contains(&v);
                let in_clothes = (0.24..=0.76).contains(&u) && v >= 0.58 && !in_neck;

                let (r, g, b) = if in_left_iris || in_right_iris {
                    (0.10, 0.14, 0.20)
                } else if in_left_eye || in_right_eye {
                    (0.92, 0.91, 0.90)
                } else if in_left_brow || in_right_brow {
                    (0.14, 0.10, 0.08)
                } else if in_teeth {
                    (0.92, 0.90, 0.84)
                } else if in_lips {
                    (0.76, 0.22, 0.24)
                } else if in_beard {
                    (0.18, 0.14, 0.11)
                } else if in_face || in_neck {
                    (0.84, 0.64, 0.52)
                } else if in_hair {
                    (0.14, 0.10, 0.08)
                } else if in_clothes {
                    (0.14, 0.24, 0.46)
                } else {
                    (0.62, 0.64, 0.66)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mgr = ModelManager::new(PathBuf::from("nonexistent_people_models_dir"));
        assert_eq!(PeopleMaskPart::ALL.len(), 12);
        let batch = generate_people_parts_batch(&rgba16, w, h, &PeopleMaskPart::ALL, 128, &mgr);
        assert_eq!(batch.len(), PeopleMaskPart::ALL.len());
        for (part, mask) in &batch {
            assert!(!part.label().is_empty());
            assert!(mask.width > 0 && mask.height > 0);
            assert_eq!(mask.alpha_r8.len(), (mask.width * mask.height) as usize);
            let max_a = *mask.alpha_r8.iter().max().unwrap();
            let min_a = *mask.alpha_r8.iter().min().unwrap();
            assert!(
                max_a > 50 && min_a < 40,
                "expected valid localized soft mask for {:?}, got min={min_a}, max={max_a}",
                part
            );
        }

        // Verify single-part API matches batch API output.
        let single_face =
            generate_people_part_mask(&rgba16, w, h, PeopleMaskPart::FaceSkin, 128, &mgr);
        assert_eq!(single_face.alpha_r8, batch[1].1.alpha_r8);

        // Verify union_generated_masks merges FaceSkin + BodySkin via max.
        let combined = union_generated_masks(&[&batch[1].1, &batch[2].1], "Face + Body Skin");
        assert_eq!(combined.width, batch[1].1.width);
        assert_eq!(combined.height, batch[1].1.height);
        for i in 0..combined.alpha_r8.len() {
            assert_eq!(
                combined.alpha_r8[i],
                batch[1].1.alpha_r8[i].max(batch[2].1.alpha_r8[i])
            );
        }

        // Verify Under-Eyes mask lands below eyes inside face skin.
        let eyes_m = &batch
            .iter()
            .find(|(p, _)| *p == PeopleMaskPart::Eyes)
            .unwrap()
            .1;
        let face_m = &batch
            .iter()
            .find(|(p, _)| *p == PeopleMaskPart::FaceSkin)
            .unwrap()
            .1;
        let under_eyes = generate_under_eyes_mask(&rgba16, w, h, eyes_m, face_m);
        assert!(
            *under_eyes.alpha_r8.iter().max().unwrap() > 40,
            "under-eyes mask should activate beneath eyes inside face skin"
        );
    }

    #[test]
    fn detect_portrait_people_and_blemish_spots_work_on_synthetic_portraits() {
        // 1. Two-person group portrait -> detects 2 separate people sorted left-to-right.
        let w = 240u32;
        let h = 160u32;
        let mut group = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let p1 = ((u - 0.28) / 0.10).powi(2) + ((v - 0.34) / 0.16).powi(2) <= 1.0;
                let p2 = ((u - 0.72) / 0.10).powi(2) + ((v - 0.34) / 0.16).powi(2) <= 1.0;
                let (r, g, b) = if p1 || p2 {
                    (0.84, 0.64, 0.52)
                } else {
                    (0.22, 0.25, 0.30)
                };
                let idx = ((y * w + x) * 4) as usize;
                group[idx] = to_u16(r);
                group[idx + 1] = to_u16(g);
                group[idx + 2] = to_u16(b);
                group[idx + 3] = 65535;
            }
        }
        let mgr = ModelManager::new(PathBuf::from("nonexistent_people_models_dir"));
        let people = detect_portrait_people(&group, w, h, &mgr);
        assert!(
            people.len() >= 2,
            "expected at least 2 detected people in group portrait, got {}",
            people.len()
        );
        assert!(people[0].face_box_uv[0] < people[1].face_box_uv[0]);
        assert_eq!(people[0].thumb_rgba8.len(), (48 * 48 * 4) as usize);

        // Per-person targeting isolates Person 1 (left) without grabbing Person 2 (right).
        let p1_masks = generate_people_parts_batch_for_person(
            &group,
            w,
            h,
            &[PeopleMaskPart::FaceSkin],
            Some(people[0].face_box_uv),
            128,
            &mgr,
        );
        let p1 = &p1_masks[0].1;
        let mw = p1.width as usize;
        let mh = p1.height as usize;
        let left_val = p1.alpha_r8[(mh / 3) * mw + (mw * 28 / 100)];
        let right_val = p1.alpha_r8[(mh / 3) * mw + (mw * 72 / 100)];
        assert!(
            left_val > 120 && right_val < 30,
            "Person 1 mask must isolate left face only: left={left_val}, right={right_val}"
        );

        // 2. Automatic discrete blemish spot detection on clean face skin with 1 prominent red spot.
        let bw = 192u32;
        let bh = 192u32;
        let mut blemish_img = vec![0u16; (bw * bh * 4) as usize];
        for y in 0..bh {
            for x in 0..bw {
                let dx = x as f32 - 96.0;
                let dy = y as f32 - 96.0;
                let in_spot = dx * dx + dy * dy <= 16.0;
                let (r, g, b) = if in_spot {
                    (0.72, 0.24, 0.20)
                } else {
                    (0.84, 0.64, 0.52)
                };
                let idx = ((y * bw + x) * 4) as usize;
                blemish_img[idx] = to_u16(r);
                blemish_img[idx + 1] = to_u16(g);
                blemish_img[idx + 2] = to_u16(b);
                blemish_img[idx + 3] = 65535;
            }
        }
        let full_face = GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 96,
            height: 96,
            alpha_r8: vec![255u8; 96 * 96],
            engine_label: "test".to_owned(),
            elapsed_ms: 0.0,
        };
        let spots = detect_face_blemish_spots(&blemish_img, bw, bh, &full_face, 8);
        assert!(
            !spots.is_empty(),
            "expected at least 1 detected blemish SpotPatch"
        );
        let dist_to_center =
            ((spots[0].target[0] - 0.5).powi(2) + (spots[0].target[1] - 0.5).powi(2)).sqrt();
        assert!(
            dist_to_center < 0.06,
            "top detected blemish should land near (0.5, 0.5), got {:?}",
            spots[0].target
        );
        assert!(spots[0].is_heal);
    }

    #[test]
    fn closed_mouth_portrait_suppresses_teeth_mask_coverage() {
        let w = 96u32;
        let h = 128u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let in_face = ((u - 0.50) / 0.16).powi(2) + ((v - 0.34) / 0.18).powi(2) <= 1.0;
                let in_lips = ((u - 0.50) / 0.055).powi(2) + ((v - 0.42) / 0.020).powi(2) <= 1.0;
                let (r, g, b) = if in_lips {
                    (0.74, 0.24, 0.26)
                } else if in_face {
                    (0.84, 0.64, 0.52)
                } else {
                    (0.50, 0.52, 0.54)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }
        let mgr = ModelManager::new(PathBuf::from("nonexistent_people_models_dir"));
        let teeth = generate_people_part_mask(&rgba16, w, h, PeopleMaskPart::Teeth, 128, &mgr);
        let cov = mask_coverage_fraction(&teeth.alpha_r8, 32);
        assert!(
            cov < 0.001,
            "closed red lips should produce negligible Teeth coverage, got {cov:.5}"
        );
    }

    #[test]
    fn super_resolution_2x_doubles_dimensions_and_preserves_hdr_range() {
        let w = 48u32;
        let h = 32u32;
        let mut rgba_f16 = vec![0u16; (w * h * 4) as usize];
        let one_f16 = f16::from_f32(1.0).to_bits();

        // Scene-linear HDR gradient with specular highlight > 2.5 and crisp step edge.
        for y in 0..h {
            for x in 0..w {
                let (r, g, b) = if x < w / 2 {
                    (0.12, 0.18, 0.24)
                } else if x > (w * 3) / 4 && y < h / 2 {
                    (2.8, 2.4, 1.9)
                } else {
                    (0.65, 0.52, 0.40)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba_f16[idx] = f16::from_f32(r).to_bits();
                rgba_f16[idx + 1] = f16::from_f32(g).to_bits();
                rgba_f16[idx + 2] = f16::from_f32(b).to_bits();
                rgba_f16[idx + 3] = one_f16;
            }
        }

        let input = DecodedImage {
            width: w,
            height: h,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata: PhotoMetadata {
                display_name: "HDRTest.dng".to_owned(),
                width: w,
                height: h,
                decoder_backend: "synthetic".to_owned(),
                ..Default::default()
            },
        };

        let mgr = ModelManager::new(PathBuf::from("nonexistent_sr_models_dir"));
        let (out, engine_label) = super_resolution_2x(&input, &mgr).expect("SR 2x failed");
        assert_eq!(out.width, w * 2);
        assert_eq!(out.height, h * 2);
        assert_eq!(out.metadata.width, w * 2);
        assert_eq!(out.metadata.height, h * 2);
        assert!(out.metadata.display_name.ends_with("_SR2x"));
        assert!(out.metadata.decoder_backend.contains(&engine_label));

        let DecodedPixels::LinearRec2020F16 { rgba_f16: out_buf } = &out.pixels else {
            panic!("expected LinearRec2020F16 output");
        };
        assert_eq!(out_buf.len(), (w * 2 * h * 2 * 4) as usize);

        let mut max_r = 0.0f32;
        let mut min_r = f32::INFINITY;
        for chunk in out_buf.as_chunks::<4>().0 {
            let r = f16::from_bits(chunk[0]).to_f32();
            assert!(r.is_finite() && r >= 0.0);
            max_r = max_r.max(r);
            min_r = min_r.min(r);
        }
        assert!(
            max_r > 2.5 && min_r < 0.2,
            "expected preserved HDR dynamic range [~0.12, ~2.8], got [{min_r:.3}, {max_r:.3}]"
        );

        // Also verify RawMosaic input path works seamlessly.
        let raw = generate_synthetic_bayer_raw(64, 48);
        let (raw_sr, _) = super_resolution_2x(&raw, &mgr).expect("RawMosaic SR 2x failed");
        assert_eq!(raw_sr.width, raw.width * 2);
        assert_eq!(raw_sr.height, raw.height * 2);
        assert!(matches!(
            raw_sr.pixels,
            DecodedPixels::LinearRec2020F16 { .. }
        ));
    }

    #[test]
    fn culling_focus_duplicates_and_face_clustering_work() {
        // 1. Focus score: sharp checkerboard vs Gaussian-blurred copy.
        let w = 96u32;
        let h = 96u32;
        let mut sharp = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if ((x / 4) + (y / 4)) % 2 == 0 {
                    245
                } else {
                    15
                };
                let idx = ((y * w + x) * 3) as usize;
                sharp[idx] = v;
                sharp[idx + 1] = v;
                sharp[idx + 2] = v;
            }
        }

        // Apply multi-pass 5x5 box blur to approximate a strong Gaussian blur.
        let mut blurred = sharp.clone();
        for _ in 0..4 {
            let src = blurred.clone();
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let mut sum = [0u32; 3];
                    let mut cnt = 0u32;
                    for dy in -2isize..=2 {
                        let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                        for dx in -2isize..=2 {
                            let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                            let s_idx = (sy * w as usize + sx) * 3;
                            sum[0] += src[s_idx] as u32;
                            sum[1] += src[s_idx + 1] as u32;
                            sum[2] += src[s_idx + 2] as u32;
                            cnt += 1;
                        }
                    }
                    let d_idx = (y * w as usize + x) * 3;
                    blurred[d_idx] = (sum[0] / cnt) as u8;
                    blurred[d_idx + 1] = (sum[1] / cnt) as u8;
                    blurred[d_idx + 2] = (sum[2] / cnt) as u8;
                }
            }
        }

        let q_sharp = evaluate_photo_quality(&sharp, w, h);
        let q_blur = evaluate_photo_quality(&blurred, w, h);
        assert!(
            q_sharp.focus_score > q_blur.focus_score + 35.0,
            "expected sharp ({:.1}) >> blurred ({:.1})",
            q_sharp.focus_score,
            q_blur.focus_score
        );
        assert!(!q_sharp.is_blurry);
        assert!(q_blur.is_blurry);

        // 2. Perceptual dHash & visual duplicate grouping.
        let mut grad_a = vec![0u8; (64 * 64 * 3) as usize];
        let mut grad_a_near = vec![0u8; (64 * 64 * 3) as usize];
        let mut grad_b = vec![0u8; (64 * 64 * 3) as usize];
        for y in 0..64usize {
            for x in 0..64usize {
                let idx = (y * 64 + x) * 3;
                let va = ((x * 4).min(255)) as u8;
                let va2 = va.saturating_add(3);
                // Reversed diagonal pattern for a completely distinct scene.
                let vb = (255usize.saturating_sub(x * 4)).min(255) as u8;
                grad_a[idx..idx + 3].copy_from_slice(&[va, va, va]);
                grad_a_near[idx..idx + 3].copy_from_slice(&[va2, va2, va2]);
                grad_b[idx..idx + 3].copy_from_slice(&[vb, vb, vb]);
            }
        }
        let ha = compute_dhash64(&grad_a, 64, 64);
        let ha_near = compute_dhash64(&grad_a_near, 64, 64);
        let hb = compute_dhash64(&grad_b, 64, 64);
        assert!(hamming_distance(ha, ha_near) <= 4);
        assert!(hamming_distance(ha, hb) >= 24);

        let groups = group_visual_duplicates(
            &[
                (PathBuf::from("a1.arw"), ha),
                (PathBuf::from("distinct.arw"), hb),
                (PathBuf::from("a2.arw"), ha_near),
            ],
            6,
        );
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 2);
        assert!(groups[0].contains(&PathBuf::from("a1.arw")));
        assert!(groups[0].contains(&PathBuf::from("a2.arw")));

        // 3. Synthetic portrait face detection + person clustering.
        let make_portrait = |skin_rgb: [u8; 3], shift_x: f32| -> Vec<u8> {
            let pw = 120usize;
            let ph = 120usize;
            let mut buf = vec![0u8; pw * ph * 3];
            for y in 0..ph {
                let v = y as f32 / ph as f32;
                for x in 0..pw {
                    let u = x as f32 / pw as f32;
                    let cx = 0.50 + shift_x;
                    let cy = 0.45;
                    let dx = (u - cx) / 0.18;
                    let dy = (v - cy) / 0.24;
                    let in_face = dx * dx + dy * dy <= 1.0;
                    let in_eye_l = ((u - (cx - 0.065)) / 0.025).powi(2)
                        + ((v - (cy - 0.05)) / 0.018).powi(2)
                        <= 1.0;
                    let in_eye_r = ((u - (cx + 0.065)) / 0.025).powi(2)
                        + ((v - (cy - 0.05)) / 0.018).powi(2)
                        <= 1.0;
                    let in_mouth =
                        ((u - cx) / 0.06).powi(2) + ((v - (cy + 0.11)) / 0.022).powi(2) <= 1.0;

                    let px = if in_eye_l || in_eye_r {
                        [24, 24, 28]
                    } else if in_mouth {
                        [185, 55, 60]
                    } else if in_face {
                        skin_rgb
                    } else {
                        [38, 62, 96]
                    };
                    let idx = (y * pw + x) * 3;
                    buf[idx..idx + 3].copy_from_slice(&px);
                }
            }
            buf
        };

        let p1_a = make_portrait([228, 178, 146], -0.02);
        let p1_b = make_portrait([224, 174, 142], 0.03);
        let p2 = make_portrait([132, 86, 62], 0.0);

        let f1_a = detect_faces(&p1_a, 120, 120);
        let f1_b = detect_faces(&p1_b, 120, 120);
        let f2 = detect_faces(&p2, 120, 120);
        assert_eq!(f1_a.len(), 1, "expected 1 face in portrait 1a");
        assert_eq!(f1_b.len(), 1, "expected 1 face in portrait 1b");
        assert_eq!(f2.len(), 1, "expected 1 face in portrait 2");

        let all_faces = vec![
            (PathBuf::from("person1_a.jpg"), f1_a[0].clone()),
            (PathBuf::from("person2.jpg"), f2[0].clone()),
            (PathBuf::from("person1_b.jpg"), f1_b[0].clone()),
        ];
        let clusters = cluster_faces(&all_faces, 0.75);
        assert_eq!(
            clusters.len(),
            2,
            "expected 2 distinct person clusters, got {}",
            clusters.len()
        );
        assert_eq!(clusters[0].len(), 2);
        assert_eq!(clusters[1].len(), 1);
    }

    #[test]
    fn denoise_model_catalog_and_resolution_priority() {
        let catalog = ModelManager::denoise_catalog();
        assert_eq!(catalog.len(), DenoiseModelId::DOWNLOADABLE.len());
        for spec in &catalog {
            assert!(
                spec.download_url.starts_with("https://huggingface.co/"),
                "expected Hugging Face URL for {}, got {}",
                spec.name,
                spec.download_url
            );
            assert!(spec.tile_size >= 64);
            assert!(!spec.license.is_empty());
            assert_eq!(
                DenoiseModelId::from_str_opt(spec.id.as_str()),
                Some(spec.id)
            );
        }
        assert_eq!(
            DenoiseModelId::from_str_opt("auto"),
            Some(DenoiseModelId::Auto)
        );
        assert_eq!(
            DenoiseModelId::from_str_opt("builtin_nlm"),
            Some(DenoiseModelId::BuiltinNlm)
        );

        let unique = format!(
            "rawr_denoise_sel_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        let models_dir = root.join("models");
        let dummy = root.join("dummy.onnx");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&dummy, b"dummy-onnx-weights-for-selection-test-123456").unwrap();

        let mgr = ModelManager::new(models_dir.clone());
        assert!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, true)
                .is_none()
        );
        assert!(
            mgr.resolve_denoise_model(DenoiseModelId::BuiltinNlm, true)
                .is_none()
        );

        // Install legacy SCUNet-PSNR -> Auto picks it.
        mgr.import_local_denoise_model(DenoiseModelId::ScunetPsnr, &dummy)
            .unwrap();
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, true)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::ScunetPsnr)
        );

        // Install RawNIND Bayer -> Auto prefers it for Bayer RAWs, skips it for non-Bayer images.
        mgr.import_local_denoise_model(DenoiseModelId::RawNindBayer, &dummy)
            .unwrap();
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, true)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::RawNindBayer)
        );
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, false)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::ScunetPsnr)
        );

        // Install TreeNet RAW Heavy -> Auto still prefers RawNIND Bayer on Bayer RAWs,
        // and uses TreeNet RAW Heavy on non-Bayer images until TreeNet Standard is installed.
        mgr.import_local_denoise_model(DenoiseModelId::RawForgeTreeNetHeavy, &dummy)
            .unwrap();
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, true)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::RawNindBayer)
        );
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, false)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::RawForgeTreeNetHeavy)
        );

        // Install TreeNet RAW Standard -> Auto picks RawNIND Bayer on Bayer RAWs and
        // TreeNet RAW Standard on non-Bayer images (X-Trans / Linear DNG / JPEG / PNG).
        mgr.import_local_denoise_model(DenoiseModelId::RawForgeTreeNet, &dummy)
            .unwrap();
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, true)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::RawNindBayer)
        );
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::Auto, false)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::RawForgeTreeNet)
        );

        // Explicit BuiltinNlm overrides installed ONNX models.
        assert!(
            mgr.resolve_denoise_model(DenoiseModelId::BuiltinNlm, true)
                .is_none()
        );
        // Explicit RawNindBayer resolves directly.
        assert_eq!(
            mgr.resolve_denoise_model(DenoiseModelId::RawNindBayer, true)
                .map(|(s, _)| s.id),
            Some(DenoiseModelId::RawNindBayer)
        );

        mgr.delete_denoise_model(DenoiseModelId::RawForgeTreeNetHeavy)
            .unwrap();
        assert!(!mgr.is_denoise_model_installed(DenoiseModelId::RawForgeTreeNetHeavy));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malvar2004_demosaic_reproduces_uniform_bayer_all_patterns() {
        let w = 24usize;
        let h = 24usize;
        for cfa in [
            rawr_core::CfaPattern::RGGB,
            rawr_core::CfaPattern::BGGR,
            rawr_core::CfaPattern::GRBG,
            rawr_core::CfaPattern::GBRG,
        ] {
            let color_vals = [0.62f32, 0.41f32, 0.25f32];
            let mut samples = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    let c = cfa.color_at(x, y) as usize;
                    samples[y * w + x] = (color_vals[c] * 16383.0).round() as u16;
                }
            }
            let raw = DecodedImage {
                width: w as u32,
                height: h as u32,
                pixels: DecodedPixels::RawMosaic {
                    samples,
                    cfa,
                    black_level: [0.0; 4],
                    white_level: [16383.0; 4],
                    wb_coeffs: [1.0; 4],
                    cam_to_rec2020: rawr_color::Mat3::IDENTITY,
                },
                metadata: PhotoMetadata::default(),
            };
            assert!(is_bayer_decoded(&raw));
            let lin = denoise::decoded_to_linear_rec2020(&raw);
            for px in &lin {
                assert!((px[0] - color_vals[0]).abs() < 1e-3);
                assert!((px[1] - color_vals[1]).abs() < 1e-3);
                assert!((px[2] - color_vals[2]).abs() < 1e-3);
            }
        }
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn rawnind_gain_recovery_restores_scale_and_sign() {
        let pw = 8usize;
        let ph = 8usize;
        let packed_plane = pw * ph;
        let out_w = pw * 2;
        let out_plane = out_w * (ph * 2);

        let mut packed = vec![0.0f32; 4 * packed_plane];
        let mut model_out = vec![0.0f32; 3 * out_plane];
        let hidden_scale = -2.75f32;

        for py in 0..ph {
            for px in 0..pw {
                let r = 0.20 + 0.05 * (px as f32 / pw as f32);
                let g = 0.35 + 0.04 * (py as f32 / ph as f32);
                let b = 0.50;
                let idx = py * pw + px;
                packed[idx] = r;
                packed[packed_plane + idx] = g;
                packed[2 * packed_plane + idx] = g;
                packed[3 * packed_plane + idx] = b;

                // Model emits negative & scaled camera-RGB values.
                for dy in 0..2 {
                    for dx in 0..2 {
                        let oidx = (2 * py + dy) * out_w + (2 * px + dx);
                        model_out[oidx] = r * hidden_scale;
                        model_out[out_plane + oidx] = g * hidden_scale;
                        model_out[2 * out_plane + oidx] = b * hidden_scale;
                    }
                }
            }
        }

        let gain =
            onnx_engine::recover_rawnind_gain(&packed, &mut model_out, pw, ph, (0, 0, pw, ph))
                .expect("gain recovery should succeed");
        assert!(
            (gain - (1.0 / hidden_scale as f64)).abs() < 1e-4,
            "expected gain ~{}, got {gain}",
            1.0 / hidden_scale
        );
        // After recovery, output matches the original unscaled linear sensor values.
        assert!((model_out[0] - 0.20).abs() < 1e-4);
        assert!((model_out[out_plane] - 0.35).abs() < 1e-4);
        assert!((model_out[2 * out_plane] - 0.50).abs() < 1e-4);

        // Also verify real RawNIND-scale (~1e6) unnormalized outputs where gain < 1e-6.
        let mut huge_out: Vec<f32> = model_out.iter().map(|&v| v * 1_100_000.0).collect();
        let tiny_gain =
            onnx_engine::recover_rawnind_gain(&packed, &mut huge_out, pw, ph, (0, 0, pw, ph))
                .expect("1e6-scale gain recovery should succeed");
        assert!(
            (tiny_gain - (1.0 / 1_100_000.0)).abs() < 1e-10,
            "expected gain ~9.09e-7, got {tiny_gain:e}"
        );
        assert!((huge_out[0] - 0.20).abs() < 1e-3);
        assert!((huge_out[out_plane] - 0.35).abs() < 1e-3);
        assert!((huge_out[2 * out_plane] - 0.50).abs() < 1e-3);
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn webgpu_onnx_sanitizer_promotes_fp16_reduction_graph_and_rewrites_pow2() {
        // Build minimal FP16 graph: y = ReduceMean(Pow(x, 2.0f16)) where 2.0f16 is a Constant node.
        let make_vi = |name: &str, dims: &[u64]| -> Vec<u8> {
            let mut shape = Vec::new();
            for &d in dims {
                let mut dim = Vec::new();
                pb_varint(&mut dim, 1, d);
                pb_bytes(&mut shape, 1, &dim);
            }
            let mut tt = Vec::new();
            pb_varint(&mut tt, 1, 10); // FLOAT16
            pb_bytes(&mut tt, 2, &shape);
            let mut tp = Vec::new();
            pb_bytes(&mut tp, 1, &tt);
            let mut vi = Vec::new();
            pb_bytes(&mut vi, 1, name.as_bytes());
            pb_bytes(&mut vi, 2, &tp);
            vi
        };

        // Constant node outputting scalar 2.0f16
        let mut t_two = Vec::new();
        pb_varint(&mut t_two, 2, 10); // FLOAT16
        pb_bytes(&mut t_two, 9, &f16::from_f32(2.0).to_bits().to_le_bytes());
        let mut attr_val = Vec::new();
        pb_bytes(&mut attr_val, 1, b"value");
        pb_bytes(&mut attr_val, 5, &t_two);
        pb_varint(&mut attr_val, 20, 4); // AttributeType::TENSOR
        let mut const_node = Vec::new();
        pb_bytes(&mut const_node, 2, b"two");
        pb_bytes(&mut const_node, 4, b"Constant");
        pb_bytes(&mut const_node, 5, &attr_val);

        // Pow(x, two) -> sq
        let mut pow_node = Vec::new();
        pb_bytes(&mut pow_node, 1, b"x");
        pb_bytes(&mut pow_node, 1, b"two");
        pb_bytes(&mut pow_node, 2, b"sq");
        pb_bytes(&mut pow_node, 4, b"Pow");

        // ReduceMean(sq) -> y (axes=[2, 3], keepdims=1)
        let mut attr_axes = Vec::new();
        pb_bytes(&mut attr_axes, 1, b"axes");
        pb_varint(&mut attr_axes, 7, 2);
        pb_varint(&mut attr_axes, 7, 3);
        pb_varint(&mut attr_axes, 20, 7); // INTS
        let mut rm_node = Vec::new();
        pb_bytes(&mut rm_node, 1, b"sq");
        pb_bytes(&mut rm_node, 2, b"y");
        pb_bytes(&mut rm_node, 4, b"ReduceMean");
        pb_bytes(&mut rm_node, 5, &attr_axes);

        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &const_node);
        pb_bytes(&mut graph, 1, &pow_node);
        pb_bytes(&mut graph, 1, &rm_node);
        pb_bytes(&mut graph, 2, b"fp16_pow_reduce");
        pb_bytes(&mut graph, 11, &make_vi("x", &[1, 1, 2, 2]));
        pb_bytes(&mut graph, 12, &make_vi("y", &[1, 1, 1, 1]));

        let mut opset = Vec::new();
        pb_varint(&mut opset, 2, 13);
        let mut model = Vec::new();
        pb_varint(&mut model, 1, 7);
        pb_bytes(&mut model, 7, &graph);
        pb_bytes(&mut model, 8, &opset);

        let patched = onnx_engine::sanitize_onnx_for_webgpu(&model)
            .expect("expected sanitizer to rewrite FP16 ReduceMean + Pow(x,2) graph");

        let (mut session, _) = onnx_engine::build_session_from_memory(&patched)
            .expect("sanitized FP32 graph should load cleanly");
        assert!(
            !onnx_engine::session_expects_fp16_input(&session),
            "sanitized session should advertise FP32 input"
        );

        // Negative values test that Pow(x, 2) -> Mul(x, x) computes exact squares without WGSL NaN.
        let inp = onnx_engine::create_input_tensor_for_session(
            &session,
            [1, 1, 2, 2],
            vec![-2.0, -1.0, 1.0, 2.0],
        )
        .unwrap();
        let outs = session.run(ort::inputs![inp]).unwrap();
        let (_, vals) = onnx_engine::extract_tensor_as_f32(&outs[0]).unwrap();
        // mean([4, 1, 1, 4]) = 2.5
        assert!(
            (vals[0] - 2.5).abs() < 1e-3,
            "expected mean square 2.5, got {}",
            vals[0]
        );
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn webgpu_collects_wide_split_nodes_for_cpu_fallback() {
        fn pb_varint(out: &mut Vec<u8>, field: u32, mut val: u64) {
            let mut tag = (field as u64) << 3;
            loop {
                let mut b = (tag & 0x7f) as u8;
                tag >>= 7;
                if tag != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if tag == 0 {
                    break;
                }
            }
            loop {
                let mut b = (val & 0x7f) as u8;
                val >>= 7;
                if val != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if val == 0 {
                    break;
                }
            }
        }
        fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
            let mut tag = ((field as u64) << 3) | 2;
            loop {
                let mut b = (tag & 0x7f) as u8;
                tag >>= 7;
                if tag != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if tag == 0 {
                    break;
                }
            }
            let mut len = data.len() as u64;
            loop {
                let mut b = (len & 0x7f) as u8;
                len >>= 7;
                if len != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if len == 0 {
                    break;
                }
            }
            out.extend_from_slice(data);
        }

        let make_node = |op: &str, name: &str, num_outs: usize| {
            let mut n = Vec::new();
            pb_bytes(&mut n, 1, b"x");
            for i in 0..num_outs {
                pb_bytes(&mut n, 2, format!("{name}_o{i}").as_bytes());
            }
            pb_bytes(&mut n, 3, name.as_bytes());
            pb_bytes(&mut n, 4, op.as_bytes());
            n
        };

        let mut graph = Vec::new();
        pb_bytes(
            &mut graph,
            1,
            &make_node("Split", "/decoder/Split_small", 4),
        );
        pb_bytes(
            &mut graph,
            1,
            &make_node("Split", "/decoder/Split_wide16", 16),
        );
        pb_bytes(
            &mut graph,
            1,
            &make_node("Concat", "/decoder/Concat_wide", 16),
        );
        let mut model = Vec::new();
        pb_varint(&mut model, 1, 7);
        pb_bytes(&mut model, 7, &graph);

        let forced = onnx_engine::collect_webgpu_force_cpu_nodes(&model);
        assert_eq!(forced, vec!["/decoder/Split_wide16".to_owned()]);
    }

    #[test]
    fn face_model_catalog_and_neural_clustering() {
        // Verify FaceModelId specs & Hugging Face URLs without altering ModelManager::catalog().
        assert_eq!(ModelManager::catalog().len(), 9);

        let face_catalog = ModelManager::face_catalog();
        assert_eq!(face_catalog.len(), 2);

        let yunet = ModelManager::face_spec(FaceModelId::YuNetDetector);
        assert_eq!(yunet.name, "YuNet Face Detector (ONNX)");
        assert_eq!(yunet.filename, "face_detection_yunet_2023mar.onnx");
        assert_eq!(yunet.approx_size_mb, 1);
        assert_eq!(yunet.license, "MIT");
        assert_eq!(
            yunet.download_url,
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
        );

        let sface = ModelManager::face_spec(FaceModelId::SFaceRecognizer);
        assert_eq!(sface.name, "SFace 128-D Recognizer (ONNX)");
        assert_eq!(sface.filename, "face_recognition_sface_2021dec.onnx");
        assert_eq!(sface.approx_size_mb, 37);
        assert_eq!(sface.license, "Apache-2.0");
        assert_eq!(
            sface.download_url,
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"
        );

        let unique = format!(
            "rawr_face_models_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        let mgr = ModelManager::new(root.join("models"));
        assert!(!mgr.is_face_model_installed(FaceModelId::YuNetDetector));
        assert!(!mgr.is_face_model_installed(FaceModelId::SFaceRecognizer));
        assert_eq!(
            mgr.installed_face_size_bytes(FaceModelId::YuNetDetector),
            None
        );
        assert!(
            mgr.face_model_path(FaceModelId::YuNetDetector)
                .ends_with("face_detection_yunet_2023mar.onnx")
        );
        assert!(
            mgr.face_model_path(FaceModelId::SFaceRecognizer)
                .ends_with("face_recognition_sface_2021dec.onnx")
        );

        // Pre-cancelled download returns AiError::Cancelled cleanly.
        let cancel = std::sync::atomic::AtomicBool::new(true);
        assert!(matches!(
            mgr.download_face_model(FaceModelId::YuNetDetector, &cancel, |_, _| {}),
            Err(AiError::Cancelled)
        ));

        // detect_faces_with_models falls back cleanly to heuristic when no ONNX face weights exist.
        let blank = vec![0u8; 32 * 32 * 3];
        let (none_faces, engine_label) = detect_faces_with_models(&blank, 32, 32, &mgr);
        assert!(none_faces.is_empty());
        assert_eq!(engine_label, "Built-in Heuristic");

        // Synthetic 128-D L2-normalized SFace embeddings:
        // Person A has two slightly perturbed embeddings (high cosine similarity ~0.95).
        // Person B has two embeddings orthogonal/distinct from Person A (cosine similarity ~0.0),
        // even though all faces share identical 16-D heuristic fallback descriptors!
        let l2_normalize = |mut v: Vec<f32>| -> Vec<f32> {
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= n;
            }
            v
        };

        let mut person_a1 = vec![0.0f32; 128];
        let mut person_a2 = vec![0.0f32; 128];
        let mut person_b1 = vec![0.0f32; 128];
        let mut person_b2 = vec![0.0f32; 128];
        for i in 0..64 {
            person_a1[i] = 1.0 + (i as f32) * 0.01;
            person_a2[i] = 0.96 + (i as f32) * 0.011;
        }
        for i in 64..128 {
            person_b1[i] = 1.0 + ((i - 64) as f32) * 0.01;
            person_b2[i] = 0.94 + ((i - 64) as f32) * 0.012;
        }
        let emb_a1 = l2_normalize(person_a1);
        let emb_a2 = l2_normalize(person_a2);
        let emb_b1 = l2_normalize(person_b1);
        let emb_b2 = l2_normalize(person_b2);

        // Identical 16-D fallback descriptor proves clustering is driven by 128-D neural embeddings.
        let shared_16d = [0.25f32; 16];
        let faces = vec![
            (
                PathBuf::from("alice_1.arw"),
                DetectedFace {
                    box_uv: [0.2, 0.2, 0.5, 0.6],
                    embedding: shared_16d,
                    neural_embedding: Some(emb_a1),
                },
            ),
            (
                PathBuf::from("bob_1.arw"),
                DetectedFace {
                    box_uv: [0.3, 0.2, 0.6, 0.6],
                    embedding: shared_16d,
                    neural_embedding: Some(emb_b1),
                },
            ),
            (
                PathBuf::from("alice_2.arw"),
                DetectedFace {
                    box_uv: [0.22, 0.18, 0.52, 0.58],
                    embedding: shared_16d,
                    neural_embedding: Some(emb_a2),
                },
            ),
            (
                PathBuf::from("bob_2.arw"),
                DetectedFace {
                    box_uv: [0.28, 0.22, 0.58, 0.62],
                    embedding: shared_16d,
                    neural_embedding: Some(emb_b2),
                },
            ),
        ];

        let clusters = cluster_faces(&faces, 0.78);
        assert_eq!(
            clusters.len(),
            2,
            "expected 2 distinct neural clusters, got {}",
            clusters.len()
        );
        assert_eq!(clusters[0].len(), 2);
        assert_eq!(clusters[1].len(), 2);

        let cluster0_paths: Vec<PathBuf> = clusters[0].iter().map(|(p, _)| p.clone()).collect();
        let cluster1_paths: Vec<PathBuf> = clusters[1].iter().map(|(p, _)| p.clone()).collect();
        let alice_group = [PathBuf::from("alice_1.arw"), PathBuf::from("alice_2.arw")];
        let bob_group = [PathBuf::from("bob_1.arw"), PathBuf::from("bob_2.arw")];
        assert!(
            (cluster0_paths == alice_group && cluster1_paths == bob_group)
                || (cluster0_paths == bob_group && cluster1_paths == alice_group),
            "neural clustering misgrouped faces: c0={cluster0_paths:?}, c1={cluster1_paths:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn enhanced_image_cache_roundtrip_and_corruption_guard() {
        let unique = format!(
            "rawr_ai_cache_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&root).unwrap();

        let media_path = root.join("DSC01234.ARW");
        std::fs::write(&media_path, b"dummy-media").unwrap();
        let fname1 = cache_filename_for_media(&media_path, "denoise");
        let fname2 = cache_filename_for_media(&media_path, "denoise");
        let fname_sr = cache_filename_for_media(&media_path, "sr2x");
        assert_eq!(fname1, fname2);
        assert_ne!(fname1, fname_sr);
        assert!(fname1.starts_with("denoise_"));
        assert!(fname1.ends_with(".rawrai"));

        let w = 16u32;
        let h = 12u32;
        let mut rgba_f16 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (x as f32 / w as f32) * 2.5; // HDR > 1.0
                let g = y as f32 / h as f32;
                let b = ((x + y) as f32) * 0.03;
                rgba_f16.push(f16::from_f32(r).to_bits());
                rgba_f16.push(f16::from_f32(g).to_bits());
                rgba_f16.push(f16::from_f32(b).to_bits());
                rgba_f16.push(f16::from_f32(1.0).to_bits());
            }
        }

        let original = DecodedImage {
            width: w,
            height: h,
            pixels: DecodedPixels::LinearRec2020F16 {
                rgba_f16: rgba_f16.clone(),
            },
            metadata: PhotoMetadata {
                path: Some(media_path.clone()),
                display_name: "DSC01234.ARW".to_owned(),
                make: "Sony".to_owned(),
                model: "ILCE-7RM5".to_owned(),
                width: w,
                height: h,
                iso: Some(6400),
                focal_length_mm: Some(50.0),
                is_raw: true,
                cfa_label: "Linear RGB".to_owned(),
                decoder_backend: "ONNX TreeNet RAW • CUDA".to_owned(),
                ..Default::default()
            },
        };

        let cache_path = root.join("cache").join(&fname1);
        save_enhanced_image_cache(&cache_path, &original).expect("cache save failed");

        let loaded = load_enhanced_image_cache(&cache_path).expect("cache load failed");
        assert_eq!(loaded.width, w);
        assert_eq!(loaded.height, h);
        assert_eq!(loaded.metadata.display_name, "DSC01234.ARW");
        assert_eq!(loaded.metadata.make, "Sony");
        assert_eq!(loaded.metadata.model, "ILCE-7RM5");
        assert_eq!(loaded.metadata.iso, Some(6400));
        assert_eq!(loaded.metadata.focal_length_mm, Some(50.0));
        assert_eq!(loaded.metadata.decoder_backend, "ONNX TreeNet RAW • CUDA");
        let DecodedPixels::LinearRec2020F16 {
            rgba_f16: loaded_bits,
        } = loaded.pixels
        else {
            panic!("expected LinearRec2020F16 pixels");
        };
        assert_eq!(loaded_bits, rgba_f16);

        // Overwriting an existing cache file atomically succeeds on Windows and preserves new data.
        save_enhanced_image_cache(&cache_path, &original).expect("cache overwrite failed");

        // RawMosaic input converts automatically to LinearRec2020F16 when saved.
        let raw_mosaic = generate_synthetic_bayer_raw(64, 48);
        let raw_cache_path = root.join("cache").join("mosaic_converted.rawrai");
        save_enhanced_image_cache(&raw_cache_path, &raw_mosaic).expect("mosaic save failed");
        let loaded_raw = load_enhanced_image_cache(&raw_cache_path).expect("mosaic load failed");
        assert_eq!(loaded_raw.width, raw_mosaic.width);
        assert_eq!(loaded_raw.height, raw_mosaic.height);
        assert!(matches!(
            loaded_raw.pixels,
            DecodedPixels::LinearRec2020F16 { .. }
        ));

        // Corruption guards: bad magic, truncated payload, and trailing garbage must all fail.
        let bad_magic_path = root.join("bad_magic.rawrai");
        let mut raw_bytes = std::fs::read(&cache_path).unwrap();
        raw_bytes[0..8].copy_from_slice(b"NOTRAWR!");
        std::fs::write(&bad_magic_path, &raw_bytes).unwrap();
        assert!(load_enhanced_image_cache(&bad_magic_path).is_err());

        let truncated_path = root.join("truncated.rawrai");
        let valid_bytes = std::fs::read(&cache_path).unwrap();
        std::fs::write(&truncated_path, &valid_bytes[..valid_bytes.len() - 10]).unwrap();
        assert!(load_enhanced_image_cache(&truncated_path).is_err());

        let header_only_path = root.join("header_only.rawrai");
        std::fs::write(&header_only_path, &valid_bytes[..12]).unwrap();
        assert!(load_enhanced_image_cache(&header_only_path).is_err());

        let trailing_path = root.join("trailing.rawrai");
        let mut with_extra = valid_bytes;
        with_extra.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        std::fs::write(&trailing_path, &with_extra).unwrap();
        assert!(load_enhanced_image_cache(&trailing_path).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn remove_window_reflections_suppresses_glass_veil_and_preserves_scene_contrast() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba_f16 = vec![0u16; (w * h * 4) as usize];
        let one_f16 = f16::from_f32(1.0).to_bits();

        // Build a scene-linear Rec.2020 image with crisp dark/saturated features behind glass
        // plus a smooth bright semi-transparent reflection veil overlaid on top, and an HDR
        // specular highlight to confirm HDR preservation.
        let mut before_luma = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            let v = y as f32 / (h - 1) as f32;
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;

                // Transmitted crisp scene behind glass: dark grid + saturated color blocks + HDR lamp.
                let is_checker_dark = ((x / 16) + (y / 16)) % 2 == 0;
                let transmitted = if u > 0.86 && v < 0.14 {
                    [2.4, 2.0, 1.5]
                } else if is_checker_dark {
                    [0.04, 0.045, 0.05]
                } else if u < 0.5 {
                    [0.58, 0.08, 0.06]
                } else {
                    [0.06, 0.42, 0.56]
                };

                // Smooth bright semi-transparent glass reflection veil (slightly cool tinted).
                let veil = [
                    0.26 + 0.05 * (1.0 - v),
                    0.28 + 0.05 * (1.0 - v),
                    0.33 + 0.06 * (1.0 - v),
                ];

                let r = transmitted[0] * 0.88 + veil[0];
                let g = transmitted[1] * 0.88 + veil[1];
                let b = transmitted[2] * 0.88 + veil[2];

                let i = (y * w + x) as usize;
                before_luma[i] = 0.2627 * r + 0.6780 * g + 0.0593 * b;
                rgba_f16[i * 4] = f16::from_f32(r).to_bits();
                rgba_f16[i * 4 + 1] = f16::from_f32(g).to_bits();
                rgba_f16[i * 4 + 2] = f16::from_f32(b).to_bits();
                rgba_f16[i * 4 + 3] = one_f16;
            }
        }

        let input = DecodedImage {
            width: w,
            height: h,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata: PhotoMetadata {
                display_name: "WindowShop.arw".to_owned(),
                width: w,
                height: h,
                decoder_backend: "synthetic".to_owned(),
                ..Default::default()
            },
        };

        let out = remove_window_reflections(&input, 0.85);
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        assert!(
            out.metadata
                .decoder_backend
                .contains("AI Reflection Removal"),
            "expected decoder_backend tag, got {}",
            out.metadata.decoder_backend
        );

        let DecodedPixels::LinearRec2020F16 { rgba_f16: out_rgba } = &out.pixels else {
            panic!("expected LinearRec2020F16 output");
        };

        let mut after_luma = vec![0.0f32; (w * h) as usize];
        let mut max_hdr_r = 0.0f32;
        for i in 0..(w * h) as usize {
            let r = f16::from_bits(out_rgba[i * 4]).to_f32();
            let g = f16::from_bits(out_rgba[i * 4 + 1]).to_f32();
            let b = f16::from_bits(out_rgba[i * 4 + 2]).to_f32();
            assert!(
                r.is_finite() && g.is_finite() && b.is_finite(),
                "found NaN/Inf pixel at {i}: [{r}, {g}, {b}]"
            );
            assert!(
                r >= 0.0 && g >= 0.0 && b >= 0.0,
                "found negative radiance at {i}: [{r}, {g}, {b}]"
            );
            max_hdr_r = max_hdr_r.max(r);
            after_luma[i] = 0.2627 * r + 0.6780 * g + 0.0593 * b;
        }

        // Verify HDR highlight survived without clipping to 1.0.
        assert!(
            max_hdr_r > 1.8,
            "expected HDR highlight > 1.8 preserved, got {max_hdr_r:.3}"
        );

        // Measure interior veiling brightness floor (10th percentile) and local Michelson contrast.
        let measure_stats = |luma: &[f32]| -> (f32, f32) {
            let mut dark_sum = 0.0f32;
            let mut dark_cnt = 0.0f32;
            let mut bright_sum = 0.0f32;
            let mut bright_cnt = 0.0f32;
            for y in 16..(h - 16) {
                for x in 16..(w - 32) {
                    let v = luma[(y * w + x) as usize];
                    if ((x / 16) + (y / 16)) % 2 == 0 {
                        dark_sum += v;
                        dark_cnt += 1.0;
                    } else {
                        bright_sum += v;
                        bright_cnt += 1.0;
                    }
                }
            }
            let dark_mean = dark_sum / dark_cnt;
            let bright_mean = bright_sum / bright_cnt;
            let contrast = (bright_mean - dark_mean) / (bright_mean + dark_mean).max(1e-5);
            (dark_mean, contrast)
        };

        let (floor_before, contrast_before) = measure_stats(&before_luma);
        let (floor_after, contrast_after) = measure_stats(&after_luma);

        assert!(
            floor_after < floor_before * 0.65,
            "expected veiling brightness floor to drop substantially: before={floor_before:.4}, after={floor_after:.4}"
        );
        assert!(
            floor_after > 0.015,
            "expected soft-floor shadow protection (not crushed to black): after={floor_after:.4}"
        );
        assert!(
            contrast_after > contrast_before * 1.35,
            "expected local scene contrast to increase: before={contrast_before:.4}, after={contrast_after:.4}"
        );
    }

    #[test]
    fn detect_background_people_targets_small_bystander_and_protects_main_subject() {
        let w = 240u32;
        let h = 180u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        let draw_face =
            |u: f32, v: f32, cx: f32, cy: f32, rx: f32, ry: f32, skin: (f32, f32, f32)| {
                let dx = (u - cx) / rx;
                let dy = (v - cy) / ry;
                if dx * dx + dy * dy > 1.0 {
                    return None;
                }
                let eye_l = ((u - (cx - 0.36 * rx)) / (0.16 * rx)).powi(2)
                    + ((v - (cy - 0.20 * ry)) / (0.12 * ry)).powi(2)
                    <= 1.0;
                let eye_r = ((u - (cx + 0.36 * rx)) / (0.16 * rx)).powi(2)
                    + ((v - (cy - 0.20 * ry)) / (0.12 * ry)).powi(2)
                    <= 1.0;
                let mouth = ((u - cx) / (0.34 * rx)).powi(2)
                    + ((v - (cy + 0.44 * ry)) / (0.12 * ry)).powi(2)
                    <= 1.0;
                if eye_l || eye_r {
                    Some((0.08, 0.08, 0.10))
                } else if mouth {
                    Some((0.72, 0.20, 0.22))
                } else {
                    Some(skin)
                }
            };

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;

                // Large centered foreground main subject + torso clothes.
                let main_face = draw_face(u, v, 0.46, 0.40, 0.13, 0.19, (0.88, 0.68, 0.56));
                let main_torso = (0.28..=0.64).contains(&u) && v >= 0.58;

                // Small peripheral background bystander on the far right.
                let byst_face = draw_face(u, v, 0.86, 0.38, 0.052, 0.078, (0.82, 0.62, 0.50));
                let byst_torso = (0.80..=0.92).contains(&u) && (0.46..=0.76).contains(&v);

                let (r, g, b) = if let Some(px) = main_face {
                    px
                } else if main_torso {
                    (0.14, 0.22, 0.44)
                } else if let Some(px) = byst_face {
                    px
                } else if byst_torso {
                    (0.28, 0.30, 0.26)
                } else {
                    // Cool-neutral distant backdrop.
                    (0.24, 0.38, 0.52)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mgr = ModelManager::new(PathBuf::from("nonexistent_bg_people_models_dir"));
        let bg = detect_background_people_mask(&rgba16, w, h, &mgr);
        assert_eq!(bg.width, 256);
        assert_eq!(bg.height, 256);
        assert_eq!(bg.mask_r8.len(), 256 * 256);
        assert_eq!(
            bg.bystander_count, 1,
            "expected exactly 1 small peripheral bystander, got {}",
            bg.bystander_count
        );

        let sample_region_avg = |u0: f32, v0: f32, u1: f32, v1: f32| -> f32 {
            let x0 = (u0 * bg.width as f32) as usize;
            let x1 = ((u1 * bg.width as f32) as usize).min(bg.width as usize);
            let y0 = (v0 * bg.height as f32) as usize;
            let y1 = ((v1 * bg.height as f32) as usize).min(bg.height as usize);
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += bg.mask_r8[y * bg.width as usize + x] as f32;
                    cnt += 1.0;
                }
            }
            sum / cnt.max(1.0)
        };

        let bystander_alpha = sample_region_avg(0.82, 0.34, 0.90, 0.62);
        let main_subject_alpha = sample_region_avg(0.36, 0.28, 0.56, 0.80);

        assert!(
            bystander_alpha > 170.0,
            "expected bystander region to be strongly masked (> 170), got {bystander_alpha:.1}"
        );
        assert!(
            main_subject_alpha < 5.0,
            "expected large centered main subject alpha near zero (< 5), got {main_subject_alpha:.1}"
        );

        // End-to-end one-click removal should inpaint the bystander and leave the main subject intact.
        let (inpainted, count) = remove_background_people(&rgba16, w, h, &mgr)
            .expect("expected bystander removal to produce an inpainted result");
        assert_eq!(count, 1);
        assert_eq!(inpainted.width, w);
        assert_eq!(inpainted.height, h);
        assert_eq!(inpainted.rgba16_srgb.len(), rgba16.len());

        // Main subject face center pixel must remain untouched.
        let main_idx = ((72 * w + 110) * 4) as usize;
        assert_eq!(
            &inpainted.rgba16_srgb[main_idx..main_idx + 4],
            &rgba16[main_idx..main_idx + 4]
        );
    }

    fn avg_mask_rect(mask: &GeneratedMask, u0: f32, v0: f32, u1: f32, v1: f32) -> f32 {
        let w = mask.width as usize;
        let h = mask.height as usize;
        let x0 = (u0 * w as f32).round() as usize;
        let x1 = ((u1 * w as f32).round() as usize).min(w);
        let y0 = (v0 * h as f32).round() as usize;
        let y1 = ((v1 * h as f32).round() as usize).min(h);
        let mut sum = 0.0f32;
        let mut cnt = 0.0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += mask.alpha_r8[y * w + x] as f32;
                cnt += 1.0;
            }
        }
        sum / cnt.max(1.0)
    }

    #[test]
    fn landscape_mountains_mask_selects_alpine_range_and_rejects_sky_foliage_water() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                // Jagged alpine ridge line undulating between v = 0.24 and 0.34.
                let ridge = 0.29 - 0.05 * ((u * 9.0).sin().abs());

                let (r, g, b) = if v < ridge {
                    // Bright clear blue sky.
                    (0.36, 0.58 + 0.12 * (v / 0.32), 0.94)
                } else if v < 0.60 {
                    // Textured rocky/slate alpine mountain slopes with diagonal facets.
                    let slope_shade = 0.09 * ((u * 26.0 + v * 19.0).sin());
                    let crag = 0.06 * (((x * 5 + y * 9) % 7) as f32 / 6.0 - 0.5);
                    let base = 0.32 + slope_shade + crag;
                    (base * 0.96, base * 1.00, base * 1.12)
                } else if v < 0.78 {
                    // Lush green foreground meadow / pine forest.
                    let tex = 0.05 * (((x * 7 + y * 11) % 5) as f32 / 4.0 - 0.5);
                    (0.14 + tex, 0.44 + tex * 1.2, 0.13 + tex * 0.6)
                } else {
                    // Calm lower alpine lake with faint horizontal ripples.
                    let ripple = 0.015 * ((y as f32 * 0.9).sin());
                    (0.10 + ripple, 0.30 + ripple, 0.54 + ripple)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mask = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::LandscapeMountains, 160);
        assert_eq!(mask.width, w);
        assert_eq!(mask.height, h);

        let sky_avg = avg_mask_rect(&mask, 0.05, 0.02, 0.95, 0.20);
        let mountain_avg = avg_mask_rect(&mask, 0.08, 0.36, 0.92, 0.55);
        let foliage_avg = avg_mask_rect(&mask, 0.08, 0.64, 0.92, 0.75);
        let water_avg = avg_mask_rect(&mask, 0.08, 0.82, 0.92, 0.96);

        assert!(
            mountain_avg > 160.0,
            "expected mountains region avg alpha > 160, got {mountain_avg:.1}"
        );
        assert!(
            sky_avg < 70.0,
            "expected sky avg alpha < 70, got {sky_avg:.1}"
        );
        assert!(
            foliage_avg < 70.0,
            "expected foliage avg alpha < 70, got {foliage_avg:.1}"
        );
        assert!(
            water_avg < 70.0,
            "expected water avg alpha < 70, got {water_avg:.1}"
        );

        let sub = mask.into_submask(MaskCombineOp::Add);
        assert_eq!(sub.label(), "AI Mountains");
    }

    #[test]
    fn landscape_water_mask_selects_rippled_lake_and_rejects_sky_rock_foliage() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let (r, g, b) = if v < 0.32 {
                    // Bright blue sky.
                    (0.42, 0.64, 0.94)
                } else if v < 0.58 {
                    if u < 0.50 {
                        // Textured rocky cliffside (left half).
                        let crag = 0.09 * ((u * 35.0 + v * 25.0).sin())
                            + 0.07 * (((x * 11 + y * 5) % 6) as f32 / 5.0 - 0.5);
                        (0.36 + crag, 0.32 + crag, 0.28 + crag)
                    } else {
                        // Dense green shoreline trees (right half).
                        let tex = 0.06 * (((x * 9 + y * 13) % 5) as f32 / 4.0 - 0.5);
                        (0.14 + tex, 0.42 + tex, 0.14 + tex)
                    }
                } else {
                    // Calm/horizontally rippled cool teal-blue lake (lower 42%).
                    let ripple = 0.025 * ((y as f32 * 0.85).sin());
                    (0.10 + ripple * 0.5, 0.36 + ripple, 0.54 + ripple)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mask = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::LandscapeWater, 160);
        let sky_avg = avg_mask_rect(&mask, 0.05, 0.04, 0.95, 0.26);
        let rock_avg = avg_mask_rect(&mask, 0.05, 0.36, 0.45, 0.54);
        let foliage_avg = avg_mask_rect(&mask, 0.55, 0.36, 0.95, 0.54);
        let water_avg = avg_mask_rect(&mask, 0.06, 0.64, 0.94, 0.95);

        assert!(
            water_avg > 160.0,
            "expected water region avg alpha > 160, got {water_avg:.1}"
        );
        assert!(
            sky_avg < 70.0,
            "expected sky avg alpha < 70, got {sky_avg:.1}"
        );
        assert!(
            rock_avg < 70.0,
            "expected rocky cliff avg alpha < 70, got {rock_avg:.1}"
        );
        assert!(
            foliage_avg < 70.0,
            "expected shoreline foliage avg alpha < 70, got {foliage_avg:.1}"
        );

        let sub = mask.into_submask(MaskCombineOp::Add);
        assert_eq!(sub.label(), "AI Water");
    }

    #[test]
    fn landscape_vegetation_mask_selects_foliage_and_rejects_sky_concrete_water() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let (r, g, b) = if v < 0.28 {
                    // Bright blue sky.
                    (0.38, 0.62, 0.93)
                } else if u < 0.48 {
                    let tex = 0.04 * (((x * 7 + y * 13) % 5) as f32 / 4.0 - 0.5);
                    if v < 0.62 {
                        // Deep dark pine forest canopy.
                        (0.07 + tex * 0.5, 0.20 + tex, 0.08 + tex * 0.5)
                    } else {
                        // Sunlit lush meadow / olive-green grass.
                        (0.22 + tex, 0.48 + tex, 0.14 + tex * 0.6)
                    }
                } else if v < 0.66 {
                    // Neutral gray concrete retaining wall (must be rejected).
                    let grain = 0.015 * (((x * 3 + y * 5) % 4) as f32 / 3.0 - 0.5);
                    (0.50 + grain, 0.50 + grain, 0.49 + grain)
                } else {
                    // Teal-blue canal water (must be rejected despite G > R).
                    (0.10, 0.36, 0.50)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mask = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::LandscapeVegetation, 160);
        let sky_avg = avg_mask_rect(&mask, 0.05, 0.04, 0.95, 0.22);
        let pine_avg = avg_mask_rect(&mask, 0.05, 0.33, 0.42, 0.58);
        let grass_avg = avg_mask_rect(&mask, 0.05, 0.66, 0.42, 0.94);
        let concrete_avg = avg_mask_rect(&mask, 0.54, 0.34, 0.94, 0.62);
        let water_avg = avg_mask_rect(&mask, 0.54, 0.70, 0.94, 0.94);

        assert!(
            pine_avg > 160.0,
            "expected deep pine vegetation avg alpha > 160, got {pine_avg:.1}"
        );
        assert!(
            grass_avg > 160.0,
            "expected sunlit meadow vegetation avg alpha > 160, got {grass_avg:.1}"
        );
        assert!(
            sky_avg < 70.0,
            "expected sky avg alpha < 70, got {sky_avg:.1}"
        );
        assert!(
            concrete_avg < 70.0,
            "expected neutral concrete avg alpha < 70, got {concrete_avg:.1}"
        );
        assert!(
            water_avg < 70.0,
            "expected teal-blue water avg alpha < 70, got {water_avg:.1}"
        );

        let sub = mask.into_submask(MaskCombineOp::Add);
        assert_eq!(sub.label(), "AI Vegetation");
    }

    #[test]
    fn landscape_architecture_mask_selects_building_facade_and_rejects_sky_nature_water() {
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];

        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;

                // Architectural concrete/stone building block on the right with a rectilinear window grid.
                let in_building = (0.54..=0.90).contains(&u) && (0.24..=0.80).contains(&v);
                let (r, g, b) = if in_building {
                    let bx = x - (0.54 * w as f32) as u32;
                    let by = y - (0.24 * h as f32) as u32;
                    let is_window = (bx % 10 >= 2 && bx % 10 <= 6)
                        && (by % 12 >= 3 && by % 12 <= 8)
                        && bx >= 4
                        && by >= 4;
                    let is_cornice = by < 3 || by.is_multiple_of(12);
                    if is_window {
                        // Dark glass window pane.
                        (0.14, 0.19, 0.25)
                    } else if is_cornice {
                        // Horizontal architectural ledge trim.
                        (0.42, 0.40, 0.38)
                    } else {
                        // Smooth stone/concrete facade wall.
                        (0.60, 0.58, 0.54)
                    }
                } else if v < 0.28 {
                    // Bright blue sky.
                    (0.36, 0.60, 0.94)
                } else if v < 0.80 {
                    // Organic diagonal hillside & green trees on the left.
                    if v < 0.52 {
                        let diag = 0.08 * ((u * 28.0 + v * 28.0).sin());
                        (0.32 + diag, 0.34 + diag, 0.38 + diag)
                    } else {
                        let tex = 0.06 * (((x * 7 + y * 11) % 5) as f32 / 4.0 - 0.5);
                        (0.14 + tex, 0.44 + tex, 0.14 + tex)
                    }
                } else {
                    // Smooth blue waterfront along the bottom.
                    (0.12, 0.32, 0.54)
                };

                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mask = generate_semantic_mask(&rgba16, w, h, AiMaskTarget::LandscapeArchitecture, 160);
        let sky_avg = avg_mask_rect(&mask, 0.04, 0.03, 0.50, 0.22);
        let slope_avg = avg_mask_rect(&mask, 0.04, 0.32, 0.44, 0.48);
        let foliage_avg = avg_mask_rect(&mask, 0.04, 0.56, 0.44, 0.76);
        let water_avg = avg_mask_rect(&mask, 0.06, 0.85, 0.94, 0.97);
        let arch_avg = avg_mask_rect(&mask, 0.58, 0.28, 0.86, 0.76);

        assert!(
            arch_avg > 160.0,
            "expected architecture facade avg alpha > 160, got {arch_avg:.1}"
        );
        assert!(
            sky_avg < 70.0,
            "expected sky avg alpha < 70, got {sky_avg:.1}"
        );
        assert!(
            slope_avg < 70.0,
            "expected diagonal hillside avg alpha < 70, got {slope_avg:.1}"
        );
        assert!(
            foliage_avg < 70.0,
            "expected foliage avg alpha < 70, got {foliage_avg:.1}"
        );
        assert!(
            water_avg < 70.0,
            "expected waterfront avg alpha < 70, got {water_avg:.1}"
        );

        let sub = mask.into_submask(MaskCombineOp::Add);
        assert_eq!(sub.label(), "AI Architecture");
    }

    #[test]
    fn landscape_mask_targets_constants_and_model_fallback() {
        assert_eq!(AiMaskTarget::PRIMARY.len(), 4);
        assert_eq!(AiMaskTarget::LANDSCAPE.len(), 4);
        assert_eq!(AiMaskTarget::ALL.len(), 8);

        for target in AiMaskTarget::PRIMARY {
            assert!(!target.is_landscape());
            assert!(!target.label().is_empty());
            assert!(!target.short_label().is_empty());
        }
        for target in AiMaskTarget::LANDSCAPE {
            assert!(target.is_landscape());
            assert!(target.label().starts_with("AI "));
            assert!(!target.short_label().is_empty());
        }

        // Verify generate_semantic_mask_with_models falls back cleanly for all landscape targets.
        let w = 64u32;
        let h = 48u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(0.25);
                rgba16[idx + 1] = to_u16(0.45);
                rgba16[idx + 2] = to_u16(0.22);
                rgba16[idx + 3] = 65535;
            }
        }
        let mgr = ModelManager::new(PathBuf::from("nonexistent_landscape_models_dir"));
        for target in AiMaskTarget::LANDSCAPE {
            let mask = generate_semantic_mask_with_models(&rgba16, w, h, target, 64, &mgr);
            assert_eq!(mask.target, target);
            assert_eq!(mask.width, w);
            assert_eq!(mask.height, h);
            assert_eq!(mask.alpha_r8.len(), (w * h) as usize);
            assert!(
                mask.engine_label.contains("Offline"),
                "expected offline fallback for {target:?}, got {}",
                mask.engine_label
            );
        }
    }

    #[test]
    fn denoise_highlight_reconstruction_eliminates_magenta_clipping_and_preserves_color() {
        let wb = [2.2f32, 1.0, 1.6];

        // 1. Fully clipped highlight (all 3 channels hit sensor ceiling): must become neutral white,
        // NOT magenta `[2.2, 1.0, 1.6]`.
        let full_clip =
            denoise::apply_wb_and_highlight_reconstruction([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], wb);
        assert!(
            (full_clip[0] - full_clip[1]).abs() < 1e-4
                && (full_clip[1] - full_clip[2]).abs() < 1e-4,
            "full clipped white should be neutral, got {full_clip:?}"
        );

        // 2. Green clips first near Canon CR3 soft ADC ceiling (~0.94), while R/B remain unclipped:
        // Green must be reconstructed upward so it never turns electric magenta (R & B >> G).
        let green_clip = denoise::apply_wb_and_highlight_reconstruction(
            [0.72, 0.94, 0.78],
            [0.72, 0.95, 0.78],
            wb,
        );
        assert!(
            green_clip[1] >= green_clip[0] * 0.98,
            "clipped green must be lifted toward R peak instead of turning magenta, got {green_clip:?}"
        );

        // 3. Neural denoiser slightly blurs a clipped cell down to 0.88, while raw Bayer cell hit 0.98:
        let raw_hint_clip = denoise::apply_wb_and_highlight_reconstruction(
            [0.88, 0.88, 0.88],
            [0.98, 0.98, 0.98],
            wb,
        );
        assert!(
            (raw_hint_clip[0] - raw_hint_clip[1]).abs() < 1e-4,
            "raw sensor saturation hint must reconstruct clipped white, got {raw_hint_clip:?}"
        );

        // 4. Unclipped saturated bright red flower (`R=0.90, G=0.10, B=0.05`): R is already the
        // dominant channel, so G and B must remain completely untouched (zero desaturation).
        let red_flower = denoise::apply_wb_and_highlight_reconstruction(
            [0.90, 0.10, 0.05],
            [0.90, 0.10, 0.05],
            wb,
        );
        assert!((red_flower[0] - 0.90 * wb[0]).abs() < 1e-5);
        assert!((red_flower[1] - 0.10 * wb[1]).abs() < 1e-5);
        assert!((red_flower[2] - 0.05 * wb[2]).abs() < 1e-5);

        // 5. End-to-end Bayer mosaic denoise with high R/B white balance and clipped white patch.
        let w = 16usize;
        let h = 16usize;
        let samples = vec![16383u16; w * h];
        let decoded = DecodedImage {
            width: w as u32,
            height: h as u32,
            pixels: DecodedPixels::RawMosaic {
                samples,
                cfa: rawr_core::CfaPattern::RGGB,
                black_level: [512.0; 4],
                white_level: [16383.0; 4],
                wb_coeffs: [2.2, 1.0, 1.6, 1.0],
                cam_to_rec2020: rawr_color::Mat3::IDENTITY,
            },
            metadata: PhotoMetadata::default(),
        };
        let out = denoise_decoded_image(&decoded, 0.5);
        let DecodedPixels::LinearRec2020F16 { rgba_f16 } = out.pixels else {
            panic!("expected LinearRec2020F16");
        };
        let center = (8 * w + 8) * 4;
        let r = f16::from_bits(rgba_f16[center]).to_f32();
        let g = f16::from_bits(rgba_f16[center + 1]).to_f32();
        let b = f16::from_bits(rgba_f16[center + 2]).to_f32();
        assert!(
            (r - g).abs() < 0.02 && (g - b).abs() < 0.02,
            "denoised clipped Bayer highlight must be neutral white, got ({r:.3}, {g:.3}, {b:.3})"
        );
    }

    #[test]
    fn guided_filter_rgb_preserves_chromatic_edge_with_equal_luminance() {
        let w = 64usize;
        let h = 32usize;
        // Construct two strongly distinct colors with IDENTICAL perceptual luminance:
        // Y = 0.299 * R + 0.587 * G + 0.114 * B = 0.3764.
        let left_rgb = [0.85f32, 0.15, 0.30];
        let y_target = 0.299 * left_rgb[0] + 0.587 * left_rgb[1] + 0.114 * left_rgb[2];
        let right_r = 0.10f32;
        let right_b = 0.70f32;
        let right_g = (y_target - 0.299 * right_r - 0.114 * right_b) / 0.587;
        let right_rgb = [right_r, right_g, right_b];
        let y_right = 0.299 * right_rgb[0] + 0.587 * right_rgb[1] + 0.114 * right_rgb[2];
        assert!(
            (y_target - y_right).abs() < 1e-6,
            "test colors must be strictly iso-luminant"
        );

        let mut rgba16 = vec![0u16; w * h * 4];
        let mut luma = vec![0.0f32; w * h];
        let mut coarse_mask = vec![0.0f32; w * h];

        for y in 0..h {
            for x in 0..w {
                let rgb = if x < w / 2 { left_rgb } else { right_rgb };
                let idx = y * w + x;
                rgba16[idx * 4] = to_u16(rgb[0]);
                rgba16[idx * 4 + 1] = to_u16(rgb[1]);
                rgba16[idx * 4 + 2] = to_u16(rgb[2]);
                rgba16[idx * 4 + 3] = 65535;
                luma[idx] = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];

                // Coarse neural mask blurred ~6px symmetrically across the x = 31.5 chromatic boundary.
                let ramp = ((31.5 - x as f32) / 6.0 + 0.5).clamp(0.0, 1.0);
                coarse_mask[idx] = ramp;
            }
        }

        let guide_rgb = masks::extract_rgb_preview(&rgba16, w, h, w, h);
        let luma_out = masks::guided_filter(&luma, &coarse_mask, w, h, 8, 0.001);
        let rgb_out = masks::guided_filter_rgb(&guide_rgb, &coarse_mask, w, h, 8, 0.001);

        // Measure edge sharpness directly across x = 31 (left) -> x = 32 (right) on middle row.
        let mid = (h / 2) * w;
        let luma_left = luma_out[mid + 31];
        let luma_right = luma_out[mid + 32];
        let luma_step = luma_left - luma_right;

        let rgb_left = rgb_out[mid + 31];
        let rgb_right = rgb_out[mid + 32];
        let rgb_step = rgb_left - rgb_right;

        assert!(
            rgb_left > 0.85 && rgb_right < 0.15,
            "expected RGB guided filter to snap sharply onto iso-luminant edge: left={rgb_left:.3}, right={rgb_right:.3}"
        );
        assert!(
            rgb_step > luma_step + 0.55,
            "expected RGB guided edge contrast ({rgb_step:.3}) to greatly beat luma guided ({luma_step:.3})"
        );

        // Also verify extract_rgb_preview downsamples cleanly.
        let half = masks::extract_rgb_preview(&rgba16, w, h, w / 2, h / 2);
        assert_eq!(half.len(), (w / 2) * (h / 2));
        assert!((half[0][0] - left_rgb[0]).abs() < 0.01);
        assert!((half[w / 2 - 1][2] - right_rgb[2]).abs() < 0.01);
    }

    #[test]
    fn people_part_class_maps_match_verified_face_parsing_and_clothes_configs() {
        // 19-class Xenova/face-parsing config.json
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::FaceSkin),
            Some(&[1, 2][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::BodySkin),
            Some(&[17][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::Eyebrows),
            Some(&[6, 7][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::Eyes),
            Some(&[4, 5][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::EyeSclera),
            Some(&[4, 5][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::IrisPupil),
            Some(&[4, 5][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::Lips),
            Some(&[11, 12][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::Teeth),
            Some(&[10][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::Hair),
            Some(&[13][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(19, PeopleMaskPart::Clothes),
            Some(&[18][..])
        );

        // 18-class Xenova/segformer_b2_clothes config.json
        assert_eq!(
            object_people::people_part_class_indices(18, PeopleMaskPart::FaceSkin),
            Some(&[11][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(18, PeopleMaskPart::BodySkin),
            Some(&[12, 13, 14, 15][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(18, PeopleMaskPart::Eyes),
            Some(&[3, 11][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(18, PeopleMaskPart::Lips),
            Some(&[11][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(18, PeopleMaskPart::Hair),
            Some(&[2][..])
        );
        assert_eq!(
            object_people::people_part_class_indices(18, PeopleMaskPart::Clothes),
            Some(&[4, 5, 6, 7, 8, 9, 10, 17][..])
        );

        assert_eq!(
            object_people::people_part_class_indices(10, PeopleMaskPart::Hair),
            None
        );

        #[cfg(feature = "onnx")]
        {
            // Unbounded logits (BiRefNet-Lite / BEN2) must apply exact sigmoid, not linear min-max.
            let logits = [-6.0f32, 0.0, 6.0];
            let probs = onnx_engine::normalize_probability_map(&logits);
            assert!(probs[0] < 0.01);
            assert!((probs[1] - 0.5).abs() < 1e-5);
            assert!(probs[2] > 0.99);

            // Already-calibrated [0, 1] probabilities (RMBG-1.4) must pass through without stretching.
            let calibrated = [0.0f32, 0.02, 0.01];
            let passthrough = onnx_engine::normalize_probability_map(&calibrated);
            assert!((passthrough[0] - 0.0).abs() < 1e-6);
            assert!((passthrough[1] - 0.02).abs() < 1e-6);
            assert!((passthrough[2] - 0.01).abs() < 1e-6);
        }
    }

    #[test]
    fn recompute_stale_ai_masks_for_recipe_regenerates_in_place() {
        // Synthetic portrait frame (skin oval on cool studio background).
        let w = 96u32;
        let h = 96u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 48.0) / 18.0;
                let dy = (y as f32 - 42.0) / 22.0;
                let in_face = dx * dx + dy * dy <= 1.0;
                let (r, g, b) = if in_face {
                    (0.76, 0.56, 0.44)
                } else {
                    (0.14, 0.18, 0.24)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let mut mask = rawr_core::LocalMask {
            name: "Face Skin".to_owned(),
            sub_masks: vec![rawr_core::SubMask::Raster {
                label: "Face Skin".to_owned(),
                width: 1,
                height: 1,
                alpha_r8: vec![0],
                op: rawr_core::MaskCombineOp::Add,
                source: Some(rawr_core::AiMaskSource::People {
                    parts: vec![PeopleMaskPart::FaceSkin],
                    person_index: None,
                }),
            }],
            ai_stale: true,
            ..Default::default()
        };
        mask.adjustments.skin_smooth = 45.0;

        let mut recipe = rawr_core::EditRecipe::default();
        recipe.masks.push(mask);

        let models = ModelManager::new(PathBuf::from("nonexistent_recompute_models_dir"));
        let updated = recompute_stale_ai_masks_for_recipe(&rgba16, w, h, &mut recipe, 96, &models);
        assert_eq!(updated, 1);
        assert!(
            !recipe.masks[0].ai_stale,
            "recomputed mask must clear ai_stale"
        );
        match &recipe.masks[0].sub_masks[0] {
            rawr_core::SubMask::Raster {
                width,
                height,
                alpha_r8,
                source,
                ..
            } => {
                assert_eq!((*width, *height), (w, h));
                assert_eq!(alpha_r8.len(), (w * h) as usize);
                assert!(source.is_some());
                let center_alpha = alpha_r8[(42 * w + 48) as usize];
                let corner_alpha = alpha_r8[0];
                assert!(
                    center_alpha > corner_alpha + 40,
                    "recomputed Face Skin alpha should localize on face (center={center_alpha}, corner={corner_alpha})"
                );
            }
            other => panic!("expected Raster submask, got {other:?}"),
        }

        // Calling again with no stale masks is a zero-work no-op.
        let second = recompute_stale_ai_masks_for_recipe(&rgba16, w, h, &mut recipe, 96, &models);
        assert_eq!(second, 0);
    }

    #[test]
    fn object_prompt_positive_and_negative_points_separate_foreground_from_excluded_region() {
        // Synthetic scene: cool dark studio background with two distinct colored objects:
        // Left: warm crimson box ([0.14..0.44, 0.25..0.75]) -> positive `+` click
        // Right: vivid emerald box ([0.56..0.86, 0.25..0.75]) -> negative `-` click
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let in_left = (0.14..=0.44).contains(&u) && (0.25..=0.75).contains(&v);
                let in_right = (0.56..=0.86).contains(&u) && (0.25..=0.75).contains(&v);
                let (r, g, b) = if in_left {
                    (0.88, 0.20, 0.18)
                } else if in_right {
                    (0.18, 0.78, 0.26)
                } else {
                    (0.18, 0.20, 0.26)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        let prompt = ObjectPromptInput {
            box_uv: None,
            points: vec![
                ObjectPromptPoint {
                    uv: [0.29, 0.50],
                    positive: true,
                },
                ObjectPromptPoint {
                    uv: [0.71, 0.50],
                    positive: false,
                },
            ],
            brush_strokes: Vec::new(),
        };

        let models = ModelManager::new(PathBuf::from("nonexistent_object_prompt_models_dir"));
        let mask = generate_object_prompt_mask(&rgba16, w, h, &prompt, 160, &models);
        assert_eq!(mask.width, w);
        assert_eq!(mask.height, h);

        let fg_avg = avg_mask_rect(&mask, 0.18, 0.30, 0.40, 0.70);
        let excl_avg = avg_mask_rect(&mask, 0.60, 0.30, 0.82, 0.70);
        let bg_avg = avg_mask_rect(&mask, 0.02, 0.02, 0.98, 0.15);

        assert!(
            fg_avg > 180.0,
            "expected `+` foreground object avg alpha > 180, got {fg_avg:.1}"
        );
        assert!(
            excl_avg < 35.0,
            "expected `-` excluded region avg alpha < 35, got {excl_avg:.1}"
        );
        assert!(
            bg_avg < 45.0,
            "expected neutral backdrop avg alpha < 45, got {bg_avg:.1}"
        );

        // Verify AiMaskSource::ObjectPrompt roundtrips through serde & recomputes when stale,
        // while legacy AiMaskSource::ObjectBox remains 100% backwards-compatible.
        let legacy_box_json = r#"{"source_kind":"object_box","box_uv":[0.1,0.2,0.5,0.8]}"#;
        let legacy_parsed: rawr_core::AiMaskSource = serde_json::from_str(legacy_box_json).unwrap();
        assert_eq!(
            legacy_parsed,
            rawr_core::AiMaskSource::ObjectBox {
                box_uv: [0.1, 0.2, 0.5, 0.8]
            }
        );

        let prompt_src = rawr_core::AiMaskSource::ObjectPrompt {
            box_uv: None,
            points: prompt.points.clone(),
            brush_strokes: Vec::new(),
        };
        let prompt_json = serde_json::to_string(&prompt_src).unwrap();
        let prompt_parsed: rawr_core::AiMaskSource = serde_json::from_str(&prompt_json).unwrap();
        assert_eq!(prompt_parsed, prompt_src);

        let mut recipe = rawr_core::EditRecipe::default();
        recipe.masks.push(rawr_core::LocalMask {
            name: "Interactive Object".to_owned(),
            sub_masks: vec![SubMask::Raster {
                label: "Object".to_owned(),
                width: 1,
                height: 1,
                alpha_r8: vec![0],
                op: MaskCombineOp::Add,
                source: Some(prompt_src),
            }],
            ai_stale: true,
            ..Default::default()
        });
        let updated = recompute_stale_ai_masks_for_recipe(&rgba16, w, h, &mut recipe, 160, &models);
        assert_eq!(updated, 1);
        assert!(!recipe.masks[0].ai_stale);
    }

    #[test]
    fn object_prompt_brush_stroke_samples_points_and_isolates_painted_object() {
        // Two objects on neutral dark slate:
        // Painted target object on left ([0.15..0.45, 0.22..0.78]) in warm amber
        // Unpainted distractor on right ([0.62..0.88, 0.22..0.78]) in cool cyan
        let w = 160u32;
        let h = 120u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let in_target = (0.15..=0.45).contains(&u) && (0.22..=0.78).contains(&v);
                let in_other = (0.62..=0.88).contains(&u) && (0.22..=0.78).contains(&v);
                let (r, g, b) = if in_target {
                    (0.90, 0.58, 0.14)
                } else if in_other {
                    (0.16, 0.66, 0.84)
                } else {
                    (0.16, 0.18, 0.22)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba16[idx] = to_u16(r);
                rgba16[idx + 1] = to_u16(g);
                rgba16[idx + 2] = to_u16(b);
                rgba16[idx + 3] = 65535;
            }
        }

        // Dense 30-vertex brush stroke painted diagonally inside the left target object.
        let dense_stroke: Vec<[f32; 2]> = (0..30)
            .map(|i| {
                let t = i as f32 / 29.0;
                [0.20 + 0.20 * t, 0.28 + 0.44 * t]
            })
            .collect();
        let prompt = ObjectPromptInput {
            box_uv: None,
            points: Vec::new(),
            brush_strokes: vec![dense_stroke],
        };

        // Verify brush stroke conversion derives a padded bbox and caps arc-length samples at 12.
        let (derived_box, sampled_pts) = object_people::prepare_object_prompt(&prompt);
        let bbox = derived_box.expect("brush stroke should derive a padded bounding box");
        assert!(bbox[0] < 0.20 && bbox[1] < 0.28 && bbox[2] > 0.40 && bbox[3] > 0.72);
        assert!(
            !sampled_pts.is_empty() && sampled_pts.len() <= 12,
            "expected 1..=12 sampled brush points, got {}",
            sampled_pts.len()
        );
        assert!(sampled_pts.iter().all(|p| p.positive));

        let models = ModelManager::new(PathBuf::from("nonexistent_brush_prompt_models_dir"));
        let mask = generate_object_prompt_mask(&rgba16, w, h, &prompt, 160, &models);
        let painted_avg = avg_mask_rect(&mask, 0.19, 0.28, 0.41, 0.72);
        let unpainted_avg = avg_mask_rect(&mask, 0.66, 0.28, 0.84, 0.72);
        let bg_avg = avg_mask_rect(&mask, 0.02, 0.02, 0.98, 0.14);

        assert!(
            painted_avg > 175.0,
            "expected painted object avg alpha > 175, got {painted_avg:.1}"
        );
        assert!(
            unpainted_avg < 25.0,
            "expected unpainted distractor avg alpha < 25, got {unpainted_avg:.1}"
        );
        assert!(
            bg_avg < 35.0,
            "expected background avg alpha < 35, got {bg_avg:.1}"
        );
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn sam_prompt_encoding_adds_padding_for_points_only_and_omits_for_box() {
        let pts = [
            ObjectPromptPoint {
                uv: [0.25, 0.50],
                positive: true,
            },
            ObjectPromptPoint {
                uv: [0.75, 0.25],
                positive: false,
            },
        ];

        // 1. Points-only prompt MUST append one dummy (0.0, 0.0) padding point with label -1.0.
        let (coords_pts_only, labels_pts_only) =
            onnx_engine::encode_sam_prompt_tensors(None, &pts, 1024, 512);
        assert_eq!(labels_pts_only, vec![1.0, 0.0, -1.0]);
        assert_eq!(coords_pts_only.len(), 6);
        assert!((coords_pts_only[0] - 256.0).abs() < 1e-4);
        assert!((coords_pts_only[1] - 256.0).abs() < 1e-4);
        assert!((coords_pts_only[2] - 768.0).abs() < 1e-4);
        assert!((coords_pts_only[3] - 128.0).abs() < 1e-4);
        assert_eq!(coords_pts_only[4], 0.0);
        assert_eq!(coords_pts_only[5], 0.0);

        // 2. Box + points prompt MUST emit box corners (2.0, 3.0) with NO -1.0 padding point.
        let (coords_box_pts, labels_box_pts) =
            onnx_engine::encode_sam_prompt_tensors(Some([0.10, 0.20, 0.90, 0.80]), &pts, 1000, 500);
        assert_eq!(labels_box_pts, vec![1.0, 0.0, 2.0, 3.0]);
        assert_eq!(coords_box_pts.len(), 8);
        assert!((coords_box_pts[4] - 100.0).abs() < 1e-4);
        assert!((coords_box_pts[5] - 100.0).abs() < 1e-4);
        assert!((coords_box_pts[6] - 900.0).abs() < 1e-4);
        assert!((coords_box_pts[7] - 400.0).abs() < 1e-4);

        // 3. Box-only prompt emits exactly [2.0, 3.0] with no padding point.
        let (coords_box_only, labels_box_only) =
            onnx_engine::encode_sam_prompt_tensors(Some([0.2, 0.3, 0.6, 0.7]), &[], 100, 200);
        assert_eq!(labels_box_only, vec![2.0, 3.0]);
        let expected_box_only = [20.0f32, 60.0, 60.0, 140.0];
        assert_eq!(coords_box_only.len(), expected_box_only.len());
        for (got, exp) in coords_box_only.iter().zip(expected_box_only.iter()) {
            assert!(
                (got - exp).abs() < 1e-4,
                "box coord mismatch: got {got}, expected {exp}"
            );
        }
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn sam_image_fingerprint_distinguishes_changed_images() {
        let w = 64u32;
        let h = 48u32;
        let mut img_a = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                img_a[idx] = (x as u16) * 900;
                img_a[idx + 1] = (y as u16) * 1100;
                img_a[idx + 2] = 24000;
                img_a[idx + 3] = 65535;
            }
        }

        let fp_a1 = onnx_engine::compute_sam_image_fingerprint(&img_a, w, h);
        let fp_a2 = onnx_engine::compute_sam_image_fingerprint(&img_a, w, h);
        assert_eq!(
            fp_a1, fp_a2,
            "identical image must yield deterministic fingerprint"
        );

        // Changing pixel brightness across the image must produce a distinct fingerprint.
        let mut img_b = img_a.clone();
        for ch in img_b.as_chunks_mut::<4>().0 {
            ch[0] = ch[0].saturating_add(500);
        }
        let fp_b = onnx_engine::compute_sam_image_fingerprint(&img_b, w, h);
        assert_ne!(fp_a1, fp_b, "modified pixel values must change fingerprint");

        // Changing dimensions with the same buffer must also produce a distinct fingerprint.
        let fp_rot = onnx_engine::compute_sam_image_fingerprint(&img_a, h, w);
        assert_ne!(fp_a1, fp_rot, "changed dimensions must change fingerprint");
    }

    #[cfg(feature = "onnx")]
    static SESSION_CACHE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(feature = "onnx")]
    #[test]
    fn onnx_session_cache_evicts_lru_by_count_and_byte_budget() {
        use std::time::{Duration, Instant};

        const MB: u64 = 1024 * 1024;
        let now = Instant::now();
        let t0 = now.checked_sub(Duration::from_secs(40)).unwrap_or(now);
        let t1 = t0 + Duration::from_secs(10);
        let t2 = t0 + Duration::from_secs(20);
        let t3 = t0 + Duration::from_secs(30);

        // 1. Pure LRU count-limit eviction: 4 small sessions (> MAX_CACHED_SESSIONS = 3)
        //    must evict only the oldest idle session.
        let count_entries = vec![
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/m1.onnx"),
                last_used: t0,
                file_len: 10 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/m2.onnx"),
                last_used: t1,
                file_len: 10 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/m3.onnx"),
                last_used: t2,
                file_len: 10 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/m4.onnx"),
                last_used: t3,
                file_len: 10 * MB,
                evictable: true,
            },
        ];
        let evicted = onnx_engine::select_lru_eviction_candidates(
            &count_entries,
            std::path::Path::new("models/m4.onnx"),
            onnx_engine::MAX_CACHED_SESSIONS,
            onnx_engine::MAX_CACHED_SESSION_BYTES,
        );
        assert_eq!(evicted, vec![PathBuf::from("models/m1.onnx")]);

        // 2. Pure byte-budget eviction: 3 models totaling 670 MB (> 512 MB budget)
        //    must evict the oldest model (220 MB) to drop total to 450 MB.
        let byte_entries = vec![
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/birefnet.onnx"),
                last_used: t0,
                file_len: 220 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/depth.onnx"),
                last_used: t1,
                file_len: 200 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/denoise.onnx"),
                last_used: t2,
                file_len: 250 * MB,
                evictable: true,
            },
        ];
        let evicted = onnx_engine::select_lru_eviction_candidates(
            &byte_entries,
            std::path::Path::new("models/denoise.onnx"),
            onnx_engine::MAX_CACHED_SESSIONS,
            onnx_engine::MAX_CACHED_SESSION_BYTES,
        );
        assert_eq!(evicted, vec![PathBuf::from("models/birefnet.onnx")]);

        // 3. Oversized single session: always retain the newly loaded `keep_path` even when
        //    its own size exceeds MAX_CACHED_SESSION_BYTES, evicting older idle sessions.
        let oversized_entries = vec![
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/small.onnx"),
                last_used: t0,
                file_len: 50 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/huge.onnx"),
                last_used: t1,
                file_len: 600 * MB,
                evictable: true,
            },
        ];
        let evicted = onnx_engine::select_lru_eviction_candidates(
            &oversized_entries,
            std::path::Path::new("models/huge.onnx"),
            onnx_engine::MAX_CACHED_SESSIONS,
            onnx_engine::MAX_CACHED_SESSION_BYTES,
        );
        assert_eq!(evicted, vec![PathBuf::from("models/small.onnx")]);

        // 4. In-flight protection: never evict a session with `evictable == false`.
        let inflight_entries = vec![
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/busy.onnx"),
                last_used: t0,
                file_len: 300 * MB,
                evictable: false,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/idle.onnx"),
                last_used: t1,
                file_len: 200 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/new.onnx"),
                last_used: t2,
                file_len: 200 * MB,
                evictable: true,
            },
        ];
        let evicted = onnx_engine::select_lru_eviction_candidates(
            &inflight_entries,
            std::path::Path::new("models/new.onnx"),
            onnx_engine::MAX_CACHED_SESSIONS,
            onnx_engine::MAX_CACHED_SESSION_BYTES,
        );
        assert_eq!(evicted, vec![PathBuf::from("models/idle.onnx")]);

        // 5. MobileSAM pairing: loading `sam_mask_decoder_single.onnx` prefers evicting an
        //    unrelated large model before its paired `mobile_sam_image_encoder.onnx`.
        let sam_pair_entries = vec![
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/mobile_sam_image_encoder.onnx"),
                last_used: t0,
                file_len: 40 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/birefnet.onnx"),
                last_used: t1,
                file_len: 480 * MB,
                evictable: true,
            },
            onnx_engine::LruCacheCandidate {
                path: PathBuf::from("models/sam_mask_decoder_single.onnx"),
                last_used: t2,
                file_len: 3 * MB,
                evictable: true,
            },
        ];
        let evicted = onnx_engine::select_lru_eviction_candidates(
            &sam_pair_entries,
            std::path::Path::new("models/sam_mask_decoder_single.onnx"),
            onnx_engine::MAX_CACHED_SESSIONS,
            onnx_engine::MAX_CACHED_SESSION_BYTES,
        );
        assert_eq!(evicted, vec![PathBuf::from("models/birefnet.onnx")]);

        // 6. Real temp-file ONNX sessions through `get_or_load_session`, `loaded_session_stats`,
        //    `evict_idle_sessions`, and `clear_all_cached_sessions`.
        let _serial_guard = SESSION_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = clear_all_cached_sessions();
        assert_eq!(loaded_session_stats(), (0, 0));

        let unique = format!(
            "rawr_session_cache_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&root).unwrap();

        let model_bytes = build_minimal_sigmoid_onnx_model_typed(1, &[1, 1, 4, 4]);
        let expected_len = model_bytes.len() as u64;
        let paths: Vec<PathBuf> = (1..=4)
            .map(|i| {
                let p = root.join(format!("tiny_model_{i}.onnx"));
                std::fs::write(&p, &model_bytes).unwrap();
                p
            })
            .collect();

        // Load 3 models up to MAX_CACHED_SESSIONS = 3.
        for (idx, path) in paths[..3].iter().enumerate() {
            let _session = onnx_engine::get_or_load_session(path)
                .expect("loading temp ONNX model should succeed");
            let (count, bytes) = loaded_session_stats();
            assert_eq!(count, idx + 1);
            assert_eq!(bytes, expected_len * (idx as u64 + 1));
        }

        // Touch model 1 so model 2 becomes LRU, then load model 4 -> count stays capped at 3.
        let _hit = onnx_engine::get_or_load_session(&paths[0]).unwrap();
        drop(_hit);
        let _m4 = onnx_engine::get_or_load_session(&paths[3]).unwrap();
        drop(_m4);
        assert_eq!(loaded_session_stats(), (3, expected_len * 3));

        // Recently used sessions must NOT be evicted with a 60s idle threshold.
        assert_eq!(evict_idle_sessions(Duration::from_secs(60)), 0);
        assert_eq!(loaded_session_stats(), (3, expected_len * 3));

        // Hold one session in-flight (`Arc::strong_count == 2`) while calling
        // `evict_idle_sessions(Duration::ZERO)`: only the 2 idle sessions are evicted.
        let inflight = onnx_engine::get_or_load_session(&paths[3]).unwrap();
        assert_eq!(evict_idle_sessions(Duration::ZERO), 2);
        assert_eq!(loaded_session_stats(), (1, expected_len));

        // Once the in-flight handle is dropped, `evict_idle_sessions(Duration::ZERO)` evicts it.
        drop(inflight);
        assert_eq!(evict_idle_sessions(Duration::ZERO), 1);
        assert_eq!(loaded_session_stats(), (0, 0));

        // Verify `clear_all_cached_sessions` clears resident idle sessions and returns exact count.
        let _reloaded = onnx_engine::get_or_load_session(&paths[0]).unwrap();
        drop(_reloaded);
        assert_eq!(loaded_session_stats(), (1, expected_len));
        assert_eq!(clear_all_cached_sessions(), 1);
        assert_eq!(loaded_session_stats(), (0, 0));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(feature = "onnx"))]
    #[test]
    fn onnx_session_cache_stubs_are_noops_without_onnx_feature() {
        assert_eq!(loaded_session_stats(), (0, 0));
        assert_eq!(evict_idle_sessions(std::time::Duration::ZERO), 0);
        assert_eq!(clear_all_cached_sessions(), 0);
        evict_cached_session(std::path::Path::new("nonexistent.onnx"));
    }
}
