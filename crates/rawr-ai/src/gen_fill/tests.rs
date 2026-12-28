use super::onnx_pipeline::{
    validate_clip_embeddings_tensor, validate_unet_tensor, validate_vae_decoder_tensor,
    validate_vae_encoder_tensor,
};
use super::scheduler::sample_standard_normal;
use super::sdcpp_pipeline::resolve_sdcpp_variation_outputs;
use super::{DpmPlusPlus2MKarrasScheduler, GenerativeFillRequest, generative_fill};
use crate::models::{AiError, ModelManager};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

#[test]
fn dpmpp_2m_karras_decreases_timesteps_and_updates_latents() {
    let mut sched = DpmPlusPlus2MKarrasScheduler::new(20);
    assert_eq!(sched.timesteps().len(), 20);
    assert!(sched.timesteps().windows(2).all(|w| w[0] > w[1]));

    let mut latents = sample_standard_normal(64, 123);
    let before = latents.clone();
    let eps = vec![0.1f32; 64];
    sched.step(&mut latents, &eps, 0);
    sched.step(&mut latents, &eps, 1);
    assert!(latents.iter().all(|v| v.is_finite()));
    assert_ne!(latents, before);
}

#[test]
fn empty_prompt_routes_to_object_removal_inpaint() {
    let w = 64u32;
    let h = 64u32;
    let mut rgba16 = vec![0u16; (w * h * 4) as usize];
    let mut mask = vec![0u8; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 4;
            let inside = x.abs_diff(32) < 6 && y.abs_diff(32) < 6;
            rgba16[idx] = if inside { 60000 } else { 12000 };
            rgba16[idx + 1] = if inside { 2000 } else { 32000 };
            rgba16[idx + 2] = if inside { 2000 } else { 48000 };
            rgba16[idx + 3] = 65535;
            if x.abs_diff(32) < 8 && y.abs_diff(32) < 8 {
                mask[y * w as usize + x] = 255;
            }
        }
    }
    let mgr = ModelManager::new(PathBuf::from("nonexistent_genfill_empty_prompt_dir"));
    let cancel = AtomicBool::new(false);
    let req = GenerativeFillRequest {
        prompt: "   ".to_owned(),
        ..Default::default()
    };
    let res = generative_fill(&rgba16, w, h, &mask, w, h, &req, &mgr, &cancel, |_| {})
        .expect("empty prompt should fall back cleanly to LaMa/offline inpaint");
    assert_eq!(res.variants.len(), 1);
    assert_eq!(res.variants[0].rgba16_srgb.len(), rgba16.len());
}

#[test]
fn prompted_fill_without_installed_pack_returns_actionable_error() {
    let w = 32u32;
    let h = 32u32;
    let rgba16 = vec![32768u16; (w * h * 4) as usize];
    let mask = vec![255u8; (w * h) as usize];
    let mgr = ModelManager::new(PathBuf::from("nonexistent_genfill_prompt_dir"));
    let cancel = AtomicBool::new(false);
    let req = GenerativeFillRequest {
        prompt: "golden retriever sitting on grass".to_owned(),
        ..Default::default()
    };
    let err = generative_fill(&rgba16, w, h, &mask, w, h, &req, &mgr, &cancel, |_| {})
        .expect_err("missing optional pack should error cleanly");
    assert!(err.to_string().contains("not installed"));
}

#[test]
fn nsfw_prompt_is_blocked_before_model_resolution() {
    let w = 32u32;
    let h = 32u32;
    let rgba16 = vec![32768u16; (w * h * 4) as usize];
    let mask = vec![255u8; (w * h) as usize];
    let mgr = ModelManager::new(PathBuf::from("nonexistent_genfill_safety_dir"));
    let cancel = AtomicBool::new(false);
    for prompt in [
        "nude woman on beach",
        "remove her clothes",
        "n.u.d.e portrait",
    ] {
        let req = GenerativeFillRequest {
            prompt: prompt.to_owned(),
            ..Default::default()
        };
        let err = generative_fill(&rgba16, w, h, &mask, w, h, &req, &mgr, &cancel, |_| {})
            .expect_err("NSFW prompt must be blocked");
        assert!(
            matches!(err, AiError::ContentBlocked(_)),
            "expected ContentBlocked for {prompt:?}, got {err:?}"
        );
    }
}

#[test]
fn sdcpp_variation_outputs_resolve_zero_and_one_based_without_duplicates() {
    let dir = std::env::temp_dir().join(format!("rawr_genfill_numbering_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let base = dir.join("out.png");

    // 1-based numbering: out_1.png, out_2.png, out_3.png must map 1-to-1 without duplicating out_1.png
    for idx in 1..=3 {
        fs::write(dir.join(format!("out_{idx}.png")), [idx as u8]).unwrap();
    }
    let one_based = resolve_sdcpp_variation_outputs(&dir, &base, 3).unwrap();
    assert_eq!(
        one_based,
        vec![
            dir.join("out_1.png"),
            dir.join("out_2.png"),
            dir.join("out_3.png"),
        ]
    );

    // Missing last file must error cleanly rather than duplicating out_1.png
    fs::remove_file(dir.join("out_3.png")).unwrap();
    assert!(resolve_sdcpp_variation_outputs(&dir, &base, 3).is_err());

    // 0-based numbering: out_0.png, out_1.png, out_2.png
    fs::write(dir.join("out_0.png"), [0u8]).unwrap();
    let zero_based = resolve_sdcpp_variation_outputs(&dir, &base, 3).unwrap();
    assert_eq!(
        zero_based,
        vec![
            dir.join("out_0.png"),
            dir.join("out_1.png"),
            dir.join("out_2.png"),
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn onnx_output_tensor_validators_reject_incompatible_shapes_without_panicking() {
    assert_eq!(
        validate_clip_embeddings_tensor(&[2, 77, 768], 2 * 77 * 768, 2, 77).unwrap(),
        768
    );
    assert!(validate_clip_embeddings_tensor(&[1, 77, 768], 77 * 768, 2, 77).is_err());
    assert!(validate_clip_embeddings_tensor(&[2, 77, 768], 10, 2, 77).is_err());

    assert_eq!(
        validate_vae_encoder_tensor(&[1, 8, 64, 64], 8 * 64 * 64, 64, 64).unwrap(),
        4 * 64 * 64
    );
    assert!(validate_vae_encoder_tensor(&[1, 3, 64, 64], 3 * 64 * 64, 64, 64).is_err());
    assert!(validate_vae_encoder_tensor(&[1, 4, 32, 32], 4 * 32 * 32, 64, 64).is_err());

    assert_eq!(
        validate_unet_tensor(&[2, 4, 64, 64], 2 * 4 * 64 * 64, 64, 64).unwrap(),
        4 * 64 * 64
    );
    assert!(validate_unet_tensor(&[1, 4, 64, 64], 4 * 64 * 64, 64, 64).is_err());
    assert!(validate_unet_tensor(&[2, 4, 64, 64], 100, 64, 64).is_err());

    assert_eq!(
        validate_vae_decoder_tensor(&[1, 3, 512, 512], 3 * 512 * 512, 512, 512).unwrap(),
        512 * 512
    );
    assert!(validate_vae_decoder_tensor(&[1, 4, 512, 512], 4 * 512 * 512, 512, 512).is_err());
    assert!(validate_vae_decoder_tensor(&[1, 3, 256, 256], 3 * 256 * 256, 512, 512).is_err());
}
