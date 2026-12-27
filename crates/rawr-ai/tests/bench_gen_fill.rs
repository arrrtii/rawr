//! End-to-end performance and quality benchmark for local AI Generative Fill.
//!
//! Run with:
//! ```powershell
//! $env:RAWR_BENCH_MODELS_DIR="...\test_models"
//! $env:RAWR_BENCH_OUT_DIR="...\gen_fill_bench"
//! cargo test -p rawr-ai --release --test bench_gen_fill -- --ignored --nocapture --test-threads=1
//! ```
//! Set `RAWR_BENCH_HQ=1` to also benchmark the optional `SdCppFlux1FillQ4` (FLUX.1 Fill GGUF) pack.

use image::{Rgb, RgbImage};
use rawr_ai::{
    GenerativeFillModelId, GenerativeFillRequest, ModelManager, generative_fill,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn env_dir(var: &str, default_name: &str) -> PathBuf {
    std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(default_name))
}

/// Loads a clean photographic crop from `assets/screenshots/develop.jpg` (the central photo
/// viewport showing autumn aspens and Mount Moran) into sRGB `RGBA16`.
fn load_test_photo_rgba16() -> (u32, u32, Vec<u16>) {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let shot_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("screenshots")
        .join("develop.jpg");
    let img = image::open(&shot_path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", shot_path.display()))
        .to_rgb8();
    let (sw, sh) = img.dimensions();
    // Crop strictly inside the center photo viewport (excluding UI chrome around edges).
    let x0 = (sw as f32 * 0.22) as u32;
    let y0 = (sh as f32 * 0.14) as u32;
    let cw = (sw as f32 * 0.54) as u32;
    let ch = (sh as f32 * 0.62) as u32;
    let cw = cw.min(sw - x0);
    let ch = ch.min(sh - y0);

    let mut rgba16 = Vec::with_capacity((cw * ch * 4) as usize);
    for y in y0..(y0 + ch) {
        for x in x0..(x0 + cw) {
            let p = img.get_pixel(x, y);
            rgba16.push(u16::from(p[0]) * 257);
            rgba16.push(u16::from(p[1]) * 257);
            rgba16.push(u16::from(p[2]) * 257);
            rgba16.push(65535);
        }
    }
    (cw, ch, rgba16)
}

fn make_ellipse_mask(w: u32, h: u32, cx: f32, cy: f32, rx: f32, ry: f32) -> Vec<u8> {
    let mut mask = vec![0u8; (w * h) as usize];
    for y in 0..h {
        let ny = (y as f32 / h as f32 - cy) / ry;
        for x in 0..w {
            let nx = (x as f32 / w as f32 - cx) / rx;
            let d = nx * nx + ny * ny;
            if d <= 1.0 {
                mask[(y * w + x) as usize] = 255;
            }
        }
    }
    mask
}

fn save_rgba16_png(path: &Path, w: u32, h: u32, rgba16: &[u16]) {
    let mut img = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let r = ((u32::from(rgba16[i]) * 255 + 32768) / 65535) as u8;
            let g = ((u32::from(rgba16[i + 1]) * 255 + 32768) / 65535) as u8;
            let b = ((u32::from(rgba16[i + 2]) * 255 + 32768) / 65535) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    img.save(path).expect("save output PNG");
}

fn save_comparison_strip(
    path: &Path,
    w: u32,
    h: u32,
    orig: &[u16],
    mask: &[u8],
    variants: &[&[u16]],
) {
    let panels = 2 + variants.len() as u32;
    let mut strip = RgbImage::new(w * panels, h);

    // Panel 0: Original
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let r = ((u32::from(orig[i]) * 255 + 32768) / 65535) as u8;
            let g = ((u32::from(orig[i + 1]) * 255 + 32768) / 65535) as u8;
            let b = ((u32::from(orig[i + 2]) * 255 + 32768) / 65535) as u8;
            strip.put_pixel(x, y, Rgb([r, g, b]));

            // Panel 1: Original + ruby mask overlay
            let m = mask[(y * w + x) as usize] as f32 / 255.0;
            let mr = ((r as f32) * (1.0 - 0.55 * m) + 235.0 * (0.55 * m)).round() as u8;
            let mg = ((g as f32) * (1.0 - 0.55 * m) + 40.0 * (0.55 * m)).round() as u8;
            let mb = ((b as f32) * (1.0 - 0.55 * m) + 60.0 * (0.55 * m)).round() as u8;
            strip.put_pixel(w + x, y, Rgb([mr, mg, mb]));
        }
    }

    for (v_idx, var) in variants.iter().enumerate() {
        let ox = (2 + v_idx as u32) * w;
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let r = ((u32::from(var[i]) * 255 + 32768) / 65535) as u8;
                let g = ((u32::from(var[i + 1]) * 255 + 32768) / 65535) as u8;
                let b = ((u32::from(var[i + 2]) * 255 + 32768) / 65535) as u8;
                strip.put_pixel(ox + x, y, Rgb([r, g, b]));
            }
        }
    }

    strip.save(path).expect("save comparison strip PNG");
}

struct QualityMetrics {
    outside_changed_px: usize,
    inside_mean_delta: f64,
    inside_std_luma: f64,
    seam_jump_rgb: f64,
}

fn evaluate_quality(
    w: usize,
    h: usize,
    orig: &[u16],
    filled: &[u16],
    mask: &[u8],
) -> QualityMetrics {
    // Dilate mask by 18px to ignore legitimate 2-pass feathered rim pixels when checking bit-exact outside.
    let mut dilated = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] > 0 {
                let y0 = y.saturating_sub(18);
                let y1 = (y + 18).min(h - 1);
                let x0 = x.saturating_sub(18);
                let x1 = (x + 18).min(w - 1);
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        dilated[yy * w + xx] = true;
                    }
                }
            }
        }
    }

    let mut outside_changed_px = 0usize;
    let mut inside_delta_sum = 0.0f64;
    let mut inside_luma = Vec::new();
    let mut seam_jump_sum = 0.0f64;
    let mut seam_count = 0usize;

    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            let i = p * 4;
            if !dilated[p] && orig[i..i + 4] != filled[i..i + 4] {
                outside_changed_px += 1;
            }
            if mask[p] >= 200 {
                let dr = (orig[i] as f64 - filled[i] as f64).abs() / 65535.0;
                let dg = (orig[i + 1] as f64 - filled[i + 1] as f64).abs() / 65535.0;
                let db = (orig[i + 2] as f64 - filled[i + 2] as f64).abs() / 65535.0;
                inside_delta_sum += (dr + dg + db) / 3.0;
                let luma = (0.2126 * filled[i] as f64
                    + 0.7152 * filled[i + 1] as f64
                    + 0.0722 * filled[i + 2] as f64)
                    / 65535.0;
                inside_luma.push(luma);
            }
            // Boundary seam pixel: inside mask adjacent to an unmasked pixel.
            if mask[p] >= 200 && x + 1 < w && y + 1 < h {
                for nb in [p + 1, p + w] {
                    if mask[nb] == 0 {
                        let ni = nb * 4;
                        let jump = ((filled[i] as f64 - filled[ni] as f64).abs()
                            + (filled[i + 1] as f64 - filled[ni + 1] as f64).abs()
                            + (filled[i + 2] as f64 - filled[ni + 2] as f64).abs())
                            / (3.0 * 65535.0);
                        seam_jump_sum += jump;
                        seam_count += 1;
                    }
                }
            }
        }
    }

    let n = inside_luma.len().max(1) as f64;
    let mean_luma = inside_luma.iter().sum::<f64>() / n;
    let var_luma = inside_luma
        .iter()
        .map(|&v| (v - mean_luma).powi(2))
        .sum::<f64>()
        / n;

    QualityMetrics {
        outside_changed_px,
        inside_mean_delta: inside_delta_sum / n,
        inside_std_luma: var_luma.sqrt(),
        seam_jump_rgb: if seam_count > 0 {
            seam_jump_sum / seam_count as f64
        } else {
            0.0
        },
    }
}

fn pairwise_inside_diff(a: &[u16], b: &[u16], mask: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for (p, &m) in mask.iter().enumerate() {
        if m >= 200 {
            let i = p * 4;
            let d = ((a[i] as f64 - b[i] as f64).abs()
                + (a[i + 1] as f64 - b[i + 1] as f64).abs()
                + (a[i + 2] as f64 - b[i + 2] as f64).abs())
                / (3.0 * 65535.0);
            sum += d;
            cnt += 1;
        }
    }
    if cnt == 0 { 0.0 } else { sum / cnt as f64 }
}

fn benchmark_model(
    mgr: &ModelManager,
    out_dir: &Path,
    model_id: GenerativeFillModelId,
    tag: &str,
    w: u32,
    h: u32,
    orig: &[u16],
) {
    let cancel = AtomicBool::new(false);
    if !mgr.is_generative_fill_installed(model_id) {
        println!("\n=== Downloading {} ===", model_id.label());
        let dl_start = Instant::now();
        let mut last_print = Instant::now();
        mgr.download_generative_fill_model(model_id, &cancel, |p| {
            if last_print.elapsed().as_secs_f32() >= 2.0
                || p.total_bytes.is_some_and(|t| p.bytes_downloaded >= t)
            {
                let mb = p.bytes_downloaded as f64 / 1_048_576.0;
                let tot = p
                    .total_bytes
                    .map(|t| format!("{:.1} MB", t as f64 / 1_048_576.0))
                    .unwrap_or_else(|| "?".to_owned());
                println!(
                    "  [{}/{}] {} : {:.1} MB / {}",
                    p.file_index, p.file_count, p.file_label, mb, tot
                );
                last_print = Instant::now();
            }
        })
        .expect("download generative fill pack");
        println!(
            "Downloaded {} in {:.1}s ({:.1} MB on disk)",
            model_id.label(),
            dl_start.elapsed().as_secs_f32(),
            mgr.installed_generative_fill_size_bytes(model_id)
                .unwrap_or(0) as f64
                / 1_048_576.0
        );
    } else {
        println!(
            "\n=== {} already installed ({:.1} MB) ===",
            model_id.label(),
            mgr.installed_generative_fill_size_bytes(model_id)
                .unwrap_or(0) as f64
                / 1_048_576.0
        );
    }

    let cases = [
        (
            "cabin",
            "a red rustic log cabin with pitched wooden roof and warm glowing windows on a grassy meadow, photorealistic daylight photography",
            make_ellipse_mask(w, h, 0.50, 0.78, 0.17, 0.15),
            3usize,
            20u32,
            42u64,
        ),
        (
            "clouds_birds",
            "a soaring bald eagle and wispy sunlit clouds in a clear blue mountain sky, crisp wildlife photography",
            make_ellipse_mask(w, h, 0.34, 0.22, 0.18, 0.12),
            2usize,
            20u32,
            101u64,
        ),
    ];

    for (name, prompt, mask, num_vars, steps, seed) in cases {
        println!(
            "\n--- [{tag}] Case '{name}': {num_vars} vars, {steps} steps, image={w}x{h} ---"
        );
        let req = GenerativeFillRequest {
            prompt: prompt.to_owned(),
            model_id,
            num_variations: num_vars,
            seed,
            steps,
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut last_stage = String::new();
        let mut stage_start = Instant::now();
        let res = generative_fill(
            orig,
            w,
            h,
            &mask,
            w,
            h,
            &req,
            mgr,
            &cancel,
            |p| {
                if p.step <= 1 || p.step == p.total_steps || p.step % 5 == 0 {
                    let stage_prefix = p.stage.split('·').next().unwrap_or(&p.stage).trim();
                    if stage_prefix != last_stage {
                        if !last_stage.is_empty() {
                            println!(
                                "  stage '{}' took {:.2}s",
                                last_stage,
                                stage_start.elapsed().as_secs_f32()
                            );
                        }
                        last_stage = stage_prefix.to_owned();
                        stage_start = Instant::now();
                    }
                    println!("  progress: {} ({:.2}s)", p.stage, t0.elapsed().as_secs_f32());
                }
            },
        )
        .expect("generative_fill failed");

        let total_s = t0.elapsed().as_secs_f32();
        let per_var_s = total_s / res.variants.len().max(1) as f32;
        println!(
            "  DONE in {:.2}s ({:.2}s/var) via {}",
            total_s, per_var_s, res.engine_label
        );

        assert_eq!(res.variants.len(), num_vars);
        for (vi, v) in res.variants.iter().enumerate() {
            let m = evaluate_quality(w as usize, h as usize, orig, &v.rgba16_srgb, &mask);
            println!(
                "  var {} (seed {}): outside_changed={} px, inside_delta={:.3}, luma_std={:.3}, seam_jump={:.3}",
                vi + 1,
                v.seed,
                m.outside_changed_px,
                m.inside_mean_delta,
                m.inside_std_luma,
                m.seam_jump_rgb
            );
            assert_eq!(
                m.outside_changed_px, 0,
                "pixels outside feathered mask must be bit-exact"
            );
            assert!(
                m.inside_std_luma > 0.02,
                "generated patch collapsed to flat color (std={:.4})",
                m.inside_std_luma
            );
            assert!(
                m.inside_mean_delta > 0.015,
                "generated patch barely changed from input (delta={:.4})",
                m.inside_mean_delta
            );
        }

        if res.variants.len() >= 2 {
            let diff01 = pairwise_inside_diff(
                &res.variants[0].rgba16_srgb,
                &res.variants[1].rgba16_srgb,
                &mask,
            );
            println!("  variation diversity (var1 vs var2 inside mask): {:.3}", diff01);
            assert!(
                diff01 > 0.01,
                "variations with distinct seeds should differ (diff={diff01:.4})"
            );
        }

        let var_slices: Vec<&[u16]> = res
            .variants
            .iter()
            .map(|v| v.rgba16_srgb.as_slice())
            .collect();
        let strip_path = out_dir.join(format!("{tag}_{name}_strip.png"));
        save_comparison_strip(&strip_path, w, h, orig, &mask, &var_slices);
        save_rgba16_png(
            &out_dir.join(format!("{tag}_{name}_var1.png")),
            w,
            h,
            &res.variants[0].rgba16_srgb,
        );
        println!("  saved comparison strip: {}", strip_path.display());
    }
}

#[test]
#[ignore = "downloads real multi-GB weights and runs live GPU Generative Fill benchmark"]
fn bench_generative_fill_live() {
    let models_dir = env_dir("RAWR_BENCH_MODELS_DIR", "rawr_bench_models");
    let out_dir = env_dir("RAWR_BENCH_OUT_DIR", "rawr_bench_out");
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    let (w, h, orig) = load_test_photo_rgba16();
    println!("Loaded test photo crop: {}x{}", w, h);
    save_rgba16_png(&out_dir.join("input_orig.png"), w, h, &orig);

    let mgr = ModelManager::new(models_dir);

    // 0. Empty prompt fast-path benchmark (uses LaMa if installed, else installed Gen Fill pack,
    //    else built-in offline inpaint fallback).
    if std::env::var("RAWR_BENCH_SKIP_ONNX").as_deref() != Ok("1") {
        let mask = make_ellipse_mask(w, h, 0.52, 0.72, 0.09, 0.08);
        let cancel = AtomicBool::new(false);
        let req = GenerativeFillRequest {
            prompt: String::new(),
            num_variations: 1,
            steps: 16,
            ..Default::default()
        };
        let t0 = Instant::now();
        let res = generative_fill(&orig, w, h, &mask, w, h, &req, &mgr, &cancel, |_| {})
            .expect("empty prompt removal");
        println!(
            "\n--- [empty_prompt] {:.1} ms via {} ---",
            t0.elapsed().as_secs_f32() * 1000.0,
            res.engine_label
        );
        let m = evaluate_quality(w as usize, h as usize, &orig, &res.variants[0].rgba16_srgb, &mask);
        println!(
            "  outside_changed={} px, inside_delta={:.3}, luma_std={:.3}, seam_jump={:.3}",
            m.outside_changed_px, m.inside_mean_delta, m.inside_std_luma, m.seam_jump_rgb
        );
        assert_eq!(m.outside_changed_px, 0);
        save_comparison_strip(
            &out_dir.join("empty_prompt_strip.png"),
            w,
            h,
            &orig,
            &mask,
            &[&res.variants[0].rgba16_srgb],
        );

        // 1. Option A (Default): Pure ONNX Runtime Realistic Vision V5.1 FP16
        benchmark_model(
            &mgr,
            &out_dir,
            GenerativeFillModelId::OnnxRealisticVisionV51,
            "onnx_rv51",
            w,
            h,
            &orig,
        );
    }

    // 2. Option B (Optional HQ): FLUX.1 Fill Q4 GGUF via stable-diffusion.cpp
    if std::env::var("RAWR_BENCH_HQ").as_deref() == Ok("1") {
        benchmark_model(
            &mgr,
            &out_dir,
            GenerativeFillModelId::SdCppFlux1FillQ4,
            "sdcpp_flux_hq",
            w,
            h,
            &orig,
        );
    }
}
