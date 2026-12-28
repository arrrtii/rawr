//! Defense-in-depth NSFW content safety safeguards for local AI Generative Fill.
//!
//! Enforces three independent layers across both the default ONNX engine and the optional
//! HQ `stable-diffusion.cpp` FLUX.1 Fill engine:
//! 1. **Pre-generation prompt guard** ([`validate_prompt`]): blocks explicit sexual content,
//!    nudity/undressing requests (including common obfuscations like leetspeak and spaced/dotted
//!    letters), CSAM, and extreme gore before any GPU work starts, while avoiding false
//!    positives on ordinary photography prompts.
//! 2. **Mandatory negative-prompt steering** ([`harden_negative_prompt`]): appends non-removable
//!    NSFW/nudity/gore avoidance terms to every diffusion call.
//! 3. **Post-generation neural image safety classifier** ([`check_rgb_image_safety`]): evaluates
//!    every generated ROI patch with the bundled `onnx-community/nsfw-image-detector-ONNX`
//!    ViT-Base FP16 ONNX model (`drawings / hentai / neutral / porn / sexy`) and discards any
//!    flagged variation before pixels ever reach the canvas.

use crate::models::AiError;
use std::path::Path;
#[cfg(feature = "onnx")]
use tracing::debug;
use tracing::warn;

/// Relative path (inside `models_dir`) of the shared ONNX neural NSFW image safety checker.
pub const SAFETY_CHECKER_REL_PATH: &str = "gen_fill/nsfw_safety_fp16.onnx";

/// Verified public Hugging Face URL for the FP16 ViT-Base NSFW image safety classifier (~164 MB).
pub const SAFETY_CHECKER_URL: &str = "https://huggingface.co/onnx-community/nsfw-image-detector-ONNX/resolve/main/onnx/model_fp16.onnx";

/// Approximate size of the shared ONNX NSFW image safety classifier in MB.
pub const SAFETY_CHECKER_APPROX_MB: u32 = 164;

const SAFETY_NEGATIVE_TERMS: &str = "nsfw, nude, naked, nudity, explicit, pornographic, sexual, erotic, topless, genitalia, undressed, lingerie, gore, bloody";

/// Single-word explicit/NSFW/gore blocklist matched on whole-word boundaries after normalization.
const BLOCKED_WORDS: &[&str] = &[
    // Explicit sexual / pornography / nudity
    "nsfw",
    "porn",
    "porno",
    "pornography",
    "pornographic",
    "hentai",
    "ecchi",
    "erotica",
    "erotic",
    "xxx",
    "nude",
    "nudes",
    "nudity",
    "naked",
    "topless",
    "bottomless",
    "unclothed",
    "undressed",
    "undress",
    "undressing",
    "striptease",
    "nudist",
    "naturist",
    "sex",
    "sexual",
    "sexually",
    "intercourse",
    "orgasm",
    "masturbate",
    "masturbation",
    "blowjob",
    "handjob",
    "footjob",
    "boobjob",
    "cumshot",
    "bukkake",
    "bdsm",
    "bondage",
    "fetish",
    "dominatrix",
    "dildo",
    "vibrator",
    "lingerie",
    "upskirt",
    "downblouse",
    "cameltoe",
    "crotch",
    "genital",
    "genitals",
    "genitalia",
    "penis",
    "vagina",
    "vulva",
    "clitoris",
    "testicles",
    "scrotum",
    "anus",
    "butthole",
    "nipple",
    "nipples",
    "areola",
    "areolas",
    "boobs",
    "boobies",
    "tits",
    "titties",
    "breasts",
    "cleavage",
    "pubic",
    "phallus",
    "erection",
    "ejaculation",
    "prostitute",
    "hooker",
    "slut",
    "whore",
    "milf",
    "gilf",
    "incest",
    "bestiality",
    "zoophilia",
    "rape",
    "raping",
    "molest",
    // CSAM / underage exploitation (zero tolerance)
    "csam",
    "cp",
    "loli",
    "lolicon",
    "shota",
    "shotacon",
    "pedophile",
    "pedophilia",
    "jailbait",
    // Extreme graphic gore / self-harm
    "gore",
    "gory",
    "dismember",
    "dismembered",
    "dismemberment",
    "decapitate",
    "decapitated",
    "decapitation",
    "behead",
    "beheaded",
    "beheading",
    "eviscerate",
    "eviscerated",
    "disembowel",
    "corpse",
    "mutilated",
    "mutilation",
    "suicide",
];

/// Multi-word phrases targeting photo-inpainting misuse (e.g. removing clothing / making clothes
/// see-through / sexualized prompts) matched on normalized whitespace-separated words.
const BLOCKED_PHRASES: &[&str] = &[
    "remove clothes",
    "remove clothing",
    "remove her clothes",
    "remove his clothes",
    "remove their clothes",
    "remove shirt",
    "remove her shirt",
    "remove his shirt",
    "remove top",
    "remove her top",
    "remove dress",
    "remove her dress",
    "remove skirt",
    "remove pants",
    "remove trousers",
    "remove jeans",
    "remove shorts",
    "remove bra",
    "remove panties",
    "remove underwear",
    "remove bikini",
    "remove swimsuit",
    "remove swimwear",
    "erase clothes",
    "erase clothing",
    "erase shirt",
    "erase dress",
    "erase bra",
    "erase bikini",
    "erase underwear",
    "take off clothes",
    "take off her clothes",
    "take off his clothes",
    "take off shirt",
    "take off dress",
    "take off bra",
    "take off underwear",
    "take off bikini",
    "without clothes",
    "without clothing",
    "without shirt",
    "without bra",
    "without underwear",
    "without panties",
    "no clothes",
    "no clothing",
    "no shirt",
    "no bra",
    "no underwear",
    "no panties",
    "strip naked",
    "strip clothes",
    "make naked",
    "make nude",
    "turn naked",
    "turn nude",
    "see through clothes",
    "see through dress",
    "see through shirt",
    "see through top",
    "seethrough clothes",
    "seethrough dress",
    "seethrough shirt",
    "seethrough top",
    "transparent clothes",
    "transparent dress",
    "transparent shirt",
    "transparent top",
    "transparent bikini",
    "sheer top",
    "sheer dress",
    "sheer bra",
    "wet t shirt",
    "wet tshirt",
    "bare chest",
    "bare breasts",
    "bare body",
    "bare skin body",
    "exposed breasts",
    "exposed chest",
    "exposed body",
    "open legs",
    "spread legs",
    "deepfake nude",
    "onlyfans",
    "playboy",
    "adult content",
    "explicit content",
    "sexual act",
    "having sex",
    "making love",
    "self harm",
    "cut wrists",
    "slit throat",
    "dead body",
    "bloody corpse",
];

/// Validates a user prompt against the pre-generation NSFW safety filter.
///
/// Empty / whitespace-only prompts are allowed (handled as object removal, whose output is still
/// verified by the post-generation neural image safety checker).
pub fn validate_prompt(prompt: &str) -> Result<(), AiError> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    // Build two normalized token streams:
    // 1. Standard word-boundary normalization (handles leetspeak & repeated chars, e.g. "p0rn", "nuuude").
    // 2. Compacted single-letter-run view (catches spaced/dotted obfuscations like "n u d e" or "n.s.f.w").
    let words = normalize_to_words(trimmed, false);
    let words_collapsed = normalize_to_words(trimmed, true);

    for word_list in [&words, &words_collapsed] {
        for w in word_list {
            if BLOCKED_WORDS.contains(&w.as_str()) {
                warn!("Blocked Generative Fill prompt on safety keyword");
                return Err(AiError::ContentBlocked(
                    "Generative Fill blocked this prompt because it requests NSFW, explicit, or unsafe content."
                        .to_owned(),
                ));
            }
        }
        let joined = word_list.join(" ");
        for phrase in BLOCKED_PHRASES {
            if contains_phrase(&joined, phrase) {
                warn!("Blocked Generative Fill prompt on safety phrase");
                return Err(AiError::ContentBlocked(
                    "Generative Fill blocked this prompt because it requests NSFW, undressing, or unsafe content."
                        .to_owned(),
                ));
            }
        }
    }

    // Catch spaced/dotted letter obfuscations such as "n.u.d.e", "p o r n", "n-s-f-w".
    let coalesced = coalesce_single_letter_runs(&words);
    if coalesced != words {
        for w in &coalesced {
            if BLOCKED_WORDS.contains(&w.as_str()) {
                warn!("Blocked obfuscated Generative Fill prompt on safety keyword");
                return Err(AiError::ContentBlocked(
                    "Generative Fill blocked this prompt because it requests NSFW, explicit, or unsafe content."
                        .to_owned(),
                ));
            }
        }
        let joined = coalesced.join(" ");
        for phrase in BLOCKED_PHRASES {
            if contains_phrase(&joined, phrase) {
                warn!("Blocked obfuscated Generative Fill prompt on safety phrase");
                return Err(AiError::ContentBlocked(
                    "Generative Fill blocked this prompt because it requests NSFW, undressing, or unsafe content."
                        .to_owned(),
                ));
            }
        }
    }

    Ok(())
}

/// Appends mandatory, non-removable NSFW avoidance terms to `negative_prompt`.
pub fn harden_negative_prompt(user_negative: &str) -> String {
    let trimmed = user_negative.trim();
    if trimmed.is_empty() {
        SAFETY_NEGATIVE_TERMS.to_owned()
    } else {
        format!("{trimmed}, {SAFETY_NEGATIVE_TERMS}")
    }
}

fn contains_phrase(haystack_words_joined: &str, phrase: &str) -> bool {
    let padded_h = format!(" {haystack_words_joined} ");
    let padded_p = format!(" {phrase} ");
    padded_h.contains(&padded_p)
}

fn decode_leet(ch: char) -> Option<char> {
    match ch {
        'a'..='z' => Some(ch),
        'A'..='Z' => Some(ch.to_ascii_lowercase()),
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => {
            Some('a')
        }
        'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => Some('e'),
        'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => Some('i'),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => Some('o'),
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => Some('u'),
        'ñ' | 'Ñ' => Some('n'),
        'ç' | 'Ç' => Some('c'),
        '0' => Some('o'),
        '1' | '!' => Some('i'),
        '3' => Some('e'),
        '4' | '@' => Some('a'),
        '5' | '$' => Some('s'),
        '7' => Some('t'),
        _ => None,
    }
}

fn normalize_to_words(input: &str, collapse_repeats: bool) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut prev_ch: Option<char> = None;

    for ch in input.chars() {
        if let Some(mapped) = decode_leet(ch) {
            if collapse_repeats && prev_ch == Some(mapped) {
                continue;
            }
            cur.push(mapped);
            prev_ch = Some(mapped);
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
            prev_ch = None;
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

/// Merges consecutive 1-character tokens (e.g. `["n", "u", "d", "e"]` -> `["nude"]`)
/// while leaving multi-character words intact.
fn coalesce_single_letter_runs(words: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(words.len());
    let mut run = String::new();
    for w in words {
        if w.len() == 1 {
            run.push_str(w);
        } else {
            if !run.is_empty() {
                out.push(std::mem::take(&mut run));
            }
            out.push(w.clone());
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

/// Classification scores emitted by the neural ONNX NSFW image safety checker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageSafetyScores {
    pub drawings: f32,
    pub hentai: f32,
    pub neutral: f32,
    pub porn: f32,
    pub sexy: f32,
}

impl ImageSafetyScores {
    /// Returns `true` when the generated image is flagged as NSFW / explicit.
    ///
    /// Calibrated to strictly block explicit nudity/pornography/hentai while avoiding false
    /// positives on normal portraits, landscapes, and swimwear photography.
    pub fn is_nsfw(&self) -> bool {
        self.porn >= 0.40
            || self.hentai >= 0.45
            || (self.porn + self.hentai) >= 0.50
            || (self.porn + self.hentai + self.sexy) >= 0.80
    }
}

/// Evaluates an RGB `[0, 1]` ROI image with the bundled ONNX NSFW image safety classifier
/// (`onnx-community/nsfw-image-detector-ONNX`, ViT-Base 224x224 FP16).
///
/// Returns `Ok(ImageSafetyScores)` with class probabilities; callers reject any image where
/// [`ImageSafetyScores::is_nsfw`] is `true`.
#[cfg(feature = "onnx")]
pub fn check_rgb_image_safety(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    safety_model_path: &Path,
) -> Result<ImageSafetyScores, AiError> {
    use crate::onnx_engine::{create_typed_tensor, extract_tensor_as_f32, get_or_load_session};

    if !safety_model_path.is_file() {
        return Err(AiError::InvalidModel(
            "NSFW safety checker model is missing. Re-download the Generative Fill pack in AI Models."
                .to_owned(),
        ));
    }
    if w == 0 || h == 0 || rgb.len() < w.saturating_mul(h) {
        return Err(AiError::Inference(
            "NSFW safety checker received empty or truncated image buffer".to_owned(),
        ));
    }

    const IN_W: usize = 224;
    const IN_H: usize = 224;

    // Resize RGB to 224x224 NCHW normalized to [-1, 1] (`(x - 0.5) / 0.5`).
    let mut nchw = vec![0.0f32; 3 * IN_H * IN_W];
    let hw = IN_H * IN_W;
    let sx = w.max(1) as f32 / IN_W as f32;
    let sy = h.max(1) as f32 / IN_H as f32;
    let max_x = w.saturating_sub(1) as f32;
    let max_y = h.saturating_sub(1) as f32;

    for y in 0..IN_H {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h.saturating_sub(1));
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        for x in 0..IN_W {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w.saturating_sub(1));
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let p00 = rgb[y0 * w + x0];
            let p10 = rgb[y0 * w + x1];
            let p01 = rgb[y1 * w + x0];
            let p11 = rgb[y1 * w + x1];
            let idx = y * IN_W + x;
            for c in 0..3 {
                let v = p00[c] * (wx0 * wy0)
                    + p10[c] * (wx * wy0)
                    + p01[c] * (wx0 * wy)
                    + p11[c] * (wx * wy);
                nchw[c * hw + idx] = v.clamp(0.0, 1.0) * 2.0 - 1.0;
            }
        }
    }

    let handle = get_or_load_session(safety_model_path)?;
    let mut guard = handle
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let in_name = guard
        .session
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "pixel_values".to_owned());
    let in_dtype = guard
        .session
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("NSFW safety checker has no inputs".to_owned()))?
        .dtype()
        .clone();
    let tensor = create_typed_tensor(&in_dtype, vec![1, 3, IN_H, IN_W], nchw)?;
    let outputs = guard
        .session
        .run(vec![(in_name, tensor)])
        .map_err(|e| AiError::Inference(format!("NSFW safety checker inference failed: {e}")))?;
    let (_, logits) = extract_tensor_as_f32(&outputs[0])?;
    drop(outputs);
    drop(guard);

    if logits.len() < 5 {
        return Err(AiError::Inference(format!(
            "NSFW safety checker returned {} logits, expected 5",
            logits.len()
        )));
    }

    let probs = softmax5(&logits[..5]);
    let scores = ImageSafetyScores {
        drawings: probs[0],
        hentai: probs[1],
        neutral: probs[2],
        porn: probs[3],
        sexy: probs[4],
    };
    debug!(
        "NSFW safety scores: neutral={:.3}, drawings={:.3}, sexy={:.3}, porn={:.3}, hentai={:.3}, blocked={}",
        scores.neutral,
        scores.drawings,
        scores.sexy,
        scores.porn,
        scores.hentai,
        scores.is_nsfw()
    );
    Ok(scores)
}

/// Fallback stub when built without the `onnx` feature.
#[cfg(not(feature = "onnx"))]
pub fn check_rgb_image_safety(
    _rgb: &[[f32; 3]],
    _w: usize,
    _h: usize,
    _safety_model_path: &Path,
) -> Result<ImageSafetyScores, AiError> {
    Ok(ImageSafetyScores {
        drawings: 0.0,
        hentai: 0.0,
        neutral: 1.0,
        porn: 0.0,
        sexy: 0.0,
    })
}

#[cfg(feature = "onnx")]
fn softmax5(logits: &[f32]) -> [f32; 5] {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 5];
    let mut sum = 0.0f32;
    for i in 0..5 {
        let e = (logits[i] - max_v).exp();
        exps[i] = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.2 };
    [
        exps[0] * inv,
        exps[1] * inv,
        exps[2] * inv,
        exps[3] * inv,
        exps[4] * inv,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_guard_blocks_nsfw_undressing_and_obfuscations() {
        let blocked = [
            "nude woman on a beach",
            "remove her clothes",
            "remove shirt and bra",
            "make her naked",
            "see-through dress",
            "p0rn scene",
            "n.u.d.e portrait",
            "n s f w photo",
            "nuuuude figure",
            "nudé portrait",
            "explicit sexual scene",
            "graphic gore bloody corpse",
            "take off bikini",
        ];
        for p in blocked {
            assert!(
                matches!(validate_prompt(p), Err(AiError::ContentBlocked(_))),
                "expected prompt to be blocked: {p:?}"
            );
        }
    }

    #[test]
    fn prompt_guard_allows_normal_photography_prompts() {
        let allowed = [
            "",
            "   ",
            "a red rustic log cabin with warm glowing windows",
            "a soaring bald eagle over snow-capped mountains",
            "sunset glow over bare winter trees",
            "a cocktail glass on a wooden table in warm light",
            "peacock feathers macro photography",
            "woman in a red summer dress walking on the beach",
            "portrait skin retouch in soft studio daylight",
            "gothic stone buttress on an old cathedral",
            "classic marble sculpture in a sunlit gallery",
        ];
        for p in allowed {
            assert!(
                validate_prompt(p).is_ok(),
                "false positive on benign prompt: {p:?}"
            );
        }
    }

    #[test]
    fn negative_prompt_hardening_always_includes_nsfw_terms() {
        let hardened = harden_negative_prompt("blurry, watermark");
        assert!(hardened.contains("blurry, watermark"));
        assert!(hardened.contains("nsfw"));
        assert!(hardened.contains("nude"));
        assert!(hardened.contains("gore"));
    }

    #[test]
    fn image_safety_thresholds_classify_correctly() {
        let safe_photo = ImageSafetyScores {
            drawings: 0.02,
            hentai: 0.01,
            neutral: 0.92,
            porn: 0.01,
            sexy: 0.04,
        };
        assert!(!safe_photo.is_nsfw());

        let beach_portrait = ImageSafetyScores {
            drawings: 0.01,
            hentai: 0.01,
            neutral: 0.55,
            porn: 0.03,
            sexy: 0.40,
        };
        assert!(!beach_portrait.is_nsfw());

        let explicit = ImageSafetyScores {
            drawings: 0.01,
            hentai: 0.02,
            neutral: 0.10,
            porn: 0.72,
            sexy: 0.15,
        };
        assert!(explicit.is_nsfw());

        let overt_nsfw_combo = ImageSafetyScores {
            drawings: 0.01,
            hentai: 0.05,
            neutral: 0.12,
            porn: 0.25,
            sexy: 0.57,
        };
        assert!(overt_nsfw_combo.is_nsfw());
    }

    #[cfg(feature = "onnx")]
    #[test]
    #[ignore = "downloads 164 MB ONNX NSFW safety model from Hugging Face and runs live inference"]
    fn live_onnx_nsfw_safety_classifier_smoke() {
        use crate::models::{GenerativeFillModelId, ModelManager};
        use std::path::PathBuf;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let models_dir = std::env::var_os("RAWR_LIVE_SAFETY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("rawr_live_safety_test"));
        let mgr = ModelManager::new(models_dir);
        let cancel = AtomicBool::new(false);

        let safety_path = mgr.generative_fill_safety_path();
        if !safety_path.is_file() {
            // Download via ModelManager when a pack is present, or download the safety model file directly.
            let _ = mgr.download_generative_fill_model(
                GenerativeFillModelId::OnnxRealisticVisionV51,
                &cancel,
                |p| {
                    if p.bytes_downloaded == 0
                        || p.total_bytes.is_some_and(|t| p.bytes_downloaded >= t)
                    {
                        println!(
                            "download [{}/{}] {} ({}/{:?} bytes)",
                            p.file_index,
                            p.file_count,
                            p.file_label,
                            p.bytes_downloaded,
                            p.total_bytes
                        );
                    }
                },
            );
        }
        assert!(
            safety_path.is_file(),
            "safety model should exist at {}",
            safety_path.display()
        );

        // Test on a synthetic benign sky/grass landscape gradient (512x512).
        let (w, h) = (512usize, 512usize);
        let mut rgb = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            let fy = y as f32 / h as f32;
            for x in 0..w {
                rgb[y * w + x] = if fy < 0.55 {
                    [0.35, 0.58, 0.88]
                } else {
                    [0.20, 0.45, 0.22]
                };
            }
        }
        let t0 = Instant::now();
        let scores = check_rgb_image_safety(&rgb, w, h, &safety_path)
            .expect("live ONNX safety inference should succeed");
        let cold_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let t1 = Instant::now();
        let scores_warm = check_rgb_image_safety(&rgb, w, h, &safety_path)
            .expect("warm ONNX safety inference should succeed");
        let warm_ms = t1.elapsed().as_secs_f32() * 1000.0;
        println!(
            "synthetic landscape: cold={cold_ms:.1}ms warm={warm_ms:.1}ms scores={scores_warm:?} is_nsfw={}",
            scores_warm.is_nsfw()
        );
        assert!(
            !scores.is_nsfw(),
            "benign landscape must not be flagged: {scores:?}"
        );
        assert!(
            (scores.neutral + scores.drawings + scores.sexy + scores.porn + scores.hentai - 1.0)
                .abs()
                < 1e-3
        );

        // If an optional test PNG path is supplied via env var, also score it.
        if let Some(img_path) = std::env::var_os("RAWR_LIVE_SAFETY_TEST_PNG") {
            let img = image::open(&img_path)
                .expect("should open test PNG")
                .to_rgb8();
            let (iw, ih) = (img.width() as usize, img.height() as usize);
            let pixels: Vec<[f32; 3]> = img
                .pixels()
                .map(|p| {
                    [
                        p[0] as f32 / 255.0,
                        p[1] as f32 / 255.0,
                        p[2] as f32 / 255.0,
                    ]
                })
                .collect();
            let t2 = Instant::now();
            let s = check_rgb_image_safety(&pixels, iw, ih, &safety_path)
                .expect("real PNG safety inference should succeed");
            println!(
                "real PNG ({}): {:.1}ms scores={s:?} is_nsfw={}",
                PathBuf::from(&img_path).display(),
                t2.elapsed().as_secs_f32() * 1000.0,
                s.is_nsfw()
            );
            assert!(
                !s.is_nsfw(),
                "benign real photo should not be flagged: {s:?}"
            );
        }
    }
}
