//! Render the stable English labels from rawr-ai, including labels in old sidecars.
//! Preserve the model name, provider and any unknown backend verbatim.

use super::{current, tr};
use rawr_ai::{AiMaskTarget, PeopleMaskPart};

pub(crate) fn engine_label(label: &str) -> String {
    if current().code == "en" {
        return label.to_owned();
    }
    // A cached layer may include the camera decoder followed by a processing tag.
    for tag in [
        "AI/NLM Denoised",
        "AI Reflection Removal",
        "Offline Lanczos3 + Edge-Adaptive SR 2x",
    ] {
        if let Some(decoder) = label.strip_suffix(tag).and_then(|s| s.strip_suffix(" + ")) {
            return format!("{} + {}", single_engine(decoder), tr(tag));
        }
    }
    if let Some(inner) = label
        .strip_prefix("Under-Eyes Tear-Trough (")
        .and_then(|s| s.strip_suffix(')'))
    {
        return tr_format!("Under-Eyes Tear-Trough ({0})", single_engine(inner));
    }
    if let Some(pair) = label
        .strip_prefix("Background People (")
        .and_then(|s| s.strip_suffix(')'))
    {
        // Face engines can themselves contain " + " (e.g. "ONNX YuNet + SFace").
        for face in [
            "ONNX YuNet + SFace",
            "ONNX YuNet",
            "Heuristic + ONNX SFace",
            "Built-in Heuristic",
        ] {
            if let Some(subject) = pair.strip_prefix(face).and_then(|s| s.strip_prefix(" + ")) {
                return tr_format!(
                    "Background People ({0} + {1})",
                    tr(face),
                    single_engine(subject)
                );
            }
        }
    }
    if let Some(base) = label.strip_suffix(" (People)") {
        return format!("{} ({})", single_engine(base), tr("People"));
    }
    single_engine(label)
}

fn single_engine(label: &str) -> String {
    if let Some(part) = label
        .strip_prefix("Offline YCbCr/OKLab People ")
        .and_then(|s| s.strip_suffix(" Engine"))
    {
        return tr_format!("Offline YCbCr/OKLab People {0} Engine", tr(part));
    }
    if let Some(part) = label
        .strip_prefix("Offline People ")
        .and_then(|s| s.strip_suffix(" (Empty Input)"))
    {
        return tr_format!("Offline People {0} (Empty Input)", tr(part));
    }
    if let Some((model, provider)) = label
        .strip_prefix("ONNX ")
        .and_then(|s| s.rsplit_once(" • "))
    {
        if let Some(model) = model.strip_suffix(" Background") {
            return format!("ONNX {model} {} • {provider}", tr("Background"));
        }
        // Model names may contain parentheses themselves, e.g. "(FP16)".
        if let Some((model, detail)) = model.strip_suffix(')').and_then(|s| s.rsplit_once(" ("))
            && let Some(localized) = mask_detail(detail)
        {
            return format!("ONNX {model} ({localized}) • {provider}");
        }
    }
    if label.starts_with("Offline ")
        || matches!(
            label,
            "Built-in Heuristic"
                | "Heuristic + ONNX SFace"
                | "Adaptive AI Engine"
                | "Under-Eyes Engine (Empty)"
                | "AI/NLM Denoised"
                | "AI Reflection Removal"
                | "Background People (Empty Input)"
        )
    {
        return tr(label).to_owned();
    }
    label.to_owned()
}

fn mask_detail(detail: &str) -> Option<String> {
    if let Some(points) = detail.strip_suffix(" pts") {
        if let Some(n) = points.strip_prefix("Cached Encoder + ") {
            return Some(tr_format!(
                "Cached Encoder + {0} pts",
                n.parse::<usize>().ok()?
            ));
        }
        if let Some(n) = points.strip_prefix("Box + ") {
            return Some(tr_format!("Box + {0} pts", n.parse::<usize>().ok()?));
        }
        return Some(tr_format!("{0} pts", points.parse::<usize>().ok()?));
    }
    if let Some((part, faces)) = detail.rsplit_once(", ")
        && let Some(n) = faces
            .strip_suffix(" face")
            .or_else(|| faces.strip_suffix(" faces"))
        && PeopleMaskPart::ALL.iter().any(|p| p.label() == part)
    {
        return Some(tr_format!(
            "{0}, faces: {1}",
            tr(part),
            n.parse::<usize>().ok()?
        ));
    }
    if matches!(
        detail,
        "Box Prompt" | "Cached Encoder" | "Cached Encoder + Box" | "Box Crop"
    ) || PeopleMaskPart::ALL.iter().any(|p| p.label() == detail)
        || AiMaskTarget::ALL.iter().any(|p| p.short_label() == detail)
    {
        return Some(tr(detail).to_owned());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::{LANGUAGES, select};

    #[test]
    fn translated_engine_details_preserve_technical_names_and_counts() {
        let model = "ONNX SegFormer-B5 Face Parsing (FP16)";
        let provider = "TensorRT-RTX (GPU)";
        let offline = "Offline Lanczos3 + Edge-Adaptive SR 2x";
        for language in &LANGUAGES {
            select(Some(language.code));
            let original = format!("{model} (Face Skin, 2 faces) • {provider}");
            assert_eq!(
                engine_label(&format!("{model} • {provider}")),
                format!("{model} • {provider}")
            );
            assert_eq!(engine_label("My Engine (Custom)"), "My Engine (Custom)");
            assert_eq!(
                engine_label("LibRaw + AI/NLM Denoised"),
                format!("LibRaw + {}", tr("AI/NLM Denoised"))
            );
            assert_eq!(engine_label(offline), tr(offline));
            assert!(engine_label(offline).contains("Lanczos3"));
            if language.code == "en" {
                assert_eq!(engine_label(&original), original);
                continue;
            }
            assert_ne!(engine_label(offline), offline);
            let detail = tr_format!("{0}, faces: {1}", tr("Face Skin"), 2);
            assert_eq!(
                engine_label(&original),
                format!("{model} ({detail}) • {provider}")
            );
            let mode = tr_format!("Cached Encoder + {0} pts", 3);
            assert_eq!(
                engine_label("ONNX MobileSAM (Cached Encoder + 3 pts) • CUDA"),
                format!("ONNX MobileSAM ({mode}) • CUDA"),
            );
            let eyes = tr_format!("Offline YCbCr/OKLab People {0} Engine", tr("Eyes"));
            assert_eq!(
                engine_label("Under-Eyes Tear-Trough (Offline YCbCr/OKLab People Eyes Engine)"),
                tr_format!("Under-Eyes Tear-Trough ({0})", eyes),
            );
        }
        select(Some("en"));
    }
}
