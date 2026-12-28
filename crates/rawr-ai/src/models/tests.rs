use super::download::{validate_download_content_type, validate_onnx_protobuf_header};
use super::{AiError, GenerativeFillBackend, GenerativeFillModelId, ModelManager};
use std::fs;
use std::sync::atomic::AtomicBool;

#[test]
fn onnx_header_and_content_type_reject_html_and_json() {
    assert!(validate_download_content_type("text/html; charset=utf-8", "test").is_err());
    assert!(validate_download_content_type("text/plain", "test").is_err());
    assert!(validate_download_content_type("application/octet-stream", "test").is_ok());

    assert!(validate_onnx_protobuf_header(b"<!DOCTYPE html><html>", "test").is_err());
    assert!(validate_onnx_protobuf_header(b"{\"error\":\"rate limited\"}", "test").is_err());
    assert!(validate_onnx_protobuf_header(b"429 Too Many Requests", "test").is_err());
    // Valid ONNX ModelProto starting with ir_version = 8 (0x08 0x08) + producer_name
    assert!(
        validate_onnx_protobuf_header(&[0x08, 0x08, 0x12, 0x04, b'o', b'n', b'n', b'x'], "test")
            .is_ok()
    );
}

#[test]
fn generative_fill_catalog_install_resolve_and_delete() {
    let catalog = ModelManager::generative_fill_catalog();
    assert_eq!(catalog.len(), 2);
    assert_eq!(catalog[0].id, GenerativeFillModelId::OnnxRealisticVisionV51);
    assert_eq!(catalog[0].backend, GenerativeFillBackend::Onnx);
    assert_eq!(catalog[1].id, GenerativeFillModelId::SdCppFlux1FillQ4);
    assert_eq!(catalog[1].backend, GenerativeFillBackend::SdCppGguf);
    assert_eq!(
        GenerativeFillModelId::default(),
        GenerativeFillModelId::OnnxRealisticVisionV51
    );

    for spec in &catalog {
        assert!(!spec.license.is_empty());
        assert!(spec.approx_size_mb >= 1000);
        assert!(!spec.files.is_empty());
        for f in &spec.files {
            assert!(f.download_url.starts_with("https://huggingface.co/"));
        }
    }

    let unique = format!(
        "rawr_genfill_models_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let root = std::env::temp_dir().join(unique);
    let mgr = ModelManager::new(root.clone());

    assert!(!mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51));
    assert!(!mgr.is_generative_fill_installed(GenerativeFillModelId::SdCppFlux1FillQ4));
    assert_eq!(
        mgr.resolve_generative_fill(GenerativeFillModelId::OnnxRealisticVisionV51),
        None
    );

    // Populate all ONNX pack files and verify safety model is required when `onnx` is enabled.
    let onnx_spec =
        ModelManager::generative_fill_spec(GenerativeFillModelId::OnnxRealisticVisionV51);
    let onnx_dir = mgr.generative_fill_dir(GenerativeFillModelId::OnnxRealisticVisionV51);
    for f in &onnx_spec.files {
        let p = onnx_dir.join(&f.relative_path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, b"synthetic-onnx-pack-file").unwrap();
    }
    if cfg!(feature = "onnx") {
        assert!(
            !mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51),
            "pack must not report installed when mandatory NSFW safety model is missing"
        );
    }
    let safety_path = mgr.generative_fill_safety_path();
    fs::create_dir_all(safety_path.parent().unwrap()).unwrap();
    fs::write(&safety_path, b"synthetic-nsfw-safety-model").unwrap();
    assert!(mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51));
    assert!(
        mgr.installed_generative_fill_size_bytes(GenerativeFillModelId::OnnxRealisticVisionV51)
            .is_some_and(|b| b > 0)
    );
    // Requesting optional HQ falls back to installed ONNX default if HQ is not installed.
    let resolved = mgr
        .resolve_generative_fill(GenerativeFillModelId::SdCppFlux1FillQ4)
        .expect("should fall back to installed ONNX pack");
    assert_eq!(resolved.id, GenerativeFillModelId::OnnxRealisticVisionV51);

    // Pre-cancelled download returns Cancelled cleanly without hitting network.
    let cancel = AtomicBool::new(true);
    assert!(matches!(
        mgr.download_generative_fill_model(
            GenerativeFillModelId::SdCppFlux1FillQ4,
            &cancel,
            |_| {}
        ),
        Err(AiError::Cancelled)
    ));

    mgr.delete_generative_fill_model(GenerativeFillModelId::OnnxRealisticVisionV51)
        .unwrap();
    assert!(!mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51));
    assert!(
        !safety_path.exists(),
        "shared NSFW safety model should be removed when no generative fill pack remains installed"
    );
    let _ = fs::remove_dir_all(&root);
}
