mod ai_caches_jobs;
mod ai_masks_models;
mod bulk_async;
mod color_proof_canvas;
mod compose_merge;
mod develop_presets;
mod export_publish_modules;
mod layout_screenshots;
mod library_workflows;
mod pass6_regressions;
mod session_persistence;
mod ui_shortcuts_modals;

use super::RawrApp;
use egui::{Color32, Rect, vec2};
use rawr_ai::ModelManager;
use rawr_catalog::{CatalogService, OsmTileCache};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn test_app(name: &str, run: impl FnOnce(&mut RawrApp, &Path)) {
    let root = std::env::temp_dir().join(format!(
        "rawr_{name}_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let folder = root.join("shoot");
    std::fs::create_dir_all(&folder).unwrap();
    let catalog = CatalogService::new(&root.join("cache")).unwrap();
    let mut app = RawrApp::with_catalog(catalog, None);
    app.data_dir = root.join("data");
    app.presets_dir = root.join("presets");
    app.ai_cache_dir = root.join("ai_enhance");
    app.catalog.set_ai_cache_dir(app.ai_cache_dir.clone());
    app.develop_state.model_manager = ModelManager::new(root.join("models"));
    app.osm_tile_cache = OsmTileCache::new(root.join("map_tiles"));
    app.reload_presets();
    app.reload_metadata_presets();
    run(&mut app, &folder);
    drop(app);
    for attempt in 0..20 {
        match std::fs::remove_dir_all(&root) {
            Ok(()) => break,
            Err(_) if attempt < 19 => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(_) => break,
        }
    }
}

fn is_matching_shadow(rect: Rect, label: &str, other: Rect, title: &str, ink: Color32) -> bool {
    ink == Color32::from_black_alpha(190)
        && title == label
        && other == rect.translate(vec2(1.0, 1.0))
}

fn wait_for_relocation(app: &mut RawrApp, ctx: &egui::Context) {
    assert!(
        app.relocation_busy(),
        "relocation did not start: {:?}",
        app.error
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while app.relocation_busy() && std::time::Instant::now() < deadline {
        app.poll(ctx);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!app.relocation_busy(), "relocation timed out");
    assert!(app.error.is_none(), "relocation failed: {:?}", app.error);
}
