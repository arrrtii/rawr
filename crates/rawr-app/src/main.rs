#[macro_use]
mod i18n;
mod app;
mod batch_dialogs;
mod canvas;
mod compose_view;
mod develop_left_panel;
mod develop_panel;
mod export_dialog;
mod import_dialog;
mod library_view;
mod macos_edr;
mod macos_menu;
mod macos_open;
mod modules_view;
mod quick_start;
mod shortcuts_overlay;
mod theme;
mod web_gallery_dialog;
mod widgets;

use app::RawrApp;
use egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use rawr_gpu::{wgpu, wgpu_backends_for_pref};
use rawr_platform::GpuBackendPreference;
use std::path::PathBuf;
use std::sync::Arc;

const APP_ICON_PNG: &[u8] = include_bytes!("../../../assets/icon.png");

pub(crate) fn load_app_icon_rgba() -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?.into_rgba8();
    let (width, height) = img.dimensions();
    Some((width, height, img.into_raw()))
}

pub(crate) fn load_app_icon_data() -> Option<Arc<egui::IconData>> {
    let (width, height, rgba) = load_app_icon_rgba()?;
    Some(Arc::new(egui::IconData {
        rgba,
        width,
        height,
    }))
}

fn main() -> eframe::Result {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|arg| arg == "--astro-batch") {
        match app::run_astro_batch(args) {
            Ok(report) => {
                println!("{report}");
                return Ok(());
            }
            Err(error) => {
                eprintln!("RAWr Astro: {error}");
                std::process::exit(1);
            }
        }
    }
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,wgpu=warn,naga=warn")),
        )
        .init();

    // Parse optional file path and `--safe-mode` flag from CLI args
    let mut initial_path: Option<PathBuf> = None;
    let mut safe_mode = false;
    for arg in std::env::args_os().skip(1) {
        if arg == "--safe-mode" {
            safe_mode = true;
        } else if arg.to_string_lossy().starts_with('-') {
            // Skip flags such as legacy macOS LaunchServices `-psn_0_...` arguments.
            continue;
        } else if initial_path.is_none() {
            let p = PathBuf::from(&arg);
            if (p.is_dir() || p.is_file())
                && let Ok(path) = std::path::absolute(p)
            {
                initial_path = Some(path);
            }
        }
    }

    let backend_pref = if safe_mode {
        GpuBackendPreference::Gl
    } else {
        GpuBackendPreference::from_env()
    };

    // Request full native texture dimension and buffer limits (e.g. 16384px, >256 MiB)
    // so 45-100 MP full-frame mirrorless & medium format RAWs upload and read back cleanly.
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = wgpu_backends_for_pref(backend_pref);
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(|adapter| {
        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::default().using_resolution(adapter_limits.clone());
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        wgpu::DeviceDescriptor {
            label: Some("rawr_wgpu_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }
    });

    let wgpu_options = WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(setup),
        ..Default::default()
    };

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("RAWr")
        .with_inner_size([1360.0, 860.0])
        .with_min_inner_size([860.0, 560.0])
        // macOS draws its traffic lights over the full-size content view.
        // Other desktops use the window controls in RAWr's own header.
        .with_decorations(cfg!(target_os = "macos"))
        .with_drag_and_drop(true);
    #[cfg(target_os = "macos")]
    {
        viewport = viewport
            .with_fullsize_content_view(true)
            .with_titlebar_shown(false)
            .with_title_shown(false);
    }
    if let Some(icon) = load_app_icon_data() {
        viewport = viewport.with_icon(icon);
    }

    let native_options = eframe::NativeOptions {
        viewport,
        wgpu_options,
        ..Default::default()
    };

    macos_open::install_before_run();

    eframe::run_native(
        "RAWr",
        native_options,
        Box::new(move |cc| Ok(Box::new(RawrApp::new(cc, initial_path)?))),
    )
}
