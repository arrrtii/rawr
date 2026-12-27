# Contributing to RAWr

Thanks for your interest in contributing to **RAWr**! Whether you are reporting a bug with a specific camera RAW file, testing a GPU driver, or submitting a pull request, your help is welcome.

---

## Workspace Architecture

RAWr is organized as an 11-crate Rust (Edition 2024) workspace:

| Crate | Responsibility |
| :--- | :--- |
| `crates/rawr-core` | Non-destructive `EditRecipe`, `SidecarDocument`, `ComposeDocument`, `LocalMask`, `SpotPatch`, `Preset`, `HistoryStack`, and `.xmp` / `.lrtemplate` preset pack parsing |
| `crates/rawr-platform` | OS integrations for Windows, macOS, and Linux (app paths, OS Trash, case-aware sidecars, Display ICC discovery, `ffmpeg` / `gphoto2` wrappers) |
| `crates/rawr-color` | Linear Rec.2020 transforms, AgX / Sigmoid / Neutral tone mapping, `.cube` 3D LUTs, `.dcp` camera profiles, `moxcms` ICC, and 33³ Soft Proofing LUTs |
| `crates/rawr-optics` | Bundled Lensfun v2 DB, embedded RAW optics decoders, `.lcp` lens profile loader, unified GPU optics field, and Upright perspective homography |
| `crates/rawr-decode` | `rawler 0.8` 29-format RAW decoder, standard image loader, embedded EXIF preview extraction, and synthetic RAW test fixtures |
| `crates/rawr-catalog` | Folder watcher, SQLite WAL catalog, Albums & Smart Collections, Stacking, Ingest engine, Batch Rename, `.xmp` & `.rawr.json` sidecars, thumbnail cache, and neighbor prefetcher |
| `crates/rawr-ai` | Local `ort` ONNX Runtime GPU inference (Metal/WebGPU, CUDA/TensorRT/DirectML, CPU), RAW-native AI denoise, semantic masking, `.rawrai` layer storage, `YuNet + SFace` clustering, and built-in CV/NLM fallbacks |
| `crates/rawr-merge` | Ward MTB deghosted HDR bracket merge, coarse-to-fine ZNCC panorama stitching, and multi-scale Laplacian focus stacking with breathing scale compensation |
| `crates/rawr-gpu` | 6-shader WGSL `wgpu` develop pipeline (`shaders/*.wgsl`), lazy `compose.wgsl` 16-blend-mode layer compositor, GPU mask array & live refine, Display ICC / Soft Proofing viewport, atomic histogram, and striped full-res readback |
| `crates/rawr-export` | 16-bit Lanczos3 resizing, output sharpening, watermarks, ICC embedding, UltraHDR / 10-bit AVIF / Linear DNG 1.4 / 16-bit & Multi-Layer PSD / TIFF / JPEG / PNG / WebP export, Publish Services, and Web Gallery |
| `crates/rawr-app` | Desktop UI (`eframe` / `egui` / `wgpu`) integrating Library, Develop, Compose, Compare, Survey, People, Map, Print, Book, Slideshow, Video, Tethering, and macOS XDR/EDR reference output |

---

## Building from Source

### Prerequisites
- **Rust 1.95+** (Edition 2024)
- **Optional runtime tools**:
  - `ffmpeg` & `ffprobe` for Video playback/grading and Slideshow MP4 export
  - `gphoto2` for USB camera tethering

### Windows (PowerShell)
```powershell
# Run the desktop editor
cargo run --release -p rawr-app

# Open a RAW file or shoot folder directly
cargo run --release -p rawr-app -- C:\Photos\shoot\DSC0001.ARW
cargo run --release -p rawr-app -- C:\Photos\shoot

# Run the full test suite (serial for headless wgpu stability)
cargo test --workspace -- --test-threads=1
```

### macOS (Apple Silicon / arm64)
```bash
# Build and run from source
cargo run --release -p rawr-app

# Build a macOS .app bundle, .zip, and .dmg locally.
# Automatically detects an installed "Developer ID Application" certificate and
# local `rawr-notary` notarytool keychain profile (keeping all certs local to
# your Mac — never uploaded to GitHub Secrets). Falls back to ad-hoc signing if
# no Developer ID certificate is installed.
./packaging/macos/bundle_app.sh --dmg

# Build locally and upload signed/notarized macOS artifacts + updated SHA256SUMS.txt
# to an existing GitHub Release:
./packaging/macos/bundle_app.sh --dmg --upload-release v0.1.0

# Optional flags: --adhoc (skip Developer ID), --no-notarize (skip notarytool)

# Run the full test suite
cargo test --workspace
```

### Linux (Ubuntu / Debian)
Install graphics, windowing, and TLS development dependencies first:
```bash
sudo apt-get update
sudo apt-get install -y \
  libxkbcommon-dev \
  libwayland-dev \
  libx11-dev \
  libvulkan-dev \
  mesa-vulkan-drivers \
  libgtk-3-dev \
  libssl-dev \
  pkg-config
```

Build and run:
```bash
# Default build (Vulkan / OpenGL)
RUSTFLAGS="-C link-arg=-Wl,-rpath,\$ORIGIN" cargo run --release -p rawr-app

# Optional: enable NVIDIA CUDA + TensorRT-RTX ONNX providers on Linux x86_64
RUSTFLAGS="-C link-arg=-Wl,-rpath,\$ORIGIN" cargo run --release -p rawr-app --features cuda

# Run the full test suite
cargo test --workspace -- --test-threads=1
```

### Packaging
- **Cross-platform installers** via `cargo-packager` ([Packager.toml](Packager.toml)):
  ```bash
  cargo packager --release --formats nsis,wix      # Windows
  cargo packager --release --formats app,dmg       # macOS
  cargo packager --release --formats deb,appimage  # Linux
  ```
- **Linux Flatpak** via [packaging/org.rawr.rawr.yml](packaging/org.rawr.rawr.yml):
  ```bash
  flatpak-builder --user --install --force-clean build-dir packaging/org.rawr.rawr.yml
  ```

---

## Pull Request Checklist

Before opening a pull request, please verify:

1. **Formatting**: `cargo fmt --all -- --check`
2. **Clippy (zero warnings)**: `cargo clippy --workspace --all-targets -- -D warnings`
3. **Tests**: `cargo test --workspace -- --test-threads=1`
4. **ASCII UI strings**: `crates/rawr-app/src/` avoids unbundled Unicode symbols (verified automatically by `no_missing_unicode_glyphs_in_app_sources`).

---

## License

By contributing to RAWr, you agree that your contributions will be licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`), matching [LICENSE](LICENSE).
