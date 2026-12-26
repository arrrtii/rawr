//! Cross-platform OS integration layer for Windows, Linux, and macOS.
//!
//! All `#[cfg(target_os = ...)]` platform differences are isolated here so core
//! image processing and UI crates stay strictly portable.

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub mod prefs;
pub mod tether;
pub mod video;

pub use prefs::AppPreferences;
pub use tether::{
    CameraConfigChoices, CameraSettings, ConnectedCamera, capture_tether_preview_jpeg,
    detect_tethered_cameras, gphoto2_available, parse_gphoto2_auto_detect,
    parse_gphoto2_config_choices, parse_gphoto2_config_current, read_tethered_camera_choices,
    read_tethered_camera_settings, set_tethered_camera_config, trigger_tethered_capture,
    trigger_tethered_capture_on_camera,
};
pub use video::{
    VideoProbeInfo, build_slideshow_concat_manifest, capture_video_still,
    escape_ffmpeg_filter_path, export_slideshow_mp4, export_trimmed_graded_video,
    extract_video_frame_rgba, ffmpeg_available, parse_ffprobe_json, probe_video,
};

#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("failed to resolve standard OS directories")]
    NoStandardDirs,
    #[error("failed to move file to system trash: {0}")]
    Trash(String),
    #[error("tethered camera error: {0}")]
    Tether(String),
    #[error("video processing error: {0}")]
    Video(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub(crate) fn silent_command(program: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    cmd.stdin(std::process::Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Runs `cmd` capturing stdout and stderr while enforcing a wall-clock `timeout`.
///
/// Forces `stdin` to null, drains stdout and stderr on dedicated reader threads
/// via bounded `mpsc` channels (never blocking indefinitely if a detached
/// grandchild inherits pipe handles), polls `try_wait()` until completion or
/// deadline, and kills + reaps the child process if the timeout expires.
pub(crate) fn run_command_with_timeout(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
) -> std::io::Result<std::process::Output> {
    use std::io::Read;
    use std::process::Stdio;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let (stdout_tx, stdout_rx) = mpsc::channel();
    let (stderr_tx, stderr_rx) = mpsc::channel();

    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        let _ = stdout_tx.send(buf);
    });
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        let _ = stderr_tx.send(buf);
    });

    let deadline = Instant::now() + timeout;
    let mut poll_sleep = Duration::from_millis(2);

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("subprocess timed out after {:.1}s", timeout.as_secs_f64()),
                    ));
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(poll_sleep.min(remaining));
                poll_sleep = (poll_sleep * 2).min(Duration::from_millis(25));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
        }
    };

    // Bound pipe draining to remaining deadline + at most 200 ms grace after child exit
    // so a detached grandchild that inherited stdout/stderr FDs can never hang the caller.
    let now = Instant::now();
    let grace = Duration::from_millis(200);
    let pipe_deadline = now
        + grace.min(
            deadline
                .saturating_duration_since(now)
                .saturating_add(grace),
        );

    let stdout = stdout_rx
        .recv_timeout(pipe_deadline.saturating_duration_since(Instant::now()))
        .unwrap_or_default();
    let stderr = stderr_rx
        .recv_timeout(pipe_deadline.saturating_duration_since(Instant::now()))
        .unwrap_or_default();

    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

/// Standard OS-native storage locations for `rawr`.
///
/// - **Windows**: `%APPDATA%\rawr` & `%LOCALAPPDATA%\rawr`
/// - **macOS**: `~/Library/Application Support/rawr` & `~/Library/Caches/rawr`
/// - **Linux**: `$XDG_CONFIG_HOME/rawr` & `$XDG_CACHE_HOME/rawr`
#[derive(Debug, Clone)]
pub struct AppPaths {
    pub config_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub data_dir: PathBuf,
    pub presets_dir: PathBuf,
    pub profiles_dir: PathBuf,
}

impl AppPaths {
    pub fn discover() -> Result<Self, PlatformError> {
        let dirs = ProjectDirs::from("org", "rawr", "rawr").ok_or(PlatformError::NoStandardDirs)?;
        let config_dir = dirs.config_dir().to_path_buf();
        let cache_dir = dirs.cache_dir().to_path_buf();
        let data_dir = dirs.data_local_dir().to_path_buf();
        let presets_dir = data_dir.join("presets");
        let profiles_dir = data_dir.join("profiles");

        Ok(Self {
            config_dir,
            cache_dir,
            data_dir,
            presets_dir,
            profiles_dir,
        })
    }

    /// Directory for user-supplied Lensfun XML profiles.
    pub fn lensfun_dir(&self) -> PathBuf {
        self.data_dir.join("lensfun")
    }

    /// Directory for user-saved export presets.
    pub fn export_presets_dir(&self) -> PathBuf {
        self.data_dir.join("export_presets")
    }

    /// Cache directory for AI Enhance / Super Resolution / Denoise intermediate results.
    pub fn ai_enhance_cache_dir(&self) -> PathBuf {
        self.cache_dir.join("ai_enhance")
    }

    /// Cache directory for Map module raster/vector tiles.
    pub fn map_tiles_cache_dir(&self) -> PathBuf {
        self.cache_dir.join("map_tiles")
    }

    /// Ensures all standard directories exist on disk.
    pub fn ensure_exist(&self) -> Result<(), PlatformError> {
        let lensfun_dir = self.lensfun_dir();
        let export_presets_dir = self.export_presets_dir();
        let ai_enhance_cache_dir = self.ai_enhance_cache_dir();
        let map_tiles_cache_dir = self.map_tiles_cache_dir();
        for dir in [
            &self.config_dir,
            &self.cache_dir,
            &self.data_dir,
            &self.presets_dir,
            &self.profiles_dir,
            &lensfun_dir,
            &export_presets_dir,
            &ai_enhance_cache_dir,
            &map_tiles_cache_dir,
        ] {
            std::fs::create_dir_all(dir)?;
        }
        Ok(())
    }
}

/// User-configurable GPU backend preference (important for older Linux/Windows drivers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackendPreference {
    #[default]
    Auto,
    Dx12,
    Metal,
    Vulkan,
    Gl,
}

/// Preferred swapchain bit-depth / dynamic-range mode for wide-gamut & HDR displays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DisplayBitDepth {
    #[default]
    Sdr8Bit,
    WideGamut10Bit,
    HdrScRgb,
}

impl DisplayBitDepth {
    pub const ALL: [Self; 3] = [Self::Sdr8Bit, Self::WideGamut10Bit, Self::HdrScRgb];

    pub fn label(self) -> &'static str {
        match self {
            Self::Sdr8Bit => "8-bit SDR (Standard)",
            Self::WideGamut10Bit => "10-bit Wide Gamut (RGB10A2)",
            Self::HdrScRgb => "HDR scRGB (RGBA16F)",
        }
    }
}

/// Discovered OS display ICC color profile ready for GPU 3D LUT baking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemDisplayProfile {
    pub name: String,
    pub icc_bytes: Vec<u8>,
}

/// Maximum permitted size for a system display ICC profile read from disk (16 MiB).
const MAX_DISPLAY_ICC_BYTES: u64 = 16 * 1024 * 1024;

fn read_icc_file_capped(path: &Path) -> Option<Vec<u8>> {
    use std::io::Read;

    let file = std::fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_DISPLAY_ICC_BYTES {
        return None;
    }
    let mut icc_bytes = Vec::with_capacity((meta.len() as usize).min(64 * 1024));
    file.take(MAX_DISPLAY_ICC_BYTES + 1)
        .read_to_end(&mut icc_bytes)
        .ok()?;
    if icc_bytes.is_empty() || icc_bytes.len() as u64 > MAX_DISPLAY_ICC_BYTES {
        return None;
    }
    Some(icc_bytes)
}

/// Discovers the active OS monitor ICC color profile cleanly across Windows, macOS, and Linux.
///
/// Resolution order:
/// 1. `RAWR_DISPLAY_ICC` environment variable pointing to a readable `.icc`/`.icm` file (all OSes).
/// 2. **Windows**: `%SystemRoot%\System32\spool\drivers\color` (prefers calibrated/display-specific
///    monitor profiles over the generic Windows sRGB fallback).
/// 3. **macOS**: `~/Library/ColorSync/Profiles/Displays` and `/Library/ColorSync/Profiles/Displays`
///    (newest `.icc` display profile).
/// 4. **Linux**: `$XDG_DATA_HOME/icc`, `~/.local/share/icc`, and `/usr/share/color/icc`.
pub fn discover_system_display_icc() -> Option<SystemDisplayProfile> {
    if let Some(env_path) = std::env::var_os("RAWR_DISPLAY_ICC") {
        let path = PathBuf::from(env_path);
        if let Some(icc_bytes) = read_icc_file_capped(&path) {
            return Some(SystemDisplayProfile {
                name: profile_name_from_path(&path),
                icc_bytes,
            });
        }
    }

    discover_os_display_icc()
}

fn profile_name_from_path(path: &Path) -> String {
    path.file_stem()
        .or_else(|| path.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "System Display ICC".to_owned())
}

fn is_icc_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("icc") || e.eq_ignore_ascii_case("icm"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IccHeaderKind {
    MonitorRgb,
    ColorSpaceRgb,
}

fn inspect_rgb_icc_header(bytes: &[u8]) -> Option<IccHeaderKind> {
    if bytes.len() < 128 || &bytes[36..40] != b"acsp" || &bytes[16..20] != b"RGB " {
        return None;
    }
    match &bytes[12..16] {
        b"mntr" => Some(IccHeaderKind::MonitorRgb),
        b"spac" => Some(IccHeaderKind::ColorSpaceRgb),
        _ => None,
    }
}

fn is_generic_srgb_filename(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.contains("srgb color space profile")
        || lower == "srgb.icc"
        || lower == "srgb.icm"
        || lower.starts_with("srgb_")
        || lower.starts_with("srgb-")
        || lower.starts_with("srgb ")
}

#[cfg(any(target_os = "windows", target_os = "macos", target_os = "linux"))]
fn collect_icc_files(dir: &Path, max_depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            if is_icc_extension(&path) {
                out.push(path);
            }
        } else if max_depth > 0 && path.is_dir() {
            collect_icc_files(&path, max_depth - 1, out);
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "macos", target_os = "linux"))]
fn pick_best_display_icc(
    search_dirs: &[(PathBuf, usize, u8)],
    skip_generic_srgb_if_specific_found: bool,
) -> Option<SystemDisplayProfile> {
    use std::time::SystemTime;

    let mut best: Option<((u8, u8, u8, SystemTime), SystemDisplayProfile)> = None;

    for (dir, max_depth, dir_priority) in search_dirs {
        let mut files = Vec::new();
        collect_icc_files(dir, *max_depth, &mut files);
        for path in files {
            let Some(icc_bytes) = read_icc_file_capped(&path) else {
                continue;
            };
            let Some(kind) = inspect_rgb_icc_header(&icc_bytes) else {
                continue;
            };
            let is_monitor_class = u8::from(kind == IccHeaderKind::MonitorRgb);
            let is_specific = if skip_generic_srgb_if_specific_found {
                u8::from(!is_generic_srgb_filename(&path))
            } else {
                1
            };
            let modified = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let rank = (is_specific, is_monitor_class, *dir_priority, modified);

            let replace = match &best {
                Some((best_rank, _)) => rank > *best_rank,
                None => true,
            };
            if replace {
                best = Some((
                    rank,
                    SystemDisplayProfile {
                        name: profile_name_from_path(&path),
                        icc_bytes,
                    },
                ));
            }
        }
    }

    best.map(|(_, profile)| profile)
}

#[cfg(target_os = "windows")]
fn discover_os_display_icc() -> Option<SystemDisplayProfile> {
    let sys_root = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let color_dir = sys_root
        .join("System32")
        .join("spool")
        .join("drivers")
        .join("color");
    pick_best_display_icc(&[(color_dir, 0, 1)], true)
}

#[cfg(target_os = "macos")]
fn discover_os_display_icc() -> Option<SystemDisplayProfile> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        dirs.push((
            home.join("Library")
                .join("ColorSync")
                .join("Profiles")
                .join("Displays"),
            0,
            2,
        ));
    }
    dirs.push((PathBuf::from("/Library/ColorSync/Profiles/Displays"), 0, 1));
    pick_best_display_icc(&dirs, true)
}

#[cfg(target_os = "linux")]
fn discover_os_display_icc() -> Option<SystemDisplayProfile> {
    let mut dirs = Vec::new();
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        dirs.push((xdg.join("icc"), 1, 3));
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        dirs.push((home.join(".local").join("share").join("icc"), 1, 2));
    }
    dirs.push((PathBuf::from("/usr/share/color/icc"), 2, 1));
    pick_best_display_icc(&dirs, true)
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn discover_os_display_icc() -> Option<SystemDisplayProfile> {
    None
}

impl GpuBackendPreference {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Recommended)",
            Self::Dx12 => "DirectX 12",
            Self::Metal => "Metal",
            Self::Vulkan => "Vulkan",
            Self::Gl => "OpenGL / GLES",
        }
    }

    /// Parses optional CLI flag or `RAWR_GPU_BACKEND` environment override.
    pub fn from_env() -> Self {
        match std::env::var("RAWR_GPU_BACKEND")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "dx12" | "d3d12" => Self::Dx12,
            "metal" => Self::Metal,
            "vulkan" | "vk" => Self::Vulkan,
            "gl" | "opengl" | "gles" => Self::Gl,
            _ => Self::Auto,
        }
    }
}

/// Safely moves a file to the OS Recycle Bin / Trash instead of permanently deleting it.
pub fn move_to_trash(path: &Path) -> Result<(), PlatformError> {
    trash::delete(path).map_err(|e| PlatformError::Trash(e.to_string()))
}

fn validate_printable_file(path: &Path) -> Result<(), PlatformError> {
    if !path.is_file() {
        return Err(PlatformError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("printable file not found: {}", path.display()),
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn resolve_non_flag_path(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    if path.is_relative() {
        if let Ok(cwd) = std::env::current_dir() {
            return cwd.join(path);
        }
        return Path::new(".").join(path);
    }
    path.to_path_buf()
}

#[cfg(target_os = "windows")]
fn windows_shell_print_verb(file_path: &Path) -> Result<(), PlatformError> {
    let mut cmd = silent_command("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Start-Process -FilePath $env:RAWR_PRINT_PATH -Verb Print -ErrorAction Stop",
    ])
    .env("RAWR_PRINT_PATH", file_path);

    let output = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(30))?;

    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        Err(PlatformError::Io(std::io::Error::other(format!(
            "Windows Print verb failed: {detail}"
        ))))
    }
}

/// Opens a rendered print sheet (PDF or image) in the native OS print dialog or default viewer.
///
/// - **macOS**: Spawns `open -a Preview -- <path>` (non-blocking, reaped asynchronously).
/// - **Windows**: Attempts PowerShell `Start-Process -Verb Print`, falling back cleanly to
///   PowerShell `Start-Process -FilePath $env:RAWR_PRINT_PATH` (non-blocking) when the file
///   handler does not register a `Print` verb.
/// - **Linux**: Spawns `xdg-open <canonical_path>` (non-blocking, reaped asynchronously).
pub fn open_in_os_print_dialog(pdf_or_image_path: &Path) -> Result<String, PlatformError> {
    validate_printable_file(pdf_or_image_path)?;

    #[cfg(target_os = "macos")]
    {
        let resolved = resolve_non_flag_path(pdf_or_image_path);
        let mut child = std::process::Command::new("open")
            .args(["-a", "Preview", "--"])
            .arg(&resolved)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        Ok("Opened print sheet in macOS Preview (press Cmd+P to print)".to_owned())
    }

    #[cfg(target_os = "windows")]
    {
        if windows_shell_print_verb(pdf_or_image_path).is_ok() {
            return Ok("Sent print sheet to Windows print handler".to_owned());
        }

        let mut cmd = silent_command("powershell");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Start-Process -FilePath $env:RAWR_PRINT_PATH",
        ])
        .env("RAWR_PRINT_PATH", pdf_or_image_path);
        let mut child = cmd.spawn()?;
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        Ok("Opened print sheet in default Windows viewer (press Ctrl+P to print)".to_owned())
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let resolved = resolve_non_flag_path(pdf_or_image_path);
        let mut child = std::process::Command::new("xdg-open")
            .arg(&resolved)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        Ok("Opened print sheet in system viewer (press Ctrl+P to print)".to_owned())
    }

    #[cfg(not(any(
        target_os = "macos",
        target_os = "windows",
        all(unix, not(target_os = "macos"))
    )))]
    {
        Err(PlatformError::Io(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "OS print dialog is not supported on this platform",
        )))
    }
}

/// Sends a rendered print sheet directly to the OS default system printer.
///
/// - **macOS & Linux**: Invokes CUPS `lp -- <file_path>`.
/// - **Windows**: Invokes PowerShell `Start-Process -FilePath <file_path> -Verb Print`.
pub fn send_to_system_printer(file_path: &Path) -> Result<String, PlatformError> {
    validate_printable_file(file_path)?;

    #[cfg(unix)]
    {
        let resolved = resolve_non_flag_path(file_path);
        let mut cmd = silent_command("lp");
        cmd.arg("--").arg(&resolved);
        let output = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(30))?;
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if stdout.is_empty() {
                Ok("Sent print sheet to default system printer via CUPS (lp)".to_owned())
            } else {
                Ok(format!(
                    "Sent print sheet to default system printer ({stdout})"
                ))
            }
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            let detail = if stderr.is_empty() {
                format!("exit status {}", output.status)
            } else {
                stderr
            };
            Err(PlatformError::Io(std::io::Error::other(format!(
                "CUPS lp failed: {detail}"
            ))))
        }
    }

    #[cfg(target_os = "windows")]
    {
        windows_shell_print_verb(file_path)?;
        Ok("Sent print sheet to Windows default printer".to_owned())
    }

    #[cfg(not(any(unix, target_os = "windows")))]
    {
        Err(PlatformError::Io(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "direct system printing is not supported on this platform",
        )))
    }
}

/// Finds an existing sidecar file next to `media_path` in a way that works identically
/// across case-sensitive Linux filesystems and case-insensitive Windows/macOS volumes.
///
/// Checks both `stem.<ext>` (e.g. `DSC0001.xmp`) and `filename.<ext>` (e.g. `DSC0001.ARW.xmp`),
/// matching extensions case-insensitively on Linux.
pub fn find_sidecar_case_aware(media_path: &Path, extension: &str) -> Option<PathBuf> {
    let parent = media_path.parent()?;
    let stem = media_path.file_stem()?.to_string_lossy();
    let full_name = media_path.file_name()?.to_string_lossy();
    let ext_lower = extension.trim_start_matches('.').to_ascii_lowercase();

    // Fast path: check canonical lowercase names directly first.
    let direct_stem = parent.join(format!("{stem}.{ext_lower}"));
    if direct_stem.is_file() {
        return Some(direct_stem);
    }
    let direct_full = parent.join(format!("{full_name}.{ext_lower}"));
    if direct_full.is_file() {
        return Some(direct_full);
    }

    // Case-insensitive directory scan for Linux / case-sensitive APFS volumes
    // (e.g. matching `IMG_0001.XMP` or `IMG_0001.ARW.XMP`).
    let target_stem = format!("{stem}.{ext_lower}").to_ascii_lowercase();
    let target_full = format!("{full_name}.{ext_lower}").to_ascii_lowercase();

    let entries = std::fs::read_dir(parent).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_lower = name.to_string_lossy().to_ascii_lowercase();
        if (name_lower == target_stem || name_lower == target_full) && entry.path().is_file() {
            return Some(entry.path());
        }
    }
    None
}

/// Returns the canonical path where a new sidecar file should be written.
pub fn default_sidecar_path(media_path: &Path, extension: &str) -> PathBuf {
    let ext = extension.trim_start_matches('.');
    let mut path = media_path.to_path_buf();
    let new_name = match media_path.file_stem() {
        Some(stem) => format!("{}.{ext}", stem.to_string_lossy()),
        None => format!("sidecar.{ext}"),
    };
    path.set_file_name(new_name);
    path
}

/// Current host operating system label for diagnostics and HUD display.
pub fn host_os_label() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "Windows"
    }
    #[cfg(target_os = "macos")]
    {
        "macOS"
    }
    #[cfg(target_os = "linux")]
    {
        "Linux"
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        "Other"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_standard_paths() {
        let paths = AppPaths::discover().expect("should resolve OS paths");
        assert!(paths.cache_dir.to_string_lossy().contains("rawr"));
        assert!(paths.config_dir.to_string_lossy().contains("rawr"));
        assert_eq!(paths.lensfun_dir(), paths.data_dir.join("lensfun"));
        assert_eq!(
            paths.export_presets_dir(),
            paths.data_dir.join("export_presets")
        );
        assert_eq!(
            paths.ai_enhance_cache_dir(),
            paths.cache_dir.join("ai_enhance")
        );
        assert_eq!(
            paths.map_tiles_cache_dir(),
            paths.cache_dir.join("map_tiles")
        );
    }

    #[test]
    fn ensure_exist_creates_all_standard_and_cache_dirs() {
        let root =
            std::env::temp_dir().join(format!("rawr_platform_paths_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let paths = AppPaths {
            config_dir: root.join("config"),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
            presets_dir: root.join("data").join("presets"),
            profiles_dir: root.join("data").join("profiles"),
        };

        assert_eq!(
            paths.ai_enhance_cache_dir(),
            root.join("cache").join("ai_enhance")
        );
        assert_eq!(
            paths.map_tiles_cache_dir(),
            root.join("cache").join("map_tiles")
        );

        paths.ensure_exist().expect("ensure_exist should succeed");

        for expected in [
            paths.config_dir.clone(),
            paths.cache_dir.clone(),
            paths.data_dir.clone(),
            paths.presets_dir.clone(),
            paths.profiles_dir.clone(),
            paths.lensfun_dir(),
            paths.export_presets_dir(),
            paths.ai_enhance_cache_dir(),
            paths.map_tiles_cache_dir(),
        ] {
            assert!(
                expected.is_dir(),
                "expected directory to exist: {}",
                expected.display()
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn print_helpers_reject_missing_and_directory_paths() {
        let missing = std::env::temp_dir().join(format!(
            "rawr_platform_missing_print_{}.pdf",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing);

        match open_in_os_print_dialog(&missing) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) from open_in_os_print_dialog, got {other:?}"),
        }

        match send_to_system_printer(&missing) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) from send_to_system_printer, got {other:?}"),
        }

        // Passing an existing directory (not a file) must also return NotFound without spawning OS tools.
        let dir = std::env::temp_dir().join(format!(
            "rawr_platform_print_dir_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        match open_in_os_print_dialog(&dir) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!(
                "expected Io(NotFound) for directory in open_in_os_print_dialog, got {other:?}"
            ),
        }

        match send_to_system_printer(&dir) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!(
                "expected Io(NotFound) for directory in send_to_system_printer, got {other:?}"
            ),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_sidecar_case_insensitively() {
        let dir = std::env::temp_dir().join(format!("rawr_platform_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let raw = dir.join("DSC0042.ARW");
        let xmp = dir.join("DSC0042.XMP");
        std::fs::write(&raw, b"raw").unwrap();
        std::fs::write(&xmp, b"<x:xmpmeta/>").unwrap();

        let found = find_sidecar_case_aware(&raw, "xmp");
        assert!(found.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn display_bit_depth_variants_and_labels() {
        assert_eq!(DisplayBitDepth::default(), DisplayBitDepth::Sdr8Bit);
        assert_eq!(DisplayBitDepth::ALL.len(), 3);
        for mode in DisplayBitDepth::ALL {
            assert!(!mode.label().is_empty());
        }
    }

    #[test]
    fn discovers_display_icc_header_and_system_profile() {
        let mut fake_mntr = vec![0u8; 128];
        fake_mntr[12..16].copy_from_slice(b"mntr");
        fake_mntr[16..20].copy_from_slice(b"RGB ");
        fake_mntr[36..40].copy_from_slice(b"acsp");
        assert_eq!(
            inspect_rgb_icc_header(&fake_mntr),
            Some(IccHeaderKind::MonitorRgb)
        );

        let mut fake_cmyk = fake_mntr.clone();
        fake_cmyk[16..20].copy_from_slice(b"CMYK");
        assert_eq!(inspect_rgb_icc_header(&fake_cmyk), None);

        // Smoke-test OS discovery (succeeds cleanly whether or not a calibrated ICC exists).
        if let Some(profile) = discover_system_display_icc() {
            assert!(!profile.name.is_empty());
            assert!(!profile.icc_bytes.is_empty());
        }
    }

    #[test]
    fn read_icc_file_capped_enforces_16_mib_limit() {
        let dir =
            std::env::temp_dir().join(format!("rawr_platform_icc_cap_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let small = dir.join("small.icc");
        std::fs::write(&small, vec![0x42u8; 256]).unwrap();
        assert_eq!(read_icc_file_capped(&small).unwrap().len(), 256);

        let oversized = dir.join("huge.icc");
        let f = std::fs::File::create(&oversized).unwrap();
        f.set_len(MAX_DISPLAY_ICC_BYTES + 1).unwrap();
        drop(f);
        assert!(read_icc_file_capped(&oversized).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_command_with_timeout_captures_output_and_enforces_deadline() {
        use std::time::Duration;

        #[cfg(target_os = "windows")]
        let mut ok_cmd = {
            let mut c = silent_command("cmd");
            c.args(["/C", "echo hello_rawr"]);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut ok_cmd = {
            let mut c = silent_command("sh");
            c.args(["-c", "echo hello_rawr"]);
            c
        };

        let out = run_command_with_timeout(&mut ok_cmd, Duration::from_secs(5))
            .expect("fast command should succeed");
        assert!(out.status.success());
        assert!(String::from_utf8_lossy(&out.stdout).contains("hello_rawr"));

        #[cfg(target_os = "windows")]
        let mut slow_cmd = {
            let mut c = silent_command("powershell");
            c.args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Start-Sleep -Seconds 5",
            ]);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut slow_cmd = {
            let mut c = silent_command("sleep");
            c.arg("5");
            c
        };

        let err = run_command_with_timeout(&mut slow_cmd, Duration::from_millis(120))
            .expect_err("slow command must time out");
        assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    }
}
