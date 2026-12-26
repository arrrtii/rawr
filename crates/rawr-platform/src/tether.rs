//! Direct USB / PTP-IP camera tethering via `gphoto2`.
//!
//! Provides camera discovery, exposure/battery telemetry queries, and tethered
//! shutter capture without linking native `libgphoto2` C headers.

use crate::{PlatformError, run_command_with_timeout, silent_command};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

/// Timeout for all `gphoto2` USB/PTP camera commands so stalled devices never wedge worker threads.
const GPHOTO2_CMD_TIMEOUT: Duration = Duration::from_secs(30);

/// Monotonic capture sequence counter appended to tethered filenames so sub-second bursts never collide.
static TETHER_CAPTURE_SEQ: AtomicU64 = AtomicU64::new(1);

/// A tethered camera detected over USB PTP/MTP or PTP/IP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectedCamera {
    pub model: String,
    pub port: String,
    pub backend: String,
}

/// Live camera settings read from a tethered camera.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CameraSettings {
    pub iso: Option<String>,
    pub shutter_speed: Option<String>,
    pub aperture: Option<String>,
    pub battery: Option<String>,
}

/// Available remote configuration choices reported by a tethered camera.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraConfigChoices {
    pub iso: Vec<String>,
    pub shutter: Vec<String>,
    pub aperture: Vec<String>,
}

/// Returns `true` if `gphoto2` is installed and executable on `PATH`.
pub fn gphoto2_available() -> bool {
    let mut cmd = silent_command("gphoto2");
    cmd.arg("--version");
    run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT).is_ok_and(|out| out.status.success())
}

/// Parses the tabular stdout of `gphoto2 --auto-detect`.
///
/// Skips header and `----` separator lines and splits each camera row cleanly
/// into model name and transport port (e.g. `usb:001,004` or `ptpip:192.168.1.42`).
pub fn parse_gphoto2_auto_detect(stdout: &str) -> Vec<ConnectedCamera> {
    const KNOWN_PORT_PREFIXES: &[&str] = &[
        "usb:",
        "ptpip:",
        "serial:",
        "disk:",
        "scsi:",
        "usbdiskdirect:",
    ];

    let mut cameras = Vec::new();
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // Skip dashed table divider lines (`--------`).
        if line.len() >= 3 && line.chars().all(|c| c == '-' || c.is_whitespace()) {
            continue;
        }
        // Skip header row (`Model    Port`).
        if is_auto_detect_header(line) {
            continue;
        }

        if let Some((model, port)) = split_model_and_port(line, KNOWN_PORT_PREFIXES) {
            cameras.push(ConnectedCamera {
                model: model.to_owned(),
                port: port.to_owned(),
                backend: "gphoto2".to_owned(),
            });
        }
    }

    cameras
}

fn is_auto_detect_header(trimmed_line: &str) -> bool {
    let mut parts = trimmed_line.split_whitespace();
    match (parts.next(), parts.next(), parts.next()) {
        (Some(first), Some(second), None) => {
            first.eq_ignore_ascii_case("model") && second.eq_ignore_ascii_case("port")
        }
        _ => false,
    }
}

fn split_model_and_port<'a>(
    trimmed_line: &'a str,
    known_prefixes: &[&str],
) -> Option<(&'a str, &'a str)> {
    // Prefer matching a known transport port prefix preceded by whitespace.
    let mut best_match: Option<usize> = None;
    let lower = trimmed_line.to_ascii_lowercase();
    for prefix in known_prefixes {
        let mut search_from = 0;
        while let Some(rel_idx) = lower[search_from..].find(prefix) {
            let idx = search_from + rel_idx;
            let preceded_by_ws = idx > 0
                && trimmed_line[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
            if preceded_by_ws {
                best_match = Some(match best_match {
                    Some(prev) => prev.max(idx),
                    None => idx,
                });
            }
            search_from = idx + prefix.len();
        }
    }

    if let Some(port_start) = best_match {
        let model = trimmed_line[..port_start].trim();
        let port = trimmed_line[port_start..].trim();
        if !model.is_empty() && !port.is_empty() {
            return Some((model, port));
        }
    }

    // Fallback for custom gphoto2 port schemes: last whitespace-separated token containing ':'.
    let (left, right) = trimmed_line.rsplit_once(char::is_whitespace)?;
    let model = left.trim();
    let port = right.trim();
    if !model.is_empty() && port.contains(':') && !port.starts_with(':') {
        Some((model, port))
    } else {
        None
    }
}

/// Extracts the `Current:` value from `gphoto2 --get-config <key>` output.
pub fn parse_gphoto2_config_current(stdout: &str) -> Option<String> {
    for raw_line in stdout.lines() {
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed.strip_prefix("Current:") {
            let value = rest.trim();
            if !value.is_empty() {
                return Some(value.to_owned());
            }
        }
    }
    None
}

/// Parses `Choice: <index> <value>` lines from `gphoto2 --get-config <key>` output.
///
/// Trims whitespace, skips empty or non-choice lines, and preserves camera-reported order.
pub fn parse_gphoto2_config_choices(stdout: &str) -> Vec<String> {
    let mut choices = Vec::new();
    for raw_line in stdout.lines() {
        let trimmed = raw_line.trim();
        let Some(rest) = trimmed.strip_prefix("Choice:") else {
            continue;
        };
        let rest = rest.trim();
        if let Some((_index, value)) = rest.split_once(char::is_whitespace) {
            let value = value.trim();
            if !value.is_empty() {
                choices.push(value.to_owned());
            }
        }
    }
    choices
}

fn map_gphoto2_spawn_error(err: std::io::Error) -> PlatformError {
    match err.kind() {
        std::io::ErrorKind::NotFound => PlatformError::Tether(
            "gphoto2 is not installed or not on PATH; install gphoto2 to enable USB camera tethering"
                .to_owned(),
        ),
        std::io::ErrorKind::TimedOut => PlatformError::Tether(format!(
            "gphoto2 command timed out after {}s (verify camera connection and USB cable)",
            GPHOTO2_CMD_TIMEOUT.as_secs()
        )),
        _ => PlatformError::Io(err),
    }
}

fn format_gphoto2_failure_detail(output: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    [stderr.trim(), stdout.trim()]
        .into_iter()
        .find(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("exit status {}", output.status))
}

fn query_gphoto2_config_choices_for_port(
    port: &str,
    key: &str,
) -> Result<Vec<String>, PlatformError> {
    let mut cmd = silent_command("gphoto2");
    cmd.args(["--port", port, "--get-config", key]);
    let output =
        run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT).map_err(map_gphoto2_spawn_error)?;

    if !output.status.success() {
        return Ok(Vec::new());
    }

    Ok(parse_gphoto2_config_choices(&String::from_utf8_lossy(
        &output.stdout,
    )))
}

/// Queries selectable ISO, shutter speed, and aperture choices for a specific
/// tethered camera via `gphoto2 --port <port> --get-config <key>`.
///
/// Automatically falls back from `aperture` to `f-number` when `aperture`
/// returns no choices (e.g. Nikon/Sony PTP backends).
pub fn read_tethered_camera_choices(
    camera: &ConnectedCamera,
) -> Result<CameraConfigChoices, PlatformError> {
    let port = camera.port.trim();
    if port.is_empty() {
        return Err(PlatformError::Tether(
            "tethered camera port must not be empty".to_owned(),
        ));
    }

    let iso = query_gphoto2_config_choices_for_port(port, "iso")?;
    let shutter = query_gphoto2_config_choices_for_port(port, "shutterspeed")?;
    let mut aperture = query_gphoto2_config_choices_for_port(port, "aperture")?;
    if aperture.is_empty() {
        aperture = query_gphoto2_config_choices_for_port(port, "f-number")?;
    }

    Ok(CameraConfigChoices {
        iso,
        shutter,
        aperture,
    })
}

enum SetConfigAttempt {
    Ok,
    CommandFailed(String),
}

fn try_set_gphoto2_config_value(
    port: &str,
    key: &str,
    value: &str,
) -> Result<SetConfigAttempt, PlatformError> {
    let kv = format!("{key}={value}");
    let mut cmd = silent_command("gphoto2");
    cmd.args(["--port", port, "--set-config-value", &kv]);
    let output =
        run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT).map_err(map_gphoto2_spawn_error)?;

    if output.status.success() {
        Ok(SetConfigAttempt::Ok)
    } else {
        Ok(SetConfigAttempt::CommandFailed(
            format_gphoto2_failure_detail(&output),
        ))
    }
}

/// Sets a camera configuration value on a tethered camera via
/// `gphoto2 --port <port> --set-config-value <key>=<value>`.
///
/// When `key == "aperture"` fails, automatically retries using `"f-number"`.
pub fn set_tethered_camera_config(
    camera: &ConnectedCamera,
    key: &str,
    value: &str,
) -> Result<(), PlatformError> {
    let port = camera.port.trim();
    if port.is_empty() {
        return Err(PlatformError::Tether(
            "tethered camera port must not be empty".to_owned(),
        ));
    }
    let key = key.trim();
    if key.is_empty() {
        return Err(PlatformError::Tether(
            "camera config key must not be empty".to_owned(),
        ));
    }
    let value = value.trim();
    if value.is_empty() {
        return Err(PlatformError::Tether(
            "camera config value must not be empty".to_owned(),
        ));
    }

    match try_set_gphoto2_config_value(port, key, value)? {
        SetConfigAttempt::Ok => Ok(()),
        SetConfigAttempt::CommandFailed(first_detail) => {
            if key == "aperture" {
                match try_set_gphoto2_config_value(port, "f-number", value)? {
                    SetConfigAttempt::Ok => return Ok(()),
                    SetConfigAttempt::CommandFailed(fallback_detail) => {
                        return Err(PlatformError::Tether(format!(
                            "gphoto2 failed to set aperture={value} (and fallback f-number={value}) on {port}: {fallback_detail}"
                        )));
                    }
                }
            }
            Err(PlatformError::Tether(format!(
                "gphoto2 failed to set {key}={value} on {port}: {first_detail}"
            )))
        }
    }
}

/// Extracts raw JPEG bytes starting from the first JPEG Start-Of-Image (`0xFF 0xD8`)
/// marker in `gphoto2 --capture-preview --stdout` output, stripping any prepended text.
fn extract_jpeg_from_preview_bytes(raw: &[u8]) -> Result<Vec<u8>, PlatformError> {
    if raw.is_empty() {
        return Err(PlatformError::Tether(
            "gphoto2 capture-preview returned empty output".to_owned(),
        ));
    }

    let Some(soi_pos) = raw.windows(2).position(|w| w == [0xFF, 0xD8]) else {
        return Err(PlatformError::Tether(
            "gphoto2 capture-preview output did not contain a JPEG SOI marker (0xFF 0xD8)"
                .to_owned(),
        ));
    };

    Ok(raw[soi_pos..].to_vec())
}

/// Captures a single Live View (EVF) preview frame as raw JPEG bytes from a
/// tethered camera via `gphoto2 --port <port> --capture-preview --stdout`.
pub fn capture_tether_preview_jpeg(camera: &ConnectedCamera) -> Result<Vec<u8>, PlatformError> {
    let port = camera.port.trim();
    if port.is_empty() {
        return Err(PlatformError::Tether(
            "tethered camera port must not be empty".to_owned(),
        ));
    }

    let mut cmd = silent_command("gphoto2");
    cmd.args(["--port", port, "--capture-preview", "--stdout"]);
    let output =
        run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT).map_err(map_gphoto2_spawn_error)?;

    if !output.status.success() {
        let detail = format_gphoto2_failure_detail(&output);
        return Err(PlatformError::Tether(format!(
            "gphoto2 live view preview capture failed on {port}: {detail}"
        )));
    }

    extract_jpeg_from_preview_bytes(&output.stdout)
}

/// Detects cameras connected over USB/PTP using `gphoto2 --auto-detect`.
///
/// Returns an empty `Vec` gracefully when `gphoto2` is not installed or no
/// cameras are detected.
pub fn detect_tethered_cameras() -> Vec<ConnectedCamera> {
    let mut cmd = silent_command("gphoto2");
    cmd.arg("--auto-detect");
    let Ok(output) = run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT) else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    parse_gphoto2_auto_detect(&String::from_utf8_lossy(&output.stdout))
}

fn query_gphoto2_config(key: &str) -> Option<String> {
    let mut cmd = silent_command("gphoto2");
    cmd.args(["--get-config", key]);
    let output = run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT).ok()?;
    if !output.status.success() {
        return None;
    }
    parse_gphoto2_config_current(&String::from_utf8_lossy(&output.stdout))
}

/// Queries live ISO, shutter speed, aperture, and battery level from the
/// connected camera via `gphoto2 --get-config`.
pub fn read_tethered_camera_settings() -> CameraSettings {
    if !gphoto2_available() {
        return CameraSettings::default();
    }

    let iso = query_gphoto2_config("iso");
    let shutter_speed = query_gphoto2_config("shutterspeed");
    let aperture = query_gphoto2_config("aperture").or_else(|| query_gphoto2_config("f-number"));
    let battery = query_gphoto2_config("batterylevel");

    CameraSettings {
        iso,
        shutter_speed,
        aperture,
        battery,
    }
}

fn build_tether_capture_args(
    port: Option<&str>,
    capture_dir: &Path,
    filename_prefix: &str,
    seq: u64,
) -> Vec<OsString> {
    let prefix = sanitize_filename_prefix(filename_prefix);
    // Escape literal `%` in capture_dir so gphoto2 never interprets directory names
    // like `/shoots/50%off` as `--filename` format specifiers.
    let escaped_dir = PathBuf::from(capture_dir.to_string_lossy().replace('%', "%%"));
    let filename_template = escaped_dir.join(format!("{prefix}_%Y%m%d_%H%M%S_{seq:04}.%C"));
    let mut args = Vec::with_capacity(5);
    if let Some(p) = port {
        args.push(OsString::from("--port"));
        args.push(OsString::from(p));
    }
    args.push(OsString::from("--capture-image-and-download"));
    args.push(OsString::from("--filename"));
    args.push(filename_template.into_os_string());
    args
}

/// Triggers a shutter release on the connected camera (or a specific `camera` port
/// when provided) and downloads the captured image into `capture_dir`.
///
/// Appends a monotonic atomic sequence suffix (`{prefix}_%Y%m%d_%H%M%S_{seq:04}.%C`)
/// without `--force-overwrite` so sub-second bursts never overwrite prior captures.
pub fn trigger_tethered_capture_on_camera(
    camera: Option<&ConnectedCamera>,
    capture_dir: &Path,
    filename_prefix: &str,
) -> Result<PathBuf, PlatformError> {
    let port = match camera {
        Some(cam) => {
            let trimmed = cam.port.trim();
            if trimmed.is_empty() {
                return Err(PlatformError::Tether(
                    "tethered camera port must not be empty".to_owned(),
                ));
            }
            Some(trimmed)
        }
        None => None,
    };

    std::fs::create_dir_all(capture_dir)?;

    let pre_existing = list_regular_files(capture_dir);
    let capture_started = SystemTime::now();
    let seq = TETHER_CAPTURE_SEQ.fetch_add(1, Ordering::Relaxed);
    let args = build_tether_capture_args(port, capture_dir, filename_prefix, seq);

    let mut cmd = silent_command("gphoto2");
    cmd.args(&args);
    let output =
        run_command_with_timeout(&mut cmd, GPHOTO2_CMD_TIMEOUT).map_err(map_gphoto2_spawn_error)?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    if !output.status.success() {
        let detail = [stderr.trim(), stdout.trim()]
            .into_iter()
            .find(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("exit status {}", output.status));
        return Err(PlatformError::Tether(format!(
            "gphoto2 capture failed (verify a supported camera is connected and unlocked): {detail}"
        )));
    }

    if let Some(parsed) =
        parse_gphoto2_saved_path(&stdout).or_else(|| parse_gphoto2_saved_path(&stderr))
    {
        if parsed.is_file() {
            return Ok(parsed);
        }
        let joined = capture_dir.join(&parsed);
        if joined.is_file() {
            return Ok(joined);
        }
        return Ok(parsed);
    }

    if let Some(newest) = find_newest_captured_file(capture_dir, &pre_existing, capture_started) {
        return Ok(newest);
    }

    Err(PlatformError::Tether(format!(
        "gphoto2 reported success, but no captured file was found in {}",
        capture_dir.display()
    )))
}

/// Triggers a shutter release on the connected camera and downloads the
/// captured image into `capture_dir`.
pub fn trigger_tethered_capture(
    capture_dir: &Path,
    filename_prefix: &str,
) -> Result<PathBuf, PlatformError> {
    trigger_tethered_capture_on_camera(None, capture_dir, filename_prefix)
}

fn sanitize_filename_prefix(prefix: &str) -> String {
    let cleaned: String = prefix
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '%' => '_',
            other => other,
        })
        .collect();
    if cleaned.is_empty() {
        "capture".to_owned()
    } else {
        cleaned
    }
}

fn parse_gphoto2_saved_path(output: &str) -> Option<PathBuf> {
    const MARKER: &str = "Saving file as ";
    // Prefer the last match in case multiple lines appear (e.g., RAW + JPEG burst).
    for raw_line in output.lines().rev() {
        let trimmed = raw_line.trim();
        if let Some(pos) = trimmed.find(MARKER) {
            let path_str = trimmed[pos + MARKER.len()..].trim().trim_matches('"');
            if !path_str.is_empty() {
                return Some(PathBuf::from(path_str));
            }
        }
    }
    None
}

fn list_regular_files(dir: &Path) -> HashSet<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return HashSet::new();
    };
    entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect()
}

fn find_newest_captured_file(
    capture_dir: &Path,
    pre_existing: &HashSet<PathBuf>,
    capture_started: SystemTime,
) -> Option<PathBuf> {
    let entries = std::fs::read_dir(capture_dir).ok()?;
    let mut best_new: Option<(SystemTime, PathBuf)> = None;
    let mut best_recent: Option<(SystemTime, PathBuf)> = None;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);

        if !pre_existing.contains(&path) {
            let replace = best_new
                .as_ref()
                .is_none_or(|(best_t, _)| modified >= *best_t);
            if replace {
                best_new = Some((modified, path.clone()));
            }
        }

        if modified >= capture_started {
            let replace = best_recent
                .as_ref()
                .is_none_or(|(best_t, _)| modified >= *best_t);
            if replace {
                best_recent = Some((modified, path));
            }
        }
    }

    best_new.or(best_recent).map(|(_, path)| path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_camera_gphoto2_auto_detect_table() {
        let stdout = "\
Model                          Port
----------------------------------------------------------
Canon EOS R5                   usb:001,004
Sony Alpha-A7 IV (Control)     usb:002,009
Nikon Z8                       ptpip:192.168.1.42
";

        let cameras = parse_gphoto2_auto_detect(stdout);
        assert_eq!(
            cameras,
            vec![
                ConnectedCamera {
                    model: "Canon EOS R5".to_owned(),
                    port: "usb:001,004".to_owned(),
                    backend: "gphoto2".to_owned(),
                },
                ConnectedCamera {
                    model: "Sony Alpha-A7 IV (Control)".to_owned(),
                    port: "usb:002,009".to_owned(),
                    backend: "gphoto2".to_owned(),
                },
                ConnectedCamera {
                    model: "Nikon Z8".to_owned(),
                    port: "ptpip:192.168.1.42".to_owned(),
                    backend: "gphoto2".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn parses_empty_gphoto2_auto_detect_table() {
        let stdout = "\
Model                          Port
----------------------------------------------------------
";
        assert!(parse_gphoto2_auto_detect(stdout).is_empty());
        assert!(parse_gphoto2_auto_detect("").is_empty());
        assert!(parse_gphoto2_auto_detect("   \r\n  ").is_empty());
    }

    #[test]
    fn parses_gphoto2_config_current_values() {
        let iso_out = "\
Label: ISO Speed
Readonly: 0
Type: RADIO
Current: 400
Choice: 0 Auto
Choice: 1 100
Choice: 2 400
END
";
        assert_eq!(
            parse_gphoto2_config_current(iso_out),
            Some("400".to_owned())
        );

        let shutter_out = "\
Label: Shutter Speed
Readonly: 0
Type: RADIO
Current: 1/250
END
";
        assert_eq!(
            parse_gphoto2_config_current(shutter_out),
            Some("1/250".to_owned())
        );

        let aperture_out = "\
Label: Aperture
Readonly: 0
Type: RADIO
Current: 2.8
END
";
        assert_eq!(
            parse_gphoto2_config_current(aperture_out),
            Some("2.8".to_owned())
        );

        let battery_out = "\
Label: Battery Level
Readonly: 1
Type: TEXT
Current: 85%
END
";
        assert_eq!(
            parse_gphoto2_config_current(battery_out),
            Some("85%".to_owned())
        );

        assert_eq!(
            parse_gphoto2_config_current("Label: ISO\nCurrent:   \nEND"),
            None
        );
        assert_eq!(parse_gphoto2_config_current("Label: ISO\nEND"), None);
    }

    #[test]
    fn parses_gphoto2_saved_path_from_capture_stdout() {
        let stdout = "\
New file is in location /DCIM/100CANON/IMG_0042.CR3 on the camera
Saving file as /tmp/session/studio_20261226_014931.cr3
Deleting file /DCIM/100CANON/IMG_0042.CR3 on the camera
";
        assert_eq!(
            parse_gphoto2_saved_path(stdout),
            Some(PathBuf::from("/tmp/session/studio_20261226_014931.cr3"))
        );

        let win_stdout = "Saving file as C:\\Captures\\shoot_20261226_014931.arw\r\n";
        assert_eq!(
            parse_gphoto2_saved_path(win_stdout),
            Some(PathBuf::from(r"C:\Captures\shoot_20261226_014931.arw"))
        );
    }

    #[test]
    fn sanitize_prefix_replaces_unsafe_chars() {
        assert_eq!(sanitize_filename_prefix("studio/set:1"), "studio_set_1");
        assert_eq!(sanitize_filename_prefix("shoot_%Y_%f%C"), "shoot__Y__f_C");
        assert_eq!(sanitize_filename_prefix("100%_raw"), "100__raw");
        assert_eq!(sanitize_filename_prefix("   "), "capture");
    }

    #[test]
    fn tether_capture_args_omit_force_overwrite_include_seq_and_optional_port() {
        let dir = Path::new("/tmp/captures");
        let args_no_port = build_tether_capture_args(None, dir, "burst%1", 7);
        let strings: Vec<String> = args_no_port
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!strings.contains(&"--force-overwrite".to_owned()));
        assert!(!strings.contains(&"--port".to_owned()));
        assert!(strings.contains(&"--capture-image-and-download".to_owned()));
        let tmpl = strings.last().expect("filename template");
        assert!(
            tmpl.ends_with("burst_1_%Y%m%d_%H%M%S_0007.%C"),
            "got {tmpl}"
        );

        let args_with_port = build_tether_capture_args(Some("usb:001,004"), dir, "studio", 42);
        let strings_port: Vec<String> = args_with_port
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(strings_port[0], "--port");
        assert_eq!(strings_port[1], "usb:001,004");
        assert!(!strings_port.contains(&"--force-overwrite".to_owned()));
        assert!(
            strings_port
                .last()
                .unwrap()
                .ends_with("studio_%Y%m%d_%H%M%S_0042.%C")
        );

        let empty_port_cam = ConnectedCamera {
            model: "Canon EOS R5".to_owned(),
            port: "  ".to_owned(),
            backend: "gphoto2".to_owned(),
        };
        assert!(matches!(
            trigger_tethered_capture_on_camera(Some(&empty_port_cam), dir, "shot"),
            Err(PlatformError::Tether(_))
        ));
    }

    #[test]
    fn tether_capture_args_escape_percent_in_capture_dir() {
        let dir = Path::new("/shoots/50%off/set%2");
        let args = build_tether_capture_args(None, dir, "shot", 3);
        let tmpl = args.last().unwrap().to_string_lossy();
        assert!(
            tmpl.contains("50%%off"),
            "expected escaped %% in capture_dir, got {tmpl}"
        );
        assert!(
            tmpl.contains("set%%2"),
            "expected escaped %% in capture_dir, got {tmpl}"
        );
        assert!(
            tmpl.ends_with("shot_%Y%m%d_%H%M%S_0003.%C"),
            "expected intact gphoto2 format specifiers, got {tmpl}"
        );
    }

    #[test]
    fn parses_gphoto2_config_choices_for_iso_shutter_and_aperture() {
        let canon_iso = "\
Label: ISO Speed
Readonly: 0
Type: RADIO
Current: 400
Choice: 0 Auto
Choice: 1 100
Choice: 2 200
Choice: 3 400
Choice: 4 800

Choice: 5   
Choice:
END
";
        assert_eq!(
            parse_gphoto2_config_choices(canon_iso),
            vec!["Auto", "100", "200", "400", "800"]
        );

        let sony_shutter = "\
Label: Shutter Speed
Readonly: 0
Type: RADIO
Current: 1/250
Choice: 0 Bulb
Choice: 1 1/125
Choice: 2 1/250
Choice: 3 1/4000
END
";
        assert_eq!(
            parse_gphoto2_config_choices(sony_shutter),
            vec!["Bulb", "1/125", "1/250", "1/4000"]
        );

        let aperture = "\
Label: F-Number
Readonly: 0
Type: RADIO
Current: f/2.8
Choice: 0 f/1.4
Choice: 1 f/2.8
Choice: 2 f/5.6
Choice: 3  f/8  
END
";
        assert_eq!(
            parse_gphoto2_config_choices(aperture),
            vec!["f/1.4", "f/2.8", "f/5.6", "f/8"]
        );

        assert!(parse_gphoto2_config_choices("").is_empty());
        assert!(parse_gphoto2_config_choices("Label: ISO\nCurrent: 100\nEND\n").is_empty());
    }

    #[test]
    fn extracts_jpeg_soi_from_preview_bytes_cleanly() {
        let pure_jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9];
        assert_eq!(
            extract_jpeg_from_preview_bytes(&pure_jpeg).expect("pure JPEG should succeed"),
            pure_jpeg
        );

        let mut prefixed = b"Capturing preview frame...\n".to_vec();
        prefixed.extend_from_slice(&pure_jpeg);
        assert_eq!(
            extract_jpeg_from_preview_bytes(&prefixed)
                .expect("prefixed JPEG should strip text prefix"),
            pure_jpeg
        );

        assert!(matches!(
            extract_jpeg_from_preview_bytes(&[]),
            Err(PlatformError::Tether(_))
        ));
        assert!(matches!(
            extract_jpeg_from_preview_bytes(b"not a jpeg payload"),
            Err(PlatformError::Tether(_))
        ));
    }

    #[test]
    fn validates_remote_tether_config_and_port_inputs() {
        let cam = ConnectedCamera {
            model: "Canon EOS R5".to_owned(),
            port: "usb:001,004".to_owned(),
            backend: "gphoto2".to_owned(),
        };
        assert!(matches!(
            set_tethered_camera_config(&cam, "  ", "400"),
            Err(PlatformError::Tether(_))
        ));
        assert!(matches!(
            set_tethered_camera_config(&cam, "iso", "  "),
            Err(PlatformError::Tether(_))
        ));

        let empty_port_cam = ConnectedCamera {
            model: "Canon EOS R5".to_owned(),
            port: "  ".to_owned(),
            backend: "gphoto2".to_owned(),
        };
        assert!(matches!(
            read_tethered_camera_choices(&empty_port_cam),
            Err(PlatformError::Tether(_))
        ));
        assert!(matches!(
            set_tethered_camera_config(&empty_port_cam, "iso", "400"),
            Err(PlatformError::Tether(_))
        ));
        assert!(matches!(
            capture_tether_preview_jpeg(&empty_port_cam),
            Err(PlatformError::Tether(_))
        ));
    }
}
