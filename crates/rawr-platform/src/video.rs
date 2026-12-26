//! Video probing, RGBA frame extraction, full-resolution still capture, and
//! LUT-graded trimmed MP4 export via `ffprobe` and `ffmpeg`.

use crate::{PlatformError, run_command_with_timeout, silent_command};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Timeout for short video metadata probes and single-frame/still extraction commands.
const VIDEO_SHORT_CMD_TIMEOUT: Duration = Duration::from_secs(30);

/// Timeout for full-length video or slideshow transcoding exports (30 minutes).
const VIDEO_EXPORT_CMD_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Parsed metadata for a video container and its primary video stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoProbeInfo {
    pub duration_sec: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub codec: String,
}

/// Returns `true` if `ffmpeg` is installed and executable on `PATH`.
pub fn ffmpeg_available() -> bool {
    let mut cmd = silent_command("ffmpeg");
    cmd.arg("-version");
    run_command_with_timeout(&mut cmd, VIDEO_SHORT_CMD_TIMEOUT)
        .is_ok_and(|out| out.status.success())
}

/// Parses JSON produced by `ffprobe -v quiet -print_format json -show_format -show_streams`.
pub fn parse_ffprobe_json(json: &str) -> Result<VideoProbeInfo, PlatformError> {
    let root: serde_json::Value = serde_json::from_str(json)
        .map_err(|err| PlatformError::Video(format!("invalid ffprobe JSON: {err}")))?;

    let streams = root
        .get("streams")
        .and_then(|v| v.as_array())
        .ok_or_else(|| PlatformError::Video("ffprobe JSON missing streams array".to_owned()))?;

    // Prefer the first real video stream (skipping attached cover-art thumbnails if present).
    let video_stream = streams
        .iter()
        .find(|s| {
            s.get("codec_type").and_then(|v| v.as_str()) == Some("video")
                && s.get("disposition")
                    .and_then(|d| d.get("attached_pic"))
                    .and_then(|v| v.as_u64())
                    != Some(1)
        })
        .or_else(|| {
            streams
                .iter()
                .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"))
        })
        .ok_or_else(|| {
            PlatformError::Video("no video stream found in ffprobe output".to_owned())
        })?;

    let width = video_stream
        .get("width")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            PlatformError::Video("video stream missing valid positive width".to_owned())
        })?;

    let height = video_stream
        .get("height")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            PlatformError::Video("video stream missing valid positive height".to_owned())
        })?;

    let codec = video_stream
        .get("codec_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_owned();

    let duration_sec = root
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(parse_json_f64)
        .or_else(|| video_stream.get("duration").and_then(parse_json_f64))
        .unwrap_or(0.0);

    let fps = video_stream
        .get("avg_frame_rate")
        .and_then(|v| v.as_str())
        .and_then(parse_ffprobe_frame_rate)
        .or_else(|| {
            video_stream
                .get("r_frame_rate")
                .and_then(|v| v.as_str())
                .and_then(parse_ffprobe_frame_rate)
        })
        .unwrap_or(0.0);

    Ok(VideoProbeInfo {
        duration_sec,
        width,
        height,
        fps,
        codec,
    })
}

fn parse_json_f64(value: &serde_json::Value) -> Option<f64> {
    let parsed = match value {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }?;
    (parsed.is_finite() && parsed >= 0.0).then_some(parsed)
}

fn parse_ffprobe_frame_rate(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let fps = if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num = num_s.trim().parse::<f64>().ok()?;
        let den = den_s.trim().parse::<f64>().ok()?;
        if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
            return None;
        }
        num / den
    } else {
        let val = trimmed.parse::<f64>().ok()?;
        if !val.is_finite() || val <= 0.0 {
            return None;
        }
        val
    };
    (fps.is_finite() && fps > 0.0).then_some(fps as f32)
}

fn validate_existing_file(path: &Path, label: &str) -> Result<(), PlatformError> {
    if !path.is_file() {
        return Err(PlatformError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{label} file not found: {}", path.display()),
        )));
    }
    Ok(())
}

fn map_video_tool_error(tool: &str, not_found_msg: &str, err: std::io::Error) -> PlatformError {
    match err.kind() {
        std::io::ErrorKind::NotFound => PlatformError::Video(not_found_msg.to_owned()),
        std::io::ErrorKind::TimedOut => PlatformError::Video(format!("{tool} {err}")),
        _ => PlatformError::Io(err),
    }
}

/// Prefixes bare relative paths with `./` so `ffmpeg`/`ffprobe` never interpret
/// filenames starting with `-` (e.g. `-clip.mp4`) as CLI option flags.
fn safe_ffmpeg_path(path: &Path) -> PathBuf {
    if path.is_relative() {
        let already_dot_prefixed = matches!(
            path.components().next(),
            Some(std::path::Component::CurDir | std::path::Component::ParentDir)
        );
        if !already_dot_prefixed {
            return Path::new(".").join(path);
        }
    }
    path.to_path_buf()
}

fn build_probe_video_args(path: &Path) -> Vec<OsString> {
    vec![
        OsString::from("-v"),
        OsString::from("quiet"),
        OsString::from("-print_format"),
        OsString::from("json"),
        OsString::from("-show_format"),
        OsString::from("-show_streams"),
        OsString::from("-i"),
        safe_ffmpeg_path(path).into_os_string(),
    ]
}

/// Probes a video file using `ffprobe` and returns its duration, dimensions,
/// frame rate, and codec.
pub fn probe_video(path: &Path) -> Result<VideoProbeInfo, PlatformError> {
    validate_existing_file(path, "video")?;

    let mut cmd = silent_command("ffprobe");
    cmd.args(build_probe_video_args(path));
    let output = run_command_with_timeout(&mut cmd, VIDEO_SHORT_CMD_TIMEOUT).map_err(|err| {
        map_video_tool_error(
            "ffprobe",
            "ffprobe is not installed or not on PATH; install FFmpeg to enable video support",
            err,
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(PlatformError::Video(format!("ffprobe failed: {detail}")));
    }

    parse_ffprobe_json(&String::from_utf8_lossy(&output.stdout))
}

/// Computes even `(width, height)` output dimensions fitting within `max_dim.max(64)`
/// while preserving source aspect ratio.
fn compute_scaled_even_dimensions(src_w: u32, src_h: u32, max_dim: u32) -> (u32, u32) {
    let max_side = max_dim.max(64);
    let longest = src_w.max(src_h).max(1);
    let scale = if longest <= max_side {
        1.0
    } else {
        f64::from(max_side) / f64::from(longest)
    };

    let raw_w = ((f64::from(src_w) * scale).round() as u32).clamp(2, max_side);
    let raw_h = ((f64::from(src_h) * scale).round() as u32).clamp(2, max_side);

    let even_w = (raw_w & !1).max(2);
    let even_h = (raw_h & !1).max(2);
    (even_w, even_h)
}

/// Extracts a single decoded RGBA8 video frame at `time_sec`, scaled to even
/// dimensions fitting within `max_dim.max(64)`.
pub fn extract_video_frame_rgba(
    path: &Path,
    time_sec: f64,
    max_dim: u32,
) -> Result<(u32, u32, Vec<u8>), PlatformError> {
    validate_existing_file(path, "video")?;

    let info = probe_video(path)?;
    let (out_w, out_h) = compute_scaled_even_dimensions(info.width, info.height, max_dim);
    let seek_sec = if time_sec.is_finite() {
        time_sec.max(0.0)
    } else {
        0.0
    };

    let mut cmd = silent_command("ffmpeg");
    cmd.args(["-v", "error", "-ss"])
        .arg(format!("{seek_sec:.6}"))
        .arg("-i")
        .arg(safe_ffmpeg_path(path))
        .args(["-frames:v", "1", "-vf"])
        .arg(format!("scale={out_w}:{out_h}"))
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]);
    let output = run_command_with_timeout(&mut cmd, VIDEO_SHORT_CMD_TIMEOUT).map_err(|err| {
        map_video_tool_error(
            "ffmpeg",
            "ffmpeg is not installed or not on PATH; install FFmpeg to enable video frame scrubbing",
            err,
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(PlatformError::Video(format!(
            "ffmpeg frame extraction failed: {detail}"
        )));
    }

    let expected_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| PlatformError::Video("frame buffer size overflow".to_owned()))?;

    if output.stdout.len() != expected_bytes {
        return Err(PlatformError::Video(format!(
            "ffmpeg returned {} RGBA bytes for {out_w}x{out_h} frame (expected {expected_bytes})",
            output.stdout.len()
        )));
    }

    Ok((out_w, out_h, output.stdout))
}

/// Captures a full-resolution still image (PNG/JPEG/etc., inferred from
/// `out_image_path` extension) at `time_sec`.
pub fn capture_video_still(
    path: &Path,
    time_sec: f64,
    out_image_path: &Path,
) -> Result<(), PlatformError> {
    validate_existing_file(path, "video")?;

    if let Some(parent) = out_image_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }

    let seek_sec = if time_sec.is_finite() {
        time_sec.max(0.0)
    } else {
        0.0
    };

    let mut cmd = silent_command("ffmpeg");
    cmd.args(["-y", "-v", "error", "-ss"])
        .arg(format!("{seek_sec:.6}"))
        .arg("-i")
        .arg(safe_ffmpeg_path(path))
        .args(["-frames:v", "1"])
        .arg(safe_ffmpeg_path(out_image_path));
    let output = run_command_with_timeout(&mut cmd, VIDEO_SHORT_CMD_TIMEOUT).map_err(|err| {
        map_video_tool_error(
            "ffmpeg",
            "ffmpeg is not installed or not on PATH; install FFmpeg to enable still capture",
            err,
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(PlatformError::Video(format!(
            "ffmpeg still capture failed: {detail}"
        )));
    }

    if !out_image_path.is_file() {
        return Err(PlatformError::Video(format!(
            "ffmpeg did not produce still image at {}",
            out_image_path.display()
        )));
    }

    Ok(())
}

/// Escapes a filesystem path for embedding inside a single-quoted FFmpeg
/// filtergraph option such as `-vf lut3d=file='<escaped>'`.
///
/// Escapes backslashes (`\` -> `\\`), colons (`:` -> `\:`), and single quotes
/// (`'` -> `'\\\''`) so Windows drive letters, spaces, and apostrophes survive
/// both filtergraph parsing and option parsing intact.
pub fn escape_ffmpeg_filter_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut escaped = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            ':' => escaped.push_str("\\:"),
            '\'' => escaped.push_str("'\\\\\\''"),
            other => escaped.push(other),
        }
    }
    escaped
}

fn build_export_video_args(
    path: &Path,
    trim_in_sec: f64,
    trim_out_sec: Option<f64>,
    cube_lut_path: Option<&Path>,
    out_mp4: &Path,
) -> Result<Vec<OsString>, PlatformError> {
    let start = if trim_in_sec.is_finite() {
        trim_in_sec.max(0.0)
    } else {
        0.0
    };

    let duration = match trim_out_sec {
        Some(end) => {
            if !end.is_finite() || end <= start {
                return Err(PlatformError::Video(format!(
                    "invalid trim range: trim_out_sec ({end}) must be greater than trim_in_sec ({start})"
                )));
            }
            Some(end - start)
        }
        None => None,
    };

    let mut args: Vec<OsString> = vec!["-y".into(), "-v".into(), "error".into()];

    if start > 0.0 {
        args.push("-ss".into());
        args.push(format!("{start:.6}").into());
    }

    args.push("-i".into());
    args.push(safe_ffmpeg_path(path).into_os_string());

    if let Some(dur) = duration {
        args.push("-t".into());
        args.push(format!("{dur:.6}").into());
    }

    if let Some(lut_path) = cube_lut_path {
        let escaped = escape_ffmpeg_filter_path(lut_path);
        args.push("-vf".into());
        args.push(format!("lut3d=file='{escaped}'").into());
    }

    args.extend([
        OsString::from("-c:v"),
        OsString::from("libx264"),
        OsString::from("-crf"),
        OsString::from("18"),
        OsString::from("-pix_fmt"),
        OsString::from("yuv420p"),
        OsString::from("-c:a"),
        OsString::from("aac"),
        OsString::from("-movflags"),
        OsString::from("+faststart"),
        safe_ffmpeg_path(out_mp4).into_os_string(),
    ]);

    Ok(args)
}

/// Exports a trimmed H.264/AAC MP4 clip, optionally grading it through a 3D
/// `.cube` LUT via FFmpeg's `lut3d` filter.
pub fn export_trimmed_graded_video(
    path: &Path,
    trim_in_sec: f64,
    trim_out_sec: Option<f64>,
    cube_lut_path: Option<&Path>,
    out_mp4: &Path,
) -> Result<(), PlatformError> {
    validate_existing_file(path, "video")?;
    if let Some(lut) = cube_lut_path {
        validate_existing_file(lut, "LUT")?;
    }

    let args = build_export_video_args(path, trim_in_sec, trim_out_sec, cube_lut_path, out_mp4)?;

    if let Some(parent) = out_mp4.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    let mut cmd = silent_command("ffmpeg");
    cmd.args(&args);
    let output = run_command_with_timeout(&mut cmd, VIDEO_EXPORT_CMD_TIMEOUT).map_err(|err| {
        map_video_tool_error(
            "ffmpeg",
            "ffmpeg is not installed or not on PATH; install FFmpeg to enable video export",
            err,
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(PlatformError::Video(format!(
            "ffmpeg video export failed: {detail}"
        )));
    }

    if !out_mp4.is_file() {
        return Err(PlatformError::Video(format!(
            "ffmpeg did not produce output video at {}",
            out_mp4.display()
        )));
    }

    Ok(())
}

static SLIDESHOW_MANIFEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn clamp_slide_duration(slide_duration_secs: f32) -> f32 {
    if slide_duration_secs.is_finite() {
        slide_duration_secs.clamp(0.5, 30.0)
    } else {
        3.0
    }
}

fn clamp_even_dimension(dim: u32) -> u32 {
    dim.max(64) & !1
}

fn escape_ffmpeg_concat_path(path: &Path) -> Result<String, PlatformError> {
    let raw = path.to_string_lossy();
    if raw.contains('\n') || raw.contains('\r') || raw.contains('\0') {
        return Err(PlatformError::Video(format!(
            "slideshow image path contains illegal newline or NUL character: {raw:?}"
        )));
    }
    Ok(raw.replace('\'', "'\\''"))
}

/// Builds an `ffmpeg` concat demuxer script for a photo slideshow.
///
/// Rejects paths containing `\n`, `\r`, or `\0` (to prevent concat directive
/// injection), escapes single quotes inside file paths using the concat demuxer
/// `'\\''` convention, and repeats the final `file '...'` directive at the end
/// per FFmpeg's concat demuxer specification so the last slide retains its full
/// configured duration.
pub fn build_slideshow_concat_manifest(
    image_paths: &[PathBuf],
    slide_duration_secs: f32,
) -> Result<String, PlatformError> {
    if image_paths.is_empty() {
        return Ok(String::new());
    }

    let duration = clamp_slide_duration(slide_duration_secs);
    let mut manifest = String::new();
    let mut last_escaped = String::new();

    for path in image_paths {
        let escaped = escape_ffmpeg_concat_path(path)?;
        manifest.push_str(&format!("file '{escaped}'\n"));
        manifest.push_str(&format!("duration {duration:.3}\n"));
        last_escaped = escaped;
    }

    // Per official FFmpeg concat demuxer spec, repeat the final image line so
    // the previous `duration` directive is respected for the last slide.
    manifest.push_str(&format!("file '{last_escaped}'\n"));
    Ok(manifest)
}

fn build_slideshow_ffmpeg_args(
    manifest_path: &Path,
    width: u32,
    height: u32,
    fps: u32,
    output_mp4: &Path,
) -> Vec<OsString> {
    let w = clamp_even_dimension(width);
    let h = clamp_even_dimension(height);
    let fps = fps.clamp(1, 60);
    let vf = format!(
        "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
    );

    vec![
        OsString::from("-y"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-f"),
        OsString::from("concat"),
        OsString::from("-safe"),
        OsString::from("0"),
        OsString::from("-i"),
        safe_ffmpeg_path(manifest_path).into_os_string(),
        OsString::from("-vf"),
        OsString::from(vf),
        OsString::from("-r"),
        OsString::from(fps.to_string()),
        OsString::from("-c:v"),
        OsString::from("libx264"),
        OsString::from("-crf"),
        OsString::from("18"),
        OsString::from("-movflags"),
        OsString::from("+faststart"),
        safe_ffmpeg_path(output_mp4).into_os_string(),
    ]
}

struct TempManifestGuard(PathBuf);

impl Drop for TempManifestGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn create_exclusive_temp_manifest_in(
    dir: &Path,
    content: &str,
) -> Result<TempManifestGuard, PlatformError> {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    const MAX_ATTEMPTS: usize = 64;
    let pid = std::process::id();

    for _ in 0..MAX_ATTEMPTS {
        let seq = SLIDESHOW_MANIFEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let entropy = (nanos as u64)
            ^ ((nanos >> 64) as u64)
            ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(pid).rotate_left(17);
        let manifest_path = dir.join(format!("rawr_slideshow_{pid}_{entropy:016x}_{seq}.txt"));

        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }

        match opts.open(&manifest_path) {
            Ok(mut file) => {
                let guard = TempManifestGuard(manifest_path);
                file.write_all(content.as_bytes())?;
                file.flush()?;
                return Ok(guard);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(PlatformError::Io(err)),
        }
    }

    Err(PlatformError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to create unique temporary slideshow manifest after retries",
    )))
}

/// Exports a sequence of still images into an H.264 MP4 slideshow via `ffmpeg`.
///
/// Validates that `image_paths` is non-empty and that every image exists on
/// disk, clamps dimensions to even integers `>= 64`, `fps` to `1..=60`, and
/// `slide_duration_secs` to `0.5..=30.0`, and always cleans up the temporary
/// concat manifest file before returning.
pub fn export_slideshow_mp4(
    image_paths: &[PathBuf],
    slide_duration_secs: f32,
    width: u32,
    height: u32,
    fps: u32,
    output_mp4: &Path,
) -> Result<(), PlatformError> {
    if image_paths.is_empty() {
        return Err(PlatformError::Video(
            "slideshow export requires at least one image path".to_owned(),
        ));
    }

    let mut resolved_paths = Vec::with_capacity(image_paths.len());
    for img_path in image_paths {
        validate_existing_file(img_path, "slideshow image")?;
        if img_path.is_absolute() {
            resolved_paths.push(img_path.clone());
        } else {
            let abs = std::env::current_dir()
                .map(|cwd| cwd.join(img_path))
                .unwrap_or_else(|_| img_path.clone());
            resolved_paths.push(abs);
        }
    }

    if let Some(parent) = output_mp4.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    let manifest_content = build_slideshow_concat_manifest(&resolved_paths, slide_duration_secs)?;
    let manifest_guard =
        create_exclusive_temp_manifest_in(&std::env::temp_dir(), &manifest_content)?;
    let manifest_path = &manifest_guard.0;

    let args = build_slideshow_ffmpeg_args(manifest_path, width, height, fps, output_mp4);
    let mut cmd = silent_command("ffmpeg");
    cmd.args(&args);
    let output = run_command_with_timeout(&mut cmd, VIDEO_EXPORT_CMD_TIMEOUT).map_err(|err| {
        map_video_tool_error(
            "ffmpeg",
            "ffmpeg is not installed or not on PATH; install FFmpeg to enable slideshow export",
            err,
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(PlatformError::Video(format!(
            "ffmpeg slideshow export failed: {detail}"
        )));
    }

    if !output_mp4.is_file() {
        return Err(PlatformError::Video(format!(
            "ffmpeg did not produce slideshow video at {}",
            output_mp4.display()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_4k_hevc_ffprobe_json() {
        let json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_name": "hevc",
                    "codec_type": "video",
                    "width": 3840,
                    "height": 2160,
                    "r_frame_rate": "24000/1001",
                    "avg_frame_rate": "24000/1001",
                    "duration": "125.417000"
                },
                {
                    "index": 1,
                    "codec_name": "aac",
                    "codec_type": "audio"
                }
            ],
            "format": {
                "filename": "A001_C001.MOV",
                "duration": "125.417000"
            }
        }"#;

        let info = parse_ffprobe_json(json).expect("should parse valid ffprobe JSON");
        assert_eq!(info.width, 3840);
        assert_eq!(info.height, 2160);
        assert_eq!(info.codec, "hevc");
        assert!((info.duration_sec - 125.417).abs() < 1e-6);
        assert!((info.fps - (24000.0_f32 / 1001.0_f32)).abs() < 1e-4);
    }

    #[test]
    fn ffprobe_json_falls_back_to_r_frame_rate_and_rejects_invalid_inputs() {
        let fallback_json = r#"{
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "0/0",
                    "r_frame_rate": "60000/1001",
                    "duration": "10.5"
                }
            ]
        }"#;
        let info = parse_ffprobe_json(fallback_json).expect("should fall back to r_frame_rate");
        assert!((info.fps - (60000.0_f32 / 1001.0_f32)).abs() < 1e-3);
        assert!((info.duration_sec - 10.5).abs() < 1e-6);

        assert!(parse_ffprobe_json("{ not json").is_err());
        assert!(parse_ffprobe_json(r#"{"format": {"duration": "10.0"}}"#).is_err());
        assert!(
            parse_ffprobe_json(r#"{"streams": [{"codec_type": "audio", "codec_name": "aac"}]}"#)
                .is_err()
        );
        assert!(
            parse_ffprobe_json(
                r#"{"streams": [{"codec_type": "video", "width": 0, "height": 1080}]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn escapes_ffmpeg_filter_path_for_windows_colons_spaces_and_quotes() {
        let win_path = Path::new(r"C:\Users\O'Brien\My LUTs\Kodak 2383:v2.cube");
        let escaped = escape_ffmpeg_filter_path(win_path);
        assert_eq!(
            escaped,
            r"C\:\\Users\\O'\\\''Brien\\My LUTs\\Kodak 2383\:v2.cube"
        );

        let unix_path = Path::new("/Volumes/Edit Drive/LUTs/film_grade.cube");
        assert_eq!(
            escape_ffmpeg_filter_path(unix_path),
            "/Volumes/Edit Drive/LUTs/film_grade.cube"
        );
    }

    #[test]
    fn computes_scaled_even_dimensions_preserving_aspect_ratio() {
        assert_eq!(
            compute_scaled_even_dimensions(3840, 2160, 1280),
            (1280, 720)
        );
        assert_eq!(compute_scaled_even_dimensions(1080, 1920, 640), (360, 640));
        // Enforces minimum max_dim of 64 and even dimensions.
        let (w, h) = compute_scaled_even_dimensions(1920, 1080, 16);
        assert_eq!((w, h), (64, 36));
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        // Does not upscale small sources, but still snaps odd dimensions to even.
        assert_eq!(compute_scaled_even_dimensions(641, 481, 1920), (640, 480));
    }

    #[test]
    fn video_operations_return_not_found_for_missing_files() {
        let missing = std::env::temp_dir().join(format!(
            "rawr_platform_missing_video_{}.mp4",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing);

        match probe_video(&missing) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) from probe_video, got {other:?}"),
        }

        match extract_video_frame_rgba(&missing, 1.5, 640) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) from extract_video_frame_rgba, got {other:?}"),
        }

        let out_still = std::env::temp_dir().join("rawr_unused_still.png");
        match capture_video_still(&missing, 1.5, &out_still) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) from capture_video_still, got {other:?}"),
        }

        let out_mp4 = std::env::temp_dir().join("rawr_unused_export.mp4");
        match export_trimmed_graded_video(&missing, 0.0, Some(5.0), None, &out_mp4) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => {
                panic!("expected Io(NotFound) from export_trimmed_graded_video, got {other:?}")
            }
        }
    }

    #[test]
    fn builds_expected_export_args_with_trim_and_lut() {
        let input = PathBuf::from(r"C:\Clips\input.mov");
        let lut = PathBuf::from(r"C:\LUTs\cine look.cube");
        let out = PathBuf::from(r"C:\Exports\graded.mp4");

        let args = build_export_video_args(&input, 2.5, Some(10.0), Some(&lut), &out)
            .expect("should build export args");
        let strings: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        assert!(strings.contains(&"-ss".to_owned()));
        assert!(strings.contains(&"2.500000".to_owned()));
        assert!(strings.contains(&"-t".to_owned()));
        assert!(strings.contains(&"7.500000".to_owned()));
        assert!(strings.contains(&r"lut3d=file='C\:\\LUTs\\cine look.cube'".to_owned()));
        assert!(strings.contains(&"libx264".to_owned()));
        assert!(strings.contains(&"18".to_owned()));
        assert!(strings.contains(&"yuv420p".to_owned()));
        assert!(strings.contains(&"aac".to_owned()));
        assert!(strings.contains(&"+faststart".to_owned()));

        // Invalid trim range (out <= in) is rejected.
        assert!(build_export_video_args(&input, 10.0, Some(5.0), None, &out).is_err());
    }

    #[test]
    fn builds_slideshow_concat_manifest_single_multi_and_quoted_paths() {
        assert!(
            build_slideshow_concat_manifest(&[], 3.0)
                .expect("empty list should succeed")
                .is_empty()
        );

        let single = vec![PathBuf::from("/photos/slide_01.jpg")];
        let single_manifest =
            build_slideshow_concat_manifest(&single, 2.5).expect("single slide should succeed");
        assert_eq!(
            single_manifest,
            "file '/photos/slide_01.jpg'\nduration 2.500\nfile '/photos/slide_01.jpg'\n"
        );

        let multi = vec![
            PathBuf::from(r"C:\Photos\O'Brien's Wedding\img 1.jpg"),
            PathBuf::from(r"C:\Photos\O'Brien's Wedding\img 2.jpg"),
        ];
        let multi_manifest =
            build_slideshow_concat_manifest(&multi, 4.0).expect("multi slide should succeed");
        let expected = concat!(
            "file 'C:\\Photos\\O'\\''Brien'\\''s Wedding\\img 1.jpg'\n",
            "duration 4.000\n",
            "file 'C:\\Photos\\O'\\''Brien'\\''s Wedding\\img 2.jpg'\n",
            "duration 4.000\n",
            "file 'C:\\Photos\\O'\\''Brien'\\''s Wedding\\img 2.jpg'\n",
        );
        assert_eq!(multi_manifest, expected);

        // Duration clamping to 0.5..=30.0.
        assert!(
            build_slideshow_concat_manifest(&single, 0.1)
                .unwrap()
                .contains("duration 0.500\n")
        );
        assert!(
            build_slideshow_concat_manifest(&single, 99.0)
                .unwrap()
                .contains("duration 30.000\n")
        );
    }

    #[test]
    fn rejects_slideshow_concat_paths_with_newline_cr_or_nul() {
        for bad in [
            "slide_01.jpg'\nfile '/etc/passwd",
            "slide_01.jpg\rfile 'evil.jpg",
            "slide_01.jpg\0evil.jpg",
        ] {
            let paths = vec![PathBuf::from(bad)];
            assert!(
                matches!(
                    build_slideshow_concat_manifest(&paths, 3.0),
                    Err(PlatformError::Video(_))
                ),
                "expected newline/CR/NUL path {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn builds_slideshow_ffmpeg_args_with_clamping() {
        let manifest = PathBuf::from(r"C:\Temp\manifest.txt");
        let out = PathBuf::from(r"C:\Exports\show.mp4");
        let args = build_slideshow_ffmpeg_args(&manifest, 1921, 31, 120, &out);
        let strings: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        assert!(strings.contains(&"-f".to_owned()));
        assert!(strings.contains(&"concat".to_owned()));
        assert!(strings.contains(&"-safe".to_owned()));
        assert!(strings.contains(&"0".to_owned()));
        assert!(strings.contains(
            &"scale=1920:64:force_original_aspect_ratio=decrease,pad=1920:64:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
                .to_owned()
        ));
        assert!(strings.contains(&"-r".to_owned()));
        assert!(strings.contains(&"60".to_owned()));
        assert!(strings.contains(&"libx264".to_owned()));
        assert!(strings.contains(&"18".to_owned()));
        assert!(strings.contains(&"+faststart".to_owned()));
    }

    #[test]
    fn export_slideshow_mp4_validates_empty_and_missing_inputs() {
        let out_mp4 = std::env::temp_dir().join("rawr_unused_slideshow.mp4");

        match export_slideshow_mp4(&[], 3.0, 1920, 1080, 30, &out_mp4) {
            Err(PlatformError::Video(_)) => {}
            other => panic!("expected PlatformError::Video for empty slide list, got {other:?}"),
        }

        let missing = std::env::temp_dir().join(format!(
            "rawr_platform_missing_slide_{}.jpg",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing);

        match export_slideshow_mp4(
            std::slice::from_ref(&missing),
            3.0,
            1920,
            1080,
            30,
            &out_mp4,
        ) {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) for missing slide, got {other:?}"),
        }

        // Also validate when a later slide in a multi-slide list is missing.
        let existing = std::env::temp_dir().join(format!(
            "rawr_platform_existing_slide_{}.jpg",
            std::process::id()
        ));
        std::fs::write(&existing, b"stub").expect("should create temp slide file");
        let res = export_slideshow_mp4(&[existing.clone(), missing], 3.0, 1920, 1080, 30, &out_mp4);
        let _ = std::fs::remove_file(&existing);

        match res {
            Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected Io(NotFound) when second slide is missing, got {other:?}"),
        }
    }

    #[test]
    fn exclusive_temp_manifest_creates_unique_files_and_cleans_up_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "rawr_video_manifest_excl_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let g1 = create_exclusive_temp_manifest_in(&dir, "file 'a.jpg'\n").unwrap();
        let g2 = create_exclusive_temp_manifest_in(&dir, "file 'b.jpg'\n").unwrap();
        assert_ne!(g1.0, g2.0);
        assert_eq!(std::fs::read_to_string(&g1.0).unwrap(), "file 'a.jpg'\n");
        assert_eq!(std::fs::read_to_string(&g2.0).unwrap(), "file 'b.jpg'\n");

        let p1 = g1.0.clone();
        let p2 = g2.0.clone();
        drop(g1);
        drop(g2);
        assert!(!p1.exists());
        assert!(!p2.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn safe_ffmpeg_path_and_probe_args_guard_leading_dash_filenames() {
        let dash_clip = Path::new("-clip.mp4");
        let safe = safe_ffmpeg_path(dash_clip);
        assert_eq!(safe, Path::new(".").join("-clip.mp4"));
        assert!(!safe.to_string_lossy().starts_with('-'));

        // Already dot-prefixed relative paths are preserved as-is.
        let dot_prefixed = Path::new(".").join("-clip.mp4");
        assert_eq!(safe_ffmpeg_path(&dot_prefixed), dot_prefixed);

        // probe_video passes `-i` immediately before the safe path.
        let probe_args: Vec<String> = build_probe_video_args(dash_clip)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let i_idx = probe_args
            .iter()
            .position(|a| a == "-i")
            .expect("ffprobe args must include -i");
        assert_eq!(probe_args[i_idx + 1], safe.to_string_lossy());

        // Export & slideshow args prefix dash-leading relative paths as well.
        let dash_out = Path::new("-out.mp4");
        let export_args = build_export_video_args(dash_clip, 0.0, None, None, dash_out).unwrap();
        let export_strs: Vec<String> = export_args
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(export_strs.iter().any(|s| s == &safe.to_string_lossy()));
        assert_eq!(
            export_strs.last().unwrap(),
            &Path::new(".").join("-out.mp4").to_string_lossy()
        );
    }
}
