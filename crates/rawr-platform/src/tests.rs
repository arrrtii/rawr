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
        other => {
            panic!("expected Io(NotFound) for directory in open_in_os_print_dialog, got {other:?}")
        }
    }

    match send_to_system_printer(&dir) {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => {
            panic!("expected Io(NotFound) for directory in send_to_system_printer, got {other:?}")
        }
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

#[test]
fn run_command_cancellable_drains_large_stderr_without_deadlock_and_honors_cancel() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    // 1. Emit > 256 KiB to stderr (exceeds default OS pipe buffer on Windows/Linux/macOS)
    //    with a non-zero exit code and a 4 KiB capture cap.
    #[cfg(target_os = "windows")]
    let mut loud_cmd = {
        let mut c = silent_command("powershell");
        c.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Console]::Error.Write(('E' * 300000) + 'TAIL_MARKER'); exit 7",
        ]);
        c
    };
    #[cfg(not(target_os = "windows"))]
    let mut loud_cmd = {
        let mut c = silent_command("sh");
        c.args([
            "-c",
            "head -c 300000 /dev/zero | tr '\\0' 'E' >&2; printf 'TAIL_MARKER' >&2; exit 7",
        ]);
        c
    };

    let out = run_command_cancellable(
        &mut loud_cmd,
        CommandRunOptions {
            timeout: Duration::from_secs(15),
            max_stdout_bytes: Some(1024),
            max_stderr_bytes: Some(4096),
        },
        None,
    )
    .expect("large stderr must drain without deadlocking");
    assert_eq!(out.status.code(), Some(7));
    assert!(out.stderr.len() <= 4096);
    assert!(
        String::from_utf8_lossy(&out.stderr).ends_with("TAIL_MARKER"),
        "bounded capture must retain tail diagnostics"
    );

    // 2. Cooperative cancellation stops a running child cleanly.
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        cancel_bg.store(true, Ordering::Release);
    });

    #[cfg(target_os = "windows")]
    let mut sleep_cmd = {
        let mut c = silent_command("powershell");
        c.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Start-Sleep -Seconds 10",
        ]);
        c
    };
    #[cfg(not(target_os = "windows"))]
    let mut sleep_cmd = {
        let mut c = silent_command("sleep");
        c.arg("10");
        c
    };

    let err = run_command_cancellable(
        &mut sleep_cmd,
        CommandRunOptions::with_timeout(Duration::from_secs(10)),
        Some(&cancel),
    )
    .expect_err("cancelled command must terminate early");
    assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
}

#[test]
fn drain_pipe_bounded_propagates_read_errors_instead_of_returning_empty_ok() {
    struct FailingReader {
        yielded_once: bool,
    }

    impl std::io::Read for FailingReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if !self.yielded_once {
                self.yielded_once = true;
                let msg = b"partial";
                buf[..msg.len()].copy_from_slice(msg);
                Ok(msg.len())
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "simulated pipe failure",
                ))
            }
        }
    }

    for cap in [None, Some(0), Some(16)] {
        let err = crate::process::drain_pipe_bounded(
            FailingReader {
                yielded_once: false,
            },
            cap,
        )
        .expect_err("pipe I/O errors must propagate");
        assert_eq!(err.kind(), std::io::ErrorKind::BrokenPipe);
    }
}

#[test]
fn run_command_cancellable_terminates_grandchild_holding_inherited_pipe() {
    use std::time::{Duration, Instant};

    // Spawn a direct child that exits immediately after launching a grandchild sleeping
    // with inherited stdout open. The runner must NOT report Ok with missing output and
    // must terminate the owned process tree within the bounded EOF window.
    #[cfg(target_os = "windows")]
    let mut inherited_cmd = {
        let mut c = silent_command("cmd");
        c.args(["/C", "start /B \"\" ping -n 16 127.0.0.1"]);
        c
    };
    #[cfg(not(target_os = "windows"))]
    let mut inherited_cmd = {
        let mut c = silent_command("sh");
        c.args(["-c", "(sleep 15) & exit 0"]);
        c
    };

    let start = Instant::now();
    let err = run_command_cancellable(
        &mut inherited_cmd,
        CommandRunOptions::with_timeout(Duration::from_millis(400)),
        None,
    )
    .expect_err("grandchild holding pipe open must fail closed with TimedOut");
    assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    assert!(
        start.elapsed() < Duration::from_secs(6),
        "grandchild process tree must be terminated promptly instead of hanging for 15s (took {:?})",
        start.elapsed()
    );
}
