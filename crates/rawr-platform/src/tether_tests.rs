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
    let canon_iso = concat!(
        "Label: ISO Speed\n",
        "Readonly: 0\n",
        "Type: RADIO\n",
        "Current: 400\n",
        "Choice: 0 Auto\n",
        "Choice: 1 100\n",
        "Choice: 2 200\n",
        "Choice: 3 400\n",
        "Choice: 4 800\n\n",
        "Choice: 5   \n",
        "Choice:\n",
        "END\n",
    );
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

    let aperture = concat!(
        "Label: F-Number\n",
        "Readonly: 0\n",
        "Type: RADIO\n",
        "Current: f/2.8\n",
        "Choice: 0 f/1.4\n",
        "Choice: 1 f/2.8\n",
        "Choice: 2 f/5.6\n",
        "Choice: 3  f/8  \n",
        "END\n",
    );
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
        extract_jpeg_from_preview_bytes(&prefixed).expect("prefixed JPEG should strip text prefix"),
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
