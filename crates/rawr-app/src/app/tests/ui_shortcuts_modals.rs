use super::test_app;
use crate::app::RawrApp;
use crate::develop_panel::ActiveCanvasTool;
use crate::export_dialog::{ExportBatchState, ExportJobTarget, ExportScope};
use crate::library_view::{LibraryAction, WorkspaceMode};
use crate::quick_start::Action as QuickStartAction;
use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, vec2};
use rawr_catalog::load_sidecar;
use rawr_core::{EditRecipe, PickFlag};
use rawr_decode::generate_synthetic_bayer_raw;
use rawr_gpu::CompareMode;
use rawr_platform::AppPreferences;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn culling_shortcuts_ignore_focused_text_fields() {
    test_app("keyboard", |app, _| {
        let ctx = Context::default();
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(64, 64)));
        let input = |key| RawInput {
            events: vec![Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };
        ctx.run_ui(input(Key::Num4), |ui| {
            app.shortcuts(ui.ctx());
            ui.text_edit_singleline(&mut app.develop_state.new_snapshot_name)
                .request_focus();
        })
        .textures_delta
        .clear();
        assert_eq!(app.sidecar.curation.rating, 4);
        ctx.run_ui(input(Key::X), |ui| {
            assert!(ui.ctx().egui_wants_keyboard_input());
            app.shortcuts(ui.ctx());
            ui.text_edit_singleline(&mut app.develop_state.new_snapshot_name);
        })
        .textures_delta
        .clear();
        assert_eq!(app.sidecar.curation.flag, PickFlag::Unflagged);
    });
}

#[test]
fn studio_shortcuts_panels_lights_out_history_jump_and_auto_advance() {
    test_app("studio_poweruser", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("DSC_001.jpg");
        let p2 = folder.join("DSC_002.jpg");
        let p3 = folder.join("DSC_003.jpg");
        for p in [&p1, &p2, &p3] {
            std::fs::write(p, b"jpg").unwrap();
        }
        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Develop;
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));

        let send_key = |app: &mut RawrApp, key: Key, modifiers: Modifiers| {
            let press = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events: vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                }],
                ..Default::default()
            };
            ctx.run_ui(press, |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
            let release = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events: vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed: false,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..Default::default()
            };
            ctx.run_ui(release, |ui| app.shortcuts(ui.ctx()))
                .textures_delta
                .clear();
        };

        // F5-F8 individual panel toggles
        assert!(
            app.show_top_bar && app.show_filmstrip && app.show_left_panel && app.show_right_panel
        );
        send_key(app, Key::F5, Modifiers::NONE);
        assert!(!app.show_top_bar);
        send_key(app, Key::F5, Modifiers::NONE);
        assert!(app.show_top_bar);

        send_key(app, Key::F6, Modifiers::NONE);
        assert!(!app.show_filmstrip);
        send_key(app, Key::F6, Modifiers::NONE);
        assert!(app.show_filmstrip);

        send_key(app, Key::F7, Modifiers::NONE);
        assert!(!app.show_left_panel);
        // Tab restores both side panels if either is hidden
        send_key(app, Key::Tab, Modifiers::NONE);
        assert!(app.show_left_panel && app.show_right_panel);
        // Tab hides both side panels when both are visible
        send_key(app, Key::Tab, Modifiers::NONE);
        assert!(!app.show_left_panel && !app.show_right_panel);
        send_key(app, Key::Tab, Modifiers::NONE);
        assert!(app.show_left_panel && app.show_right_panel);

        send_key(app, Key::F8, Modifiers::NONE);
        assert!(!app.show_right_panel);
        send_key(app, Key::F8, Modifiers::NONE);
        assert!(app.show_right_panel);

        // Shift+Tab toggles ALL 4 panels
        send_key(app, Key::Tab, Modifiers::SHIFT);
        assert!(
            !app.show_top_bar
                && !app.show_filmstrip
                && !app.show_left_panel
                && !app.show_right_panel
        );
        send_key(app, Key::Tab, Modifiers::SHIFT);
        assert!(
            app.show_top_bar && app.show_filmstrip && app.show_left_panel && app.show_right_panel
        );

        // Lights Out (L) cycles 0 -> 1 -> 2 -> 0
        assert_eq!(app.lights_out, 0);
        send_key(app, Key::L, Modifiers::NONE);
        assert_eq!(app.lights_out, 1);
        send_key(app, Key::L, Modifiers::NONE);
        assert_eq!(app.lights_out, 2);
        send_key(app, Key::L, Modifiers::NONE);
        assert_eq!(app.lights_out, 0);

        // R toggles Crop tool
        send_key(app, Key::R, Modifiers::NONE);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::Crop);
        send_key(app, Key::R, Modifiers::NONE);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);

        // V toggles Black & White and records a labeled history step
        assert!(!app.recipe.bw.enabled);
        send_key(app, Key::V, Modifiers::NONE);
        assert!(app.recipe.bw.enabled);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Black & White")
        );

        // Y toggles Split compare; \ toggles Before/After
        send_key(app, Key::Y, Modifiers::NONE);
        assert_eq!(app.canvas.compare, CompareMode::Split);
        send_key(app, Key::Y, Modifiers::NONE);
        assert_eq!(app.canvas.compare, CompareMode::After);
        send_key(app, Key::Backslash, Modifiers::NONE);
        assert_eq!(app.canvas.compare, CompareMode::Before);
        send_key(app, Key::Backslash, Modifiers::NONE);
        assert_eq!(app.canvas.compare, CompareMode::After);

        // Shift+U triggers Auto Tone with history label "Auto Tone"
        send_key(app, Key::U, Modifiers::SHIFT);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Auto Tone")
        );
        assert!(app.recipe.contrast >= 10.0 && app.recipe.shadows >= 15.0);
        assert_eq!(app.history.entries().len(), app.history_labels.len());

        // Clickable History jump back to index 0 (Initial Open) & forward to Auto Tone
        let auto_idx = app.history.cursor();
        assert!(auto_idx >= 2);
        app.jump_to_history(0);
        assert_eq!(app.history.cursor(), 0);
        assert!(!app.recipe.bw.enabled);
        assert!((app.recipe.exposure).abs() < 1e-4);
        app.jump_to_history(auto_idx);
        assert_eq!(app.history.cursor(), auto_idx);
        assert!(app.recipe.bw.enabled);

        // ? / Ctrl+/ toggles Shortcuts Overlay and Esc closes it
        assert!(!app.shortcuts_overlay.open);
        send_key(app, Key::Slash, Modifiers::SHIFT);
        assert!(app.shortcuts_overlay.open);
        send_key(app, Key::Escape, Modifiers::NONE);
        assert!(!app.shortcuts_overlay.open);
        send_key(app, Key::Slash, Modifiers::COMMAND);
        assert!(app.shortcuts_overlay.open);
        send_key(app, Key::Slash, Modifiers::COMMAND);
        assert!(!app.shortcuts_overlay.open);

        // Auto-Advance culling: Shift+5 rates p1 5 stars and advances to p2
        assert_eq!(app.selected.as_ref(), Some(&p1));
        send_key(app, Key::Num5, Modifiers::SHIFT);
        assert_eq!(load_sidecar(&p1).curation.rating, 5);
        assert_eq!(app.selected.as_ref(), Some(&p2));

        // Enabling auto_advance makes plain P pick p2 and advance to p3
        app.auto_advance = true;
        send_key(app, Key::P, Modifiers::NONE);
        assert_eq!(load_sidecar(&p2).curation.flag, PickFlag::Picked);
        assert_eq!(app.selected.as_ref(), Some(&p3));
    });
}

#[test]
fn quick_start_only_appears_on_an_empty_first_launch() {
    test_app("quick_start_launch", |app, folder| {
        let ctx = Context::default();
        let config = folder.with_file_name("config");
        app.config_dir = Some(config.clone());
        app.start_session(AppPreferences::load(&config), &ctx, None);
        assert!(app.quick_start.open);
        assert_eq!(app.mode, WorkspaceMode::Library);
        app.close_top_modal();
        app.save_preferences();

        app.start_session(AppPreferences::load(&config), &ctx, None);
        assert!(!app.quick_start.open);

        let fresh_config = folder.with_file_name("fresh");
        app.config_dir = Some(fresh_config.clone());
        app.start_session(
            AppPreferences::load(&fresh_config),
            &ctx,
            Some(folder.into()),
        );
        assert!(!app.quick_start.open);
        assert_eq!(app.catalog.active_folder(), Some(folder));
    });
}

#[test]
fn quick_start_opens_the_requested_workspace_or_dialog() {
    test_app("quick_start_actions", |app, _| {
        let ctx = Context::default();
        let launch = |app: &mut RawrApp, action| {
            app.library_action(
                LibraryAction {
                    open_quick_start: true,
                    ..Default::default()
                },
                &ctx,
            );
            assert!(app.quick_start.open);
            app.quick_start_action(action, &ctx);
            assert!(!app.quick_start.open);
        };
        launch(app, QuickStartAction::Import);
        assert!(app.import_dialog.open);
        app.close_top_modal();
        launch(app, QuickStartAction::Shortcuts);
        assert!(app.shortcuts_overlay.open);
        app.close_top_modal();
        launch(app, QuickStartAction::Workspace(WorkspaceMode::Library));
        assert_eq!(app.mode, WorkspaceMode::Library);
        launch(app, QuickStartAction::Sample);
        assert_eq!(app.mode, WorkspaceMode::Develop);
        let start = Instant::now();
        while app.pending.is_some() && start.elapsed() < Duration::from_secs(10) {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.decoded.is_some() && app.selected.is_none());
        launch(app, QuickStartAction::Workspace(WorkspaceMode::Compose));
        assert_eq!(app.mode, WorkspaceMode::Compose);
        launch(app, QuickStartAction::Export);
        assert!(app.export.open);
        assert_eq!(app.export.scope, ExportScope::Current);
    });
}

#[test]
fn quick_start_blocks_background_actions_and_handles_escape_and_drop() {
    use crate::macos_menu::MacMenuCommand;

    #[derive(Debug)]
    struct DroppedFolder(PathBuf);
    impl egui::DroppedFile for DroppedFolder {
        fn path(&self) -> &Path {
            &self.0
        }

        fn bytes(&self) -> Result<Vec<u8>, String> {
            unreachable!("folder drops only need a path")
        }
    }

    test_app("quick_start_modal", |app, folder| {
        let ctx = Context::default();
        let key_input = |key| RawInput {
            events: vec![Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };
        app.shortcuts_overlay.open = true;
        app.handle_mac_menu_command(MacMenuCommand::ShowQuickStart, &ctx);
        assert!(!app.quick_start.open);
        app.close_top_modal();
        app.handle_mac_menu_command(MacMenuCommand::ShowQuickStart, &ctx);
        assert!(app.quick_start.open && app.any_modal_open());
        app.handle_mac_menu_command(MacMenuCommand::ToggleShortcuts, &ctx);
        assert!(!app.shortcuts_overlay.open);
        ctx.run_ui(key_input(Key::F5), |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        assert!(app.show_top_bar);
        ctx.run_ui(key_input(Key::Escape), |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        assert!(!app.any_modal_open());

        app.quick_start.show_guide();
        let dropped = RawInput {
            dropped_files: vec![Arc::new(DroppedFolder(folder.into()))],
            ..Default::default()
        };
        ctx.run_ui(dropped, |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        assert!(!app.quick_start.open);
        assert_eq!(app.catalog.active_folder(), Some(folder));
    });
}

#[test]
fn no_missing_unicode_glyphs_in_app_sources() {
    const FORBIDDEN: [char; 5] = [
        '\u{25B8}', // black right-pointing small triangle
        '\u{25C2}', // black left-pointing small triangle
        '\u{25B4}', // black up-pointing small triangle
        '\u{25BE}', // black down-pointing small triangle
        '\u{2713}', // check mark
    ];
    fn scan_rs_files(dir: &Path, count: &mut usize) {
        let entries = std::fs::read_dir(dir).expect("read app src dir");
        for entry in entries {
            let path = entry.expect("read dir entry").path();
            if path.is_dir() {
                scan_rs_files(&path, count);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                *count += 1;
                let content = std::fs::read_to_string(&path).expect("read app source file");
                for (line_idx, line) in content.lines().enumerate() {
                    for ch in FORBIDDEN {
                        assert!(
                            !line.contains(ch),
                            "forbidden missing-font glyph U+{:04X} found in {}:{}: {line}",
                            ch as u32,
                            path.display(),
                            line_idx + 1
                        );
                    }
                }
            }
        }
    }

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked_files = 0usize;
    scan_rs_files(&src_dir, &mut checked_files);
    assert!(
        checked_files >= 18,
        "expected dynamic scan of all rawr-app/src/*.rs files, checked {checked_files}"
    );
}

#[test]
fn no_utf8_mojibake_in_workspace_sources() {
    // Guard against Windows-1252/ANSI double-encoding of UTF-8 source files (for example
    // from PowerShell 5.1 Get-Content/Set-Content without explicit UTF-8 encoding).
    const MOJIBAKE_PATTERNS: [&str; 4] = [
        "\u{00C2}\u{00B7}",         // double-encoded middle dot
        "\u{00E2}\u{20AC}\u{2014}", // double-encoded em dash
        "\u{00E2}\u{20AC}\u{2013}", // double-encoded en dash
        "\u{00E2}\u{20AC}\u{00A2}", // double-encoded bullet
    ];

    fn scan_dir(dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                scan_dir(&path);
            } else if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("rs" | "wgsl")
            ) {
                let content = std::fs::read_to_string(&path).expect("read UTF-8 source file");
                for (line_idx, line) in content.lines().enumerate() {
                    for pat in MOJIBAKE_PATTERNS {
                        assert!(
                            !line.contains(pat),
                            "UTF-8 mojibake sequence found in {}:{}",
                            path.display(),
                            line_idx + 1
                        );
                    }
                    if let Some(c1) = line
                        .chars()
                        .find(|&c| ('\u{0080}'..='\u{009F}').contains(&c))
                    {
                        panic!(
                            "Unexpected C1 control char U+{:04X} (likely UTF-8 mojibake) in {}:{}",
                            c1 as u32,
                            path.display(),
                            line_idx + 1
                        );
                    }
                }
            }
        }
    }

    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    scan_dir(&workspace_root.join("crates"));
    scan_dir(&workspace_root.join("shaders"));
}

#[test]
fn no_oversized_production_rust_files_in_workspace() {
    // Enforces docs/GOLDEN_STANDARDS.md Section 11 across every crate in the workspace:
    // - Production Rust files (excluding dedicated test files and inline #[cfg(test)] blocks):
    //   hard cap <= 1,000 lines.
    // - Inline `#[cfg(test)] mod ... {` blocks inside production files: <= 300 lines.
    const MAX_PROD_LINES: usize = 1_000;
    const MAX_INLINE_TEST_LINES: usize = 300;

    fn is_dedicated_test_file(path: &Path, src_root: &Path) -> bool {
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if matches!(file_name, "tests.rs" | "unit_tests.rs") || file_name.ends_with("_tests.rs") {
            return true;
        }
        path.strip_prefix(src_root)
            .ok()
            .is_some_and(|rel| rel.components().any(|c| c.as_os_str() == "tests"))
    }

    fn split_prod_and_inline_test_lines(content: &str) -> (usize, usize) {
        let bytes = content.as_bytes();
        let len = bytes.len();
        let mut line_starts = vec![0usize];
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'\n' {
                line_starts.push(i + 1);
            }
        }
        let line_of = |offset: usize| -> usize {
            match line_starts.binary_search(&offset) {
                Ok(idx) => idx,
                Err(idx) => idx.saturating_sub(1),
            }
        };

        // Tokenize brace positions while skipping Rust comments, char/byte literals,
        // normal/byte/C strings, and raw strings (including multi-line raw strings).
        let mut brace_tokens: Vec<(usize, u8)> = Vec::new();
        let mut i = 0usize;
        while i < len {
            let b = bytes[i];
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                i += 2;
                let mut depth = 1usize;
                while i + 1 < len && depth > 0 {
                    if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                if depth > 0 {
                    break;
                }
                continue;
            }
            // Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
            let raw_prefix = if b == b'r' {
                Some(i + 1)
            } else if (b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'r' {
                Some(i + 2)
            } else {
                None
            };
            if let Some(mut j) = raw_prefix {
                let prev_is_ident =
                    i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                if !prev_is_ident {
                    let mut hashes = 0usize;
                    while j < len && bytes[j] == b'#' {
                        hashes += 1;
                        j += 1;
                    }
                    if j < len && bytes[j] == b'"' {
                        j += 1;
                        while j < len {
                            if bytes[j] == b'"' {
                                let mut k = j + 1;
                                let mut matched = 0usize;
                                while matched < hashes && k < len && bytes[k] == b'#' {
                                    matched += 1;
                                    k += 1;
                                }
                                if matched == hashes {
                                    j = k;
                                    break;
                                }
                            }
                            j += 1;
                        }
                        i = j;
                        continue;
                    }
                }
            }
            // Normal / byte / C string literals: "...", b"...", c"..."
            if b == b'"' {
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            // Char / byte literals ('a', '\'', '{', '\u{7b}', b'}') vs lifetimes ('a)
            if b == b'\'' {
                let next = i + 1;
                if next < len && bytes[next] == b'\\' {
                    let mut j = next + 1;
                    while j < len && bytes[j] != b'\'' && bytes[j] != b'\n' {
                        if bytes[j] == b'\\' {
                            j += 2;
                        } else {
                            j += 1;
                        }
                    }
                    if j < len && bytes[j] == b'\'' {
                        i = j + 1;
                        continue;
                    }
                } else if let Some(ch) = content[next..].chars().next() {
                    let after_ch = next + ch.len_utf8();
                    if ch != '\n' && ch != '\'' && after_ch < len && bytes[after_ch] == b'\'' {
                        i = after_ch + 1;
                        continue;
                    }
                }
                i += 1;
                continue;
            }
            if b == b'{' || b == b'}' {
                brace_tokens.push((i, b));
            }
            i += 1;
        }

        let lines: Vec<&str> = content.lines().collect();
        let total = lines.len();
        let mut prod_lines = 0usize;
        let mut inline_test_lines = 0usize;
        let mut idx = 0usize;

        while idx < total {
            let trimmed = lines[idx].trim_start();
            if trimmed.starts_with("#[cfg(test)]") {
                let lookahead_end = (idx + 6).min(total);
                let mut open_offset = None;
                for (offset, line) in lines[idx..lookahead_end].iter().enumerate() {
                    let code = line.split("//").next().unwrap_or("");
                    if let Some((_, after_mod)) = code.split_once("mod ") {
                        if let Some(delim_pos) = after_mod.find(['{', ';']) {
                            if after_mod.as_bytes()[delim_pos] == b'{' {
                                let line_byte = line_starts[idx + offset];
                                let mod_rel = code.find("mod ").unwrap_or(0) + 4 + delim_pos;
                                open_offset = Some(line_byte + mod_rel);
                            }
                            break;
                        }
                    } else if code.contains('{') && offset > 0 {
                        let combined = lines[idx..=idx + offset].join(" ");
                        if combined.contains("mod ") && !combined.contains(';') {
                            let line_byte = line_starts[idx + offset];
                            let brace_rel = code.find('{').unwrap_or(0);
                            open_offset = Some(line_byte + brace_rel);
                        }
                        break;
                    }
                }
                if let Some(open_byte) = open_offset
                    && let Ok(start_tok) = brace_tokens.binary_search_by_key(&open_byte, |t| t.0)
                {
                    let mut depth = 0i32;
                    let mut end_line = total.saturating_sub(1);
                    for &(tok_byte, tok_ch) in &brace_tokens[start_tok..] {
                        if tok_ch == b'{' {
                            depth += 1;
                        } else {
                            depth -= 1;
                        }
                        if depth == 0 {
                            end_line = line_of(tok_byte);
                            break;
                        }
                    }
                    let next_idx = (end_line + 1).min(total);
                    inline_test_lines += next_idx - idx;
                    idx = next_idx;
                    continue;
                }
            }
            prod_lines += 1;
            idx += 1;
        }
        (prod_lines, inline_test_lines)
    }

    fn check_prod_file(path: &Path, checked: &mut usize, violations: &mut Vec<String>) {
        *checked += 1;
        let content = std::fs::read_to_string(path).expect("read production Rust source");
        let (prod_lines, inline_test_lines) = split_prod_and_inline_test_lines(&content);
        if prod_lines > MAX_PROD_LINES {
            violations.push(format!(
                "{}: {prod_lines} production lines (cap: {MAX_PROD_LINES})",
                path.display()
            ));
        }
        if inline_test_lines > MAX_INLINE_TEST_LINES {
            violations.push(format!(
                "{}: {inline_test_lines} inline test lines (cap: {MAX_INLINE_TEST_LINES}; extract to sibling tests.rs)",
                path.display()
            ));
        }
    }

    fn scan_src_dir(
        dir: &Path,
        src_root: &Path,
        checked: &mut usize,
        violations: &mut Vec<String>,
    ) {
        let entries = std::fs::read_dir(dir).expect("read crate src dir");
        for entry in entries {
            let path = entry.expect("read dir entry").path();
            if path.is_dir() {
                scan_src_dir(&path, src_root, checked, violations);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && !is_dedicated_test_file(&path, src_root)
            {
                check_prod_file(&path, checked, violations);
            }
        }
    }

    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let crates_dir = workspace_root.join("crates");
    let mut checked = 0usize;
    let mut violations = Vec::new();
    for entry in std::fs::read_dir(&crates_dir).expect("read crates dir") {
        let crate_dir = entry.expect("read crate entry").path();
        let src_root = crate_dir.join("src");
        if src_root.is_dir() {
            scan_src_dir(&src_root, &src_root, &mut checked, &mut violations);
        }
        let build_rs = crate_dir.join("build.rs");
        if build_rs.is_file() {
            check_prod_file(&build_rs, &mut checked, &mut violations);
        }
    }

    let i18n_src = std::fs::read_to_string(workspace_root.join("crates/rawr-app/src/i18n.rs"))
        .expect("read i18n.rs");
    let (_, i18n_inline_test_lines) = split_prod_and_inline_test_lines(&i18n_src);
    assert!(
        i18n_inline_test_lines >= 150,
        "Rust lexer must not close inline test modules early on brace literals in i18n.rs (got {i18n_inline_test_lines})"
    );

    assert!(
        checked >= 100,
        "expected workspace scan to check >= 100 production Rust files, checked {checked}"
    );
    assert!(
        violations.is_empty(),
        "Golden Standards file size budget violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn mac_menu_commands_update_app_and_menu_state() {
    use crate::macos_menu::MacMenuCommand;

    test_app("mac_menu_dispatch", |app, _folder| {
        let ctx = Context::default();

        let initial = app.mac_menu_state();
        assert!(!initial.show_clipping);
        assert!(!initial.focus_peaking);
        assert!(!initial.visualize_spots);
        assert!(!initial.gamut_warning);
        assert!(!initial.simulate_paper_ink);
        assert_eq!(initial.soft_proof_idx, 0);
        assert_eq!(initial.display_icc_idx, 0);

        app.handle_mac_menu_command(MacMenuCommand::ToggleClipping, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleFocusPeaking, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleVisualizeSpots, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::TogglePhotoInfo, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleFilmstrip, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleSecondaryDisplay, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::SoftProofDisplayP3, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleGamutWarning, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleSimulatePaperInk, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::ToggleShortcuts, &ctx);

        let updated = app.mac_menu_state();
        assert!(updated.show_clipping);
        assert!(updated.focus_peaking);
        assert!(updated.visualize_spots);
        assert_eq!(updated.photo_info_hud, !initial.photo_info_hud);
        assert_eq!(updated.show_filmstrip, !initial.show_filmstrip);
        assert!(updated.secondary_window_open);
        assert_eq!(updated.soft_proof_idx, 2);
        assert!(updated.gamut_warning);
        assert!(updated.simulate_paper_ink);
        assert!(app.shortcuts_overlay.open);

        app.handle_mac_menu_command(MacMenuCommand::SoftProofOff, &ctx);
        app.handle_mac_menu_command(MacMenuCommand::DisplayIccStandard, &ctx);
        let cleared = app.mac_menu_state();
        assert_eq!(cleared.soft_proof_idx, 0);
        assert_eq!(cleared.display_icc_idx, 0);
    });
}

#[test]
fn modals_include_web_gallery_and_escape_hides_running_export() {
    test_app("modals_web_gallery_and_export", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("MODAL_A.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
            .save(&p1)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1), &ctx);

        // Web Gallery modal must be reported by any_modal_open and closed by close_top_modal.
        app.open_web_gallery_dialog();
        assert!(app.web_gallery_dialog.open);
        assert!(app.any_modal_open());
        app.close_top_modal();
        assert!(!app.web_gallery_dialog.open);
        assert!(!app.any_modal_open());

        // Export modal must hide on Escape / close_top_modal even while an export is running.
        let export_out = folder.join("export_out");
        std::fs::create_dir_all(&export_out).unwrap();
        app.export.settings.output_dir = export_out.clone();
        app.export.open = true;
        let sample_img = Arc::new(generate_synthetic_bayer_raw(64, 48));
        let jobs: Vec<ExportJobTarget> = (0..4)
            .map(|i| ExportJobTarget {
                source_name: format!("MODAL_{i}.png"),
                path: None,
                in_memory: Some(Arc::clone(&sample_img)),
                ai_cache_paths: Vec::new(),
                planned_output_path: None,
                preflight_error: None,
                recipe: EditRecipe::default(),
                metadata: None,
            })
            .collect();
        app.export
            .start_export_batch(jobs, Arc::clone(&app.lens_db), ctx.clone());
        assert!(app.any_modal_open());
        app.close_top_modal();
        assert!(
            !app.export.open,
            "Escape/close_top_modal must hide export window even while export runs in background"
        );
        // Wait for background export worker to finish before tempdir cleanup
        // (allow extra headroom for software adapters like Windows WARP in CI).
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.export.is_running() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !app.export.is_running(),
            "background export worker did not reach terminal state within timeout"
        );
        let statuses = app.export.batch_statuses();
        assert_eq!(statuses.len(), 1);
        assert_eq!(
            statuses[0].state,
            ExportBatchState::Completed,
            "export batch must succeed cleanly (errors: {:?})",
            statuses[0].errors
        );
        assert_eq!(statuses[0].succeeded, 4);
        assert!(statuses[0].errors.is_empty());
        let ext = app.export.settings.format.extension();
        for i in 0..4 {
            let out_file = export_out.join(format!("MODAL_{i}.{ext}"));
            let meta = std::fs::metadata(&out_file)
                .unwrap_or_else(|e| panic!("expected exported output {}: {e}", out_file.display()));
            assert!(
                meta.len() > 0,
                "exported output {} must be non-empty",
                out_file.display()
            );
        }
    });
}

#[test]
fn close_top_modal_blocks_closing_active_web_gallery_export() {
    test_app("close_top_modal_web_gallery_exporting", |app, _folder| {
        app.open_web_gallery_dialog();
        app.web_gallery_dialog.exporting = true;
        assert!(app.web_gallery_dialog.open);

        app.close_top_modal();
        assert!(
            app.web_gallery_dialog.open,
            "Escape/close_top_modal must not close Web Gallery dialog while export is active"
        );

        app.web_gallery_dialog.exporting = false;
        app.close_top_modal();
        assert!(
            !app.web_gallery_dialog.open,
            "Escape/close_top_modal must close Web Gallery dialog once export finishes"
        );
    });
}

#[cfg(not(target_os = "macos"))]
#[test]
fn file_settings_submenu_exposes_language_and_lightroom_preferences() {
    test_app("file_settings_submenu", |app, _folder| {
        let ctx = Context::default();
        crate::theme::apply_darkroom_theme(&ctx);
        let run_menu = |app: &mut RawrApp, click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(420.0, 600.0))),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    });
                }
            }
            let mut output = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    app.settings_menu(ui, &ctx);
                });
            });
            output.textures_delta.clear();
            output.shapes
        };

        let shapes = run_menu(app, None);
        let text_center = |needle: &str| {
            shapes
                .iter()
                .find_map(|s| match &s.shape {
                    egui::Shape::Text(t) if t.galley.text().contains(needle) => {
                        Some(t.pos + t.galley.size() * 0.5)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("expected Settings item containing {needle:?}"))
        };

        let _ = text_center("Language (System default)");
        let auto_adv_pos = text_center("Auto-Advance");
        let solo_pos = text_center("Solo Mode");
        let _ = text_center("Include Subfolders");
        let _ = text_center("Crop Guide:");
        let _ = text_center("Fast Viewport Proxy");
        let _ = text_center("GPU Backend:");
        let _ = text_center("Display Bit Depth:");
        let _ = text_center("AI Processing");
        let _ = text_center("Load Lens Profile Folder...");
        let _ = text_center("Reset Preferences");

        assert!(!app.auto_advance);
        run_menu(app, Some(auto_adv_pos));
        assert!(app.auto_advance);

        assert!(!app.develop_state.solo_mode);
        run_menu(app, Some(solo_pos));
        assert!(app.develop_state.solo_mode);
    });
}
