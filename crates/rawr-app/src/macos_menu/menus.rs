use super::MacMenuCommand;
use super::appkit::{
    MENU_TAG_PROOF, MENU_TAG_VIEW, MOD_COMMAND, MOD_OPTION, MOD_SHIFT, add_command_item,
    add_separator, add_system_item, attach_submenu, clear_last_synced_state, disable_autoenables,
    egui_ctx_slot, get_or_register_target_class, new_menu, set_menu_target,
};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::AnyObject;
use objc2::{MainThreadMarker, msg_send, sel};
use objc2_app_kit::NSApplication;

#[allow(unsafe_code)]
pub(super) fn install_menu_bar(ctx: egui::Context) {
    if let Ok(mut guard) = egui_ctx_slot().lock() {
        *guard = Some(ctx);
    }

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let Some(target_cls) = get_or_register_target_class() else {
        return;
    };

    // SAFETY: Instantiates our registered `RawrMacMenuTarget` subclass of `NSObject`.
    let target: Option<Retained<AnyObject>> = unsafe {
        let alloc: Allocated<AnyObject> = msg_send![target_cls, alloc];
        msg_send![alloc, init]
    };
    let Some(target) = target else {
        return;
    };

    let Some(main_menu) = new_menu("MainMenu") else {
        return;
    };

    // 1. App menu (`rawr`)
    if let Some(app_menu) = new_menu("RAWr") {
        add_command_item(
            &app_menu,
            &target,
            "Keyboard Shortcuts...",
            MacMenuCommand::ToggleShortcuts,
            "",
            None,
        );
        add_separator(&app_menu);
        add_system_item(&app_menu, "Hide RAWr", sel!(hide:), "h", Some(MOD_COMMAND));
        add_system_item(
            &app_menu,
            "Hide Others",
            sel!(hideOtherApplications:),
            "h",
            Some(MOD_COMMAND | MOD_OPTION),
        );
        add_system_item(
            &app_menu,
            "Show All",
            sel!(unhideAllApplications:),
            "",
            None,
        );
        add_separator(&app_menu);
        add_system_item(
            &app_menu,
            "Quit RAWr",
            sel!(terminate:),
            "q",
            Some(MOD_COMMAND),
        );
        attach_submenu(&main_menu, "RAWr", &app_menu, None);
    }

    // 2. File menu
    build_file_menu(&main_menu, &target);

    // 3. Edit menu
    build_edit_menu(&main_menu, &target);

    // 4. View menu
    build_view_menu(&main_menu, &target);

    // 5. Proof menu
    build_proof_menu(&main_menu, &target);

    // 6. Window menu
    let windows_menu = new_menu("Window");
    if let Some(win_menu) = windows_menu.as_deref() {
        add_system_item(
            win_menu,
            "Minimize",
            sel!(performMiniaturize:),
            "m",
            Some(MOD_COMMAND),
        );
        add_system_item(win_menu, "Zoom", sel!(performZoom:), "", None);
        add_separator(win_menu);
        add_system_item(
            win_menu,
            "Bring All to Front",
            sel!(arrangeInFront:),
            "",
            None,
        );
        attach_submenu(&main_menu, "Window", win_menu, None);
    }

    // 7. Help menu
    let help_menu = build_help_menu(&main_menu, &target);

    let app = NSApplication::sharedApplication(mtm);
    // SAFETY: `app` is the shared `NSApplication` on the main thread and each menu is a valid `NSMenu`.
    unsafe {
        let _: () = msg_send![&*app, setMainMenu: &*main_menu];
        if let Some(win_menu) = windows_menu.as_deref() {
            let _: () = msg_send![&*app, setWindowsMenu: win_menu];
        }
        if let Some(h_menu) = help_menu.as_deref() {
            let _: () = msg_send![&*app, setHelpMenu: h_menu];
        }
    }

    // Retain the target on the main thread after installing the new menu bar.
    set_menu_target(target);

    // Reset cached state so the next `sync_menu_state` populates checkmarks cleanly.
    clear_last_synced_state();
}

fn build_file_menu(main_menu: &AnyObject, target: &AnyObject) {
    let Some(file_menu) = new_menu("File") else {
        return;
    };
    disable_autoenables(&file_menu);
    add_command_item(
        &file_menu,
        target,
        "Import...",
        MacMenuCommand::Import,
        "i",
        Some(MOD_COMMAND | MOD_SHIFT),
    );
    add_command_item(
        &file_menu,
        target,
        "Open Folder...",
        MacMenuCommand::OpenFolder,
        "o",
        Some(MOD_COMMAND | MOD_SHIFT),
    );
    add_command_item(
        &file_menu,
        target,
        "Open RAW...",
        MacMenuCommand::OpenRaw,
        "o",
        Some(MOD_COMMAND),
    );
    add_command_item(
        &file_menu,
        target,
        "Generate Test RAW",
        MacMenuCommand::TestRaw,
        "",
        None,
    );
    add_separator(&file_menu);
    add_command_item(
        &file_menu,
        target,
        "Export...",
        MacMenuCommand::Export,
        "e",
        Some(MOD_COMMAND),
    );
    add_command_item(
        &file_menu,
        target,
        "Export Web Gallery...",
        MacMenuCommand::ExportWebGallery,
        "",
        None,
    );
    add_command_item(
        &file_menu,
        target,
        "Export Multi-Layer PSD...",
        MacMenuCommand::ExportMultilayerPsd,
        "",
        None,
    );
    add_separator(&file_menu);
    add_command_item(
        &file_menu,
        target,
        "HDR Merge...",
        MacMenuCommand::HdrMerge,
        "",
        None,
    );
    add_command_item(
        &file_menu,
        target,
        "Panorama Stitch...",
        MacMenuCommand::PanoramaStitch,
        "",
        None,
    );
    add_command_item(
        &file_menu,
        target,
        "Focus Stack Selected...",
        MacMenuCommand::FocusStackSelected,
        "",
        None,
    );
    add_command_item(
        &file_menu,
        target,
        "Tethered Capture...",
        MacMenuCommand::TetheredCapture,
        "",
        None,
    );
    attach_submenu(main_menu, "File", &file_menu, None);
}

fn build_edit_menu(main_menu: &AnyObject, target: &AnyObject) {
    let Some(edit_menu) = new_menu("Edit") else {
        return;
    };
    disable_autoenables(&edit_menu);
    add_command_item(
        &edit_menu,
        target,
        "Undo",
        MacMenuCommand::Undo,
        "z",
        Some(MOD_COMMAND),
    );
    add_command_item(
        &edit_menu,
        target,
        "Redo",
        MacMenuCommand::Redo,
        "z",
        Some(MOD_COMMAND | MOD_SHIFT),
    );
    add_separator(&edit_menu);
    add_command_item(
        &edit_menu,
        target,
        "Copy Develop Settings...",
        MacMenuCommand::CopySettings,
        "c",
        Some(MOD_COMMAND | MOD_SHIFT),
    );
    add_command_item(
        &edit_menu,
        target,
        "Paste Develop Settings",
        MacMenuCommand::PasteSettings,
        "v",
        Some(MOD_COMMAND | MOD_SHIFT),
    );
    attach_submenu(main_menu, "Edit", &edit_menu, None);
}

fn build_view_menu(main_menu: &AnyObject, target: &AnyObject) {
    let Some(view_menu) = new_menu("View") else {
        return;
    };
    disable_autoenables(&view_menu);
    add_command_item(
        &view_menu,
        target,
        "Clipping Warning (J)",
        MacMenuCommand::ToggleClipping,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Focus Peaking (Shift+P)",
        MacMenuCommand::ToggleFocusPeaking,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Visualize Spots (A)",
        MacMenuCommand::ToggleVisualizeSpots,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Selected Mask Overlay (O)",
        MacMenuCommand::ToggleSelectedMask,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Photo Info HUD (I)",
        MacMenuCommand::TogglePhotoInfo,
        "",
        None,
    );
    add_separator(&view_menu);
    add_command_item(
        &view_menu,
        target,
        "Fit / 100% (Space)",
        MacMenuCommand::ToggleFitZoom,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Before / After (\\)",
        MacMenuCommand::CycleBeforeAfter,
        "",
        None,
    );
    add_separator(&view_menu);
    add_command_item(
        &view_menu,
        target,
        "Top Bar (F5)",
        MacMenuCommand::ToggleTopBar,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Filmstrip (F6)",
        MacMenuCommand::ToggleFilmstrip,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Left Panel (F7)",
        MacMenuCommand::ToggleLeftPanel,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Right Panel (F8)",
        MacMenuCommand::ToggleRightPanel,
        "",
        None,
    );
    add_separator(&view_menu);
    add_command_item(
        &view_menu,
        target,
        "Secondary Display (F11)",
        MacMenuCommand::ToggleSecondaryDisplay,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "10-bit XDR / HDR Window",
        MacMenuCommand::ToggleEdrWindow,
        "",
        None,
    );
    add_separator(&view_menu);
    add_command_item(
        &view_menu,
        target,
        "Fast Viewport Proxy (Auto 1:1 Full-Res)",
        MacMenuCommand::ToggleViewportProxyMode,
        "",
        None,
    );
    add_command_item(
        &view_menu,
        target,
        "Compose Pixel & Layer Studio",
        MacMenuCommand::WorkspaceCompose,
        "",
        None,
    );
    attach_submenu(main_menu, "View", &view_menu, Some(MENU_TAG_VIEW));
}

fn build_proof_menu(main_menu: &AnyObject, target: &AnyObject) {
    let Some(proof_menu) = new_menu("Proof") else {
        return;
    };
    disable_autoenables(&proof_menu);
    add_command_item(
        &proof_menu,
        target,
        "Soft Proof: Off",
        MacMenuCommand::SoftProofOff,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Soft Proof: sRGB",
        MacMenuCommand::SoftProofSrgb,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Soft Proof: Display P3",
        MacMenuCommand::SoftProofDisplayP3,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Soft Proof: Adobe RGB",
        MacMenuCommand::SoftProofAdobeRgb,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Soft Proof: Rec.2020",
        MacMenuCommand::SoftProofRec2020,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Soft Proof: ProPhoto RGB",
        MacMenuCommand::SoftProofProPhoto,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Custom Printer .icc...",
        MacMenuCommand::SoftProofCustomIcc,
        "",
        None,
    );
    add_separator(&proof_menu);
    add_command_item(
        &proof_menu,
        target,
        "Gamut Warning (Shift+S)",
        MacMenuCommand::ToggleGamutWarning,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Simulate Paper & Ink",
        MacMenuCommand::ToggleSimulatePaperInk,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Create Proof Copy",
        MacMenuCommand::CreateProofCopy,
        "",
        None,
    );
    add_separator(&proof_menu);
    add_command_item(
        &proof_menu,
        target,
        "Monitor ICC: Auto System Profile",
        MacMenuCommand::DisplayIccAuto,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Monitor ICC: Load Custom .icc...",
        MacMenuCommand::DisplayIccCustom,
        "",
        None,
    );
    add_command_item(
        &proof_menu,
        target,
        "Monitor ICC: Standard sRGB (Off)",
        MacMenuCommand::DisplayIccStandard,
        "",
        None,
    );
    attach_submenu(main_menu, "Proof", &proof_menu, Some(MENU_TAG_PROOF));
}

fn build_help_menu(main_menu: &AnyObject, target: &AnyObject) -> Option<Retained<AnyObject>> {
    let help_menu = new_menu("Help");
    if let Some(h_menu) = help_menu.as_deref() {
        disable_autoenables(h_menu);
        add_command_item(
            h_menu,
            target,
            "Check for Updates…",
            MacMenuCommand::CheckUpdates,
            "",
            None,
        );
        add_command_item(
            h_menu,
            target,
            "Quick Start",
            MacMenuCommand::ShowQuickStart,
            "",
            None,
        );
        add_command_item(
            h_menu,
            target,
            "Keyboard Shortcuts",
            MacMenuCommand::ToggleShortcuts,
            "/",
            Some(MOD_COMMAND),
        );
        attach_submenu(main_menu, "Help", h_menu, None);
    }
    help_menu
}
