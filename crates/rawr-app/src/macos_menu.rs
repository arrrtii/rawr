//! Native macOS global menu bar (`NSApplication.mainMenu`) bridge for `rawr`.
//!
//! On macOS, builds a standard AppKit menu bar (`rawr`, `File`, `Edit`, `View`,
//! `Proof`, `Window`, `Help`) using `objc2 0.6` dynamic Objective-C messaging,
//! routes menu clicks into a thread-safe command queue that wakes `egui`, and
//! keeps checkmark states synchronized with [`MacMenuState`].
//!
//! On non-macOS platforms, provides zero-warning no-op stubs so `rawr-app`
//! compiles cleanly without platform `#[cfg]` sprawl.

/// Command emitted when the user activates an item in the macOS global menu bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(isize)]
pub enum MacMenuCommand {
    // File
    Import = 101,
    OpenFolder = 102,
    OpenRaw = 103,
    TestRaw = 104,
    Export = 105,
    ExportWebGallery = 106,
    HdrMerge = 107,
    PanoramaStitch = 108,
    TetheredCapture = 109,
    FocusStackSelected = 110,
    ExportMultilayerPsd = 111,

    // Edit
    Undo = 201,
    Redo = 202,
    CopySettings = 203,
    PasteSettings = 204,

    // View
    ToggleClipping = 301,
    ToggleFocusPeaking = 302,
    ToggleVisualizeSpots = 303,
    ToggleSelectedMask = 304,
    TogglePhotoInfo = 305,
    ToggleFitZoom = 306,
    CycleBeforeAfter = 307,
    ToggleTopBar = 308,
    ToggleFilmstrip = 309,
    ToggleLeftPanel = 310,
    ToggleRightPanel = 311,
    ToggleSecondaryDisplay = 312,
    ToggleEdrWindow = 313,
    ToggleViewportProxyMode = 314,
    WorkspaceCompose = 315,

    // Proof
    SoftProofOff = 401,
    SoftProofSrgb = 402,
    SoftProofDisplayP3 = 403,
    SoftProofAdobeRgb = 404,
    SoftProofRec2020 = 405,
    SoftProofProPhoto = 406,
    SoftProofCustomIcc = 407,
    ToggleGamutWarning = 408,
    ToggleSimulatePaperInk = 409,
    CreateProofCopy = 410,
    DisplayIccAuto = 411,
    DisplayIccCustom = 412,
    DisplayIccStandard = 413,

    // Help
    ToggleShortcuts = 501,
    ShowQuickStart = 502,
}

impl MacMenuCommand {
    /// Converts a menu item's Objective-C `tag` back into a [`MacMenuCommand`].
    #[allow(dead_code)]
    pub fn from_tag(tag: isize) -> Option<Self> {
        match tag {
            101 => Some(Self::Import),
            102 => Some(Self::OpenFolder),
            103 => Some(Self::OpenRaw),
            104 => Some(Self::TestRaw),
            105 => Some(Self::Export),
            106 => Some(Self::ExportWebGallery),
            107 => Some(Self::HdrMerge),
            108 => Some(Self::PanoramaStitch),
            109 => Some(Self::TetheredCapture),
            110 => Some(Self::FocusStackSelected),
            111 => Some(Self::ExportMultilayerPsd),

            201 => Some(Self::Undo),
            202 => Some(Self::Redo),
            203 => Some(Self::CopySettings),
            204 => Some(Self::PasteSettings),

            301 => Some(Self::ToggleClipping),
            302 => Some(Self::ToggleFocusPeaking),
            303 => Some(Self::ToggleVisualizeSpots),
            304 => Some(Self::ToggleSelectedMask),
            305 => Some(Self::TogglePhotoInfo),
            306 => Some(Self::ToggleFitZoom),
            307 => Some(Self::CycleBeforeAfter),
            308 => Some(Self::ToggleTopBar),
            309 => Some(Self::ToggleFilmstrip),
            310 => Some(Self::ToggleLeftPanel),
            311 => Some(Self::ToggleRightPanel),
            312 => Some(Self::ToggleSecondaryDisplay),
            313 => Some(Self::ToggleEdrWindow),
            314 => Some(Self::ToggleViewportProxyMode),
            315 => Some(Self::WorkspaceCompose),

            401 => Some(Self::SoftProofOff),
            402 => Some(Self::SoftProofSrgb),
            403 => Some(Self::SoftProofDisplayP3),
            404 => Some(Self::SoftProofAdobeRgb),
            405 => Some(Self::SoftProofRec2020),
            406 => Some(Self::SoftProofProPhoto),
            407 => Some(Self::SoftProofCustomIcc),
            408 => Some(Self::ToggleGamutWarning),
            409 => Some(Self::ToggleSimulatePaperInk),
            410 => Some(Self::CreateProofCopy),
            411 => Some(Self::DisplayIccAuto),
            412 => Some(Self::DisplayIccCustom),
            413 => Some(Self::DisplayIccStandard),

            501 => Some(Self::ToggleShortcuts),
            502 => Some(Self::ShowQuickStart),
            _ => None,
        }
    }
}

/// Snapshot of live checkmark states reflected in the macOS global menu bar.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MacMenuState {
    pub show_clipping: bool,
    pub focus_peaking: bool,
    pub visualize_spots: bool,
    pub selected_mask_overlay: bool,
    pub photo_info_hud: bool,
    pub show_top_bar: bool,
    pub show_filmstrip: bool,
    pub show_left_panel: bool,
    pub show_right_panel: bool,
    pub secondary_window_open: bool,
    pub edr_window_open: bool,
    pub viewport_auto_proxy: bool,
    pub workspace_compose: bool,
    pub gamut_warning: bool,
    pub simulate_paper_ink: bool,
    /// `0=Off, 1=sRGB, 2=DisplayP3, 3=AdobeRgb, 4=Rec2020, 5=ProPhoto, 6=Custom`.
    pub soft_proof_idx: u8,
    /// `0=Standard, 1=Auto, 2=Custom`.
    pub display_icc_idx: u8,
}

/// Installs the native macOS global menu bar on `NSApplication.mainMenu`.
///
/// No-op on non-macOS platforms and when called off the main thread.
pub fn install_menu_bar(ctx: egui::Context) {
    #[cfg(target_os = "macos")]
    imp::install_menu_bar(ctx);
    #[cfg(not(target_os = "macos"))]
    let _ = ctx;
}

/// Synchronizes checkmark states in the macOS menu bar when `state` changes.
///
/// No-op on non-macOS platforms or when `state` matches the last synced snapshot.
pub fn sync_menu_state(state: &MacMenuState) {
    #[cfg(target_os = "macos")]
    imp::sync_menu_state(state);
    #[cfg(not(target_os = "macos"))]
    let _ = state;
}

/// Drains all pending commands triggered from the macOS global menu bar.
///
/// Always empty on non-macOS platforms.
pub fn take_pending_commands() -> Vec<MacMenuCommand> {
    #[cfg(target_os = "macos")]
    {
        imp::take_pending_commands()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{MacMenuCommand, MacMenuState};
    use objc2::ffi::{
        class_addMethod, objc_allocateClassPair, objc_getClass, objc_registerClassPair,
    };
    use objc2::rc::{Allocated, Retained};
    use objc2::runtime::{AnyClass, AnyObject, Bool, Imp, Sel};
    use objc2::{MainThreadMarker, class, msg_send, sel};
    use objc2_app_kit::NSApplication;
    use objc2_foundation::NSString;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Mutex, OnceLock};

    /// `NSEventModifierFlagShift` (`1 << 17`).
    const MOD_SHIFT: usize = 1usize << 17;
    /// `NSEventModifierFlagOption` (`1 << 19`).
    const MOD_OPTION: usize = 1usize << 19;
    /// `NSEventModifierFlagCommand` (`1 << 20`).
    const MOD_COMMAND: usize = 1usize << 20;

    /// Top-level menu tags used to locate submenus during [`sync_menu_state`].
    const MENU_TAG_VIEW: isize = 10;
    const MENU_TAG_PROOF: isize = 20;

    static PENDING_COMMANDS: OnceLock<Mutex<VecDeque<MacMenuCommand>>> = OnceLock::new();
    static EGUI_CTX: OnceLock<Mutex<Option<egui::Context>>> = OnceLock::new();
    static LAST_SYNCED_STATE: OnceLock<Mutex<Option<MacMenuState>>> = OnceLock::new();

    thread_local! {
        // Keeps the AppKit menu target object alive on the main thread because
        // `NSMenuItem.target` is a weak/non-owning reference.
        static MENU_TARGET: RefCell<Option<Retained<AnyObject>>> = const { RefCell::new(None) };
    }

    fn pending_commands() -> &'static Mutex<VecDeque<MacMenuCommand>> {
        PENDING_COMMANDS.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    fn egui_ctx_slot() -> &'static Mutex<Option<egui::Context>> {
        EGUI_CTX.get_or_init(|| Mutex::new(None))
    }

    fn last_synced_state() -> &'static Mutex<Option<MacMenuState>> {
        LAST_SYNCED_STATE.get_or_init(|| Mutex::new(None))
    }

    fn push_command(cmd: MacMenuCommand) {
        if let Ok(mut queue) = pending_commands().lock() {
            queue.push_back(cmd);
        }
        if let Ok(guard) = egui_ctx_slot().lock()
            && let Some(ctx) = guard.as_ref()
        {
            ctx.request_repaint();
        }
    }

    pub(super) fn take_pending_commands() -> Vec<MacMenuCommand> {
        let Ok(mut queue) = pending_commands().lock() else {
            return Vec::new();
        };
        queue.drain(..).collect()
    }

    #[allow(unsafe_code)]
    unsafe extern "C-unwind" fn handle_menu_action(
        _this: *mut AnyObject,
        _cmd: Sel,
        sender: *mut AnyObject,
    ) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if sender.is_null() {
                return;
            }
            // SAFETY: AppKit passes the triggering `NSMenuItem` as `sender`.
            let tag: isize = unsafe {
                let sender_ref: &AnyObject = &*sender;
                msg_send![sender_ref, tag]
            };
            if let Some(cmd) = MacMenuCommand::from_tag(tag) {
                push_command(cmd);
            }
        }));
    }

    #[allow(unsafe_code)]
    fn get_or_register_target_class() -> Option<&'static AnyClass> {
        let class_name = c"RawrMacMenuTarget";
        // SAFETY: `class_name` is a valid NUL-terminated C string.
        let existing = unsafe { objc_getClass(class_name.as_ptr()) };
        if !existing.is_null() {
            // SAFETY: Registered Objective-C classes live for the lifetime of the process.
            return Some(unsafe { &*existing });
        }

        let superclass: *const AnyClass = class!(NSObject);
        // SAFETY: `superclass` is `NSObject` and `class_name` is a unique NUL-terminated name.
        let cls = unsafe { objc_allocateClassPair(superclass, class_name.as_ptr(), 0) };
        if cls.is_null() {
            return None;
        }

        // SAFETY: `handle_menu_action` uses `extern "C-unwind"` matching `Imp` and ObjC encoding `v@:@`.
        unsafe {
            let imp: Imp = std::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject),
                Imp,
            >(handle_menu_action);
            let added = class_addMethod(cls, sel!(rawrMenuAction:), imp, c"v@:@".as_ptr());
            if !added.as_bool() {
                tracing::warn!("Failed to register rawrMenuAction: on RawrMacMenuTarget");
            }
            objc_registerClassPair(cls);
            Some(&*(cls as *const AnyClass))
        }
    }

    #[allow(unsafe_code)]
    fn new_menu(title: &str) -> Option<Retained<AnyObject>> {
        let ns_title = NSString::from_str(crate::i18n::tr(title));
        // SAFETY: Allocates and initializes an AppKit `NSMenu` on the main thread.
        unsafe {
            let alloc: Allocated<AnyObject> = msg_send![class!(NSMenu), alloc];
            msg_send![alloc, initWithTitle: &*ns_title]
        }
    }

    #[allow(unsafe_code)]
    fn new_menu_item(
        title: &str,
        action: Option<Sel>,
        key_equiv: &str,
    ) -> Option<Retained<AnyObject>> {
        let ns_title = NSString::from_str(crate::i18n::tr(title));
        let ns_key = NSString::from_str(key_equiv);
        // SAFETY: Allocates and initializes an AppKit `NSMenuItem` on the main thread.
        unsafe {
            let alloc: Allocated<AnyObject> = msg_send![class!(NSMenuItem), alloc];
            msg_send![
                alloc,
                initWithTitle: &*ns_title,
                action: action,
                keyEquivalent: &*ns_key
            ]
        }
    }

    #[allow(unsafe_code)]
    fn disable_autoenables(menu: &AnyObject) {
        // SAFETY: `menu` is a valid AppKit `NSMenu`.
        unsafe {
            let _: () = msg_send![menu, setAutoenablesItems: Bool::NO];
        }
    }

    #[allow(unsafe_code)]
    fn add_separator(menu: &AnyObject) {
        // SAFETY: `+[NSMenuItem separatorItem]` returns a valid separator menu item.
        unsafe {
            let sep: Option<Retained<AnyObject>> = msg_send![class!(NSMenuItem), separatorItem];
            if let Some(sep) = sep {
                let _: () = msg_send![menu, addItem: &*sep];
            }
        }
    }

    #[allow(unsafe_code)]
    fn add_command_item(
        menu: &AnyObject,
        target: &AnyObject,
        title: &str,
        cmd: MacMenuCommand,
        key_equiv: &str,
        modifier_mask: Option<usize>,
    ) {
        let Some(item) = new_menu_item(title, Some(sel!(rawrMenuAction:)), key_equiv) else {
            return;
        };
        // SAFETY: `item`, `target`, and `menu` are valid AppKit objects on the main thread.
        unsafe {
            let _: () = msg_send![&*item, setTarget: target];
            let _: () = msg_send![&*item, setTag: cmd as isize];
            if let Some(mask) = modifier_mask {
                let _: () = msg_send![&*item, setKeyEquivalentModifierMask: mask];
            }
            let _: () = msg_send![menu, addItem: &*item];
        }
    }

    #[allow(unsafe_code)]
    fn add_system_item(
        menu: &AnyObject,
        title: &str,
        action: Sel,
        key_equiv: &str,
        modifier_mask: Option<usize>,
    ) {
        let Some(item) = new_menu_item(title, Some(action), key_equiv) else {
            return;
        };
        // SAFETY: `item` and `menu` are valid AppKit objects on the main thread.
        unsafe {
            if let Some(mask) = modifier_mask {
                let _: () = msg_send![&*item, setKeyEquivalentModifierMask: mask];
            }
            let _: () = msg_send![menu, addItem: &*item];
        }
    }

    #[allow(unsafe_code)]
    fn attach_submenu(
        main_menu: &AnyObject,
        title: &str,
        submenu: &AnyObject,
        top_tag: Option<isize>,
    ) {
        let Some(top_item) = new_menu_item(title, None, "") else {
            return;
        };
        // SAFETY: `top_item`, `submenu`, and `main_menu` are valid AppKit objects on the main thread.
        unsafe {
            if let Some(tag) = top_tag {
                let _: () = msg_send![&*top_item, setTag: tag];
            }
            let _: () = msg_send![&*top_item, setSubmenu: submenu];
            let _: () = msg_send![main_menu, addItem: &*top_item];
        }
    }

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
        if let Some(file_menu) = new_menu("File") {
            disable_autoenables(&file_menu);
            add_command_item(
                &file_menu,
                &target,
                "Import...",
                MacMenuCommand::Import,
                "i",
                Some(MOD_COMMAND | MOD_SHIFT),
            );
            add_command_item(
                &file_menu,
                &target,
                "Open Folder...",
                MacMenuCommand::OpenFolder,
                "o",
                Some(MOD_COMMAND | MOD_SHIFT),
            );
            add_command_item(
                &file_menu,
                &target,
                "Open RAW...",
                MacMenuCommand::OpenRaw,
                "o",
                Some(MOD_COMMAND),
            );
            add_command_item(
                &file_menu,
                &target,
                "Generate Test RAW",
                MacMenuCommand::TestRaw,
                "",
                None,
            );
            add_separator(&file_menu);
            add_command_item(
                &file_menu,
                &target,
                "Export...",
                MacMenuCommand::Export,
                "e",
                Some(MOD_COMMAND),
            );
            add_command_item(
                &file_menu,
                &target,
                "Export Web Gallery...",
                MacMenuCommand::ExportWebGallery,
                "",
                None,
            );
            add_command_item(
                &file_menu,
                &target,
                "Export Multi-Layer PSD...",
                MacMenuCommand::ExportMultilayerPsd,
                "",
                None,
            );
            add_separator(&file_menu);
            add_command_item(
                &file_menu,
                &target,
                "HDR Merge...",
                MacMenuCommand::HdrMerge,
                "",
                None,
            );
            add_command_item(
                &file_menu,
                &target,
                "Panorama Stitch...",
                MacMenuCommand::PanoramaStitch,
                "",
                None,
            );
            add_command_item(
                &file_menu,
                &target,
                "Focus Stack Selected...",
                MacMenuCommand::FocusStackSelected,
                "",
                None,
            );
            add_command_item(
                &file_menu,
                &target,
                "Tethered Capture...",
                MacMenuCommand::TetheredCapture,
                "",
                None,
            );
            attach_submenu(&main_menu, "File", &file_menu, None);
        }

        // 3. Edit menu
        if let Some(edit_menu) = new_menu("Edit") {
            disable_autoenables(&edit_menu);
            add_command_item(
                &edit_menu,
                &target,
                "Undo",
                MacMenuCommand::Undo,
                "z",
                Some(MOD_COMMAND),
            );
            add_command_item(
                &edit_menu,
                &target,
                "Redo",
                MacMenuCommand::Redo,
                "z",
                Some(MOD_COMMAND | MOD_SHIFT),
            );
            add_separator(&edit_menu);
            add_command_item(
                &edit_menu,
                &target,
                "Copy Develop Settings...",
                MacMenuCommand::CopySettings,
                "c",
                Some(MOD_COMMAND | MOD_SHIFT),
            );
            add_command_item(
                &edit_menu,
                &target,
                "Paste Develop Settings",
                MacMenuCommand::PasteSettings,
                "v",
                Some(MOD_COMMAND | MOD_SHIFT),
            );
            attach_submenu(&main_menu, "Edit", &edit_menu, None);
        }

        // 4. View menu
        if let Some(view_menu) = new_menu("View") {
            disable_autoenables(&view_menu);
            add_command_item(
                &view_menu,
                &target,
                "Clipping Warning (J)",
                MacMenuCommand::ToggleClipping,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Focus Peaking (Shift+P)",
                MacMenuCommand::ToggleFocusPeaking,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Visualize Spots (A)",
                MacMenuCommand::ToggleVisualizeSpots,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Selected Mask Overlay (O)",
                MacMenuCommand::ToggleSelectedMask,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Photo Info HUD (I)",
                MacMenuCommand::TogglePhotoInfo,
                "",
                None,
            );
            add_separator(&view_menu);
            add_command_item(
                &view_menu,
                &target,
                "Fit / 100% (Space)",
                MacMenuCommand::ToggleFitZoom,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Before / After (\\)",
                MacMenuCommand::CycleBeforeAfter,
                "",
                None,
            );
            add_separator(&view_menu);
            add_command_item(
                &view_menu,
                &target,
                "Top Bar (F5)",
                MacMenuCommand::ToggleTopBar,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Filmstrip (F6)",
                MacMenuCommand::ToggleFilmstrip,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Left Panel (F7)",
                MacMenuCommand::ToggleLeftPanel,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Right Panel (F8)",
                MacMenuCommand::ToggleRightPanel,
                "",
                None,
            );
            add_separator(&view_menu);
            add_command_item(
                &view_menu,
                &target,
                "Secondary Display (F11)",
                MacMenuCommand::ToggleSecondaryDisplay,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "10-bit XDR / HDR Window",
                MacMenuCommand::ToggleEdrWindow,
                "",
                None,
            );
            add_separator(&view_menu);
            add_command_item(
                &view_menu,
                &target,
                "Fast Viewport Proxy (Auto 1:1 Full-Res)",
                MacMenuCommand::ToggleViewportProxyMode,
                "",
                None,
            );
            add_command_item(
                &view_menu,
                &target,
                "Compose Pixel & Layer Studio",
                MacMenuCommand::WorkspaceCompose,
                "",
                None,
            );
            attach_submenu(&main_menu, "View", &view_menu, Some(MENU_TAG_VIEW));
        }

        // 5. Proof menu
        if let Some(proof_menu) = new_menu("Proof") {
            disable_autoenables(&proof_menu);
            add_command_item(
                &proof_menu,
                &target,
                "Soft Proof: Off",
                MacMenuCommand::SoftProofOff,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Soft Proof: sRGB",
                MacMenuCommand::SoftProofSrgb,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Soft Proof: Display P3",
                MacMenuCommand::SoftProofDisplayP3,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Soft Proof: Adobe RGB",
                MacMenuCommand::SoftProofAdobeRgb,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Soft Proof: Rec.2020",
                MacMenuCommand::SoftProofRec2020,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Soft Proof: ProPhoto RGB",
                MacMenuCommand::SoftProofProPhoto,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Custom Printer .icc...",
                MacMenuCommand::SoftProofCustomIcc,
                "",
                None,
            );
            add_separator(&proof_menu);
            add_command_item(
                &proof_menu,
                &target,
                "Gamut Warning (Shift+S)",
                MacMenuCommand::ToggleGamutWarning,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Simulate Paper & Ink",
                MacMenuCommand::ToggleSimulatePaperInk,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Create Proof Copy",
                MacMenuCommand::CreateProofCopy,
                "",
                None,
            );
            add_separator(&proof_menu);
            add_command_item(
                &proof_menu,
                &target,
                "Monitor ICC: Auto System Profile",
                MacMenuCommand::DisplayIccAuto,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Monitor ICC: Load Custom .icc...",
                MacMenuCommand::DisplayIccCustom,
                "",
                None,
            );
            add_command_item(
                &proof_menu,
                &target,
                "Monitor ICC: Standard sRGB (Off)",
                MacMenuCommand::DisplayIccStandard,
                "",
                None,
            );
            attach_submenu(&main_menu, "Proof", &proof_menu, Some(MENU_TAG_PROOF));
        }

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
        let help_menu = new_menu("Help");
        if let Some(h_menu) = help_menu.as_deref() {
            disable_autoenables(h_menu);
            add_command_item(
                h_menu,
                &target,
                "Quick Start",
                MacMenuCommand::ShowQuickStart,
                "",
                None,
            );
            add_command_item(
                h_menu,
                &target,
                "Keyboard Shortcuts",
                MacMenuCommand::ToggleShortcuts,
                "/",
                Some(MOD_COMMAND),
            );
            attach_submenu(&main_menu, "Help", h_menu, None);
        }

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
        MENU_TARGET.with(|slot| {
            *slot.borrow_mut() = Some(target);
        });

        // Reset cached state so the next `sync_menu_state` populates checkmarks cleanly.
        if let Ok(mut last) = last_synced_state().lock() {
            *last = None;
        }
    }

    #[allow(unsafe_code)]
    fn set_item_checked(menu: &AnyObject, cmd: MacMenuCommand, checked: bool) {
        let tag = cmd as isize;
        // SAFETY: `menu` is a valid `NSMenu`; `itemWithTag:` returns an optional `NSMenuItem`.
        unsafe {
            let item: Option<Retained<AnyObject>> = msg_send![menu, itemWithTag: tag];
            if let Some(item) = item {
                let state: isize = if checked { 1 } else { 0 };
                let _: () = msg_send![&*item, setState: state];
            }
        }
    }

    #[allow(unsafe_code)]
    pub(super) fn sync_menu_state(state: &MacMenuState) {
        if let Ok(last) = last_synced_state().lock()
            && last.as_ref() == Some(state)
        {
            return;
        }

        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        // SAFETY: `app` is the shared `NSApplication` on the main thread.
        let main_menu: Option<Retained<AnyObject>> = unsafe { msg_send![&*app, mainMenu] };
        let Some(main_menu) = main_menu else {
            return;
        };

        // SAFETY: Queries top-level `View` and `Proof` submenus by tag on the main thread.
        unsafe {
            let view_top: Option<Retained<AnyObject>> =
                msg_send![&*main_menu, itemWithTag: MENU_TAG_VIEW];
            if let Some(view_top) = view_top {
                let view_menu: Option<Retained<AnyObject>> = msg_send![&*view_top, submenu];
                if let Some(view_menu) = view_menu {
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleClipping,
                        state.show_clipping,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleFocusPeaking,
                        state.focus_peaking,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleVisualizeSpots,
                        state.visualize_spots,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleSelectedMask,
                        state.selected_mask_overlay,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::TogglePhotoInfo,
                        state.photo_info_hud,
                    );
                    set_item_checked(&view_menu, MacMenuCommand::ToggleTopBar, state.show_top_bar);
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleFilmstrip,
                        state.show_filmstrip,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleLeftPanel,
                        state.show_left_panel,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleRightPanel,
                        state.show_right_panel,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleSecondaryDisplay,
                        state.secondary_window_open,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleEdrWindow,
                        state.edr_window_open,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::ToggleViewportProxyMode,
                        state.viewport_auto_proxy,
                    );
                    set_item_checked(
                        &view_menu,
                        MacMenuCommand::WorkspaceCompose,
                        state.workspace_compose,
                    );
                }
            }

            let proof_top: Option<Retained<AnyObject>> =
                msg_send![&*main_menu, itemWithTag: MENU_TAG_PROOF];
            if let Some(proof_top) = proof_top {
                let proof_menu: Option<Retained<AnyObject>> = msg_send![&*proof_top, submenu];
                if let Some(proof_menu) = proof_menu {
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofOff,
                        state.soft_proof_idx == 0,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofSrgb,
                        state.soft_proof_idx == 1,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofDisplayP3,
                        state.soft_proof_idx == 2,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofAdobeRgb,
                        state.soft_proof_idx == 3,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofRec2020,
                        state.soft_proof_idx == 4,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofProPhoto,
                        state.soft_proof_idx == 5,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::SoftProofCustomIcc,
                        state.soft_proof_idx == 6,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::ToggleGamutWarning,
                        state.gamut_warning,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::ToggleSimulatePaperInk,
                        state.simulate_paper_ink,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::DisplayIccStandard,
                        state.display_icc_idx == 0,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::DisplayIccAuto,
                        state.display_icc_idx == 1,
                    );
                    set_item_checked(
                        &proof_menu,
                        MacMenuCommand::DisplayIccCustom,
                        state.display_icc_idx == 2,
                    );
                }
            }
        }

        if let Ok(mut last) = last_synced_state().lock() {
            *last = Some(state.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_menu_command_tags_round_trip() {
        let all = [
            // File
            MacMenuCommand::Import,
            MacMenuCommand::OpenFolder,
            MacMenuCommand::OpenRaw,
            MacMenuCommand::TestRaw,
            MacMenuCommand::Export,
            MacMenuCommand::ExportWebGallery,
            MacMenuCommand::HdrMerge,
            MacMenuCommand::PanoramaStitch,
            MacMenuCommand::TetheredCapture,
            MacMenuCommand::FocusStackSelected,
            MacMenuCommand::ExportMultilayerPsd,
            // Edit
            MacMenuCommand::Undo,
            MacMenuCommand::Redo,
            MacMenuCommand::CopySettings,
            MacMenuCommand::PasteSettings,
            // View
            MacMenuCommand::ToggleClipping,
            MacMenuCommand::ToggleFocusPeaking,
            MacMenuCommand::ToggleVisualizeSpots,
            MacMenuCommand::ToggleSelectedMask,
            MacMenuCommand::TogglePhotoInfo,
            MacMenuCommand::ToggleFitZoom,
            MacMenuCommand::CycleBeforeAfter,
            MacMenuCommand::ToggleTopBar,
            MacMenuCommand::ToggleFilmstrip,
            MacMenuCommand::ToggleLeftPanel,
            MacMenuCommand::ToggleRightPanel,
            MacMenuCommand::ToggleSecondaryDisplay,
            MacMenuCommand::ToggleEdrWindow,
            MacMenuCommand::ToggleViewportProxyMode,
            MacMenuCommand::WorkspaceCompose,
            // Proof
            MacMenuCommand::SoftProofOff,
            MacMenuCommand::SoftProofSrgb,
            MacMenuCommand::SoftProofDisplayP3,
            MacMenuCommand::SoftProofAdobeRgb,
            MacMenuCommand::SoftProofRec2020,
            MacMenuCommand::SoftProofProPhoto,
            MacMenuCommand::SoftProofCustomIcc,
            MacMenuCommand::ToggleGamutWarning,
            MacMenuCommand::ToggleSimulatePaperInk,
            MacMenuCommand::CreateProofCopy,
            MacMenuCommand::DisplayIccAuto,
            MacMenuCommand::DisplayIccCustom,
            MacMenuCommand::DisplayIccStandard,
            // Help
            MacMenuCommand::ToggleShortcuts,
            MacMenuCommand::ShowQuickStart,
        ];

        let mut seen = HashSet::new();
        for cmd in all {
            let tag = cmd as isize;
            assert!(seen.insert(tag), "duplicate MacMenuCommand tag: {tag}");
            assert_eq!(MacMenuCommand::from_tag(tag), Some(cmd));
        }

        for unknown in [
            -1, 0, 10, 20, 100, 112, 200, 205, 300, 316, 400, 414, 500, 503,
        ] {
            assert_eq!(MacMenuCommand::from_tag(unknown), None);
        }
    }

    #[test]
    fn menu_state_default_and_equality() {
        let a = MacMenuState::default();
        let mut b = MacMenuState::default();
        assert_eq!(a, b);
        b.soft_proof_idx = 2;
        assert_ne!(a, b);
        assert!(take_pending_commands().is_empty());
    }
}
