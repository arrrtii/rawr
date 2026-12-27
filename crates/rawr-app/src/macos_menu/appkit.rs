use super::{MacMenuCommand, MacMenuState};
use objc2::ffi::{class_addMethod, objc_allocateClassPair, objc_getClass, objc_registerClassPair};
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
pub(super) const MOD_SHIFT: usize = 1usize << 17;
/// `NSEventModifierFlagOption` (`1 << 19`).
pub(super) const MOD_OPTION: usize = 1usize << 19;
/// `NSEventModifierFlagCommand` (`1 << 20`).
pub(super) const MOD_COMMAND: usize = 1usize << 20;

/// Top-level menu tags used to locate submenus during [`sync_menu_state`].
pub(super) const MENU_TAG_VIEW: isize = 10;
pub(super) const MENU_TAG_PROOF: isize = 20;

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

pub(super) fn egui_ctx_slot() -> &'static Mutex<Option<egui::Context>> {
    EGUI_CTX.get_or_init(|| Mutex::new(None))
}

fn last_synced_state() -> &'static Mutex<Option<MacMenuState>> {
    LAST_SYNCED_STATE.get_or_init(|| Mutex::new(None))
}

pub(super) fn clear_last_synced_state() {
    if let Ok(mut last) = last_synced_state().lock() {
        *last = None;
    }
}

pub(super) fn set_menu_target(target: Retained<AnyObject>) {
    MENU_TARGET.with(|slot| {
        *slot.borrow_mut() = Some(target);
    });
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
pub(super) fn get_or_register_target_class() -> Option<&'static AnyClass> {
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
pub(super) fn new_menu(title: &str) -> Option<Retained<AnyObject>> {
    let ns_title = NSString::from_str(crate::i18n::tr(title));
    // SAFETY: Allocates and initializes an AppKit `NSMenu` on the main thread.
    unsafe {
        let alloc: Allocated<AnyObject> = msg_send![class!(NSMenu), alloc];
        msg_send![alloc, initWithTitle: &*ns_title]
    }
}

#[allow(unsafe_code)]
fn new_menu_item(title: &str, action: Option<Sel>, key_equiv: &str) -> Option<Retained<AnyObject>> {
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
pub(super) fn disable_autoenables(menu: &AnyObject) {
    // SAFETY: `menu` is a valid AppKit `NSMenu`.
    unsafe {
        let _: () = msg_send![menu, setAutoenablesItems: Bool::NO];
    }
}

#[allow(unsafe_code)]
pub(super) fn add_separator(menu: &AnyObject) {
    // SAFETY: `+[NSMenuItem separatorItem]` returns a valid separator menu item.
    unsafe {
        let sep: Option<Retained<AnyObject>> = msg_send![class!(NSMenuItem), separatorItem];
        if let Some(sep) = sep {
            let _: () = msg_send![menu, addItem: &*sep];
        }
    }
}

#[allow(unsafe_code)]
pub(super) fn add_command_item(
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
pub(super) fn add_system_item(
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
pub(super) fn attach_submenu(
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
