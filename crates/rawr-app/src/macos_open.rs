//! macOS AppKit file-open bridge for Finder *Open With* and Dock/App-icon drops.
//!
//! `winit 0.30` / `eframe 0.38` creates `WinitApplicationDelegate` without
//! implementing `application:openURLs:`, `application:openFile:`, or
//! `application:openFiles:`. Without those delegate selectors, AppKit shows a
//! native *"The document '...' could not be opened"* error whenever Finder
//! opens a file with `rawr.app`.
//!
//! Calling [`install_before_run`] before [`eframe::run_native`] swizzles
//! `-[NSApplication setDelegate:]` so the open handlers are attached to
//! `WinitApplicationDelegate` *before* AppKit registers the delegate (covering
//! both cold launch and warm launch).

use std::path::PathBuf;

/// Installs the macOS `NSApplication` delegate hook before starting `eframe`.
///
/// No-op on non-macOS platforms.
pub fn install_before_run() {
    #[cfg(target_os = "macos")]
    imp::install_before_run();
}

/// Registers the `egui::Context` so incoming AppKit open events immediately
/// wake the UI event loop, and attaches handlers to any already-installed
/// `NSApplication` delegate as a safety net.
///
/// No-op on non-macOS platforms.
pub fn register_egui_ctx(ctx: egui::Context) {
    #[cfg(target_os = "macos")]
    imp::register_egui_ctx(ctx);
    #[cfg(not(target_os = "macos"))]
    let _ = ctx;
    attach_current_delegate_if_needed();
}

/// Safety net that attaches open-file handlers to `NSApp.delegate` if one was
/// already registered before [`install_before_run`].
///
/// No-op on non-macOS platforms.
pub fn attach_current_delegate_if_needed() {
    #[cfg(target_os = "macos")]
    imp::attach_current_delegate_if_needed();
}

/// Drains all file/folder paths queued by macOS AppKit open events.
///
/// Always empty on non-macOS platforms.
pub fn take_pending_paths() -> Vec<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        imp::take_pending_paths()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use objc2::ffi::{
        class_addMethod, class_getInstanceMethod, class_respondsToSelector,
        method_getImplementation, method_setImplementation, object_getClass,
    };
    use objc2::runtime::{AnyClass, AnyObject, Bool, Imp, ProtocolObject, Sel};
    use objc2::{ClassType, MainThreadMarker, sel};
    use objc2_app_kit::{NSApplication, NSApplicationDelegate, NSApplicationDelegateReply};
    use objc2_foundation::{NSArray, NSString, NSURL};
    use std::collections::VecDeque;
    use std::ffi::CStr;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    static PENDING_PATHS: OnceLock<Mutex<VecDeque<PathBuf>>> = OnceLock::new();
    static EGUI_CTX: OnceLock<Mutex<Option<egui::Context>>> = OnceLock::new();
    static ORIG_SET_DELEGATE: OnceLock<Imp> = OnceLock::new();
    static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);

    fn pending_paths() -> &'static Mutex<VecDeque<PathBuf>> {
        PENDING_PATHS.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    fn egui_ctx_slot() -> &'static Mutex<Option<egui::Context>> {
        EGUI_CTX.get_or_init(|| Mutex::new(None))
    }

    fn push_path(path: PathBuf) {
        if path.as_os_str().is_empty() {
            return;
        }
        tracing::info!(path = %path.display(), "macOS AppKit open event received");
        if let Ok(mut queue) = pending_paths().lock() {
            queue.push_back(path);
        }
        if let Ok(guard) = egui_ctx_slot().lock()
            && let Some(ctx) = guard.as_ref()
        {
            ctx.request_repaint();
        }
    }

    pub(super) fn register_egui_ctx(ctx: egui::Context) {
        if let Ok(mut guard) = egui_ctx_slot().lock() {
            *guard = Some(ctx);
        }
    }

    pub(super) fn take_pending_paths() -> Vec<PathBuf> {
        let Ok(mut queue) = pending_paths().lock() else {
            return Vec::new();
        };
        queue.drain(..).collect()
    }

    #[allow(unsafe_code)]
    pub(super) fn install_before_run() {
        if HOOK_INSTALLED.swap(true, Ordering::AcqRel) {
            return;
        }

        let cls: *const AnyClass = NSApplication::class();
        // SAFETY: `cls` is the valid `NSApplication` class object and `setDelegate:` is a valid selector.
        let method = unsafe { class_getInstanceMethod(cls, sel!(setDelegate:)) };
        if method.is_null() {
            tracing::warn!("Could not locate -[NSApplication setDelegate:] for macOS open bridge");
            return;
        }

        // SAFETY: `method` is non-null.
        let Some(orig_imp) = (unsafe { method_getImplementation(method) }) else {
            tracing::warn!("-[NSApplication setDelegate:] returned null IMP");
            return;
        };
        let _ = ORIG_SET_DELEGATE.set(orig_imp);

        // SAFETY: `swizzled_set_delegate` uses the `C-unwind` ABI matching `objc2::runtime::Imp`
        // and the exact Objective-C method signature `void (*)(id, SEL, id)`.
        let new_imp: Imp = unsafe {
            std::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject),
                Imp,
            >(swizzled_set_delegate)
        };
        // SAFETY: `method` is valid and `ORIG_SET_DELEGATE` was initialized before replacing the IMP.
        unsafe {
            method_setImplementation(method, new_imp);
        }
        tracing::debug!("Installed macOS NSApplication setDelegate: file-open bridge");
    }

    #[allow(unsafe_code)]
    pub(super) fn attach_current_delegate_if_needed() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        if let Some(delegate) = app.delegate() {
            let ptr: *const AnyObject =
                (&*delegate as *const ProtocolObject<dyn NSApplicationDelegate>).cast();
            attach_open_handlers_to_delegate(ptr);
        }
    }

    #[allow(unsafe_code)]
    fn attach_open_handlers_to_delegate(delegate: *const AnyObject) {
        if delegate.is_null() {
            return;
        }
        // SAFETY: `delegate` is a non-null Objective-C object pointer.
        let cls = unsafe { object_getClass(delegate) } as *mut AnyClass;
        if cls.is_null() {
            return;
        }

        // SAFETY: Each function matches the `C-unwind` ABI and Objective-C type encoding.
        unsafe {
            let open_urls_imp: Imp = std::mem::transmute::<
                unsafe extern "C-unwind" fn(
                    *mut AnyObject,
                    Sel,
                    *mut AnyObject,
                    *const NSArray<NSURL>,
                ),
                Imp,
            >(app_open_urls);
            add_method_if_missing(cls, sel!(application:openURLs:), open_urls_imp, c"v@:@@");

            let open_file_imp: Imp = std::mem::transmute::<
                unsafe extern "C-unwind" fn(
                    *mut AnyObject,
                    Sel,
                    *mut AnyObject,
                    *const NSString,
                ) -> Bool,
                Imp,
            >(app_open_file);
            #[cfg(target_arch = "aarch64")]
            let open_file_types = c"B@:@@";
            #[cfg(not(target_arch = "aarch64"))]
            let open_file_types = c"c@:@@";
            add_method_if_missing(
                cls,
                sel!(application:openFile:),
                open_file_imp,
                open_file_types,
            );

            let open_files_imp: Imp = std::mem::transmute::<
                unsafe extern "C-unwind" fn(
                    *mut AnyObject,
                    Sel,
                    *mut NSApplication,
                    *const NSArray<NSString>,
                ),
                Imp,
            >(app_open_files);
            add_method_if_missing(cls, sel!(application:openFiles:), open_files_imp, c"v@:@@");
        }
    }

    #[allow(unsafe_code)]
    unsafe fn add_method_if_missing(cls: *mut AnyClass, sel: Sel, imp: Imp, types: &CStr) {
        // SAFETY: Caller guarantees `cls` is a valid Objective-C class and `imp`/`types` match `sel`.
        unsafe {
            if class_respondsToSelector(cls.cast_const(), sel).as_bool() {
                return;
            }
            let added = class_addMethod(cls, sel, imp, types.as_ptr());
            if added.as_bool() {
                tracing::debug!(selector = %sel, "Attached macOS open handler to NSApplication delegate");
            }
        }
    }

    #[allow(unsafe_code)]
    unsafe extern "C-unwind" fn swizzled_set_delegate(
        this: *mut AnyObject,
        cmd: Sel,
        delegate: *mut AnyObject,
    ) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            attach_open_handlers_to_delegate(delegate.cast_const());
        }));

        if let Some(&orig) = ORIG_SET_DELEGATE.get() {
            // SAFETY: `orig` is the original IMP of `-[NSApplication setDelegate:]`.
            unsafe {
                let orig_fn: unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject) =
                    std::mem::transmute(orig);
                orig_fn(this, cmd, delegate);
            }
        }
    }

    #[allow(unsafe_code)]
    unsafe extern "C-unwind" fn app_open_urls(
        _this: *mut AnyObject,
        _cmd: Sel,
        _app: *mut AnyObject,
        urls: *const NSArray<NSURL>,
    ) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if urls.is_null() {
                return;
            }
            // SAFETY: AppKit passes a valid `NSArray<NSURL>` to `application:openURLs:`.
            let urls = unsafe { &*urls };
            for url in urls.iter() {
                if url.isFileURL()
                    && let Some(path) = url.path()
                {
                    push_path(PathBuf::from(path.to_string()));
                }
            }
        }));
    }

    #[allow(unsafe_code)]
    unsafe extern "C-unwind" fn app_open_file(
        _this: *mut AnyObject,
        _cmd: Sel,
        _app: *mut AnyObject,
        filename: *const NSString,
    ) -> Bool {
        let handled = catch_unwind(AssertUnwindSafe(|| {
            if filename.is_null() {
                return false;
            }
            // SAFETY: AppKit passes a valid `NSString` to `application:openFile:`.
            let path = unsafe { &*filename }.to_string();
            if path.is_empty() {
                return false;
            }
            push_path(PathBuf::from(path));
            true
        }))
        .unwrap_or(false);

        Bool::new(handled)
    }

    #[allow(unsafe_code)]
    unsafe extern "C-unwind" fn app_open_files(
        _this: *mut AnyObject,
        _cmd: Sel,
        app: *mut NSApplication,
        filenames: *const NSArray<NSString>,
    ) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if !filenames.is_null() {
                // SAFETY: AppKit passes a valid `NSArray<NSString>` to `application:openFiles:`.
                let filenames = unsafe { &*filenames };
                for name in filenames.iter() {
                    push_path(PathBuf::from(name.to_string()));
                }
            }
            if !app.is_null() {
                // SAFETY: AppKit passes the shared `NSApplication` instance.
                unsafe { &*app }.replyToOpenOrPrint(NSApplicationDelegateReply::Success);
            }
        }));
    }
}
