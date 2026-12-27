//! Native macOS global menu bar (`NSApplication.mainMenu`) bridge for `rawr`.
//!
//! On macOS, builds a standard AppKit menu bar (`rawr`, `File`, `Edit`, `View`,
//! `Proof`, `Window`, `Help`) using `objc2 0.6` dynamic Objective-C messaging,
//! routes menu clicks into a thread-safe command queue that wakes `egui`, and
//! keeps checkmark states synchronized with [`MacMenuState`].
//!
//! On non-macOS platforms, provides zero-warning no-op stubs so `rawr-app`
//! compiles cleanly without platform `#[cfg]` sprawl.

#[cfg(target_os = "macos")]
mod appkit;
mod commands;
#[cfg(target_os = "macos")]
mod menus;
#[cfg(test)]
mod tests;

pub use commands::{MacMenuCommand, MacMenuState};

/// Installs the native macOS global menu bar on `NSApplication.mainMenu`.
///
/// No-op on non-macOS platforms and when called off the main thread.
pub fn install_menu_bar(ctx: egui::Context) {
    #[cfg(target_os = "macos")]
    menus::install_menu_bar(ctx);
    #[cfg(not(target_os = "macos"))]
    let _ = ctx;
}

/// Synchronizes checkmark states in the macOS menu bar when `state` changes.
///
/// No-op on non-macOS platforms or when `state` matches the last synced snapshot.
pub fn sync_menu_state(state: &MacMenuState) {
    #[cfg(target_os = "macos")]
    appkit::sync_menu_state(state);
    #[cfg(not(target_os = "macos"))]
    let _ = state;
}

/// Drains all pending commands triggered from the macOS global menu bar.
///
/// Always empty on non-macOS platforms.
pub fn take_pending_commands() -> Vec<MacMenuCommand> {
    #[cfg(target_os = "macos")]
    {
        appkit::take_pending_commands()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}
