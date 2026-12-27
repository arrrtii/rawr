//! Batch workflow modal dialogs for `rawr`:
//! - Selective Copy / Paste / Sync Develop Settings (`CopyPasteDialogState`)
//! - Live-Preview Safe Batch Rename (`BatchRenameDialogState`)
//! - Dynamic Smart Collection / Smart Album Editor (`SmartCollectionDialogState`)
//! - Auto-Stack by Capture Time (`AutoStackDialogState`)
//! - AI Focus / Blink & Duplicate Results (`AiCullResultsDialogState`)
//! - Tethered Capture Session Setup (`TetherSetupDialogState`)

mod auto_stack_cull;
mod batch_rename;
mod copy_paste;
mod smart_collection;
mod tether_setup;

#[cfg(test)]
mod tests;

pub use auto_stack_cull::{
    AiCullDialogAction, AiCullResultsDialogState, AutoStackDialogState, FocusCullEntry,
};
pub use batch_rename::BatchRenameDialogState;
pub use copy_paste::{CopyPasteAction, CopyPasteDialogState};
pub use smart_collection::{SmartCollectionDialogAction, SmartCollectionDialogState};
pub use tether_setup::TetherSetupDialogState;

use crate::theme;
use egui::{Color32, RichText};

pub(super) const COLOR_CONFLICT: Color32 = Color32::from_rgb(248, 113, 113);
pub(super) const COLOR_CONFLICT_BG: Color32 = Color32::from_rgb(185, 28, 28);
pub(super) const COLOR_READY: Color32 = Color32::from_rgb(74, 222, 128);

/// Active invocation mode for [`CopyPasteDialogState`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CopyPasteMode {
    #[default]
    Copy,
    PasteToCurrent,
    SyncToTarget {
        target_count: usize,
        target_label: String,
    },
}

pub(super) fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
}
