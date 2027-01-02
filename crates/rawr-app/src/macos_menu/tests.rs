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
        MacMenuCommand::CheckUpdates,
    ];

    let mut seen = HashSet::new();
    for cmd in all {
        let tag = cmd as isize;
        assert!(seen.insert(tag), "duplicate MacMenuCommand tag: {tag}");
        assert_eq!(MacMenuCommand::from_tag(tag), Some(cmd));
    }

    for unknown in [
        -1, 0, 10, 20, 100, 112, 200, 205, 300, 316, 400, 414, 500, 504,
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
