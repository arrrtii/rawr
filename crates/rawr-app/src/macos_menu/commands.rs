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
    CheckUpdates = 503,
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
            503 => Some(Self::CheckUpdates),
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
