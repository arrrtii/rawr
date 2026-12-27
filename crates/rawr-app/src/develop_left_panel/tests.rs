use super::navigator::aspect_fit_rect;
use super::sections::split_history_label;
use super::*;

#[test]
fn history_values_keep_their_sign_and_precision() {
    assert_eq!(
        split_history_label("Exposure +0.20"),
        ("Exposure", Some("+0.20"))
    );
    assert_eq!(
        split_history_label("Tone Curve  -15"),
        ("Tone Curve", Some("-15"))
    );
    assert_eq!(
        split_history_label("Preset Amount 125%"),
        ("Preset Amount", Some("125%"))
    );
    for label in ["Initial Open", "Rotate 90 deg", "B&W", "1:1", "Preset NaN"] {
        assert_eq!(split_history_label(label), (label, None));
    }
}

#[test]
fn sidebar_header_actions_and_history_are_independent() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let mut state = DevelopPanelState::default();
    state.presets.clear();
    let sidecar = SidecarDocument::default();
    let labels = [
        "Import".to_owned(),
        "Exposure +0.20".to_owned(),
        "Contrast -15".to_owned(),
    ];
    let mut frame = |click: Option<Pos2>| {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 700.0))),
            ..Default::default()
        };
        if let Some(pos) = click {
            input.events.push(egui::Event::PointerMoved(pos));
            for pressed in [true, false] {
                input.events.push(egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                });
            }
        }
        let mut actions = DevelopLeftOutput::default();
        let mut output = ctx.run_ui(input, |ui| {
            actions = render_develop_left_panel(
                ui,
                &mut state,
                &sidecar,
                &labels,
                1,
                None,
                1.0,
                Vec2::ZERO,
                false,
            );
        });
        output.textures_delta.clear();
        (output, actions)
    };
    let (output, _) = frame(None);
    let center = |label: &str| {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == label => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label}"))
    };
    assert_eq!(center("Presets").y - center("Navigator").y, 24.0 + 148.0);
    assert_eq!(center("Exposure").y - center("Contrast").y, ROW_HEIGHT);
    assert!(center("+0.20").x > center("Exposure").x);
    assert_eq!(
        frame(Some(center("FILL"))).1.set_zoom,
        Some(NavigatorZoom::Fill)
    );
    assert_eq!(frame(Some(center("-15"))).1.jump_to_history, Some(2));
    assert_eq!(frame(Some(center("Exposure"))).1.jump_to_history, None);
    assert_eq!(frame(Some(center("Import"))).1.jump_to_history, Some(0));
    assert!(!frame(Some(center("Paste"))).1.paste_settings);
    assert!(frame(Some(center("Copy..."))).1.open_copy_settings);
}

#[test]
fn develop_left_panel_renders_cleanly_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut state = DevelopPanelState::default();
    state.show_save_preset_form = true;

    let mut sidecar = SidecarDocument::default();
    sidecar.add_snapshot("Initial Look", 1_700_000_000);
    sidecar.create_virtual_copy("B&W Copy");

    let history_labels = vec![
        "Import".to_owned(),
        "Exposure +0.45".to_owned(),
        "Contrast +26".to_owned(),
        "Vignette -18".to_owned(),
    ];

    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
        ..Default::default()
    };

    let mut output = ctx.run_ui(raw_input, |ui| {
        let panel_out = render_develop_left_panel(
            ui,
            &mut state,
            &sidecar,
            &history_labels,
            2,
            None,
            2.0,
            Vec2::new(0.1, -0.1),
            true,
        );
        assert!(panel_out.set_zoom.is_none());
        assert!(panel_out.jump_to_history.is_none());
        assert!(!panel_out.open_copy_settings);
        assert!(!panel_out.paste_settings);
    });

    assert!(!output.shapes.is_empty());
    output.textures_delta.clear();
}

#[test]
fn aspect_fit_preserves_ratio_and_fits_bounds() {
    let bounds = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 140.0));
    let fitted = aspect_fit_rect(bounds, Vec2::new(6000.0, 4000.0));
    assert!((fitted.width() - 200.0).abs() < 1e-3);
    assert!((fitted.height() - 133.3333).abs() < 1e-2);
    assert!(bounds.contains_rect(fitted.shrink(0.01)));
}
