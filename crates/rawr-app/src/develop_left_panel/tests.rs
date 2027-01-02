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
    let cards: Vec<_> = output
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::Shape::Rect(r)
                if r.fill == theme::BG_CARD && r.corner_radius == CornerRadius::same(6) =>
            {
                Some(r.rect)
            }
            _ => None,
        })
        .collect();
    assert_eq!(cards.len(), 5);
    for pair in cards.windows(2) {
        assert_eq!(pair[0].left(), 6.);
        assert_eq!(pair[0].x_range(), pair[1].x_range());
        assert_eq!(pair[1].top() - pair[0].bottom(), 6.);
    }
    let navigator = cards[0];
    assert_eq!(navigator.height(), 2. + 24. + 12. + 148.);
    assert_eq!(
        center("Presets").y - center("Navigator").y,
        navigator.height() + 6.
    );
    assert!(
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Rect(r)
        if r.fill == theme::ACCENT_COPPER_SOFT && r.rect.contains(center("FIT"))
            && r.corner_radius == CornerRadius::same(3)))
    );
    let preview = center("No Preview");
    assert!(output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Rect(r)
        if r.fill == theme::BG_DEEP && r.rect.contains(preview)
            && r.rect.width() == navigator.width() - 14. && r.corner_radius == CornerRadius::same(4))));
    assert_eq!(center("Exposure").y - center("Contrast").y, ROW_HEIGHT);
    assert!(center("+0.20").x > center("Exposure").x);
    let current = center("Exposure");
    assert!(
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Rect(r)
        if r.fill == theme::ACCENT_COPPER && r.rect.width() == 2.5
            && (r.rect.center().y - current.y).abs() <= 1.))
    );
    for label in ["Exposure", "+0.20"] {
        assert!(
            output
                .shapes
                .iter()
                .any(|s| matches!(&s.shape, egui::Shape::Text(t)
            if t.galley.text() == label && t.fallback_color == theme::ACCENT_COPPER_TEXT))
        );
    }
    assert_eq!(
        frame(Some(center("FILL"))).1.set_zoom,
        Some(NavigatorZoom::Fill)
    );
    let pan = frame(Some(preview)).1.pan_to_normalized.unwrap();
    assert!((pan - Vec2::splat(0.5)).length() < 0.01);
    assert_eq!(frame(Some(center("-15"))).1.jump_to_history, Some(2));
    assert_eq!(frame(Some(center("Exposure"))).1.jump_to_history, None);
    assert_eq!(frame(Some(center("Import"))).1.jump_to_history, Some(0));
    assert!(!frame(Some(center("Paste"))).1.paste_settings);
    assert!(frame(Some(center("Copy..."))).1.open_copy_settings);
    let snapshot = cards[2].right_center() - Vec2::new(18., 0.);
    assert_eq!(
        frame(Some(snapshot)).1.create_snapshot_name.as_deref(),
        Some("Snapshot 1")
    );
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
