//! A linked component reads a preceding mask's final coverage and owns no raster.
use super::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState, MAX_LOCAL_MASKS};
use crate::i18n::tr;
use egui::{Button, Ui};
use rawr_core::{EditRecipe, LocalMask, MaskCombineOp, SubMask, mask_index};
use rawr_gpu::OverlayOptions;

fn commit(out: &mut DevelopPanelOutput, label: &'static str) {
    out.changed = true;
    out.committed = true;
    out.mask_commit = Some(label);
}

fn linked(source: &LocalMask) -> LocalMask {
    LocalMask {
        id: LocalMask::fresh_id(),
        name: tr_format!("{0} · Linked", source.name),
        sub_masks: vec![SubMask::Linked {
            mask_id: source.id.clone(),
            op: MaskCombineOp::Add,
        }],
        ..Default::default()
    }
}

pub(super) fn show(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
    idx: usize,
) -> bool {
    let masks = &mut recipe.masks;
    let unique = mask_index(masks, &masks[idx].id) == Some(idx);
    let room = masks.len() < MAX_LOCAL_MASKS;
    let mask = &mut masks[idx];
    let is_linked = mask
        .sub_masks
        .iter()
        .any(|s| matches!(s, SubMask::Linked { .. }));
    let mut new_layer = None;
    ui.horizontal_wrapped(|ui| {
        ui.strong(tr("Live masks"));
        if ui
            .add_enabled(room && unique, Button::new(tr("New linked")).small())
            .on_hover_text(tr(
                "Reuse this mask with its own adjustments. Source edits update all links.",
            ))
            .clicked()
        {
            new_layer = Some(linked(mask));
        }
        if ui
            .add_enabled(room && (!is_linked || mask.enabled && state.ai_busy_label.is_none()),
                Button::new(if is_linked { tr("Copy preview") } else { tr("Duplicate") }).small())
            .on_hover_text(if is_linked { tr("Copy the current selection and adjustments to an independent preview-resolution mask.") }
                else { tr("Independent copy of the components and adjustments") })
            .clicked()
        {
            if is_linked {
                out.freeze_mask = Some((idx,true));
            } else {
                let mut independent = mask.clone();
                independent.id = LocalMask::fresh_id();
                independent.name = tr_format!("{0} · Copy", mask.name);
                independent.auto_group = None;
                independent.base_adjustments = None;
                new_layer = Some(independent);
            }
        }
        if is_linked
            && ui
                .add_enabled(
                    mask.enabled && state.ai_busy_label.is_none(),
                    Button::new(tr("Detach")).small(),
                )
                .on_hover_text(tr(
                    "Freeze the evaluated selection as an editable raster at preview resolution",
                ))
                .clicked()
        {
            out.freeze_mask = Some((idx,false));
        }
    });
    if let Some(new_layer) = new_layer {
        let new_idx = masks.len();
        masks.push(new_layer);
        state.selected_mask = Some(new_idx);
        state.active_submask = 0;
        *tool = ActiveCanvasTool::PanZoom;
        if overlays.selected_mask_overlay.is_some() {
            overlays.selected_mask_overlay = Some(new_idx);
        }
        commit(out, tr("Create mask"));
        return true;
    }
    let edit =
        ui.add(egui::TextEdit::singleline(&mut mask.name).desired_width(ui.available_width()));
    if edit.lost_focus() {
        commit(out, tr("Rename mask"));
    }
    if ui
        .checkbox(
            &mut mask.adjustments.protect_grading,
            tr("Protect from color grading"),
        )
        .on_hover_text(tr(
            "Use mask opacity to reduce the global Shadows, Midtones and Highlights color wheels.",
        ))
        .changed()
    {
        if let Some(base) = &mut mask.base_adjustments {
            base.protect_grading = mask.adjustments.protect_grading;
        }
        commit(out, tr("Protect from color grading"));
    }
    if idx > 0 {
        add_reference(ui, masks, idx, out);
    }
    for (n, sub) in masks[idx].sub_masks.iter().enumerate() {
        let SubMask::Linked { mask_id, op } = sub else {
            continue;
        };
        if let Some(source) = mask_index(masks, mask_id).filter(|s| *s < idx) {
            let peer = &masks[source];
            if ui
                .link(tr_format!(
                    "Component {0} · {1} · {2}",
                    n + 1,
                    tr(op.label()),
                    peer.name
                ))
                .clicked()
            {
                state.selected_mask = Some(source);
                state.active_submask = 0;
                *tool = ActiveCanvasTool::PanZoom;
                if overlays.selected_mask_overlay.is_some() {
                    overlays.selected_mask_overlay = Some(source);
                    out.overlays_changed = true;
                }
                return true;
            }
            if !peer.enabled {
                ui.small(tr("Enable the source mask to restore this link."));
            }
        } else {
            ui.small(tr(
                "Source unavailable. Remove this component or restore its source.",
            ));
        }
    }
    false
}

fn add_reference(ui: &mut Ui, masks: &mut [LocalMask], idx: usize, out: &mut DevelopPanelOutput) {
    let mut choice = None;
    ui.menu_button(tr("Combine with earlier mask"), |ui| {
        for source in &masks[..idx] {
            if mask_index(masks, &source.id).is_none() {
                continue;
            }
            ui.menu_button(&source.name, |ui| {
                for op in [
                    MaskCombineOp::Add,
                    MaskCombineOp::Subtract,
                    MaskCombineOp::Intersect,
                ] {
                    if ui.button(tr(op.label())).clicked() {
                        choice = Some(SubMask::Linked {
                            mask_id: source.id.clone(),
                            op,
                        });
                        ui.close();
                    }
                }
            });
        }
    });
    if let Some(sub) = choice {
        masks[idx].sub_masks.push(sub);
        commit(out, tr("Link mask component"));
    }
}
