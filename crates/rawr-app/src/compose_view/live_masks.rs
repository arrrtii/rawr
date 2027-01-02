//! Develop coverage is cached once per source and base revision. History stores
//! both the link and its last known pixels, so undo can restore either form.
use super::{ComposeViewOutput, ComposeWorkspaceState};
use crate::i18n::tr;
use egui::Ui;
use rawr_core::{ComposeLayerMask, LocalMask, mask_dependencies, mask_index};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LiveMaskRequest {
    Attach {
        source: String,
        layer: String,
        link: bool,
        revision: u64,
    },
    Edit(String),
    CancelCapture,
}

#[derive(Default)]
pub(crate) struct LiveMasks {
    revision: u64,
    sources: Vec<(String, String)>,
    // None marks an attempted capture. Failure/cancellation must not trigger
    // an automatic retry every frame.
    pixels: HashMap<String, Option<ComposeLayerMask>>,
    busy: bool,
    pub(crate) capturing: bool,
}

impl ComposeWorkspaceState {
    pub(crate) fn sync_live_masks(&mut self, masks: &[LocalMask], busy: bool) -> Option<String> {
        let state = &mut self.live_masks;
        state.capturing &= busy;
        state.busy = busy;
        if state.revision != self.base_revision {
            state.revision = self.base_revision;
            state.pixels.clear();
            state.sources = masks
                .iter()
                .enumerate()
                .filter(|(i, m)| {
                    mask_index(masks, &m.id) == Some(*i)
                        && mask_dependencies(masks, *i)
                            .is_some_and(|deps| deps.into_iter().all(|i| !masks[i].ai_stale))
                })
                .map(|(_, m)| (m.id.clone(), m.name.clone()))
                .collect();
        }
        let mut next = None;
        for layer in &mut self.doc.layers {
            let Some(mask) = &mut layer.mask else {
                continue;
            };
            let Some(id) = &mask.develop_id else { continue };
            match state.pixels.get(id) {
                Some(Some(new)) if !Arc::ptr_eq(&mask.alpha_r8, &new.alpha_r8) => {
                    mask.width = new.width;
                    mask.height = new.height;
                    mask.alpha_r8 = new.alpha_r8.clone();
                    self.dirty = true;
                    self.tex_dirty = true;
                    self.doc_revision = self.doc_revision.saturating_add(1);
                }
                None if !busy
                    && next.is_none()
                    && state.sources.iter().any(|(key, _)| key == id) =>
                {
                    state.pixels.insert(id.clone(), None);
                    state.busy = true;
                    next = Some(id.clone());
                }
                _ => {}
            }
        }
        next
    }

    pub(crate) fn accept_live_mask(
        &mut self,
        id: String,
        mut mask: ComposeLayerMask,
        request: Option<LiveMaskRequest>,
    ) {
        self.live_masks
            .pixels
            .insert(id.clone(), Some(mask.clone()));
        if let Some(LiveMaskRequest::Attach {
            layer,
            link,
            revision,
            ..
        }) = request
        {
            if self.doc_revision != revision {
                self.status_note =
                    Some(tr("Layer changed during capture. Select the mask again.").into());
                return;
            }
            mask.develop_id = link.then_some(id);
            self.edit_mask_mode = false;
            self.attach_mask_to_layer(&layer, mask);
        }
    }

    pub(super) fn render_live_mask(
        &mut self,
        ui: &mut Ui,
        index: usize,
        out: &mut ComposeViewOutput,
    ) {
        let layer = &self.doc.layers[index];
        let live = &mut self.live_masks;
        if live.capturing {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.small(tr("Updating mask..."));
                if ui.small_button(tr("Cancel")).clicked() {
                    out.request_live_mask = Some(LiveMaskRequest::CancelCapture);
                }
            });
        }
        let mut detach = false;
        if let Some(id) = layer.mask.as_ref().and_then(|m| m.develop_id.as_ref()) {
            ui.horizontal_wrapped(|ui| {
                if let Some((_, name)) = live.sources.iter().find(|(key, _)| key == id) {
                    if ui
                        .link(tr_format!("Live · {0}", name))
                        .on_hover_text(tr("Edit source in Develop"))
                        .clicked()
                    {
                        out.request_live_mask = Some(LiveMaskRequest::Edit(id.clone()));
                    }
                    if matches!(live.pixels.get(id), Some(None))
                        && !live.busy
                        && ui.small_button(tr("Retry")).clicked()
                    {
                        live.pixels.remove(id);
                    }
                } else {
                    ui.small(tr("Missing or stale source. Showing last saved mask."));
                }
                detach = ui.small_button(tr("Detach")).clicked();
            });
            ui.small(tr("Painting here creates an independent mask."));
        }
        if !live.sources.is_empty() {
            ui.add_enabled_ui(!live.busy, |ui| {
                ui.menu_button(tr("Use Develop mask"), |ui| {
                    for (id, name) in &live.sources {
                        ui.menu_button(name, |ui| {
                            for (label, link) in
                                [(tr("Link live"), true), (tr("Copy preview"), false)]
                            {
                                if ui.button(label).clicked() {
                                    out.request_live_mask = Some(LiveMaskRequest::Attach {
                                        source: id.clone(),
                                        layer: layer.id.clone(),
                                        link,
                                        revision: self.doc_revision,
                                    });
                                    ui.close();
                                }
                            }
                        });
                    }
                });
            });
        }
        if detach {
            self.commit_pending_undo();
            if let Some(mask) = &mut self.doc.layers[index].mask {
                mask.develop_id = None;
                self.push_history_entry(tr("Detach Develop mask"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refresh_preserves_layer_settings_and_paint_detaches_without_mutating_history() {
        let mut view = ComposeWorkspaceState::new();
        view.set_base_rgba8(2, 1, vec![255; 8], None, 1);
        let source = LocalMask::default();
        let id = source.id.clone();
        let mut mask = ComposeLayerMask::solid(1, 1, 50);
        mask.develop_id = Some(id.clone());
        mask.inverted = true;
        mask.feather_px = 2.;
        view.doc.layers[0].mask = Some(mask);
        view.reset_history("linked");
        assert_eq!(
            view.sync_live_masks(std::slice::from_ref(&source), false),
            Some(id.clone())
        );
        view.accept_live_mask(id, ComposeLayerMask::new(2, 1, vec![0, 255]), None);
        assert!(
            view.sync_live_masks(std::slice::from_ref(&source), false)
                .is_none()
        );
        let target = view.doc.layers[0].mask.as_mut().unwrap();
        assert_eq!(target.feather_px, 2.);
        assert!(target.inverted);
        target.alpha_mut()[0] = 77;
        assert!(target.develop_id.is_none());
        view.push_history_entry("paint");
        assert!(view.undo());
        view.sync_live_masks(&[source], false);
        assert_eq!(
            &**view.doc.layers[0].mask.as_ref().unwrap().alpha_r8,
            &[0, 255]
        );
    }
}
