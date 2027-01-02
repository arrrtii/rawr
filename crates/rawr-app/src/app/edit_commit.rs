//! Committed Develop edits update history and the active sidecar together.
//! Brush strokes and depth selections share the background writer.
use super::RawrApp;
use egui::Context;

impl RawrApp {
    pub(super) fn commit(&mut self) {
        if self.stage_recipe_change(None, true) {
            self.persist();
        }
    }

    pub(super) fn commit_with_label(&mut self, label: impl Into<String>) {
        if self.stage_recipe_change(Some(label.into()), true) {
            self.persist();
        }
    }

    pub(super) fn commit_with_label_preserving_preset(&mut self, label: impl Into<String>) {
        if self.stage_recipe_change(Some(label.into()), false) {
            self.persist();
        }
    }

    fn stage_recipe_change(&mut self, label: Option<String>, clear_preset_base: bool) -> bool {
        if self.sidecar.active_recipe() == &self.recipe {
            return false;
        }
        let label = label.unwrap_or_else(|| {
            rawr_core::describe_recipe_change(self.sidecar.active_recipe(), &self.recipe)
        });
        if let Some(report) = &mut self.develop_state.inspection {
            report.stale = true;
        }
        if self.sidecar.active_recipe().geometry != self.recipe.geometry {
            for mask in &mut self.recipe.masks {
                if mask.has_ai_source() {
                    mask.ai_stale = true;
                }
            }
        }
        if clear_preset_base {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
        }
        self.push_history_with_label(self.recipe.clone(), label);
        self.sidecar.active_recipe_mut().clone_from(&self.recipe);
        self.sidecar_dirty = true;
        self.bump_compose_base_revision();
        self.sync_history_branches_after_edit();
        true
    }

    pub(super) fn commit_interactive_mask(&mut self, ctx: &Context, label: Option<&str>) {
        if !self.stage_recipe_change(label.map(str::to_owned), true) {
            return;
        }
        self.queue_mask_save(ctx);
    }

    pub(super) fn jump_to_history(&mut self, idx: usize) {
        if let Some(r) = self.history.jump_to(idx) {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
            self.recipe = r.clone();
            self.sidecar.active_recipe_mut().clone_from(r);
            self.sidecar_dirty = true;
            self.reset_tool();
            self.gpu_dirty = true;
            self.bump_compose_base_revision();
            self.sync_history_branches_after_edit();
            self.persist();
        }
    }

    pub(super) fn undo_redo(&mut self, redo: bool) {
        let recipe = if redo {
            self.history.redo()
        } else {
            self.history.undo()
        };
        if let Some(recipe) = recipe {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
            self.recipe.clone_from(recipe);
            self.sidecar.active_recipe_mut().clone_from(recipe);
            self.sidecar_dirty = true;
            self.reset_tool();
            self.gpu_dirty = true;
            self.bump_compose_base_revision();
            self.sync_history_branches_after_edit();
            self.persist();
        }
    }
}
