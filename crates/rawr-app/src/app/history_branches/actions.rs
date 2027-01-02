//! Mutation actions and Develop sidecar/history synchronization for History Branches.

use super::super::{RawrApp, types::MAX_HISTORY_ENTRIES};
use super::model::{NodeKind, SidecarLink};
use super::recipe_diff::{AdjustmentKey, copy_selected_adjustments};
use super::resolve_base_target;
use super::selective_undo::{SelectiveUndoPolicy, plan_selective_undo};
use super::store::{self, now_unix_secs};
use super::ui::{CompareTarget, UiAction};
use crate::i18n::tr;
use egui::Context;
use rawr_core::EditRecipe;
use std::collections::HashSet;

impl RawrApp {
    pub(super) fn handle_history_branch_action(&mut self, action: UiAction, ctx: &Context) {
        match action {
            UiAction::None => {}
            UiAction::Close => self.history_branches.cancel(),
            UiAction::DismissError => self.history_branches.error = None,
            UiAction::DismissStatus => self.history_branches.status = None,
            UiAction::RetrySaveStore => {
                if self.save_history_branches_store().is_ok() {
                    self.history_branches.error = None;
                    self.history_branches.status = Some(tr("Saved history branches.").to_owned());
                }
            }
            UiAction::QuarantineCorruptStore(path) => {
                let dir = self.history_branches_dir();
                match store::quarantine_corrupt_store(&dir, &path) {
                    Ok(backup) => {
                        self.history_branches.corrupt_notice = None;
                        self.history_branches.error = None;
                        let saved = self.save_history_branches_store().is_ok();
                        self.history_branches.status = Some(match backup {
                            Some(b) if saved => tr_format!(
                                "Backed up damaged store to {0} and saved fresh history branches.",
                                b.file_name().unwrap_or_default().to_string_lossy()
                            ),
                            Some(b) => tr_format!(
                                "Backed up damaged store to {0}.",
                                b.file_name().unwrap_or_default().to_string_lossy()
                            ),
                            None => tr("Cleared damaged history store.").to_owned(),
                        });
                    }
                    Err(err) => self.history_branches.error = Some(err),
                }
            }
            UiAction::SwitchBranch(branch_id) => self.switch_to_history_branch(&branch_id, ctx),
            UiAction::JumpToNode(node_id) => self.jump_to_history_branch_node(node_id, ctx),
            UiAction::CreateBranch {
                from_node_id,
                name,
                notes,
                link_virtual_copy,
            } => {
                self.create_named_history_branch(
                    from_node_id,
                    &name,
                    &notes,
                    link_virtual_copy,
                    ctx,
                );
            }
            UiAction::RenameBranch { branch_id, name } => {
                self.rename_history_branch(&branch_id, &name);
            }
            UiAction::DeleteBranch(branch_id) => self.delete_history_branch(&branch_id, ctx),
            UiAction::LinkBranchToVirtualCopy(branch_id) => {
                self.link_branch_to_virtual_copy(&branch_id);
            }
            UiAction::SaveNodeAsSnapshot { node_id, name } => {
                self.save_history_node_as_snapshot(node_id, &name);
            }
            UiAction::ImportSnapshotAsBranch(snap_id) => {
                self.import_sidecar_snapshot_as_branch(&snap_id, ctx);
            }
            UiAction::ApplyCopyAdjustments {
                source,
                dest_branch_id,
                keys,
            } => self.apply_copy_between_branches(&source, &dest_branch_id, &keys, ctx),
            UiAction::ApplySelectiveUndo {
                target_node_id,
                policy,
                keys,
                new_branch_name,
            } => self.apply_selective_undo_action(
                target_node_id,
                policy,
                &keys,
                new_branch_name.as_deref(),
                ctx,
            ),
        }
    }

    pub(super) fn switch_to_history_branch(&mut self, branch_id: &str, ctx: &Context) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let Some(branch_name) = store.branch(branch_id).map(|b| b.name.clone()) else {
            self.history_branches.error = Some(tr("Branch not found.").to_owned());
            return;
        };
        let prev_active = store.active_branch_id.clone();
        store.active_branch_id = branch_id.to_owned();
        if let Err(err) = self.apply_active_branch_to_develop() {
            if let Some(s) = self.history_branches.store.as_mut() {
                s.active_branch_id = prev_active;
            }
            self.history_branches.error = Some(err);
            return;
        }
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status =
                Some(tr_format!("Switched to branch \"{0}\".", branch_name));
        }
        ctx.request_repaint();
    }

    pub(super) fn jump_to_history_branch_node(&mut self, node_id: u64, ctx: &Context) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let active_id = store.active_branch_id.clone();
        let target_branch_id = if store
            .branch(&active_id)
            .is_some_and(|b| store.is_ancestor(node_id, b.tip_node_id()))
        {
            active_id
        } else if let Some(owner) = store
            .branches
            .iter()
            .find(|b| store.is_ancestor(node_id, b.tip_node_id()))
            .map(|b| b.id.clone())
        {
            owner
        } else {
            self.history_branches.error =
                Some(tr("Selected step could not be activated.").to_owned());
            return;
        };

        let snapshot = store.clone();
        store.active_branch_id = target_branch_id.clone();
        if let Err(err) = store.jump_branch_to_node(&target_branch_id, node_id, now_unix_secs()) {
            *store = snapshot;
            self.history_branches.error = Some(err);
            return;
        }
        let label = store
            .node(node_id)
            .map(|n| n.label.clone())
            .unwrap_or_default();
        if let Err(err) = self.apply_active_branch_to_develop() {
            if let Some(s) = self.history_branches.store.as_mut() {
                *s = snapshot;
            }
            self.history_branches.error = Some(err);
            return;
        }
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status = Some(tr_format!("Activated step \"{0}\".", label));
        }
        ctx.request_repaint();
    }

    pub(super) fn create_named_history_branch(
        &mut self,
        from_node_id: u64,
        name: &str,
        notes: &str,
        link_virtual_copy: bool,
        ctx: &Context,
    ) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let Some(fork_recipe) = store.node(from_node_id).map(|n| n.recipe.clone()) else {
            self.history_branches.error = Some(tr("Selected step no longer exists.").to_owned());
            return;
        };

        let prev_sidecar = self.sidecar.clone();
        let prev_store = store.clone();
        let link = if link_virtual_copy {
            let vc_id = self.create_sidecar_virtual_copy_with_recipe(name.trim(), fork_recipe);
            SidecarLink::VirtualCopy(vc_id)
        } else {
            SidecarLink::None
        };

        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let new_branch_id =
            match store.fork_branch(from_node_id, name, link, notes, now_unix_secs()) {
                Ok(id) => id,
                Err(err) => {
                    self.sidecar = prev_sidecar;
                    self.history_branches.error = Some(err);
                    return;
                }
            };
        let prev_active_id = prev_store.active_branch_id.clone();
        store.active_branch_id = new_branch_id.clone();

        if let Err(err) = self.apply_active_branch_to_develop() {
            self.sidecar = prev_sidecar;
            if let Some(s) = self.history_branches.store.as_mut() {
                *s = prev_store;
            }
            self.history_branches.error = Some(err);
            return;
        }

        self.history_branches.draft.compare_left = Some(CompareTarget::BranchHead(prev_active_id));
        self.history_branches.draft.compare_right = Some(CompareTarget::BranchHead(new_branch_id));
        self.history_branches.draft.selected_node_id = Some(from_node_id);
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status = Some(tr_format!(
                "Created and switched to branch \"{0}\".",
                name.trim()
            ));
        }
        ctx.request_repaint();
    }

    pub(super) fn rename_history_branch(&mut self, branch_id: &str, name: &str) {
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let prev_store = store.clone();
        if let Err(err) = store.rename_branch(branch_id, name, now_unix_secs()) {
            self.history_branches.error = Some(err);
            return;
        }
        let vc_link = store.branch(branch_id).map(|b| b.sidecar_link.clone());
        if let Some(SidecarLink::VirtualCopy(vc_id)) = vc_link
            && let Some(vc) = self
                .sidecar
                .virtual_copies
                .iter_mut()
                .find(|v| v.id == vc_id)
        {
            let prev_name = std::mem::replace(&mut vc.name, name.trim().to_owned());
            self.sidecar_dirty = true;
            if let Err(err) = self.try_persist() {
                if let Some(vc) = self
                    .sidecar
                    .virtual_copies
                    .iter_mut()
                    .find(|v| v.id == vc_id)
                {
                    vc.name = prev_name;
                }
                if let Some(s) = self.history_branches.store.as_mut() {
                    *s = prev_store;
                }
                self.history_branches.error = Some(err);
                return;
            }
        }
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status =
                Some(tr_format!("Renamed branch to \"{0}\".", name.trim()));
        }
    }

    pub(super) fn delete_history_branch(&mut self, branch_id: &str, ctx: &Context) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let was_active = store.active_branch_id == branch_id;
        let deleted_name = store
            .branch(branch_id)
            .map(|b| b.name.clone())
            .unwrap_or_default();
        let snapshot = store.clone();
        if let Err(err) = store.delete_branch(branch_id) {
            self.history_branches.error = Some(err);
            return;
        }
        if was_active && let Err(err) = self.apply_active_branch_to_develop() {
            if let Some(s) = self.history_branches.store.as_mut() {
                *s = snapshot;
            }
            self.history_branches.error = Some(err);
            return;
        }
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status =
                Some(tr_format!("Deleted branch \"{0}\".", deleted_name));
        }
        ctx.request_repaint();
    }

    pub(super) fn link_branch_to_virtual_copy(&mut self, branch_id: &str) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some((name, recipe, is_active)) = self.history_branches.store.as_ref().and_then(|s| {
            let b = s.branch(branch_id)?;
            let n = s.node(b.head_node_id)?;
            Some((
                b.name.clone(),
                n.recipe.clone(),
                s.active_branch_id == branch_id,
            ))
        }) else {
            return;
        };
        let prev_sidecar = self.sidecar.clone();
        let vc_id = self.create_sidecar_virtual_copy_with_recipe(&name, recipe);
        if is_active {
            self.sidecar.active_copy_id = Some(vc_id.clone());
        }
        self.sidecar_dirty = true;
        if let Err(err) = self.try_persist() {
            self.sidecar = prev_sidecar;
            self.history_branches.error = Some(err);
            return;
        }
        if let Some(store) = self.history_branches.store.as_mut()
            && let Some(b) = store.branch_mut(branch_id)
        {
            b.sidecar_link = SidecarLink::VirtualCopy(vc_id);
            b.updated_unix = now_unix_secs();
        }
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status = Some(tr_format!(
                "Linked branch \"{0}\" to a Sidecar Virtual Copy.",
                name
            ));
        }
    }

    pub(super) fn save_history_node_as_snapshot(&mut self, node_id: u64, name: &str) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some(recipe) = self
            .history_branches
            .store
            .as_ref()
            .and_then(|s| s.node(node_id))
            .map(|n| n.recipe.clone())
        else {
            return;
        };
        let now = now_unix_secs();
        let snap = rawr_core::Snapshot {
            id: format!("snap_{}_{}", now, self.sidecar.snapshots.len() + 1),
            name: name.trim().to_owned(),
            created_unix: now,
            recipe,
        };
        let prev_sidecar = self.sidecar.clone();
        if let Some(vc_id) = &self.sidecar.active_copy_id
            && let Some(vc) = self
                .sidecar
                .virtual_copies
                .iter_mut()
                .find(|v| &v.id == vc_id)
        {
            vc.snapshots.push(snap);
        } else {
            self.sidecar.snapshots.push(snap);
        }
        self.sidecar_dirty = true;
        if let Err(err) = self.try_persist() {
            self.sidecar = prev_sidecar;
            self.history_branches.error = Some(err);
            return;
        }
        self.history_branches.error = None;
        self.history_branches.status =
            Some(tr_format!("Saved sidecar snapshot \"{0}\".", name.trim()));
    }

    pub(super) fn import_sidecar_snapshot_as_branch(&mut self, snap_id: &str, ctx: &Context) {
        let Some(snap) = self
            .sidecar
            .active_snapshots()
            .iter()
            .find(|s| s.id == snap_id)
            .cloned()
        else {
            return;
        };
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        match store.import_snapshot_as_branch(&snap, now_unix_secs()) {
            Ok(branch_id) => {
                self.history_branches.bump_store_revision();
                self.history_branches.draft.compare_right =
                    Some(CompareTarget::BranchHead(branch_id));
                if self.save_history_branches_store().is_ok() {
                    self.history_branches.error = None;
                    self.history_branches.status = Some(tr_format!(
                        "Imported snapshot \"{0}\" as a branch.",
                        snap.name
                    ));
                }
                ctx.request_repaint();
            }
            Err(err) => self.history_branches.error = Some(err),
        }
    }

    pub(super) fn apply_copy_between_branches(
        &mut self,
        source: &CompareTarget,
        dest_branch_id: &str,
        keys: &HashSet<AdjustmentKey>,
        ctx: &Context,
    ) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        if keys.is_empty() {
            self.history_branches.error =
                Some(tr("Select at least one adjustment to copy.").to_owned());
            return;
        }
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let Some((src_recipe, src_label)) = resolve_base_target(store, Some(source)) else {
            self.history_branches.error = Some(tr("Source branch or step not found.").to_owned());
            return;
        };
        let Some((dst_name, dst_recipe, dst_link)) = store.branch(dest_branch_id).and_then(|b| {
            store
                .node(b.head_node_id)
                .map(|n| (b.name.clone(), n.recipe.clone(), b.sidecar_link.clone()))
        }) else {
            self.history_branches.error = Some(tr("Destination branch not found.").to_owned());
            return;
        };

        let merged = copy_selected_adjustments(&src_recipe, &dst_recipe, keys);
        if merged == dst_recipe {
            self.history_branches.status =
                Some(tr("Destination branch already matches the selected adjustments.").to_owned());
            return;
        }

        let label = tr_format!("Copy {0} adjustment(s) from {1}", keys.len(), src_label);
        let prev_store = store.clone();
        let prev_sidecar = self.sidecar.clone();
        let new_node_id = match store.append_node(
            dest_branch_id,
            &label,
            merged.clone(),
            NodeKind::MergedAdjustments,
            now_unix_secs(),
        ) {
            Ok(id) => id,
            Err(err) => {
                self.history_branches.error = Some(err);
                return;
            }
        };

        let is_active_dest = store.active_branch_id == dest_branch_id;
        let persist_res = if is_active_dest {
            self.apply_active_branch_to_develop()
        } else {
            self.sync_linked_sidecar_for_non_active_branch(&dst_link, &merged)
        };
        if let Err(err) = persist_res {
            self.sidecar = prev_sidecar;
            if let Some(s) = self.history_branches.store.as_mut() {
                *s = prev_store;
            }
            self.history_branches.error = Some(err);
            return;
        }

        self.history_branches.draft.selected_node_id = Some(new_node_id);
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status = Some(tr_format!(
                "Copied {0} adjustment(s) from \"{1}\" into \"{2}\".",
                keys.len(),
                src_label,
                dst_name
            ));
        }
        ctx.request_repaint();
    }

    pub(super) fn apply_selective_undo_action(
        &mut self,
        target_node_id: u64,
        policy: SelectiveUndoPolicy,
        keys: &HashSet<AdjustmentKey>,
        new_branch_name: Option<&str>,
        ctx: &Context,
    ) {
        if let Some(reason) = self.history_branches_apply_blocked_reason() {
            self.history_branches.error = Some(reason);
            return;
        }
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let active_id = store.active_branch_id.clone();
        let Some(active_head) = store.active_branch().map(|b| b.head_node_id) else {
            return;
        };
        let plan = {
            let lineage = store.lineage_nodes(active_head);
            match plan_selective_undo(&lineage, target_node_id, policy, Some(keys)) {
                Ok(p) => p,
                Err(err) => {
                    self.history_branches.error = Some(err);
                    return;
                }
            }
        };
        if store
            .node(active_head)
            .is_some_and(|h| h.recipe == plan.proposed_recipe)
        {
            self.history_branches.status =
                Some(tr("Selected undo items produced no change to the current edit.").to_owned());
            return;
        }

        let prev_store = store.clone();
        let prev_sidecar = self.sidecar.clone();
        let label = tr_format!("Selective Undo: {0}", plan.step_label);
        let now = now_unix_secs();

        let (target_branch_id, status_msg) = if let Some(bname) = new_branch_name {
            match store.fork_branch(
                active_head,
                bname,
                SidecarLink::None,
                &tr_format!("Selectively undid \"{0}\"", plan.step_label),
                now,
            ) {
                Ok(bid) => {
                    store.active_branch_id = bid.clone();
                    (
                        bid,
                        tr_format!(
                            "Created branch \"{0}\" without \"{1}\" ({2} later edit(s) retained).",
                            bname.trim(),
                            plan.step_label,
                            plan.later_step_count
                        ),
                    )
                }
                Err(err) => {
                    self.history_branches.error = Some(err);
                    return;
                }
            }
        } else {
            (
                active_id,
                tr_format!(
                    "Selectively undid \"{0}\" while retaining {1} later edit(s).",
                    plan.step_label,
                    plan.later_step_count
                ),
            )
        };

        let new_node_id = match store.append_node(
            &target_branch_id,
            &label,
            plan.proposed_recipe,
            NodeKind::SelectiveUndo,
            now,
        ) {
            Ok(id) => id,
            Err(err) => {
                *store = prev_store;
                self.history_branches.error = Some(err);
                return;
            }
        };

        if let Err(err) = self.apply_active_branch_to_develop() {
            self.sidecar = prev_sidecar;
            if let Some(s) = self.history_branches.store.as_mut() {
                *s = prev_store;
            }
            self.history_branches.error = Some(err);
            return;
        }

        self.history_branches.draft.selected_node_id = Some(new_node_id);
        self.history_branches.bump_store_revision();
        if self.save_history_branches_store().is_ok() {
            self.history_branches.error = None;
            self.history_branches.status = Some(status_msg);
        }
        ctx.request_repaint();
    }

    /// Synchronizes Develop's active `recipe`, `sidecar`, `history`, and `history_labels`
    /// with the currently active branch head, persisting `.rawr.json` cleanly when file-backed.
    fn apply_active_branch_to_develop(&mut self) -> Result<(), String> {
        let Some(store) = self.history_branches.store.as_ref() else {
            return Ok(());
        };
        let Some(branch) = store.active_branch() else {
            return Err(tr("Active branch not found.").to_owned());
        };
        let Some(head_node) = store.node(branch.head_node_id) else {
            return Err(tr("Active branch head step not found.").to_owned());
        };

        let next_recipe = head_node.recipe.clone();
        let link = branch.sidecar_link.clone();
        let chain_nodes: Option<(Vec<(EditRecipe, String)>, usize)> =
            store.branch_full_chain_ids(&branch.id).map(|(ids, hidx)| {
                let items = ids
                    .into_iter()
                    .filter_map(|id| store.node(id).map(|n| (n.recipe.clone(), n.label.clone())))
                    .collect();
                (items, hidx)
            });

        let prev_sidecar = self.sidecar.clone();
        let prev_recipe = self.recipe.clone();

        let mut broken_vc_link = false;
        match &link {
            SidecarLink::Master => {
                self.sidecar.active_copy_id = None;
                self.sidecar.master = next_recipe.clone();
            }
            SidecarLink::VirtualCopy(vc_id) => {
                if let Some(vc) = self
                    .sidecar
                    .virtual_copies
                    .iter_mut()
                    .find(|v| &v.id == vc_id)
                {
                    self.sidecar.active_copy_id = Some(vc_id.clone());
                    vc.recipe = next_recipe.clone();
                } else {
                    broken_vc_link = true;
                    self.sidecar.active_recipe_mut().clone_from(&next_recipe);
                }
            }
            SidecarLink::None => {
                self.sidecar.active_recipe_mut().clone_from(&next_recipe);
            }
        }
        self.sidecar_dirty = true;

        if self.selected.is_some()
            && let Err(err) = self.try_persist()
        {
            self.sidecar = prev_sidecar;
            self.recipe = prev_recipe;
            return Err(err);
        }

        if broken_vc_link
            && let Some(s) = self.history_branches.store.as_mut()
            && let Some(b) = s.branch_mut(&s.active_branch_id.clone())
        {
            b.sidecar_link = SidecarLink::None;
        }

        self.clear_active_preset();
        self.recipe = next_recipe;
        self.reset_tool();
        self.gpu_dirty = true;
        self.bump_compose_base_revision();

        if let Some((items, head_idx)) = chain_nodes {
            self.rebuild_develop_history_from_chain(&items, head_idx);
        }
        Ok(())
    }

    fn sync_linked_sidecar_for_non_active_branch(
        &mut self,
        link: &SidecarLink,
        recipe: &EditRecipe,
    ) -> Result<(), String> {
        let mut updated = false;
        match link {
            SidecarLink::Master => {
                self.sidecar.master = recipe.clone();
                updated = true;
            }
            SidecarLink::VirtualCopy(vc_id) => {
                if let Some(vc) = self
                    .sidecar
                    .virtual_copies
                    .iter_mut()
                    .find(|v| &v.id == vc_id)
                {
                    vc.recipe = recipe.clone();
                    updated = true;
                }
            }
            SidecarLink::None => {}
        }
        if updated {
            self.sidecar_dirty = true;
            if self.selected.is_some() {
                self.try_persist()?;
            }
        }
        Ok(())
    }

    fn create_sidecar_virtual_copy_with_recipe(
        &mut self,
        name: &str,
        recipe: EditRecipe,
    ) -> String {
        let mut idx = self.sidecar.virtual_copies.len() + 1;
        let id = loop {
            let cand = format!("vc_{idx}");
            if !self.sidecar.virtual_copies.iter().any(|v| v.id == cand) {
                break cand;
            }
            idx += 1;
        };
        self.sidecar.virtual_copies.push(rawr_core::VirtualCopy {
            id: id.clone(),
            name: name.to_owned(),
            recipe,
            snapshots: Vec::new(),
        });
        id
    }

    fn rebuild_develop_history_from_chain(
        &mut self,
        items: &[(EditRecipe, String)],
        head_idx: usize,
    ) {
        let Some((first_recipe, first_label)) = items.first() else {
            return;
        };
        self.history.reset(first_recipe.clone());
        self.history_labels.clear();
        self.history_labels.push(first_label.clone());

        let mut target_cursor = 0usize;
        for (idx, (recipe, label)) in items.iter().enumerate().skip(1) {
            if self.history.current() != recipe {
                self.history.push(recipe.clone());
                self.history_labels.push(label.clone());
                if self.history_labels.len() > MAX_HISTORY_ENTRIES {
                    let overflow = self.history_labels.len() - MAX_HISTORY_ENTRIES;
                    self.history_labels.drain(0..overflow);
                }
            }
            if idx <= head_idx {
                target_cursor = self.history.entries().len().saturating_sub(1);
            }
        }
        if target_cursor != self.history.cursor() {
            let _ = self.history.jump_to(target_cursor);
        }
        debug_assert_eq!(self.history.entries().len(), self.history_labels.len());
    }
}
