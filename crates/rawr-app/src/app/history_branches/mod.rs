//! Visual History Branches and Selective Undo for RAWr Develop.
//!
//! Provides:
//! - Persistent named branching from any earlier edit step (stored safely per-photo under
//!   `data_dir/history_branches/` with optional stable links to Sidecar Master / Virtual Copies).
//! - Cancellable, stale-safe async GPU visual comparison between any two branches/steps
//!   (Split Wipe, Side-by-Side, A/B Toggle, synchronized Loupe, and live adjustment diff table).
//! - Granular copying of individual adjustments or entire Develop groups between branches.
//! - Selective undo of an earlier edit step while retaining subsequent edits, with transparent
//!   delta replay, conflict badges, live preview, and non-destructive commit/branching.
//!
//! Wiring hooks for `RawrApp`:
//! - Field: `history_branches: history_branches::HistoryBranches`
//! - Open / Render: `open_history_branches(&mut self, ctx)` and `show_history_branches(&mut self, ctx)`
//! - Modal lifecycle: `self.history_branches.is_open()` in `any_modal_open()`,
//!   `self.history_branches.cancel()` in `close_top_modal()`, `on_exit()`, and
//!   `cancel_active_photo_async_jobs()`
//! - Live branch recording hook: `self.sync_history_branches_after_edit()` after Develop
//!   commits (`stage_recipe_change`, `jump_to_history`, `undo_redo` in `edit_commit.rs`)

mod actions;
mod archive;
mod autosave;
mod comparison;
mod layout;
mod model;
mod preview;
mod recipe_diff;
mod recipe_format;
mod selective_undo;
mod session;
mod store;
#[cfg(test)]
mod tests;
mod ui;
mod ui_compare;
mod ui_graph;
mod ui_ops;

use super::RawrApp;
use crate::i18n::tr;
use egui::{Context, TextureHandle};
use layout::GraphLayout;
use model::PhotoBranchStore;
use preview::{DEFAULT_PREVIEW_EDGE, HIRES_PREVIEW_EDGE, PreviewWorker, recipe_fingerprint};
use rawr_core::EditRecipe;
use recipe_diff::{AdjustmentChange, AdjustmentKey, copy_selected_adjustments, diff_recipes};
use selective_undo::{SelectiveUndoPlan, SelectiveUndoPolicy, plan_selective_undo};
use std::collections::HashSet;
use std::path::PathBuf;
use store::{CorruptStoreNotice, PendingStoreLoad};
use ui::{CompareTarget, UiDraft, UiTab, UiView};

type PreviewInput = Option<(u64, EditRecipe)>;

struct CachedSelectivePlan {
    revision: u64,
    target_node_id: u64,
    policy: SelectiveUndoPolicy,
    selected_keys: HashSet<AdjustmentKey>,
    result: Result<SelectiveUndoPlan, String>,
}

/// Persistent History Branches & Selective Undo controller state owned by `RawrApp`.
#[derive(Default)]
pub(super) struct HistoryBranches {
    open: bool,
    loaded_key: Option<(u64, Option<PathBuf>)>,
    pending_load: Option<PendingStoreLoad>,
    store: Option<PhotoBranchStore>,
    store_revision: u64,
    layout_revision: u64,
    cached_layout: GraphLayout,
    corrupt_notice: Option<CorruptStoreNotice>,
    store_save_dirty: bool,
    writer: autosave::Writer,
    diff_inputs: Option<comparison::Inputs>,
    draft: UiDraft,
    preview_worker: Option<PreviewWorker>,
    preview_unavailable: Option<String>,
    preview_busy: bool,
    last_requested_pair: Option<(u64, u32, Option<u64>, Option<u64>)>,
    left_tex: Option<(u64, TextureHandle)>,
    right_tex: Option<(u64, TextureHandle)>,
    cached_compare_diff: Option<((u64, u64), Vec<AdjustmentChange>)>,
    cached_copy_diff: Option<((u64, u64), Vec<AdjustmentChange>)>,
    cached_selective_plan: Option<CachedSelectivePlan>,
    cached_selective_candidates: (u64, Vec<(u64, String, usize)>),
    error: Option<String>,
    status: Option<String>,
}

impl Drop for HistoryBranches {
    fn drop(&mut self) {
        self.stop_workers();
    }
}

impl HistoryBranches {
    pub(super) fn is_open(&self) -> bool {
        self.open
    }

    pub(super) fn has_unsaved_store(&self) -> bool {
        self.store_save_dirty || self.writer.is_running()
    }

    pub(super) fn discard_unsaved_store(&mut self) {
        self.writer.discard();
        self.clear_photo_session_cache();
        self.error = None;
    }

    pub(super) fn cancel(&mut self) {
        self.stop_workers();
        self.open = false;
    }

    fn stop_workers(&mut self) {
        self.diff_inputs = None;
        self.pending_load = None;
        if let Some(worker) = self.preview_worker.take() {
            worker.cancel();
        }
        self.preview_busy = false;
        self.last_requested_pair = None;
    }

    fn clear_photo_session_cache(&mut self) {
        self.stop_workers();
        self.loaded_key = None;
        self.store = None;
        self.corrupt_notice = None;
        self.store_save_dirty = false;
        self.preview_unavailable = None;
        self.left_tex = None;
        self.right_tex = None;
        self.cached_compare_diff = None;
        self.cached_copy_diff = None;
        self.cached_selective_plan = None;
        self.cached_selective_candidates = (0, Vec::new());
        self.cached_layout = GraphLayout::default();
        self.layout_revision = 0;
        self.draft = UiDraft::default();
    }

    fn bump_store_revision(&mut self) {
        self.store_revision = self.store_revision.wrapping_add(1).max(1);
        self.cached_compare_diff = None;
        self.cached_copy_diff = None;
        self.cached_selective_plan = None;
    }

    fn ensure_derived_caches(&mut self) {
        let Some(store) = self.store.as_ref() else {
            return;
        };
        if self.layout_revision != self.store_revision {
            self.cached_layout = store.build_graph_layout();
            self.layout_revision = self.store_revision;
        }
        if self.cached_selective_candidates.0 != self.store_revision {
            let candidates = store
                .active_branch()
                .map(|b| {
                    let lineage = store.lineage_nodes(b.head_node_id);
                    let len = lineage.len();
                    lineage
                        .into_iter()
                        .enumerate()
                        .skip(1)
                        .rev()
                        .map(|(idx, node)| (node.id, node.label.clone(), len - 1 - idx))
                        .collect()
                })
                .unwrap_or_default();
            self.cached_selective_candidates = (self.store_revision, candidates);
        }
        self.normalize_draft_defaults();
    }

    fn normalize_draft_defaults(&mut self) {
        let Some(store) = self.store.as_ref() else {
            return;
        };
        let active_id = store.active_branch_id.clone();
        let active_head = store.active_branch().map(|b| b.head_node_id);

        if self
            .draft
            .selected_node_id
            .is_none_or(|id| store.node(id).is_none())
        {
            self.draft.selected_node_id = active_head;
        }

        if self.draft.compare_right.is_none()
            || !target_valid(store, self.draft.compare_right.as_ref())
        {
            self.draft.compare_right = Some(CompareTarget::BranchHead(active_id.clone()));
        }
        if self.draft.compare_left.is_none()
            || !target_valid(store, self.draft.compare_left.as_ref())
        {
            let other = store
                .branches
                .iter()
                .find(|b| b.id != active_id)
                .map(|b| CompareTarget::BranchHead(b.id.clone()))
                .or_else(|| store.nodes.first().map(|root| CompareTarget::Node(root.id)))
                .unwrap_or_else(|| CompareTarget::BranchHead(active_id.clone()));
            self.draft.compare_left = Some(other);
        }

        if self
            .draft
            .copy_dest_branch_id
            .as_deref()
            .is_none_or(|id| store.branch(id).is_none())
        {
            self.draft.copy_dest_branch_id = Some(active_id);
        }
        if self.draft.copy_source.is_none() || !target_valid(store, self.draft.copy_source.as_ref())
        {
            let dest_id = self.draft.copy_dest_branch_id.as_deref();
            let other = store
                .branches
                .iter()
                .find(|b| Some(b.id.as_str()) != dest_id)
                .map(|b| CompareTarget::BranchHead(b.id.clone()))
                .or_else(|| store.nodes.first().map(|n| CompareTarget::Node(n.id)));
            self.draft.copy_source = other;
        }

        let valid_target = self.draft.selective_target_node_id.is_some_and(|tid| {
            self.cached_selective_candidates
                .1
                .iter()
                .any(|(id, _, _)| *id == tid)
        });
        if !valid_target {
            self.draft.selective_target_node_id = self
                .cached_selective_candidates
                .1
                .iter()
                .find(|(_, _, later)| *later > 0)
                .or_else(|| self.cached_selective_candidates.1.first())
                .map(|(id, _, _)| *id);
        }
    }

    fn ensure_selective_plan_cache(&mut self) {
        let Some(store) = self.store.as_ref() else {
            self.cached_selective_plan = None;
            return;
        };
        let Some(target_id) = self.draft.selective_target_node_id else {
            self.cached_selective_plan = None;
            return;
        };
        let Some(active_head) = store.active_branch().map(|b| b.head_node_id) else {
            self.cached_selective_plan = None;
            return;
        };

        if self.draft.selective_last_target != Some(target_id) {
            let lineage = store.lineage_nodes(active_head);
            if let Ok(initial) =
                plan_selective_undo(&lineage, target_id, self.draft.selective_policy, None)
            {
                self.draft.selective_selected_keys =
                    initial.items.iter().map(|i| i.key.clone()).collect();
            } else {
                self.draft.selective_selected_keys.clear();
            }
            self.draft.selective_last_target = Some(target_id);
        }

        let up_to_date = self.cached_selective_plan.as_ref().is_some_and(|c| {
            c.revision == self.store_revision
                && c.target_node_id == target_id
                && c.policy == self.draft.selective_policy
                && c.selected_keys == self.draft.selective_selected_keys
        });
        if up_to_date {
            return;
        }

        let lineage = store.lineage_nodes(active_head);
        let result = plan_selective_undo(
            &lineage,
            target_id,
            self.draft.selective_policy,
            Some(&self.draft.selective_selected_keys),
        );
        self.cached_selective_plan = Some(CachedSelectivePlan {
            revision: self.store_revision,
            target_node_id: target_id,
            policy: self.draft.selective_policy,
            selected_keys: self.draft.selective_selected_keys.clone(),
            result,
        });
    }

    fn resolve_target_recipe_and_label(
        &self,
        target: Option<&CompareTarget>,
    ) -> Option<(EditRecipe, String)> {
        let store = self.store.as_ref()?;
        match target? {
            CompareTarget::BranchHead(bid) => {
                let branch = store.branch(bid)?;
                let node = store.node(branch.head_node_id)?;
                Some((node.recipe.clone(), branch.name.clone()))
            }
            CompareTarget::Node(nid) => {
                let node = store.node(*nid)?;
                Some((node.recipe.clone(), node.label.clone()))
            }
            CompareTarget::ProposedSelectiveUndo => {
                let plan = self
                    .cached_selective_plan
                    .as_ref()
                    .and_then(|c| c.result.as_ref().ok())?;
                Some((
                    plan.proposed_recipe.clone(),
                    tr_format!("Without {0}", plan.step_label),
                ))
            }
            CompareTarget::ProposedCopy => {
                let dst_id = self.draft.copy_dest_branch_id.as_deref()?;
                let dst_branch = store.branch(dst_id)?;
                let dst_recipe = &store.node(dst_branch.head_node_id)?.recipe;
                let (src_recipe, _) = resolve_base_target(store, self.draft.copy_source.as_ref())?;
                let merged = copy_selected_adjustments(
                    &src_recipe,
                    dst_recipe,
                    &self.draft.copy_selected_keys,
                );
                Some((merged, tr_format!("{0} (Preview)", dst_branch.name)))
            }
        }
    }

    fn ensure_diff_caches(&mut self) -> (PreviewInput, PreviewInput) {
        let edge = if self.draft.compare_hires {
            HIRES_PREVIEW_EDGE
        } else {
            DEFAULT_PREVIEW_EDGE
        };
        let left_pair = self.resolve_target_recipe_and_label(self.draft.compare_left.as_ref());
        let right_pair = self.resolve_target_recipe_and_label(self.draft.compare_right.as_ref());

        let left_fp = left_pair.as_ref().map(|(r, _)| recipe_fingerprint(r, edge));
        let right_fp = right_pair
            .as_ref()
            .map(|(r, _)| recipe_fingerprint(r, edge));

        if let (Some((lr, _)), Some((rr, _)), Some(lf), Some(rf)) =
            (&left_pair, &right_pair, left_fp, right_fp)
            && self
                .cached_compare_diff
                .as_ref()
                .is_none_or(|(k, _)| *k != (lf, rf))
        {
            self.cached_compare_diff = Some(((lf, rf), diff_recipes(lr, rr)));
        }

        if let Some(store) = self.store.as_ref()
            && let Some(dst_id) = self.draft.copy_dest_branch_id.as_deref()
            && let Some(dst_branch) = store.branch(dst_id)
            && let Some(dst_node) = store.node(dst_branch.head_node_id)
            && let Some((src_recipe, _)) =
                resolve_base_target(store, self.draft.copy_source.as_ref())
        {
            let sf = recipe_fingerprint(&src_recipe, 0);
            let df = recipe_fingerprint(&dst_node.recipe, 0);
            if self
                .cached_copy_diff
                .as_ref()
                .is_none_or(|(k, _)| *k != (sf, df))
            {
                let diffs = diff_recipes(&dst_node.recipe, &src_recipe);
                if self.draft.copy_last_pair != Some((sf, df)) {
                    self.draft.copy_selected_keys = diffs.iter().map(|d| d.key.clone()).collect();
                    self.draft.copy_last_pair = Some((sf, df));
                }
                self.cached_copy_diff = Some(((sf, df), diffs));
            }
        } else {
            self.cached_copy_diff = None;
        }

        (
            left_pair.zip(left_fp).map(|((r, _), fp)| (fp, r)),
            right_pair.zip(right_fp).map(|((r, _), fp)| (fp, r)),
        )
    }
}

fn target_valid(store: &PhotoBranchStore, target: Option<&CompareTarget>) -> bool {
    match target {
        Some(CompareTarget::BranchHead(bid)) => store.branch(bid).is_some(),
        Some(CompareTarget::Node(nid)) => store.node(*nid).is_some(),
        Some(CompareTarget::ProposedCopy | CompareTarget::ProposedSelectiveUndo) => true,
        None => false,
    }
}

fn resolve_base_target(
    store: &PhotoBranchStore,
    target: Option<&CompareTarget>,
) -> Option<(EditRecipe, String)> {
    match target? {
        CompareTarget::BranchHead(bid) => {
            let b = store.branch(bid)?;
            let n = store.node(b.head_node_id)?;
            Some((n.recipe.clone(), b.name.clone()))
        }
        CompareTarget::Node(nid) => {
            let n = store.node(*nid)?;
            Some((n.recipe.clone(), n.label.clone()))
        }
        CompareTarget::ProposedCopy | CompareTarget::ProposedSelectiveUndo => None,
    }
}

impl RawrApp {
    pub(super) fn open_history_branches(&mut self, ctx: &Context) {
        if self.history_branches.open || self.any_modal_open() {
            return;
        }
        if self.selected.is_none() && self.decoded.is_none() {
            self.status_banner = Some(tr("Open a photo to view History Branches.").to_owned());
            return;
        }
        if self
            .selected
            .as_deref()
            .is_some_and(rawr_decode::is_video_file)
        {
            self.status_banner =
                Some(tr("History Branches apply to photos, not videos.").to_owned());
            return;
        }
        self.history_branches.open = true;
        self.history_branches.error = None;
        self.history_branches.status = None;
        self.ensure_history_branches_loaded(ctx);
        // A virtual copy can change while a previously loaded graph is closed.
        self.sync_history_branches_after_edit();
        ctx.request_repaint();
    }

    pub(super) fn show_history_branches(&mut self, ctx: &Context) {
        if !self.history_branches.open {
            if self.history_branches.preview_worker.is_some()
                || self.history_branches.pending_load.is_some()
            {
                self.history_branches.stop_workers();
            }
            return;
        }

        if self.selected.is_none() && self.decoded.is_none() {
            self.history_branches.cancel();
            return;
        }

        self.ensure_history_branches_loaded(ctx);
        if !self.poll_history_branch_loader(ctx) {
            return;
        }

        self.history_branches.ensure_derived_caches();
        self.history_branches.ensure_selective_plan_cache();
        self.poll_history_branch_previews(ctx);
        if self.history_branches.inputs_changed(self.decoded.is_some()) {
            let (left_job, right_job) = self.history_branches.ensure_diff_caches();
            if self.history_branches.draft.tab == UiTab::Compare {
                self.request_history_branch_previews(ctx, left_job, right_job);
            }
        }

        let photo_label = self
            .selected
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| tr("In-memory photo").to_owned());
        let is_file_backed = self.selected.is_some();
        let apply_blocked_reason = self.history_branches_apply_blocked_reason();
        let has_decoded_photo = self.decoded.is_some();

        let left_label = self
            .history_branches
            .target_label(self.history_branches.draft.compare_left.as_ref())
            .unwrap_or_else(|| tr("Select A").to_owned());
        let right_label = self
            .history_branches
            .target_label(self.history_branches.draft.compare_right.as_ref())
            .unwrap_or_else(|| tr("Select B").to_owned());
        let copy_source_label = self
            .history_branches
            .target_label(self.history_branches.draft.copy_source.as_ref())
            .unwrap_or_else(|| tr("Select source").to_owned());
        let copy_dest_label = self
            .history_branches
            .store
            .as_ref()
            .and_then(|s| {
                self.history_branches
                    .draft
                    .copy_dest_branch_id
                    .as_deref()
                    .and_then(|id| s.branch(id))
            })
            .map(|b| b.name.clone())
            .unwrap_or_else(|| tr("Select branch").to_owned());

        let hb = &mut self.history_branches;
        let Some(store) = hb.store.as_ref() else {
            return;
        };
        let compare_diffs = hb
            .cached_compare_diff
            .as_ref()
            .map(|(_, d)| d.as_slice())
            .unwrap_or(&[]);
        let copy_diffs = hb
            .cached_copy_diff
            .as_ref()
            .map(|(_, d)| d.as_slice())
            .unwrap_or(&[]);
        let (selective_plan, selective_error) = match hb.cached_selective_plan.as_ref() {
            Some(c) => match &c.result {
                Ok(plan) => (Some(plan), None),
                Err(err) => (None, Some(err.as_str())),
            },
            None => (None, None),
        };
        let view = UiView {
            photo_label: &photo_label,
            is_file_backed,
            store,
            layout: &hb.cached_layout,
            sidecar_snapshots: self.sidecar.active_snapshots(),
            left_label: &left_label,
            right_label: &right_label,
            left_tex: hb.left_tex.as_ref().map(|(_, t)| t),
            right_tex: hb.right_tex.as_ref().map(|(_, t)| t),
            preview_busy: hb.preview_busy,
            preview_error: hb.preview_unavailable.as_deref(),
            has_decoded_photo,
            compare_diffs,
            copy_diffs,
            copy_source_label: &copy_source_label,
            copy_dest_label: &copy_dest_label,
            selective_plan,
            selective_error,
            selective_candidates: &hb.cached_selective_candidates.1,
            apply_blocked_reason: apply_blocked_reason.as_deref(),
            corrupt_notice: hb.corrupt_notice.as_ref(),
            store_save_dirty: hb.store_save_dirty,
            error: hb.error.as_deref(),
            status: hb.status.as_deref(),
        };

        let action = ui::show_modal(ctx, &mut hb.draft, &view);
        self.handle_history_branch_action(action, ctx);
    }

    /// Live branch recording hook: call after Develop commits (`stage_recipe_change`,
    /// `jump_to_history`, `undo_redo`) so live edits record onto the active photo's loaded branch.
    pub(super) fn sync_history_branches_after_edit(&mut self) {
        if self.history_branches.store.is_none()
            || self
                .history_branches
                .loaded_key
                .as_ref()
                .is_none_or(|(session, path)| {
                    *session != self.photo_session_id || path != &self.selected
                })
        {
            return;
        }
        self.reconcile_loaded_branches_with_live_session();
    }
}
