//! Selective undo planner removing an earlier step's changes while retaining later edits.
//!
//! Computes transparent per-adjustment outcomes for every field changed by an earlier
//! [`HistoryNode`]:
//! - Untouched later fields revert cleanly to their pre-step value.
//! - Continuous additive sliders edited again later subtract the earlier step's delta
//!   so subsequent nudges are preserved (and surface an explicit `AdjustedDelta` badge).
//! - Later overwrites on discrete/compound settings or modified masks are preserved by
//!   default (`ReplayDeltasKeepLater`) or reverted on explicit `ForceRevertSuperseded`.

use super::super::types::MAX_LOCAL_MASKS;
use super::model::HistoryNode;
use super::recipe_diff::{
    AdjustmentGroup, AdjustmentKey, EPS, diff_recipes, find_mask,
    mark_ai_masks_stale_on_geometry_change,
};
use super::recipe_format::format_signed_scalar;
use crate::i18n::tr;
use rawr_core::EditRecipe;
use std::collections::{HashMap, HashSet};

/// Conflict policy when selectively undoing an earlier edit whose fields were also edited later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum SelectiveUndoPolicy {
    /// Subtract the earlier step's additive scalar delta from later edits, and keep later
    /// non-additive overwrites / modified masks intact.
    #[default]
    ReplayDeltasKeepLater,
    /// Force-revert every selected field (even if later steps modified or overwrote it).
    ForceRevertSuperseded,
}

/// Transparency descriptor for each adjustment inside a [`SelectiveUndoPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ConflictKind {
    /// No later step touched this adjustment; reverted cleanly to its pre-step value.
    Clean,
    /// A later step also adjusted this scalar slider; the earlier step's delta was subtracted.
    AdjustedDelta { later_delta_text: String },
    /// A later step overwrote this non-additive setting; preserved unless Force Revert is chosen.
    SupersededByLaterEdit,
    /// A later step modified this local mask; preserved unless Force Revert is chosen.
    MaskModifiedLater,
    /// Restoring a deleted local mask would exceed `MAX_LOCAL_MASKS`.
    MaskCapacityReached,
}

/// Single undoable adjustment entry inside a [`SelectiveUndoPlan`].
#[derive(Debug, Clone)]
pub(super) struct SelectiveUndoItem {
    pub key: AdjustmentKey,
    pub group: AdjustmentGroup,
    pub label: String,
    pub before_step_value: String,
    pub step_value: String,
    pub current_value: String,
    pub proposed_value: String,
    pub conflict: ConflictKind,
    pub will_change_head: bool,
}

/// Computed preview & execution plan for selectively undoing an earlier history step
/// while preserving subsequent edits on the branch.
#[derive(Debug, Clone)]
pub(super) struct SelectiveUndoPlan {
    pub target_node_id: u64,
    pub step_label: String,
    pub later_step_count: usize,
    pub items: Vec<SelectiveUndoItem>,
    pub proposed_recipe: EditRecipe,
}

struct UndoContext<'a> {
    prev: &'a EditRecipe,
    step: &'a EditRecipe,
    head: &'a EditRecipe,
    modified_after: bool,
    policy: SelectiveUndoPolicy,
    enabled: bool,
}

/// Builds a transparent [`SelectiveUndoPlan`] for removing `target_node_id`'s changes from
/// `lineage` (`[root, ..., target, ..., current_head]`) while retaining later edits.
pub(super) fn plan_selective_undo(
    lineage: &[&HistoryNode],
    target_node_id: u64,
    policy: SelectiveUndoPolicy,
    selected_keys: Option<&HashSet<AdjustmentKey>>,
) -> Result<SelectiveUndoPlan, String> {
    let Some(target_idx) = lineage.iter().position(|n| n.id == target_node_id) else {
        return Err(tr("Selected step is not on the active branch lineage.").to_owned());
    };
    if target_idx == 0 {
        return Err(tr("Cannot selectively undo the root origin state.").to_owned());
    }
    let prev_recipe = &lineage[target_idx - 1].recipe;
    let step_node = lineage[target_idx];
    let step_recipe = &step_node.recipe;
    let head_recipe = &lineage[lineage.len() - 1].recipe;
    let later_step_count = lineage.len() - 1 - target_idx;

    let step_changes = diff_recipes(prev_recipe, step_recipe);
    let mut proposed = head_recipe.clone();
    let mut items = Vec::with_capacity(step_changes.len());

    let mut touched_later: HashMap<AdjustmentKey, bool> = HashMap::new();
    for ch in &step_changes {
        let mut modified_after = false;
        for pair in lineage[target_idx..].windows(2) {
            if !ch.key.equals_in(&pair[0].recipe, &pair[1].recipe) {
                modified_after = true;
                break;
            }
        }
        touched_later.insert(ch.key.clone(), modified_after);
    }

    for ch in step_changes {
        let enabled = selected_keys.is_none_or(|set| set.contains(&ch.key));
        let modified_after = touched_later.get(&ch.key).copied().unwrap_or(false);
        let ctx = UndoContext {
            prev: prev_recipe,
            step: step_recipe,
            head: head_recipe,
            modified_after,
            policy,
            enabled,
        };
        let conflict = apply_single_selective_undo(&ch.key, &ctx, &mut proposed);
        let will_change_head = !ch.key.equals_in(head_recipe, &proposed);
        items.push(SelectiveUndoItem {
            group: ch.group,
            label: ch.label,
            before_step_value: ch.from_value,
            step_value: ch.to_value,
            current_value: ch.key.format_value(head_recipe),
            proposed_value: ch.key.format_value(&proposed),
            conflict,
            will_change_head,
            key: ch.key,
        });
    }

    mark_ai_masks_stale_on_geometry_change(head_recipe, &mut proposed);

    Ok(SelectiveUndoPlan {
        target_node_id,
        step_label: step_node.label.clone(),
        later_step_count,
        items,
        proposed_recipe: proposed,
    })
}

fn apply_single_selective_undo(
    key: &AdjustmentKey,
    ctx: &UndoContext<'_>,
    proposed: &mut EditRecipe,
) -> ConflictKind {
    if let (Some(v_prev), Some(v_step), Some(v_head), Some(meta)) = (
        key.get_scalar(ctx.prev),
        key.get_scalar(ctx.step),
        key.get_scalar(ctx.head),
        key.scalar_meta(),
    ) {
        let step_delta = v_step - v_prev;
        let later_delta = v_head - v_step;
        let conflict = if !ctx.modified_after || later_delta.abs() <= EPS {
            ConflictKind::Clean
        } else {
            ConflictKind::AdjustedDelta {
                later_delta_text: format_signed_scalar(later_delta, meta.precision),
            }
        };
        if ctx.enabled {
            let next_val = match ctx.policy {
                SelectiveUndoPolicy::ReplayDeltasKeepLater if ctx.modified_after => {
                    v_head - step_delta
                }
                _ => v_prev,
            };
            key.set_scalar(proposed, next_val);
        }
        return conflict;
    }

    if let AdjustmentKey::LocalMaskById(id) = key {
        let m_prev = find_mask(ctx.prev, id);
        let m_step = find_mask(ctx.step, id);
        let m_head = find_mask(ctx.head, id);
        let conflict = match (m_prev, m_step, m_head) {
            (None, Some(s), Some(h)) if s == h && !ctx.modified_after => ConflictKind::Clean,
            (None, Some(_), Some(_)) => ConflictKind::MaskModifiedLater,
            (None, Some(_), None) => ConflictKind::SupersededByLaterEdit,
            (Some(_), None, None) => {
                if proposed.masks.len() >= MAX_LOCAL_MASKS {
                    ConflictKind::MaskCapacityReached
                } else {
                    ConflictKind::Clean
                }
            }
            (Some(_), None, Some(_)) => ConflictKind::SupersededByLaterEdit,
            (Some(_), Some(s), Some(h)) if s == h && !ctx.modified_after => ConflictKind::Clean,
            (Some(_), Some(_), Some(_)) => ConflictKind::MaskModifiedLater,
            (Some(_), Some(_), None) => ConflictKind::SupersededByLaterEdit,
            _ => ConflictKind::Clean,
        };
        if ctx.enabled {
            let should_apply = match conflict {
                ConflictKind::Clean => true,
                ConflictKind::MaskModifiedLater | ConflictKind::SupersededByLaterEdit => {
                    ctx.policy == SelectiveUndoPolicy::ForceRevertSuperseded
                }
                ConflictKind::MaskCapacityReached | ConflictKind::AdjustedDelta { .. } => false,
            };
            if should_apply {
                key.copy_value(ctx.prev, proposed);
            }
        }
        return conflict;
    }

    let conflict = if !ctx.modified_after {
        ConflictKind::Clean
    } else {
        ConflictKind::SupersededByLaterEdit
    };
    if ctx.enabled
        && (conflict == ConflictKind::Clean
            || ctx.policy == SelectiveUndoPolicy::ForceRevertSuperseded)
    {
        key.copy_value(ctx.prev, proposed);
    }
    conflict
}
