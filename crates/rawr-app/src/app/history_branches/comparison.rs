use super::{AdjustmentKey, CompareTarget, HistoryBranches, SelectiveUndoPolicy, UiTab};
use std::collections::HashSet;

/// Only changes to the chosen recipes, proposed adjustments or output size
/// require new previews. Wipe position and loupe motion stay on the painter.
#[derive(PartialEq)]
pub(super) struct Inputs {
    revision: u64,
    tab: UiTab,
    targets: [Option<CompareTarget>; 3],
    dest: Option<String>,
    selected: HashSet<AdjustmentKey>,
    undo: HashSet<AdjustmentKey>,
    policy: SelectiveUndoPolicy,
    step: Option<u64>,
    hires: bool,
    decoded: bool,
}

impl HistoryBranches {
    pub(super) fn inputs_changed(&mut self, decoded: bool) -> bool {
        let d = &self.draft;
        let next = Inputs {
            revision: self.store_revision,
            tab: d.tab,
            targets: [
                d.compare_left.clone(),
                d.compare_right.clone(),
                d.copy_source.clone(),
            ],
            dest: d.copy_dest_branch_id.clone(),
            selected: d.copy_selected_keys.clone(),
            undo: d.selective_selected_keys.clone(),
            policy: d.selective_policy,
            step: d.selective_target_node_id,
            hires: d.compare_hires,
            decoded,
        };
        if self.diff_inputs.as_ref() == Some(&next) {
            return false;
        }
        self.diff_inputs = Some(next);
        true
    }

    pub(super) fn target_label(&self, target: Option<&CompareTarget>) -> Option<String> {
        let store = self.store.as_ref()?;
        match target? {
            CompareTarget::BranchHead(id) => Some(store.branch(id)?.name.clone()),
            CompareTarget::Node(id) => Some(store.node(*id)?.label.clone()),
            CompareTarget::ProposedSelectiveUndo => {
                let plan = self.cached_selective_plan.as_ref()?.result.as_ref().ok()?;
                Some(tr_format!("Without {0}", plan.step_label))
            }
            CompareTarget::ProposedCopy => {
                let branch = store.branch(self.draft.copy_dest_branch_id.as_deref()?)?;
                Some(tr_format!("{0} (Preview)", branch.name))
            }
        }
    }
}
