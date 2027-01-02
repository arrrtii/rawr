//! Session history bootstrap/reconciliation and cached visual DAG lane layout.
//!
//! Keeps [`PhotoBranchStore`] aligned with live Develop `HistoryStack` + `SidecarDocument`
//! virtual copies and builds an O(visible rows) precomputed [`GraphLayout`] once per mutation.

use super::model::{
    Branch, MAX_BRANCH_NAME_LEN, MAX_BRANCHES, MAX_NODE_LABEL_LEN, MAX_NODES, NodeKind,
    PhotoBranchStore, STORE_SCHEMA_VERSION, SidecarLink, non_empty_or, sanitize_text,
};
use super::recipe_diff::summarize_step_diff;
use crate::i18n::tr;
use rawr_core::{EditRecipe, SidecarDocument};
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Precomputed row for the visual commit-graph widget (rebuilt only on mutations).
#[derive(Debug, Clone)]
pub(super) struct GraphRow {
    pub node_id: u64,
    pub label: String,
    pub kind: NodeKind,
    pub lane: usize,
    pub color_idx: u8,
    pub parent_row_idx: Option<usize>,
    pub parent_lane: Option<usize>,
    pub active_lanes: Vec<(usize, u8)>,
    /// `(branch_id, branch_name, color_idx, is_active_branch)` for branches whose head is here.
    pub head_badges: Vec<(String, String, u8, bool)>,
    pub is_on_active_lineage: bool,
    pub is_active_head: bool,
    pub is_undone_on_active: bool,
    pub change_summary: String,
}

/// Cached visual graph layout derived from a [`PhotoBranchStore`].
#[derive(Debug, Clone, Default)]
pub(super) struct GraphLayout {
    pub rows: Vec<GraphRow>,
    pub lane_count: usize,
    pub active_lineage_ids: HashSet<u64>,
}

impl PhotoBranchStore {
    /// Bootstraps a fresh branch store from the active Develop session history and sidecar.
    pub(super) fn from_session_history(
        photo_name: String,
        entries: &[EditRecipe],
        labels: &[String],
        cursor: usize,
        sidecar: &SidecarDocument,
        now_unix: u64,
    ) -> Self {
        let mut store = Self {
            schema_version: STORE_SCHEMA_VERSION,
            photo_name,
            next_node_id: 1,
            active_branch_id: "main".to_owned(),
            branches: Vec::new(),
            nodes: Vec::new(),
        };

        let active_is_vc = sidecar.active_copy_id.as_ref().and_then(|id| {
            sidecar
                .virtual_copies
                .iter()
                .find(|vc| &vc.id == id)
                .map(|vc| (vc.id.clone(), vc.name.clone()))
        });

        let base_recipe = entries
            .first()
            .cloned()
            .unwrap_or_else(|| sidecar.active_recipe().clone());
        let root_label = labels
            .first()
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| tr("Initial Open").to_owned());

        let root_id = store.alloc_node(None, root_label, base_recipe, NodeKind::Root, now_unix);
        let mut prev_id = root_id;
        let clamped_cursor = cursor.min(entries.len().saturating_sub(1));
        let mut head_id = root_id;

        for (idx, recipe) in entries.iter().enumerate().skip(1) {
            let label = labels
                .get(idx)
                .cloned()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| rawr_core::describe_recipe_change(&entries[idx - 1], recipe));
            let id = store.alloc_node(
                Some(prev_id),
                label,
                recipe.clone(),
                NodeKind::Edit,
                now_unix,
            );
            prev_id = id;
            if idx == clamped_cursor {
                head_id = id;
            }
        }
        let redo_tip_id = (prev_id != head_id).then_some(prev_id);

        if let Some((vc_id, vc_name)) = active_is_vc {
            let master_root = if sidecar.master == store.nodes[0].recipe {
                root_id
            } else {
                store.alloc_node(
                    Some(root_id),
                    tr("Master").to_owned(),
                    sidecar.master.clone(),
                    NodeKind::ImportedVirtualCopy,
                    now_unix,
                )
            };
            store.branches.push(Branch {
                id: "main".to_owned(),
                name: tr("Master").to_owned(),
                head_node_id: master_root,
                fork_node_id: root_id,
                redo_tip_id: None,
                parent_branch_id: None,
                color_idx: 0,
                created_unix: now_unix,
                updated_unix: now_unix,
                sidecar_link: SidecarLink::Master,
                notes: String::new(),
            });
            let vc_branch_id = store.generate_branch_id(&vc_name);
            store.branches.push(Branch {
                id: vc_branch_id.clone(),
                name: non_empty_or(sanitize_text(&vc_name, MAX_BRANCH_NAME_LEN), || {
                    tr("Virtual Copy").to_owned()
                }),
                head_node_id: head_id,
                fork_node_id: root_id,
                redo_tip_id,
                parent_branch_id: Some("main".to_owned()),
                color_idx: 1,
                created_unix: now_unix,
                updated_unix: now_unix,
                sidecar_link: SidecarLink::VirtualCopy(vc_id),
                notes: String::new(),
            });
            store.active_branch_id = vc_branch_id;
        } else {
            store.branches.push(Branch {
                id: "main".to_owned(),
                name: tr("Master").to_owned(),
                head_node_id: head_id,
                fork_node_id: root_id,
                redo_tip_id,
                parent_branch_id: None,
                color_idx: 0,
                created_unix: now_unix,
                updated_unix: now_unix,
                sidecar_link: SidecarLink::Master,
                notes: String::new(),
            });
            store.active_branch_id = "main".to_owned();
        }

        store.import_missing_virtual_copies(sidecar, root_id, now_unix);
        store
    }

    /// Reconciles an already-loaded persistent store with the current live Develop session.
    /// Returns `true` when the store was updated and should be persisted.
    pub(super) fn reconcile_with_session(
        &mut self,
        entries: &[EditRecipe],
        labels: &[String],
        cursor: usize,
        sidecar: &SidecarDocument,
        now_unix: u64,
    ) -> bool {
        let mut changed = false;

        let target_link = match &sidecar.active_copy_id {
            Some(vc_id) => SidecarLink::VirtualCopy(vc_id.clone()),
            None => SidecarLink::Master,
        };
        if let Some(linked_id) = self
            .branches
            .iter()
            .find(|b| b.sidecar_link == target_link)
            .map(|b| b.id.clone())
            && self.active_branch_id != linked_id
        {
            let active_is_linked = self
                .active_branch()
                .is_some_and(|b| b.sidecar_link != SidecarLink::None);
            if active_is_linked {
                self.active_branch_id = linked_id;
                changed = true;
            }
        }

        let root_id = self.nodes.first().map(|n| n.id).unwrap_or(1);
        if self.import_missing_virtual_copies(sidecar, root_id, now_unix) {
            changed = true;
        }

        if entries.is_empty() {
            return changed;
        }
        let clamped_cursor = cursor.min(entries.len() - 1);
        let active_id = self.active_branch_id.clone();
        let Some((head_id, tip_id)) = self
            .branch(&active_id)
            .map(|b| (b.head_node_id, b.tip_node_id()))
        else {
            return changed;
        };
        let Some(head_recipe) = self.node(head_id).map(|n| &n.recipe) else {
            return changed;
        };

        // Case 1: Active cursor already matches the active branch head.
        if &entries[clamped_cursor] == head_recipe {
            return changed;
        }

        // Case 2: User jumped or undid/redid along the active branch's existing chain.
        let chain_ids = self.lineage_ids(tip_id);
        if let Some(matched_id) = chain_ids.iter().rev().copied().find(|&id| {
            self.node(id)
                .is_some_and(|n| n.recipe == entries[clamped_cursor])
        }) {
            if let Some(b) = self.branch_mut(&active_id) {
                b.head_node_id = matched_id;
                b.redo_tip_id = (matched_id != tip_id).then_some(tip_id);
                b.updated_unix = now_unix;
            }
            return true;
        }

        // Case 3: Session appended new commits starting from head (or an ancestor on the chain).
        let anchor_match = (0..=clamped_cursor).rev().find_map(|idx| {
            chain_ids
                .iter()
                .rev()
                .copied()
                .find(|&nid| self.node(nid).is_some_and(|n| n.recipe == entries[idx]))
                .map(|nid| (idx, nid))
        });

        let (start_idx, mut parent_id) = match anchor_match {
            Some((idx, nid)) => (idx + 1, nid),
            None => {
                let first_label = labels
                    .first()
                    .cloned()
                    .filter(|s| !s.trim().is_empty() && s != tr("Initial Open"))
                    .unwrap_or_else(|| tr("Session Edit").to_owned());
                if self.nodes.len() >= MAX_NODES {
                    self.prune_unreachable_nodes();
                }
                if self.nodes.len() >= MAX_NODES {
                    return changed;
                }
                let ext_id = self.alloc_node(
                    Some(head_id),
                    first_label,
                    entries[0].clone(),
                    NodeKind::Edit,
                    now_unix,
                );
                (1, ext_id)
            }
        };

        for (idx, entry) in entries
            .iter()
            .enumerate()
            .take(clamped_cursor + 1)
            .skip(start_idx)
        {
            if self.nodes.len() >= MAX_NODES {
                self.prune_unreachable_nodes();
            }
            if self.nodes.len() >= MAX_NODES {
                break;
            }
            if self.node(parent_id).is_some_and(|n| &n.recipe == entry) {
                continue;
            }
            let prev_recipe = self.node(parent_id).map(|n| &n.recipe).unwrap_or(entry);
            let label = labels
                .get(idx)
                .cloned()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| rawr_core::describe_recipe_change(prev_recipe, entry));
            parent_id = self.alloc_node(
                Some(parent_id),
                label,
                entry.clone(),
                NodeKind::Edit,
                now_unix,
            );
        }

        if let Some(b) = self.branch_mut(&active_id) {
            b.head_node_id = parent_id;
            b.redo_tip_id = None;
            b.updated_unix = now_unix;
        }
        true
    }

    fn import_missing_virtual_copies(
        &mut self,
        sidecar: &SidecarDocument,
        root_id: u64,
        now_unix: u64,
    ) -> bool {
        let mut changed = false;
        for vc in &sidecar.virtual_copies {
            if self.branches.len() >= MAX_BRANCHES {
                break;
            }
            let link = SidecarLink::VirtualCopy(vc.id.clone());
            if self.branches.iter().any(|b| b.sidecar_link == link) {
                continue;
            }
            let matching_node = self
                .nodes
                .iter()
                .rev()
                .find(|n| n.recipe == vc.recipe)
                .map(|n| n.id);
            let head_id = match matching_node {
                Some(id) => id,
                None => {
                    if self.nodes.len() >= MAX_NODES {
                        break;
                    }
                    self.alloc_node(
                        Some(root_id),
                        non_empty_or(sanitize_text(&vc.name, MAX_NODE_LABEL_LEN), || {
                            tr("Virtual Copy").to_owned()
                        }),
                        vc.recipe.clone(),
                        NodeKind::ImportedVirtualCopy,
                        now_unix,
                    )
                }
            };
            let id = self.generate_branch_id(&vc.name);
            let color_idx = self.next_color_idx();
            self.branches.push(Branch {
                id,
                name: non_empty_or(sanitize_text(&vc.name, MAX_BRANCH_NAME_LEN), || {
                    tr("Virtual Copy").to_owned()
                }),
                head_node_id: head_id,
                fork_node_id: root_id,
                redo_tip_id: None,
                parent_branch_id: Some("main".to_owned()),
                color_idx,
                created_unix: now_unix,
                updated_unix: now_unix,
                sidecar_link: link,
                notes: String::new(),
            });
            changed = true;
        }
        changed
    }

    /// Computes a newest-first topological layout with lane indices and fork connectors.
    pub(super) fn build_graph_layout(&self) -> GraphLayout {
        let mut reachable = HashSet::new();
        let mut node_lane: HashMap<u64, (usize, u8)> = HashMap::new();
        for (lane, branch) in self.branches.iter().enumerate() {
            for id in self.lineage_ids(branch.tip_node_id()) {
                reachable.insert(id);
                node_lane.entry(id).or_insert((lane, branch.color_idx));
            }
        }

        let mut child_count: HashMap<u64, usize> = HashMap::with_capacity(reachable.len());
        for &id in &reachable {
            child_count.insert(id, 0);
        }
        for &id in &reachable {
            if let Some(pid) = self.node(id).and_then(|n| n.parent_id)
                && reachable.contains(&pid)
                && let Some(cnt) = child_count.get_mut(&pid)
            {
                *cnt += 1;
            }
        }

        let mut ready: BinaryHeap<u64> = child_count
            .iter()
            .filter_map(|(&id, &cnt)| (cnt == 0).then_some(id))
            .collect();
        let mut ordered_ids = Vec::with_capacity(reachable.len());
        while let Some(id) = ready.pop() {
            ordered_ids.push(id);
            if let Some(pid) = self.node(id).and_then(|n| n.parent_id)
                && let Some(cnt) = child_count.get_mut(&pid)
            {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    ready.push(pid);
                }
            }
        }

        let row_index_by_id: HashMap<u64, usize> = ordered_ids
            .iter()
            .enumerate()
            .map(|(idx, &id)| (id, idx))
            .collect();

        let active_branch = self.active_branch();
        let active_head_id = active_branch.map(|b| b.head_node_id);
        let active_lineage_ids: HashSet<u64> = active_head_id
            .map(|hid| self.lineage_ids(hid).into_iter().collect())
            .unwrap_or_default();
        let active_full_ids: HashSet<u64> = active_branch
            .map(|b| self.lineage_ids(b.tip_node_id()).into_iter().collect())
            .unwrap_or_default();

        let mut lane_spans: Vec<(usize, usize, u8)> = Vec::with_capacity(self.branches.len());
        for (lane, branch) in self.branches.iter().enumerate() {
            let mut min_row = usize::MAX;
            let mut max_row = 0usize;
            for (row_idx, &nid) in ordered_ids.iter().enumerate() {
                if node_lane.get(&nid).is_some_and(|&(l, _)| l == lane) {
                    min_row = min_row.min(row_idx);
                    max_row = max_row.max(row_idx);
                    if let Some(pid) = self.node(nid).and_then(|n| n.parent_id)
                        && let Some(&prow) = row_index_by_id.get(&pid)
                    {
                        max_row = max_row.max(prow);
                    }
                }
            }
            if min_row <= max_row {
                lane_spans.push((min_row, max_row, branch.color_idx));
            } else {
                lane_spans.push((usize::MAX, 0, branch.color_idx));
            }
        }

        let mut rows = Vec::with_capacity(ordered_ids.len());
        for (row_idx, &node_id) in ordered_ids.iter().enumerate() {
            let Some(node) = self.node(node_id) else {
                continue;
            };
            let (lane, color_idx) = node_lane.get(&node_id).copied().unwrap_or((0, 0));
            let parent_row_idx = node
                .parent_id
                .and_then(|pid| row_index_by_id.get(&pid).copied());
            let parent_lane = node
                .parent_id
                .and_then(|pid| node_lane.get(&pid).map(|&(l, _)| l));

            let active_lanes = lane_spans
                .iter()
                .enumerate()
                .filter_map(|(l_idx, &(min_r, max_r, l_color))| {
                    (min_r <= row_idx && row_idx <= max_r).then_some((l_idx, l_color))
                })
                .collect();

            let head_badges = self
                .branches
                .iter()
                .filter(|b| b.head_node_id == node_id)
                .map(|b| {
                    (
                        b.id.clone(),
                        b.name.clone(),
                        b.color_idx,
                        b.id == self.active_branch_id,
                    )
                })
                .collect();

            let change_summary = match node.parent_id.and_then(|p| self.node(p)) {
                Some(parent) => summarize_step_diff(&parent.recipe, &node.recipe),
                None => tr("Starting state").to_owned(),
            };

            let is_on_active_lineage = active_lineage_ids.contains(&node_id);
            let is_undone_on_active = !is_on_active_lineage && active_full_ids.contains(&node_id);

            rows.push(GraphRow {
                node_id,
                label: node.label.clone(),
                kind: node.kind,
                lane,
                color_idx,
                parent_row_idx,
                parent_lane,
                active_lanes,
                head_badges,
                is_on_active_lineage,
                is_active_head: active_head_id == Some(node_id),
                is_undone_on_active,
                change_summary,
            });
        }

        GraphLayout {
            rows,
            lane_count: self.branches.len().max(1),
            active_lineage_ids,
        }
    }
}
