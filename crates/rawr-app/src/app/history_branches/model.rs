//! Persistent non-destructive history branch graph data model and validated CRUD operations.
//!
//! Stores per-photo edit history as a validated acyclic tree of immutable [`HistoryNode`]
//! snapshots with named [`Branch`] heads, redo tips, and optional stable links to
//! `SidecarDocument` Master / Virtual Copies.

use crate::i18n::tr;
use rawr_core::{EditRecipe, Snapshot};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub(super) const STORE_SCHEMA_VERSION: u32 = 2;
pub(super) const MAX_NODES: usize = 512;
pub(super) const MAX_BRANCHES: usize = 64;
pub(super) const MAX_BRANCH_ID_LEN: usize = 64;
pub(super) const MAX_BRANCH_NAME_LEN: usize = 80;
pub(super) const MAX_NODE_LABEL_LEN: usize = 160;
pub(super) const MAX_BRANCH_NOTES_LEN: usize = 400;
pub(super) const BRANCH_PALETTE_LEN: u8 = 6;

/// Semantic origin of a history node for clear badges in the visual branch graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum NodeKind {
    #[default]
    Edit,
    Root,
    SelectiveUndo,
    MergedAdjustments,
    ImportedSnapshot,
    ImportedVirtualCopy,
}

impl NodeKind {
    pub(super) fn badge_label(self) -> Option<&'static str> {
        match self {
            Self::Root => Some(tr("Origin")),
            Self::Edit => None,
            Self::SelectiveUndo => Some(tr("Selective Undo")),
            Self::MergedAdjustments => Some(tr("Copied Edits")),
            Self::ImportedSnapshot => Some(tr("Snapshot")),
            Self::ImportedVirtualCopy => Some(tr("Virtual Copy")),
        }
    }
}

/// Optional stable link tying a branch to `SidecarDocument::master` or a `VirtualCopy`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub(super) enum SidecarLink {
    #[default]
    None,
    Master,
    VirtualCopy(String),
}

impl SidecarLink {
    pub(super) fn badge(&self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Master => Some(tr("Master")),
            Self::VirtualCopy(_) => Some(tr("VC")),
        }
    }
}

/// Immutable checkpoint in a photo's branching Develop history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct HistoryNode {
    pub id: u64,
    #[serde(default)]
    pub parent_id: Option<u64>,
    pub label: String,
    #[serde(default)]
    pub created_unix: u64,
    pub recipe: EditRecipe,
    #[serde(default)]
    pub kind: NodeKind,
}

/// Persistent named branch pointing at a node in the photo's history graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Branch {
    pub id: String,
    pub name: String,
    pub head_node_id: u64,
    pub fork_node_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redo_tip_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_branch_id: Option<String>,
    #[serde(default)]
    pub color_idx: u8,
    #[serde(default)]
    pub created_unix: u64,
    #[serde(default)]
    pub updated_unix: u64,
    #[serde(default)]
    pub sidecar_link: SidecarLink,
    #[serde(default)]
    pub notes: String,
}

impl Branch {
    /// Furthest tip reachable on this branch including any undone redo tail.
    pub(super) fn tip_node_id(&self) -> u64 {
        self.redo_tip_id.unwrap_or(self.head_node_id)
    }
}

/// Complete persisted per-photo history branch document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct PhotoBranchStore {
    pub schema_version: u32,
    #[serde(default)]
    pub photo_name: String,
    pub next_node_id: u64,
    pub active_branch_id: String,
    pub branches: Vec<Branch>,
    // Saving a new edit shares the immutable checkpoints with the writer.
    pub nodes: Vec<std::sync::Arc<HistoryNode>>,
}

pub(super) fn validate_branch_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > MAX_BRANCH_ID_LEN {
        return Err(tr("Branch ID has an invalid length.").to_owned());
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(
            tr("Branch ID must use lowercase ASCII letters, digits, '-' or '_'.").to_owned(),
        );
    }
    Ok(())
}

pub(super) fn sanitize_text(input: &str, max_chars: usize) -> String {
    let trimmed = input.trim();
    let mut out = String::new();
    for ch in trimmed.chars().take(max_chars) {
        if !ch.is_control() {
            out.push(ch);
        }
    }
    out
}

pub(super) fn non_empty_or(text: String, fallback: impl FnOnce() -> String) -> String {
    if text.trim().is_empty() {
        fallback()
    } else {
        text
    }
}

impl PhotoBranchStore {
    /// Strictly validates schema bounds, references, branch IDs, and parent-chain acyclicity.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.schema_version == 0 || self.schema_version > STORE_SCHEMA_VERSION {
            return Err(tr_format!(
                "Unsupported history branch schema version {0} (max supported: {1}).",
                self.schema_version,
                STORE_SCHEMA_VERSION
            ));
        }
        if self.nodes.is_empty() || self.nodes.len() > MAX_NODES {
            return Err(tr_format!(
                "History branch store has an invalid node count ({0}).",
                self.nodes.len()
            ));
        }
        if self.branches.is_empty() || self.branches.len() > MAX_BRANCHES {
            return Err(tr_format!(
                "History branch store has an invalid branch count ({0}).",
                self.branches.len()
            ));
        }

        let mut node_map: HashMap<u64, &HistoryNode> = HashMap::with_capacity(self.nodes.len());
        let mut max_node_id = 0u64;
        for node in &self.nodes {
            if node.id == 0 {
                return Err(tr("History node has invalid ID 0.").to_owned());
            }
            if node_map.insert(node.id, node).is_some() {
                return Err(tr_format!("Duplicate history node ID {0}.", node.id));
            }
            max_node_id = max_node_id.max(node.id);
        }
        if self.next_node_id <= max_node_id {
            return Err(tr("History store next_node_id is behind existing nodes.").to_owned());
        }

        // Acyclic parent validation using 3-color DFS (0=unvisited, 1=visiting, 2=done).
        let mut state: HashMap<u64, u8> = HashMap::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut cur = node.id;
            let mut stack = Vec::new();
            while state.get(&cur).copied().unwrap_or(0) == 0 {
                state.insert(cur, 1);
                stack.push(cur);
                let Some(n) = node_map.get(&cur) else {
                    return Err(tr_format!("Missing history node {0}.", cur));
                };
                match n.parent_id {
                    Some(parent) => {
                        if !node_map.contains_key(&parent) {
                            return Err(tr_format!(
                                "History node {0} references missing parent {1}.",
                                cur,
                                parent
                            ));
                        }
                        if state.get(&parent).copied().unwrap_or(0) == 1 {
                            return Err(
                                tr("History graph contains a cyclic parent reference.").to_owned()
                            );
                        }
                        cur = parent;
                    }
                    None => break,
                }
            }
            for visited in stack {
                state.insert(visited, 2);
            }
        }

        let mut seen_branch_ids = HashSet::with_capacity(self.branches.len());
        for branch in &self.branches {
            validate_branch_id(&branch.id)?;
            if !seen_branch_ids.insert(branch.id.as_str()) {
                return Err(tr_format!("Duplicate branch ID \"{0}\".", branch.id));
            }
            if branch.name.trim().is_empty() {
                return Err(tr("Branch name cannot be empty.").to_owned());
            }
            if !node_map.contains_key(&branch.head_node_id) {
                return Err(tr_format!(
                    "Branch \"{0}\" points to missing head node {1}.",
                    branch.name,
                    branch.head_node_id
                ));
            }
            if !node_map.contains_key(&branch.fork_node_id) {
                return Err(tr_format!(
                    "Branch \"{0}\" points to missing fork node {1}.",
                    branch.name,
                    branch.fork_node_id
                ));
            }
            if let Some(redo_tip) = branch.redo_tip_id {
                if !node_map.contains_key(&redo_tip) {
                    return Err(tr_format!(
                        "Branch \"{0}\" points to missing redo tip {1}.",
                        branch.name,
                        redo_tip
                    ));
                }
                if !self.is_ancestor(branch.head_node_id, redo_tip) {
                    return Err(tr_format!(
                        "Branch \"{0}\" has a redo tip that does not descend from its head.",
                        branch.name
                    ));
                }
            }
        }

        if !seen_branch_ids.contains(self.active_branch_id.as_str()) {
            return Err(tr("Active branch ID does not exist in history store.").to_owned());
        }
        Ok(())
    }

    pub(super) fn node(&self, id: u64) -> Option<&HistoryNode> {
        self.nodes.iter().find(|n| n.id == id).map(AsRef::as_ref)
    }

    pub(super) fn branch(&self, id: &str) -> Option<&Branch> {
        self.branches.iter().find(|b| b.id == id)
    }

    pub(super) fn branch_mut(&mut self, id: &str) -> Option<&mut Branch> {
        self.branches.iter_mut().find(|b| b.id == id)
    }

    pub(super) fn active_branch(&self) -> Option<&Branch> {
        self.branch(&self.active_branch_id)
    }

    pub(super) fn active_head_node(&self) -> Option<&HistoryNode> {
        let head_id = self.active_branch()?.head_node_id;
        self.node(head_id)
    }

    /// Returns ancestor node IDs ordered `[root, ..., node_id]`.
    pub(super) fn lineage_ids(&self, node_id: u64) -> Vec<u64> {
        let mut chain = Vec::new();
        let mut visited = HashSet::new();
        let mut cur = Some(node_id);
        while let Some(id) = cur {
            if !visited.insert(id) {
                break;
            }
            let Some(node) = self.node(id) else {
                break;
            };
            chain.push(id);
            cur = node.parent_id;
        }
        chain.reverse();
        chain
    }

    /// Returns ancestor node references ordered `[root, ..., node_id]`.
    pub(super) fn lineage_nodes(&self, node_id: u64) -> Vec<&HistoryNode> {
        self.lineage_ids(node_id)
            .into_iter()
            .filter_map(|id| self.node(id))
            .collect()
    }

    pub(super) fn is_ancestor(&self, ancestor_id: u64, descendant_id: u64) -> bool {
        let mut visited = HashSet::new();
        let mut cur = Some(descendant_id);
        while let Some(id) = cur {
            if id == ancestor_id {
                return true;
            }
            if !visited.insert(id) {
                break;
            }
            cur = self.node(id).and_then(|n| n.parent_id);
        }
        false
    }

    /// Returns `(full_chain_ids_from_root_to_tip, head_index_in_chain)` for `branch_id`.
    pub(super) fn branch_full_chain_ids(&self, branch_id: &str) -> Option<(Vec<u64>, usize)> {
        let branch = self.branch(branch_id)?;
        let ids = self.lineage_ids(branch.tip_node_id());
        let head_idx = ids.iter().position(|&id| id == branch.head_node_id)?;
        Some((ids, head_idx))
    }

    /// Creates a new named persistent branch forked from any earlier edit `from_node_id`.
    pub(super) fn fork_branch(
        &mut self,
        from_node_id: u64,
        raw_name: &str,
        sidecar_link: SidecarLink,
        raw_notes: &str,
        now_unix: u64,
    ) -> Result<String, String> {
        if self.branches.len() >= MAX_BRANCHES {
            return Err(tr_format!(
                "Maximum of {0} branches per photo reached.",
                MAX_BRANCHES
            ));
        }
        if self.node(from_node_id).is_none() {
            return Err(tr("Selected history step no longer exists.").to_owned());
        }
        let name = sanitize_text(raw_name, MAX_BRANCH_NAME_LEN);
        if name.is_empty() {
            return Err(tr("Enter a name for the new branch.").to_owned());
        }
        let parent_branch_id = self
            .active_branch()
            .filter(|b| self.is_ancestor(from_node_id, b.tip_node_id()))
            .map(|b| b.id.clone())
            .or_else(|| {
                self.branches
                    .iter()
                    .find(|b| self.is_ancestor(from_node_id, b.tip_node_id()))
                    .map(|b| b.id.clone())
            });

        let id = self.generate_branch_id(&name);
        let color_idx = self.next_color_idx();
        let notes = sanitize_text(raw_notes, MAX_BRANCH_NOTES_LEN);
        self.branches.push(Branch {
            id: id.clone(),
            name,
            head_node_id: from_node_id,
            fork_node_id: from_node_id,
            redo_tip_id: None,
            parent_branch_id,
            color_idx,
            created_unix: now_unix,
            updated_unix: now_unix,
            sidecar_link,
            notes,
        });
        Ok(id)
    }

    /// Appends a new edit node onto `branch_id` and advances its head.
    pub(super) fn append_node(
        &mut self,
        branch_id: &str,
        raw_label: &str,
        recipe: EditRecipe,
        kind: NodeKind,
        now_unix: u64,
    ) -> Result<u64, String> {
        let Some(head_id) = self.branch(branch_id).map(|b| b.head_node_id) else {
            return Err(tr("Target branch no longer exists.").to_owned());
        };
        if self.node(head_id).is_some_and(|n| n.recipe == recipe) {
            return Ok(head_id);
        }
        if self.nodes.len() >= MAX_NODES {
            self.prune_unreachable_nodes();
        }
        if self.nodes.len() >= MAX_NODES {
            return Err(tr_format!(
                "History limit of {0} saved steps reached. Delete an unused branch to free space.",
                MAX_NODES
            ));
        }
        let label = non_empty_or(sanitize_text(raw_label, MAX_NODE_LABEL_LEN), || {
            tr("Develop Edit").to_owned()
        });
        let new_id = self.alloc_node(Some(head_id), label, recipe, kind, now_unix);
        if let Some(b) = self.branch_mut(branch_id) {
            b.head_node_id = new_id;
            b.redo_tip_id = None;
            b.updated_unix = now_unix;
        }
        Ok(new_id)
    }

    /// Moves `branch_id`'s head along its own lineage/redo chain without destroying redo steps.
    pub(super) fn jump_branch_to_node(
        &mut self,
        branch_id: &str,
        node_id: u64,
        now_unix: u64,
    ) -> Result<(), String> {
        let Some(tip_id) = self.branch(branch_id).map(Branch::tip_node_id) else {
            return Err(tr("Branch not found.").to_owned());
        };
        if !self.is_ancestor(node_id, tip_id) {
            return Err(tr(
                "That step belongs to another branch. Switch branches or fork a new branch from it.",
            )
            .to_owned());
        }
        if let Some(b) = self.branch_mut(branch_id) {
            b.head_node_id = node_id;
            b.redo_tip_id = (node_id != tip_id).then_some(tip_id);
            b.updated_unix = now_unix;
        }
        Ok(())
    }

    pub(super) fn rename_branch(
        &mut self,
        branch_id: &str,
        raw_name: &str,
        now_unix: u64,
    ) -> Result<(), String> {
        let name = sanitize_text(raw_name, MAX_BRANCH_NAME_LEN);
        if name.is_empty() {
            return Err(tr("Branch name cannot be empty.").to_owned());
        }
        let Some(branch) = self.branch_mut(branch_id) else {
            return Err(tr("Branch not found.").to_owned());
        };
        branch.name = name;
        branch.updated_unix = now_unix;
        Ok(())
    }

    /// Deletes a non-last branch, updates `active_branch_id` if needed, and prunes orphaned nodes.
    pub(super) fn delete_branch(&mut self, branch_id: &str) -> Result<String, String> {
        if self.branches.len() <= 1 {
            return Err(tr("Cannot delete the only remaining branch.").to_owned());
        }
        let Some(idx) = self.branches.iter().position(|b| b.id == branch_id) else {
            return Err(tr("Branch not found.").to_owned());
        };
        self.branches.remove(idx);
        for other in &mut self.branches {
            if other.parent_branch_id.as_deref() == Some(branch_id) {
                other.parent_branch_id = None;
            }
        }
        if self.active_branch_id == branch_id {
            self.active_branch_id = self
                .branches
                .first()
                .map(|b| b.id.clone())
                .unwrap_or_default();
        }
        self.prune_unreachable_nodes();
        Ok(self.active_branch_id.clone())
    }

    /// Imports an existing sidecar [`Snapshot`] as a named branch forked from the closest match.
    pub(super) fn import_snapshot_as_branch(
        &mut self,
        snapshot: &Snapshot,
        now_unix: u64,
    ) -> Result<String, String> {
        if self.branches.len() >= MAX_BRANCHES {
            return Err(tr_format!(
                "Maximum of {0} branches per photo reached.",
                MAX_BRANCHES
            ));
        }
        let base_name = non_empty_or(sanitize_text(&snapshot.name, MAX_BRANCH_NAME_LEN), || {
            tr("Snapshot Branch").to_owned()
        });
        let parent_id = self
            .nodes
            .iter()
            .rev()
            .find(|n| n.recipe == snapshot.recipe)
            .map(|n| n.id);
        let root_id = self.nodes.first().map(|n| n.id).unwrap_or(1);
        let (head_id, fork_id) = match parent_id {
            Some(existing) => (existing, existing),
            None => {
                if self.nodes.len() >= MAX_NODES {
                    self.prune_unreachable_nodes();
                }
                if self.nodes.len() >= MAX_NODES {
                    return Err(tr_format!(
                        "History limit of {0} saved steps reached.",
                        MAX_NODES
                    ));
                }
                let nid = self.alloc_node(
                    Some(root_id),
                    base_name.clone(),
                    snapshot.recipe.clone(),
                    NodeKind::ImportedSnapshot,
                    now_unix,
                );
                (nid, root_id)
            }
        };
        let id = self.generate_branch_id(&base_name);
        let color_idx = self.next_color_idx();
        self.branches.push(Branch {
            id: id.clone(),
            name: base_name,
            head_node_id: head_id,
            fork_node_id: fork_id,
            redo_tip_id: None,
            parent_branch_id: Some(self.active_branch_id.clone()),
            color_idx,
            created_unix: now_unix,
            updated_unix: now_unix,
            sidecar_link: SidecarLink::None,
            notes: tr("Imported from sidecar snapshot").to_owned(),
        });
        Ok(id)
    }

    pub(super) fn prune_unreachable_nodes(&mut self) -> usize {
        let mut reachable = HashSet::new();
        for branch in &self.branches {
            for id in self.lineage_ids(branch.tip_node_id()) {
                reachable.insert(id);
            }
            for id in self.lineage_ids(branch.fork_node_id) {
                reachable.insert(id);
            }
        }
        let before = self.nodes.len();
        self.nodes.retain(|n| reachable.contains(&n.id));
        before.saturating_sub(self.nodes.len())
    }

    pub(super) fn alloc_node(
        &mut self,
        parent_id: Option<u64>,
        label: String,
        recipe: EditRecipe,
        kind: NodeKind,
        created_unix: u64,
    ) -> u64 {
        let id = self.next_node_id.max(1);
        self.next_node_id = id.saturating_add(1);
        self.nodes.push(std::sync::Arc::new(HistoryNode {
            id,
            parent_id,
            label: sanitize_text(&label, MAX_NODE_LABEL_LEN),
            created_unix,
            recipe,
            kind,
        }));
        id
    }

    pub(super) fn next_color_idx(&self) -> u8 {
        (self.branches.len() as u8) % BRANCH_PALETTE_LEN
    }

    pub(super) fn generate_branch_id(&self, name: &str) -> String {
        let mut slug = String::with_capacity(name.len().min(32));
        let mut prev_sep = false;
        for ch in name.chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                prev_sep = false;
            } else if !slug.is_empty() && !prev_sep {
                slug.push('_');
                prev_sep = true;
            }
            if slug.len() >= 32 {
                break;
            }
        }
        let base = slug.trim_matches(|c| c == '_' || c == '-');
        let base = if base.is_empty() { "branch" } else { base };
        let taken = |cand: &str| self.branches.iter().any(|b| b.id == cand);
        if !taken(base) && validate_branch_id(base).is_ok() {
            return base.to_owned();
        }
        for n in 2usize..10_000 {
            let candidate = format!("{base}_{n}");
            if !taken(&candidate) && validate_branch_id(&candidate).is_ok() {
                return candidate;
            }
        }
        format!("branch_{}", self.next_node_id)
    }
}
