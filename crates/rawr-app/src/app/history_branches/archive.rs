//! Adjacent edits frequently use the same large raster or brush geometry.
//! Share only identical components. Each node retains its own slider values,
//! opacity, inversion and AI refresh state.
use super::{
    model::{MAX_NODES, PhotoBranchStore, STORE_SCHEMA_VERSION},
    store::MAX_STORE_FILE_BYTES,
};
use crate::i18n::tr;
use rawr_core::SubMask;
use std::sync::Arc;

const MAX_HISTORY_PAYLOAD: usize = 768 * 1024 * 1024;

fn charge(budget: &mut usize, parts: &[SubMask]) -> Result<(), String> {
    for part in parts {
        let bytes = match part {
            SubMask::Raster { alpha_r8, .. } => alpha_r8.len(),
            SubMask::Brush { dabs, .. } => std::mem::size_of_val(dabs.as_slice()),
            _ => 0,
        };
        *budget = budget
            .checked_sub(bytes.saturating_add(std::mem::size_of::<SubMask>()))
            .ok_or_else(|| tr("History masks exceed the storage limit.").to_owned())?;
    }
    Ok(())
}

pub(super) fn encode(store: &PhotoBranchStore) -> Result<Vec<u8>, String> {
    let mut budget = MAX_HISTORY_PAYLOAD;
    let mut packed = store.clone();
    packed.schema_version = STORE_SCHEMA_VERSION;
    let mut inherited = Vec::new();
    for (i, node) in store.nodes.iter().enumerate() {
        let previous = i.checked_sub(1).map(|p| &store.nodes[p].recipe.masks);
        for (j, m) in node.recipe.masks.iter().enumerate() {
            charge(&mut budget, &m.sub_masks)?;
            if !m.sub_masks.is_empty()
                && previous
                    .and_then(|masks| masks.get(j))
                    .is_some_and(|p| p.id == m.id && p.sub_masks == m.sub_masks)
            {
                Arc::make_mut(&mut packed.nodes[i]).recipe.masks[j].sub_masks = Vec::new();
                inherited.push((i, j));
            }
        }
    }
    let mut value = serde_json::to_value(packed).map_err(|e| e.to_string())?;
    if !inherited.is_empty() {
        value["reuse_previous_components"] =
            serde_json::to_value(inherited).map_err(|e| e.to_string())?;
    }
    let bytes = serde_json::to_vec(&value).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_STORE_FILE_BYTES {
        return Err(tr(
            "Branch history exceeds the file limit. The previous version is unchanged.",
        )
        .into());
    }
    Ok(bytes)
}

pub(super) fn decode(mut value: serde_json::Value) -> Result<PhotoBranchStore, String> {
    let refs: Vec<(usize, usize)> = if let Some(v) = value.get_mut("reuse_previous_components") {
        serde_json::from_value(v.take()).map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let mut store: PhotoBranchStore = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if store.nodes.len() > MAX_NODES {
        return Err(tr("Too many history entries.").into());
    }
    let mut budget = MAX_HISTORY_PAYLOAD;
    for node in &store.nodes {
        for mask in &node.recipe.masks {
            charge(&mut budget, &mask.sub_masks)?;
        }
    }
    let invalid = || tr("Invalid shared mask in branch history.").to_owned();
    let mut last = None;
    for (i, j) in refs {
        if i == 0 || i >= store.nodes.len() || last.is_some_and(|id| id >= (i, j)) {
            return Err(invalid());
        }
        last = Some((i, j));
        let (previous, current) = store.nodes.split_at_mut(i);
        let source = previous[i - 1].recipe.masks.get(j).ok_or_else(invalid)?;
        let dest = Arc::make_mut(&mut current[0])
            .recipe
            .masks
            .get_mut(j)
            .ok_or_else(invalid)?;
        if dest.id != source.id || !dest.sub_masks.is_empty() || source.sub_masks.is_empty() {
            return Err(invalid());
        }
        charge(&mut budget, &source.sub_masks)?;
        dest.sub_masks.clone_from(&source.sub_masks);
    }
    Ok(store)
}
