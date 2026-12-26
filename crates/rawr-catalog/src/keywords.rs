//! Hierarchical keywords tree builder, ancestor path expansion, and 9-slot Keyword Sets.

use crate::db::CatalogEntry;
use std::collections::{HashMap, HashSet};

/// A node in the hierarchical keyword tree (e.g., `Europe -> Alps -> Matterhorn`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeywordNode {
    pub name: String,
    pub full_path: String,
    pub count: usize,
    pub children: Vec<KeywordNode>,
}

/// Curated 9-slot quick-apply keyword set (`Alt+1..9` studio workflow).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeywordSet {
    pub name: String,
    pub slots: [String; 9],
}

/// Splits a raw hierarchical keyword separated by `>` or `/` into clean trimmed segments.
pub(crate) fn keyword_segments(input: &str) -> Vec<String> {
    input
        .split(['>', '/'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Normalizes a hierarchical keyword into its canonical path and all ancestor paths,
/// ordered from root to leaf.
///
/// Example: `"Europe > Alps > Matterhorn"` (or `"Europe / Alps / Matterhorn"`) returns
/// `["Europe", "Europe > Alps", "Europe > Alps > Matterhorn"]`.
pub fn expand_hierarchical_keyword(input: &str) -> Vec<String> {
    let segs = keyword_segments(input);
    let mut out = Vec::with_capacity(segs.len());
    let mut acc = String::new();
    for (idx, seg) in segs.iter().enumerate() {
        if idx > 0 {
            acc.push_str(" > ");
        }
        acc.push_str(seg);
        out.push(acc.clone());
    }
    out
}

#[derive(Default)]
struct MutableNode {
    name: String,
    full_path: String,
    count: usize,
    children: HashMap<String, MutableNode>,
}

impl MutableNode {
    fn into_keyword_node(self) -> KeywordNode {
        let mut children: Vec<KeywordNode> = self
            .children
            .into_values()
            .map(MutableNode::into_keyword_node)
            .collect();
        sort_keyword_nodes(&mut children);
        KeywordNode {
            name: self.name,
            full_path: self.full_path,
            count: self.count,
            children,
        }
    }
}

fn sort_keyword_nodes(nodes: &mut [KeywordNode]) {
    nodes.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });
}

/// Builds an alphabetically sorted hierarchical keyword tree from `entries`.
///
/// Keywords separated by `>` or `/` (e.g., `"Europe > Alps > Matterhorn"`) are parsed
/// into nested nodes and counts are rolled up per distinct photo so each ancestor count
/// reflects how many entries contain that keyword or any of its descendants.
pub fn build_keyword_tree(entries: &[CatalogEntry]) -> Vec<KeywordNode> {
    let mut roots: HashMap<String, MutableNode> = HashMap::new();

    for entry in entries {
        // Track normalized prefix paths already counted for this photo to avoid double counting
        // when one photo has multiple sibling keywords under the same parent.
        let mut seen_prefixes: HashSet<String> = HashSet::new();

        for raw_kw in &entry.keywords {
            let segs = keyword_segments(raw_kw);
            if segs.is_empty() {
                continue;
            }

            let mut current_map = &mut roots;
            let mut canonical_path = String::new();
            let mut key_path = String::new();

            for (idx, seg) in segs.iter().enumerate() {
                let seg_key = seg.to_ascii_lowercase();
                if idx > 0 {
                    canonical_path.push_str(" > ");
                    key_path.push('>');
                }
                canonical_path.push_str(seg);
                key_path.push_str(&seg_key);

                let node = current_map.entry(seg_key).or_insert_with(|| MutableNode {
                    name: seg.clone(),
                    full_path: canonical_path.clone(),
                    count: 0,
                    children: HashMap::new(),
                });

                if seen_prefixes.insert(key_path.clone()) {
                    node.count += 1;
                }

                current_map = &mut node.children;
            }
        }
    }

    let mut out: Vec<KeywordNode> = roots
        .into_values()
        .map(MutableNode::into_keyword_node)
        .collect();
    sort_keyword_nodes(&mut out);
    out
}

/// Returns 3 curated 9-slot built-in Keyword Sets for rapid one-click / hotkey tagging.
pub fn builtin_keyword_sets() -> Vec<KeywordSet> {
    vec![
        KeywordSet {
            name: "Landscape & Travel".to_owned(),
            slots: [
                "Landscape".to_owned(),
                "Nature > Mountains".to_owned(),
                "Nature > Coast".to_owned(),
                "Golden Hour".to_owned(),
                "Blue Hour".to_owned(),
                "Long Exposure".to_owned(),
                "Travel".to_owned(),
                "Wildlife".to_owned(),
                "Panorama".to_owned(),
            ],
        },
        KeywordSet {
            name: "Portrait & Wedding".to_owned(),
            slots: [
                "Portrait".to_owned(),
                "Wedding > Ceremony".to_owned(),
                "Wedding > Reception".to_owned(),
                "Candid".to_owned(),
                "Studio".to_owned(),
                "Natural Light".to_owned(),
                "Couple".to_owned(),
                "Family".to_owned(),
                "Editorial".to_owned(),
            ],
        },
        KeywordSet {
            name: "Street & Architecture".to_owned(),
            slots: [
                "Street".to_owned(),
                "Architecture > Modern".to_owned(),
                "Architecture > Historic".to_owned(),
                "Urban".to_owned(),
                "Night".to_owned(),
                "Black & White".to_owned(),
                "Minimalist".to_owned(),
                "Shadows".to_owned(),
                "Reflections".to_owned(),
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{ColorLabel, PickFlag};
    use std::path::PathBuf;

    fn entry_with_keywords(name: &str, keywords: &[&str]) -> CatalogEntry {
        CatalogEntry {
            path: PathBuf::from(format!("/shoot/{name}")),
            folder: PathBuf::from("/shoot"),
            file_name: name.to_owned(),
            file_size: 1000,
            mtime_unix: 1_700_000_000,
            rating: 0,
            flag: PickFlag::Unflagged,
            color_label: ColorLabel::None,
            is_edited: false,
            camera_model: None,
            lens: None,
            iso: None,
            aperture: None,
            focal_mm: None,
            shutter: None,
            capture_date: None,
            keywords: keywords.iter().map(|s| (*s).to_owned()).collect(),
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: None,
            is_video: false,
            has_smart_preview: false,
        }
    }

    #[test]
    fn expand_hierarchical_keyword_handles_separators_and_whitespace() {
        assert_eq!(
            expand_hierarchical_keyword("Europe > Alps > Matterhorn"),
            vec!["Europe", "Europe > Alps", "Europe > Alps > Matterhorn",]
        );
        assert_eq!(
            expand_hierarchical_keyword("  Europe / Alps / Matterhorn  "),
            vec!["Europe", "Europe > Alps", "Europe > Alps > Matterhorn",]
        );
        assert_eq!(expand_hierarchical_keyword("Portrait"), vec!["Portrait"]);
        assert!(expand_hierarchical_keyword("  > / ").is_empty());
    }

    #[test]
    fn build_keyword_tree_rolls_up_counts_and_sorts_alphabetically() {
        let entries = vec![
            entry_with_keywords(
                "A.ARW",
                &[
                    "Europe > Alps > Matterhorn",
                    "Europe / Alps / Eiger",
                    "Landscape",
                ],
            ),
            entry_with_keywords("B.ARW", &["Europe > Alps", "Asia > Japan > Kyoto"]),
            entry_with_keywords("C.ARW", &["europe > france > paris"]),
        ];

        let tree = build_keyword_tree(&entries);
        assert_eq!(tree.len(), 3);
        assert_eq!(tree[0].name, "Asia");
        assert_eq!(tree[0].count, 1);
        assert_eq!(tree[0].children[0].full_path, "Asia > Japan");
        assert_eq!(
            tree[0].children[0].children[0].full_path,
            "Asia > Japan > Kyoto"
        );

        assert_eq!(tree[1].name, "Europe");
        // Photo A counted once even though it has 2 Alps children; B + C make 3 total.
        assert_eq!(tree[1].count, 3);
        assert_eq!(tree[1].children.len(), 2);
        assert_eq!(tree[1].children[0].name, "Alps");
        assert_eq!(tree[1].children[0].full_path, "Europe > Alps");
        assert_eq!(tree[1].children[0].count, 2);
        assert_eq!(tree[1].children[0].children.len(), 2);
        assert_eq!(tree[1].children[0].children[0].name, "Eiger");
        assert_eq!(tree[1].children[0].children[0].count, 1);
        assert_eq!(tree[1].children[0].children[1].name, "Matterhorn");
        assert_eq!(tree[1].children[0].children[1].count, 1);
        assert_eq!(tree[1].children[1].name, "france");
        assert_eq!(tree[1].children[1].count, 1);

        assert_eq!(tree[2].name, "Landscape");
        assert_eq!(tree[2].count, 1);
    }

    #[test]
    fn builtin_keyword_sets_are_well_formed() {
        let sets = builtin_keyword_sets();
        assert_eq!(sets.len(), 3);
        assert_eq!(sets[0].name, "Landscape & Travel");
        assert_eq!(sets[1].name, "Portrait & Wedding");
        assert_eq!(sets[2].name, "Street & Architecture");
        for set in &sets {
            assert_eq!(set.slots.len(), 9);
            assert!(set.slots.iter().all(|s| !s.trim().is_empty()));
        }
    }
}
