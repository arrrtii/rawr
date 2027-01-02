//! Advisory warnings on reduced, developed previews. No automatic rejects.
use super::{
    Image,
    look::{Color, Stats},
};
use crate::i18n::tr;
use rawr_ai::ModelManager;
use rawr_core::{PeopleMaskPart, PickFlag, SidecarDocument, SubMask};
use std::collections::HashMap;

type HashIndex = HashMap<(u8, u16), Vec<(u64, f32, String)>>;
#[derive(Default)]
pub(super) struct Set {
    reference: Option<Color>,
    skin: Option<Color>,
    // Four disjoint slices guarantee at least one collision for distance <= 3.
    previous: HashIndex,
}

impl Set {
    fn duplicate(&mut self, hash: u64, mid: f32, name: &str) -> Option<String> {
        let mut found = None;
        for i in 0..4 {
            let entries = self
                .previous
                .entry((i, (hash >> (16 * i)) as u16))
                .or_default();
            if let Some((_, _, prior)) =
                entries.iter().rev().take(128).find(|(h, value, _)| {
                    (value - mid).abs() < 0.065 && (h ^ hash).count_ones() <= 3
                })
            {
                found = Some(prior.clone());
            }
            entries.push((hash, mid, name.into()));
        }
        found
    }

    pub fn inspect(
        &mut self,
        frame: &Image,
        doc: &SidecarDocument,
        name: &str,
        models: &ModelManager,
        composed: bool,
    ) -> Vec<String> {
        let rgb = frame.rgb();
        let stats = Stats::from_frame(frame);
        let recipe = doc.active_recipe();
        let mut notes = Vec::new();
        let q = rawr_ai::evaluate_photo_quality(&rgb, frame.w, frame.h);
        if q.is_blurry {
            notes.push(tr("Low detail. Check focus at 100%.").into());
        }
        let hash = rawr_ai::compute_dhash64(&rgb, frame.w, frame.h);
        if let Some(prior) = self.duplicate(hash, stats.mid, name) {
            notes.push(tr_format!("Possible duplicate of {0}", prior));
        }
        for (i, p) in stats.clips.iter().enumerate() {
            if *p > 0.02 {
                notes.push(format!(
                    "{} {:.1}%",
                    if i == 0 {
                        tr("Clipped shadows")
                    } else {
                        tr("Clipped highlights")
                    },
                    p * 100.
                ));
            }
        }
        if stats.cast.light > 0. {
            let reference = *self.reference.get_or_insert(stats.cast);
            if drift(reference, stats.cast) > 0.26 {
                notes.push(tr("Check white balance against the first frame.").into());
            }
        }
        let faces = frame.faces(models);
        if !faces.is_empty() {
            let mut closed = false;
            let mut head = false;
            let mut soft = false;
            for face in &faces {
                let rgb: Vec<_> = face
                    .thumb_rgba8
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| p[..3].iter().copied())
                    .collect();
                let fq = rawr_ai::evaluate_photo_quality(&rgb, face.thumb_w, face.thumb_h);
                closed |= fq.possible_blink;
                soft |= fq.focus_score < 22.;
                let [x, y, x1, y1] = face.face_box_uv;
                head |= y < 0.24 * (y1 - y) || x < 0.04 * (x1 - x) || x1 > 1. - 0.04 * (x1 - x);
            }
            if closed || q.possible_blink {
                notes.push(tr("Possible blink. Inspect the eyes.").into());
            }
            if soft && !q.is_blurry {
                notes.push(tr("Possible soft face. Check eye focus.").into());
            }
            if head {
                notes.push(tr("Check headroom at the crop edge.").into());
            }
            let parts = rawr_ai::generate_people_parts_batch(
                &frame.pixels,
                frame.w,
                frame.h,
                &[PeopleMaskPart::FaceSkin, PeopleMaskPart::EntirePerson],
                384,
                models,
            );
            for (part, mask) in parts {
                if part == PeopleMaskPart::FaceSkin
                    && let Some(skin) = super::look::sample(frame, &mask).0
                {
                    let reference = *self.skin.get_or_insert(skin);
                    if drift(reference, skin) > 0.19 {
                        notes.push(
                            tr("Skin color differs from the first portrait. Check lighting.")
                                .into(),
                        );
                    }
                }
                if part == PeopleMaskPart::EntirePerson && touches_edge(&mask) {
                    notes.push(
                        tr("A narrow part of the silhouette meets the crop. Check hands and feet.")
                            .into(),
                    );
                }
            }
        }
        if recipe.detail.sharpen_amount > 100.
            || recipe.detail.sharpen_amount > 75. && recipe.detail.sharpen_radius > 1.8
            || recipe.clarity + recipe.texture > 130.
        {
            notes.push(tr("Strong sharpening. Check for bright outlines.").into());
        }
        if recipe.masks.iter().enumerate().any(|(i,m)|m.enabled && (m.ai_stale || rawr_core::mask_dependencies(&recipe.masks,i).is_none() ||
            m.sub_masks.iter().any(|s|matches!(s,SubMask::Raster{alpha_r8,width,height,..} if
                alpha_r8.len()!=(*width as usize).saturating_mul(*height as usize) || !alpha_r8.iter().any(|&v|v>8))))) {
            notes.push(tr("Stale, missing or empty mask. Inspect in Develop.").into());
        }
        if recipe.masks.iter().any(|m| {
            m.enabled
                && (m.raster_expand.abs() > 0.6
                    || (m.adjustments.exposure.abs() >= 1.5 && m.raster_feather < 0.01))
        }) {
            notes.push(tr("Possible mask halo. Review edges in Mask Inspector.").into());
        }
        if doc.curation.flag == PickFlag::Rejected {
            notes.push(tr("Marked as rejected.").into());
        }
        if recipe.is_neutral()
            && !composed
            && !doc.ai_enhance.denoise_enabled
            && !doc.ai_enhance.super_res_enabled
            && !doc.ai_enhance.remove_enabled
        {
            notes.push(tr("No edits found. Confirm this frame is finished.").into());
        }
        notes
    }
}
fn drift(a: Color, b: Color) -> f32 {
    (a.warmth - b.warmth).hypot(a.tint - b.tint)
}
fn touches_edge(mask: &rawr_ai::GeneratedMask) -> bool {
    let (w, h) = (mask.width as usize, mask.height as usize);
    if w < 16 || h < 16 || mask.alpha_r8.len() != w.saturating_mul(h) {
        return false;
    }
    let hit = |x: usize, y: usize| mask.alpha_r8[y * w + x] > 120;
    let narrow = |n: usize, length: usize| n >= 3 && n < length / 6;
    narrow(
        (0..w).filter(|&x| hit(x, h - 2) && hit(x, h - 5)).count(),
        w,
    ) || [1, w - 2].iter().any(|&x| {
        narrow(
            (0..h)
                .filter(|&y| hit(x, y) && hit(if x == 1 { 4 } else { w - 5 }, y))
                .count(),
            h,
        )
    })
}
#[cfg(test)]
mod tests {
    #[test]
    fn duplicate_index_handles_small_hash_and_tone_changes() {
        let mut set = super::Set::default();
        assert_eq!(set.duplicate(0, 0.2, "A"), None);
        assert_eq!(
            set.duplicate(0x0001_0001_0001_0000, 0.23, "B").as_deref(),
            Some("A")
        );
        assert_eq!(set.duplicate(0, 0.9, "C"), None);
        assert_eq!(set.duplicate(u64::MAX, 0.2, "D"), None);
    }
}
