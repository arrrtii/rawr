//! Produce an ordinary regenerable Develop mask. In Auto mode a confident
//! part under the cursor wins. A point prompt handles everything else.
use super::{Frame, types::AI_MASK_DIM};
use crate::i18n::tr;
use rawr_ai::{AiMaskTarget as Target, DetectedPerson, GeneratedMask, ModelManager};
use rawr_core::{
    AiMaskSource, LocalMask, MaskCombineOp, ObjectPromptPoint, PeopleMaskPart as Part,
};

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(super) enum Kind {
    #[default]
    Auto,
    Object,
    Person(Part),
    Landscape(Target),
}

const PARTS: [Part; 4] = [Part::Eyes, Part::Hair, Part::FaceSkin, Part::Clothes];
const SCENE: [Target; 5] = [
    Target::Sky,
    Target::LandscapeWater,
    Target::LandscapeVegetation,
    Target::LandscapeArchitecture,
    Target::LandscapeMountains,
];

impl Kind {
    pub fn choices() -> impl Iterator<Item = Self> {
        [Self::Auto, Self::Object]
            .into_iter()
            .chain(PARTS.map(Self::Person))
            .chain(SCENE.map(Self::Landscape))
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Object => "Object",
            Self::Person(p) => p.label(),
            Self::Landscape(t) => t.label(),
        }
    }
}

#[derive(Default, Clone, PartialEq)]
pub(super) struct Selection {
    pub kind: Kind,
    pub points: Vec<ObjectPromptPoint>,
}

pub(super) fn index(w: u32, h: u32, uv: [f32; 2]) -> usize {
    let x = ((uv[0] * w as f32) as u32).min(w.saturating_sub(1));
    let y = ((uv[1] * h as f32) as u32).min(h.saturating_sub(1));
    y as usize * w as usize + x as usize
}

pub(super) fn sample((w, h, rgba): &Frame, uv: [f32; 2]) -> [u8; 3] {
    let i = index(*w, *h, uv) * 4;
    std::array::from_fn(|c| ((u32::from(rgba[i + c]) + 128) / 257) as u8)
}

fn coverage(mask: &GeneratedMask, uv: [f32; 2]) -> u8 {
    mask.alpha_r8
        .get(index(mask.width, mask.height, uv))
        .copied()
        .unwrap_or(0)
}

fn nearest(people: &[DetectedPerson], [x, y]: [f32; 2]) -> Option<usize> {
    people
        .iter()
        .filter_map(|p| {
            let [l, t, r, b] = p.face_box_uv;
            let dx = (x - (l + r) * 0.5) / (r - l).max(0.001);
            let dy = (y - (t + b) * 0.5) / (b - t).max(0.001);
            (dx.abs() < 1.45 && (-1.25..3.8).contains(&dy)).then_some((p.index, dx * dx + dy * dy))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

#[derive(Default)]
pub(super) struct Detector {
    people: Option<Vec<DetectedPerson>>,
    parts: Option<(usize, Vec<(Part, GeneratedMask)>)>,
    scene: Vec<GeneratedMask>,
}

impl Detector {
    pub fn select(
        &mut self,
        frame: &Frame,
        models: &ModelManager,
        selection: &Selection,
        stale: impl Fn() -> bool,
    ) -> Result<(Kind, LocalMask), String> {
        let uv = selection
            .points
            .first()
            .ok_or_else(|| tr("Click a subject first.").to_owned())?
            .uv;
        let (w, h, pixels) = (frame.0, frame.1, &frame.2);
        let mut kind = selection.kind;
        let mut person = None;
        let mut found = None;
        if matches!(kind, Kind::Auto | Kind::Person(_)) {
            let people = self
                .people
                .get_or_insert_with(|| rawr_ai::detect_portrait_people(pixels, w, h, models));
            person = nearest(people, uv);
            if let Some(i) = person
                && !stale()
            {
                if self.parts.as_ref().is_none_or(|(id, _)| *id != i) {
                    self.parts = Some((
                        i,
                        rawr_ai::generate_people_parts_batch_for_person(
                            pixels,
                            w,
                            h,
                            &PARTS,
                            Some(people[i].face_box_uv),
                            AI_MASK_DIM,
                            models,
                        ),
                    ));
                }
                if let Some((_, parts)) = &self.parts {
                    let pick = match kind {
                        Kind::Person(requested) => parts.iter().find(|(p, _)| *p == requested),
                        _ => parts
                            .iter()
                            .filter(|(_, m)| coverage(m, uv) >= 144)
                            .max_by_key(|(_, m)| coverage(m, uv)),
                    };
                    if let Some((p, m)) = pick {
                        kind = Kind::Person(*p);
                        found = Some(m.clone());
                    }
                }
            }
            if matches!(kind, Kind::Person(_)) && found.is_none() {
                return Err(tr("Click closer to a detected person or choose Object.").into());
            }
        }
        if kind == Kind::Auto {
            for target in SCENE {
                if stale() {
                    return Err(tr("Cancelled").into());
                }
                if !self.scene.iter().any(|m| m.target == target) {
                    self.scene
                        .push(rawr_ai::generate_semantic_mask(pixels, w, h, target, 160));
                }
            }
            kind = self
                .scene
                .iter()
                .filter(|m| coverage(m, uv) >= 190)
                .max_by_key(|m| coverage(m, uv))
                .map_or(Kind::Object, |m| Kind::Landscape(m.target));
        }
        if stale() {
            return Err(tr("Cancelled").into());
        }
        let mut source = match kind {
            Kind::Person(p) => AiMaskSource::People {
                parts: vec![p],
                person_index: person,
            },
            Kind::Landscape(t) => AiMaskSource::Target {
                target_id: t.target_id().into(),
            },
            _ => prompt(selection),
        };
        let build = |s: &AiMaskSource| {
            rawr_ai::recompute_ai_mask_from_source(
                pixels,
                w,
                h,
                s,
                self.people.as_deref().unwrap_or_default(),
                AI_MASK_DIM,
                models,
            )
        };
        let mut generated = found.unwrap_or_else(|| build(&source));
        if selection.kind == Kind::Auto
            && kind != Kind::Object
            && coverage(&generated, uv) < 96
            && !stale()
        {
            kind = Kind::Object;
            source = prompt(selection);
            generated = build(&source);
        }
        if !generated.alpha_r8.iter().any(|&a| a >= 64) {
            return Err(tr("No selection found. Try another point or choose Object.").into());
        }
        Ok((
            kind,
            LocalMask {
                id: LocalMask::fresh_id(),
                name: tr(kind.label()).to_owned(),
                sub_masks: vec![
                    generated.into_submask_with_source(MaskCombineOp::Add, Some(source)),
                ],
                ..Default::default()
            },
        ))
    }
}

fn prompt(selection: &Selection) -> AiMaskSource {
    AiMaskSource::ObjectPrompt {
        box_uv: None,
        points: selection.points.clone(),
        brush_strokes: Vec::new(),
    }
}
