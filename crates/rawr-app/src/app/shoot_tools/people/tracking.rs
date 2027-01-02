//! A review holds only a sparse deformation per face pair. The source frame
//! and search buffers live on the analysis worker. The writer projects every
//! original dab with the reviewed deformation and preserves its mask operator.
mod registration;
#[cfg(test)]
mod tests;

use super::super::Image;
use crate::i18n::tr;
use egui::{Color32, Painter, Rect, Vec2, vec2};
use image::RgbaImage;
use rawr_ai::{
    DetectedPerson,
    burst::{Patch, align_face},
};
use rawr_core::{LocalMask, MaskCombineOp, SubMask};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_ANCHORS: usize = 192;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Include,
    Exclude,
    Refine,
    BackgroundHint,
}

fn visit(
    group: &mut [LocalMask],
    mut f: impl FnMut(&mut [f32; 2], &mut f32, Kind) -> Option<()>,
) -> Option<()> {
    for sub in group.iter_mut().flat_map(|mask| &mut mask.sub_masks) {
        match sub {
            SubMask::Brush { dabs, op, .. } => {
                let kind = if *op == MaskCombineOp::Subtract {
                    Kind::Exclude
                } else {
                    Kind::Include
                };
                for dab in dabs {
                    f(&mut dab.pos, &mut dab.radius, kind)?;
                }
            }
            SubMask::Raster {
                subject_edges: Some(edges),
                ..
            } => {
                for dab in &mut edges.settings.strokes {
                    f(&mut dab.pos, &mut dab.radius, Kind::Refine)?;
                }
                for sample in &mut edges.settings.background_samples {
                    f(&mut sample.point, &mut sample.radius, Kind::BackgroundHint)?;
                    if !sample.valid() {
                        return None;
                    }
                }
            }
            _ => {}
        }
    }
    Some(())
}

#[derive(Clone, Copy)]
struct Anchor {
    index: usize,
    point: Vec2,
    radius: f32,
    kind: Kind,
}

struct Guide {
    area: [f32; 4],
    anchors: Vec<Anchor>,
    count: usize,
    single_only: bool,
}

impl Guide {
    fn new(group: &mut [LocalMask], area: [f32; 4], dims: Vec2) -> Option<Self> {
        let [x, y, u, v] = area;
        let spacing = (0.05 * (u - x) * dims.x).clamp(4., 16.);
        let mut anchors: Vec<Anchor> = Vec::new();
        let mut count = 0;
        let mut last: Option<Anchor> = None;
        visit(group, |pos, radius, kind| {
            let p = Vec2::from(*pos);
            // Do not attribute distant scenery to the only face in the frame.
            if !inside(p)
                || p.x < x - 1.5 * (u - x)
                || p.x > u + 1.5 * (u - x)
                || p.y < y - (v - y)
                || p.y > v + 3. * (v - y)
                || !radius.is_finite()
                || *radius <= 0.
                || *radius > 0.5
            {
                return None;
            }
            let point = Anchor {
                index: count,
                point: p,
                radius: *radius,
                kind,
            };
            // End an island before fitting the next one so interpolation
            // cannot pull a stroke toward a disconnected correction.
            if let Some(end) = last
                && (end.kind != kind || ((end.point - p) * dims).length() > spacing)
                && anchors.last()?.index != end.index
            {
                anchors.push(end);
            }
            if anchors
                .last()
                .is_none_or(|a| a.kind != kind || ((a.point - p) * dims).length() >= spacing)
            {
                anchors.push(point);
            }
            if anchors.len() > MAX_ANCHORS {
                return None;
            }
            last = Some(point);
            count += 1;
            Some(())
        })?;
        if let Some(end) = last
            && anchors.last()?.index != end.index
        {
            if anchors.len() == MAX_ANCHORS {
                return None;
            }
            anchors.push(end);
        }
        let single_only = group.iter().any(|m| {
            m.sub_masks
                .iter()
                .all(|s| matches!(s, SubMask::Brush { .. }))
                || m.sub_masks.iter().any(SubMask::supports_subject_edges)
        });
        Some(Self {
            area,
            anchors,
            count,
            single_only,
        })
    }

    fn fit(
        &self,
        source: &RgbaImage,
        target: &RgbaImage,
        area: [f32; 4],
        cancel: &AtomicBool,
    ) -> Option<Motion> {
        let w = (self.area[2] - self.area[0]) * source.width() as f32;
        let h = (self.area[3] - self.area[1]) * source.height() as f32;
        let tw = (area[2] - area[0]) * target.width() as f32;
        let th = (area[3] - area[1]) * target.height() as f32;
        if w.min(h).min(tw).min(th) < 28. || !(0.7..=1.43).contains(&(w * th / (h * tw))) {
            return None;
        }
        let pose = align_face(source, target, self.area, area)?;
        let center = |[x, y, u, v]: [f32; 4]| vec2((x + u) * 0.5, (y + v) * 0.5);
        let dims = vec2(target.width() as f32, target.height() as f32);
        let projected = Vec2::from(pose.map(center(self.area).into()));
        // A repetitive pattern can give a near-perfect color match one period
        // away. Require the registered center to agree with the face detector.
        if pose.quality < 0.15
            || ((projected - center(area)) * dims).length() > tw.min(th) * 0.08 + 1.
        {
            return None;
        }
        // The determinant gives area change including the fitted scale and rotation.
        let origin = Vec2::from(pose.map([0., 0.]));
        let x = Vec2::from(pose.map([1., 0.])) - origin;
        let y = Vec2::from(pose.map([0., 1.])) - origin;
        let ratio = source.height() as f32 * target.width() as f32
            / (target.height() as f32 * source.width() as f32);
        let scale = ((x.x * y.y - x.y * y.x) * ratio).sqrt();
        let mut knots: Vec<Knot> = Vec::with_capacity(self.anchors.len());
        let mut confidence = 1.0_f32;
        for &a in &self.anchors {
            if cancel.load(Ordering::Acquire) {
                return None;
            }
            let (delta, score) = registration::find(source, target, pose, a.point, w, tw)?;
            let predicted = Vec2::from(pose.map(a.point.into()));
            let point = predicted + delta;
            let radius = a.radius * scale;
            if !inside(point)
                || !(0.0..=0.5).contains(&radius)
                || (a.kind == Kind::BackgroundHint
                    && !(rawr_core::MatteBackgroundSample {
                        point: point.into(),
                        radius,
                    })
                    .valid())
            {
                return None;
            }
            if let Some(previous) = knots.last() {
                let dist = ((predicted - previous.predicted) * dims).length();
                if ((delta - previous.delta) * dims).length() > dist * 0.45 + 1.5 {
                    return None;
                }
            }
            confidence = confidence.min(score);
            knots.push(Knot {
                index: a.index,
                predicted,
                delta,
                kind: a.kind,
                radius,
            });
        }
        Some(Motion {
            pose,
            knots,
            scale,
            confidence,
            count: self.count,
        })
    }
}

fn inside(p: Vec2) -> bool {
    (0.0..=1.).contains(&p.x) && (0.0..=1.).contains(&p.y)
}

struct Knot {
    index: usize,
    predicted: Vec2,
    delta: Vec2,
    kind: Kind,
    radius: f32,
}

pub(super) struct Motion {
    pose: Patch,
    knots: Vec<Knot>,
    scale: f32,
    confidence: f32,
    count: usize,
}

impl Motion {
    pub(super) fn project(&self, group: &mut [LocalMask]) -> Option<()> {
        let mut index = 0;
        let mut left = 0;
        visit(group, |pos, radius, _| {
            while self.knots.get(left + 1).is_some_and(|k| k.index <= index) {
                left += 1;
            }
            let a = self.knots.get(left)?;
            let mut delta = a.delta;
            if let Some(b) = self.knots.get(left + 1) {
                let t = (index - a.index) as f32 / (b.index - a.index) as f32;
                delta += (b.delta - a.delta) * t;
            }
            let mapped = Vec2::from(self.pose.map(*pos)) + delta;
            if !inside(mapped) || !(0.0..=0.5).contains(&(*radius * self.scale)) {
                return None;
            }
            *pos = mapped.into();
            *radius *= self.scale;
            index += 1;
            Some(())
        })?;
        (index == self.count).then_some(())
    }
}

fn rgba(frame: &Image) -> Result<RgbaImage, String> {
    let bytes = frame.pixels.iter().map(|v| (v >> 8) as u8).collect();
    RgbaImage::from_raw(frame.w, frame.h, bytes).ok_or_else(|| tr("Empty preview.").into())
}

pub(in super::super) struct Reference {
    frame: RgbaImage,
    guides: Vec<Option<Guide>>,
}

impl Reference {
    pub(in super::super) fn new(
        frame: &Image,
        faces: &[DetectedPerson],
        groups: &mut [Vec<LocalMask>],
    ) -> Result<Option<Self>, String> {
        let dims = vec2(frame.w as f32, frame.h as f32);
        let mut guides = Vec::new();
        let mut unsupported = false;
        for (face, group) in faces.iter().zip(groups) {
            if let Some(guide) = Guide::new(group, face.face_box_uv, dims) {
                guides.push((guide.count > 0).then_some(guide));
            } else {
                // Omit this person's dependency chain, keeping other people usable.
                group.clear();
                guides.push(None);
                unsupported = true;
            }
        }
        if guides.iter().all(Option::is_none) {
            if unsupported {
                return Err(tr("Brush marks are too extensive or too far from the face. Use a smaller correction or turn off tracking.").into());
            }
            return Ok(None);
        }
        Ok(Some(Self {
            frame: rgba(frame)?,
            guides,
        }))
    }

    pub(in super::super) fn track(
        &self,
        frame: &Image,
        faces: &[DetectedPerson],
        cancel: &AtomicBool,
    ) -> Result<Matches, String> {
        let target = rgba(frame)?;
        let mut matches = Vec::new();
        for source in &self.guides {
            let Some(guide) = source else {
                matches.push(None);
                continue;
            };
            let mut pairs = Vec::new();
            for face in faces {
                if cancel.load(Ordering::Acquire) {
                    return Err(tr("Cancelled").into());
                }
                let motion = if guide.single_only && faces.len() != 1 {
                    None
                } else {
                    guide.fit(&self.frame, &target, face.face_box_uv, cancel)
                };
                pairs.push(motion);
            }
            matches.push(Some(pairs));
        }
        Ok(Matches(matches))
    }
}

/// A missing row denotes portraits with purely semantic masks. A missing
/// entry in a tracked row means this particular assignment failed verification.
#[derive(Default)]
pub(in super::super) struct Matches(Vec<Option<Vec<Option<Motion>>>>);

impl Matches {
    pub(super) fn motion(&self, source: usize, target: usize) -> Option<&Motion> {
        self.0.get(source)?.as_ref()?.get(target)?.as_ref()
    }

    pub(in super::super) fn permits(&self, source: usize, target: usize) -> bool {
        self.0.get(source).is_none_or(Option::is_none) || self.motion(source, target).is_some()
    }

    pub(in super::super) fn confidence(&self, source: usize, target: usize) -> Option<f32> {
        self.motion(source, target).map(|m| m.confidence)
    }

    pub(in super::super) fn overlay(
        &self,
        painter: &Painter,
        rect: Rect,
        mapping: &[Option<usize>],
    ) {
        if self.0.is_empty() || !painter.clip_rect().intersects(rect) {
            return;
        }
        let painter = painter.with_clip_rect(rect);
        for (i, &to) in mapping.iter().enumerate() {
            let Some(motion) = to.and_then(|to| self.motion(i, to)) else {
                continue;
            };
            let mut last: Option<(Kind, egui::Pos2)> = None;
            for knot in &motion.knots {
                let color = match knot.kind {
                    Kind::Include => Color32::from_rgb(77, 233, 178),
                    Kind::Exclude | Kind::BackgroundHint => Color32::from_rgb(255, 104, 96),
                    Kind::Refine => Color32::from_rgb(117, 184, 255),
                };
                let center = rect.min + (knot.predicted + knot.delta) * rect.size();
                if last.is_some_and(|(kind, pos)| kind == knot.kind && pos.distance_sq(center) < 4.)
                {
                    continue;
                }
                last = Some((knot.kind, center));
                painter.circle_stroke(center, (knot.radius * rect.height()).max(2.), (1.3, color));
            }
        }
    }
}
