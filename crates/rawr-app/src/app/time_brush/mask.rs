//! A stroke is a swept soft disc in image space. There is no spacing-dependent
//! accumulation, so fast drags, slow drags and single clicks give the same mask.
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) type Size = [usize; 2];
pub(super) type Point = [f32; 2];
pub(super) type Region = [usize; 4];
const HISTORY: usize = 8;
const POINT_LIMIT: usize = 100_000;

#[derive(Clone, Copy)]
pub(in crate::app) struct Brush {
    pub radius: f32, // Fraction of long edge
    pub softness: f32,
    pub erase: bool,
}
impl Default for Brush {
    fn default() -> Self {
        Self {
            radius: 0.045,
            softness: 0.45,
            erase: false,
        }
    }
}

#[derive(Clone)]
enum Op {
    Stroke(Brush, Vec<Point>),
    Fill(u8),
}

#[derive(Clone, Default)]
pub(super) struct Path {
    ops: Vec<Op>,
}
impl Path {
    pub(super) fn raster(&self, size: Size, stop: &AtomicBool) -> Option<Coverage> {
        if stop.load(Ordering::Acquire) {
            return None;
        }
        let mut coverage = Coverage::new(size);
        let reset = self
            .ops
            .iter()
            .rposition(|op| matches!(op, Op::Fill(_)))
            .unwrap_or(0);
        for op in &self.ops[reset..] {
            match op {
                Op::Fill(value) => coverage.fill(*value),
                Op::Stroke(brush, points) => {
                    for (n, &p) in points.iter().enumerate() {
                        if stop.load(Ordering::Relaxed) {
                            return None;
                        }
                        coverage.segment(*brush, points[n.saturating_sub(1)], p);
                    }
                }
            }
        }
        Some(coverage)
    }
}

#[derive(Clone)]
pub(in crate::app) struct Coverage {
    pub size: Size,
    pub alpha: Vec<u8>,
    painted: usize,
}
impl Coverage {
    pub(in crate::app) fn new([w, h]: Size) -> Self {
        Self {
            size: [w, h],
            alpha: vec![0; w * h],
            painted: 0,
        }
    }
    fn fill(&mut self, alpha: u8) {
        self.alpha.fill(alpha);
        self.painted = if alpha == 0 { 0 } else { self.alpha.len() };
    }
    pub(super) fn empty(&self) -> bool {
        self.painted == 0
    }
    pub(super) fn full_region(&self) -> Region {
        [0, 0, self.size[0], self.size[1]]
    }

    pub(in crate::app) fn segment(&mut self, brush: Brush, start: Point, end: Point) -> Region {
        let [w, h] = self.size;
        let to_pixels = |uv: Point| [uv[0] * w as f32 - 0.5, uv[1] * h as f32 - 0.5];
        let [x0, y0] = to_pixels(start);
        let [x1, y1] = to_pixels(end);
        let r = (brush.radius * w.max(h) as f32).max(0.75);
        let half = (r * brush.softness * 0.5).max(0.5);
        let inner = (r - half).max(0.);
        let outer = r + half;
        let left = ((x0.min(x1) - outer) as usize).min(w);
        let top = ((y0.min(y1) - outer) as usize).min(h);
        let right = ((x0.max(x1) + outer + 1.) as usize).min(w);
        let bottom = ((y0.max(y1) + outer + 1.) as usize).min(h);
        let dx = x1 - x0;
        let dy = y1 - y0;
        let inv = 1. / (dx * dx + dy * dy).max(1e-8);
        for y in top..bottom {
            let py = y as f32 - y0;
            // Restrict each scanline to the capsule's possible intersection.
            // A fast diagonal stroke should not visit its entire bounding box.
            let (low, high) = if dy.abs() > 1e-4 {
                let u = py / dy;
                let width = outer / dy.abs();
                let a = x0 + dx * (u - width).clamp(0., 1.);
                let b = x0 + dx * (u + width).clamp(0., 1.);
                (
                    left.max((a.min(b) - outer) as usize),
                    right.min((a.max(b) + outer + 1.) as usize),
                )
            } else {
                (left, right)
            };
            for x in low..high {
                let px = x as f32 - x0;
                let t = ((px * dx + py * dy) * inv).clamp(0., 1.);
                let d2 = (px - dx * t).powi(2) + (py - dy * t).powi(2);
                if d2 >= outer * outer {
                    continue;
                }
                let strength = if d2 <= inner * inner {
                    255
                } else {
                    let k = ((outer - d2.sqrt()) / (outer - inner)).clamp(0., 1.);
                    (255. * k * k * (3. - 2. * k)).round() as u8
                };
                let alpha = &mut self.alpha[y * w + x];
                let next = if brush.erase {
                    (*alpha).min(255 - strength)
                } else {
                    (*alpha).max(strength)
                };
                if *alpha == 0 && next > 0 {
                    self.painted += 1;
                }
                if *alpha > 0 && next == 0 {
                    self.painted -= 1;
                }
                *alpha = next;
            }
        }
        [left, top, right, bottom]
    }
}

pub(super) struct Paint {
    pub coverage: Coverage,
    pub path: Path,
    pub drawing: bool,
    points: usize,
    // Cheap undo independent of path length. The native worker replays the
    // complete vector history only once, when the user confirms the merge.
    undo: VecDeque<Coverage>,
    redo: Vec<(Op, Coverage)>,
}
impl Paint {
    pub fn new(size: Size) -> Self {
        Self {
            coverage: Coverage::new(size),
            path: Path::default(),
            drawing: false,
            points: 0,
            undo: VecDeque::new(),
            redo: Vec::new(),
        }
    }
    fn save(&mut self, op: Op) {
        if self.undo.len() >= HISTORY {
            self.undo.pop_front();
        }
        self.undo.push_back(self.coverage.clone());
        self.redo.clear();
        self.path.ops.push(op);
        // Once a fill has left the undo window, nothing preceding it can
        // affect a future native render. Bound repeated fill / clear cycles.
        let reset = self.path.ops.len().saturating_sub(HISTORY + 1);
        if reset > 0 && matches!(self.path.ops[reset], Op::Fill(_)) {
            for old in self.path.ops.drain(..reset) {
                if let Op::Stroke(_, points) = old {
                    self.points -= points.len();
                }
            }
        }
    }
    pub fn fill(&mut self, value: u8) {
        self.drawing = false;
        if let Some(Op::Fill(v)) = self.path.ops.last()
            && *v == value
        {
            return;
        }
        self.save(Op::Fill(value));
        self.coverage.fill(value);
    }
    pub fn full(&self) -> bool {
        self.points >= POINT_LIMIT
    }
    pub fn draw(&mut self, brush: Brush, point: Point) -> Option<Region> {
        if self.full() {
            return None;
        }
        if !self.drawing {
            self.save(Op::Stroke(brush, vec![point]));
            self.points += 1;
            self.drawing = true;
            return Some(self.coverage.segment(brush, point, point));
        }
        let Op::Stroke(current, points) = self.path.ops.last_mut()? else {
            return None;
        };
        let &last = points.last()?;
        if point == last {
            return None;
        }
        points.push(point);
        self.points += 1;
        Some(self.coverage.segment(*current, last, point))
    }
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    pub fn undo(&mut self) {
        self.drawing = false;
        if let Some(previous) = self.undo.pop_back()
            && let Some(op) = self.path.ops.pop()
        {
            if let Op::Stroke(_, points) = &op {
                self.points -= points.len();
            }
            self.redo
                .push((op, std::mem::replace(&mut self.coverage, previous)));
        }
    }
    pub fn redo(&mut self) {
        self.drawing = false;
        if let Some((op, next)) = self.redo.pop() {
            if let Op::Stroke(_, points) = &op {
                self.points += points.len();
            }
            self.undo
                .push_back(std::mem::replace(&mut self.coverage, next));
            self.path.ops.push(op);
        }
    }
}
