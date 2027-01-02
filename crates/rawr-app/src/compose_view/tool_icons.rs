//! Compose symbols share one local coordinate system across the rail and options bar.
use super::ComposeTool;
use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, vec2};

struct Icon<'a> {
    painter: &'a Painter,
    center: Pos2,
    ink: Color32,
    scale: f32,
}

pub(super) fn paint_tool_icon(
    painter: &Painter,
    center: Pos2,
    tool: ComposeTool,
    ink: Color32,
    scale: f32,
) {
    let icon = Icon {
        painter,
        center,
        ink,
        scale,
    };
    use ComposeTool::*;
    match tool {
        MoveTransform => {
            icon.fill(&[(-4.2, -6.4), (-4.2, 4.8), (-0.8, 1.6)]);
            icon.fill(&[(-4.2, -6.4), (-0.8, 1.6), (4.4, 1.2)]);
            icon.fill(&[(-1.5, 1.3), (0.3, 0.7), (3.0, 5.4), (1.2, 6.2)]);
        }
        Marquee => icon.marquee(),
        LassoSelect => {
            painter.add(egui::Shape::ellipse_stroke(
                icon.point(0.4, -1.6),
                vec2(5.6, 3.6) * scale,
                icon.stroke(1.35),
            ));
            icon.dot(-2.3, 1.9, 1.3);
            icon.path(&[(-2.3, 1.9), (-3.5, 4.3), (-1.4, 5.6), (-4.0, 6.4)]);
        }
        PolyLasso => {
            let vertices = [
                (-5.4, -1.6),
                (-1., -5.6),
                (5.6, -3.2),
                (4.2, 2.2),
                (-2., 2.6),
            ];
            icon.outline(&vertices);
            for (x, y) in vertices {
                icon.dot(x, y, 1.15);
            }
            icon.line(-2., 2.6, -4.4, 6.2, 1.35);
        }
        MagicWand => {
            icon.line(-5.8, 5.8, 1.8, -1.8, 1.9);
            for (x, y) in [(0., 3.2), (3.2, 0.), (2., 2.), (2., -2.)] {
                icon.line(3.4 - x, -3.4 - y, 3.4 + x, -3.4 + y, 1.05);
            }
        }
        Crop => {
            icon.path(&[(-4.2, -6.4), (-4.2, 4.2), (6.4, 4.2)]);
            icon.path(&[(-6.4, -4.2), (4.2, -4.2), (4.2, 6.4)]);
        }
        Liquify => icon.waves(),
        PaintBrush => {
            icon.line(5.8, -5.8, 0.2, -0.2, 2.1);
            icon.line(-1.2, -1.2, 1.2, 1.2, 1.35);
            icon.fill(&[(-0.2, -0.2), (-3.5, 1.2), (-5.8, 5.8), (-1.2, 3.5)]);
        }
        Eraser => {
            icon.outline(&[(-5.4, 1.2), (0.6, -4.8), (5.2, -0.2), (-0.8, 5.8)]);
            icon.fill(&[(-5.4, 1.2), (-2.2, -2.), (2.4, 2.6), (-0.8, 5.8)]);
            icon.line(-1., 5.8, 5.6, 5.8, 1.35);
        }
        Gradient => icon.gradient(),
        PaintBucket => {
            icon.outline(&[(-5.4, 0.2), (-0.8, -4.4), (3.8, 0.2), (-0.8, 4.8)]);
            icon.fill(&[(-3.4, 2.2), (1.8, 2.2), (-0.8, 4.8)]);
            icon.path(&[(-3., -2.4), (-2.6, -5.4), (-0.2, -5.4), (0., -3.6)]);
            icon.fill(&[(4.4, 0.8), (5.8, 3.6), (4.4, 5.2), (3., 3.6)]);
        }
        CloneStamp => {
            icon.dot(0., -4.4, 2.1);
            icon.fill(&[(-1.2, -2.8), (1.2, -2.8), (2.2, 1.4), (-2.2, 1.4)]);
            let base = Rect::from_min_max(icon.point(-5.4, 1.2), icon.point(5.4, 3.6));
            painter.rect_filled(base, 1, ink);
            icon.line(-5., 5.4, 5., 5.4, 1.5);
        }
        HealBrush => icon.bandage(),
        DodgeBurn => {
            icon.line(-5.6, 5.6, -0.4, 0.4, 1.8);
            icon.dot(2.2, -2.2, 3.4);
        }
        PatchMove => icon.patch(),
        PenPath => {
            icon.outline(&[(0., -6.2), (4.4, 0.2), (2.4, 4.), (-2.4, 4.), (-4.4, 0.2)]);
            icon.line(0., -6., 0., -0.6, 1.05);
            icon.dot(0., 0.2, 1.15);
            icon.line(-3.2, 5.8, 3.2, 5.8, 1.7);
        }
        Text => {
            icon.line(-5.2, -5.2, 5.2, -5.2, 1.8);
            for x in [-5.2, 5.2] {
                icon.line(x, -5.2, x, -3.2, 1.35);
            }
            icon.line(0., -5.2, 0., 5.6, 1.8);
            icon.line(-2.6, 5.6, 2.6, 5.6, 1.35);
        }
        Shape => {
            let square = Rect::from_min_max(icon.point(-5.6, -5.2), icon.point(1.6, 2.));
            painter.rect_stroke(square, 1, icon.stroke(1.35), StrokeKind::Inside);
            icon.dot(2.4, 2.2, 3.4);
        }
        Eyedropper => {
            icon.line(2., -2., 5.2, -5.2, 3.4);
            icon.line(0., -3., 3., 0., 1.35);
            icon.path(&[
                (0.4, -2.2),
                (-4.6, 2.8),
                (-5.8, 5.8),
                (-2.8, 4.6),
                (2.2, -0.4),
            ]);
        }
    }
}

impl Icon<'_> {
    fn point(&self, x: f32, y: f32) -> Pos2 {
        self.center + vec2(x, y) * self.scale
    }

    fn points(&self, coords: &[(f32, f32)]) -> Vec<Pos2> {
        coords.iter().map(|&(x, y)| self.point(x, y)).collect()
    }

    fn stroke(&self, width: f32) -> Stroke {
        Stroke::new((width * self.scale).max(1.), self.ink)
    }

    fn line(&self, x: f32, y: f32, end_x: f32, end_y: f32, width: f32) {
        self.painter.line_segment(
            [self.point(x, y), self.point(end_x, end_y)],
            self.stroke(width),
        );
    }

    fn dot(&self, x: f32, y: f32, radius: f32) {
        self.painter
            .circle_filled(self.point(x, y), radius * self.scale, self.ink);
    }

    fn path(&self, coords: &[(f32, f32)]) {
        self.painter
            .add(Shape::line(self.points(coords), self.stroke(1.35)));
    }

    fn outline(&self, coords: &[(f32, f32)]) {
        self.painter
            .add(Shape::closed_line(self.points(coords), self.stroke(1.35)));
    }

    fn fill(&self, coords: &[(f32, f32)]) {
        self.painter.add(Shape::convex_polygon(
            self.points(coords),
            self.ink,
            Stroke::NONE,
        ));
    }

    fn marquee(&self) {
        for y in [-4.6, 4.6] {
            for x in [-5.6, -1.2, 3.2] {
                self.line(x, y, x + 2.4, y, 1.35);
            }
            for x in [-5.6, 5.6] {
                self.line(x, y, x, y * 0.5, 1.35);
            }
        }
    }

    fn waves(&self) {
        for dy in [-3., 0., 3.] {
            let wave = (0..=12)
                .map(|i| {
                    let t = i as f32 / 12.;
                    self.point(
                        -5.6 + t * 11.2,
                        dy + (t * std::f32::consts::TAU).sin() * 1.65,
                    )
                })
                .collect();
            let alpha = if dy == 0. { 1. } else { 0.68 };
            self.painter.add(Shape::line(
                wave,
                Stroke::new(1.35 * self.scale, self.ink.gamma_multiply(alpha)),
            ));
        }
    }

    fn gradient(&self) {
        let rect = Rect::from_center_size(self.center, vec2(11.6, 10.6) * self.scale);
        let steps = [0.92, 0.62, 0.34, 0.10];
        let width = rect.width() / steps.len() as f32;
        for (i, alpha) in steps.into_iter().enumerate() {
            let x = rect.left() + i as f32 * width;
            let band = rect.with_min_x(x).with_max_x(x + width);
            self.painter
                .rect_filled(band, 0, self.ink.gamma_multiply(alpha));
        }
        self.painter
            .rect_stroke(rect, 1, self.stroke(1.05), StrokeKind::Inside);
    }

    fn bandage(&self) {
        self.outline(&[
            (-5.8, 1.2),
            (1.2, -5.8),
            (3., -5.8),
            (5.8, -3.),
            (5.8, -1.2),
            (-1.2, 5.8),
            (-3., 5.8),
            (-5.8, 3.),
        ]);
        self.fill(&[(-2., 0.), (0., -2.), (2., 0.), (0., 2.)]);
        for offset in [-3., 3.] {
            self.dot(offset, -offset, 0.7);
        }
    }

    fn patch(&self) {
        let rect = Rect::from_center_size(self.center, vec2(10., 8.2) * self.scale);
        self.painter
            .rect_stroke(rect, 2, self.stroke(1.35), StrokeKind::Inside);
        for x in [-2.6, 0., 2.6] {
            self.line(x, -5.3, x, -3.1, 1.05);
            self.line(x, 3.1, x, 5.3, 1.05);
        }
        for y in [-1.5, 1.5] {
            self.line(-6.2, y, -4., y, 1.05);
            self.line(4., y, 6.2, y, 1.05);
        }
    }
}
