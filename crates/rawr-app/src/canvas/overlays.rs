use super::Canvas;
use super::types::{
    CanvasAction, CropGuideOverlay, Gesture, ImageRect, MAX_UPRIGHT_GUIDES, mask_index,
};
use crate::develop_panel::ActiveCanvasTool as Tool;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::SliderResult;
use egui::{
    Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};
use rawr_core::{EditRecipe, PhotoMetadata, SubMask};

impl Canvas {
    pub(super) fn tool_pill(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        recipe: &mut EditRecipe,
        edit: &mut SliderResult,
    ) {
        let (tool, hint, done_label): (String, String, &'static str) = match self.tool {
            Tool::Crop => (
                tr("Crop").to_owned(),
                if rect.width() > 420. {
                    format!("- {} - Shift+O", tr(self.crop_guide.label()))
                } else {
                    format!("- {}", tr(self.crop_guide.label()))
                },
                tr("Done  Esc"),
            ),
            Tool::WbEyedropper => (
                tr("WB Eyedropper").to_owned(),
                tr("- Click neutral gray - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::TargetedAdjustment(target) => (
                tr_format!("Targeted {0}", tr(target.label())),
                tr("- Drag up/down on photo - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::PointColorPicker => (
                tr("Point Color").to_owned(),
                tr("- Click exact color to sample - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::ColorAnchorPicker => (
                tr("Color Anchors").to_owned(),
                tr("- Click a color to protect - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::LensBlurFocusPicker => (
                tr("Lens Blur Focus").to_owned(),
                tr("- Click subject to set focal plane - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::GuidedUpright => (
                tr_format!(
                    "Guided Upright ({0}/{1})",
                    recipe.geometry.upright_guides.len(),
                    MAX_UPRIGHT_GUIDES
                ),
                tr("- Draw 2-4 lines").to_owned(),
                tr("Done"),
            ),
            Tool::RedEye { .. } => (
                tr("Red-Eye").to_owned(),
                tr("- Click pupil to darken - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectBox => (
                tr("AI Object Box").to_owned(),
                tr("- Drag box or click +/- pts - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectBrush => (
                tr("AI Object Brush").to_owned(),
                tr("- Paint object, Alt/R-click = Exclude").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectPoints => (
                tr("AI Object Points").to_owned(),
                tr("- Click + Add, Alt/R-click - Exclude").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectRemoveBrush { .. } => (
                tr("AI Remove").to_owned(),
                tr("- Paint object to remove").to_owned(),
                tr("Done"),
            ),
            Tool::MaskLinear(_) => (
                tr("Linear").to_owned(),
                tr("Drag from full effect to zero").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::MaskRadial(_) => (
                tr("Radial").to_owned(),
                tr("Drag out from the center").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::MaskDepth(_) => (
                tr("Depth Point").to_owned(),
                tr("Click or drag on the photo").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::Relight(_) => (
                tr("3D Relighting").to_owned(),
                tr("Drag a light or its direction handle").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::MatteBackground { .. } => (
                tr("Background Color").to_owned(),
                tr("- Click exact color to sample - Esc done").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::MaskBrush { .. } => (
                tr("Brush").to_owned(),
                tr("Drag to paint the mask").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::RefineEdge { .. } => (
                tr("Refine Edge Brush").to_owned(),
                tr("Refine hair and fur").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::SpotHeal { is_heal, .. } => (
                if is_heal { tr("Heal") } else { tr("Clone") }.to_owned(),
                tr("Click to add - Drag to refine").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::PanZoom => return,
        };
        paint_glass_pill(ui.painter(), rect, theme::BORDER_HAIRLINE);
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(rect.shrink2(vec2(9., 3.)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
            |ui| {
                ui.label(egui::RichText::new(tool).strong());
                if rect.width() > 315. {
                    ui.label(
                        egui::RichText::new(hint)
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(done_label).corner_radius(12))
                        .clicked()
                    {
                        if matches!(self.tool, Tool::AiObjectRemoveBrush { .. }) {
                            self.remove_strokes.clear();
                        }
                        self.tool = Tool::PanZoom;
                    }
                    if self.tool == Tool::Crop
                        && ui
                            .add(egui::Button::new(tr("Guide")).small().corner_radius(10))
                            .on_hover_text(tr("Cycle crop overlay guide (Shift+O)"))
                            .clicked()
                    {
                        self.crop_guide = self.crop_guide.next();
                    }
                    if self.tool == Tool::GuidedUpright {
                        if ui
                            .add_enabled(
                                !recipe.geometry.upright_guides.is_empty(),
                                egui::Button::new(tr("Clear")).small().corner_radius(10),
                            )
                            .clicked()
                        {
                            recipe.geometry.upright_guides.clear();
                            edit.changed = true;
                            edit.committed = true;
                        }
                        if ui
                            .add_enabled(
                                recipe.geometry.upright_guides.len() >= 2,
                                egui::Button::new(
                                    egui::RichText::new(tr("Solve")).color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO)
                                .corner_radius(10),
                            )
                            .on_hover_text(tr("Solve perspective transform from drawn guide lines"))
                            .clicked()
                        {
                            self.pending_action = Some(CanvasAction::SolveGuidedUpright);
                        }
                    }
                    if matches!(self.tool, Tool::AiObjectRemoveBrush { .. }) {
                        let has_strokes = !self.remove_strokes.is_empty();
                        if ui
                            .add_enabled(
                                has_strokes,
                                egui::Button::new(tr("Clear")).small().corner_radius(10),
                            )
                            .clicked()
                        {
                            self.remove_strokes.clear();
                        }
                        if ui
                            .add_enabled(
                                has_strokes,
                                egui::Button::new(
                                    egui::RichText::new(tr("Remove Object")).color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO)
                                .corner_radius(10),
                            )
                            .on_hover_text(tr("Run AI content-aware removal over painted strokes"))
                            .clicked()
                        {
                            let strokes = std::mem::take(&mut self.remove_strokes);
                            self.pending_action = Some(CanvasAction::RunAiObjectRemove { strokes });
                        }
                    }
                });
            },
        );
    }

    pub(super) fn paint_tool(
        &self,
        p: &Painter,
        image: ImageRect,
        recipe: &EditRecipe,
        sub: usize,
        pointer: Option<Pos2>,
    ) {
        let tool = self.tool;
        let crop_guide = self.crop_guide;
        let gesture = self.gesture;
        let bright = Stroke::new(1.4, Color32::WHITE);
        let dark = Stroke::new(3., Color32::from_black_alpha(150));
        let handle = |pos| {
            p.circle(pos, 4., Color32::WHITE, Stroke::new(1.5, theme::BG_CANVAS));
        };
        let circle = |pos, r| {
            p.circle_stroke(pos, r, dark);
            p.circle_stroke(pos, r, bright);
        };
        let component = mask_index(tool)
            .and_then(|i| recipe.masks.get(i))
            .and_then(|m| m.sub_masks.get(sub));
        match (tool, component) {
            (Tool::ColorAnchorPicker, _) => {
                let aspect = image.0.width() / image.0.height().max(1.);
                for (idx, a) in recipe.color_anchors.iter().enumerate() {
                    if let Some(uv) =
                        rawr_gpu::anchor_preview_uv(&recipe.geometry, aspect, a.source_uv)
                    {
                        let center = image.point(uv);
                        if a.radius > 0. && a.enabled {
                            circle(center, image.0.height() * a.radius * 0.01);
                        }
                        p.circle_filled(center, 9., Color32::from_black_alpha(180));
                        p.circle_stroke(center, 9., bright);
                        p.text(
                            center,
                            Align2::CENTER_CENTER,
                            (idx + 1).to_string(),
                            FontId::proportional(11.),
                            if a.enabled {
                                Color32::WHITE
                            } else {
                                theme::TEXT_MUTED
                            },
                        );
                    }
                }
            }
            (Tool::Relight(index), _) => {
                if let Some(scene) = &recipe.relight {
                    super::relight::paint_lights(p, image, scene, index);
                }
            }
            (Tool::Crop, _) => {
                let crop = image.crop(recipe.geometry.crop_rect);
                let full = image.0;
                for rect in [
                    Rect::from_min_max(full.min, pos2(full.right(), crop.top())),
                    Rect::from_min_max(pos2(full.left(), crop.bottom()), full.max),
                    Rect::from_min_max(pos2(full.left(), crop.top()), crop.left_bottom()),
                    Rect::from_min_max(crop.right_top(), pos2(full.right(), crop.bottom())),
                ] {
                    p.rect_filled(rect, 0, Color32::from_black_alpha(165));
                }
                for stroke in [dark, bright] {
                    p.rect_stroke(crop, 0, stroke, StrokeKind::Middle);
                }
                let guide = Stroke::new(1., Color32::from_white_alpha(155));
                let sub_guide = Stroke::new(0.9, Color32::from_white_alpha(120));
                match crop_guide {
                    CropGuideOverlay::RuleOfThirds => {
                        for t in [1. / 3., 2. / 3.] {
                            p.vline(crop.left() + crop.width() * t, crop.y_range(), guide);
                            p.hline(crop.x_range(), crop.top() + crop.height() * t, guide);
                        }
                    }
                    CropGuideOverlay::GoldenRatio => {
                        for t in [0.381_966, 0.618_034] {
                            p.vline(crop.left() + crop.width() * t, crop.y_range(), guide);
                            p.hline(crop.x_range(), crop.top() + crop.height() * t, guide);
                        }
                    }
                    CropGuideOverlay::Diagonals => {
                        let a = crop.left_top();
                        let b = crop.right_bottom();
                        p.line_segment([a, b], guide);
                        p.line_segment([crop.left_bottom(), crop.right_top()], guide);
                        let w = crop.width();
                        let h = crop.height();
                        let denom = w * w + h * h;
                        if denom > 1e-4 {
                            let diag = b - a;
                            let t1 = (w * w) / denom;
                            let t2 = (h * h) / denom;
                            p.line_segment([crop.right_top(), a + diag * t1], sub_guide);
                            p.line_segment([crop.left_bottom(), a + diag * t2], sub_guide);
                        }
                    }
                    CropGuideOverlay::Grid => {
                        for i in 1..6 {
                            let t = i as f32 / 6.0;
                            p.vline(crop.left() + crop.width() * t, crop.y_range(), sub_guide);
                            p.hline(crop.x_range(), crop.top() + crop.height() * t, sub_guide);
                        }
                    }
                    CropGuideOverlay::Off => (),
                }
                for pos in [
                    crop.left_top(),
                    crop.right_top(),
                    crop.left_bottom(),
                    crop.right_bottom(),
                    crop.left_center(),
                    crop.right_center(),
                    crop.center_top(),
                    crop.center_bottom(),
                ] {
                    handle(pos);
                }
            }
            (Tool::TargetedAdjustment(_), _) => {
                if let Some(Gesture::Targeted { start_uv, .. }) = gesture {
                    let c = image.point(start_uv);
                    circle(c, 7.);
                    handle(c);
                }
            }
            (Tool::GuidedUpright, _) => {
                let cyan = Stroke::new(2.0, Color32::from_rgb(34, 211, 238));
                for guide in &recipe.geometry.upright_guides {
                    let a = image.point(guide.start);
                    let b = image.point(guide.end);
                    p.line_segment([a, b], dark);
                    p.line_segment([a, b], cyan);
                    handle(a);
                    handle(b);
                }
                if let Some(Gesture::UprightGuide { start, current }) = gesture {
                    let a = image.point(start);
                    let b = image.point(current);
                    p.line_segment([a, b], dark);
                    p.line_segment([a, b], cyan);
                    handle(a);
                    handle(b);
                }
            }
            (Tool::RedEye { radius }, _) => {
                let ruby = Stroke::new(1.6, Color32::from_rgb(244, 63, 94));
                for patch in &recipe.red_eyes {
                    let c = image.point(patch.center);
                    let r = (patch.radius * image.0.height()).max(4.0);
                    p.circle_stroke(c, r, dark);
                    p.circle_stroke(c, r, ruby);
                    p.circle_filled(c, 2.0, Color32::from_rgb(244, 63, 94));
                }
                if let Some(pos) = pointer.filter(|pt| image.0.contains(*pt)) {
                    let r = (radius * image.0.height()).max(4.0);
                    circle(pos, r);
                }
            }
            (Tool::AiObjectBox | Tool::AiObjectBrush | Tool::AiObjectPoints, _) => {
                let indigo = Stroke::new(2.0, Color32::from_rgb(129, 140, 248));
                let draw_dashed_box = |rect: Rect, fill_alpha: u8, show_handles: bool| {
                    p.rect_filled(
                        rect,
                        0,
                        Color32::from_rgba_unmultiplied(99, 102, 241, fill_alpha),
                    );
                    let edges = [
                        (rect.left_top(), rect.right_top()),
                        (rect.right_top(), rect.right_bottom()),
                        (rect.right_bottom(), rect.left_bottom()),
                        (rect.left_bottom(), rect.left_top()),
                    ];
                    for (a, b) in edges {
                        draw_dashed_segment(p, a, b, 8.0, 5.0, dark);
                        draw_dashed_segment(p, a, b, 8.0, 5.0, indigo);
                    }
                    if show_handles {
                        for corner in [
                            rect.left_top(),
                            rect.right_top(),
                            rect.left_bottom(),
                            rect.right_bottom(),
                        ] {
                            handle(corner);
                        }
                    }
                };

                if let Some(Gesture::ObjectBox { start, current }) = gesture {
                    let rect = Rect::from_two_pos(image.point(start), image.point(current));
                    draw_dashed_box(rect, 36, true);
                } else if let Some(box_uv) = self.object_prompt_box {
                    let rect = Rect::from_two_pos(
                        image.point([box_uv[0], box_uv[1]]),
                        image.point([box_uv[2], box_uv[3]]),
                    );
                    if rect.width() > 2.0 && rect.height() > 2.0 {
                        draw_dashed_box(rect, 18, false);
                    }
                }

                let guide_glow =
                    Stroke::new(6.0, Color32::from_rgba_unmultiplied(56, 189, 248, 86));
                let guide_core =
                    Stroke::new(2.0, Color32::from_rgba_unmultiplied(129, 140, 248, 210));
                for stroke in &self.object_prompt_strokes {
                    if stroke.len() >= 2 {
                        let pts: Vec<Pos2> = stroke.iter().map(|&uv| image.point(uv)).collect();
                        p.add(Shape::line(pts.clone(), guide_glow));
                        p.add(Shape::line(pts, guide_core));
                    }
                }
                if self.object_prompt_active_stroke.len() >= 2 {
                    let live_glow =
                        Stroke::new(9.0, Color32::from_rgba_unmultiplied(56, 189, 248, 138));
                    let live_core =
                        Stroke::new(2.5, Color32::from_rgba_unmultiplied(224, 242, 254, 235));
                    let pts: Vec<Pos2> = self
                        .object_prompt_active_stroke
                        .iter()
                        .map(|&uv| image.point(uv))
                        .collect();
                    p.add(Shape::line(pts.clone(), live_glow));
                    p.add(Shape::line(pts, live_core));
                }

                for pt in &self.object_prompt_points {
                    let c = image.point(pt.uv);
                    let radius = 7.5;
                    let fill = if pt.positive {
                        Color32::from_rgb(16, 185, 129)
                    } else {
                        Color32::from_rgb(225, 29, 72)
                    };
                    p.circle_stroke(
                        c,
                        radius + 1.2,
                        Stroke::new(2.6, Color32::from_black_alpha(200)),
                    );
                    p.circle_filled(c, radius, fill);
                    p.circle_stroke(c, radius, Stroke::new(1.4, Color32::WHITE));
                    let glyph = Stroke::new(1.8, Color32::WHITE);
                    let arm = 3.5;
                    p.line_segment([pos2(c.x - arm, c.y), pos2(c.x + arm, c.y)], glyph);
                    if pt.positive {
                        p.line_segment([pos2(c.x, c.y - arm), pos2(c.x, c.y + arm)], glyph);
                    }
                }

                if tool == Tool::AiObjectBrush
                    && let Some(pos) = pointer.filter(|pt| image.0.contains(*pt))
                {
                    circle(pos, 10.0);
                }
            }
            (Tool::AiObjectRemoveBrush { radius }, _) => {
                let ruby_fill = Color32::from_rgba_unmultiplied(244, 63, 94, 96);
                for &[u, v, rad] in &self.remove_strokes {
                    let r = (rad * image.0.height()).max(2.0);
                    p.circle_filled(image.point([u, v]), r, ruby_fill);
                }
                if let Some(pos) = pointer.filter(|pt| image.0.contains(*pt)) {
                    let r = (radius * image.0.height()).max(3.0);
                    circle(pos, r);
                }
            }
            (Tool::MatteBackground { radius, .. }, Some(component)) => {
                if let Some(edges) = component.subject_edges() {
                    for sample in edges
                        .settings
                        .background_samples
                        .iter()
                        .take(rawr_core::MAX_MATTE_SAMPLES)
                        .filter(|s| s.valid())
                    {
                        let pos = image.point(sample.point);
                        p.circle_stroke(pos, sample.radius * image.0.height(), dark);
                        p.circle(pos, 6., Color32::from_rgb(27, 105, 163), bright);
                        p.line_segment([pos - Vec2::X * 3., pos + Vec2::X * 3.], bright);
                    }
                }
                if let Some(pos) = pointer.filter(|pt| image.0.contains(*pt)) {
                    circle(pos, (radius * image.0.height()).max(3.));
                }
            }
            (Tool::MaskDepth(_), Some(component)) => {
                if let Some(depth) = component.depth_selection() {
                    let center = image.point(depth.point);
                    circle(center, 8.0);
                    for axis in [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y] {
                        let tick = [center + axis * 5., center + axis * 11.];
                        p.line_segment(tick, dark);
                        p.line_segment(tick, bright);
                    }
                }
            }
            (Tool::MaskLinear(_), Some(SubMask::LinearGradient { start, end, .. })) => {
                let a = image.point(*start);
                let b = image.point(*end);
                for stroke in [dark, bright] {
                    p.line_segment([a, b], stroke);
                }
                handle(a);
                handle(b);
            }
            (
                Tool::MaskRadial(_),
                Some(SubMask::RadialGradient {
                    center,
                    radius,
                    angle_rad,
                    ..
                }),
            ) => {
                let c = image.point(*center);
                let r = image.0.size() * Vec2::from(*radius);
                let rotation = egui::emath::Rot2::from_angle(*angle_rad);
                let points: Vec<_> = (0..96)
                    .map(|i| {
                        c + rotation * (Vec2::angled(std::f32::consts::TAU * i as f32 / 96.) * r)
                    })
                    .collect();
                p.add(Shape::closed_line(points.clone(), dark));
                p.add(Shape::closed_line(points, bright));
                handle(c);
            }
            (
                Tool::MaskBrush {
                    radius, feather, ..
                }
                | Tool::RefineEdge {
                    radius, feather, ..
                },
                _,
            ) => {
                if let Some(pos) = pointer.filter(|p| image.0.contains(*p)) {
                    let r = radius * image.0.height();
                    circle(pos, r);
                    circle(pos, (r * (1. - feather)).max(1.));
                }
            }
            (Tool::SpotHeal { .. }, _) => {
                for spot in &recipe.spots {
                    let a = image.point(spot.target);
                    let b = image.point(spot.source);
                    let r = spot.radius * image.0.height();
                    for stroke in [dark, bright] {
                        p.line_segment([a, b], stroke);
                    }
                    circle(a, r);
                    circle(b, r);
                    handle(b);
                }
            }
            _ => (),
        }
    }
}

fn draw_dashed_segment(p: &Painter, a: Pos2, b: Pos2, dash: f32, gap: f32, stroke: Stroke) {
    let delta = b - a;
    let total = delta.length();
    if total < 1e-3 {
        return;
    }
    let dir = delta / total;
    let mut dist = 0.0;
    while dist < total {
        let seg_end = (dist + dash).min(total);
        p.line_segment([a + dir * dist, a + dir * seg_end], stroke);
        dist += dash + gap;
    }
}

const HUD_HEIGHT: f32 = 28.;
const BOTTOM_INSET: f32 = 12.;

impl Canvas {
    /// Stack transient badges above the HUD only when it is actually visible.
    pub fn bottom_badge_y(&self, rect: Rect) -> f32 {
        let bottom = rect.bottom() - BOTTOM_INSET;
        if self.hud && self.tool == Tool::PanZoom {
            bottom - HUD_HEIGHT - 6.
        } else {
            bottom
        }
    }
}

fn paint_glass_pill(p: &Painter, rect: Rect, border: Color32) {
    p.rect(
        rect,
        rect.height() / 2.,
        Color32::from_rgba_unmultiplied(18, 19, 22, 224),
        Stroke::new(1., border),
        StrokeKind::Inside,
    );
}

pub(super) fn paint_photo_info(p: &Painter, rect: Rect, meta: &PhotoMetadata, zoom: f32) {
    let font = FontId::proportional(11.5);
    let readout = p.layout_no_wrap(
        format!("{:.0}%", zoom * 100.),
        font.clone(),
        theme::ACCENT_COPPER,
    );
    let available = rect.width() - 2. * BOTTOM_INSET - 24. - readout.size().x;
    if available < 0. || rect.height() < HUD_HEIGHT + BOTTOM_INSET {
        return;
    }

    // Reserve the zoom and exposure before eliding a long filename.
    let mut fields = Vec::new();
    if let Some(value) = meta.aperture {
        fields.push(format!("f/{value:.1}"));
    }
    if let Some(shutter) = meta
        .shutter_speed
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        fields.push(shutter.to_owned());
    }
    if let Some(iso) = meta.iso {
        fields.push(format!("ISO {iso}"));
    }
    let show_name = !meta.display_name.is_empty() && available >= 40.;
    let details = loop {
        let mut text = String::new();
        if show_name {
            text.push_str("  ·  ");
        }
        for field in &fields {
            text.push_str(field);
            text.push_str("  ·  ");
        }
        let galley = p.layout_no_wrap(text, font.clone(), Color32::PLACEHOLDER);
        if galley.size().x <= available - if show_name { 28. } else { 0. } || fields.is_empty() {
            break galley;
        }
        fields.pop();
    };
    let mut name = egui::text::LayoutJob::simple_singleline(
        if show_name {
            meta.display_name.clone()
        } else {
            String::new()
        },
        font,
        theme::TEXT_PRIMARY,
    );
    name.wrap = egui::text::TextWrapping::truncate_at_width(available - details.size().x);
    let name = p.layout_job(name);
    let width = name.size().x + details.size().x + readout.size().x + 24.;
    let pill = Align2::CENTER_BOTTOM.anchor_size(
        rect.center_bottom() - vec2(0., BOTTOM_INSET),
        vec2(width, HUD_HEIGHT),
    );
    paint_glass_pill(p, pill, theme::BORDER_HAIRLINE);
    let mut x = pill.left() + 12.;
    for (galley, ink) in [
        (name, theme::TEXT_PRIMARY),
        (details, Color32::from_rgb(193, 196, 203)),
        (readout, theme::ACCENT_COPPER),
    ] {
        let pos = pos2(x, pill.center().y - galley.size().y * 0.5);
        x += galley.size().x;
        p.galley(pos, galley, ink);
    }
}

pub fn paint_pill_badge(p: &Painter, anchor: Pos2, align: Align2, text: &str) -> Rect {
    let galley = p.layout(
        text.into(),
        FontId::proportional(11.5),
        theme::TEXT_PRIMARY,
        (p.clip_rect().width() - 48.).max(1.),
    );
    let rect = align.anchor_size(anchor, galley.size() + vec2(24., 10.));
    paint_glass_pill(p, rect, theme::ACCENT_COPPER);
    p.galley(rect.min + vec2(12., 5.), galley, theme::TEXT_PRIMARY);
    rect
}
