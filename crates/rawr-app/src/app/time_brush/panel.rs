use super::{
    Request, Update,
    blend::{Effect, Mode, Plan},
    filename,
    mask::{Brush, Paint, Region, Size},
};
use crate::{app::ui_develop_view::fit_rect_aspect, i18n::tr, theme::BG_CANVAS};
use egui::{
    Button, Color32, ColorImage, Context, Id, PointerButton, Pos2, Rect, Sense, Slider, Stroke,
    TextureHandle, TextureOptions, Ui, pos2, vec2,
};
use std::path::Path;

const MAX_LAYERS: usize = 4;
pub(super) enum Action {
    None,
    Close,
    Start(Request),
}

struct Layer {
    effect: Effect,
    rendered: Option<Effect>,
    pixels: Vec<u8>,
    texture: Option<TextureHandle>,
    mask: Paint,
    strength: u8,
}

impl Layer {
    fn new(size: Size, effect: Effect) -> Self {
        Self {
            effect,
            rendered: None,
            pixels: Vec::new(),
            texture: None,
            mask: Paint::new(size),
            strength: 100,
        }
    }
    fn plan(&self) -> Plan {
        Plan {
            effect: self.effect,
            strokes: self.mask.path.clone(),
            strength: self.strength,
        }
    }
    /// Only upload changed mask pixels during a stroke. Strength uses texture
    /// tint and does not invalidate either the mask or the exposure preview.
    fn update(&mut self, ctx: &Context, region: Region, red: bool) {
        if self.pixels.is_empty() {
            return;
        }
        let coverage = &self.mask.coverage;
        if coverage.empty() {
            // Avoid rebuilding a fully transparent image on every slider
            // change. The first stroke will initialize the new texture.
            self.texture = None;
            return;
        }
        // A first dab should touch only its local footprint, too.
        if self.texture.is_none() && region != coverage.full_region() {
            let blank = ColorImage::filled(coverage.size, Color32::TRANSPARENT);
            self.texture = Some(ctx.load_texture("time-paint", blank, TextureOptions::LINEAR));
        }
        let [left, top, right, bottom] = region;
        if right <= left || bottom <= top {
            return;
        }
        let dimensions = [right - left, bottom - top];
        let mut pixels = Vec::with_capacity(dimensions[0] * dimensions[1]);
        let rgba = self.pixels.as_chunks::<4>().0;
        for y in top..bottom {
            let range = (y * coverage.size[0] + left)..(y * coverage.size[0] + right);
            let strip = rgba[range.clone()].iter().zip(&coverage.alpha[range]);
            pixels.extend(strip.map(|(&[r, g, b, a], &alpha)| {
                if a == 0 || alpha == 0 {
                    Color32::TRANSPARENT
                } else if red {
                    Color32::from_rgba_unmultiplied(255, 32, 55, alpha / 2)
                } else if alpha == 255 {
                    Color32::from_rgb(r, g, b)
                } else {
                    Color32::from_rgba_unmultiplied(r, g, b, alpha)
                }
            }));
        }
        let image = ColorImage::new(dimensions, pixels);
        if let Some(texture) = &mut self.texture {
            texture.set_partial([left, top], image, TextureOptions::LINEAR);
        } else {
            self.texture = Some(ctx.load_texture("time-paint", image, TextureOptions::LINEAR));
        }
    }
    fn refresh(&mut self, ctx: &Context, red: bool) {
        self.update(ctx, self.mask.coverage.full_region(), red);
    }
}

struct Deck {
    base: TextureHandle,
    names: Vec<String>,
    base_index: usize,
    warnings: Vec<String>,
    layers: Vec<Layer>,
    active: usize,
    brush: Brush,
    red: bool,
    before: bool,
}

impl Deck {
    fn next_preview(&self) -> Option<Effect> {
        std::iter::once(&self.layers[self.active])
            .chain(&self.layers)
            .find(|layer| layer.rendered != Some(layer.effect))
            .map(|layer| layer.effect)
    }
    fn preview(&mut self, ctx: &Context, effect: Effect, pixels: Vec<u8>) {
        if let Some((i, layer)) = self
            .layers
            .iter_mut()
            .enumerate()
            .find(|(_, layer)| layer.effect == effect && layer.rendered != Some(effect))
        {
            layer.pixels = pixels;
            layer.rendered = Some(effect);
            layer.refresh(ctx, self.red && i == self.active);
        }
    }

    fn layer_bar(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.strong(tr("Layers"));
            for index in 0..self.layers.len() {
                if ui
                    .selectable_label(index == self.active, (index + 1).to_string())
                    .on_hover_text(self.layers[index].effect.name())
                    .clicked()
                    && index != self.active
                {
                    if self.red {
                        self.layers[self.active].refresh(ui.ctx(), false);
                    }
                    self.layers[self.active].mask.drawing = false;
                    self.active = index;
                    if self.red {
                        self.layers[self.active].refresh(ui.ctx(), true);
                    }
                }
            }
            if ui
                .add_enabled(self.layers.len() < MAX_LAYERS, Button::new(tr("Add layer")))
                .clicked()
            {
                if self.red {
                    self.layers[self.active].refresh(ui.ctx(), false);
                }
                self.active = self.layers.len();
                let effect = Effect {
                    mode: Mode::Freeze,
                    first: self.base_index,
                    count: 1,
                };
                self.layers.push(Layer::new(self.base.resolution(), effect));
            }
            if ui
                .add_enabled(self.layers.len() > 1, Button::new(tr("Remove layer")))
                .clicked()
            {
                self.layers.remove(self.active);
                self.active = self.active.min(self.layers.len() - 1);
                if self.red {
                    self.layers[self.active].refresh(ui.ctx(), true);
                }
            }
            if !self.warnings.is_empty() {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    tr_format!("{0} skipped", self.warnings.len()),
                )
                .on_hover_text(self.warnings.join("\n"));
            }
        });
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.strong(tr("Exposure"));
        let total = self.names.len();
        let layer = &mut self.layers[self.active];
        let effect = &mut layer.effect;
        egui::Grid::new("time-modes").num_columns(2).show(ui, |ui| {
            for (i, mode) in [Mode::Smooth, Mode::Trails, Mode::Clean, Mode::Freeze]
                .into_iter()
                .enumerate()
            {
                if ui
                    .add_enabled(
                        total >= mode.minimum(),
                        Button::selectable(effect.mode == mode, mode.label()),
                    )
                    .on_disabled_hover_text(tr("Requires at least three aligned frames."))
                    .clicked()
                {
                    effect.mode = mode;
                    effect.clamp(total);
                }
                if i % 2 == 1 {
                    ui.end_row();
                }
            }
        });
        ui.small(match effect.mode {
            Mode::Smooth => tr("Average the selected frames in linear light."),
            Mode::Trails => tr("Keep the brightest sample at each pixel."),
            Mode::Clean => tr("Use the median where the background is visible most of the time."),
            Mode::Freeze => tr("Paint one moment over the other layers."),
        });
        let mut start = effect.first + 1;
        let maximum = total + 1 - effect.mode.minimum();
        let freeze = effect.mode == Mode::Freeze;
        if maximum > 1 {
            ui.add(Slider::new(&mut start, 1..=maximum).text(if freeze {
                tr("Frame")
            } else {
                tr("Start")
            }));
            effect.first = start - 1;
            effect.clamp(total);
        }
        if freeze {
            if ui.button(tr("Use base frame")).clicked() {
                effect.first = self.base_index;
            }
        } else if total - effect.first > effect.mode.minimum() {
            ui.add(
                Slider::new(
                    &mut effect.count,
                    effect.mode.minimum()..=total - effect.first,
                )
                .text(tr("Duration"))
                .suffix(tr(" frames")),
            );
        } else {
            ui.label(tr_format!("Duration · {0} frames", effect.count));
        }
        let end = effect.first + effect.count - 1;
        if freeze {
            ui.small(&self.names[effect.first]);
        } else {
            ui.small(tr_format!(
                "{0} – {1}",
                self.names[effect.first],
                self.names[end]
            ));
        }
        ui.add(
            Slider::new(&mut layer.strength, 1..=100)
                .text(tr("Opacity"))
                .suffix("%"),
        );
        ui.separator();
        ui.strong(tr("Mask"));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.brush.erase, false, tr("Paint"));
            ui.selectable_value(&mut self.brush.erase, true, tr("Erase"));
            if ui.checkbox(&mut self.red, tr("Overlay")).changed() {
                layer.refresh(ui.ctx(), self.red);
            }
        });
        let mut radius = self.brush.radius * 100.;
        let mut softness = self.brush.softness * 100.;
        if ui
            .add(
                Slider::new(&mut radius, 0.2..=18.)
                    .logarithmic(true)
                    .text(tr("Radius"))
                    .suffix("%"),
            )
            .changed()
        {
            self.brush.radius = radius / 100.;
        }
        if ui
            .add(
                Slider::new(&mut softness, 0.0..=100.)
                    .text(tr("Softness"))
                    .suffix("%"),
            )
            .changed()
        {
            self.brush.softness = softness / 100.;
        }
        ui.horizontal_wrapped(|ui| {
            let mut changed = true;
            if ui.button(tr("Fill")).clicked() {
                layer.mask.fill(255);
            } else if ui
                .add_enabled(!layer.mask.coverage.empty(), Button::new(tr("Clear")))
                .clicked()
            {
                layer.mask.fill(0);
            } else if ui
                .add_enabled(layer.mask.can_undo(), Button::new(tr("Undo")))
                .clicked()
            {
                layer.mask.undo();
            } else if ui
                .add_enabled(layer.mask.can_redo(), Button::new(tr("Redo")))
                .clicked()
            {
                layer.mask.redo();
            } else {
                changed = false;
            }
            if changed {
                layer.refresh(ui.ctx(), self.red);
            }
        });
        ui.small(tr(
            "Paint on the photo or fill the mask. Hold Alt to reverse the brush.",
        ));
        if layer.mask.full() {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                tr("Stroke limit reached. Apply this mask or undo a stroke."),
            );
        }
        ui.checkbox(&mut self.before, tr("Show base photo"));
    }

    fn canvas(&mut self, ui: &mut Ui, height: f32) {
        let size = vec2(ui.available_width(), height);
        let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
        let bounds = fit_rect_aspect(outer, self.base.resolution_vec2());
        let response = ui.interact(
            bounds,
            ui.scope_id().with("time-paint"),
            Sense::click_and_drag(),
        );
        let unit = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 2., BG_CANVAS);
        painter.image(self.base.id(), bounds, unit, Color32::WHITE);
        let (down, alt) = ui.input(|i| (i.pointer.primary_down(), i.modifiers.alt));
        let mut brush = self.brush;
        brush.erase ^= alt;
        let layer = &mut self.layers[self.active];
        let paint = down && response.is_pointer_button_down_on()
            || response.clicked_by(PointerButton::Primary)
            || layer.mask.drawing && response.drag_stopped_by(PointerButton::Primary);
        if !self.before
            && paint
            && let Some(point) = response.interact_pointer_pos()
        {
            let uv = (bounds.clamp(point) - bounds.min) / bounds.size();
            if let Some(area) = layer.mask.draw(brush, [uv.x, uv.y]) {
                layer.update(ui.ctx(), area, self.red);
            }
        }
        if !down || !paint || self.before {
            layer.mask.drawing = false;
        }
        if self.before {
            return;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(texture) = &layer.texture
                && !layer.mask.coverage.empty()
            {
                let tint = if self.red && i == self.active {
                    Color32::WHITE
                } else {
                    Color32::from_white_alpha((layer.strength as f32 * 2.55).round() as u8)
                };
                painter.image(texture.id(), bounds, unit, tint);
            }
        }
        if let Some(p) = response.hover_pos() {
            let radius = brush.radius * bounds.width().max(bounds.height());
            painter.circle_stroke(p, radius, Stroke::new(3., Color32::BLACK));
            let ink = if brush.erase {
                Color32::LIGHT_RED
            } else {
                Color32::WHITE
            };
            painter.circle_stroke(p, radius, Stroke::new(1.5, ink));
            painter.circle_filled(p, 1.5, ink);
        }
    }

    fn show(&mut self, ui: &mut Ui, height: f32, preview_pending: bool) -> Action {
        self.layer_bar(ui);
        let h = (height - 110.).clamp(170., 720.);
        if ui.available_width() >= 675. {
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(ui.available_width() - 282.);
                    self.canvas(ui, h);
                });
                egui::ScrollArea::vertical()
                    .id_salt("time-settings")
                    .max_height(h)
                    .show(ui, |ui| {
                        ui.set_width(253.);
                        self.controls(ui);
                    });
            });
        } else {
            self.canvas(ui, h.min(315.));
            self.controls(ui);
        }
        let waiting = preview_pending || self.next_preview().is_some();
        let mut action = Action::None;
        ui.horizontal_wrapped(|ui| {
            let n = self
                .layers
                .iter()
                .filter(|l| !l.mask.coverage.empty())
                .count();
            if ui
                .add_enabled(
                    n > 0 && !waiting,
                    Button::new(tr_format!("Add to Compose ({0})", n)),
                )
                .on_disabled_hover_text(tr("Paint at least one mask and wait for the preview."))
                .clicked()
            {
                let layers = self
                    .layers
                    .iter()
                    .filter(|l| !l.mask.coverage.empty())
                    .map(Layer::plan)
                    .collect();
                action = Action::Start(Request::Apply(layers));
            }
            if waiting {
                ui.spinner();
                ui.small(tr("Updating exposure…"));
            } else {
                ui.small(tr_format!(
                    "{0} frames in Library order · Only painted layers will be added.",
                    self.names.len()
                ));
            }
        });
        action
    }
}

pub(super) struct Panel {
    title: String,
    auto: bool,
    pub(super) busy: Option<String>,
    error: Option<String>,
    deck: Option<Deck>,
}
impl Panel {
    pub(super) fn new(base: &Path, n: usize) -> Self {
        Self {
            title: tr_format!("Base {0} · {1} selected", filename(base), n),
            auto: true,
            busy: None,
            error: None,
            deck: None,
        }
    }
    pub(super) fn receive(&mut self, ctx: &Context, msg: Update) {
        match msg {
            Update::Progress(s) => self.busy = Some(s),
            Update::Ready {
                names,
                warnings,
                base,
                base_index,
            } => {
                let layer = Layer::new(base.resolution(), Effect::all(names.len()));
                self.deck = Some(Deck {
                    base,
                    names,
                    base_index,
                    warnings,
                    layers: vec![layer],
                    active: 0,
                    brush: Brush::default(),
                    red: false,
                    before: false,
                });
                self.busy = None;
            }
            Update::Preview(effect, pixels) => {
                if let Some(deck) = &mut self.deck {
                    deck.preview(ctx, effect, pixels);
                }
            }
            Update::Retry(e) => {
                self.error = Some(e);
                self.busy = None;
            }
            Update::Layers(_) | Update::Failed(_) => unreachable!(),
        }
    }
    pub(super) fn next_preview(&self) -> Option<Effect> {
        if self.busy.is_some() {
            return None;
        }
        self.deck.as_ref()?.next_preview()
    }
    fn setup(&mut self, ui: &mut Ui) -> Action {
        ui.label(tr("Blend motion from a burst or freeze one moment. Paint up to four masks, then edit them in Compose."));
        ui.checkbox(&mut self.auto, tr("Align frames automatically"));
        ui.small(if self.auto {
            tr("Frames without a reliable match will be skipped.")
        } else {
            tr("Use only with a fixed camera and matching framing.")
        });
        ui.small(tr("Time Brush uses each photo’s Develop settings. Large bursts may need temporary disk space."));
        if ui.button(tr("Prepare burst")).clicked() {
            self.busy = Some(tr("Preparing frames…").into());
            self.error = None;
            return Action::Start(Request::Analyze(self.auto));
        }
        Action::None
    }

    pub(super) fn show(&mut self, ctx: &Context, preview_pending: bool) -> Action {
        let mut action = Action::None;
        let modal = egui::Modal::new(Id::unique("time-brush")).show(ctx, |ui| {
            let size = ctx.content_rect().size() - vec2(60., 80.);
            let editing = self.deck.is_some() && self.busy.is_none();
            ui.set_width(size.x.clamp(290., if editing { 1240. } else { 480. }));
            ui.horizontal_wrapped(|ui| {
                ui.heading(tr("Time Brush"));
                ui.label(&self.title);
                if ui.button(tr("Cancel")).clicked() {
                    action = Action::Close;
                }
            });
            egui::ScrollArea::vertical()
                .max_height((size.y - 36.).max(125.))
                .show(ui, |ui| {
                    if let Some(error) = &self.error {
                        ui.colored_label(ui.visuals().warn_fg_color, error);
                    }
                    if let Some(s) = &self.busy {
                        ui.horizontal_wrapped(|ui| {
                            ui.spinner();
                            ui.label(s);
                        });
                    } else if let Some(deck) = &mut self.deck {
                        if let Action::Start(request) = deck.show(ui, size.y, preview_pending) {
                            action = Action::Start(request);
                            self.error = None;
                            self.busy = Some(tr("Rendering full-size layers…").into());
                        }
                    } else if matches!(action, Action::None) {
                        action = self.setup(ui);
                    }
                });
        });
        // A misplaced click just beyond the painting area should not throw
        // away the work. Explicit Cancel and Escape remain available.
        if modal.should_close() && !(modal.backdrop_response.clicked() && self.deck.is_some()) {
            Action::Close
        } else {
            action
        }
    }
}
