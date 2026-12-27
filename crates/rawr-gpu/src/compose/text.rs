use super::blur::gaussian_blur_r8_in_place;
use super::cpu_blend::{f32_to_u8, sample_bilinear_r8};
use super::selection::morph_r8_fractional;
use super::shapes::composite_over_rgba;
use ab_glyph::{Font, FontArc, GlyphId, PxScale, ScaleFont, point};
use rawr_core::{TextAlign, TextLayerSpec};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FontCacheKey {
    family: String,
    bold: bool,
    italic: bool,
}

#[derive(Clone)]
pub(super) struct ResolvedTextFont {
    pub(super) font: FontArc,
    faux_bold: bool,
    faux_italic: bool,
}

fn embedded_fallback_font(mono: bool) -> FontArc {
    static EMBEDDED_SANS: OnceLock<FontArc> = OnceLock::new();
    static EMBEDDED_MONO: OnceLock<FontArc> = OnceLock::new();
    if mono {
        EMBEDDED_MONO
            .get_or_init(|| {
                FontArc::try_from_slice(epaint_default_fonts::HACK_REGULAR)
                    .expect("embedded HACK_REGULAR TTF must parse")
            })
            .clone()
    } else {
        EMBEDDED_SANS
            .get_or_init(|| {
                FontArc::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
                    .expect("embedded UBUNTU_LIGHT TTF must parse")
            })
            .clone()
    }
}

fn try_load_font_file(path: &Path) -> Option<FontArc> {
    let bytes = fs::read(path).ok()?;
    FontArc::try_from_vec(bytes).ok()
}

fn system_font_candidates(
    family_lower: &str,
    bold: bool,
    italic: bool,
) -> Vec<(PathBuf, bool, bool)> {
    let mut out = Vec::new();
    let is_serif = family_lower.contains("serif")
        || family_lower.contains("times")
        || family_lower.contains("georgia");
    let is_mono = family_lower.contains("mono")
        || family_lower.contains("consolas")
        || family_lower.contains("courier")
        || family_lower.contains("menlo")
        || family_lower.contains("hack");

    #[cfg(target_os = "windows")]
    {
        let dir = Path::new("C:\\Windows\\Fonts");
        let push_variant =
            |out: &mut Vec<(PathBuf, bool, bool)>, bi: &str, b: &str, i: &str, reg: &str| {
                if bold && italic {
                    out.push((dir.join(bi), false, false));
                }
                if bold {
                    out.push((dir.join(b), false, italic));
                }
                if italic {
                    out.push((dir.join(i), bold, false));
                }
                out.push((dir.join(reg), bold, italic));
            };

        if is_mono {
            push_variant(
                &mut out,
                "consolaz.ttf",
                "consolab.ttf",
                "consolai.ttf",
                "consola.ttf",
            );
            push_variant(
                &mut out,
                "courbi.ttf",
                "courbd.ttf",
                "couri.ttf",
                "cour.ttf",
            );
        } else if is_serif {
            push_variant(
                &mut out,
                "timesbi.ttf",
                "timesbd.ttf",
                "timesi.ttf",
                "times.ttf",
            );
            push_variant(
                &mut out,
                "georgiaz.ttf",
                "georgiab.ttf",
                "georgiai.ttf",
                "georgia.ttf",
            );
        } else {
            if family_lower != "sans" && !family_lower.is_empty() {
                let stem = family_lower.replace(' ', "");
                out.push((dir.join(format!("{stem}.ttf")), bold, italic));
                out.push((dir.join(format!("{stem}.otf")), bold, italic));
            }
            push_variant(
                &mut out,
                "arialbi.ttf",
                "arialbd.ttf",
                "ariali.ttf",
                "arial.ttf",
            );
            push_variant(
                &mut out,
                "segoeuiz.ttf",
                "segoeuib.ttf",
                "segoeuii.ttf",
                "segoeui.ttf",
            );
            push_variant(
                &mut out,
                "calibriz.ttf",
                "calibrib.ttf",
                "calibrii.ttf",
                "calibri.ttf",
            );
        }
    }

    #[cfg(target_os = "macos")]
    {
        let dirs = [
            Path::new("/System/Library/Fonts"),
            Path::new("/System/Library/Fonts/Supplemental"),
            Path::new("/Library/Fonts"),
        ];
        let names: &[(&str, bool, bool)] = if is_mono {
            &[
                ("Courier New Bold Italic.ttf", false, false),
                ("Courier New Bold.ttf", false, italic),
                ("Courier New Italic.ttf", bold, false),
                ("Courier New.ttf", bold, italic),
                ("Andale Mono.ttf", bold, italic),
            ]
        } else if is_serif {
            &[
                ("Times New Roman Bold Italic.ttf", false, false),
                ("Times New Roman Bold.ttf", false, italic),
                ("Times New Roman Italic.ttf", bold, false),
                ("Times New Roman.ttf", bold, italic),
                ("Georgia.ttf", bold, italic),
            ]
        } else {
            &[
                ("Arial Bold Italic.ttf", false, false),
                ("Arial Bold.ttf", false, italic),
                ("Arial Italic.ttf", bold, false),
                ("Arial.ttf", bold, italic),
                ("SFNS.ttf", bold, italic),
            ]
        };
        for &(name, fb, fi) in names {
            let match_style = (bold && italic && !fb && !fi)
                || (bold && !italic && !fb)
                || (!bold && italic && !fi)
                || (!bold && !italic);
            if match_style || fb || fi {
                for dir in dirs {
                    out.push((dir.join(name), fb, fi));
                }
            }
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let roots = [
            Path::new("/usr/share/fonts/truetype/dejavu"),
            Path::new("/usr/share/fonts/truetype/liberation"),
            Path::new("/usr/share/fonts/truetype/ubuntu"),
            Path::new("/usr/share/fonts/TTF"),
        ];
        let push_linux = |out: &mut Vec<(PathBuf, bool, bool)>,
                          root: &Path,
                          bi: &str,
                          b: &str,
                          i: &str,
                          reg: &str| {
            if bold && italic {
                out.push((root.join(bi), false, false));
            }
            if bold {
                out.push((root.join(b), false, italic));
            }
            if italic {
                out.push((root.join(i), bold, false));
            }
            out.push((root.join(reg), bold, italic));
        };
        for root in roots {
            if is_mono {
                push_linux(
                    &mut out,
                    root,
                    "DejaVuSansMono-BoldOblique.ttf",
                    "DejaVuSansMono-Bold.ttf",
                    "DejaVuSansMono-Oblique.ttf",
                    "DejaVuSansMono.ttf",
                );
            } else if is_serif {
                push_linux(
                    &mut out,
                    root,
                    "DejaVuSerif-BoldItalic.ttf",
                    "DejaVuSerif-Bold.ttf",
                    "DejaVuSerif-Italic.ttf",
                    "DejaVuSerif.ttf",
                );
            } else {
                push_linux(
                    &mut out,
                    root,
                    "DejaVuSans-BoldOblique.ttf",
                    "DejaVuSans-Bold.ttf",
                    "DejaVuSans-Oblique.ttf",
                    "DejaVuSans.ttf",
                );
                push_linux(
                    &mut out,
                    root,
                    "LiberationSans-BoldItalic.ttf",
                    "LiberationSans-Bold.ttf",
                    "LiberationSans-Italic.ttf",
                    "LiberationSans-Regular.ttf",
                );
            }
        }
    }

    out
}

pub(super) fn resolve_text_font(font_family: &str, bold: bool, italic: bool) -> ResolvedTextFont {
    static FONT_CACHE: OnceLock<Mutex<HashMap<FontCacheKey, ResolvedTextFont>>> = OnceLock::new();
    let trimmed = font_family.trim();
    let key = FontCacheKey {
        family: if trimmed.is_empty() {
            "sans".to_owned()
        } else {
            trimmed.to_lowercase()
        },
        bold,
        italic,
    };

    let cache = FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(found) = guard.get(&key)
    {
        return found.clone();
    }

    let resolved = (|| {
        // 1. Explicit font file path (.ttf / .otf).
        let explicit = Path::new(trimmed);
        if !trimmed.is_empty()
            && explicit.is_file()
            && let Some(font) = try_load_font_file(explicit)
        {
            return ResolvedTextFont {
                font,
                faux_bold: bold,
                faux_italic: italic,
            };
        }

        // 2. OS system font lookup for family + weight/style.
        for (candidate, faux_bold, faux_italic) in system_font_candidates(&key.family, bold, italic)
        {
            if candidate.is_file()
                && let Some(font) = try_load_font_file(&candidate)
            {
                return ResolvedTextFont {
                    font,
                    faux_bold,
                    faux_italic,
                };
            }
        }

        // 3. Guaranteed embedded TTF fallback (Ubuntu Light / Hack Regular from epaint_default_fonts).
        let is_mono = key.family.contains("mono")
            || key.family.contains("consolas")
            || key.family.contains("courier")
            || key.family.contains("hack");
        ResolvedTextFont {
            font: embedded_fallback_font(is_mono),
            faux_bold: bold,
            faux_italic: italic,
        }
    })();

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, resolved.clone());
    }
    resolved
}

/// Renders real filled anti-aliased TTF/OTF Unicode typography powered by `ab_glyph` with
/// OS system font resolution (`"Sans"`, `"Serif"`, `"Mono"`, or custom `.ttf`/`.otf` path),
/// embedded `epaint_default_fonts` fallback, bold/italic (real or faux), multi-line `\n` layout,
/// [`TextAlign`], `letter_spacing`, outer stroke, and soft drop shadow.
pub fn render_text_layer(spec: &TextLayerSpec, width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; w * h * 4];
    if spec.text.is_empty() || !spec.font_size_px.is_finite() || spec.font_size_px <= 1.0 {
        return out;
    }

    let font_size = spec.font_size_px.clamp(4.0, 2000.0);
    let resolved = resolve_text_font(&spec.font_family, spec.bold, spec.italic);
    let fallback_sans = embedded_fallback_font(false);
    let fallback_mono = embedded_fallback_font(true);
    let scale = PxScale::from(font_size);
    let scaled_primary = resolved.font.as_scaled(scale);

    let ascent = scaled_primary.ascent();
    let descent = scaled_primary.descent();
    let glyph_height = (ascent - descent).max(font_size * 0.8);
    let line_h = (glyph_height + scaled_primary.line_gap()).max(font_size * 1.18);

    let lines: Vec<&str> = spec.text.split('\n').collect();
    let total_h = (lines.len().saturating_sub(1) as f32) * line_h + glyph_height;
    let first_baseline_y = (height as f32 - total_h) * 0.5 + ascent;

    let pick_font_for_char = |ch: char| -> (&FontArc, GlyphId) {
        let gid = resolved.font.glyph_id(ch);
        if gid != GlyphId(0) || ch.is_whitespace() {
            return (&resolved.font, gid);
        }
        let fb_s = fallback_sans.glyph_id(ch);
        if fb_s != GlyphId(0) {
            return (&fallback_sans, fb_s);
        }
        let fb_m = fallback_mono.glyph_id(ch);
        if fb_m != GlyphId(0) {
            return (&fallback_mono, fb_m);
        }
        (&resolved.font, gid)
    };

    // Rasterize filled glyph coverage into a floating-point alpha buffer.
    let mut cov_buf = vec![0.0f32; w * h];
    let wi = w as i32;
    let hi = h as i32;
    let italic_shear = if resolved.faux_italic { 0.21f32 } else { 0.0 };

    for (li, line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        // Measure line advance width with kerning + letter spacing.
        let mut line_w = 0.0f32;
        let mut prev_gid: Option<(GlyphId, bool)> = None;
        let char_count = line.chars().count();
        for (ci, ch) in line.chars().enumerate() {
            let (font_ref, gid) = pick_font_for_char(ch);
            let is_primary = std::ptr::eq(font_ref, &resolved.font);
            let sc = font_ref.as_scaled(scale);
            if let Some((prev, prev_primary)) = prev_gid
                && is_primary
                && prev_primary
            {
                line_w += sc.kern(prev, gid);
            }
            line_w += sc.h_advance(gid);
            if ci + 1 < char_count {
                line_w += spec.letter_spacing;
            }
            prev_gid = Some((gid, is_primary));
        }

        let start_x = match spec.align {
            TextAlign::Left => width as f32 * 0.08,
            TextAlign::Center => (width as f32 - line_w) * 0.5,
            TextAlign::Right => width as f32 * 0.92 - line_w,
        };
        let baseline_y = first_baseline_y + li as f32 * line_h;

        let mut pen_x = start_x;
        let mut prev_gid: Option<(GlyphId, bool)> = None;
        for ch in line.chars() {
            let (font_ref, gid) = pick_font_for_char(ch);
            let is_primary = std::ptr::eq(font_ref, &resolved.font);
            let sc = font_ref.as_scaled(scale);
            if let Some((prev, prev_primary)) = prev_gid
                && is_primary
                && prev_primary
            {
                pen_x += sc.kern(prev, gid);
            }

            let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
            if let Some(outlined) = font_ref.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                let x_min = bb.min.x.floor() as i32;
                let y_min = bb.min.y.floor() as i32;
                outlined.draw(|gx, gy, c| {
                    let cov = c.clamp(0.0, 1.0);
                    if cov <= 1e-4 {
                        return;
                    }
                    let py = y_min + gy as i32;
                    if py < 0 || py >= hi {
                        return;
                    }
                    let base_px = x_min as f32 + gx as f32;
                    if italic_shear > 0.0 {
                        let sheared_x = base_px + (baseline_y - py as f32) * italic_shear;
                        let ix0 = sheared_x.floor() as i32;
                        let frac = sheared_x - ix0 as f32;
                        let w0 = cov * (1.0 - frac);
                        let w1 = cov * frac;
                        if ix0 >= 0 && ix0 < wi {
                            let idx = py as usize * w + ix0 as usize;
                            cov_buf[idx] = 1.0 - (1.0 - cov_buf[idx]) * (1.0 - w0);
                        }
                        if ix0 + 1 >= 0 && ix0 + 1 < wi {
                            let idx = py as usize * w + (ix0 + 1) as usize;
                            cov_buf[idx] = 1.0 - (1.0 - cov_buf[idx]) * (1.0 - w1);
                        }
                    } else {
                        let px = x_min + gx as i32;
                        if px >= 0 && px < wi {
                            let idx = py as usize * w + px as usize;
                            cov_buf[idx] = 1.0 - (1.0 - cov_buf[idx]) * (1.0 - cov);
                        }
                    }
                });
            }

            pen_x += sc.h_advance(gid) + spec.letter_spacing;
            prev_gid = Some((gid, is_primary));
        }
    }

    let mut fill_r8: Vec<u8> = cov_buf.iter().map(|&c| f32_to_u8(c)).collect();

    // Faux-bold thickening when the selected font face lacks a dedicated Bold weight.
    if resolved.faux_bold {
        let bold_r = ((font_size * 0.035).round() as usize).clamp(1, 4);
        let mut thickened = vec![0u8; w * h];
        thickened
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &fill_r8[y * w..(y + 1) * w];
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let mut m = src_row[x];
                    for d in 1..=bold_r {
                        if x >= d {
                            m = m.max(src_row[x - d]);
                        }
                    }
                    *dst = m;
                }
            });
        fill_r8 = thickened;
    }

    let outline_w = spec.stroke_width_px.max(0.0);
    let has_stroke = outline_w > 0.1 && spec.stroke_color_rgba[3] > 1e-5;
    let stroke_r8: Option<Vec<u8>> = if has_stroke {
        Some(morph_r8_fractional(
            &fill_r8, width, height, outline_w, true,
        ))
    } else {
        None
    };

    let has_shadow = (spec.shadow_offset_px[0].abs() > 0.01
        || spec.shadow_offset_px[1].abs() > 0.01)
        && spec.shadow_color_rgba[3] > 1e-4;
    let shadow_r8: Option<Vec<u8>> = if has_shadow {
        let mut s = stroke_r8.as_ref().unwrap_or(&fill_r8).clone();
        let blur = (font_size * 0.045).clamp(1.0, 5.0);
        gaussian_blur_r8_in_place(&mut s, width, height, blur);
        Some(s)
    } else {
        None
    };

    let fill_col = [
        spec.color_rgba[0].clamp(0.0, 1.0),
        spec.color_rgba[1].clamp(0.0, 1.0),
        spec.color_rgba[2].clamp(0.0, 1.0),
        spec.color_rgba[3].clamp(0.0, 1.0),
    ];
    let stroke_col = [
        spec.stroke_color_rgba[0].clamp(0.0, 1.0),
        spec.stroke_color_rgba[1].clamp(0.0, 1.0),
        spec.stroke_color_rgba[2].clamp(0.0, 1.0),
        spec.stroke_color_rgba[3].clamp(0.0, 1.0),
    ];
    let shadow_col = [
        spec.shadow_color_rgba[0].clamp(0.0, 1.0),
        spec.shadow_color_rgba[1].clamp(0.0, 1.0),
        spec.shadow_color_rgba[2].clamp(0.0, 1.0),
        spec.shadow_color_rgba[3].clamp(0.0, 1.0),
    ];
    let sh_ox = spec.shadow_offset_px[0];
    let sh_oy = spec.shadow_offset_px[1];
    let wf = width as f32;
    let hf = height as f32;

    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..w {
                let idx = y * w + x;
                let mut col = [0.0f32; 4];

                // 1. Soft drop shadow
                if let Some(ref s_map) = shadow_r8 {
                    let sx = x as f32 + 0.5 - sh_ox;
                    let sy = y as f32 + 0.5 - sh_oy;
                    if sx >= 0.0 && sx <= wf && sy >= 0.0 && sy <= hf {
                        let cov = sample_bilinear_r8(s_map, width, height, sx / wf, sy / hf);
                        if cov > 1e-5 {
                            col = composite_over_rgba(
                                col,
                                [
                                    shadow_col[0],
                                    shadow_col[1],
                                    shadow_col[2],
                                    shadow_col[3] * cov,
                                ],
                            );
                        }
                    }
                }

                // 2. Outer stroke
                if let Some(ref st_map) = stroke_r8 {
                    let cov = f32::from(st_map[idx]) / 255.0;
                    if cov > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                stroke_col[0],
                                stroke_col[1],
                                stroke_col[2],
                                stroke_col[3] * cov,
                            ],
                        );
                    }
                }

                // 3. Main filled Unicode glyph
                let f_cov = f32::from(fill_r8[idx]) / 255.0;
                if f_cov > 1e-5 {
                    col = composite_over_rgba(
                        col,
                        [fill_col[0], fill_col[1], fill_col[2], fill_col[3] * f_cov],
                    );
                }

                let px = x * 4;
                out_row[px] = f32_to_u8(col[0]);
                out_row[px + 1] = f32_to_u8(col[1]);
                out_row[px + 2] = f32_to_u8(col[2]);
                out_row[px + 3] = f32_to_u8(col[3]);
            }
        });

    out
}
