use super::MAX_PRINT_EXPORT_LONG_EDGE;
#[cfg(test)]
use super::image_ops::load_photo_rgba8;
use super::image_ops::{
    blit_rgba8, center_crop_to_aspect_rgba8, encode_rgba8_to_jpeg, fill_rect_rgba,
    fit_dims_preserving_aspect, resize_rgba8_lanczos3, stroke_rect_rgba,
};
use super::print_types::print_pixel_dimensions;
use super::{PrintBorder, PrintLayout, PrintViewState};
use crate::i18n::tr;
use rawr_catalog::CatalogEntry;
use rawr_color::OutputColorSpace;
use rawr_export::{
    ExportFormat, ExportSettings, MetadataPolicy, OutputOverwritePolicy, OutputSharpening,
    PdfPageImage, RenderedImageBuffer, ResizeMode, WatermarkSettings,
    export_rendered_image_to_path_with_policy, paths_refer_to_same_file,
    write_multipage_pdf_checked,
};
use std::path::{Path, PathBuf};

/// Callback signature for strictly loading or GPU-developing a photo to RGBA8 at `max_edge`.
pub type PhotoRgbaLoader<'a> = &'a mut dyn FnMut(&Path, u32) -> Result<(u32, u32, Vec<u8>), String>;

/// Composes a single print sheet into an RGBA8 buffer `(width, height, rgba)` with
/// Lanczos3-fitted photos and optional hairline or gallery white mat borders.
#[cfg(test)]
pub fn compose_print_sheet_rgba(
    state: &PrintViewState,
    entries: &[CatalogEntry],
) -> Result<(u32, u32, Vec<u8>), String> {
    compose_print_sheet_rgba_with_loader(state, entries, &mut load_photo_rgba8)
}

/// Composes a single print sheet into an RGBA8 buffer `(width, height, rgba)` using a
/// strict caller-provided photo loader `(path, max_edge) -> Result<(width, height, rgba8), String>`.
/// Propagates loader errors explicitly rather than silently drawing placeholder rectangles.
pub fn compose_print_sheet_rgba_with_loader(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    loader: PhotoRgbaLoader<'_>,
) -> Result<(u32, u32, Vec<u8>), String> {
    let (page_w, page_h) = print_pixel_dimensions(state);
    let (w_in, h_in) = state.effective_paper_inches();
    let mut canvas = vec![255u8; (page_w as usize) * (page_h as usize) * 4];

    let margin_x = ((state.margin_inches / w_in).clamp(0.0, 0.35) * page_w as f32).round() as u32;
    let margin_y = ((state.margin_inches / h_in).clamp(0.0, 0.35) * page_h as f32).round() as u32;
    let header_h = if state.title_text.trim().is_empty() {
        0
    } else {
        ((page_h as f32) * 0.055).round() as u32
    };

    let content_x0 = margin_x.min(page_w / 3);
    let content_y0 = (margin_y + header_h).min(page_h / 2);
    let content_x1 = page_w.saturating_sub(margin_x).max(content_x0 + 16);
    let content_y1 = page_h.saturating_sub(margin_y).max(content_y0 + 16);

    let (cols, rows) = state.layout.grid_dims();
    let gap = ((page_w.min(page_h) as f32) * 0.022).round().max(4.0) as u32;
    let total_gap_x = gap * (cols.saturating_sub(1) as u32);
    let total_gap_y = gap * (rows.saturating_sub(1) as u32);
    let cell_w = content_x1
        .saturating_sub(content_x0)
        .saturating_sub(total_gap_x)
        / (cols as u32).max(1);
    let cell_h = content_y1
        .saturating_sub(content_y0)
        .saturating_sub(total_gap_y)
        / (rows as u32).max(1);

    let slot_paths: Vec<Option<&Path>> =
        if state.layout == PrintLayout::PicturePackage2Up && entries.len() == 1 {
            vec![
                Some(entries[0].path.as_path()),
                Some(entries[0].path.as_path()),
            ]
        } else {
            (0..state.layout.cells_per_page())
                .map(|i| entries.get(i).map(|e| e.path.as_path()))
                .collect()
        };

    for row in 0..rows {
        for col in 0..cols {
            let slot_idx = row * cols + col;
            let Some(Some(path)) = slot_paths.get(slot_idx) else {
                continue;
            };
            let cx = content_x0 + (col as u32) * (cell_w + gap);
            let cy = content_y0 + (row as u32) * (cell_h + gap);
            if cell_w < 8 || cell_h < 8 {
                continue;
            }

            let (inner_x, inner_y, inner_w, inner_h) = match state.border {
                PrintBorder::WhiteMat => {
                    let mat = ((cell_w.min(cell_h) as f32) * 0.08)
                        .round()
                        .clamp(4.0, 48.0) as u32;
                    fill_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        cx,
                        cy,
                        cell_w,
                        cell_h,
                        [246, 246, 246, 255],
                    );
                    stroke_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        cx,
                        cy,
                        cell_w,
                        cell_h,
                        2,
                        [195, 195, 195, 255],
                    );
                    (
                        cx + mat,
                        cy + mat,
                        cell_w.saturating_sub(mat * 2).max(4),
                        cell_h.saturating_sub(mat * 2).max(4),
                    )
                }
                PrintBorder::None | PrintBorder::Hairline => (cx, cy, cell_w, cell_h),
            };

            let max_edge = inner_w.max(inner_h).clamp(64, MAX_PRINT_EXPORT_LONG_EDGE);
            let (src_w, src_h, src_rgba) = loader(path, max_edge).map_err(|err| {
                tr_format!(
                    "Failed to render {0} for print sheet: {1}",
                    path.display(),
                    err
                )
            })?;
            let (ox, oy, draw_w, draw_h) = if state.crop_to_fill {
                let (crop_w, crop_h, cropped) =
                    center_crop_to_aspect_rgba8(&src_rgba, src_w, src_h, inner_w, inner_h);
                let resized = resize_rgba8_lanczos3(&cropped, crop_w, crop_h, inner_w, inner_h);
                blit_rgba8(
                    &mut canvas,
                    page_w,
                    page_h,
                    &resized,
                    inner_w,
                    inner_h,
                    inner_x,
                    inner_y,
                );
                (inner_x, inner_y, inner_w, inner_h)
            } else {
                let (fit_w, fit_h) = fit_dims_preserving_aspect(src_w, src_h, inner_w, inner_h);
                let resized = resize_rgba8_lanczos3(&src_rgba, src_w, src_h, fit_w, fit_h);
                let ox = inner_x + (inner_w.saturating_sub(fit_w)) / 2;
                let oy = inner_y + (inner_h.saturating_sub(fit_h)) / 2;
                blit_rgba8(&mut canvas, page_w, page_h, &resized, fit_w, fit_h, ox, oy);
                (ox, oy, fit_w, fit_h)
            };
            match state.border {
                PrintBorder::Hairline => {
                    stroke_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        ox,
                        oy,
                        draw_w,
                        draw_h,
                        2,
                        [42, 42, 46, 255],
                    );
                }
                PrintBorder::WhiteMat => {
                    stroke_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        ox,
                        oy,
                        draw_w,
                        draw_h,
                        1,
                        [165, 165, 170, 255],
                    );
                }
                PrintBorder::None => {}
            }
        }
    }

    Ok((page_w, page_h, canvas))
}

/// Renders all print pages for `entries` at `(w_in * dpi, h_in * dpi)` (clamped to `2400px`
/// long edge) with Lanczos3-fitted photos, encodes baseline JPEGs, and writes a valid
/// multi-page PDF via `rawr_export::write_multipage_pdf`.
#[cfg(test)]
pub fn compose_print_pages_pdf(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
) -> Result<usize, String> {
    compose_print_pages_pdf_with_loader(state, entries, output_path, &mut load_photo_rgba8)
}

/// Renders all print pages for `entries` using a custom photo loader callback and writes
/// a multi-page PDF via `rawr_export::write_multipage_pdf`.
pub fn compose_print_pages_pdf_with_loader(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
    loader: PhotoRgbaLoader<'_>,
) -> Result<usize, String> {
    if entries.is_empty() {
        return Err(tr("No photos available to export print PDF").to_owned());
    }
    let protected_sources: Vec<PathBuf> = entries.iter().map(|e| e.path.clone()).collect();
    if protected_sources
        .iter()
        .any(|src| paths_refer_to_same_file(src, output_path))
    {
        return Err(tr_format!(
            "Refusing to overwrite original photo with Print PDF: {0}",
            output_path.display()
        ));
    }
    let (w_in, h_in) = state.effective_paper_inches();
    let width_pt = w_in * 72.0;
    let height_pt = h_in * 72.0;
    let per_page = state.layout.cells_per_page().max(1);

    let mut pdf_pages = Vec::new();
    for page_slice in entries.chunks(per_page) {
        let (img_w, img_h, rgba) = compose_print_sheet_rgba_with_loader(state, page_slice, loader)?;
        let jpeg_bytes = encode_rgba8_to_jpeg(img_w, img_h, &rgba, 92)?;
        pdf_pages.push(PdfPageImage {
            width_pt,
            height_pt,
            jpeg_bytes,
            img_w,
            img_h,
        });
    }

    let doc_title = if state.title_text.trim().is_empty() {
        "rawr Print Sheet"
    } else {
        state.title_text.trim()
    };
    write_multipage_pdf_checked(&pdf_pages, doc_title, output_path, &protected_sources)
        .map_err(|e| tr_format!("Failed to write print PDF: {0}", e))?;
    Ok(pdf_pages.len())
}

/// Exports the first print sheet directly to an 8-bit sRGB TIFF at `output_path`.
#[cfg(test)]
pub fn export_print_sheet_tiff(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
) -> Result<(), String> {
    export_print_sheet_tiff_with_loader(state, entries, output_path, &mut load_photo_rgba8)
}

/// Exports the first print sheet directly to an 8-bit sRGB TIFF at `output_path` using a
/// custom photo loader callback.
pub fn export_print_sheet_tiff_with_loader(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
    loader: PhotoRgbaLoader<'_>,
) -> Result<(), String> {
    if entries.is_empty() {
        return Err(tr("No photos available to export print TIFF").to_owned());
    }
    if entries
        .iter()
        .any(|e| paths_refer_to_same_file(&e.path, output_path))
    {
        return Err(tr_format!(
            "Refusing to overwrite original photo with Print TIFF: {0}",
            output_path.display()
        ));
    }
    let (w, h, rgba) = compose_print_sheet_rgba_with_loader(state, entries, loader)?;
    let rgba16_srgb: Vec<u16> = rgba.iter().map(|&b| u16::from(b) * 257).collect();
    let buf = RenderedImageBuffer {
        width: w,
        height: h,
        rgba16_srgb,
    };
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("print_sheet");
    let settings = ExportSettings {
        format: ExportFormat::Tiff8,
        jpeg_quality: 92,
        color_space: OutputColorSpace::Srgb,
        resize: ResizeMode::Original,
        sharpening: OutputSharpening::MattePaper,
        metadata_policy: MetadataPolicy::StripAll,
        output_dir: parent.to_path_buf(),
        filename_template: stem.to_owned(),
        embed_icc: true,
        watermark: WatermarkSettings::default(),
    };
    export_rendered_image_to_path_with_policy(
        &buf,
        output_path,
        None,
        &settings,
        None,
        OutputOverwritePolicy::UserConfirmed,
    )
    .map_err(|e| tr_format!("Failed to export print TIFF: {0}", e))?;
    Ok(())
}
