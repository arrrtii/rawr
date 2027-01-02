//! Self-contained offline HTML5 & CSS markup generator for Client Review & Approval galleries.

use super::clean_optional_text;
use super::html::escape_html;
use super::review::{
    CLIENT_REVIEW_FEEDBACK_FORMAT, CLIENT_REVIEW_FEEDBACK_SCHEMA_VERSION, ClientReviewManifest,
    ClientReviewOptions,
};
use super::review_script::CLIENT_REVIEW_SCRIPT;
use serde::Serialize;
use std::fmt::Write as _;

/// Escapes serialized JSON so it can be embedded inside `<script type="application/json">`
/// without any possibility of `</script>`, `<!--`, or JS line-separator breakout.
pub(super) fn escape_json_for_script_tag(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 16);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            other => out.push(other),
        }
    }
    out
}

#[derive(Serialize)]
struct EmbeddedPhoto<'a> {
    photo_id: &'a str,
    index: usize,
    display_name: &'a str,
    download_name: &'a str,
    image_rel_path: &'a str,
    thumb_rel_path: &'a str,
    image_sha256: &'a str,
    width: u32,
    height: u32,
    title: &'a str,
    caption: &'a str,
    exif: &'a str,
}

#[derive(Serialize)]
struct EmbeddedReviewPayload<'a> {
    format: &'static str,
    schema_version: u32,
    session_id: &'a str,
    round: u32,
    gallery_title: &'a str,
    client_name: &'a str,
    allow_download: bool,
    photos: Vec<EmbeddedPhoto<'a>>,
}

pub(super) fn build_client_review_html(
    options: &ClientReviewOptions,
    columns: u8,
    manifest: &ClientReviewManifest,
) -> String {
    let gallery = &options.gallery;
    let raw_title = if gallery.title.trim().is_empty() {
        "Client Review Gallery"
    } else {
        gallery.title.trim()
    };
    let escaped_title = escape_html(raw_title);
    let clean_subtitle = clean_optional_text(Some(&gallery.subtitle));
    let clean_photographer = clean_optional_text(Some(&gallery.photographer));
    let clean_client = clean_optional_text(Some(&options.client_name));
    let clean_instructions = clean_optional_text(Some(&options.instructions));
    let total_count = manifest.items.len();
    let count_label = if total_count == 1 {
        "1 photograph".to_owned()
    } else {
        format!("{total_count} photographs")
    };

    let embedded_photos: Vec<EmbeddedPhoto<'_>> = manifest
        .items
        .iter()
        .map(|item| EmbeddedPhoto {
            photo_id: &item.photo_id,
            index: item.index,
            display_name: &item.display_name,
            download_name: &item.download_name,
            image_rel_path: &item.image_rel_path,
            thumb_rel_path: &item.thumb_rel_path,
            image_sha256: &item.image_sha256,
            width: item.width,
            height: item.height,
            title: if gallery.show_captions {
                item.title.as_deref().unwrap_or("")
            } else {
                ""
            },
            caption: if gallery.show_captions {
                item.caption.as_deref().unwrap_or("")
            } else {
                ""
            },
            exif: if gallery.show_exif {
                item.exif_summary.as_deref().unwrap_or("")
            } else {
                ""
            },
        })
        .collect();

    let payload = EmbeddedReviewPayload {
        format: CLIENT_REVIEW_FEEDBACK_FORMAT,
        schema_version: CLIENT_REVIEW_FEEDBACK_SCHEMA_VERSION,
        session_id: &manifest.session_id,
        round: manifest.round,
        gallery_title: raw_title,
        client_name: clean_client.as_deref().unwrap_or(""),
        allow_download: gallery.allow_download,
        photos: embedded_photos,
    };
    let embedded_json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    let safe_script_json = escape_json_for_script_tag(&embedded_json);

    let theme_slug = gallery.theme.slug();
    let theme_vars = gallery.theme.css_variables();
    let round = manifest.round;
    let escaped_client_input = escape_html(clean_client.as_deref().unwrap_or(""));

    let mut html = String::with_capacity(24_576 + manifest.items.len() * 640);
    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="en" data-theme="{theme_slug}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escaped_title} - Client Review</title>
  <style>
    :root {{
      --cols: {columns};
      {theme_vars}
      --ok: #22c55e;
      --warn: #f59e0b;
      --fav: #f43f5e;
      --radius: 10px;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: var(--bg); color: var(--text);
      font-family: var(--font-sans); line-height: 1.45; -webkit-font-smoothing: antialiased;
    }}
    body.lightbox-open {{ overflow: hidden; }}
    .page-shell {{ max-width: 1520px; margin: 0 auto; padding: clamp(1.25rem, 2.5vw, 2.5rem) clamp(1rem, 2.5vw, 2rem) 4rem; }}
    .gallery-header {{ margin-bottom: 1.25rem; padding-bottom: 1.25rem; border-bottom: 1px solid var(--border); }}
    .header-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 1rem; }}
    .gallery-title {{ margin: 0; font-size: clamp(1.6rem, 3vw, 2.35rem); font-weight: 600; letter-spacing: -0.02em; }}
    .gallery-subtitle {{ margin: 0.45rem 0 0; max-width: 72ch; color: var(--text-muted); font-size: 0.98rem; }}
    .gallery-instructions {{
      margin: 0.75rem 0 0; padding: 0.65rem 0.9rem; border-radius: 8px;
      background: var(--surface); border: 1px solid var(--border); color: var(--text-muted); font-size: 0.88rem;
    }}
    .gallery-meta {{ display: flex; flex-wrap: wrap; gap: 0.45rem 1rem; margin-top: 0.8rem; color: var(--text-muted); font-size: 0.88rem; }}
    .gallery-meta strong {{ color: var(--text); font-weight: 500; }}
    .round-badge {{
      display: inline-flex; align-items: center; padding: 0.22rem 0.65rem; border-radius: 999px;
      background: var(--pill-bg); border: 1px solid var(--border); font-family: var(--font-mono); font-size: 0.78rem; color: var(--accent);
    }}
    .review-bar {{
      position: sticky; top: 0; z-index: 40; margin: 0 -0.5rem 1.35rem; padding: 0.85rem 1rem;
      background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
      box-shadow: var(--card-shadow); display: flex; flex-direction: column; gap: 0.75rem;
    }}
    .review-bar-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem; }}
    .filter-group, .action-group, .stat-group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; }}
    .btn {{
      appearance: none; border: 1px solid var(--border); background: var(--surface-elevated);
      color: var(--text); border-radius: 8px; padding: 0.45rem 0.8rem; font: inherit;
      font-size: 0.85rem; font-weight: 500; cursor: pointer; text-decoration: none;
      display: inline-flex; align-items: center; gap: 0.35rem; transition: border-color 0.15s, background 0.15s;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .btn.is-active {{ border-color: var(--accent); background: var(--accent); color: #111317; font-weight: 600; }}
    .btn-primary {{ background: var(--accent); border-color: var(--accent); color: #111317; font-weight: 600; }}
    .btn-primary:hover {{ filter: brightness(1.07); }}
    .btn-ok.is-active {{ background: var(--ok); border-color: var(--ok); color: #0b1610; }}
    .btn-warn.is-active {{ background: var(--warn); border-color: var(--warn); color: #1c1205; }}
    .btn-fav.is-active {{ background: var(--fav); border-color: var(--fav); color: #fff; }}
    .btn-sm {{ padding: 0.3rem 0.58rem; font-size: 0.78rem; border-radius: 6px; }}
    .reviewer-fields {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.65rem; flex: 1 1 auto; }}
    .text-input, .text-area, .select-input {{
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 7px; padding: 0.42rem 0.65rem; font: inherit; font-size: 0.86rem;
    }}
    .text-input {{ min-width: 180px; }}
    .text-area {{ width: 100%; min-height: 70px; resize: vertical; }}
    .stat-pill {{
      font-family: var(--font-mono); font-size: 0.76rem; padding: 0.22rem 0.55rem;
      border-radius: 999px; background: var(--pill-bg); border: 1px solid var(--border); color: var(--text-muted);
    }}
    .stat-pill.ok {{ color: var(--ok); }}
    .stat-pill.warn {{ color: var(--warn); }}
    .stat-pill.fav {{ color: var(--fav); }}
    .gallery-grid {{ display: grid; grid-template-columns: repeat(var(--cols), minmax(0, 1fr)); gap: 1.15rem; align-items: start; }}
    @media (max-width: 1080px) {{ .gallery-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
    @media (max-width: 720px) {{ .gallery-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.8rem; }} }}
    @media (max-width: 480px) {{ .gallery-grid {{ grid-template-columns: 1fr; }} }}
    .photo-card {{
      margin: 0; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
      overflow: hidden; box-shadow: var(--card-shadow); transition: transform 0.16s ease, border-color 0.16s ease;
    }}
    .photo-card:hover {{ transform: translateY(-2px); border-color: var(--accent); }}
    .photo-card.is-approved {{ border-color: rgba(34, 197, 94, 0.55); }}
    .photo-card.is-revision {{ border-color: rgba(245, 158, 11, 0.65); }}
    .photo-thumb-wrap {{ position: relative; }}
    .photo-trigger {{ display: block; width: 100%; padding: 0; border: 0; background: var(--surface-elevated); cursor: pointer; overflow: hidden; text-align: left; }}
    .photo-trigger img {{ display: block; width: 100%; height: auto; aspect-ratio: 3 / 2; object-fit: cover; }}
    .card-badges {{ position: absolute; top: 0.5rem; left: 0.5rem; right: 0.5rem; display: flex; justify-content: space-between; pointer-events: none; gap: 0.35rem; }}
    .badge {{
      padding: 0.18rem 0.5rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
      background: rgba(12, 14, 18, 0.82); color: #f4f6fa; border: 1px solid rgba(255,255,255,0.16);
    }}
    .badge.ok {{ background: rgba(22, 163, 74, 0.92); border-color: transparent; }}
    .badge.warn {{ background: rgba(217, 119, 6, 0.92); border-color: transparent; }}
    .badge.fav {{ background: rgba(225, 29, 72, 0.92); border-color: transparent; }}
    .photo-details {{ padding: 0.75rem 0.85rem 0.85rem; display: flex; flex-direction: column; gap: 0.45rem; }}
    .photo-title {{ margin: 0; font-size: 0.92rem; font-weight: 600; color: var(--text); word-break: break-word; }}
    .photo-caption {{ margin: 0; font-size: 0.82rem; color: var(--text-muted); word-break: break-word; }}
    .card-controls {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.25rem; }}
    .exif-pill {{
      display: inline-block; align-self: flex-start; padding: 0.18rem 0.5rem; border-radius: 999px;
      background: var(--pill-bg); border: 1px solid var(--border); color: var(--text-muted);
      font-family: var(--font-mono); font-size: 0.72rem;
    }}
    .empty-state {{
      grid-column: 1 / -1; text-align: center; padding: 3rem 1rem; color: var(--text-muted);
      background: var(--surface); border: 1px dashed var(--border); border-radius: var(--radius);
    }}
    .gallery-footer {{
      margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem 1rem; color: var(--text-muted); font-size: 0.82rem;
    }}
    .lightbox {{
      position: fixed; inset: 0; z-index: 1000; display: none; flex-direction: column;
      background: var(--lightbox-bg); color: #f4f6fa; backdrop-filter: blur(8px);
    }}
    .lightbox.is-open {{ display: flex; }}
    .lb-topbar {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.65rem;
      padding: 0.65rem 1rem; border-bottom: 1px solid rgba(255,255,255,0.1); background: rgba(0,0,0,0.32);
    }}
    .lb-counter {{ font-family: var(--font-mono); font-size: 0.84rem; padding: 0.22rem 0.6rem; border-radius: 999px; background: rgba(255,255,255,0.1); }}
    .lb-body {{ flex: 1 1 auto; min-height: 0; display: flex; overflow: hidden; }}
    .lb-stage {{
      position: relative; flex: 1 1 auto; min-width: 0; min-height: 0;
      display: flex; align-items: center; justify-content: center; padding: 0.85rem 3.5rem;
    }}
    .lb-img-box {{ position: relative; display: flex; align-items: center; justify-content: center; max-width: 100%; max-height: 100%; width: 100%; height: 100%; }}
    .lb-img-box img {{
      max-width: 100%; max-height: 100%; width: auto; height: auto; display: block;
      border-radius: 4px; box-shadow: 0 20px 60px rgba(0,0,0,0.65); user-select: none; -webkit-user-drag: none;
    }}
    .lb-overlay {{ position: absolute; left: 0; top: 0; width: 0; height: 0; touch-action: none; }}
    .lb-overlay.mode-pin, .lb-overlay.mode-rect {{ cursor: crosshair; }}
    .ann-pin {{
      position: absolute; transform: translate(-50%, -50%); width: 24px; height: 24px; border-radius: 999px;
      border: 2px solid #fff; background: #e0a458; color: #111; font-size: 11px; font-weight: 700;
      display: flex; align-items: center; justify-content: center; cursor: pointer;
      box-shadow: 0 2px 8px rgba(0,0,0,0.6); padding: 0;
    }}
    .ann-rect {{
      position: absolute; border: 2px solid #e0a458; background: rgba(224, 164, 88, 0.16);
      border-radius: 4px; cursor: pointer; box-shadow: 0 0 0 1px rgba(0,0,0,0.65);
    }}
    .ann-rect-tag {{
      position: absolute; top: -11px; left: -2px; min-width: 20px; height: 20px; padding: 0 5px;
      border-radius: 999px; background: #e0a458; color: #111; font-size: 11px; font-weight: 700;
      display: inline-flex; align-items: center; justify-content: center;
    }}
    .ann-pin.is-selected, .ann-rect.is-selected {{ border-color: #fff; box-shadow: 0 0 0 3px rgba(255,255,255,0.65); }}
    .ann-draft-rect {{
      position: absolute; border: 2px dashed #fff; background: rgba(224, 164, 88, 0.24);
      pointer-events: none; border-radius: 4px;
    }}
    .lb-nav {{
      position: absolute; top: 50%; transform: translateY(-50%); width: 2.5rem; height: 2.5rem;
      border-radius: 999px; justify-content: center; font-size: 1.4rem; padding: 0;
      background: rgba(20, 22, 27, 0.78); color: #f4f6fa; border-color: rgba(255,255,255,0.22);
    }}
    .lb-prev {{ left: 0.75rem; }}
    .lb-next {{ right: 0.75rem; }}
    .lb-sidebar {{
      width: 340px; flex-shrink: 0; border-left: 1px solid rgba(255,255,255,0.12);
      background: rgba(18, 20, 25, 0.96); padding: 0.9rem 1rem; overflow-y: auto;
      display: flex; flex-direction: column; gap: 0.85rem;
    }}
    .lb-section-title {{
      margin: 0 0 0.35rem; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em;
      color: rgba(244,246,250,0.62); font-weight: 600;
    }}
    .ann-list {{ display: flex; flex-direction: column; gap: 0.5rem; }}
    .ann-card {{
      padding: 0.55rem 0.65rem; border-radius: 8px; background: rgba(255,255,255,0.06);
      border: 1px solid rgba(255,255,255,0.12); display: flex; flex-direction: column; gap: 0.3rem; cursor: pointer;
    }}
    .ann-card.is-selected {{ border-color: var(--accent); background: rgba(224, 164, 88, 0.14); }}
    .ann-card-head {{ display: flex; align-items: center; justify-content: space-between; gap: 0.4rem; font-size: 0.78rem; }}
    .ann-card-text {{ margin: 0; font-size: 0.84rem; white-space: pre-wrap; word-break: break-word; color: #f4f6fa; }}
    .ann-editor {{
      padding: 0.65rem; border-radius: 8px; background: rgba(224,164,88,0.12);
      border: 1px solid var(--accent); display: flex; flex-direction: column; gap: 0.45rem;
    }}
    .toast {{
      position: fixed; bottom: 1.25rem; right: 1.25rem; z-index: 1200; padding: 0.65rem 1rem;
      border-radius: 8px; background: #181b22; color: #f4f6fa; border: 1px solid var(--accent);
      box-shadow: 0 12px 32px rgba(0,0,0,0.45); font-size: 0.86rem;
    }}
    .export-fallback-modal {{
      position: fixed; inset: 0; z-index: 1300; display: none; align-items: center; justify-content: center;
      background: rgba(0,0,0,0.72); padding: 1rem;
    }}
    .export-fallback-modal.is-open {{ display: flex; }}
    .export-fallback-box {{
      width: min(680px, 100%); background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 1rem 1.25rem; display: flex; flex-direction: column; gap: 0.65rem;
    }}
    .is-hidden {{ display: none !important; }}
    @media (max-width: 900px) {{
      .lb-body {{ flex-direction: column; }}
      .lb-sidebar {{ width: 100%; max-height: 44vh; border-left: 0; border-top: 1px solid rgba(255,255,255,0.12); }}
      .lb-stage {{ padding: 0.5rem 2.75rem; }}
    }}
  </style>
</head>
<body>
  <div class="page-shell">
    <header class="gallery-header">
      <div class="header-top">
        <div>
          <h1 class="gallery-title">{escaped_title}</h1>"#
    );

    if let Some(subtitle) = &clean_subtitle {
        let _ = writeln!(
            html,
            "          <p class=\"gallery-subtitle\">{}</p>",
            escape_html(subtitle)
        );
    }
    html.push_str("          <div class=\"gallery-meta\">\n");
    if let Some(client) = &clean_client {
        let _ = writeln!(
            html,
            "            <span>Client: <strong>{}</strong></span>",
            escape_html(client)
        );
    }
    if let Some(photographer) = &clean_photographer {
        let _ = writeln!(
            html,
            "            <span>Photographer: <strong>{}</strong></span>",
            escape_html(photographer)
        );
    }
    let _ = writeln!(html, "            <span>{count_label}</span>");
    html.push_str("          </div>\n        </div>\n");
    let _ = writeln!(
        html,
        "        <span class=\"round-badge\">Round {round} · Offline Proofing</span>\n      </div>"
    );

    if let Some(instr) = &clean_instructions {
        let _ = writeln!(
            html,
            "      <p class=\"gallery-instructions\">{}</p>",
            escape_html(instr)
        );
    }

    let _ = writeln!(
        html,
        r#"    </header>

    <section class="review-bar" aria-label="Client review controls">
      <div class="review-bar-row">
        <div class="reviewer-fields">
          <input id="reviewer-name" class="text-input" type="text" maxlength="120" placeholder="Your name" value="{escaped_client_input}" aria-label="Reviewer name">
          <input id="general-notes" class="text-input" style="flex:1 1 240px;" type="text" maxlength="1500" placeholder="Overall notes for photographer (optional)" aria-label="Overall review notes">
        </div>
        <div class="action-group">
          <label class="btn" for="load-feedback-input">Load Feedback...</label>
          <input id="load-feedback-input" class="is-hidden" type="file" accept=".json,application/json">
          <button type="button" id="download-feedback-btn" class="btn btn-primary">Download Feedback File</button>
        </div>
      </div>
      <div class="review-bar-row">
        <div class="filter-group" id="filter-buttons">
          <button type="button" class="btn btn-sm is-active" data-filter="all">All</button>
          <button type="button" class="btn btn-sm" data-filter="favorites">Favorites</button>
          <button type="button" class="btn btn-sm" data-filter="approved">Approved</button>
          <button type="button" class="btn btn-sm" data-filter="revision">Needs Revision</button>
          <button type="button" class="btn btn-sm" data-filter="annotated">Annotated</button>
          <button type="button" class="btn btn-sm" data-filter="pending">Pending</button>
        </div>
        <div class="stat-group" id="review-stats">
          <span class="stat-pill" id="stat-total">{total_count} total</span>
          <span class="stat-pill fav" id="stat-fav">0 favorites</span>
          <span class="stat-pill ok" id="stat-approved">0 approved</span>
          <span class="stat-pill warn" id="stat-revision">0 revisions</span>
          <span class="stat-pill" id="stat-notes">0 notes</span>
        </div>
      </div>
    </section>

    <main class="gallery-grid" id="gallery-grid">"#
    );

    for item in &manifest.items {
        let alt_text = item.title.as_deref().unwrap_or(item.display_name.as_str());
        let escaped_alt = escape_html(alt_text);
        let escaped_name = escape_html(&item.display_name);
        let escaped_pid = escape_html(&item.photo_id);
        let escaped_title_txt = if gallery.show_captions {
            item.title.as_deref().map(escape_html).unwrap_or_default()
        } else {
            String::new()
        };
        let escaped_caption_txt = if gallery.show_captions {
            item.caption.as_deref().map(escape_html).unwrap_or_default()
        } else {
            String::new()
        };
        let escaped_exif_txt = if gallery.show_exif {
            item.exif_summary
                .as_deref()
                .map(escape_html)
                .unwrap_or_default()
        } else {
            String::new()
        };

        let _ = writeln!(
            html,
            "      <figure class=\"photo-card\" data-photo-id=\"{escaped_pid}\" data-index=\"{}\">\n\
        <div class=\"photo-thumb-wrap\">\n\
          <button type=\"button\" class=\"photo-trigger\" data-index=\"{}\" aria-label=\"Review {escaped_alt}\">\n\
            <img src=\"{}\" alt=\"{escaped_alt}\" width=\"{}\" height=\"{}\" loading=\"lazy\" decoding=\"async\">\n\
          </button>\n\
          <div class=\"card-badges\" data-badges-for=\"{escaped_pid}\"></div>\n\
        </div>\n\
        <figcaption class=\"photo-details\">",
            item.index, item.index, item.thumb_rel_path, item.thumb_width, item.thumb_height
        );
        if !escaped_title_txt.is_empty() {
            let _ = writeln!(
                html,
                "          <p class=\"photo-title\">{escaped_title_txt}</p>"
            );
        } else {
            let _ = writeln!(
                html,
                "          <p class=\"photo-title\">{escaped_name}</p>"
            );
        }
        if !escaped_caption_txt.is_empty() {
            let _ = writeln!(
                html,
                "          <p class=\"photo-caption\">{escaped_caption_txt}</p>"
            );
        }
        if !escaped_exif_txt.is_empty() {
            let _ = writeln!(
                html,
                "          <span class=\"exif-pill\">{escaped_exif_txt}</span>"
            );
        }
        let _ = writeln!(
            html,
            "          <div class=\"card-controls\">\n\
            <button type=\"button\" class=\"btn btn-sm btn-fav\" data-card-fav=\"{escaped_pid}\">Favorite</button>\n\
            <button type=\"button\" class=\"btn btn-sm btn-ok\" data-card-approve=\"{escaped_pid}\">Approve</button>\n\
            <button type=\"button\" class=\"btn btn-sm btn-warn\" data-card-revise=\"{escaped_pid}\">Revise</button>\n\
            <button type=\"button\" class=\"btn btn-sm\" data-card-annotate=\"{escaped_pid}\">Notes</button>\n\
          </div>\n\
        </figcaption>\n\
      </figure>"
        );
    }

    html.push_str("    </main>\n\n    <footer class=\"gallery-footer\">\n");
    if let Some(photographer) = &clean_photographer {
        let _ = writeln!(
            html,
            "      <span>&copy; {}</span>",
            escape_html(photographer)
        );
    }
    html.push_str(
        "      <span>Generated offline with RAWr Client Review</span>\n    </footer>\n  </div>\n\n",
    );

    let download_markup = if gallery.allow_download {
        "        <a id=\"lb-download\" class=\"btn btn-sm\" href=\"#\" download>Download Photo</a>\n"
    } else {
        ""
    };

    let _ = writeln!(
        html,
        r#"  <div id="lightbox" class="lightbox" role="dialog" aria-modal="true" aria-hidden="true" aria-label="Client review photo inspector">
    <div class="lb-topbar">
      <div class="action-group">
        <span id="lb-counter" class="lb-counter">1 / {total_count}</span>
        <span id="lb-filename" class="stat-pill"></span>
      </div>
      <div class="action-group">
        <button type="button" id="tool-view" class="btn btn-sm is-active">View</button>
        <button type="button" id="tool-pin" class="btn btn-sm">Add Pin</button>
        <button type="button" id="tool-rect" class="btn btn-sm">Draw Region</button>
        <select id="ann-category" class="select-input" aria-label="Annotation category">
          <option value="retouch">Retouch</option>
          <option value="color_tone">Color / Tone</option>
          <option value="crop_framing">Crop / Framing</option>
          <option value="general">General</option>
        </select>
        <button type="button" id="toggle-overlays" class="btn btn-sm">Hide Pins</button>
{download_markup}        <button type="button" id="lb-close" class="btn btn-sm" aria-label="Close review viewer">&times; Close</button>
      </div>
    </div>
    <div class="lb-body">
      <div id="lb-stage" class="lb-stage">
        <button type="button" id="lb-prev" class="btn lb-nav lb-prev" aria-label="Previous photo">&#8249;</button>
        <div class="lb-img-box">
          <img id="lb-img" src="" alt="">
          <div id="lb-overlay" class="lb-overlay"></div>
        </div>
        <button type="button" id="lb-next" class="btn lb-nav lb-next" aria-label="Next photo">&#8250;</button>
      </div>
      <aside class="lb-sidebar">
        <div>
          <p class="lb-section-title">Decision &amp; Selection</p>
          <div class="action-group">
            <button type="button" id="lb-fav-btn" class="btn btn-sm btn-fav">Favorite</button>
            <button type="button" id="lb-approve-btn" class="btn btn-sm btn-ok">Approve</button>
            <button type="button" id="lb-revise-btn" class="btn btn-sm btn-warn">Request Revision</button>
            <button type="button" id="lb-pending-btn" class="btn btn-sm">Pending</button>
          </div>
        </div>
        <div>
          <p class="lb-section-title">Photo Comment / Revision Request</p>
          <textarea id="lb-comment" class="text-area" maxlength="2000" placeholder="Add general feedback or revision request for this photograph..."></textarea>
        </div>
        <div id="ann-editor" class="ann-editor is-hidden">
          <strong id="ann-editor-title">New Region Note</strong>
          <textarea id="ann-editor-text" class="text-area" maxlength="2000" placeholder="Describe the edit needed in this area..."></textarea>
          <div class="action-group">
            <button type="button" id="ann-editor-save" class="btn btn-sm btn-primary">Save Note</button>
            <button type="button" id="ann-editor-cancel" class="btn btn-sm">Cancel</button>
          </div>
        </div>
        <div>
          <p class="lb-section-title">Region Annotations (<span id="lb-ann-count">0</span>)</p>
          <div id="lb-ann-list" class="ann-list"></div>
        </div>
        <div>
          <p id="lb-meta-title" class="photo-title"></p>
          <p id="lb-meta-caption" class="photo-caption"></p>
          <span id="lb-meta-exif" class="exif-pill is-hidden"></span>
        </div>
      </aside>
    </div>
  </div>

  <div id="export-fallback" class="export-fallback-modal" role="dialog" aria-modal="true" aria-label="Feedback JSON">
    <div class="export-fallback-box">
      <strong>Offline Feedback JSON</strong>
      <p class="photo-caption">Your feedback file download has been triggered. You can also copy the JSON below if your browser blocked local downloads.</p>
      <textarea id="export-fallback-text" class="text-area" style="min-height:220px;font-family:var(--font-mono);font-size:0.78rem;" readonly></textarea>
      <div class="action-group">
        <button type="button" id="export-fallback-copy" class="btn btn-primary btn-sm">Copy JSON</button>
        <button type="button" id="export-fallback-close" class="btn btn-sm">Close</button>
      </div>
    </div>
  </div>

  <div id="toast" class="toast is-hidden" role="status" aria-live="polite"></div>

  <script id="rawr-review-data" type="application/json">{safe_script_json}</script>
  <script>
{CLIENT_REVIEW_SCRIPT}
  </script>
</body>
</html>"#
    );

    html
}
