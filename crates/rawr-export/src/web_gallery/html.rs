//! Static HTML5, CSS, and inline lightbox markup generation for web gallery exports.

use super::{RenderedGalleryEntry, WebGalleryOptions, clean_optional_text};
use std::fmt::Write as _;

/// Strictly escapes HTML special characters (`&`, `<`, `>`, `"`, `'`) to prevent XSS.
pub(super) fn escape_html(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            other => escaped.push(other),
        }
    }
    escaped
}

pub(super) fn build_gallery_html(
    options: &WebGalleryOptions,
    columns: u8,
    entries: &[RenderedGalleryEntry],
) -> String {
    let escaped_title = escape_html(&options.title);
    let page_title = if options.title.trim().is_empty() {
        "Photo Gallery".to_owned()
    } else {
        escaped_title.clone()
    };
    let clean_subtitle = clean_optional_text(Some(&options.subtitle));
    let clean_photographer = clean_optional_text(Some(&options.photographer));
    let total_count = entries.len();
    let count_label = if total_count == 1 {
        "1 photograph".to_owned()
    } else {
        format!("{total_count} photographs")
    };

    let mut html = String::with_capacity(8192 + entries.len() * 512);
    let theme_slug = options.theme.slug();
    let theme_vars = options.theme.css_variables();

    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="en" data-theme="{theme_slug}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{page_title}</title>
  <style>
    :root {{
      --cols: {columns};
      {theme_vars}
      --radius: 10px;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}

    *, *::before, *::after {{
      box-sizing: border-box;
    }}

    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}

    body.lightbox-open {{
      overflow: hidden;
    }}

    .page-shell {{
      max-width: 1480px;
      margin: 0 auto;
      padding: clamp(1.5rem, 3vw, 3rem) clamp(1rem, 3vw, 2.5rem) 4rem;
    }}

    .gallery-header {{
      margin-bottom: clamp(1.5rem, 3vw, 2.75rem);
      padding-bottom: 1.5rem;
      border-bottom: 1px solid var(--border);
    }}

    .gallery-title {{
      margin: 0;
      font-size: clamp(1.75rem, 3.2vw, 2.65rem);
      font-weight: 600;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}

    .gallery-subtitle {{
      margin: 0.65rem 0 0;
      max-width: 68ch;
      color: var(--text-muted);
      font-size: 1.05rem;
    }}

    .gallery-meta {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem 1.25rem;
      margin-top: 1rem;
      color: var(--text-muted);
      font-size: 0.9rem;
    }}

    .gallery-meta strong {{
      color: var(--text);
      font-weight: 500;
    }}

    .gallery-grid {{
      display: grid;
      grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
      gap: 1.25rem;
      align-items: start;
    }}

    @media (max-width: 1024px) {{
      .gallery-grid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }}
    }}

    @media (max-width: 720px) {{
      .gallery-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.85rem;
      }}
    }}

    @media (max-width: 480px) {{
      .gallery-grid {{
        grid-template-columns: 1fr;
      }}
    }}

    .photo-card {{
      margin: 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      box-shadow: var(--card-shadow);
      transition: transform 0.2s ease, border-color 0.2s ease;
    }}

    .photo-card:hover {{
      transform: translateY(-2px);
      border-color: var(--accent);
    }}

    .photo-trigger {{
      display: block;
      width: 100%;
      padding: 0;
      border: 0;
      background: var(--surface-elevated);
      cursor: pointer;
      overflow: hidden;
      text-align: left;
    }}

    .photo-trigger:focus-visible {{
      outline: 2px solid var(--accent);
      outline-offset: -2px;
    }}

    .photo-trigger img {{
      display: block;
      width: 100%;
      height: auto;
      aspect-ratio: 3 / 2;
      object-fit: cover;
      transition: transform 0.35s ease;
    }}

    .photo-card:hover .photo-trigger img {{
      transform: scale(1.025);
    }}

    .photo-details {{
      padding: 0.85rem 1rem 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
    }}

    .photo-title {{
      margin: 0;
      font-size: 0.96rem;
      font-weight: 600;
      color: var(--text);
      word-break: break-word;
    }}

    .photo-caption {{
      margin: 0;
      font-size: 0.87rem;
      color: var(--text-muted);
      word-break: break-word;
    }}

    .exif-pill {{
      display: inline-block;
      align-self: flex-start;
      padding: 0.22rem 0.58rem;
      border-radius: 999px;
      background: var(--pill-bg);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-mono);
      font-size: 0.74rem;
      line-height: 1.35;
      word-break: break-word;
    }}

    .gallery-footer {{
      margin-top: 3rem;
      padding-top: 1.25rem;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.5rem 1rem;
      color: var(--text-muted);
      font-size: 0.84rem;
    }}

    .lightbox {{
      position: fixed;
      inset: 0;
      z-index: 1000;
      display: none;
      flex-direction: column;
      background: var(--lightbox-bg);
      color: #f4f6fa;
      backdrop-filter: blur(8px);
    }}

    .lightbox.is-open {{
      display: flex;
    }}

    .lb-topbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0.9rem 1.25rem;
      gap: 1rem;
      flex-shrink: 0;
    }}

    .lb-counter {{
      font-family: var(--font-mono);
      font-size: 0.88rem;
      color: rgba(244, 246, 250, 0.8);
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
    }}

    .lb-actions {{
      display: flex;
      align-items: center;
      gap: 0.65rem;
    }}

    .lb-btn, .lb-download {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.16);
      background: rgba(255, 255, 255, 0.08);
      color: #f4f6fa;
      border-radius: 8px;
      padding: 0.45rem 0.85rem;
      font-family: var(--font-sans);
      font-size: 0.88rem;
      font-weight: 500;
      cursor: pointer;
      text-decoration: none;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}

    .lb-btn:hover, .lb-download:hover {{
      background: rgba(255, 255, 255, 0.18);
      border-color: rgba(255, 255, 255, 0.34);
    }}

    .lb-stage {{
      position: relative;
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 0.5rem 4.25rem;
    }}

    .lb-stage img {{
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      object-fit: contain;
      border-radius: 4px;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65);
      user-select: none;
    }}

    .lb-nav {{
      position: absolute;
      top: 50%;
      transform: translateY(-50%);
      width: 2.75rem;
      height: 2.75rem;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 1.5rem;
      line-height: 1;
      border-radius: 999px;
    }}

    .lb-prev {{
      left: 1rem;
    }}

    .lb-next {{
      right: 1rem;
    }}

    .lb-footer {{
      flex-shrink: 0;
      padding: 0.85rem 1.5rem 1.25rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.65rem 1.25rem;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      background: rgba(0, 0, 0, 0.28);
    }}

    .lb-text {{
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      min-width: 0;
    }}

    .lb-title {{
      margin: 0;
      font-size: 1rem;
      font-weight: 600;
      color: #f4f6fa;
    }}

    .lb-caption {{
      margin: 0;
      font-size: 0.9rem;
      color: rgba(244, 246, 250, 0.78);
    }}

    .lb-exif {{
      display: inline-block;
      padding: 0.28rem 0.7rem;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: rgba(244, 246, 250, 0.88);
      font-family: var(--font-mono);
      font-size: 0.78rem;
    }}

    .is-hidden {{
      display: none !important;
    }}

    @media (max-width: 640px) {{
      .lb-stage {{
        padding: 0.5rem 0.75rem;
      }}
      .lb-nav {{
        width: 2.35rem;
        height: 2.35rem;
      }}
      .lb-prev {{
        left: 0.5rem;
      }}
      .lb-next {{
        right: 0.5rem;
      }}
    }}
  </style>
</head>
<body>
  <div class="page-shell">
    <header class="gallery-header">
      <h1 class="gallery-title">{escaped_title}</h1>"#
    );

    if let Some(subtitle) = &clean_subtitle {
        let _ = writeln!(
            html,
            "      <p class=\"gallery-subtitle\">{}</p>",
            escape_html(subtitle)
        );
    }

    html.push_str("      <div class=\"gallery-meta\">\n");
    if let Some(photographer) = &clean_photographer {
        let _ = writeln!(
            html,
            "        <span>By <strong>{}</strong></span>",
            escape_html(photographer)
        );
    }
    let _ = writeln!(html, "        <span>{count_label}</span>");
    html.push_str(
        "      </div>\n    </header>\n\n    <main class=\"gallery-grid\" id=\"gallery-grid\">\n",
    );

    for entry in entries {
        let escaped_alt = escape_html(&entry.alt_text);
        let escaped_download = escape_html(&entry.download_name);
        let title_for_display = if options.show_captions {
            entry.title.as_deref()
        } else {
            None
        };
        let caption_for_display = if options.show_captions {
            entry.caption.as_deref()
        } else {
            None
        };
        let exif_for_display = if options.show_exif {
            entry.exif_summary.as_deref()
        } else {
            None
        };

        let escaped_item_title = title_for_display.map(escape_html).unwrap_or_default();
        let escaped_item_caption = caption_for_display.map(escape_html).unwrap_or_default();
        let escaped_item_exif = exif_for_display.map(escape_html).unwrap_or_default();

        let _ = writeln!(
            html,
            "      <figure class=\"photo-card\">\n\
        <button type=\"button\" class=\"photo-trigger\" data-index=\"{}\" data-full=\"{}\" data-download=\"{}\" data-alt=\"{}\" data-title=\"{}\" data-caption=\"{}\" data-exif=\"{}\" aria-label=\"View {}\">\n\
          <img src=\"{}\" alt=\"{}\" width=\"{}\" height=\"{}\" loading=\"lazy\" decoding=\"async\">\n\
        </button>",
            entry.index,
            entry.full_rel_path,
            escaped_download,
            escaped_alt,
            escaped_item_title,
            escaped_item_caption,
            escaped_item_exif,
            escaped_alt,
            entry.thumb_rel_path,
            escaped_alt,
            entry.thumb_width,
            entry.thumb_height
        );

        if title_for_display.is_some()
            || caption_for_display.is_some()
            || exif_for_display.is_some()
        {
            html.push_str("        <figcaption class=\"photo-details\">\n");
            if !escaped_item_title.is_empty() {
                let _ = writeln!(
                    html,
                    "          <p class=\"photo-title\">{escaped_item_title}</p>"
                );
            }
            if !escaped_item_caption.is_empty() {
                let _ = writeln!(
                    html,
                    "          <p class=\"photo-caption\">{escaped_item_caption}</p>"
                );
            }
            if !escaped_item_exif.is_empty() {
                let _ = writeln!(
                    html,
                    "          <span class=\"exif-pill\">{escaped_item_exif}</span>"
                );
            }
            html.push_str("        </figcaption>\n");
        }
        html.push_str("      </figure>\n");
    }

    html.push_str("    </main>\n\n    <footer class=\"gallery-footer\">\n");
    if let Some(photographer) = &clean_photographer {
        let _ = writeln!(
            html,
            "      <span>&copy; {}</span>",
            escape_html(photographer)
        );
    }
    html.push_str("      <span>Generated with rawr</span>\n    </footer>\n  </div>\n\n");

    let download_markup = if options.allow_download {
        "        <a id=\"lb-download\" class=\"lb-download\" href=\"#\" download>Download</a>\n"
    } else {
        ""
    };

    let _ = write!(
        html,
        r#"  <div id="lightbox" class="lightbox" role="dialog" aria-modal="true" aria-hidden="true" aria-label="Image viewer">
    <div class="lb-topbar">
      <span id="lb-counter" class="lb-counter">1 / {total_count}</span>
      <div class="lb-actions">
{download_markup}        <button type="button" id="lb-close" class="lb-btn" aria-label="Close lightbox">&times; Close</button>
      </div>
    </div>
    <div id="lb-stage" class="lb-stage">
      <button type="button" id="lb-prev" class="lb-btn lb-nav lb-prev" aria-label="Previous photo">&#8249;</button>
      <img id="lb-img" src="" alt="">
      <button type="button" id="lb-next" class="lb-btn lb-nav lb-next" aria-label="Next photo">&#8250;</button>
    </div>
    <div id="lb-footer" class="lb-footer">
      <div class="lb-text">
        <p id="lb-title" class="lb-title"></p>
        <p id="lb-caption" class="lb-caption"></p>
      </div>
      <span id="lb-exif" class="lb-exif"></span>
    </div>
  </div>

  <script>
    (function () {{
      var triggers = Array.prototype.slice.call(document.querySelectorAll('.photo-trigger'));
      if (!triggers.length) {{
        return;
      }}

      var lightbox = document.getElementById('lightbox');
      var stage = document.getElementById('lb-stage');
      var imgEl = document.getElementById('lb-img');
      var counterEl = document.getElementById('lb-counter');
      var titleEl = document.getElementById('lb-title');
      var captionEl = document.getElementById('lb-caption');
      var exifEl = document.getElementById('lb-exif');
      var footerEl = document.getElementById('lb-footer');
      var downloadEl = document.getElementById('lb-download');
      var prevBtn = document.getElementById('lb-prev');
      var nextBtn = document.getElementById('lb-next');
      var closeBtn = document.getElementById('lb-close');

      var currentIndex = 0;
      var lastTrigger = null;

      function setOptionalText(el, value) {{
        if (value && value.length > 0) {{
          el.textContent = value;
          el.classList.remove('is-hidden');
          return true;
        }}
        el.textContent = '';
        el.classList.add('is-hidden');
        return false;
      }}

      function preload(idx) {{
        var normalized = (idx + triggers.length) % triggers.length;
        var src = triggers[normalized].dataset.full;
        if (src) {{
          var pre = new Image();
          pre.src = src;
        }}
      }}

      function render(idx) {{
        currentIndex = (idx + triggers.length) % triggers.length;
        var item = triggers[currentIndex];
        imgEl.src = item.dataset.full || '';
        imgEl.alt = item.dataset.alt || '';
        counterEl.textContent = (currentIndex + 1) + ' / ' + triggers.length;

        var hasTitle = setOptionalText(titleEl, item.dataset.title || '');
        var hasCaption = setOptionalText(captionEl, item.dataset.caption || '');
        var hasExif = setOptionalText(exifEl, item.dataset.exif || '');
        footerEl.classList.toggle('is-hidden', !(hasTitle || hasCaption || hasExif));

        if (downloadEl) {{
          downloadEl.href = item.dataset.full || '#';
          downloadEl.setAttribute('download', item.dataset.download || 'photo.jpg');
        }}

        if (triggers.length > 1) {{
          preload(currentIndex + 1);
          preload(currentIndex - 1);
        }}
      }}

      function openLightbox(idx, triggerEl) {{
        lastTrigger = triggerEl || triggers[idx];
        render(idx);
        lightbox.classList.add('is-open');
        lightbox.setAttribute('aria-hidden', 'false');
        document.body.classList.add('lightbox-open');
        closeBtn.focus();
      }}

      function closeLightbox() {{
        if (!lightbox.classList.contains('is-open')) {{
          return;
        }}
        lightbox.classList.remove('is-open');
        lightbox.setAttribute('aria-hidden', 'true');
        document.body.classList.remove('lightbox-open');
        if (lastTrigger && typeof lastTrigger.focus === 'function') {{
          lastTrigger.focus();
        }}
      }}

      triggers.forEach(function (btn, idx) {{
        btn.addEventListener('click', function () {{
          openLightbox(idx, btn);
        }});
      }});

      prevBtn.addEventListener('click', function (ev) {{
        ev.stopPropagation();
        render(currentIndex - 1);
      }});

      nextBtn.addEventListener('click', function (ev) {{
        ev.stopPropagation();
        render(currentIndex + 1);
      }});

      closeBtn.addEventListener('click', function () {{
        closeLightbox();
      }});

      lightbox.addEventListener('click', function (ev) {{
        if (ev.target === lightbox || ev.target === stage) {{
          closeLightbox();
        }}
      }});

      document.addEventListener('keydown', function (ev) {{
        if (!lightbox.classList.contains('is-open')) {{
          return;
        }}
        if (ev.key === 'Escape') {{
          ev.preventDefault();
          closeLightbox();
        }} else if (ev.key === 'ArrowLeft') {{
          ev.preventDefault();
          render(currentIndex - 1);
        }} else if (ev.key === 'ArrowRight') {{
          ev.preventDefault();
          render(currentIndex + 1);
        }}
      }});
    }})();
  </script>
</body>
</html>
"#
    );

    html
}
