//! Inline vanilla JavaScript for the offline Client Review & Approval HTML gallery.
//!
//! Uses only DOM APIs (`createElement`, `textContent`) with zero `innerHTML` on user text,
//! zero network requests, and full `file://` compatibility.

pub(super) const CLIENT_REVIEW_SCRIPT: &str = r#"    (function () {
      var dataEl = document.getElementById('rawr-review-data');
      if (!dataEl) { return; }
      var config;
      try {
        config = JSON.parse(dataEl.textContent || '{}');
      } catch (_) {
        return;
      }
      var photos = Array.isArray(config.photos) ? config.photos : [];
      if (!photos.length) { return; }

      var storageKey = 'rawr_client_review_' + config.session_id + '_r' + config.round;
      var hasOwn = Object.prototype.hasOwnProperty;
      var categoryLabels = Object.assign(Object.create(null), {
        retouch: 'Retouch',
        color_tone: 'Color / Tone',
        crop_framing: 'Crop / Framing',
        general: 'General'
      });
      var categoryColors = Object.assign(Object.create(null), {
        retouch: '#f59e0b',
        color_tone: '#38bdf8',
        crop_framing: '#a78bfa',
        general: '#e0a458'
      });

      var state = {
        reviewer_name: config.client_name || '',
        general_notes: '',
        byPhoto: Object.create(null)
      };
      photos.forEach(function (p) {
        state.byPhoto[p.photo_id] = {
          favorite: false,
          decision: 'pending',
          comment: '',
          annotations: []
        };
      });

      var currentFilter = 'all';
      var currentIndex = 0;
      var activeTool = 'view';
      var overlaysVisible = true;
      var selectedAnnId = null;
      var pendingAnn = null;
      var dragStart = null;
      var draftRectEl = null;
      var annSeq = 1;
      var lastTrigger = null;

      var gridEl = document.getElementById('gallery-grid');
      var reviewerInput = document.getElementById('reviewer-name');
      var generalNotesInput = document.getElementById('general-notes');
      var loadInput = document.getElementById('load-feedback-input');
      var downloadBtn = document.getElementById('download-feedback-btn');
      var filterBtns = Array.prototype.slice.call(document.querySelectorAll('#filter-buttons [data-filter]'));
      var cards = Array.prototype.slice.call(document.querySelectorAll('.photo-card'));

      var statTotal = document.getElementById('stat-total');
      var statFav = document.getElementById('stat-fav');
      var statApproved = document.getElementById('stat-approved');
      var statRevision = document.getElementById('stat-revision');
      var statNotes = document.getElementById('stat-notes');

      var lightbox = document.getElementById('lightbox');
      var lbImg = document.getElementById('lb-img');
      var lbOverlay = document.getElementById('lb-overlay');
      var lbCounter = document.getElementById('lb-counter');
      var lbFilename = document.getElementById('lb-filename');
      var lbDownload = document.getElementById('lb-download');
      var lbClose = document.getElementById('lb-close');
      var lbPrev = document.getElementById('lb-prev');
      var lbNext = document.getElementById('lb-next');
      var toolView = document.getElementById('tool-view');
      var toolPin = document.getElementById('tool-pin');
      var toolRect = document.getElementById('tool-rect');
      var annCategory = document.getElementById('ann-category');
      var toggleOverlays = document.getElementById('toggle-overlays');
      var lbFavBtn = document.getElementById('lb-fav-btn');
      var lbApproveBtn = document.getElementById('lb-approve-btn');
      var lbReviseBtn = document.getElementById('lb-revise-btn');
      var lbPendingBtn = document.getElementById('lb-pending-btn');
      var lbComment = document.getElementById('lb-comment');
      var annEditor = document.getElementById('ann-editor');
      var annEditorTitle = document.getElementById('ann-editor-title');
      var annEditorText = document.getElementById('ann-editor-text');
      var annEditorSave = document.getElementById('ann-editor-save');
      var annEditorCancel = document.getElementById('ann-editor-cancel');
      var lbAnnCount = document.getElementById('lb-ann-count');
      var lbAnnList = document.getElementById('lb-ann-list');
      var lbMetaTitle = document.getElementById('lb-meta-title');
      var lbMetaCaption = document.getElementById('lb-meta-caption');
      var lbMetaExif = document.getElementById('lb-meta-exif');
      var toastEl = document.getElementById('toast');
      var fallbackModal = document.getElementById('export-fallback');
      var fallbackText = document.getElementById('export-fallback-text');
      var fallbackCopy = document.getElementById('export-fallback-copy');
      var fallbackClose = document.getElementById('export-fallback-close');

      var toastTimer = null;
      function showToast(msg) {
        toastEl.textContent = msg;
        toastEl.classList.remove('is-hidden');
        if (toastTimer) { clearTimeout(toastTimer); }
        toastTimer = setTimeout(function () {
          toastEl.classList.add('is-hidden');
        }, 3200);
      }

      function clamp01(v) {
        var n = Number(v);
        if (!isFinite(n)) { return 0; }
        return Math.max(0, Math.min(1, n));
      }

      function round4(v) {
        return Math.round(clamp01(v) * 10000) / 10000;
      }

      function saveLocalDraft() {
        try {
          window.localStorage.setItem(storageKey, JSON.stringify(state));
        } catch (_) {}
      }

      function sanitizeAnnotations(raw) {
        var out = [];
        if (!Array.isArray(raw)) { return out; }
        raw.slice(0, 100).forEach(function (a, i) {
          if (!a || typeof a !== 'object') { return; }
          var kind = a.kind === 'rect' ? 'rect' : 'pin';
          var x = round4(a.x);
          var y = round4(a.y);
          var w = kind === 'rect' ? Math.min(round4(a.w), round4(1 - x)) : 0;
          var h = kind === 'rect' ? Math.min(round4(a.h), round4(1 - y)) : 0;
          if (kind === 'rect' && (w < 0.002 || h < 0.002)) { return; }
          var cat = (typeof a.category === 'string' && hasOwn.call(categoryLabels, a.category)) ? a.category : 'general';
          var id = (typeof a.id === 'string' && a.id.trim()) ? a.id.trim().slice(0, 48) : ('ann_' + (annSeq++));
          out.push({
            id: id,
            kind: kind,
            x: x,
            y: y,
            w: w,
            h: h,
            category: cat,
            comment: typeof a.comment === 'string' ? a.comment.slice(0, 2000) : ''
          });
          annSeq = Math.max(annSeq, i + 2);
        });
        return out;
      }

      function applyImportedPayload(doc) {
        if (!doc || typeof doc !== 'object') { return false; }
        if (doc.format !== config.format || doc.schema_version !== config.schema_version ||
            doc.session_id !== config.session_id || doc.round !== config.round) {
          showToast('Choose a feedback file for this gallery and review round.');
          return false;
        }
        var items = Array.isArray(doc.photos) ? doc.photos : [];
        var expected = new Map(photos.map(function (p) { return [p.photo_id, p]; }));
        var valid = items.every(function (item) {
          var p = item && expected.get(item.photo_id);
          if (!p || p.image_rel_path !== item.image_rel_path || p.image_sha256 !== item.image_sha256) {
            return false;
          }
          return expected.delete(item.photo_id);
        });
        if (!items.length || !valid) {
          showToast('This feedback does not match the photos in this gallery.');
          return false;
        }
        if (typeof doc.reviewer_name === 'string') {
          state.reviewer_name = doc.reviewer_name;
          reviewerInput.value = doc.reviewer_name;
        }
        if (typeof doc.general_notes === 'string') {
          state.general_notes = doc.general_notes;
          generalNotesInput.value = doc.general_notes;
        }
        var applied = 0;
        items.forEach(function (item) {
          if (!item || typeof item.photo_id !== 'string') { return; }
          var slot = state.byPhoto[item.photo_id];
          if (!slot) { return; }
          slot.favorite = Boolean(item.favorite);
          slot.decision = (item.decision === 'approved' || item.decision === 'revision_requested')
            ? item.decision : 'pending';
          slot.comment = typeof item.comment === 'string' ? item.comment.slice(0, 2000) : '';
          slot.annotations = sanitizeAnnotations(item.annotations);
          applied += 1;
        });
        saveLocalDraft();
        refreshAllUI();
        return applied > 0;
      }

      try {
        var cached = window.localStorage.getItem(storageKey);
        if (cached) {
          var parsed = JSON.parse(cached);
          if (parsed && parsed.byPhoto) {
            if (typeof parsed.reviewer_name === 'string') {
              state.reviewer_name = parsed.reviewer_name;
              reviewerInput.value = parsed.reviewer_name;
            }
            if (typeof parsed.general_notes === 'string') {
              state.general_notes = parsed.general_notes;
              generalNotesInput.value = parsed.general_notes;
            }
            photos.forEach(function (p) {
              var s = hasOwn.call(parsed.byPhoto, p.photo_id) ? parsed.byPhoto[p.photo_id] : null;
              if (s && typeof s === 'object') {
                state.byPhoto[p.photo_id] = {
                  favorite: Boolean(s.favorite),
                  decision: (s.decision === 'approved' || s.decision === 'revision_requested') ? s.decision : 'pending',
                  comment: typeof s.comment === 'string' ? s.comment.slice(0, 2000) : '',
                  annotations: sanitizeAnnotations(s.annotations)
                };
              }
            });
          }
        }
      } catch (_) {}

      function buildFeedbackPayload() {
        return {
          format: config.format,
          schema_version: config.schema_version,
          session_id: config.session_id,
          round: config.round,
          gallery_title: config.gallery_title,
          reviewer_name: (reviewerInput.value || '').trim(),
          submitted_unix_secs: Math.floor(Date.now() / 1000),
          general_notes: (generalNotesInput.value || '').trim(),
          photos: photos.map(function (p) {
            var s = state.byPhoto[p.photo_id];
            return {
              photo_id: p.photo_id,
              image_rel_path: p.image_rel_path,
              image_sha256: p.image_sha256,
              display_name: p.display_name,
              favorite: Boolean(s.favorite),
              decision: s.decision,
              comment: s.comment || '',
              annotations: s.annotations.map(function (a) {
                return {
                  id: a.id,
                  kind: a.kind,
                  x: round4(a.x),
                  y: round4(a.y),
                  w: a.kind === 'rect' ? round4(a.w) : 0,
                  h: a.kind === 'rect' ? round4(a.h) : 0,
                  category: a.category,
                  comment: a.comment || ''
                };
              })
            };
          })
        };
      }

      function matchesFilter(photo) {
        var s = state.byPhoto[photo.photo_id];
        if (currentFilter === 'favorites') { return s.favorite; }
        if (currentFilter === 'approved') { return s.decision === 'approved'; }
        if (currentFilter === 'revision') { return s.decision === 'revision_requested'; }
        if (currentFilter === 'annotated') { return s.annotations.length > 0 || Boolean((s.comment || '').trim()); }
        if (currentFilter === 'pending') { return s.decision === 'pending'; }
        return true;
      }

      function refreshCard(photo) {
        var card = gridEl.querySelector('.photo-card[data-photo-id="' + photo.photo_id + '"]');
        if (!card) { return; }
        var s = state.byPhoto[photo.photo_id];
        card.classList.toggle('is-approved', s.decision === 'approved');
        card.classList.toggle('is-revision', s.decision === 'revision_requested');
        card.classList.toggle('is-hidden', !matchesFilter(photo));

        var favBtn = card.querySelector('[data-card-fav]');
        var appBtn = card.querySelector('[data-card-approve]');
        var revBtn = card.querySelector('[data-card-revise]');
        var noteBtn = card.querySelector('[data-card-annotate]');
        if (favBtn) {
          favBtn.classList.toggle('is-active', s.favorite);
          favBtn.textContent = s.favorite ? 'Favorited' : 'Favorite';
        }
        if (appBtn) { appBtn.classList.toggle('is-active', s.decision === 'approved'); }
        if (revBtn) { revBtn.classList.toggle('is-active', s.decision === 'revision_requested'); }
        if (noteBtn) {
          var n = s.annotations.length;
          noteBtn.textContent = n > 0 ? ('Notes (' + n + ')') : 'Notes';
        }

        var badgesWrap = card.querySelector('[data-badges-for]');
        if (badgesWrap) {
          badgesWrap.textContent = '';
          var left = document.createElement('span');
          if (s.decision === 'approved') {
            left.className = 'badge ok';
            left.textContent = 'Approved';
            badgesWrap.appendChild(left);
          } else if (s.decision === 'revision_requested') {
            left.className = 'badge warn';
            left.textContent = 'Revision';
            badgesWrap.appendChild(left);
          }
          if (s.favorite) {
            var favBadge = document.createElement('span');
            favBadge.className = 'badge fav';
            favBadge.textContent = 'Favorite';
            badgesWrap.appendChild(favBadge);
          }
          if (s.annotations.length > 0) {
            var annBadge = document.createElement('span');
            annBadge.className = 'badge';
            annBadge.textContent = s.annotations.length + (s.annotations.length === 1 ? ' note' : ' notes');
            badgesWrap.appendChild(annBadge);
          }
        }
      }

      function refreshStats() {
        var favs = 0, approved = 0, revisions = 0, notes = 0, visible = 0;
        photos.forEach(function (p) {
          var s = state.byPhoto[p.photo_id];
          if (s.favorite) { favs += 1; }
          if (s.decision === 'approved') { approved += 1; }
          if (s.decision === 'revision_requested') { revisions += 1; }
          notes += s.annotations.length;
          if (matchesFilter(p)) { visible += 1; }
        });
        statTotal.textContent = photos.length + ' total';
        statFav.textContent = favs + ' favorites';
        statApproved.textContent = approved + ' approved';
        statRevision.textContent = revisions + ' revisions';
        statNotes.textContent = notes + ' notes';

        var existingEmpty = document.getElementById('empty-filter-state');
        if (visible === 0) {
          if (!existingEmpty) {
            existingEmpty = document.createElement('div');
            existingEmpty.id = 'empty-filter-state';
            existingEmpty.className = 'empty-state';
            existingEmpty.textContent = 'No photographs match this filter.';
            gridEl.appendChild(existingEmpty);
          }
        } else if (existingEmpty) {
          existingEmpty.remove();
        }
      }

      function syncOverlayGeometry() {
        if (!lightbox.classList.contains('is-open')) { return; }
        lbOverlay.style.left = lbImg.offsetLeft + 'px';
        lbOverlay.style.top = lbImg.offsetTop + 'px';
        lbOverlay.style.width = lbImg.clientWidth + 'px';
        lbOverlay.style.height = lbImg.clientHeight + 'px';
      }

      function setTool(tool) {
        activeTool = tool;
        toolView.classList.toggle('is-active', tool === 'view');
        toolPin.classList.toggle('is-active', tool === 'pin');
        toolRect.classList.toggle('is-active', tool === 'rect');
        lbOverlay.classList.toggle('mode-pin', tool === 'pin');
        lbOverlay.classList.toggle('mode-rect', tool === 'rect');
      }

      function closeAnnEditor() {
        pendingAnn = null;
        annEditor.classList.add('is-hidden');
        annEditorText.value = '';
      }

      function openAnnEditor(ann) {
        pendingAnn = ann;
        annEditorTitle.textContent = ann.kind === 'rect'
          ? 'New Region Box Note (' + (categoryLabels[ann.category] || 'General') + ')'
          : 'New Pin Note (' + (categoryLabels[ann.category] || 'General') + ')';
        annEditorText.value = '';
        annEditor.classList.remove('is-hidden');
        annEditorText.focus();
      }

      function renderOverlaysAndList() {
        var photo = photos[currentIndex];
        var s = state.byPhoto[photo.photo_id];
        lbOverlay.textContent = '';
        lbAnnList.textContent = '';
        lbAnnCount.textContent = String(s.annotations.length);

        s.annotations.forEach(function (ann, idx) {
          var color = categoryColors[ann.category] || '#e0a458';
          var isSelected = ann.id === selectedAnnId;

          if (overlaysVisible) {
            if (ann.kind === 'rect') {
              var box = document.createElement('div');
              box.className = 'ann-rect' + (isSelected ? ' is-selected' : '');
              box.style.left = (ann.x * 100) + '%';
              box.style.top = (ann.y * 100) + '%';
              box.style.width = (ann.w * 100) + '%';
              box.style.height = (ann.h * 100) + '%';
              box.style.borderColor = color;
              var tag = document.createElement('span');
              tag.className = 'ann-rect-tag';
              tag.style.background = color;
              tag.textContent = String(idx + 1);
              box.appendChild(tag);
              box.addEventListener('click', function (ev) {
                ev.stopPropagation();
                selectedAnnId = ann.id;
                renderOverlaysAndList();
              });
              lbOverlay.appendChild(box);
            } else {
              var pin = document.createElement('button');
              pin.type = 'button';
              pin.className = 'ann-pin' + (isSelected ? ' is-selected' : '');
              pin.style.left = (ann.x * 100) + '%';
              pin.style.top = (ann.y * 100) + '%';
              pin.style.background = color;
              pin.textContent = String(idx + 1);
              pin.addEventListener('click', function (ev) {
                ev.stopPropagation();
                selectedAnnId = ann.id;
                renderOverlaysAndList();
              });
              lbOverlay.appendChild(pin);
            }
          }

          var card = document.createElement('div');
          card.className = 'ann-card' + (isSelected ? ' is-selected' : '');
          var head = document.createElement('div');
          head.className = 'ann-card-head';
          var leftLabel = document.createElement('strong');
          leftLabel.textContent = '#' + (idx + 1) + ' ' + (categoryLabels[ann.category] || 'General')
            + (ann.kind === 'rect' ? ' (Region)' : ' (Pin)');
          var delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'btn btn-sm';
          delBtn.textContent = 'Remove';
          delBtn.addEventListener('click', function (ev) {
            ev.stopPropagation();
            s.annotations = s.annotations.filter(function (x) { return x.id !== ann.id; });
            if (selectedAnnId === ann.id) { selectedAnnId = null; }
            saveLocalDraft();
            refreshAllUI();
          });
          head.appendChild(leftLabel);
          head.appendChild(delBtn);

          var body = document.createElement('p');
          body.className = 'ann-card-text';
          body.textContent = ann.comment || '(No comment text)';

          card.appendChild(head);
          card.appendChild(body);
          card.addEventListener('click', function () {
            selectedAnnId = ann.id;
            renderOverlaysAndList();
          });
          lbAnnList.appendChild(card);
        });

        if (!s.annotations.length) {
          var hint = document.createElement('p');
          hint.className = 'photo-caption';
          hint.textContent = 'Select "Add Pin" or "Draw Region" above to annotate a specific area on this photo.';
          lbAnnList.appendChild(hint);
        }
      }

      function renderLightbox() {
        var photo = photos[currentIndex];
        var s = state.byPhoto[photo.photo_id];
        closeAnnEditor();
        selectedAnnId = null;
        lbImg.src = photo.image_rel_path;
        lbImg.alt = photo.title || photo.display_name;
        lbCounter.textContent = (currentIndex + 1) + ' / ' + photos.length;
        lbFilename.textContent = photo.display_name;
        if (lbDownload) {
          lbDownload.href = photo.image_rel_path;
          lbDownload.setAttribute('download', photo.download_name || 'photo.jpg');
        }
        lbFavBtn.classList.toggle('is-active', s.favorite);
        lbFavBtn.textContent = s.favorite ? 'Favorited' : 'Favorite';
        lbApproveBtn.classList.toggle('is-active', s.decision === 'approved');
        lbReviseBtn.classList.toggle('is-active', s.decision === 'revision_requested');
        lbPendingBtn.classList.toggle('is-active', s.decision === 'pending');
        lbComment.value = s.comment || '';
        lbMetaTitle.textContent = photo.title || photo.display_name;
        lbMetaCaption.textContent = photo.caption || '';
        if (photo.exif) {
          lbMetaExif.textContent = photo.exif;
          lbMetaExif.classList.remove('is-hidden');
        } else {
          lbMetaExif.textContent = '';
          lbMetaExif.classList.add('is-hidden');
        }
        syncOverlayGeometry();
        renderOverlaysAndList();
      }

      function refreshAllUI() {
        photos.forEach(refreshCard);
        refreshStats();
        if (lightbox.classList.contains('is-open')) {
          var s = state.byPhoto[photos[currentIndex].photo_id];
          lbFavBtn.classList.toggle('is-active', s.favorite);
          lbFavBtn.textContent = s.favorite ? 'Favorited' : 'Favorite';
          lbApproveBtn.classList.toggle('is-active', s.decision === 'approved');
          lbReviseBtn.classList.toggle('is-active', s.decision === 'revision_requested');
          lbPendingBtn.classList.toggle('is-active', s.decision === 'pending');
          renderOverlaysAndList();
        }
      }

      function openLightbox(idx, triggerEl) {
        currentIndex = (idx + photos.length) % photos.length;
        lastTrigger = triggerEl || null;
        lightbox.classList.add('is-open');
        lightbox.setAttribute('aria-hidden', 'false');
        document.body.classList.add('lightbox-open');
        renderLightbox();
        requestAnimationFrame(syncOverlayGeometry);
      }

      function closeLightbox() {
        if (!lightbox.classList.contains('is-open')) { return; }
        closeAnnEditor();
        lightbox.classList.remove('is-open');
        lightbox.setAttribute('aria-hidden', 'true');
        document.body.classList.remove('lightbox-open');
        if (lastTrigger && typeof lastTrigger.focus === 'function') { lastTrigger.focus(); }
      }

      function normalizedPoint(ev) {
        var rect = lbOverlay.getBoundingClientRect();
        if (rect.width <= 1 || rect.height <= 1) { return null; }
        return {
          x: clamp01((ev.clientX - rect.left) / rect.width),
          y: clamp01((ev.clientY - rect.top) / rect.height)
        };
      }

      lbOverlay.addEventListener('pointerdown', function (ev) {
        if (ev.button !== 0 || activeTool === 'view' || ev.target !== lbOverlay) { return; }
        var pt = normalizedPoint(ev);
        if (!pt) { return; }
        if (activeTool === 'pin') {
          openAnnEditor({
            id: 'ann_' + Date.now() + '_' + (annSeq++),
            kind: 'pin',
            x: round4(pt.x),
            y: round4(pt.y),
            w: 0,
            h: 0,
            category: annCategory.value || 'retouch'
          });
        } else if (activeTool === 'rect') {
          dragStart = pt;
          if (draftRectEl) { draftRectEl.remove(); }
          draftRectEl = document.createElement('div');
          draftRectEl.className = 'ann-draft-rect';
          draftRectEl.style.left = (pt.x * 100) + '%';
          draftRectEl.style.top = (pt.y * 100) + '%';
          draftRectEl.style.width = '0%';
          draftRectEl.style.height = '0%';
          lbOverlay.appendChild(draftRectEl);
          if (lbOverlay.setPointerCapture) {
            try { lbOverlay.setPointerCapture(ev.pointerId); } catch (_) {}
          }
        }
      });

      lbOverlay.addEventListener('pointermove', function (ev) {
        if (!dragStart || !draftRectEl) { return; }
        var pt = normalizedPoint(ev);
        if (!pt) { return; }
        var x = Math.min(dragStart.x, pt.x);
        var y = Math.min(dragStart.y, pt.y);
        var w = Math.abs(pt.x - dragStart.x);
        var h = Math.abs(pt.y - dragStart.y);
        draftRectEl.style.left = (x * 100) + '%';
        draftRectEl.style.top = (y * 100) + '%';
        draftRectEl.style.width = (w * 100) + '%';
        draftRectEl.style.height = (h * 100) + '%';
      });

      lbOverlay.addEventListener('pointerup', function (ev) {
        if (!dragStart) { return; }
        var pt = normalizedPoint(ev) || dragStart;
        var start = dragStart;
        dragStart = null;
        if (draftRectEl) { draftRectEl.remove(); draftRectEl = null; }
        var x = round4(Math.min(start.x, pt.x));
        var y = round4(Math.min(start.y, pt.y));
        var w = round4(Math.abs(pt.x - start.x));
        var h = round4(Math.abs(pt.y - start.y));
        if (w < 0.01 || h < 0.01) {
          openAnnEditor({
            id: 'ann_' + Date.now() + '_' + (annSeq++),
            kind: 'pin',
            x: round4(start.x),
            y: round4(start.y),
            w: 0,
            h: 0,
            category: annCategory.value || 'retouch'
          });
        } else {
          openAnnEditor({
            id: 'ann_' + Date.now() + '_' + (annSeq++),
            kind: 'rect',
            x: x,
            y: y,
            w: Math.min(w, round4(1 - x)),
            h: Math.min(h, round4(1 - y)),
            category: annCategory.value || 'retouch'
          });
        }
      });

      annEditorSave.addEventListener('click', function () {
        if (!pendingAnn) { return; }
        var photo = photos[currentIndex];
        var s = state.byPhoto[photo.photo_id];
        if (s.annotations.length >= 100) {
          showToast('Maximum 100 annotations per photo reached.');
          return;
        }
        pendingAnn.comment = (annEditorText.value || '').trim().slice(0, 2000);
        s.annotations.push(pendingAnn);
        selectedAnnId = pendingAnn.id;
        if (s.decision === 'pending') {
          s.decision = 'revision_requested';
        }
        closeAnnEditor();
        saveLocalDraft();
        refreshAllUI();
      });

      annEditorCancel.addEventListener('click', closeAnnEditor);
      lbImg.addEventListener('load', syncOverlayGeometry);
      window.addEventListener('resize', syncOverlayGeometry);
      if (typeof ResizeObserver === 'function') {
        try {
          var ro = new ResizeObserver(syncOverlayGeometry);
          ro.observe(lbImg);
        } catch (_) {}
      }

      toolView.addEventListener('click', function () { setTool('view'); });
      toolPin.addEventListener('click', function () { setTool('pin'); });
      toolRect.addEventListener('click', function () { setTool('rect'); });
      toggleOverlays.addEventListener('click', function () {
        overlaysVisible = !overlaysVisible;
        toggleOverlays.textContent = overlaysVisible ? 'Hide Pins' : 'Show Pins';
        renderOverlaysAndList();
      });

      lbFavBtn.addEventListener('click', function () {
        var s = state.byPhoto[photos[currentIndex].photo_id];
        s.favorite = !s.favorite;
        saveLocalDraft();
        refreshAllUI();
      });
      lbApproveBtn.addEventListener('click', function () {
        var s = state.byPhoto[photos[currentIndex].photo_id];
        s.decision = (s.decision === 'approved') ? 'pending' : 'approved';
        saveLocalDraft();
        refreshAllUI();
      });
      lbReviseBtn.addEventListener('click', function () {
        var s = state.byPhoto[photos[currentIndex].photo_id];
        s.decision = (s.decision === 'revision_requested') ? 'pending' : 'revision_requested';
        saveLocalDraft();
        refreshAllUI();
      });
      lbPendingBtn.addEventListener('click', function () {
        var s = state.byPhoto[photos[currentIndex].photo_id];
        s.decision = 'pending';
        saveLocalDraft();
        refreshAllUI();
      });
      lbComment.addEventListener('input', function () {
        var s = state.byPhoto[photos[currentIndex].photo_id];
        s.comment = lbComment.value.slice(0, 2000);
        saveLocalDraft();
        refreshStats();
      });

      lbPrev.addEventListener('click', function (ev) {
        ev.stopPropagation();
        currentIndex = (currentIndex - 1 + photos.length) % photos.length;
        renderLightbox();
      });
      lbNext.addEventListener('click', function (ev) {
        ev.stopPropagation();
        currentIndex = (currentIndex + 1) % photos.length;
        renderLightbox();
      });
      lbClose.addEventListener('click', closeLightbox);

      cards.forEach(function (card, idx) {
        var photo = photos[idx];
        if (!photo) { return; }
        var trig = card.querySelector('.photo-trigger');
        if (trig) {
          trig.addEventListener('click', function () { openLightbox(idx, trig); });
        }
        var favBtn = card.querySelector('[data-card-fav]');
        if (favBtn) {
          favBtn.addEventListener('click', function () {
            state.byPhoto[photo.photo_id].favorite = !state.byPhoto[photo.photo_id].favorite;
            saveLocalDraft();
            refreshAllUI();
          });
        }
        var appBtn = card.querySelector('[data-card-approve]');
        if (appBtn) {
          appBtn.addEventListener('click', function () {
            var s = state.byPhoto[photo.photo_id];
            s.decision = (s.decision === 'approved') ? 'pending' : 'approved';
            saveLocalDraft();
            refreshAllUI();
          });
        }
        var revBtn = card.querySelector('[data-card-revise]');
        if (revBtn) {
          revBtn.addEventListener('click', function () {
            var s = state.byPhoto[photo.photo_id];
            s.decision = (s.decision === 'revision_requested') ? 'pending' : 'revision_requested';
            saveLocalDraft();
            refreshAllUI();
          });
        }
        var noteBtn = card.querySelector('[data-card-annotate]');
        if (noteBtn) {
          noteBtn.addEventListener('click', function () {
            openLightbox(idx, noteBtn);
            setTool('pin');
          });
        }
      });

      filterBtns.forEach(function (btn) {
        btn.addEventListener('click', function () {
          currentFilter = btn.dataset.filter || 'all';
          filterBtns.forEach(function (b) { b.classList.toggle('is-active', b === btn); });
          refreshAllUI();
        });
      });

      reviewerInput.addEventListener('input', function () {
        state.reviewer_name = reviewerInput.value;
        saveLocalDraft();
      });
      generalNotesInput.addEventListener('input', function () {
        state.general_notes = generalNotesInput.value;
        saveLocalDraft();
      });

      downloadBtn.addEventListener('click', function () {
        var payload = buildFeedbackPayload();
        var json = JSON.stringify(payload, null, 2);
        var fileName = config.session_id + '_round_' + config.round + '_feedback.json';
        var downloaded = false;
        try {
          var blob = new Blob([json], { type: 'application/json' });
          var url = URL.createObjectURL(blob);
          var link = document.createElement('a');
          link.href = url;
          link.download = fileName;
          document.body.appendChild(link);
          link.click();
          link.remove();
          setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
          downloaded = true;
        } catch (_) {}
        if (downloaded) {
          showToast('Saved feedback file: ' + fileName);
        } else {
          fallbackText.value = json;
          fallbackModal.classList.add('is-open');
        }
      });

      fallbackCopy.addEventListener('click', function () {
        fallbackText.select();
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(fallbackText.value);
          } else {
            document.execCommand('copy');
          }
          showToast('Feedback JSON copied to clipboard.');
        } catch (_) {}
      });
      fallbackClose.addEventListener('click', function () {
        fallbackModal.classList.remove('is-open');
      });

      loadInput.addEventListener('change', function () {
        var file = loadInput.files && loadInput.files[0];
        loadInput.value = '';
        if (!file) { return; }
        var reader = new FileReader();
        reader.onload = function () {
          try {
            var doc = JSON.parse(String(reader.result || ''));
            if (applyImportedPayload(doc)) {
              showToast('Loaded feedback file into this gallery.');
            }
          } catch (_) {
            showToast('Could not parse feedback JSON file.');
          }
        };
        reader.readAsText(file);
      });

      document.addEventListener('keydown', function (ev) {
        if (!lightbox.classList.contains('is-open')) { return; }
        var tag = document.activeElement ? document.activeElement.tagName : '';
        if (ev.key === 'Escape') {
          ev.preventDefault();
          if (!annEditor.classList.contains('is-hidden')) {
            closeAnnEditor();
          } else {
            closeLightbox();
          }
          return;
        }
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') { return; }
        if (ev.key === 'ArrowLeft') {
          ev.preventDefault();
          currentIndex = (currentIndex - 1 + photos.length) % photos.length;
          renderLightbox();
        } else if (ev.key === 'ArrowRight') {
          ev.preventDefault();
          currentIndex = (currentIndex + 1) % photos.length;
          renderLightbox();
        } else if (ev.key === 'f' || ev.key === 'F') {
          lbFavBtn.click();
        } else if (ev.key === 'a' || ev.key === 'A') {
          lbApproveBtn.click();
        } else if (ev.key === 'r' || ev.key === 'R') {
          lbReviseBtn.click();
        }
      });

      refreshAllUI();
    })();"#;
