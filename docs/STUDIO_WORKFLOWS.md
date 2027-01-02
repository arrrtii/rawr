# RAWr studio controls

Press **?** for the shortcut sheet. The following workflows use the existing catalog, Develop recipes and Compose documents.

## Library

- Hold **Space** over a thumbnail for a larger preview. Release to return to the same selection.
- Use **Back** and **Forward**, or **Alt + Left** and **Alt + Right**, to revisit folders, collections and filters. Each visit remembers the grid position.
- Choose **Saved filters**, enter a name and choose **Save filter**. A saved filter can be applied in another folder. Remove individual criteria using the × beside each filter.
- Use **Ctrl + mouse wheel** over the filmstrip to resize its thumbnails.

## Photo tools

In Library, select a set of photos and open **Photo tools** beside **Cull bursts**. The active photo is the reference or base. Check its filename before applying changes.

- [**Astro**](ASTRO.md) sits beside **Compose**. Select your lights in Library, open Astro and choose **Inspect frames**. Review stars at 1:1, check the sky mask, then save a new FITS or Linear DNG. Switching tabs keeps the current sequence open. Choose **Save setup** to reopen it later.
- **Time Brush** aligns 2–16 stills. Paint **Smooth motion**, **Light trails**, **Remove motion** or **Freeze frame** and adjust the frame range. For a clean background, choose frames where the area is unobstructed most of the time. Inspect alignment at edges and erase spill before applying. Up to four effects become separate 8-bit Compose layers with editable masks and opacity. Change the frame range before applying. The combined native layer budget is 512 MiB.
- **Smart RAW Fusion** merges 2–32 originals of the same scene. Start with the sharpest base, check the aligned result at native size, and review moving subjects and bright areas. Save a new 16-bit Linear DNG at the base resolution. Fusion uses the source frames before Develop and Compose edits.
- **Follow Subject** is also available from Compare and Survey. Choose a face, an eye or a custom detail and inspect aligned crops at 100%. Confirm ambiguous faces by hand. The first 24 stills are available in one review. A **1:1 RAW** label means that the detailed view is showing decoded source pixels.
- **Sensor Dust Removal** needs at least two different scenes with matching camera, dimensions and orientation. Include a smooth, bright area where possible. Inspect recurring dust and hot pixels, disable false matches, save the camera map and review compatible photos before adding spot corrections. RAWr skips extreme transforms by default.
- **Person Sync** follows individual People and Under Eyes masks across a selection. On single-face references it also accepts masks for all people. Review the face pairs and click **Skip** or a different face to change an assignment. The local SFace model can suggest matches. Missing or ambiguous matches need manual assignment. Face descriptors last only for this review. RAWr rebuilds the selected portrait layers on each target.
- In **Person Sync**, enable **Track brush corrections** to transfer painted details near a face. Check the overlays before applying. Green marks additions, red marks subtractions and blue marks edge refinement. Standalone brushes and painted Subject or Background masks require a single face. Leave uncertain matches out of the batch.
- **Shoot Timeline** arranges two or more selected photos in capture order. Choose **+ Key** to keep a frame's current adjustments or edit a frame to make it a keyframe. Choose exposure, white balance, tone and presence groups to interpolate. Click a boundary between frames to insert a stop or bridge a detected change of light or camera. **Hold edge keyframes** extends the nearest keyframe beyond the first and last keys in each segment. Review the proposed changes before applying them.
- **Recover detail from nearby frames** uses a sharper shot of the same scene. Draw a box around a soft detail, choose **Find sharper detail** and compare the aligned result with the base. Check for changes in expression or motion. **Add to Compose** adds a layer you can mask or remove. If no suitable frame is found, the base stays unchanged.
- Open **Personal editing profiles** to learn from your edits. In **Learn / Retrain**, start with two or more edited photos, name a profile and choose its genre. RAWr samples up to 128 photos and stores the profile locally. In **Apply & Preview**, review the suggested slider values for the active photo, choose the groups and adjust strength. Applying creates an undoable Develop edit and preserves the photo's crop, masks and spot corrections. Manage saved profiles under **Edit Profile**. The same tool is available in Develop.
- **Match Look** measures the developed images. Choose which characteristics to match, set the strength and choose **Preview matches**. Click a thumbnail to compare a larger pair. Skin and subject brightness use additional local masks when those regions can be isolated in both frames. The other controls adjust editable Develop sliders.
- **Perfect Group Photo** compares expressions and sharpness in a burst. Review the proposed face for each person. Keep the original wherever you prefer it. **Add to Compose** adds editable layers to the base photo.
- **Remove from Other Frames** looks for a clear view of the background in nearby shots. Select the donors yourself or start with one photo to try nearby frames. Draw a box and choose **Find background**. Inspect the alignment before adding the result to Compose. If no reliable view is found, **Reconstruct** offers a separate fill operation.
- **Delivery Check** reviews the selection for possible focus, blink, clipping, color, duplication, crop, mask and finishing issues. Click a preview to inspect it or open it in Develop. In Export, enable **Review delivery quality before export** to review the chosen scope before queuing it. These are suggestions from reduced previews. Verify critical detail at full size.

Person Sync and Match Look leave the reference untouched. Shoot Timeline can change any checked frame, including an edited keyframe. **Undo sync** restores the latest batch and skips photos whose edits have since changed. A stopped batch keeps the completed photos available for undo.

## Burst review

Choose **Cull bursts** in Library. Select two or more photos first to compare that selection as one group. With a single selection, RAWr looks for stacks and similar frames in the filtered view using capture times and thumbnail similarity.

Drag on a photo to move the detail crops together. Use **Left** and **Right** to change the candidate. **Sharpness** shows a thumbnail-based estimate. Check fine details yourself before deciding.

**P** saves a pick and advances to the next burst. Other frames remain unchanged until you choose **Review rejects** and then **Apply reject flags**. Choose **Restore** to leave a frame out of the proposed rejects. Existing picks are protected. Closing the review keeps saved picks and discards unapplied proposals. No photos are deleted.

## Develop

- Press **Shift+E** or choose **Edit Object** in Masks. Click a detail to open its controls. Choose a category to override Auto. Shift-click and Alt-click refine a point selection with positive and negative points. Toggle **Mask** to inspect coverage or **Before** to compare. **Create editable mask** adds one step to the photo's history. On architecture, Guided Upright adjusts perspective across the whole photo.
- In **Replace Color**, click the material to sample its original color. Set the destination swatch, pick another point or sample a reference photo. **Range** controls how closely other colors must match the source. At 100 the effect covers the entire mask. Adjust both swatches and amount later in Local Adjustments. With multiple photos selected, choose **Apply here & review selection** to rebuild the mask on each target. Confirm the results individually before applying. Point prompts keep their image coordinates and people keep their left-to-right index.
- **Depth-Aware Atmosphere** uses an existing depth map when possible. Choose a preset, move the depth point, then adjust density, height, color or sun position. The moving preview uses a reduced image. Applying creates editable local masks. Check highlights in Develop when using strong curves or LUTs.
- In **History**, open **History Branches** to fork a named version at an earlier step. Compare branches with the wipe or loupe, copy selected adjustments or preview selective undo. Review conflicts when later edits affect the same setting. The branch graph is local to this computer and keyed by the photo path. Save important versions as virtual copies before moving photos.
- **3D Relighting** places up to six lights on the photo. Start with Window, Softbox, Rim or Golden Hour, then drag a numbered pin or its direction handle. Adjust distance, softness, temperature and intensity in the panel. Rebuild the depth map after a geometry change.
- In **3D Relighting → Map existing light**, sample up to four regions under different light sources. Choose a neutral surface for white balance. Drag a pin to resample, adjust reach and spill, or enable **Shift shadow** and drag the blue handle. The map estimates coverage from color, brightness and position. **Create editable masks** saves the result in Masks. The sampling pins last for this session only.
- **Color Anchors → Pick anchor** samples up to eight colors to protect while you edit. Set **Strength**, **Range** and **Tone** for each swatch. Enable **Local** to limit protection to a radius around the sample. Cropping out the sample pauses its protection. Anchors are saved with the photo and apply on export.
- Under **Masks**, choose **New linked** to reuse a selection with independent adjustments. **Combine with earlier mask** adds, intersects or subtracts another selection. **Protect from color grading** shields the selection from the global grading wheels. In Compose, use **Use Develop mask → Link live** for a link that refreshes on export. **Copy preview** and **Detach** freeze the coverage at preview resolution.
- Choose **AI Mask Inspector → Check edges**. Switch between the photo, black, gray, white and a custom backdrop. Step through suggestions with **Previous** and **Next**. Use **Paint in**, **Paint out** or **Refine Edge**, then check again.

- Press **W** for white balance or choose **Point Color**. Hover over the photo to preview the average color inside the 5 × 5 frame. Click to apply the sample.
- **Modified only** filters adjustment groups and individual Basic sliders. **Pinned** shows pinned groups and favorite Basic sliders.
- Drag a slider label to adjust the value. Hold **Shift** for smaller steps. Double-click to reset. Right-click for copy, paste, reset and pin.
- Hold the eye beside an adjustment group to bypass it. **Alt + press** on the group reset button or modified dot previews the reset. Release to restore the edit.
- Tap **Space** to toggle Fit and 1:1, or hold it and drag to pan while another tool is selected.

## Inspect and compare

Open these tools from **View** in Develop or **Workspace** on macOS. The first render uses a reduced preview. Choose **Full size** to inspect the available image at higher resolution. Check the displayed dimensions when judging small details.

- **Shift + I** opens **Pixel Inspector** in Develop or Compose. Click a pixel or nudge the sample with the arrow keys. RAWr ranks adjustments or layers by the change at that point when each is bypassed independently. These differences can overlap. Select a result to compare, then choose **Go to adjustment** to edit it.
- **Shift + Y** opens **Adaptive Before / After**. Select one group, move the split slider and hover over the photo to compare in the 100–400% loupe. Click to set the point the loupe returns to when you move off the image.
- **Natural Retouching Guard** looks for local texture loss and unusually bright eyes or teeth. Inspect each flagged area before making changes. The reduction slider scales all adjustments on the selected mask. **Apply to this mask** creates one undoable change. **Edit mask manually** opens the mask controls.

## Moving a shoot between computers

1. Select the originals and open **File → Portable Shoot**. Pack the Smart Previews, edits, masks, ratings and embedded Compose layers. Presets are optional. Embed or remove external assets first.
2. Transfer the package by file copy or use **Send via Tailscale** on configured devices. On the second computer choose **Open package** and extract to a fresh folder. Keep the names of the previews and their sidecars together. Import any bundled presets you want to use.
3. Use **Return edits** in that folder. On the original computer open the originals in Library and choose **Review returned edits**. RAWr matches by content. Review each conflict before applying. Keeping local changes is the default.

## Client Review

Open **File → Client Review**, export the proofing gallery and share the whole folder. The client can open `index.html` offline, select favorites, mark regions, request changes, approve photos and download a feedback JSON file. Import it on the computer that created the gallery. RAWr uses the local session to match photos. Review the annotations and make a collection from the approved images. Keep the source files in place until the review is complete.

Export a revision round to a fresh folder. You can include just the photos with requests for changes. Each round keeps its own approvals and notes. To resume a review in the gallery, load the feedback file from that same round.

## Export

Enable **Intelligent Multi-Crop** in **Export Photos** to create several aspect ratios in one batch. Choose from 16:9, 4:5, 1:1 and 9:16 or add a custom ratio. Drag the focal point to reframe linked crops together. Adjust an individual crop separately and choose **Relink** to restore automatic framing.

Review each photo, especially when using thumbnail previews. Automatic framing runs again on the developed image during export. Set a manual crop when placement matters. The filename token `{crop}` inserts the ratio tag. Check the file count before exporting. Turning Multi-Crop off returns to a single output per photo. RAWr remembers the framing settings for the current session.

## Compose

Use the arrows above the 19 tools to toggle names. Drag a tool to change its position. Right-click to reset the order. Tap a shortcut to select a tool, or hold its key temporarily and release it after finishing the stroke.

Press **I** for the Eyedropper. Hover to magnify the pixel under the pointer and see its swatch, hex code and RGB values. Click or drag to set the foreground color. Right-click to open the color picker beside the sample. Click the hex code to copy it, choose **Apply** to set the color, or press **Esc** to cancel.

Choose **Layer**, **Layer Mask** or **Quick Mask** above the stack. The layer list and properties scroll separately. The inspector's **File** menu includes layered document, PSD, focus stack, flattened export and GPU memory actions.

## Sync and undo

Select a source and targets in Library, then choose **Sync Edits**. **Ctrl + Shift + S** also opens Sync. Check the target count before applying. Without a multi-selection in Library, sync can include the entire current scope, including hidden results.

Choose the source, adjustment groups and included targets. Page through the targets in pairs. Drag the divider to compare existing edits on the left with the proposed result on the right. Previews use reduced-resolution GPU renders. An unavailable preview does not automatically exclude a target.

Use **Undo sync** in the status bar after a batch. RAWr checks each target's active copy and recipe before restoring it, preserving subsequent metadata changes. It skips newer recipe edits, changed copies and unavailable photos. Undo history is in memory for the current session. It retains the latest sync and recent rating or flag operations. **Ctrl + Z** also handles the most recent batch action outside Compose, which has its own layer history.

## Layout and appearance

On Windows and Linux, open **View → Workspace** or **File → Settings → Workspace**. On macOS, use **Workspace** in the app bar.

Choose Culling, Editing, Retouching or Presentation, or arrange the panels and save a named workspace. Drag a panel edge to change its width. **Float inspector** moves the inspector into a resizable window within RAWr. **F11** toggles the secondary display. Enable **Restore workspace at startup** to reopen the last layout when starting without a specific photo or folder.

Open **Appearance** to change canvas gray, selection color, spacing and Compose tool names. Hold **Hold for defaults** for a temporary comparison.
