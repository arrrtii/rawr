//! Native 10-bit / 16-bit float XDR / EDR display bridge for `rawr`.
//!
//! On macOS, queries `NSScreen` EDR headroom and opens an auxiliary AppKit
//! `NSWindow` backed by a `CAMetalLayer` configured for `MTLPixelFormatRGBA16Float`
//! (`wgpu::TextureFormat::Rgba16Float`) in `kCGColorSpaceExtendedLinearSRGB` with
//! `wantsExtendedDynamicRangeContent = YES`. The live `RawrGpuPipeline` renders
//! directly into the `Rgba16Float` surface via [`RawrGpuPipeline::render_to_hdr_surface`]
//! so specular highlights above SDR `1.0` display natively on Apple XDR panels.
//!
//! On non-macOS platforms, provides clean cross-platform stubs so the rest of
//! `rawr-app` compiles cleanly without platform `#[cfg]` sprawl.

use rawr_gpu::{CompareMode, RawrGpuPipeline, wgpu};

/// Current and potential Extended Dynamic Range (EDR) capabilities of the active display.
#[derive(Debug, Clone)]
pub struct DisplayEdrInfo {
    pub supports_edr: bool,
    pub current_headroom: f32,
    #[allow(dead_code)]
    pub potential_headroom: f32,
    pub display_label: String,
}

impl Default for DisplayEdrInfo {
    fn default() -> Self {
        Self {
            supports_edr: false,
            current_headroom: 1.0,
            potential_headroom: 1.0,
            display_label: "SDR 1.0x".to_owned(),
        }
    }
}

#[cfg(any(target_os = "macos", test))]
fn format_display_edr_label(supports_edr: bool, current_headroom: f32) -> String {
    if supports_edr {
        let clamped = if current_headroom.is_finite() {
            current_headroom.max(1.0)
        } else {
            1.0
        };
        format!("XDR {:.1}x (+{:.1} EV)", clamped, clamped.log2())
    } else {
        "SDR 1.0x".to_owned()
    }
}

/// Queries the primary display's Extended Dynamic Range (EDR) headroom.
///
/// On macOS, safely probes `+[NSScreen mainScreen]` using `respondsToSelector:`
/// before invoking the EDR headroom selectors. Returns [`DisplayEdrInfo::default`]
/// on SDR displays, older macOS versions, off-main-thread calls, or non-macOS targets.
pub fn query_display_edr_info() -> DisplayEdrInfo {
    #[cfg(target_os = "macos")]
    {
        imp::query_display_edr_info()
    }
    #[cfg(not(target_os = "macos"))]
    {
        DisplayEdrInfo::default()
    }
}

/// Native 16-bit floating-point HDR / EDR preview window driven directly by `wgpu`.
pub struct NativeEdrWindow {
    #[cfg(target_os = "macos")]
    inner: imp::MacEdrWindow,
    #[cfg(not(target_os = "macos"))]
    _unsupported: (),
}

impl NativeEdrWindow {
    /// Opens a native 16-bit float XDR / EDR preview window and binds a `wgpu` surface to it.
    pub fn open(
        instance: &wgpu::Instance,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            let inner = imp::MacEdrWindow::open(instance, adapter, device, title, width, height)?;
            Ok(Self { inner })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (instance, adapter, device, title, width, height);
            Err(
                "Native 10-bit XDR/EDR preview window is currently supported on macOS Metal \
                 displays; use HDR Edit + HDR Viz + 10-bit HDR AVIF/UltraHDR export on this \
                 platform."
                    .to_owned(),
            )
        }
    }

    /// Returns `true` if the native EDR preview window is currently open and visible.
    pub fn is_visible(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.inner.is_visible()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Closes the native EDR preview window and releases its GPU surface and OS resources.
    pub fn close(&mut self) {
        #[cfg(target_os = "macos")]
        {
            self.inner.close();
        }
    }

    /// Renders the current developed image directly onto the native `Rgba16Float` EDR surface.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        pipeline: &mut RawrGpuPipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        zoom: f32,
        pan_offset: [f32; 2],
        compare_mode: CompareMode,
        split_x: f32,
        edr_headroom: f32,
    ) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        {
            self.inner.render_frame(
                pipeline,
                device,
                queue,
                zoom,
                pan_offset,
                compare_mode,
                split_x,
                edr_headroom,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                pipeline,
                device,
                queue,
                zoom,
                pan_offset,
                compare_mode,
                split_x,
                edr_headroom,
            );
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{DisplayEdrInfo, format_display_edr_label};
    use objc2::encode::{Encode, Encoding, RefEncode};
    use objc2::rc::{Allocated, Retained};
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{MainThreadMarker, class, msg_send, sel};
    use objc2_foundation::NSString;
    use rawr_gpu::{CompareMode, RawrGpuPipeline, wgpu};
    use std::ffi::c_void;

    /// `MTLPixelFormatRGBA16Float` (`115`).
    const MTL_PIXEL_FORMAT_RGBA16_FLOAT: usize = 115;

    /// AppKit `NSWindowStyleMask` = Titled (1) | Closable (2) | Miniaturizable (4) | Resizable (8).
    const NS_WINDOW_STYLE_MASK: usize = 1 | 2 | 4 | 8;

    /// AppKit `NSBackingStoreBuffered` (`2`).
    const NS_BACKING_STORE_BUFFERED: usize = 2;

    #[cfg(target_pointer_width = "64")]
    type CGFloat = f64;
    #[cfg(target_pointer_width = "32")]
    type CGFloat = f32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MacPoint {
        x: CGFloat,
        y: CGFloat,
    }

    // SAFETY: `MacPoint` is `#[repr(C)]` and matches CoreGraphics `CGPoint` layout and encoding.
    #[allow(unsafe_code)]
    unsafe impl Encode for MacPoint {
        const ENCODING: Encoding =
            Encoding::Struct("CGPoint", &[CGFloat::ENCODING, CGFloat::ENCODING]);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MacSize {
        width: CGFloat,
        height: CGFloat,
    }

    // SAFETY: `MacSize` is `#[repr(C)]` and matches CoreGraphics `CGSize` layout and encoding.
    #[allow(unsafe_code)]
    unsafe impl Encode for MacSize {
        const ENCODING: Encoding =
            Encoding::Struct("CGSize", &[CGFloat::ENCODING, CGFloat::ENCODING]);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MacRect {
        origin: MacPoint,
        size: MacSize,
    }

    // SAFETY: `MacRect` is `#[repr(C)]` and matches CoreGraphics `CGRect` / AppKit `NSRect`.
    #[allow(unsafe_code)]
    unsafe impl Encode for MacRect {
        const ENCODING: Encoding =
            Encoding::Struct("CGRect", &[MacPoint::ENCODING, MacSize::ENCODING]);
    }

    /// Opaque CoreGraphics `CGColorSpace` pointee so `*mut OpaqueCGColorSpace` matches
    /// Objective-C's `CGColorSpaceRef` (`^{CGColorSpace=}`) encoding in debug `msg_send!` checks.
    #[repr(C)]
    struct OpaqueCGColorSpace {
        _priv: [u8; 0],
    }

    // SAFETY: `OpaqueCGColorSpace` is only ever handled behind a pointer matching `CGColorSpaceRef`.
    #[allow(unsafe_code)]
    unsafe impl RefEncode for OpaqueCGColorSpace {
        const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("CGColorSpace", &[]));
    }

    #[allow(unsafe_code)]
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        static kCGColorSpaceExtendedLinearSRGB: *const c_void;
        fn CGColorSpaceCreateWithName(name: *const c_void) -> *mut OpaqueCGColorSpace;
        fn CGColorSpaceRelease(space: *mut OpaqueCGColorSpace);
    }

    #[allow(unsafe_code)]
    #[link(name = "QuartzCore", kind = "framework")]
    unsafe extern "C" {}

    #[allow(unsafe_code)]
    pub(super) fn query_display_edr_info() -> DisplayEdrInfo {
        if MainThreadMarker::new().is_none() {
            return DisplayEdrInfo::default();
        }

        // SAFETY: `NSScreen` is a standard AppKit class on macOS; `mainScreen` returns a nullable
        // `NSScreen*` which `Option<Retained<AnyObject>>` retains safely.
        let screen: Option<Retained<AnyObject>> =
            unsafe { msg_send![class!(NSScreen), mainScreen] };
        let Some(screen) = screen else {
            return DisplayEdrInfo::default();
        };

        let mut current_headroom = 1.0_f32;
        let mut potential_headroom = 1.0_f32;

        // SAFETY: We guard each EDR selector with `respondsToSelector:` so older macOS versions
        // never throw an unrecognized-selector exception.
        unsafe {
            let cur_sel = sel!(maximumExtendedDynamicRangeColorComponentValue);
            let responds_cur: Bool = msg_send![&*screen, respondsToSelector: cur_sel];
            if responds_cur.as_bool() {
                let value: CGFloat =
                    msg_send![&*screen, maximumExtendedDynamicRangeColorComponentValue];
                if value.is_finite() && value >= 1.0 {
                    current_headroom = value as f32;
                }
            }

            let pot_sel = sel!(maximumPotentialExtendedDynamicRangeColorComponentValue);
            let responds_pot: Bool = msg_send![&*screen, respondsToSelector: pot_sel];
            if responds_pot.as_bool() {
                let value: CGFloat = msg_send![
                    &*screen,
                    maximumPotentialExtendedDynamicRangeColorComponentValue
                ];
                if value.is_finite() && value >= 1.0 {
                    potential_headroom = value as f32;
                }
            } else {
                potential_headroom = current_headroom;
            }
        }

        let supports_edr = potential_headroom > 1.05 || current_headroom > 1.05;
        let display_label = format_display_edr_label(supports_edr, current_headroom);

        DisplayEdrInfo {
            supports_edr,
            current_headroom,
            potential_headroom,
            display_label,
        }
    }

    pub(super) struct MacEdrWindow {
        surface: Option<wgpu::Surface<'static>>,
        config: wgpu::SurfaceConfiguration,
        window: Option<Retained<AnyObject>>,
        layer: Option<Retained<AnyObject>>,
        backing_scale: CGFloat,
    }

    impl MacEdrWindow {
        #[allow(unsafe_code)]
        pub(super) fn open(
            instance: &wgpu::Instance,
            adapter: &wgpu::Adapter,
            device: &wgpu::Device,
            title: &str,
            width: u32,
            height: u32,
        ) -> Result<Self, String> {
            if MainThreadMarker::new().is_none() {
                return Err(
                    "Native macOS EDR preview window must be opened on the main thread.".to_owned(),
                );
            }

            let logical_w = width.max(1);
            let logical_h = height.max(1);
            let rect = MacRect {
                origin: MacPoint { x: 120.0, y: 120.0 },
                size: MacSize {
                    width: logical_w as CGFloat,
                    height: logical_h as CGFloat,
                },
            };

            // SAFETY: Allocates and initializes an AppKit `NSWindow` on the main thread.
            let window: Retained<AnyObject> = unsafe {
                let alloc: Allocated<AnyObject> = msg_send![class!(NSWindow), alloc];
                let win: Option<Retained<AnyObject>> = msg_send![
                    alloc,
                    initWithContentRect: rect,
                    styleMask: NS_WINDOW_STYLE_MASK,
                    backing: NS_BACKING_STORE_BUFFERED,
                    defer: Bool::NO
                ];
                win.ok_or_else(|| "Failed to allocate macOS NSWindow for EDR preview.".to_owned())?
            };

            // SAFETY: Keeps ownership deterministic in Rust (`Retained<AnyObject>`) when the user
            // clicks the window close button.
            unsafe {
                let _: () = msg_send![&*window, setReleasedWhenClosed: Bool::NO];
                let ns_title = NSString::from_str(title);
                let _: () = msg_send![&*window, setTitle: &*ns_title];
            }

            // SAFETY: Creates a retained `CAMetalLayer` from the linked QuartzCore framework.
            let layer: Retained<AnyObject> = unsafe {
                let l: Option<Retained<AnyObject>> = msg_send![class!(CAMetalLayer), layer];
                l.ok_or_else(|| "Failed to create CAMetalLayer for macOS EDR preview.".to_owned())?
            };

            // SAFETY: Queries the window's Retina backing scale factor (fallback 1.0).
            let backing_scale: CGFloat = unsafe {
                let s: CGFloat = msg_send![&*window, backingScaleFactor];
                if s.is_finite() && s > 0.0 { s } else { 1.0 }
            };

            Self::assert_layer_edr_config(&layer);
            // SAFETY: `layer` is a valid retained `CAMetalLayer` configured on the main thread.
            unsafe {
                let _: () = msg_send![&*layer, setOpaque: Bool::YES];
                let _: () = msg_send![&*layer, setContentsScale: backing_scale];
            }

            // SAFETY: Attaches `CAMetalLayer` to the window's content view as a layer-hosting view
            // (`setLayer:` before `setWantsLayer:YES`) and brings the window forward.
            unsafe {
                let content_view: Option<Retained<AnyObject>> = msg_send![&*window, contentView];
                let content_view = content_view.ok_or_else(|| {
                    "NSWindow returned nil contentView while initializing EDR preview.".to_owned()
                })?;
                let _: () = msg_send![&*content_view, setLayer: &*layer];
                let _: () = msg_send![&*content_view, setWantsLayer: Bool::YES];
                let nil_sender: *const AnyObject = std::ptr::null();
                let _: () = msg_send![&*window, makeKeyAndOrderFront: nil_sender];
            }

            let layer_ptr = Retained::as_ptr(&layer) as *mut c_void;
            // SAFETY: `layer` is a valid, retained `CAMetalLayer` pointer whose lifetime outlives
            // `surface` (enforced by `close()` and `Drop` dropping `surface` before `layer`).
            let surface = unsafe {
                instance
                    .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer_ptr))
            }
            .map_err(|e| {
                // SAFETY: `window` is a valid retained `NSWindow` with `releasedWhenClosed = NO`
                // being closed on the main thread after surface creation failed.
                unsafe {
                    let nil_sender: *const AnyObject = std::ptr::null();
                    let _: () = msg_send![&*window, orderOut: nil_sender];
                    let _: () = msg_send![&*window, close];
                }
                format!("Failed to bind wgpu Metal surface to EDR CAMetalLayer: {e}")
            })?;

            let caps = surface.get_capabilities(adapter);
            let supports_rgba16f = caps.formats.contains(&wgpu::TextureFormat::Rgba16Float)
                || caps
                    .format_capabilities
                    .iter()
                    .any(|fc| fc.format == wgpu::TextureFormat::Rgba16Float);
            if !supports_rgba16f {
                drop(surface);
                // SAFETY: `surface` has been dropped and `window` is a valid retained `NSWindow`
                // with `releasedWhenClosed = NO` closed on the main thread.
                unsafe {
                    let nil_sender: *const AnyObject = std::ptr::null();
                    let _: () = msg_send![&*window, orderOut: nil_sender];
                    let _: () = msg_send![&*window, close];
                }
                return Err(
                    "Active Metal adapter does not advertise Rgba16Float surface support for EDR."
                        .to_owned(),
                );
            }

            let color_space = if caps
                .color_spaces(wgpu::TextureFormat::Rgba16Float)
                .contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
            {
                wgpu::SurfaceColorSpace::ExtendedSrgbLinear
            } else {
                wgpu::SurfaceColorSpace::Auto
            };
            let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
                wgpu::PresentMode::AutoVsync
            } else {
                caps.present_modes
                    .first()
                    .copied()
                    .unwrap_or(wgpu::PresentMode::Fifo)
            };
            let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
                wgpu::CompositeAlphaMode::Opaque
            } else {
                caps.alpha_modes
                    .first()
                    .copied()
                    .unwrap_or(wgpu::CompositeAlphaMode::Auto)
            };

            let max_dim = device.limits().max_texture_dimension_2d.max(1);
            let phys_w = ((logical_w as CGFloat * backing_scale).round() as u32).clamp(1, max_dim);
            let phys_h = ((logical_h as CGFloat * backing_scale).round() as u32).clamp(1, max_dim);
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: wgpu::TextureFormat::Rgba16Float,
                color_space,
                width: phys_w,
                height: phys_h,
                present_mode,
                desired_maximum_frame_latency: 2,
                alpha_mode,
                view_formats: Vec::new(),
            };
            surface.configure(device, &config);

            // Re-assert EDR flags after wgpu configure so `CAMetalLayer` stays in 16-bit EDR.
            Self::assert_layer_edr_config(&layer);

            Ok(Self {
                surface: Some(surface),
                config,
                window: Some(window),
                layer: Some(layer),
                backing_scale,
            })
        }

        /// Re-asserts EDR flags, `Rgba16Float` pixel format, and extended linear color space
        /// on the backing `CAMetalLayer`. Must be called on the main thread after every
        /// `surface.configure(...)` call (initial open, resize, or Outdated/Lost recovery).
        #[allow(unsafe_code)]
        fn assert_layer_edr_config(layer: &AnyObject) {
            if MainThreadMarker::new().is_none() {
                tracing::warn!(
                    "MacEdrWindow::assert_layer_edr_config called off the main thread; skipping"
                );
                return;
            }
            // SAFETY: `layer` is a valid retained `CAMetalLayer` mutated on the main thread.
            unsafe {
                let edr_sel = sel!(setWantsExtendedDynamicRangeContent:);
                let responds_edr: Bool = msg_send![layer, respondsToSelector: edr_sel];
                if responds_edr.as_bool() {
                    let _: () = msg_send![layer, setWantsExtendedDynamicRangeContent: Bool::YES];
                }
                let _: () = msg_send![layer, setPixelFormat: MTL_PIXEL_FORMAT_RGBA16_FLOAT];
                let cs = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
                if !cs.is_null() {
                    let _: () = msg_send![layer, setColorspace: cs];
                    CGColorSpaceRelease(cs);
                }
            }
        }

        #[allow(unsafe_code)]
        pub(super) fn is_visible(&self) -> bool {
            if MainThreadMarker::new().is_none() {
                tracing::warn!("MacEdrWindow::is_visible called off the main thread");
                return false;
            }
            let Some(window) = self.window.as_ref() else {
                return false;
            };
            let window_ref: &AnyObject = window;
            // SAFETY: `window_ref` is a valid retained `NSWindow` queried on the main thread.
            let visible: Bool = unsafe { msg_send![window_ref, isVisible] };
            visible.as_bool()
        }

        #[allow(unsafe_code)]
        pub(super) fn close(&mut self) {
            // Drop the `wgpu::Surface` first while the `CAMetalLayer` and `NSWindow` are still alive.
            self.surface = None;

            if MainThreadMarker::new().is_none() {
                tracing::warn!(
                    "MacEdrWindow::close called off the main thread; skipping AppKit window close"
                );
                return;
            }

            if let Some(window) = self.window.take() {
                // SAFETY: `window` is a valid retained `NSWindow` with `releasedWhenClosed = NO`
                // closed on the main thread.
                unsafe {
                    let nil_sender: *const AnyObject = std::ptr::null();
                    let _: () = msg_send![&*window, orderOut: nil_sender];
                    let _: () = msg_send![&*window, close];
                }
                drop(window);
            }

            self.layer = None;
        }

        #[allow(unsafe_code, clippy::too_many_arguments)]
        pub(super) fn render_frame(
            &mut self,
            pipeline: &mut RawrGpuPipeline,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            zoom: f32,
            pan_offset: [f32; 2],
            compare_mode: CompareMode,
            split_x: f32,
            edr_headroom: f32,
        ) -> Result<(), String> {
            if MainThreadMarker::new().is_none() {
                tracing::warn!("MacEdrWindow::render_frame called off the main thread");
                return Ok(());
            }
            if !self.is_visible() {
                return Ok(());
            }

            let (Some(window), Some(layer), Some(surface)) = (
                self.window.as_ref(),
                self.layer.as_ref(),
                self.surface.as_ref(),
            ) else {
                return Ok(());
            };

            let window_ref: &AnyObject = window;
            let layer_ref: &AnyObject = layer;
            let max_dim = device.limits().max_texture_dimension_2d.max(1);

            // SAFETY: Reads current `contentView.bounds` and `backingScaleFactor` from the visible
            // `NSWindow` on the main thread.
            let (phys_w, phys_h, scale) = unsafe {
                let scale: CGFloat = msg_send![window_ref, backingScaleFactor];
                let scale = if scale.is_finite() && scale > 0.0 {
                    scale
                } else {
                    1.0
                };
                let content_view: Option<Retained<AnyObject>> = msg_send![window_ref, contentView];
                let Some(content_view) = content_view else {
                    return Ok(());
                };
                let bounds: MacRect = msg_send![&*content_view, bounds];
                if !bounds.size.width.is_finite()
                    || !bounds.size.height.is_finite()
                    || bounds.size.width <= 0.0
                    || bounds.size.height <= 0.0
                {
                    return Ok(());
                }
                let pw = (bounds.size.width * scale).round();
                let ph = (bounds.size.height * scale).round();
                if pw < 1.0 || ph < 1.0 {
                    return Ok(());
                }
                (
                    (pw as u32).clamp(1, max_dim),
                    (ph as u32).clamp(1, max_dim),
                    scale,
                )
            };

            if (scale - self.backing_scale).abs() > 1e-3 {
                self.backing_scale = scale;
                // SAFETY: `layer_ref` is a valid retained `CAMetalLayer` on the main thread.
                unsafe {
                    let _: () = msg_send![layer_ref, setContentsScale: scale];
                }
            }

            if phys_w != self.config.width || phys_h != self.config.height {
                self.config.width = phys_w;
                self.config.height = phys_h;
                surface.configure(device, &self.config);
                Self::assert_layer_edr_config(layer_ref);
            }

            let output = match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame)
                | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    surface.configure(device, &self.config);
                    Self::assert_layer_edr_config(layer_ref);
                    match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                        wgpu::CurrentSurfaceTexture::Timeout
                        | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
                        wgpu::CurrentSurfaceTexture::Outdated
                        | wgpu::CurrentSurfaceTexture::Lost
                        | wgpu::CurrentSurfaceTexture::Validation => {
                            return Err(
                                "macOS EDR surface remained unavailable after reconfiguration."
                                    .to_owned(),
                            );
                        }
                    }
                }
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    return Ok(());
                }
                wgpu::CurrentSurfaceTexture::Validation => {
                    return Err("macOS EDR surface reported a validation error.".to_owned());
                }
            };

            let view = output
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            pipeline.render_to_hdr_surface(
                device,
                queue,
                &view,
                [self.config.width as f32, self.config.height as f32],
                zoom,
                pan_offset,
                compare_mode,
                split_x,
                edr_headroom,
            );
            queue.present(output);
            Ok(())
        }
    }

    impl Drop for MacEdrWindow {
        fn drop(&mut self) {
            if MainThreadMarker::new().is_none() {
                tracing::warn!(
                    "MacEdrWindow dropped off the main thread; releasing wgpu surface only"
                );
                self.surface = None;
                std::mem::forget(self.window.take());
                std::mem::forget(self.layer.take());
                return;
            }
            self.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_edr_info_default_and_label_formatting() {
        let info = DisplayEdrInfo::default();
        assert!(!info.supports_edr);
        assert!((info.current_headroom - 1.0).abs() < f32::EPSILON);
        assert!((info.potential_headroom - 1.0).abs() < f32::EPSILON);
        assert_eq!(info.display_label, "SDR 1.0x");
        assert!(info.display_label.is_ascii());

        let xdr_4x = format_display_edr_label(true, 4.0);
        assert_eq!(xdr_4x, "XDR 4.0x (+2.0 EV)");
        assert!(xdr_4x.is_ascii());

        let sdr = format_display_edr_label(false, 1.0);
        assert_eq!(sdr, "SDR 1.0x");
    }
}
