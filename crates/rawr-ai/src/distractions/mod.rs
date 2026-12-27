//! One-click AI distraction removal:
//! - **Window / Glass Reflection Removal** operating natively in scene-linear Rec.2020
//!   with multi-scale veiling-glare estimation, edge-aware Fast Guided Filter smoothing,
//!   and smooth soft-floor shadow protection (preserving HDR highlights and metadata).
//! - **Background People Removal** combining YuNet + SFace ONNX (or built-in heuristic)
//!   face detection with semantic foreground subject segmentation to isolate peripheral /
//!   distant bystanders, build feathered head-and-torso masks that never paint over the
//!   main foreground subject, and seamlessly inpaint them away.

mod background_people;
mod reflections;

pub use background_people::{
    BackgroundPeopleMask, detect_background_people_mask, remove_background_people,
};
pub use reflections::remove_window_reflections;
