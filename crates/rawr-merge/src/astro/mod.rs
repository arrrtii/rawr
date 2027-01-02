//! Scene-linear astronomy tools. Keep full-size sequences out of memory.
pub mod aperture;
pub mod calibration;
pub mod catalog;
pub mod distortion;
pub mod drizzle;
pub mod edit;
pub mod layers;
pub mod mosaic;
pub mod normalize;
pub mod restore;
pub mod sky;
pub mod stack;
pub mod stars;
#[cfg(test)]
mod timings;
pub mod trails;
