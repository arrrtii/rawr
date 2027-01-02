//! A single immutable depth field is shared by every light, undo step and
//! export snapshot. The serialized recipe is self-contained.
use crate::{GeometrySettings, masks::compressed_r8};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const MAX_RELIGHT_LIGHTS: usize = 6;
pub const MAX_RELIGHT_DEPTH_DIM: u32 = 2048;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DepthData")]
pub struct RelightDepth {
    width: u32,
    height: u32,
    #[serde(serialize_with = "compressed_r8::serialize")]
    pixels: Arc<[u8]>,
}

#[derive(Deserialize)]
struct DepthData {
    width: u32,
    height: u32,
    #[serde(with = "compressed_r8")]
    pixels: Vec<u8>,
}

impl TryFrom<DepthData> for RelightDepth {
    type Error = &'static str;

    fn try_from(data: DepthData) -> Result<Self, Self::Error> {
        Self::new(data.width, data.height, data.pixels).ok_or("invalid relighting depth dimensions")
    }
}

impl RelightDepth {
    pub fn new(width: u32, height: u32, pixels: impl AsRef<[u8]>) -> Option<Self> {
        let pixels = pixels.as_ref();
        if width.min(height) == 0
            || width.max(height) > MAX_RELIGHT_DEPTH_DIM
            || width.checked_mul(height)? as usize != pixels.len()
        {
            return None;
        }
        Some(Self {
            width,
            height,
            pixels: pixels.into(),
        })
    }

    pub fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pixels, &other.pixels)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightStyle {
    Window,
    Softbox,
    Rim,
    GoldenHour,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VirtualLight {
    pub enabled: bool,
    pub style: LightStyle,
    pub position: [f32; 2],
    pub intensity: f32,
    pub temperature_k: f32,
    pub softness: f32,
    /// Distance from the near plane in percent of the long image side.
    pub distance: f32,
    /// Clockwise azimuth from the positive image X axis.
    pub direction_deg: f32,
}

impl VirtualLight {
    pub const INTENSITY: std::ops::RangeInclusive<f32> = 0.0..=300.;
    pub const TEMPERATURE: std::ops::RangeInclusive<f32> = 2000.0..=12000.;
    pub const SOFTNESS: std::ops::RangeInclusive<f32> = 0.0..=100.;
    pub const DISTANCE: std::ops::RangeInclusive<f32> = 5.0..=150.;
    pub const DIRECTION: std::ops::RangeInclusive<f32> = -180.0..=180.;

    fn valid(&self) -> bool {
        self.position.iter().all(|p| (0.0..=1.0).contains(p))
            && Self::INTENSITY.contains(&self.intensity)
            && Self::TEMPERATURE.contains(&self.temperature_k)
            && Self::SOFTNESS.contains(&self.softness)
            && Self::DISTANCE.contains(&self.distance)
            && Self::DIRECTION.contains(&self.direction_deg)
    }

    pub fn preset(style: LightStyle) -> Self {
        use LightStyle::*;
        let (position, intensity, temperature_k, softness, distance, direction_deg) = match style {
            Window => ([0.18, 0.30], 110., 6100., 48., 38., 28.),
            Softbox => ([0.38, 0.30], 85., 5450., 90., 52., 60.),
            Rim => ([0.84, 0.32], 165., 7800., 25., 24., 155.),
            GoldenHour => ([0.13, 0.52], 150., 3200., 58., 62., -6.),
        };
        Self {
            enabled: true,
            style,
            position,
            intensity,
            temperature_k,
            softness,
            distance,
            direction_deg,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relighting {
    pub enabled: bool,
    pub depth: RelightDepth,
    pub geometry: GeometrySettings,
    #[serde(deserialize_with = "read_lights")]
    pub lights: Vec<VirtualLight>,
}

fn read_lights<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<VirtualLight>, D::Error> {
    use serde::de::{Error, SeqAccess, Visitor};

    struct Lights;
    impl<'de> Visitor<'de> for Lights {
        type Value = Vec<VirtualLight>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "1 to {MAX_RELIGHT_LIGHTS} virtual lights")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut lights = Vec::with_capacity(MAX_RELIGHT_LIGHTS);
            while let Some(light) = seq.next_element::<VirtualLight>()? {
                if lights.len() == MAX_RELIGHT_LIGHTS {
                    return Err(A::Error::invalid_length(lights.len() + 1, &self));
                }
                if !light.valid() {
                    return Err(A::Error::custom("invalid virtual light parameters"));
                }
                lights.push(light);
            }
            if lights.is_empty() {
                return Err(A::Error::invalid_length(0, &self));
            }
            Ok(lights)
        }
    }
    d.deserialize_seq(Lights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EditRecipe;

    #[test]
    fn relight_sidecars_are_self_contained_and_snapshots_share_depth() {
        let mut recipe = EditRecipe::from_json("{}").unwrap();
        assert!(recipe.relight.is_none());
        let depth = RelightDepth::new(2, 1, vec![25, 143]).unwrap();
        recipe.relight = Some(Box::new(Relighting {
            enabled: true,
            depth: depth.clone(),
            geometry: GeometrySettings::default(),
            lights: vec![VirtualLight::preset(LightStyle::Window)],
        }));
        assert!(recipe.clone().relight.unwrap().depth.shares_storage(&depth));
        let json = recipe.to_json_pretty().unwrap();
        assert!(json.contains("z8:"));
        assert_eq!(EditRecipe::from_json(&json).unwrap(), recipe);
        assert!(EditRecipe::from_json(&json.replace("\"width\": 2", "\"width\": 3")).is_err());
        assert!(EditRecipe::from_json(&json.replace("6100.0", "99999.0")).is_err());
        recipe.relight.as_mut().unwrap().lights.clear();
        assert!(EditRecipe::from_json(&recipe.to_json_pretty().unwrap()).is_err());
        recipe.relight.as_mut().unwrap().lights =
            vec![VirtualLight::preset(LightStyle::Softbox); MAX_RELIGHT_LIGHTS + 1];
        assert!(EditRecipe::from_json(&recipe.to_json_pretty().unwrap()).is_err());
    }
}
