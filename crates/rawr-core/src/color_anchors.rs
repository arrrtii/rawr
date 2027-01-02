//! Photo-local color references. An anchor is a measurement in this photo,
//! so applying a preset or syncing color adjustments leaves it in place.
use serde::{Deserialize, Deserializer, Serialize};

pub const MAX_COLOR_ANCHORS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorAnchor {
    /// Before crop / straighten / upright, after lens correction.
    pub source_uv: [f32; 2],
    /// Saved average of the displayed sRGB sample, including HDR headroom.
    pub target_rgb: [f32; 3],
    pub enabled: bool,
    /// Correction amount, 0 to 100.
    pub strength: f32,
    /// Similarity range in the ungraded photo, 0 to 100.
    pub range: f32,
    /// How much of the luminance difference to restore, 0 to 100.
    pub tone: f32,
    /// Feathered radius as a percentage of image height. Zero is global.
    pub radius: f32,
}

impl ColorAnchor {
    pub fn new(source_uv: [f32; 2], target_rgb: [f32; 3]) -> Self {
        Self {
            source_uv,
            target_rgb,
            enabled: true,
            strength: 100.,
            range: 40.,
            tone: 100.,
            radius: 0.,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.source_uv.iter().all(|v| v.is_finite())
            && self.target_rgb.iter().all(|v| (0.0..=16.0).contains(v))
            && [self.strength, self.range, self.tone, self.radius]
                .iter()
                .all(|v| (0.0..=100.0).contains(v))
    }
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<ColorAnchor>, D::Error> {
    struct Anchors;
    impl<'de> serde::de::Visitor<'de> for Anchors {
        type Value = Vec<ColorAnchor>;

        fn expecting(&self, out: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(out, "up to {MAX_COLOR_ANCHORS} valid color anchors")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut values = Vec::new();
            while let Some(anchor) = seq.next_element::<ColorAnchor>()? {
                if values.len() >= MAX_COLOR_ANCHORS || !anchor.is_valid() {
                    return Err(serde::de::Error::custom("invalid color anchor or count"));
                }
                values.push(anchor);
            }
            Ok(values)
        }
    }
    de.deserialize_seq(Anchors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CopySyncMask, EditRecipe, describe_recipe_change};

    #[test]
    fn color_anchors_are_photo_specific_and_backward_compatible() {
        let legacy: EditRecipe = serde_json::from_str("{}").unwrap();
        assert!(legacy.color_anchors.is_empty());
        assert!(
            !serde_json::to_string(&legacy)
                .unwrap()
                .contains("color_anchors")
        );
        let mut recipe = legacy.clone();
        let anchor = ColorAnchor::new([0.3, 0.6], [0.7, 0.6, 0.2]);
        recipe.color_anchors.push(anchor);
        assert!(describe_recipe_change(&legacy, &recipe).contains("Color Anchors"));
        let json = serde_json::to_string(&recipe).unwrap();
        assert_eq!(serde_json::from_str::<EditRecipe>(&json).unwrap(), recipe);
        recipe.apply_selective(&legacy, &CopySyncMask::default());
        assert_eq!(recipe.color_anchors, [anchor]);
        recipe.reset_adjustments();
        assert_eq!(recipe, legacy);
        for invalid in [
            vec![anchor; MAX_COLOR_ANCHORS + 1],
            vec![ColorAnchor {
                tone: -1.,
                ..anchor
            }],
        ] {
            let data = serde_json::json!({"color_anchors": invalid});
            assert!(serde_json::from_value::<EditRecipe>(data).is_err());
        }
    }
}
