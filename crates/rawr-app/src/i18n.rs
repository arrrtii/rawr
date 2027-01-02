//! Interface language selection and offline, lazy-loaded translations.
//! English UI text is the key and the fallback. Only translate presentation text.

use std::collections::HashMap;
use std::fmt::{Display, Write};
use std::sync::OnceLock;
#[cfg(not(test))]
use std::sync::atomic::{AtomicUsize, Ordering};

type Catalog = HashMap<String, String>;

pub struct Language {
    pub code: &'static str,
    pub name: &'static str,
    json: &'static str,
    messages: OnceLock<Catalog>,
}

impl Language {
    const fn new(code: &'static str, name: &'static str, json: &'static str) -> Self {
        Self {
            code,
            name,
            json,
            messages: OnceLock::new(),
        }
    }

    fn translate<'a>(&'a self, key: &'a str) -> &'a str {
        if self.code == "en" {
            return key;
        }
        let messages = self.messages.get_or_init(|| {
            serde_json::from_str(self.json).unwrap_or_else(|error| {
                tracing::error!("Invalid {} translations: {error}", self.code);
                Catalog::new()
            })
        });
        messages.get(key).map_or(key, String::as_str)
    }
}

macro_rules! language {
    ($code:literal, $name:literal) => {
        Language::new(
            $code,
            $name,
            include_str!(concat!("../locales/", $code, ".json")),
        )
    };
}

pub(crate) static LANGUAGES: [Language; 50] = [
    Language::new("en", "English", "{}"),
    language!("az", "Azərbaycanca"),
    language!("bs", "Bosanski"),
    language!("ca", "Català"),
    language!("cnr", "Crnogorski"),
    language!("cs", "Čeština"),
    language!("cy", "Cymraeg"),
    language!("da", "Dansk"),
    language!("de", "Deutsch"),
    language!("et", "Eesti"),
    language!("es", "Español"),
    language!("eu", "Euskara"),
    language!("fr", "Français"),
    language!("ga", "Gaeilge"),
    language!("gl", "Galego"),
    language!("hr", "Hrvatski"),
    language!("is", "Íslenska"),
    language!("it", "Italiano"),
    language!("lv", "Latviešu"),
    language!("lb", "Lëtzebuergesch"),
    language!("lt", "Lietuvių"),
    language!("hu", "Magyar"),
    language!("mt", "Malti"),
    language!("nl", "Nederlands"),
    language!("nb", "Norsk bokmål"),
    language!("pl", "Polski"),
    language!("pt", "Português (Portugal)"),
    language!("pt-BR", "Português (Brasil)"),
    language!("ro", "Română"),
    language!("rm", "Rumantsch"),
    language!("sq", "Shqip"),
    language!("sk", "Slovenčina"),
    language!("sl", "Slovenščina"),
    language!("fi", "Suomi"),
    language!("sv", "Svenska"),
    language!("tr", "Türkçe"),
    language!("el", "Ελληνικά"),
    language!("be", "Беларуская"),
    language!("bg", "Български"),
    language!("kk", "Қазақша"),
    language!("mk", "Македонски"),
    language!("ru", "Русский"),
    language!("sr", "Српски"),
    language!("uk", "Українська"),
    language!("hy", "Հայերեն"),
    language!("ka", "ქართული"),
    language!("ja", "日本語"),
    language!("zh-Hans", "简体中文"),
    language!("zh-Hant", "繁體中文"),
    language!("ko", "한국어"),
];

// RAWr runs one application with multiple viewports. Background tasks that
// produce status messages must also see changes made on the UI thread.
#[cfg(not(test))]
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

// Tests render in parallel, each with a separate application and language.
#[cfg(test)]
thread_local! {
    static ACTIVE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn lookup(tag: &str) -> Option<usize> {
    let normalized = tag
        .trim()
        .split(['.', '@'])
        .next()?
        .replace('_', "-")
        .to_ascii_lowercase();
    let mut parts = normalized.split('-');
    let language = parts.next()?;
    let code = match language {
        "no" | "nn" => "nb",
        "zh" => {
            let parts: Vec<_> = parts.collect();
            if parts.contains(&"hant")
                || (!parts.contains(&"hans")
                    && parts.iter().any(|s| matches!(*s, "tw" | "hk" | "mo")))
            {
                "zh-Hant"
            } else {
                "zh-Hans"
            }
        }
        "pt" if parts.any(|part| part == "br") => "pt-BR",
        _ => language,
    };
    LANGUAGES.iter().position(|l| l.code == code)
}

fn resolve(preference: Option<&str>, system: impl IntoIterator<Item = impl AsRef<str>>) -> usize {
    match preference {
        Some(tag) => lookup(tag),
        None => system.into_iter().find_map(|tag| lookup(tag.as_ref())),
    }
    .unwrap_or(0)
}

pub fn select(preference: Option<&str>) {
    let index = resolve(preference, sys_locale::get_locales());
    #[cfg(not(test))]
    ACTIVE.store(index, Ordering::Relaxed);
    #[cfg(test)]
    ACTIVE.set(index);
}

pub fn current() -> &'static Language {
    #[cfg(not(test))]
    let index = ACTIVE.load(Ordering::Relaxed);
    #[cfg(test)]
    let index = ACTIVE.get();
    &LANGUAGES[index]
}

pub fn tr(key: &str) -> &str {
    current().translate(key)
}

/// Renders the scrollable list of language choices (`System default` + all locales).
/// Endonyms stay readable even if the user has accidentally selected an unfamiliar language.
pub fn language_menu_items(ui: &mut egui::Ui, preference: &mut Option<String>) -> bool {
    let mut changed = false;
    if ui
        .selectable_label(preference.is_none(), tr("System default"))
        .clicked()
    {
        changed = preference.take().is_some();
    }
    ui.separator();
    for language in &LANGUAGES {
        let selected = preference.as_deref() == Some(language.code);
        if ui.selectable_label(selected, language.name).clicked() && !selected {
            *preference = Some(language.code.to_owned());
            changed = true;
        }
    }
    changed
}

/// Compact language combo box used in Quick Start setup.
pub fn picker(ui: &mut egui::Ui, preference: &mut Option<String>) -> bool {
    let mut changed = false;
    egui::ComboBox::from_id_salt("interface_language")
        .width(48.0)
        .height(320.0)
        .selected_text(egui::RichText::new(current().code.to_uppercase()).size(11.0))
        .show_ui(ui, |ui| {
            ui.set_min_width(170.0);
            ui.label(egui::RichText::new(tr("Language")).strong());
            changed = language_menu_items(ui, preference);
        })
        .response
        .on_hover_text(tr("Choose language"));
    changed
}

const TOP_BAR_BOLD: &str = "TopBarBold";

pub fn top_bar_font(ui: &egui::Ui, size: f32) -> egui::FontId {
    let family = egui::FontFamily::Name(TOP_BAR_BOLD.into());
    if ui.fonts(|fonts| fonts.definitions().families.contains_key(&family)) {
        egui::FontId::new(size, family)
    } else {
        egui::FontId::proportional(size)
    }
}

/// Include small offline subsets for every script used by the catalogs.
/// Prefer the appropriate regional glyph forms for shared CJK code points.
pub fn install_fonts(ctx: &egui::Context, code: &str) {
    let mut fonts = egui::FontDefinitions::default();
    let fallbacks: [(&str, &[u8]); 7] = [
        ("Noto", include_bytes!("../../../assets/fonts/NotoSans.ttf")),
        (
            "hy",
            include_bytes!("../../../assets/fonts/NotoSansArmenian.ttf"),
        ),
        (
            "ka",
            include_bytes!("../../../assets/fonts/NotoSansGeorgian.ttf"),
        ),
        ("ja", include_bytes!("../../../assets/fonts/NotoSansJP.ttf")),
        (
            "zh-Hans",
            include_bytes!("../../../assets/fonts/NotoSansSC.ttf"),
        ),
        (
            "zh-Hant",
            include_bytes!("../../../assets/fonts/NotoSansTC.ttf"),
        ),
        ("ko", include_bytes!("../../../assets/fonts/NotoSansKR.ttf")),
    ];
    // egui's strong text changes the ink, so use real bold faces for the wordmark and primary actions.
    // TopBarBold.ttc has one face per script in the original order above.
    let mut bold = Vec::new();
    let mut faces: Vec<_> = fallbacks.into_iter().enumerate().collect();
    faces.sort_by_key(|(_, (name, _))| *name != code);
    for (index, (name, data)) in faces {
        let mut face =
            egui::FontData::from_static(include_bytes!("../../../assets/fonts/TopBarBold.ttc"));
        face.index = index as u32;
        let key = format!("{TOP_BAR_BOLD}-{name}");
        fonts.font_data.insert(key.clone(), face.into());
        bold.push(key);

        fonts
            .font_data
            .insert(name.into(), egui::FontData::from_static(data).into());
        for family in fonts.families.values_mut() {
            family.push(name.into());
        }
    }
    fonts
        .families
        .insert(egui::FontFamily::Name(TOP_BAR_BOLD.into()), bold);
    ctx.set_fonts(fonts);
}

/// Substitute only numbered slots in the template. A filename or other user
/// value containing braces is never parsed as another placeholder.
pub fn interpolate(mut template: &str, args: &[&dyn Display]) -> String {
    let mut result = String::with_capacity(template.len());
    while let Some((before, rest)) = template.split_once('{') {
        result.push_str(before);
        if let Some((index, after)) = rest.split_once('}')
            && let Ok(i) = index.parse::<usize>()
            && let Some(value) = args.get(i)
        {
            let _ = write!(result, "{value}");
            template = after;
        } else {
            result.push('{');
            template = rest;
        }
    }
    result.push_str(template);
    result
}

/// Keep formatting, precision, and data in Rust. Translators can change word order.
macro_rules! tr_format {
    ($key:literal, $($arg:expr),+ $(,)?) => {
        $crate::i18n::interpolate($crate::i18n::tr($key), &[$(&$arg),+])
    };
}

mod engine;
pub(crate) use engine::engine_label;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn resolves_language_preferences_and_regions() {
        for (requested, expected) in [
            ("pl_PL.UTF-8", "pl"),
            ("uk-UA", "uk"),
            ("ru_RU", "ru"),
            ("ja-JP", "ja"),
            ("pt-BR", "pt-BR"),
            ("pt-PT", "pt"),
            ("zh", "zh-Hans"),
            ("zh_CN", "zh-Hans"),
            ("ZH-tw", "zh-Hant"),
            ("zh-Hans-HK", "zh-Hans"),
            ("zh-Hant-CN", "zh-Hant"),
            ("zh-HK", "zh-Hant"),
            ("no-NO", "nb"),
            ("invalid", "en"),
        ] {
            assert_eq!(LANGUAGES[resolve(Some(requested), ["es"])].code, expected);
        }
        assert_eq!(LANGUAGES[resolve(None, ["C", "fr_CA", "en"])].code, "fr");
        assert_eq!(LANGUAGES[resolve(None, ["C", "POSIX"])].code, "en");
    }

    #[test]
    fn handles_reordered_parameters_and_literal_tokens() {
        assert_eq!(
            interpolate("{1} - {0} ({seq:04})", &[&"photo{1}.jpg", &9]),
            "9 - photo{1}.jpg ({seq:04})"
        );
        assert_eq!(tr_format!("{0} of {1}", 3, 10), "3 of 10");
        select(Some("ja"));
        assert_eq!(tr("Language"), "言語");
        assert_eq!(tr("Missing translation"), "Missing translation");
        select(Some("en"));
        assert_eq!(tr("Language"), "Language");
    }

    fn placeholders(s: &str) -> Vec<&str> {
        let mut slots: Vec<_> = s
            .split('{')
            .skip(1)
            .map(|pair| pair.split_once('}').expect("unmatched opening brace").0)
            .collect();
        assert_eq!(slots.len(), s.matches('}').count(), "{s}");
        slots.sort_unstable();
        slots
    }

    #[test]
    fn catalog_includes_model_descriptions_and_builtin_presets() {
        use rawr_ai::{DenoiseModelId, ModelManager, ModelTier};

        let source: BTreeSet<String> =
            serde_json::from_str(include_str!("../locales/en.json")).unwrap();
        let check = |key: &str| assert!(source.contains(key), "missing translation key: {key}");
        for tier in ModelTier::ALL {
            for model in ModelManager::catalog_for_tier(tier) {
                check(&model.description);
            }
        }
        for model in ModelManager::denoise_catalog() {
            check(&model.description);
        }
        for id in DenoiseModelId::ALL_OPTIONS {
            check(id.badge());
        }
        for model in ModelManager::face_catalog() {
            check(&model.description);
        }
        for preset in rawr_core::builtin_auto_retouch_presets() {
            check(preset.name);
            check(preset.short_label);
            check(preset.description);
        }
        for effect in rawr_core::builtin_local_effect_presets() {
            check(effect.name);
            check(effect.description);
        }
    }

    #[test]
    fn catalogs_match_the_english_messages_and_fonts() {
        let source: Vec<String> = serde_json::from_str(include_str!("../locales/en.json")).unwrap();
        assert_eq!(
            source.iter().collect::<BTreeSet<_>>().len(),
            source.len(),
            "duplicate English key"
        );
        // Descriptive text can change order. The model, algorithm and format
        // names must remain recognizable in documentation and in saved metadata.
        let technical_names = [
            "ONNX",
            "Lanczos3",
            "GrabCut",
            "YCbCr",
            "OKLab",
            "Bayer",
            "AI/NLM",
            "NLM",
            "YuNet",
            "SFace",
            "Big-LaMa",
            "MobileSAM",
            "SegFormer",
            "BiSeNet",
            "Depth Anything V2 Small",
            "Real-ESRGAN",
            "SCUNet",
            "NAFNet",
            "Swin-Conv UNet",
            "RawNIND",
            "Okeinla",
            "RawForge ShadowWeightedL1",
            "TreeNet RAW",
            "X-Trans",
            "FP16",
            "FP32",
            "TensorRT-RTX",
            "DirectML",
            "NVIDIA",
            "Rec.2020",
            "sRGB",
            "HSL",
        ];
        let required_names: Vec<_> = source
            .iter()
            .map(|key| {
                technical_names
                    .iter()
                    .copied()
                    .filter(|name| key.contains(name))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut codes = BTreeSet::new();
        let mut characters: BTreeSet<_> = source.iter().flat_map(|key| key.chars()).collect();
        for language in &LANGUAGES {
            let code = language.code;
            assert!(codes.insert(code), "duplicate locale {code}");
            assert_eq!(LANGUAGES[lookup(code).unwrap()].code, code);
            characters.extend(language.name.chars());
            if code == "en" {
                continue;
            }
            let messages: Catalog = serde_json::from_str(language.json).unwrap();
            assert_eq!(messages.len(), source.len(), "catalog size for {code}");
            for (key, names) in source.iter().zip(&required_names) {
                let value = messages
                    .get(key)
                    .unwrap_or_else(|| panic!("{code} missing {key}"));
                assert!(
                    !value.trim().is_empty(),
                    "{code} empty translation for {key}"
                );
                assert_eq!(
                    value.matches('\n').count(),
                    key.matches('\n').count(),
                    "{code} {key}"
                );
                assert_eq!(placeholders(value), placeholders(key), "{code} {key}");
                for name in names {
                    assert!(value.contains(name), "{code} lost {name} in {key}");
                }
                characters.extend(value.chars());
            }
        }

        let ctx = egui::Context::default();
        install_fonts(&ctx, "en");
        ctx.run_ui(Default::default(), |ui| {
            ui.fonts_mut(|fonts| {
                for font in [
                    egui::FontId::proportional(12.0),
                    egui::FontId::monospace(12.0),
                ] {
                    let missing: String = characters
                        .iter()
                        .copied()
                        .filter(|&ch| !ch.is_whitespace() && !fonts.has_glyph(&font, ch))
                        .collect();
                    assert!(missing.is_empty(), "Missing glyphs in {font:?}: {missing}");
                }
            });
        })
        .textures_delta
        .clear();
    }
}
