use super::Preset;
use super::crs::{
    CrsParamSource, map_crs_develop_params, normalize_curve_points, parse_curve_pair_str,
};
use super::io::slugify_ascii;
use crate::catalog_types::CopySyncMask;
use std::fs;
use std::path::Path;

#[derive(Debug)]
enum LuaValue {
    Number(f32),
    Bool(bool),
    String(String),
    Table(LuaTable),
    Nil,
}

#[derive(Debug, Default)]
struct LuaTable {
    named: Vec<(String, LuaValue)>,
    positional: Vec<LuaValue>,
}

impl LuaTable {
    fn get(&self, key: &str) -> Option<&LuaValue> {
        // Return the latest assignment for duplicate keys (Lua semantics).
        self.named
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            LuaValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_table(&self, key: &str) -> Option<&LuaTable> {
        match self.get(key)? {
            LuaValue::Table(t) => Some(t),
            _ => None,
        }
    }
}

struct LuaParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> LuaParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek_byte(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_whitespace() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.rest().starts_with("--") {
                self.pos += 2;
                if self.rest().starts_with("[[") {
                    self.pos += 2;
                    if let Some(end) = self.rest().find("]]") {
                        self.pos += end + 2;
                    } else {
                        self.pos = self.src.len();
                    }
                } else if let Some(nl) = self.rest().find('\n') {
                    self.pos += nl + 1;
                } else {
                    self.pos = self.src.len();
                }
            } else {
                break;
            }
        }
    }

    fn parse_root(&mut self) -> Result<(Option<String>, LuaTable), String> {
        self.skip_ws_and_comments();
        if self.rest().is_empty() {
            return Err("Lua preset template is empty".to_owned());
        }

        let mut root_ident: Option<String> = None;

        if self.peek_byte() != Some(b'{') {
            let ident = self.parse_ident()?;
            self.skip_ws_and_comments();
            if ident == "local" {
                let name = self.parse_ident()?;
                self.skip_ws_and_comments();
                self.expect_byte(b'=')?;
                root_ident = Some(name);
            } else if ident == "return" {
                // `return { ... }`
            } else {
                self.expect_byte(b'=')?;
                root_ident = Some(ident);
            }
        }

        self.skip_ws_and_comments();
        let table = self.parse_table(0)?;
        self.skip_ws_and_comments();
        if self.peek_byte() == Some(b';') {
            self.pos += 1;
            self.skip_ws_and_comments();
        }
        if !self.rest().is_empty() {
            return Err("Unexpected trailing content in Lua preset template".to_owned());
        }

        Ok((root_ident, table))
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws_and_comments();
        match self.peek_byte() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(format!(
                "Expected '{}' at byte {} in Lua preset template",
                expected as char, self.pos
            )),
        }
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        self.skip_ws_and_comments();
        let start = self.pos;
        let bytes = self.src.as_bytes();
        let Some(&first) = bytes.get(self.pos) else {
            return Err("Unexpected end of Lua preset template".to_owned());
        };
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(format!(
                "Expected identifier at byte {} in Lua preset template",
                self.pos
            ));
        }
        self.pos += 1;
        while let Some(&b) = bytes.get(self.pos) {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_table(&mut self, depth: usize) -> Result<LuaTable, String> {
        if depth > 32 {
            return Err("Lua preset template table nesting exceeds maximum depth".to_owned());
        }
        self.expect_byte(b'{')?;
        let mut table = LuaTable::default();

        loop {
            self.skip_ws_and_comments();
            if self.peek_byte() == Some(b'}') {
                self.pos += 1;
                break;
            }
            if self.rest().is_empty() {
                return Err("Unterminated Lua table in Lua preset template".to_owned());
            }

            // Bracketed key `[expr] = value`
            if self.peek_byte() == Some(b'[') {
                self.pos += 1;
                self.skip_ws_and_comments();
                let key_val = self.parse_value(depth + 1)?;
                self.expect_byte(b']')?;
                self.expect_byte(b'=')?;
                let val = self.parse_value(depth + 1)?;
                match key_val {
                    LuaValue::String(k) => table.named.push((k, val)),
                    LuaValue::Number(_) => table.positional.push(val),
                    _ => {}
                }
            } else if let Some(b) = self.peek_byte()
                && (b.is_ascii_alphabetic() || b == b'_')
            {
                let saved = self.pos;
                let ident = self.parse_ident()?;
                self.skip_ws_and_comments();
                if self.peek_byte() == Some(b'=') {
                    self.pos += 1;
                    let val = self.parse_value(depth + 1)?;
                    table.named.push((ident, val));
                } else {
                    self.pos = saved;
                    let val = self.parse_value(depth + 1)?;
                    table.positional.push(val);
                }
            } else {
                let val = self.parse_value(depth + 1)?;
                table.positional.push(val);
            }

            self.skip_ws_and_comments();
            match self.peek_byte() {
                Some(b',') | Some(b';') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or '}}' at byte {} in Lua preset template",
                        self.pos
                    ));
                }
            }
        }

        Ok(table)
    }

    fn parse_value(&mut self, depth: usize) -> Result<LuaValue, String> {
        self.skip_ws_and_comments();
        let Some(b) = self.peek_byte() else {
            return Err("Unexpected end of Lua preset template while parsing value".to_owned());
        };

        match b {
            b'{' => self.parse_table(depth).map(LuaValue::Table),
            b'"' | b'\'' => self.parse_string().map(LuaValue::String),
            b'[' if self.rest().starts_with("[[") => self.parse_long_string().map(LuaValue::String),
            b'+' | b'-' | b'.' | b'0'..=b'9' => self.parse_number().map(LuaValue::Number),
            _ if b.is_ascii_alphabetic() || b == b'_' => {
                let ident = self.parse_ident()?;
                match ident.as_str() {
                    "true" => Ok(LuaValue::Bool(true)),
                    "false" => Ok(LuaValue::Bool(false)),
                    "nil" => Ok(LuaValue::Nil),
                    _ => Ok(LuaValue::String(ident)),
                }
            }
            _ => Err(format!(
                "Unexpected token '{}' at byte {} in Lua preset template",
                b as char, self.pos
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let quote = self.peek_byte().ok_or("Unexpected EOF in string")?;
        self.pos += 1;
        let mut out = String::new();
        let mut chars = self.src[self.pos..].char_indices();

        while let Some((rel, ch)) = chars.next() {
            if ch as u32 == quote as u32 {
                self.pos += rel + ch.len_utf8();
                return Ok(out);
            }
            if ch == '\\' {
                let Some((_, esc)) = chars.next() else {
                    return Err("Unterminated escape sequence in Lua preset template".to_owned());
                };
                match esc {
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            } else {
                out.push(ch);
            }
        }

        Err("Unterminated string literal in Lua preset template".to_owned())
    }

    fn parse_long_string(&mut self) -> Result<String, String> {
        self.pos += 2; // skip "[["
        let Some(end) = self.rest().find("]]") else {
            return Err("Unterminated long string literal in Lua preset template".to_owned());
        };
        let content = self.rest()[..end].to_owned();
        self.pos += end + 2;
        Ok(content)
    }

    fn parse_number(&mut self) -> Result<f32, String> {
        let start = self.pos;
        let bytes = self.src.as_bytes();
        if matches!(bytes.get(self.pos), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let mut has_digit = false;
        while let Some(&b) = bytes.get(self.pos) {
            if b.is_ascii_digit() {
                has_digit = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while let Some(&b) = bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    has_digit = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if !has_digit {
            return Err(format!(
                "Invalid number at byte {start} in Lua preset template"
            ));
        }
        if matches!(bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(&b) = bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let slice = &self.src[start..self.pos];
        let val = slice
            .parse::<f32>()
            .map_err(|_| format!("Invalid number '{slice}' in Lua preset template"))?;
        if !val.is_finite() {
            return Err(format!(
                "Non-finite number '{slice}' in Lua preset template"
            ));
        }
        Ok(val)
    }
}

struct LuaTableParamSource<'a>(&'a LuaTable);

impl CrsParamSource for LuaTableParamSource<'_> {
    fn get_f32(&self, key: &str) -> Option<f32> {
        match self.0.get(key)? {
            LuaValue::Number(v) if v.is_finite() => Some(*v),
            LuaValue::String(s) => s.trim().parse::<f32>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        match self.0.get(key)? {
            LuaValue::Bool(b) => Some(*b),
            LuaValue::Number(v) if v.is_finite() => Some(*v != 0.0),
            LuaValue::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => Some(true),
                "false" | "0" | "no" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    fn get_str(&self, key: &str) -> Option<String> {
        self.0.get_str(key).map(str::to_owned)
    }

    fn get_curve(&self, key: &str) -> Option<Vec<[f32; 2]>> {
        let tbl = self.0.get_table(key)?;
        let mut flat_nums: Vec<f32> = Vec::new();
        let mut string_pts: Vec<[f32; 2]> = Vec::new();

        for val in &tbl.positional {
            match val {
                LuaValue::Number(v) if v.is_finite() => flat_nums.push(*v),
                LuaValue::String(s) => {
                    if let Some(pair) = parse_curve_pair_str(s.trim()) {
                        string_pts.push(pair);
                    }
                }
                _ => {}
            }
        }

        let raw_pts = if flat_nums.len() >= 4 {
            flat_nums.as_chunks::<2>().0.to_vec()
        } else {
            string_pts
        };

        normalize_curve_points(raw_pts)
    }
}

/// Parses a legacy `.lrtemplate` (Lua table) Develop preset into a [`Preset`].
pub fn parse_lrtemplate_preset(
    source: &str,
    fallback_name: &str,
    fallback_category: Option<&str>,
) -> Result<Preset, String> {
    let trimmed = source.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Err("Lua preset template is empty".to_owned());
    }

    let mut parser = LuaParser::new(trimmed);
    let (root_ident, root_table) = parser.parse_root()?;

    if let Some(ty) = root_table.get_str("type")
        && !ty.eq_ignore_ascii_case("develop")
    {
        return Err(format!(
            "Lua preset template type '{ty}' is not a Develop preset"
        ));
    }

    let settings_from_value = root_table
        .get_table("value")
        .and_then(|v| v.get_table("settings"));
    let settings_direct = root_table.get_table("settings");
    let has_settings_table = settings_from_value.is_some()
        || settings_direct.is_some()
        || root_ident.as_deref() == Some("settings");

    let settings_table = settings_from_value
        .or(settings_direct)
        .unwrap_or(&root_table);

    let has_template_metadata = has_settings_table
        || root_table.get_str("internalName").is_some()
        || root_table
            .get_str("type")
            .is_some_and(|t| t.eq_ignore_ascii_case("develop"));

    let (recipe, mask) = map_crs_develop_params(&LuaTableParamSource(settings_table));
    let has_any_develop_param = mask != CopySyncMask::all_disabled();

    if !has_template_metadata && !(root_ident.as_deref() == Some("s") && has_any_develop_param) {
        return Err("Input does not look like a .lrtemplate Develop preset".to_owned());
    }

    let name = root_table
        .get_str("title")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            root_table
                .get_str("internalName")
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            let fb = fallback_name.trim();
            if fb.is_empty() {
                None
            } else {
                Some(fb.to_owned())
            }
        })
        .unwrap_or_else(|| "Imported Preset".to_owned());

    let category = fallback_category
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Imported Template".to_owned());

    let id = format!("tpl_{}", slugify_ascii(&name));

    Ok(Preset {
        id,
        name,
        category,
        built_in: false,
        recipe,
        mask,
    })
}

/// Reads and parses a legacy `.lrtemplate` preset file from disk.
pub fn import_lrtemplate_preset(path: &Path) -> Result<Preset, String> {
    let source = fs::read_to_string(path).map_err(|e| {
        format!(
            "Failed to read Lua preset template '{}': {e}",
            path.display()
        )
    })?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Preset");
    parse_lrtemplate_preset(&source, fallback_name, None)
}
