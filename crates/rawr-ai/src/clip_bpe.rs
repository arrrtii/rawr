//! Minimal, pure-Rust OpenAI CLIP byte-level BPE tokenizer (`vocab.json` + `merges.txt`).
//!
//! Produces exact 77-token `[BOS, ...tokens, EOS, PAD...]` sequences for Stable Diffusion 1.5 /
//! Realistic Vision V5.1 CLIP text encoders without external C++ tokenizer dependencies.

use crate::models::AiError;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const CLIP_MAX_TOKENS: usize = 77;
pub const CLIP_BOS_TOKEN: i64 = 49406;
pub const CLIP_EOS_TOKEN: i64 = 49407;

/// OpenAI CLIP byte-level BPE tokenizer loaded from Hugging Face `vocab.json` + `merges.txt`.
#[derive(Debug, Clone)]
pub struct ClipBpeTokenizer {
    encoder: HashMap<String, i64>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    bos_id: i64,
    eos_id: i64,
    pad_id: i64,
}

impl ClipBpeTokenizer {
    /// Loads a CLIP tokenizer from `vocab.json` and `merges.txt` on disk.
    pub fn from_files(vocab_path: &Path, merges_path: &Path) -> Result<Self, AiError> {
        let vocab_str = fs::read_to_string(vocab_path)?;
        let merges_str = fs::read_to_string(merges_path)?;
        Self::from_str(&vocab_str, &merges_str)
    }

    /// Parses a CLIP tokenizer directly from `vocab.json` and `merges.txt` strings.
    pub fn from_str(vocab_json: &str, merges_txt: &str) -> Result<Self, AiError> {
        let encoder: HashMap<String, i64> = serde_json::from_str(vocab_json)
            .map_err(|e| AiError::InvalidModel(format!("Invalid CLIP vocab.json: {e}")))?;

        let mut bpe_ranks = HashMap::new();
        for (idx, line) in merges_txt.lines().skip(1).enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((a, b)) = trimmed.split_once(' ') {
                bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
            }
        }

        let bos_id = encoder
            .get("<|startoftext|>")
            .copied()
            .unwrap_or(CLIP_BOS_TOKEN);
        let eos_id = encoder
            .get("<|endoftext|>")
            .copied()
            .unwrap_or(CLIP_EOS_TOKEN);

        Ok(Self {
            encoder,
            bpe_ranks,
            byte_encoder: build_bytes_to_unicode(),
            bos_id,
            eos_id,
            pad_id: eos_id,
        })
    }

    /// Encodes `text` into a fixed-length `[CLIP_MAX_TOKENS]` (77) CLIP token ID sequence.
    pub fn encode_padded(&self, text: &str) -> Vec<i64> {
        let cleaned = whitespace_clean(text).to_lowercase();
        let mut ids = Vec::with_capacity(CLIP_MAX_TOKENS);
        ids.push(self.bos_id);

        for token in split_clip_tokens(&cleaned) {
            let encoded_bytes: String = token
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            for piece in self.bpe(&encoded_bytes) {
                if ids.len() >= CLIP_MAX_TOKENS - 1 {
                    break;
                }
                if let Some(&id) = self.encoder.get(&piece) {
                    ids.push(id);
                }
            }
            if ids.len() >= CLIP_MAX_TOKENS - 1 {
                break;
            }
        }

        ids.push(self.eos_id);
        while ids.len() < CLIP_MAX_TOKENS {
            ids.push(self.pad_id);
        }
        ids.truncate(CLIP_MAX_TOKENS);
        ids
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = chars[..chars.len() - 1]
            .iter()
            .map(|c| c.to_string())
            .collect();
        word.push(format!("{}</w>", chars[chars.len() - 1]));

        loop {
            if word.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for pair in word.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some(key);
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };

            let mut next_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    next_word.push(merged);
                    i += 2;
                } else {
                    next_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = next_word;
        }

        word
    }
}

/// Standard GPT-2 / OpenAI CLIP byte-to-unicode reversible mapping table.
fn build_bytes_to_unicode() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let ch = if is_direct[b as usize] {
            char::from_u32(u32::from(b)).unwrap_or('\0')
        } else {
            let mapped = 256 + n;
            n += 1;
            char::from_u32(mapped).unwrap_or('\0')
        };
        table[b as usize] = ch;
    }
    table
}

fn whitespace_clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Equivalent to CLIP's regex:
/// `<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`
fn split_clip_tokens(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let rest = &s[i..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if rest.starts_with("<|startoftext|>") {
            out.push(&rest[..15]);
            i += 15;
            continue;
        }
        if rest.starts_with("<|endoftext|>") {
            out.push(&rest[..13]);
            i += 13;
            continue;
        }

        // English contractions
        let contraction = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"]
            .into_iter()
            .find(|&c| rest.starts_with(c));
        if let Some(c) = contraction {
            out.push(&rest[..c.len()]);
            i += c.len();
            continue;
        }

        if ch.is_alphabetic() {
            let mut end = ch.len_utf8();
            for next_ch in rest[end..].chars() {
                if next_ch.is_alphabetic() {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
            continue;
        }

        if ch.is_numeric() {
            out.push(&rest[..ch.len_utf8()]);
            i += ch.len_utf8();
            continue;
        }

        let mut end = ch.len_utf8();
        for next_ch in rest[end..].chars() {
            if !next_ch.is_whitespace() && !next_ch.is_alphabetic() && !next_ch.is_numeric() {
                end += next_ch.len_utf8();
            } else {
                break;
            }
        }
        out.push(&rest[..end]);
        i += end;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_bpe_encodes_and_pads_to_77_tokens() {
        let vocab = r#"{
            "a</w>": 320,
            "red</w>": 736,
            "fox</w>": 4380,
            "r": 81,
            "e": 68,
            "d</w>": 323,
            "re": 500,
            "f": 69,
            "o": 78,
            "x</w>": 343,
            "fo": 600,
            "<|startoftext|>": 49406,
            "<|endoftext|>": 49407
        }"#;
        let merges = "#version: 0.2\nr e\nre d</w>\nf o\nfo x</w>\n";
        let tok = ClipBpeTokenizer::from_str(vocab, merges).unwrap();
        let ids = tok.encode_padded("A   RED fox");
        assert_eq!(ids.len(), CLIP_MAX_TOKENS);
        assert_eq!(ids[0], 49406);
        assert_eq!(ids[1], 320);
        assert_eq!(ids[2], 736);
        assert_eq!(ids[3], 4380);
        assert_eq!(ids[4], 49407);
        assert!(ids[5..].iter().all(|&id| id == 49407));
    }

    #[test]
    fn split_clip_tokens_handles_contractions_and_digits() {
        assert_eq!(
            split_clip_tokens("it's 2026!"),
            vec!["it", "'s", "2", "0", "2", "6", "!"]
        );
    }
}
