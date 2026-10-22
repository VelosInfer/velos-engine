//! The checkpoint's tokenizer (`tokenizer.json`, Hugging Face's `tokenizers`):
//! text → token ids for a prompt, and ids → text as a sequence streams out.
//!
//! The scheduler sees token ids only (`PromptInput::Pending` →
//! `ProvidePrompt`); encoding happens off its loop, on the engine side.
//! [`Tokenizer`] is `Send + Sync` and every method takes `&self`, so one
//! instance behind an `Arc` serves every thread. Each output sequence carries
//! its own [`IncrementalDecoder`] — plain state, no borrow of the tokenizer.
//!
//! [`Tokenizer::encode`] takes the RENDERED prompt (chat template applied):
//! special-token text in it (`<|im_start|>` …) becomes the special token.
//! That holds for any text passed in, so user content is checked against
//! [`Tokenizer::special_tokens`] before it is rendered (the server's prompt
//! stage).

use std::fmt;
use std::path::Path;

use crate::scheduler::types::TokenId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerError(pub String);

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tokenizer: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

pub type TokenizerResult<T> = std::result::Result<T, TokenizerError>;

fn err(e: impl fmt::Display) -> TokenizerError {
    TokenizerError(e.to_string())
}

/// One model's tokenizer, loaded from its `tokenizer.json`.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> TokenizerResult<Self> {
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| TokenizerError(format!("{}: {e}", path.display())))?;
        Ok(Self { inner })
    }

    /// The ids of a rendered prompt. No special tokens are added around it:
    /// the template already wrote them into the text.
    pub fn encode(&self, text: &str) -> TokenizerResult<Vec<TokenId>> {
        Ok(self.inner.encode_fast(text, false).map_err(err)?.get_ids().to_vec())
    }

    /// The text of `ids` in one go (whole outputs, tests); a streaming
    /// sequence uses an [`IncrementalDecoder`] instead.
    pub fn decode(&self, ids: &[TokenId], skip_special_tokens: bool) -> TokenizerResult<String> {
        self.inner.decode(ids, skip_special_tokens).map_err(err)
    }

    /// The text of every special token (`<|im_start|>` …) — what user content
    /// must not contain, or it would encode as the token itself.
    pub fn special_tokens(&self) -> Vec<String> {
        let mut v: Vec<String> =
            self.inner.get_added_tokens_decoder().into_values().filter(|t| t.special).map(|t| t.content).collect();
        v.sort();
        v
    }
}

/// Turns one sequence's ids into text as they arrive. A token may end
/// mid-character (byte-level BPE splits a UTF-8 character over several ids)
/// and a decoder may render a token differently by what precedes it, so each
/// step decodes a short window of recent ids and emits only the text that
/// window gained — nothing while the newest bytes are an incomplete character.
pub struct IncrementalDecoder {
    skip_special_tokens: bool,
    /// The window: ids from the last emitted boundary on.
    ids: Vec<TokenId>,
    /// `ids[..read]` is already emitted.
    read: usize,
}

impl IncrementalDecoder {
    /// `skip_special_tokens: false` keeps `<|im_end|>` and the like in the
    /// text (output parsing reads them); non-special added tokens such as
    /// `<think>` are kept either way.
    pub fn new(skip_special_tokens: bool) -> Self {
        Self { skip_special_tokens, ids: Vec::new(), read: 0 }
    }

    /// Takes the next id; returns the text it completes, if any.
    pub fn step(&mut self, tok: &Tokenizer, id: TokenId) -> TokenizerResult<Option<String>> {
        self.ids.push(id);
        let before = tok.decode(&self.ids[..self.read], self.skip_special_tokens)?;
        let after = tok.decode(&self.ids, self.skip_special_tokens)?;
        // U+FFFD at the end: the newest bytes are not a whole character yet.
        if after.len() <= before.len() || after.ends_with('\u{FFFD}') {
            return Ok(None);
        }
        let Some(delta) = after.get(before.len()..) else {
            return Err(TokenizerError(format!("decoded text {after:?} does not extend {before:?}")));
        };
        let delta = delta.to_string();
        // The emitted ids become the next window's context; older ones are
        // never decoded again.
        self.ids.drain(..self.read);
        self.read = self.ids.len();
        Ok(Some(delta))
    }
}

/// Against the downloaded Qwen3.6 tokenizer (git-ignored); skipped when absent.
#[cfg(test)]
mod tests {
    use super::*;

    fn qwen() -> Option<Tokenizer> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers/tokenizer.json");
        if !path.exists() {
            eprintln!("no {}; skipping", path.display());
            return None;
        }
        Some(Tokenizer::from_file(&path).unwrap())
    }

    const SAMPLES: &[&str] = &[
        "Hello, world!",
        "你好，世界。今天天气不错 🌤️",
        "fn main() {\n    println!(\"hi\");\n}\n\n\n  trailing   ",
        "It's we'll they're  I'M",
        "<think>\n嗯</think>\n\n答案是 42。",
    ];

    #[test]
    fn encode_decode_round_trips() {
        let Some(tok) = qwen() else { return };
        for s in SAMPLES {
            let ids = tok.encode(s).unwrap();
            assert_eq!(tok.decode(&ids, false).unwrap(), *s);
        }
    }

    /// Special-token text in the rendered prompt becomes the special token,
    /// and nothing is added around the prompt.
    #[test]
    fn rendered_prompt_keeps_its_special_tokens() {
        let Some(tok) = qwen() else { return };
        let ids = tok.encode("<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n").unwrap();
        let (im_start, im_end) = (248045, 248046);
        assert_eq!(ids[0], im_start);
        assert_eq!(ids.iter().filter(|&&i| i == im_start).count(), 2);
        assert_eq!(ids.iter().filter(|&&i| i == im_end).count(), 1);
        assert_eq!(tok.decode(&ids, true).unwrap(), "user\n你好\nassistant\n");
    }

    /// Streaming id by id yields exactly the whole decode, never a broken
    /// character; the emoji's bytes span ids, so some step emits nothing.
    #[test]
    fn incremental_decode_matches_whole_decode() {
        let Some(tok) = qwen() else { return };
        for s in SAMPLES {
            let ids = tok.encode(s).unwrap();
            let mut dec = IncrementalDecoder::new(false);
            let (mut out, mut held) = (String::new(), 0);
            for &id in &ids {
                match dec.step(&tok, id).unwrap() {
                    Some(delta) => {
                        assert!(!delta.contains('\u{FFFD}'), "{s:?}: broken character in {delta:?}");
                        out.push_str(&delta);
                    }
                    None => held += 1,
                }
            }
            assert_eq!(out, *s);
            if s.contains('🌤') {
                assert!(held > 0, "{s:?}: a split character must be held back");
            }
        }
    }
}
