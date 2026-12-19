//! The Qwen4 and Muse Glimmer tokenizers from the GGUF (byte-level BPE: GPT-2 byte map, Qwen4's or the GPT-4o / Llama 4
//! pre-tokenizer, a piece found whole in the vocabulary taken as it is) or Mistral 5's from tekken.json (tiktoken-style BPE, Tekken's pre-tokenizer), and the
//! special tokens; plus the chat templates (`template`).

pub mod gguf;
mod pretok;
mod tekken;
pub mod template;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

// a text this long or longer is kept encoded (a conversation's messages come again in every request), up to CACHED
// tokens in all
const CACHE_FROM: usize = 1024;
const CACHED: usize = 1 << 24;
// the loop cuts kept (encode_loop_trimmed), each a reasoning's
const CUTS: usize = 1 << 16;

fn text_key(text: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    h.finish()
}

/// GPT-2's byte -> char map (printable bytes as themselves, the rest from U+0100 up).
fn byte_chars() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    map
}

/// Which model's tokenizer and chat template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Qwen4,
    Mistral5,
    Muse,
}

pub struct Tokenizer {
    pub family: Family,
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    // the GGUF's merges by the ids they join: (left, right) -> (rank, the merged token); empty for Tekken, whose rank
    // of a pair is the id of the bytes it makes
    pairs: HashMap<(u32, u32), (u32, u32)>,
    specials: Vec<(String, u32)>, // longest first
    bytes: [char; 256],
    unbytes: HashMap<char, u8>,
    breaks: Vec<bool>,
    pub eos: u32,
    cache: Mutex<(HashMap<u64, Vec<u32>>, usize)>,
    cuts: Mutex<HashMap<u64, usize>>,
}

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

fn err(m: &str) -> Error {
    Error(m.to_string())
}

/// Standard base64 (padding optional).
fn base64(s: &str) -> Result<Vec<u8>, Error> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => Ok(c - b'A'),
        b'a'..=b'z' => Ok(c - b'a' + 26),
        b'0'..=b'9' => Ok(c - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(err("tekken.json: bad base64")),
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);
    for &c in s.as_bytes().iter().filter(|&&c| c != b'=') {
        acc = (acc << 6) | val(c)? as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

impl Tokenizer {
    /// From a GGUF file's tokenizer.ggml.* metadata (model gpt2, pre qwen4 or llama4).
    pub fn from_gguf(path: &str) -> Result<Tokenizer, Error> {
        let kv = gguf::metadata(path).map_err(|e| Error(format!("{path}: {e}")))?;
        let s = |k: &str| kv.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let family = match (s("tokenizer.ggml.model").as_str(), s("tokenizer.ggml.pre").as_str()) {
            ("gpt2", "qwen4") => Family::Qwen4,
            ("gpt2", "llama4") => Family::Muse,
            _ => return Err(err("not a Qwen4 or Muse tokenizer (model gpt2, pre qwen4 or llama4)")),
        };
        let arr = |k: &str| {
            kv.get(k)
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error(format!("no {k}")))
        };
        let tokens: Vec<String> = arr("tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<i64> = arr("tokenizer.ggml.token_type")?
            .iter()
            .map(|v| v.as_int().unwrap_or(1))
            .collect();
        let ids: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut pairs = HashMap::new();
        for (r, m) in arr("tokenizer.ggml.merges")?.iter().enumerate() {
            let m = m.as_str().ok_or_else(|| err("a merge is not a string"))?;
            let (a, b) = m.split_once(' ').ok_or_else(|| err("a merge without a space"))?;
            if let (Some(&x), Some(&y), Some(&z)) = (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}"))) {
                pairs.entry((x, y)).or_insert((r as u32, z));
            }
        }
        // control (3) and user-defined (4) tokens are matched whole in text that may hold them
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .zip(&types)
            .enumerate()
            .filter(|(_, (_, &t))| t == 3 || t == 4)
            .map(|(i, (tok, _))| (tok.clone(), i as u32))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let bytes = byte_chars();
        let unbytes = bytes.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let eos = kv
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_int())
            .ok_or_else(|| err("no eos"))? as u32;
        // as the engine's loop guard reads them (line_breaks in core/src/sample.hpp): the text holds a newline ('\u{10A}'
        // in byte-level BPE), or ends with '.', '!' or '?' and has no ASCII letter or digit
        let breaks = tokens
            .iter()
            .map(|t: &String| {
                t.contains('\u{10A}')
                    || (!t.bytes().any(|b| b.is_ascii_alphanumeric())
                        && matches!(t.bytes().last(), Some(b'.' | b'!' | b'?')))
            })
            .collect();
        Ok(Tokenizer {
            family,
            tokens,
            ids,
            pairs,
            specials,
            bytes,
            unbytes,
            breaks,
            eos,
            cache: Mutex::new((HashMap::new(), 0)),
            cuts: Mutex::new(HashMap::new()),
        })
    }

    /// A model's tokenizer: Mistral 5's from a checkpoint directory (its tekken.json), else Qwen4's from a GGUF.
    pub fn open(path: &str) -> Result<Tokenizer, Error> {
        if std::path::Path::new(path).is_dir() {
            Tokenizer::from_tekken(&format!("{path}/tekken.json"))
        } else {
            Tokenizer::from_gguf(path)
        }
    }

    /// From Mistral's tekken.json: the first default_num_special_tokens ids are the special tokens, then the vocabulary
    /// by rank (each token's bytes base64), up to default_vocab_size ids in all.
    pub fn from_tekken(path: &str) -> Result<Tokenizer, Error> {
        let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{path}: {e}")))?;
        let j: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("{path}: {e}")))?;
        let cfg = &j["config"];
        let num = |k: &str| {
            cfg[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| Error(format!("{path}: no config.{k}")))
        };
        let (n_special, n_vocab) = (num("default_num_special_tokens")?, num("default_vocab_size")?);
        let vocab = j["vocab"].as_array().ok_or_else(|| err("tekken.json: no vocab"))?;
        if n_vocab < n_special || vocab.len() < n_vocab - n_special {
            return Err(err("tekken.json: vocabulary smaller than its size"));
        }
        let bytes = byte_chars();
        let mut tokens: Vec<String> = (0..n_special).map(|i| format!("<SPECIAL_{i}>")).collect();
        for s in j["special_tokens"].as_array().into_iter().flatten() {
            if let (Some(r), Some(t)) = (s["rank"].as_u64(), s["token_str"].as_str()) {
                if (r as usize) < n_special {
                    tokens[r as usize] = t.to_string();
                }
            }
        }
        let mut specials: Vec<(String, u32)> = tokens.iter().cloned().zip(0u32..).collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let mut ids = HashMap::new();
        for v in &vocab[..n_vocab - n_special] {
            let b = base64(
                v["token_bytes"]
                    .as_str()
                    .ok_or_else(|| err("tekken.json: a token without bytes"))?,
            )?;
            let t: String = b.iter().map(|&c| bytes[c as usize]).collect();
            ids.insert(t.clone(), tokens.len() as u32);
            tokens.push(t);
        }
        let unbytes = bytes.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let breaks = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| {
                i >= n_special
                    && (t.contains('\u{10A}')
                        || (!t.bytes().any(|b| b.is_ascii_alphanumeric())
                            && matches!(t.bytes().last(), Some(b'.' | b'!' | b'?'))))
            })
            .collect();
        let eos = specials
            .iter()
            .find(|s| s.0 == "</s>")
            .map(|s| s.1)
            .ok_or_else(|| err("tekken.json: no </s>"))?;
        Ok(Tokenizer {
            family: Family::Mistral5,
            tokens,
            ids,
            pairs: HashMap::new(),
            specials,
            bytes,
            unbytes,
            breaks,
            eos,
            cache: Mutex::new((HashMap::new(), 0)),
            cuts: Mutex::new(HashMap::new()),
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    /// Whether a token ends a line or a sentence, for the loop guard's rule (template::loop_start).
    pub fn is_break(&self, id: u32) -> bool {
        self.breaks.get(id as usize).copied().unwrap_or(false)
    }

    /// The id of a token's exact text (a special token, say).
    pub fn id(&self, text: &str) -> Option<u32> {
        match self.family {
            Family::Qwen4 | Family::Muse => self.ids.get(text).copied(),
            Family::Mistral5 => self.specials.iter().find(|s| s.0 == text).map(|s| s.1),
        }
    }

    // the rank of joining tokens a and b and the token it makes: the GGUF's merges, or (Tekken) the id of the bytes
    fn merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        match self.family {
            Family::Qwen4 | Family::Muse => self.pairs.get(&(a, b)).copied(),
            Family::Mistral5 => {
                let t = format!("{}{}", self.tokens[a as usize], self.tokens[b as usize]);
                self.ids.get(&t).map(|&id| (id, id))
            }
        }
    }

    // byte-level BPE: the piece whole when it is a token, else its bytes joined pair by pair, the lowest-ranked pair
    // first (the leftmost of equals), through a heap of the candidate pairs over a linked list of the symbols
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mapped: String = piece.bytes().map(|b| self.bytes[b as usize]).collect();
        if let Some(&id) = self.ids.get(&mapped) {
            out.push(id);
            return;
        }
        // each byte's token (a byte-level vocabulary has them all)
        let mut id: Vec<u32> = mapped
            .chars()
            .filter_map(|c| self.ids.get(&c.to_string()).copied())
            .collect();
        let n = id.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, id: &[u32], i: usize, j: usize| {
            if let Some((r, _)) = self.merge(id[i], id[j]) {
                heap.push(Reverse((r, i, id[i], id[j])));
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, &id, i, i + 1);
        }
        while let Some(Reverse((_, i, a, b))) = heap.pop() {
            let j = next[i];
            if !alive[i] || j >= n || id[i] != a || id[j] != b {
                continue;
            }
            let Some((_, m)) = self.merge(a, b) else { continue };
            id[i] = m;
            alive[j] = false;
            next[i] = next[j];
            if next[j] < n {
                prev[next[j]] = i;
            }
            if prev[i] < n {
                push(&mut heap, &id, prev[i], i);
            }
            if next[i] < n {
                push(&mut heap, &id, i, next[i]);
            }
        }
        out.extend((0..n).filter(|&i| alive[i]).map(|i| id[i]));
    }

    /// Text as tokens, special-token text included as plain text (message content can never become a control token).
    /// encode(), from the texts encoded before when it is one of them (long texts only)
    pub fn encode_cached(&self, text: &str) -> Vec<u32> {
        if text.len() < CACHE_FROM {
            return self.encode(text);
        }
        let key = text_key(text);
        if let Some(t) = self.cache.lock().unwrap().0.get(&key) {
            return t.clone();
        }
        let t = self.encode(text);
        let mut c = self.cache.lock().unwrap();
        if c.1 + t.len() > CACHED {
            *c = (HashMap::new(), 0);
        }
        c.1 += t.len();
        c.0.insert(key, t.clone());
        t
    }

    /// A reasoning's tokens up to where it went round a loop (template::loop_start), the cut kept for long texts (an
    /// earlier reply comes again in every request, and its rule's phrase and sentence tests cost up to ~8 ms per
    /// 1k tokens of a table or a count)
    pub fn encode_loop_trimmed(&self, text: &str) -> Vec<u32> {
        let mut ids = self.encode_cached(text);
        let key = (text.len() >= CACHE_FROM).then(|| text_key(text));
        let known = key.and_then(|k| self.cuts.lock().unwrap().get(&k).copied());
        let cut = known.unwrap_or_else(|| template::loop_start(&ids, |t| self.is_break(t)));
        if let (Some(k), None) = (key, known) {
            let mut c = self.cuts.lock().unwrap();
            if c.len() >= CUTS {
                c.clear();
            }
            c.insert(k, cut);
        }
        ids.truncate(cut);
        ids
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let pieces = match self.family {
            Family::Qwen4 => pretok::split(text),
            Family::Mistral5 => tekken::split(text),
            Family::Muse => tekken::split_o200k(text),
        };
        for piece in pieces {
            self.bpe(&piece, &mut out);
        }
        out
    }

    /// Text as tokens with special-token text read as those tokens (the prompt's structure).
    pub fn encode_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            for (i, _) in rest.char_indices() {
                for (sp, id) in &self.specials {
                    if rest[i..].starts_with(sp.as_str()) {
                        out.extend(self.encode(&rest[..i]));
                        out.push(*id);
                        rest = &rest[i + sp.len()..];
                        continue 'outer;
                    }
                }
            }
            out.extend(self.encode(rest));
            break;
        }
        out
    }

    /// The bytes of a token (special tokens as their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = match self.tokens.get(id as usize) {
            Some(t) => t,
            None => return Vec::new(),
        };
        if self.specials.iter().any(|(_, s)| *s == id) {
            return t.as_bytes().to_vec();
        }
        t.chars()
            .map(|c| self.unbytes.get(&c).copied().unwrap_or(b'?'))
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.token_bytes(i)).collect()
    }
}
