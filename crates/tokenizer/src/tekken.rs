//! Mistral's Tekken tokenizer (tekken.json): tiktoken-style BPE over bytes (a pair merges when the bytes it makes are
//! a token, lowest rank first) after Tekken's pre-tokenizer, the alternatives of
//! `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|
//!  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|
//!  \p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//! tried in order at each position, written out by hand for the lookarounds. `split_o200k` is the GPT-4o / Llama 4
//! pre-tokenizer (Muse Glimmer's): the same alternatives with the contractions `(?i:'s|'t|'re|'ve|'m|'ll|'d)?` after
//! each word form, and `\p{N}{1,3}` taken from the left.

use unicode_general_category::{get_general_category, GeneralCategory as G};

fn upper(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
            | G::NonspacingMark
            | G::SpacingMark
            | G::EnclosingMark
    )
}
fn lower(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::LowercaseLetter | G::ModifierLetter | G::OtherLetter | G::NonspacingMark | G::SpacingMark | G::EnclosingMark
    )
}
fn is_l(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
    )
}
fn is_n(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::DecimalNumber | G::LetterNumber | G::OtherNumber
    )
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}
// [^\r\n\p{L}\p{N}]
fn prefix(c: char) -> bool {
    !is_nl(c) && !is_l(c) && !is_n(c)
}

// U*L+ from k: U* as long as it can be while an L follows, then L+ as long as it can be
fn upper_lower(s: &[char], k: usize) -> Option<usize> {
    let n = s.len();
    let mut j = k;
    while j < n && upper(s[j]) {
        j += 1;
    }
    if j < n && lower(s[j]) {
        let mut e = j;
        while e < n && lower(s[e]) {
            e += 1;
        }
        return Some(e);
    }
    (k..j).rev().find(|&p| lower(s[p])).map(|p| p + 1)
}

// U+L* from k
fn upper_then_lower(s: &[char], k: usize) -> Option<usize> {
    let n = s.len();
    let mut j = k;
    while j < n && upper(s[j]) {
        j += 1;
    }
    if j == k {
        return None;
    }
    while j < n && lower(s[j]) {
        j += 1;
    }
    Some(j)
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d)? after a word ending at e
fn contraction(s: &[char], e: usize) -> usize {
    if e >= s.len() || s[e] != '\'' {
        return e;
    }
    let low = |k: usize| s.get(k).map(|c| c.to_ascii_lowercase());
    match (low(e + 1), low(e + 2)) {
        (Some('s' | 't' | 'm' | 'd'), _) => e + 2,
        (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => e + 3,
        _ => e,
    }
}

/// The end (char index) of the match at `i`, of the first alternative that matches there.
fn piece_end(s: &[char], i: usize, o200k: bool) -> usize {
    let n = s.len();
    let word = |e: usize| if o200k { contraction(s, e) } else { e };
    for alt in [upper_lower as fn(&[char], usize) -> Option<usize>, upper_then_lower] {
        if prefix(s[i]) {
            if let Some(e) = alt(s, i + 1) {
                return word(e);
            }
        }
        if let Some(e) = alt(s, i) {
            return word(e);
        }
    }
    // \p{N}{1,3}: Tekken's leaves a multiple of 3 digits, o200k's takes them from the left
    if is_n(s[i]) {
        let mut d = i;
        while d < n && is_n(s[d]) {
            d += 1;
        }
        return if o200k {
            i + (d - i).min(3)
        } else {
            i + (d - i - 1) % 3 + 1
        };
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
    let other = |c: char| !c.is_whitespace() && !is_l(c) && !is_n(c);
    let start = if s[i] == ' ' && i + 1 < n && other(s[i + 1]) {
        i + 1
    } else {
        i
    };
    if start < n && other(s[start]) {
        let mut e = start;
        while e < n && other(s[e]) {
            e += 1;
        }
        while e < n && (is_nl(s[e]) || s[e] == '/') {
            e += 1;
        }
        return e;
    }
    let mut w = i;
    while w < n && s[w].is_whitespace() {
        w += 1;
    }
    // \s*[\r\n]+
    if let Some(j) = (i..w).rev().find(|&k| is_nl(s[k])) {
        return j + 1;
    }
    // \s+(?!\S), else \s+
    if w == n || w - i == 1 {
        w
    } else {
        w - 1
    }
}

fn split_with(text: &str, o200k: bool) -> Vec<String> {
    let s: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let e = piece_end(&s, i, o200k);
        out.push(s[i..e].iter().collect());
        i = e;
    }
    out
}

/// The pieces of `text`, in order.
pub fn split(text: &str) -> Vec<String> {
    split_with(text, false)
}

/// The pieces of `text` under the GPT-4o / Llama 4 pre-tokenizer, in order.
pub fn split_o200k(text: &str) -> Vec<String> {
    split_with(text, true)
}

#[cfg(test)]
mod tests {
    use super::{split, split_o200k};

    #[test]
    fn o200k_pieces() {
        assert_eq!(split_o200k("Hello world"), ["Hello", " world"]);
        assert_eq!(split_o200k("1234567"), ["123", "456", "7"]);
        assert_eq!(split_o200k("I'm don't YOU'LL"), ["I'm", " don't", " YOU'LL"]);
        assert_eq!(split_o200k("it's'x"), ["it's", "'x"]);
        assert_eq!(split_o200k("path/to//\nz"), ["path", "/to", "//\n", "z"]);
    }

    #[test]
    fn pieces() {
        assert_eq!(split("Hello world"), ["Hello", " world"]);
        assert_eq!(split("1234567"), ["1", "234", "567"]);
        assert_eq!(split("HTTPServer x"), ["HTTPServer", " x"]);
        assert_eq!(split("a  b"), ["a", " ", " b"]);
        assert_eq!(split("x\n\n  y"), ["x", "\n\n", " ", " y"]);
        assert_eq!(split("path/to//\nz"), ["path", "/to", "//\n", "z"]);
    }
}
