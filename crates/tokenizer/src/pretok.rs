//! Qwen4's pre-tokenizer: text into the pieces BPE works on, the alternatives of
//! `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//!  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//! tried in order at each position (the first that matches wins), written out by hand for the lookahead.

use unicode_general_category::{get_general_category, GeneralCategory as G};

fn is_l(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
    )
}
fn is_m(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark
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

/// The end (char index) of the match at `i`, of the first alternative that matches there.
fn piece_end(s: &[char], i: usize) -> usize {
    let n = s.len();
    let at = |k: usize| if k < n { Some(s[k]) } else { None };
    // 'contractions
    if s[i] == '\'' {
        let lower = |k: usize| at(k).map(|c| c.to_ascii_lowercase());
        match (lower(i + 1), lower(i + 2)) {
            (Some('s'), _) | (Some('t'), _) | (Some('m'), _) | (Some('d'), _) => return i + 2,
            (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => return i + 3,
            _ => {}
        }
    }
    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    let letters = |k: usize| {
        let mut e = k;
        while e < n && (is_l(s[e]) || is_m(s[e])) {
            e += 1;
        }
        e
    };
    if !is_nl(s[i]) && !is_l(s[i]) && !is_n(s[i]) {
        let e = letters(i + 1);
        if e > i + 1 {
            return e;
        }
    }
    let e = letters(i);
    if e > i {
        return e;
    }
    // \p{N}
    if is_n(s[i]) {
        return i + 1;
    }
    // ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
    let other = |c: char| !c.is_whitespace() && !is_l(c) && !is_m(c) && !is_n(c);
    let start = if s[i] == ' ' && at(i + 1).is_some_and(other) {
        i + 1
    } else {
        i
    };
    if start < n && other(s[start]) {
        let mut e = start;
        while e < n && other(s[e]) {
            e += 1;
        }
        while e < n && is_nl(s[e]) {
            e += 1;
        }
        return e;
    }
    // the whitespace run from i
    let mut w = i;
    while w < n && s[w].is_whitespace() {
        w += 1;
    }
    // \s*[\r\n]+: to just past the run's last newline
    if let Some(j) = (i..w).rev().find(|&k| is_nl(s[k])) {
        return j + 1;
    }
    // \s+(?!\S): the run, less its last space when something follows; else \s+
    if w == n || w - i == 1 {
        w
    } else {
        w - 1
    }
}

/// The pieces of `text`, in order.
pub fn split(text: &str) -> Vec<String> {
    let s: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let e = piece_end(&s, i);
        out.push(s[i..e].iter().collect());
        i = e;
    }
    out
}
