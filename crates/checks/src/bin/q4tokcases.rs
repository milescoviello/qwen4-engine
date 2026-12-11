//! Tokenizer test cases: hand-written edge cases plus slices of the given files, each text with the token ids llama.cpp
//! gives it (special tokens parsed), as JSON lines. Ids from LLAMA_TOKENIZE (a llama-tokenize binary) with Q4_MODEL.
//!   q4tokcases OUT.jsonl SOURCE_FILE [SOURCE_FILE ...]

use std::io::Write;
use std::process::Command;

const CASES: &[&str] = &[
    "Hello world",
    "  leading",
    "trailing  ",
    "a  b   c\t\td",
    "x\n\ny",
    "line\r\nwindows\r\n",
    "\n\n\n",
    "it's they're we've I'm we'll he'd IT'S THEY'RE",
    "don't 'quoted' 's",
    "12345 3.14159 1e-9 0x1F",
    "a1b2c3 ver2.0",
    "caf\u{e9} na\u{ef}ve fa\u{e7}ade r\u{e9}sum\u{e9}",
    "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{3001}\u{53e5}\u{8aad}\u{70b9}\u{3002}",
    "\u{4e2d}\u{6587}\u{5b57}\u{7b26}\u{548c}\u{6807}\u{70b9}\u{ff0c}\u{6d4b}\u{8bd5}\u{3002}",
    "\u{d55c}\u{ad6d}\u{c5b4} \u{d14d}\u{c2a4}\u{d2b8}",
    "\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}, \u{43c}\u{438}\u{440}!",
    "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}",
    "\u{5e2}\u{5d1}\u{5e8}\u{5d9}\u{5ea}",
    "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940} \u{92a}\u{93e}\u{920}",
    "emoji \u{1f642}\u{1f44d}\u{1f3fd} \u{1f1fa}\u{1f1f8}",
    "e\u{301} combining",
    "tab\tsep\tvals",
    "   \n   x",
    "x    \n",
    "x \n y",
    "..., !!! ??? ;;; :::",
    "fn main() {\n    println!(\"hi\");\n}\n",
    "if (a && b || !c) { return -1; }",
    "<html><body>ok</body></html>",
    "$ ls -la | grep \"x\" > out.txt",
    "path/to/file.py:42:7",
    "C:\\Windows\\System32",
    "a\u{a0}b\u{2003}c",
    "\u{3000}full width space",
    "\u{ff21}\u{ff22}\u{ff23}\u{ff11}\u{ff12}\u{ff13}",
    "\u{216b} \u{2461} \u{be}",
    "x\u{b2}+y\u{b3}",
    "\u{1f642}",
    " ",
    "",
    "<|im_start|>user\nhi<|im_end|>\n",
    "<think>\nreasoning\n</think>\n\nanswer",
    "<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>",
];

fn tokenize(text: &str) -> Vec<i64> {
    let path = std::env::temp_dir().join(format!("q4tokcases-{}.txt", std::process::id()));
    std::fs::write(&path, text).expect("q4tokcases: temp file");
    let (bin, model) = (
        std::env::var("LLAMA_TOKENIZE").expect("set LLAMA_TOKENIZE"),
        std::env::var("Q4_MODEL").expect("set Q4_MODEL"),
    );
    let out = Command::new(bin)
        .args(["-m", &model, "-f"])
        .arg(&path)
        .args(["--ids", "--no-escape", "--log-disable"])
        .output()
        .expect("q4tokcases: llama-tokenize");
    let _ = std::fs::remove_file(&path);
    let s = String::from_utf8_lossy(&out.stdout);
    let last = s
        .trim()
        .lines()
        .last()
        .unwrap_or("")
        .trim_matches(|c| c == '[' || c == ']' || c == ' ');
    last.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

/// xorshift64*, seeded
fn rng(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: q4tokcases OUT.jsonl SOURCE_FILE [SOURCE_FILE ...]");
        std::process::exit(2);
    }
    let mut texts: Vec<String> = CASES.iter().filter(|c| !c.is_empty()).map(|c| c.to_string()).collect();
    let mut st = 3u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for path in &a[2..] {
        let data: Vec<char> = String::from_utf8_lossy(&std::fs::read(path).unwrap_or_default())
            .chars()
            .collect();
        for _ in 0..12 {
            let at = (rng(&mut st) % (data.len().saturating_sub(1).max(1) as u64)) as usize;
            let len = 50 + (rng(&mut st) % 2951) as usize;
            texts.push(data[at.min(data.len())..(at + len).min(data.len())].iter().collect());
        }
    }
    let mut out = std::fs::File::create(&a[1]).expect("q4tokcases: output");
    for t in &texts {
        let line = serde_json::json!({"text": t, "ids": tokenize(t)});
        writeln!(out, "{line}").expect("q4tokcases: write");
    }
    eprintln!("{} cases", texts.len());
}
