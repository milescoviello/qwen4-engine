//! The drafter's training prompts as chat-formatted Qwen4 prompts, one line of comma-separated token ids each: half
//! coding and general tasks, half a source file from the given directories in front of a request about it (the way
//! an agent's tool results look); thinking off and on, under a plain or an agent system prompt. Ids from the GGUF's
//! tokenizer (Q4_MODEL), special tokens as the engine reads them.
//!   q4prompts OUT.ids N_TASKS SEED SOURCE_DIR [SOURCE_DIR ...]

use std::io::Write;

use q4prompts::{die, sources, Rng};

const LANGS: &[&str] = &[
    "C",
    "C++",
    "Rust",
    "Python",
    "Go",
    "TypeScript",
    "Java",
    "Bash",
    "CUDA C++",
    "SQL",
    "Haskell",
    "Zig",
];
const TASKS: &[&str] = &[
    "Implement {thing} in {lang}. Keep it short and explain the tricky parts in comments.",
    "Write {lang} code for {thing}, with tests.",
    "Explain how {thing} works, then sketch it in {lang}.",
    "Review this plan for {thing} in {lang} and list what could go wrong.",
    "Write a {lang} command-line tool that does {thing}. Handle errors properly.",
    "What is the fastest way to do {thing} in {lang}? Show the code and measure it.",
];
const THINGS: &[&str] = &[
    "a lock-free queue",
    "an LRU cache",
    "a JSON parser",
    "a thread pool",
    "a rate limiter",
    "a trie",
    "a ring buffer",
    "Dijkstra's shortest paths",
    "a bloom filter",
    "a CSV to Parquet converter",
    "an HTTP client with retries",
    "a file watcher",
    "a consistent hash ring",
    "a B-tree",
    "an arena allocator",
    "a regex matcher",
    "a merge of sorted files",
    "a websocket echo server",
    "a SHA-256 hasher",
    "a Markdown to HTML converter",
    "a sparse matrix multiply",
    "a top-k over a stream",
    "a retrying job scheduler",
    "a config file loader",
    "a diff of two directories",
    "a tokenizer for arithmetic expressions",
    "a TCP port scanner for localhost",
    "an interval tree",
    "a union-find",
    "a k-means clustering",
    "a log rotator",
    "a dependency resolver",
];
const ASKS: &[&str] = &[
    "Explain what this file does and how its parts fit together.",
    "Find bugs or risky spots in this file and show fixes.",
    "Write unit tests for the main functions in this file.",
    "Refactor the longest function here into smaller ones and show the result.",
    "Add documentation comments to the public functions in this file.",
    "Speed this code up where it matters and explain each change.",
];
const GENERAL: &[&str] = &[
    "Summarize the trade-offs between processes and threads.",
    "How does TCP congestion control work?",
    "Explain how a CPU cache hierarchy affects a matrix transpose.",
    "Write a short guide to git rebase versus merge.",
    "What happens between typing a URL and seeing the page?",
    "Explain floating point rounding with examples.",
    "Give a plan to migrate a service from REST to gRPC.",
    "How do I profile a slow Python program?",
];
const AGENT_SYSTEM: &str = "You are a coding agent working in the user's repository. You can call tools: read_file(path), \
write_file(path, text), run(command), search(pattern). Think about the task, call tools when you need them by writing a \
JSON object {\"tool\": name, \"args\": {...}}, and finish with a short summary of what you changed.";

fn chat(system: &str, user: &str, think: bool) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{}",
        if think { "<think>\n" } else { "<think></think>" }
    )
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        die("usage: q4prompts OUT.ids N_TASKS SEED SOURCE_DIR [SOURCE_DIR ...]");
    }
    let (n, seed): (usize, u64) = (a[2].parse().unwrap_or(0), a[3].parse().unwrap_or(0));
    let files: Vec<_> = a[4..].iter().flat_map(|d| sources(std::path::Path::new(d))).collect();
    if files.is_empty() {
        die("q4prompts: no source files in the given directories");
    }
    let model = std::env::var("Q4_MODEL").unwrap_or_else(|_| die("set Q4_MODEL to the GGUF"));
    let tok = q4tok::Tokenizer::from_gguf(&model).unwrap_or_else(|e| die(&format!("q4prompts: {e:?}")));
    let mut rng = Rng::new(seed);
    let mut out = std::fs::File::create(&a[1]).unwrap_or_else(|e| die(&format!("{}: {e}", a[1])));
    for i in 0..n {
        let think = rng.unit() < 0.5;
        let system = if rng.unit() < 0.5 {
            AGENT_SYSTEM.to_string()
        } else {
            format!("Reasoning effort is set to {}", if think { "high." } else { "off." })
        };
        let user = if i % 2 == 0 {
            if rng.unit() < 0.2 {
                rng.pick(GENERAL).to_string()
            } else {
                let t = rng.pick(TASKS).to_string();
                t.replace("{thing}", rng.pick(THINGS))
                    .replace("{lang}", rng.pick(LANGS))
            }
        } else {
            let path = rng.pick(&files).clone();
            let text = std::fs::read(&path)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_default();
            let keep = rng.range(60, 400);
            let head: String = text.split_inclusive('\n').take(keep).collect();
            let name = path
                .file_name()
                .map(|x| x.to_string_lossy().into_owned())
                .unwrap_or_default();
            format!("{name}:\n```\n{head}\n```\n\n{}", rng.pick(ASKS))
        };
        let ids = tok.encode_special(&chat(&system, &user, think));
        let line: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
        writeln!(out, "{}", line.join(",")).unwrap_or_else(|e| die(&e.to_string()));
        eprintln!("prompt {} / {n}: {} tokens", i + 1, ids.len());
    }
}
