//! Agent-session training prompts for the drafter: conversations shaped like Claude Code's, rendered by the server.
//! REQUEST.json is one captured Anthropic Messages request from the agent; its system prompt, tools and first user
//! message's context blocks start every conversation. Each then has a coding task about a source file from the given
//! directories and zero to three earlier agent steps (Read, Bash, Edit calls with their results), and ends where the
//! model writes its next turn. Q4SERVE names the q4serve binary (`render` gives the ids it reads).
//!   q4agentprompts OUT.ids N SEED REQUEST.json SOURCE_DIR [SOURCE_DIR ...]

use std::io::Write;
use std::path::{Path, PathBuf};

use q4prompts::{captured_request, die, render, sources, vary_thinking, Rng};
use serde_json::{json, Value};

const TASKS: &[&str] = &[
    "Explain how {f} works and how its parts fit together.",
    "There is a report that {f} misbehaves when an error happens. Find the likely cause and fix it.",
    "Add a short doc comment to each public function in {f} that lacks one.",
    "Make the hot path in {f} faster. Measure first if you can.",
    "Write unit tests for the main functions in {f}.",
    "Refactor the longest function in {f} into smaller ones without changing behaviour.",
    "Review {f} for bugs, races and unclear names, and list what you would change.",
    "Add input validation with clear error messages to {f}.",
    "Port the core logic of {f} to Rust and keep the same behaviour.",
    "Add logging around the error paths in {f}.",
    "Find every place {f} could leak a resource and fix it.",
    "Rename the confusing identifiers in {f} and update their uses.",
    "Summarize what changed recently around {f} and whether it looks safe.",
    "Remove dead code from {f}.",
    "Make {f} handle empty and very large inputs correctly.",
    "Add a command-line flag to {f} that turns on verbose output.",
];
const NOTES: &[&str] = &[
    "I'll start by reading {f}.",
    "Let me look at {f} first.",
    "First I need to see the file.",
    "Reading the file before changing anything.",
];

fn numbered(lines: &[&str]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:6}\t{l}", i + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

fn tool_use(i: u32, name: &str, args: Value, note: &str) -> Value {
    json!({"role": "assistant", "content": [{"type": "thinking", "thinking": note, "signature": "q4"},
        {"type": "tool_use", "id": format!("toolu_{i:04}"), "name": name, "input": args}]})
}

fn tool_result(i: u32, text: String) -> Value {
    json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": format!("toolu_{i:04}"), "content": text}]})
}

/// zero to three earlier agent steps about the file: a Read, then a Bash look around, then an Edit
fn steps(rng: &mut Rng, path: &Path, root: &Path, lines: &[&str]) -> Vec<Value> {
    let rel = path.strip_prefix(root).unwrap_or(path).to_string_lossy();
    let base = root
        .file_name()
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_default();
    let shown = format!("/work/{base}/{rel}");
    let name = path
        .file_name()
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_default();
    let n = *rng.pick(&[0, 1, 1, 2, 2, 3]);
    let mut out = Vec::new();
    if n >= 1 {
        let lim = rng.range(80, 400).min(lines.len());
        out.push(tool_use(
            1,
            "Read",
            json!({"file_path": shown}),
            &rng.pick(NOTES).replace("{f}", &name),
        ));
        out.push(tool_result(1, numbered(&lines[..lim])));
    }
    if n >= 2 {
        let dir = path.parent().unwrap_or(root);
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .map(|r| {
                r.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names.truncate(60);
        let shown_dir = shown.rsplit_once('/').map_or(shown.clone(), |(d, _)| d.to_string());
        out.push(tool_use(
            2,
            "Bash",
            json!({"command": format!("ls {shown_dir}"), "description": "List the folder"}),
            "Let me see what else is in this folder.",
        ));
        out.push(tool_result(2, names.join("\n")));
    }
    if n >= 3 && lines.len() > 20 {
        let k = rng.range(0, lines.len() - 4);
        let old = lines[k..k + 3].join("\n");
        out.push(tool_use(
            3,
            "Edit",
            json!({"file_path": shown, "old_string": old, "new_string": format!("{old}\n")}),
            "I'll make the first change.",
        ));
        out.push(tool_result(
            3,
            format!("The file {shown} has been updated successfully."),
        ));
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        die("usage: q4agentprompts OUT.ids N SEED REQUEST.json SOURCE_DIR [SOURCE_DIR ...]");
    }
    let (n, seed): (usize, u64) = (a[2].parse().unwrap_or(0), a[3].parse().unwrap_or(0));
    let base = captured_request(&a[4]);
    let first = base["messages"][0]["content"].as_array().cloned().unwrap_or_default();
    let mut context: Vec<Value> = first.into_iter().filter(|b| b["type"] == "text").collect();
    context.pop(); // the captured task itself
    let rest: Vec<Value> = base["messages"].as_array().map_or(vec![], |m| {
        m.iter().skip(1).filter(|x| x["role"] == "system").cloned().collect()
    });
    let files: Vec<(PathBuf, PathBuf)> = a[5..]
        .iter()
        .flat_map(|r| {
            let root = PathBuf::from(r);
            sources(&root).into_iter().map(move |f| (f, root.clone()))
        })
        .filter(|(f, _)| std::fs::metadata(f).is_ok_and(|m| m.len() > 2_000 && m.len() < 80_000))
        .collect();
    if files.is_empty() {
        die("q4agentprompts: no source files in the given directories");
    }
    let mut rng = Rng::new(seed);
    let mut out = std::fs::File::create(&a[1]).unwrap_or_else(|e| die(&format!("{}: {e}", a[1])));
    for i in 0..n {
        let (path, root) = rng.pick(&files).clone();
        let text = std::fs::read(&path)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        let name = path
            .file_name()
            .map(|x| x.to_string_lossy().into_owned())
            .unwrap_or_default();
        let task = rng.pick(TASKS).replace("{f}", &name);
        let mut user = context.clone();
        user.push(json!({"type": "text", "text": task}));
        let mut msgs = vec![json!({"role": "user", "content": user})];
        msgs.extend(rest.iter().cloned());
        msgs.extend(steps(&mut rng, &path, &root, &lines));
        let mut body = base.clone();
        body["messages"] = Value::Array(msgs);
        vary_thinking(&mut body, &mut rng);
        let ids = render(&body).unwrap_or_else(|e| die(&format!("q4agentprompts: render: {e}")));
        writeln!(out, "{ids}").unwrap_or_else(|e| die(&e.to_string()));
        eprintln!("prompt {} / {n}: {} tokens", i + 1, ids.matches(',').count() + 1);
    }
}
