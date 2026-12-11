//! Drafter training prompts from real agent sessions: Claude Code transcripts (JSONL), cut where the model speaks next.
//! Each transcript's main thread (not its side chains) becomes Anthropic messages; N cut points, spread over the
//! transcripts at random, each end after a user turn (a prompt or tool results). A prompt keeps the session's first
//! message and as many of the latest messages before the cut as fit MAX_CHARS, under the system prompt and tools of
//! REQUEST.json (one captured request), so every prompt starts the same. Q4SERVE names the q4serve binary.
//!   q4sessionprompts OUT.ids N SEED REQUEST.json TRANSCRIPT.jsonl [TRANSCRIPT.jsonl ...]

use std::io::Write;

use q4prompts::{captured_request, die, render, vary_thinking, Rng};
use serde_json::{json, Value};

const MAX_CHARS: usize = 90_000;
const KINDS: &[&str] = &["text", "thinking", "tool_use", "tool_result", "image"];

fn blocks(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) if !s.trim().is_empty() => vec![json!({"type": "text", "text": s})],
        Value::Array(a) => a
            .iter()
            .filter(|b| b["type"].as_str().is_some_and(|t| KINDS.contains(&t)))
            .cloned()
            .collect(),
        _ => vec![],
    }
}

/// the main thread as alternating user and assistant messages (an assistant message's blocks share one id)
fn messages(path: &str) -> Vec<Value> {
    let text = std::fs::read(path)
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default();
    let (mut out, mut last_id): (Vec<Value>, Option<Value>) = (Vec::new(), None);
    for line in text.lines() {
        let Ok(ev) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let kind = ev["type"].as_str().unwrap_or("");
        if (kind != "user" && kind != "assistant") || ev["isSidechain"] == true || ev["isMeta"] == true {
            continue;
        }
        let msg = &ev["message"];
        let role = msg["role"].as_str().unwrap_or("");
        let mut bs = blocks(&msg["content"]);
        if (role != "user" && role != "assistant") || bs.is_empty() {
            continue;
        }
        for b in bs
            .iter_mut()
            .filter(|b| b["type"] == "thinking" && b.get("signature").is_none())
        {
            b["signature"] = json!("q4");
        }
        let mid = msg.get("id").cloned();
        let same = out
            .last()
            .is_some_and(|m: &Value| m["role"] == role && (role == "user" || mid == last_id));
        if same {
            out.last_mut().unwrap()["content"].as_array_mut().unwrap().extend(bs);
        } else {
            out.push(json!({"role": role, "content": bs}));
        }
        last_id = mid;
    }
    while out.first().is_some_and(|m| m["role"] != "user") {
        out.remove(0);
    }
    out
}

fn size(m: &Value) -> usize {
    m["content"].to_string().len()
}

/// the first message and the latest messages before cut that fit MAX_CHARS, starting on the model's turn
fn window(msgs: &[Value], cut: usize) -> Vec<Value> {
    let (mut keep, mut total) = (Vec::new(), size(&msgs[0]));
    for m in msgs[1..cut].iter().rev() {
        if total + size(m) > MAX_CHARS {
            break;
        }
        keep.push(m.clone());
        total += size(m);
    }
    keep.reverse();
    while keep.first().is_some_and(|m| m["role"] != "assistant") {
        keep.remove(0);
    }
    let mut out = vec![msgs[0].clone()];
    out.extend(keep);
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        die("usage: q4sessionprompts OUT.ids N SEED REQUEST.json TRANSCRIPT.jsonl [TRANSCRIPT.jsonl ...]");
    }
    let (n, seed): (usize, u64) = (a[2].parse().unwrap_or(0), a[3].parse().unwrap_or(0));
    let base = captured_request(&a[4]);
    let sessions: Vec<(Vec<Value>, Vec<usize>)> = a[5..]
        .iter()
        .map(|p| messages(p))
        .map(|m| {
            let cuts = (2..m.len())
                .filter(|&i| m[i]["role"] == "assistant" && m[i - 1]["role"] == "user")
                .collect();
            (m, cuts)
        })
        .filter(|(_, c): &(Vec<Value>, Vec<usize>)| !c.is_empty())
        .collect();
    if sessions.is_empty() {
        die("q4sessionprompts: no usable transcripts");
    }
    let mut rng = Rng::new(seed);
    let mut out = std::fs::File::create(&a[1]).unwrap_or_else(|e| die(&format!("{}: {e}", a[1])));
    for i in 0..n {
        let (msgs, cuts) = rng.pick(&sessions);
        let mut body = base.clone();
        body["messages"] = Value::Array(window(msgs, *rng.pick(cuts)));
        vary_thinking(&mut body, &mut rng);
        match render(&body) {
            Ok(ids) => {
                writeln!(out, "{ids}").unwrap_or_else(|e| die(&e.to_string()));
                eprintln!("prompt {} / {n}: {} tokens", i + 1, ids.matches(',').count() + 1);
            }
            Err(e) => eprintln!("prompt {} / {n}: skipped ({e})", i + 1),
        }
    }
}
