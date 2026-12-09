//! Anthropic content blocks and their stream events, from the parser's events.

use serde_json::{json, Value};

use crate::{out, sched};

#[derive(Default)]
pub struct Blocks {
    index: usize,
    thinking: bool,
    pub content: Vec<Value>,
}

impl Blocks {
    /// The SSE events (name, data) of one parser event; the content of a non-streamed reply builds up alongside.
    pub fn sse(&mut self, ev: out::Ev) -> Vec<(String, Value)> {
        let i = self.index;
        match ev {
            out::Ev::Thinking => {
                self.thinking = true;
                self.content
                    .push(json!({"type": "thinking", "thinking": "", "signature": "q4"}));
                vec![(
                    "content_block_start".into(),
                    json!({"type": "content_block_start", "index": i,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                )]
            }
            out::Ev::Text => {
                self.thinking = false;
                self.content.push(json!({"type": "text", "text": ""}));
                vec![(
                    "content_block_start".into(),
                    json!({"type": "content_block_start", "index": i,
                    "content_block": {"type": "text", "text": ""}}),
                )]
            }
            out::Ev::Delta(s) => {
                let (k, f) = if self.thinking {
                    ("thinking_delta", "thinking")
                } else {
                    ("text_delta", "text")
                };
                if let Some(b) = self.content.last_mut() {
                    let cur = b[f].as_str().unwrap_or("").to_string();
                    b[f] = Value::String(cur + &s);
                }
                vec![(
                    "content_block_delta".into(),
                    json!({"type": "content_block_delta", "index": i,
                    "delta": {"type": k, f: s}}),
                )]
            }
            out::Ev::Stop => {
                let mut v = Vec::new();
                if self.thinking {
                    v.push((
                        "content_block_delta".into(),
                        json!({"type": "content_block_delta", "index": i,
                        "delta": {"type": "signature_delta", "signature": "q4"}}),
                    ));
                }
                v.push((
                    "content_block_stop".into(),
                    json!({"type": "content_block_stop", "index": i}),
                ));
                self.index += 1;
                self.thinking = false;
                v
            }
            out::Ev::Tool(id, name, input) => {
                self.content
                    .push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                self.index += 1;
                vec![
                    (
                        "content_block_start".into(),
                        json!({"type": "content_block_start", "index": i,
                        "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}),
                    ),
                    (
                        "content_block_delta".into(),
                        json!({"type": "content_block_delta", "index": i,
                        "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
                    ),
                    (
                        "content_block_stop".into(),
                        json!({"type": "content_block_stop", "index": i}),
                    ),
                ]
            }
        }
    }
}

pub fn stop_reason(stop: sched::Stop, tools: usize) -> &'static str {
    match stop {
        _ if tools > 0 => "tool_use",
        sched::Stop::MaxTokens => "max_tokens",
        _ => "end_turn",
    }
}
