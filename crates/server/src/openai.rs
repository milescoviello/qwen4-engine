//! OpenAI chat completions: requests as the chat template's input (the same Request the Messages API makes), and the
//! reply as chat.completion.chunk deltas (reasoning_content, content, tool_calls) or one chat.completion.

use q4tok::template::{Message, Role, ToolCall, IMAGE_MARK};
use serde_json::{json, Map, Value};

use crate::api::{self, Request};
use crate::{out, sched};

/// a content's text, an IMAGE_MARK where each image is (pushed to `images` as a data_url source)
fn text_of(v: &Value, images: &mut Vec<Value>) -> String {
    match v {
        Value::String(s) => api::clean(s),
        Value::Array(a) => api::join(
            &a.iter()
                .filter_map(|p| match p["type"].as_str() {
                    Some("text") => Some(api::clean(p["text"].as_str().unwrap_or(""))),
                    Some("image_url") => {
                        let url = p["image_url"]["url"].as_str().or(p["image_url"].as_str()).unwrap_or("");
                        images.push(json!({"type": "data_url", "url": url}));
                        Some(IMAGE_MARK.to_string())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>(),
        ),
        _ => String::new(),
    }
}

fn assistant(m: &Value) -> Result<Message, String> {
    let mut a = Message::new(
        Role::Assistant,
        text_of(&m["content"], &mut Vec::new()).replace(IMAGE_MARK, ""),
    );
    a.reasoning = m["reasoning_content"].as_str().unwrap_or_default().to_string();
    for c in m["tool_calls"].as_array().into_iter().flatten() {
        let f = &c["function"];
        let args = match &f["arguments"] {
            Value::String(s) if s.trim().is_empty() => Map::new(),
            Value::String(s) => serde_json::from_str::<Map<String, Value>>(s)
                .map_err(|e| format!("tool call arguments: an object in JSON is needed ({e})"))?,
            Value::Object(o) => o.clone(),
            _ => Map::new(),
        };
        a.tool_calls.push(ToolCall {
            id: c["id"].as_str().map(str::to_string),
            name: f["name"].as_str().unwrap_or_default().to_string(),
            arguments: args,
        });
    }
    Ok(a)
}

pub fn parse(body: &Value, seed: u64) -> Result<Request, String> {
    let (mut messages, mut images) = (Vec::new(), Vec::new());
    for (i, m) in body["messages"]
        .as_array()
        .ok_or("messages: an array is needed")?
        .iter()
        .enumerate()
    {
        match m["role"].as_str().ok_or("a message without a role")? {
            // a system message after the start is a user turn of its own, as in the Messages API
            "system" | "developer" if i == 0 => messages.push(Message::new(
                Role::System,
                text_of(&m["content"], &mut Vec::new()).replace(IMAGE_MARK, api::NO_IMAGES),
            )),
            "system" | "developer" | "user" => {
                messages.push(Message::new(Role::User, text_of(&m["content"], &mut images)))
            }
            "assistant" => messages.push(assistant(m)?),
            "tool" => {
                let mut t = Message::new(Role::Tool, text_of(&m["content"], &mut images));
                t.tool_call_id = m["tool_call_id"].as_str().map(str::to_string);
                messages.push(t);
            }
            r => return Err(format!("unknown role {r}")),
        }
    }
    let mut tools = Vec::new();
    let mut schemas = Map::new();
    for t in body["tools"].as_array().into_iter().flatten() {
        let f = &t["function"];
        let Some(name) = f["name"].as_str() else { continue };
        let schema = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        schemas.insert(name.to_string(), schema.clone());
        tools.push(json!({"type": "function", "function": {
            "name": name, "description": f["description"].as_str().unwrap_or(""), "parameters": schema}}));
    }
    if body["tool_choice"] == "none" {
        tools.clear();
    }
    let mut effort_of = body.clone();
    if body["chat_template_kwargs"]["enable_thinking"] == false {
        effort_of["reasoning_effort"] = json!("none");
    }
    Ok(Request {
        messages,
        tools,
        schemas,
        effort: api::effort(&effort_of),
        sampling: api::sampling(body, seed),
        max_tokens: body["max_completion_tokens"]
            .as_u64()
            .or(body["max_tokens"].as_u64())
            .unwrap_or(4096) as usize,
        stream: body["stream"].as_bool().unwrap_or(false),
        model: body["model"].as_str().unwrap_or("").to_string(),
        images,
    })
}

pub fn finish_reason(stop: sched::Stop, tools: usize) -> &'static str {
    match stop {
        _ if tools > 0 => "tool_calls",
        sched::Stop::MaxTokens => "length",
        _ => "stop",
    }
}

/// The reply as chat completion chunks; the whole message builds up alongside for a reply that is not streamed.
pub struct Chunks {
    id: String,
    model: String,
    created: u64,
    thinking: bool,
    content: String,
    reasoning: String,
    calls: Vec<Value>,
}

impl Chunks {
    pub fn new(id: String, model: String, created: u64) -> Chunks {
        Chunks {
            id,
            model,
            created,
            thinking: false,
            content: String::new(),
            reasoning: String::new(),
            calls: vec![],
        }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    }

    /// the first chunk: the reply's role
    pub fn start(&self) -> Value {
        self.chunk(json!({"role": "assistant", "content": ""}), None)
    }

    /// the chunk one parser event makes, if any
    pub fn event(&mut self, ev: out::Ev) -> Option<Value> {
        match ev {
            out::Ev::Thinking => self.thinking = true,
            out::Ev::Text | out::Ev::Stop => self.thinking = false,
            out::Ev::Delta(s) if self.thinking => {
                self.reasoning.push_str(&s);
                return Some(self.chunk(json!({"reasoning_content": s}), None));
            }
            out::Ev::Delta(s) => {
                self.content.push_str(&s);
                return Some(self.chunk(json!({"content": s}), None));
            }
            out::Ev::Tool(id, name, input) => {
                let call = json!({"id": id, "type": "function",
                                  "function": {"name": name, "arguments": input.to_string()}});
                let mut d = call.clone();
                d["index"] = json!(self.calls.len());
                self.calls.push(call);
                return Some(self.chunk(json!({"tool_calls": [d]}), None));
            }
        }
        None
    }

    /// the last chunks: the finish reason, then the usage and timings
    pub fn end(&self, finish: &str, usage: Value, timings: Value) -> [Value; 2] {
        let mut u = self.chunk(json!({}), None);
        u["choices"] = json!([]);
        (u["usage"], u["timings"]) = (usage, timings);
        [self.chunk(json!({}), Some(finish)), u]
    }

    /// the reply not streamed: one chat.completion
    pub fn whole(&self, finish: &str, usage: Value, timings: Value) -> Value {
        let mut m = json!({"role": "assistant", "content": self.content});
        if !self.reasoning.is_empty() {
            m["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            m["tool_calls"] = json!(self.calls);
        }
        json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
               "choices": [{"index": 0, "message": m, "finish_reason": finish}], "usage": usage, "timings": timings})
    }
}

/// usage in OpenAI's shape, the cached prompt tokens among the prompt's
pub fn usage(input: usize, cached: usize, output: usize) -> Value {
    json!({"prompt_tokens": input, "completion_tokens": output, "total_tokens": input + output,
           "prompt_tokens_details": {"cached_tokens": cached}})
}

/// llama.cpp's timings: the prompt read's time and the reply's rate
pub fn timings(input: usize, cached: usize, output: usize, prefill_s: f64, decode_s: f64) -> Value {
    json!({"prompt_n": input - cached, "prompt_ms": prefill_s * 1000.0, "predicted_n": output,
           "predicted_ms": decode_s * 1000.0,
           "predicted_per_second": if decode_s > 0.0 { output as f64 / decode_s } else { 0.0 }})
}

#[cfg(test)]
mod tests {
    use super::*;
    use q4tok::template::Effort;

    #[test]
    fn a_chat_request_reads_as_the_template_input() {
        let b = json!({"model": "m", "stream": true, "max_tokens": 50, "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": null, "reasoning_content": "r",
                 "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "42"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]});
        let r = parse(&b, 7).unwrap();
        assert_eq!(r.messages.len(), 4);
        assert_eq!(r.messages[0].role, Role::System);
        assert_eq!(r.messages[2].tool_calls[0].arguments["x"], 1);
        assert_eq!(r.messages[2].reasoning, "r");
        assert_eq!(r.messages[3].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(
            (r.tools.len(), r.effort, r.max_tokens, r.stream),
            (1, Effort::Off, 50, true)
        );
        let off = json!({"messages": [], "chat_template_kwargs": {"enable_thinking": false}});
        assert_eq!(parse(&off, 0).unwrap().effort, Effort::Off);
        assert!(parse(
            &json!({"messages": [{"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": "not json"}}]}]}),
            0
        )
        .is_err());
    }

    #[test]
    fn the_reply_streams_as_deltas_and_builds_up_whole() {
        let mut c = Chunks::new("id".into(), "m".into(), 1);
        assert!(c.event(out::Ev::Thinking).is_none());
        assert_eq!(
            c.event(out::Ev::Delta("hm".into())).unwrap()["choices"][0]["delta"]["reasoning_content"],
            "hm"
        );
        c.event(out::Ev::Stop);
        c.event(out::Ev::Text);
        assert_eq!(
            c.event(out::Ev::Delta("ok".into())).unwrap()["choices"][0]["delta"]["content"],
            "ok"
        );
        let t = c
            .event(out::Ev::Tool("c1".into(), "f".into(), json!({"x": 1})))
            .unwrap();
        assert_eq!(
            t["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{\"x\":1}"
        );
        let w = c.whole("tool_calls", usage(10, 4, 3), timings(10, 4, 3, 0.5, 1.0));
        let m = &w["choices"][0]["message"];
        assert_eq!(
            (m["content"].as_str(), m["reasoning_content"].as_str()),
            (Some("ok"), Some("hm"))
        );
        assert_eq!(w["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
        assert_eq!(w["timings"]["predicted_per_second"], 3.0);
        let [f, u] = c.end("stop", usage(1, 0, 1), json!({}));
        assert_eq!(
            (
                f["choices"][0]["finish_reason"].as_str(),
                u["choices"].as_array().map(Vec::len)
            ),
            (Some("stop"), Some(0))
        );
    }
}
