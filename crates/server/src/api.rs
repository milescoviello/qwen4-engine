use q4sys::Sampling;
use q4tok::template::{Effort, Message, Role, ToolCall, IMAGE_MARK};
use q4tok::Family;
use serde_json::{Map, Value};
use std::sync::LazyLock;

pub struct Request {
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub schemas: Map<String, Value>,
    pub effort: Effort,
    pub sampling: Sampling,
    pub max_tokens: usize,
    pub stream: bool,
    pub model: String,
    pub images: Vec<Value>,
}

pub const NO_IMAGES: &str = "[an image was attached here; this server cannot see images]";

pub fn clean(s: &str) -> String {
    s.replace(IMAGE_MARK, "")
}

/// Mistral 5's instruct tokenizer (mistral-common 1.13) puts nothing between a message's text chunks.
pub fn text_sep(f: Family) -> &'static str {
    if f == Family::Mistral5 {
        ""
    } else {
        "\n"
    }
}

/// No separator beside an image: the model's own preprocessor joins text and image chunks that way.
pub fn join(parts: &[String], sep: &str) -> String {
    let mut out = String::new();
    for (k, p) in parts.iter().enumerate() {
        let mark = |s: &String| s.starts_with(IMAGE_MARK);
        if k > 0 && !mark(p) && !mark(&parts[k - 1]) {
            out.push_str(sep);
        }
        out.push_str(p);
    }
    out
}

fn text_of(v: &Value, images: &mut Vec<Value>, sep: &str) -> String {
    match v {
        Value::String(s) => clean(s),
        Value::Array(a) => join(
            &a.iter()
                .filter_map(|b| match b["type"].as_str() {
                    Some("text") => Some(clean(b["text"].as_str().unwrap_or(""))),
                    Some("image") => {
                        images.push(b["source"].clone());
                        Some(IMAGE_MARK.to_string())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>(),
            sep,
        ),
        _ => String::new(),
    }
}

/// Claude Code's side requests, such as the session title, state an effort but leave thinking out: they get none.
pub fn effort(body: &Value) -> Effort {
    let stated = body["output_config"]["effort"].as_str();
    if body["thinking"]["type"] == "disabled" || (stated.is_some() && body["thinking"].is_null()) {
        return Effort::Off;
    }
    match stated.or_else(|| body["reasoning_effort"].as_str()) {
        Some("low") => Effort::Low,
        Some("max") | Some("xhigh") => Effort::XHigh,
        Some("off") | Some("none") => Effort::Off,
        _ => Effort::High,
    }
}

/// It holds a hash that differs between sessions and kinds of request: rendered, it would make every session's prompt
/// part at its first line.
const BILLING: &str = "x-anthropic-billing-header:";

fn system_of(v: &Value, sep: &str) -> String {
    let text = |v: &Value| text_of(v, &mut Vec::new(), sep).replace(IMAGE_MARK, NO_IMAGES);
    match v {
        Value::Array(a) => text(&Value::Array(
            a.iter()
                .filter(|b| !b["text"].as_str().is_some_and(|t| t.starts_with(BILLING)))
                .cloned()
                .collect(),
        )),
        Value::String(s) if s.starts_with(BILLING) => clean(s.split_once('\n').map_or("", |x| x.1)),
        _ => text(v),
    }
}

static DEFAULTS: LazyLock<(i32, f32, f32)> = LazyLock::new(|| {
    let var = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    (
        (var("Q4_TOP_K", 20.0) as i32).clamp(1, 32),
        var("Q4_TOP_P", 0.95).clamp(0.01, 1.0),
        var("Q4_MIN_P", 0.0).clamp(0.0, 1.0),
    )
});

pub fn sampling(body: &Value, seed: u64) -> Sampling {
    let (top_k, top_p, min_p) = *DEFAULTS;
    Sampling {
        temperature: body["temperature"].as_f64().unwrap_or(1.0) as f32,
        top_k: body["top_k"].as_i64().map_or(top_k, |k| k.clamp(1, 32) as i32),
        top_p: body["top_p"].as_f64().map_or(top_p, |p| p as f32),
        min_p: body["min_p"].as_f64().map_or(min_p, |p| p.clamp(0.0, 1.0) as f32),
        seed,
        think_end: -1,
        think_begin: -1,
        filler: [-1; 8],
        n_filler: 0,
        stop: [-1; 2],
        n_stop: 0,
    }
}

struct Tools {
    rendered: Vec<Value>,
    schemas: Map<String, Value>,
    deferred: Map<String, Value>,
}

/// Deferred tools enter the prompt only where a tool search names them: the cached start stays the same however many load.
fn tools_of(body: &Value) -> Tools {
    let mut t = Tools {
        rendered: Vec::new(),
        schemas: Map::new(),
        deferred: Map::new(),
    };
    for d in body["tools"].as_array().into_iter().flatten() {
        let (Some(name), Some(schema)) = (d["name"].as_str(), d.get("input_schema")) else {
            continue;
        };
        t.schemas.insert(name.to_string(), schema.clone());
        let f = serde_json::json!({"type": "function", "function": {
            "name": name, "description": d["description"].as_str().unwrap_or(""), "parameters": schema}});
        if d["defer_loading"] == true {
            t.deferred.insert(name.to_string(), f);
        } else {
            t.rendered.push(f);
        }
    }
    t
}

fn push_found(found: &mut Vec<String>, out: &mut Vec<Value>) {
    if !found.is_empty() {
        out.push(serde_json::json!({"type": "text", "text": format!("[{}]", found.join(", "))}));
        found.clear();
    }
}

fn with_references(content: &Value, deferred: &Map<String, Value>) -> Value {
    let Value::Array(blocks) = content else {
        return content.clone();
    };
    let (mut out, mut found) = (Vec::new(), Vec::new());
    for b in blocks {
        if b["type"] == "tool_reference" {
            if let Some(f) = b["tool_name"].as_str().and_then(|n| deferred.get(n)) {
                found.push(f.to_string());
            }
            continue;
        }
        push_found(&mut found, &mut out);
        out.push(b.clone());
    }
    push_found(&mut found, &mut out);
    Value::Array(out)
}

pub fn parse(body: &Value, seed: u64, family: Family) -> Result<Request, String> {
    let sep = text_sep(family);
    let tools = tools_of(body);
    let (mut messages, mut images) = (Vec::new(), Vec::new());
    let system = system_of(&body["system"], sep);
    if !system.is_empty() {
        messages.push(Message::new(Role::System, system));
    }
    for m in body["messages"].as_array().ok_or("messages: an array is needed")? {
        let role = m["role"].as_str().ok_or("a message without a role")?;
        let content = &m["content"];
        let blocks: Vec<Value> = match content {
            Value::String(s) => vec![serde_json::json!({"type": "text", "text": s})],
            Value::Array(a) => a.clone(),
            _ => return Err("message content: a string or blocks".into()),
        };
        match role {
            // the template takes a system message first only, and the prefix before a later one stays cached
            "system" => messages.push(Message::new(Role::User, text_of(content, &mut images, sep))),
            "user" => {
                let mut text = Vec::new();
                for b in &blocks {
                    match b["type"].as_str() {
                        Some("tool_result") => {
                            let content = with_references(&b["content"], &tools.deferred);
                            let mut t = Message::new(Role::Tool, text_of(&content, &mut images, sep));
                            t.tool_call_id = b["tool_use_id"].as_str().map(str::to_string);
                            messages.push(t);
                        }
                        Some("text") => text.push(clean(b["text"].as_str().unwrap_or(""))),
                        Some("image") => {
                            images.push(b["source"].clone());
                            text.push(IMAGE_MARK.to_string());
                        }
                        _ => {}
                    }
                }
                if !text.is_empty() {
                    messages.push(Message::new(Role::User, join(&text, sep)));
                }
            }
            "assistant" => {
                let mut a = Message::new(Role::Assistant, "");
                let mut text = Vec::new();
                for b in &blocks {
                    match b["type"].as_str() {
                        Some("thinking") => a.reasoning.push_str(b["thinking"].as_str().unwrap_or("")),
                        Some("text") => text.push(b["text"].as_str().unwrap_or("").to_string()),
                        Some("tool_use") => a.tool_calls.push(ToolCall {
                            id: b["id"].as_str().map(str::to_string),
                            name: b["name"].as_str().unwrap_or("").to_string(),
                            arguments: b["input"].as_object().cloned().unwrap_or_default(),
                        }),
                        _ => {}
                    }
                }
                a.content = text.join(sep);
                messages.push(a);
            }
            r => return Err(format!("unknown role {r}")),
        }
    }
    Ok(Request {
        messages,
        tools: tools.rendered,
        schemas: tools.schemas,
        effort: effort(body),
        sampling: sampling(body, seed),
        max_tokens: body["max_tokens"].as_u64().unwrap_or(4096) as usize,
        stream: body["stream"].as_bool().unwrap_or(false),
        model: body["model"].as_str().unwrap_or("").to_string(),
        images,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn images_become_marks_in_order() {
        let png =
            |d: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": d}});
        let body = json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "look\u{FFFC}"}, png("A"), {"type": "text", "text": "x"},
                                         {"type": "text", "text": "y"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [png("B")]}]}]});
        let r = parse(&body, 0, Family::Mistral5).unwrap();
        let m = IMAGE_MARK;
        assert_eq!(r.messages[0].content, format!("look{m}xy"));
        assert_eq!(r.messages[2].content, m.to_string());
        assert_eq!(
            r.images.iter().map(|s| s["data"].as_str().unwrap()).collect::<Vec<_>>(),
            ["A", "B"]
        );
    }

    #[test]
    fn text_blocks_join_as_each_family_reads_them() {
        let body = json!({"system": [{"type": "text", "text": "You are an agent."}, {"type": "text", "text": "Be brief."}],
            "messages": [
            {"role": "user", "content": [{"type": "text", "text": "<system-reminder>r</system-reminder>"},
                                         {"type": "text", "text": "list the files"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "first."}, {"type": "text", "text": "second."}]}]});
        let contents = |f| -> Vec<String> {
            parse(&body, 0, f)
                .unwrap()
                .messages
                .into_iter()
                .map(|m| m.content)
                .collect()
        };
        assert_eq!(
            contents(Family::Mistral5),
            [
                "You are an agent.Be brief.",
                "<system-reminder>r</system-reminder>list the files",
                "first.second."
            ]
        );
        assert_eq!(
            contents(Family::Qwen4),
            [
                "You are an agent.\nBe brief.",
                "<system-reminder>r</system-reminder>\nlist the files",
                "first.\nsecond."
            ]
        );
    }

    #[test]
    fn deferred_tools_load_where_a_tool_search_names_them() {
        let body = json!({"tools": [
            {"name": "Read", "input_schema": {"type": "object"}},
            {"name": "ToolSearch", "input_schema": {"type": "object"}},
            {"name": "TaskCreate", "description": "Create a task", "input_schema": {"type": "object"}, "defer_loading": true}],
            "messages": [
            {"role": "user", "content": "plan it"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "ToolSearch", "input": {"query": "tasks"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [
                {"type": "text", "text": "found:"},
                {"type": "tool_reference", "tool_name": "TaskCreate"},
                {"type": "tool_reference", "tool_name": "NotATool"}]}]}]});
        let r = parse(&body, 0, Family::Mistral5).unwrap();
        let names: Vec<_> = r
            .tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["Read", "ToolSearch"]);
        assert!(r.schemas.contains_key("TaskCreate"));
        let found = r.messages.last().unwrap().content.clone();
        assert!(found.starts_with("found:[{"), "{found}");
        assert!(
            found.contains(r#""name":"TaskCreate""#) && found.contains("Create a task"),
            "{found}"
        );
        assert!(!found.contains("NotATool"), "{found}");
    }

    #[test]
    fn billing_metadata_is_left_out() {
        let b = "x-anthropic-billing-header: cc_version=2.1.349.e5f; cc_entrypoint=cli;";
        let blocks = json!([{"type": "text", "text": b}, {"type": "text", "text": "You are an agent."}]);
        assert_eq!(system_of(&blocks, "\n"), "You are an agent.");
        assert_eq!(
            system_of(&json!(format!("{b}\nYou are an agent.")), "\n"),
            "You are an agent."
        );
        assert_eq!(system_of(&json!("You are an agent."), "\n"), "You are an agent.");
    }

    #[test]
    fn effort_follows_the_client() {
        assert_eq!(
            effort(&json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})),
            Effort::High
        );
        assert_eq!(
            effort(&json!({"output_config": {"effort": "high", "format": {}}})),
            Effort::Off
        );
        assert_eq!(
            effort(&json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}})),
            Effort::Off
        );
        assert_eq!(effort(&json!({})), Effort::High);
        assert_eq!(effort(&json!({"reasoning_effort": "low"})), Effort::Low);
        assert_eq!(
            effort(&json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "max"}})),
            Effort::XHigh
        );
    }
}
