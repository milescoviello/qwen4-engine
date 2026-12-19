//! The chat templates (Qwen4's, the GGUF's tokenizer.chat_template; Mistral 5's, as mistral-common's tokenizer v15
//! lays a request out), rendered to tokens: the structure as control tokens, each run of text between two of them
//! tokenized whole, message text never read as control tokens.

use serde_json::Value;

use crate::{Error, Family, Tokenizer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Map<String, Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    /// an assistant reply as the model generated it, its end token last: the Mistral 5 template renders it as is
    pub raw: Option<Vec<u32>>,
    /// the images IMAGE_MARK stands for in `content`, in order (Mistral 5)
    pub images: Vec<ImageTokens>,
}

/// Where an image is in a message's content (one char per image; client text has it taken out).
pub const IMAGE_MARK: char = '\u{FFFC}';

/// An image's token grid and the id its [IMG] tokens take (negative: the engine reads the image's rows for them; as
/// u32 in the rendered ids, the server's i32 cast gives it back).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageTokens {
    pub cols: u32,
    pub rows: u32,
    pub id: i32,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message {
            role,
            content: content.into(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            raw: None,
            images: Vec::new(),
        }
    }
}

/// JSON as Python's json.dumps(ensure_ascii=False) writes it (the template's tojson): ", " and ": " separators.
pub fn py_json(v: &Value) -> String {
    let mut s = String::new();
    write_json(v, &mut s);
    s
}

fn write_str(t: &str, s: &mut String) {
    s.push('"');
    for c in t.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{8}' => s.push_str("\\b"),
            '\u{c}' => s.push_str("\\f"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
}

fn write_json(v: &Value, s: &mut String) {
    match v {
        Value::Null => s.push_str("null"),
        Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => s.push_str(&i.to_string()),
            (_, Some(u), _) => s.push_str(&u.to_string()),
            (_, _, Some(f)) if f.fract() == 0.0 && f.abs() < 1e16 => s.push_str(&format!("{f:.1}")),
            (_, _, Some(f)) => s.push_str(&f.to_string()),
            _ => s.push_str(&n.to_string()),
        },
        Value::String(t) => write_str(t, s),
        Value::Array(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                write_json(x, s);
            }
            s.push(']');
        }
        Value::Object(o) => {
            s.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                write_str(k, s);
                s.push_str(": ");
                write_json(x, s);
            }
            s.push('}');
        }
    }
}

enum Piece {
    Special(&'static str),
    Text(String),
    Ids(Vec<u32>),
}

struct Out<'a> {
    tok: &'a Tokenizer,
    pieces: Vec<Piece>,
}

impl Out<'_> {
    fn sp(&mut self, t: &'static str) {
        self.pieces.push(Piece::Special(t));
    }
    fn tx(&mut self, t: &str) {
        if let Some(Piece::Text(s)) = self.pieces.last_mut() {
            s.push_str(t);
        } else {
            self.pieces.push(Piece::Text(t.to_string()));
        }
    }
    fn ids(&mut self, v: Vec<u32>) {
        self.pieces.push(Piece::Ids(v));
    }
    // a message's text with its images in place: per row, an [IMG] a cell then [IMG_BREAK]; the last one [IMG_END]
    fn content(&mut self, text: &str, images: &[ImageTokens]) -> Result<(), Error> {
        let mut parts = text.split(IMAGE_MARK);
        self.tx(parts.next().unwrap_or(""));
        let (mut seen, mut ids) = (0, None);
        for part in parts {
            let im = images
                .get(seen)
                .ok_or_else(|| Error("an image mark without its image".into()))?;
            seen += 1;
            let (brk, end) = *ids.get_or_insert(self.image_ids()?);
            let mut v = Vec::with_capacity(((im.cols + 1) * im.rows) as usize);
            for _ in 0..im.rows {
                v.extend(std::iter::repeat_n(im.id as u32, im.cols as usize));
                v.push(brk);
            }
            *v.last_mut().ok_or_else(|| Error("an image of no cells".into()))? = end;
            self.ids(v);
            self.tx(part);
        }
        if seen != images.len() {
            return Err(Error(format!("{} images for {seen} image marks", images.len())));
        }
        Ok(())
    }
    fn image_ids(&self) -> Result<(u32, u32), Error> {
        let id = |t: &str| self.tok.id(t).ok_or_else(|| Error(format!("no token {t}")));
        Ok((id("[IMG_BREAK]")?, id("[IMG_END]")?))
    }
    fn tokens(self) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        for p in self.pieces {
            match p {
                Piece::Special(t) => out.push(self.tok.id(t).ok_or_else(|| Error(format!("no token {t}")))?),
                Piece::Text(t) => out.extend(self.tok.encode_cached(&t)),
                Piece::Ids(v) => out.extend(v),
            }
        }
        Ok(out)
    }
}

/// Where a reasoning's loop starts (its length when there is none), by the engine's loop guard's rule (`loop_stuck` in
/// core/src/sample.hpp, which ends a reasoning there): the first point where the last STUCK_WINDOW tokens hold fewer than
/// STUCK_DISTINCT distinct tokens, at least half of them end a STUCK_GRAM-token phrase said earlier in the window, and at
/// least STUCK_SAID of them are in sentences or lines (ending at a token `brk` marks) said whole earlier in it; and so
/// did the window STUCK_HOLD tokens before. Counting, tables and code use few tokens and repeat phrases too, but their
/// lines change: they are kept. An earlier reply's loop left in the prompt primes more: in real agent sessions 0.3% of
/// reasoning blocks loop with no loop earlier in the conversation, 14% after one, 40% or more after two.
pub fn loop_start(ids: &[u32], brk: impl Fn(u32) -> bool) -> usize {
    const STUCK_WINDOW: usize = 256;
    const STUCK_DISTINCT: usize = 40;
    const STUCK_HOLD: usize = 64;
    const STUCK_GRAM: usize = 4;
    const STUCK_SAID: usize = 64;
    let n = ids.len();
    if n < STUCK_WINDOW + STUCK_HOLD {
        return n;
    }
    // under[e]: the window ending at e holds fewer than STUCK_DISTINCT distinct tokens (the cheap test, kept running)
    let mut count = std::collections::HashMap::<u32, u32>::new();
    let mut under = vec![false; n + 1];
    for e in 0..n {
        *count.entry(ids[e]).or_insert(0) += 1;
        if e >= STUCK_WINDOW {
            let c = count.get_mut(&ids[e - STUCK_WINDOW]).unwrap();
            *c -= 1;
            if *c == 0 {
                count.remove(&ids[e - STUCK_WINDOW]);
            }
        }
        under[e + 1] = e + 1 >= STUCK_WINDOW && count.len() < STUCK_DISTINCT;
    }
    let said_again = |end: usize| {
        let w = &ids[end - STUCK_WINDOW..end];
        let mut seen = std::collections::HashSet::new();
        let again = (STUCK_GRAM - 1..w.len())
            .filter(|&i| !seen.insert(&w[i + 1 - STUCK_GRAM..=i]))
            .count();
        if 2 * again < STUCK_WINDOW {
            return false;
        }
        let mut seen = std::collections::HashSet::new();
        let (mut said, mut s0) = (0, 0);
        for i in 0..w.len() {
            if brk(w[i]) {
                if !seen.insert(&w[s0..=i]) {
                    said += i + 1 - s0;
                }
                s0 = i + 1;
            }
        }
        said >= STUCK_SAID
    };
    (STUCK_WINDOW + STUCK_HOLD..=n)
        .find(|&e| under[e] && under[e - STUCK_HOLD] && said_again(e) && said_again(e - STUCK_HOLD))
        .map_or(n, |e| e - STUCK_WINDOW - STUCK_HOLD)
}

fn tools_block(o: &mut Out, tools: &[Value]) {
    o.tx("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function \
          signatures within <tools></tools> XML tags:\n<tools>\n");
    for t in tools {
        let wrapped = if t.get("type").and_then(Value::as_str) == Some("function") && t.get("function").is_some() {
            t.clone()
        } else if let Some(f) = t.get("function") {
            serde_json::json!({"type": "function", "function": f})
        } else {
            serde_json::json!({"type": "function", "function": t})
        };
        o.tx(&py_json(&wrapped));
        o.tx("\n");
    }
    o.tx("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    o.sp("<tool_call>");
    o.tx("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    o.sp("</tool_call>");
}

fn tool_calls(o: &mut Out, calls: &[ToolCall]) {
    for c in calls {
        o.sp("<tool_call>");
        o.tx(&format!("\n<function={}>\n", c.name));
        for (k, v) in &c.arguments {
            o.tx(&format!("<parameter={k}>\n"));
            match v {
                Value::String(s) => o.tx(s),
                v => o.tx(&py_json(v)),
            }
            o.tx("\n</parameter>\n");
        }
        o.tx("</function>\n");
        o.sp("</tool_call>");
    }
}

// tool results after an assistant turn, in the order of that turn's calls when every result names one of them
fn ordered(messages: &[Message]) -> Vec<&Message> {
    let mut out = Vec::new();
    let mut calls: Vec<String> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        if m.role != Role::Tool {
            if m.role == Role::Assistant {
                calls = m.tool_calls.iter().filter_map(|c| c.id.clone()).collect();
            }
            out.push(m);
            i += 1;
            continue;
        }
        let mut run: Vec<&Message> = Vec::new();
        while i < messages.len() && messages[i].role == Role::Tool {
            run.push(&messages[i]);
            i += 1;
        }
        let pos = |m: &Message| {
            m.tool_call_id
                .as_ref()
                .and_then(|id| calls.iter().position(|c| c == id))
        };
        if run.iter().all(|m| pos(m).is_some()) {
            run.sort_by_key(|m| pos(m));
        }
        out.extend(run);
    }
    out
}

/// The prompt for `messages` (after the template's own system block: effort, then the tools), ending with the
/// assistant's turn opened when `generate`; with `trim_loops`, an earlier reply's reasoning only up to where it went
/// round a loop (loop_start).
pub fn render(
    tok: &Tokenizer,
    messages: &[Message],
    tools: &[Value],
    effort: Effort,
    generate: bool,
    trim_loops: bool,
) -> Result<Vec<u32>, Error> {
    if tok.family == Family::Mistral5 {
        if trim_loops {
            return Err(Error("the loop guard is not implemented for Mistral 5".into()));
        }
        return render_mistral5(tok, messages, tools, effort);
    }
    let mut o = Out {
        tok,
        pieces: Vec::new(),
    };
    o.sp("<|im_start|>");
    o.tx(&format!("system\nReasoning effort is set to {}.", effort.name()));
    if !tools.is_empty() {
        tools_block(&mut o, tools);
    }
    o.sp("<|im_end|>");
    o.tx("\n");
    for m in ordered(messages) {
        match m.role {
            Role::System | Role::User => {
                o.sp("<|im_start|>");
                o.tx(if m.role == Role::System { "system\n" } else { "user\n" });
                o.tx(&m.content);
                o.sp("<|im_end|>");
                o.tx("\n");
            }
            Role::Assistant => {
                let reasoning = m.reasoning.trim();
                o.sp("<|im_start|>");
                o.tx("assistant\n");
                o.sp("<think>");
                if trim_loops {
                    o.ids(tok.encode_loop_trimmed(reasoning));
                } else if !(effort == Effort::Off && reasoning.is_empty()) {
                    o.tx(reasoning);
                }
                o.sp("</think>");
                o.tx(m.content.trim());
                tool_calls(&mut o, &m.tool_calls);
                o.sp("<|im_end|>");
                o.tx("\n");
            }
            Role::Tool => {
                o.sp("<|im_start|>");
                o.tx("tool\n");
                o.tx(&m.content);
                o.tx("\n");
                o.sp("<|im_end|>");
                o.tx("\n");
            }
        }
    }
    if generate {
        o.sp("<|im_start|>");
        o.tx("assistant\n");
        o.sp("<think>");
        if effort == Effort::Off {
            o.sp("</think>");
        }
    }
    o.tokens()
}

/// Mistral 5's request (mistral-common, tokenizer v15): <s>, system prompts where they are, the tools and the model
/// settings before the first user message, [INST] user [/INST], an assistant's [THINK] reasoning [/THINK], text and
/// [TOOL_CALLS] name [ARGS] arguments closed by </s>, [TOOL_RESULTS] result [/TOOL_RESULTS]; the model's turn needs no
/// opening token.
fn render_mistral5(tok: &Tokenizer, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Vec<u32>, Error> {
    let level = match effort {
        Effort::Off | Effort::Low => "low",
        Effort::High => "high",
        Effort::XHigh => "max",
    };
    let settings = |o: &mut Out| {
        if !tools.is_empty() {
            o.sp("[AVAILABLE_TOOLS]");
            o.tx(&py_json(&Value::Array(tools.to_vec())));
            o.sp("[/AVAILABLE_TOOLS]");
        }
        o.sp("[MODEL_SETTINGS]");
        o.tx(&format!("{{\"reasoning_effort\": \"{level}\"}}"));
        o.sp("[/MODEL_SETTINGS]");
    };
    let mut o = Out {
        tok,
        pieces: Vec::new(),
    };
    o.sp("<s>");
    let mut set = false;
    for m in ordered(messages) {
        match m.role {
            Role::System => {
                o.sp("[SYSTEM_PROMPT]");
                o.tx(&m.content);
                o.sp("[/SYSTEM_PROMPT]");
            }
            Role::User => {
                if !set {
                    settings(&mut o);
                    set = true;
                }
                o.sp("[INST]");
                o.content(&m.content, &m.images)?;
                o.sp("[/INST]");
            }
            Role::Assistant => {
                if let Some(raw) = &m.raw {
                    o.ids(raw.clone());
                    continue;
                }
                if !m.reasoning.is_empty() {
                    o.sp("[THINK]");
                    o.tx(&m.reasoning);
                    o.sp("[/THINK]");
                }
                o.tx(m.content.trim_end_matches(' '));
                for c in &m.tool_calls {
                    o.sp("[TOOL_CALLS]");
                    o.tx(&c.name);
                    o.sp("[ARGS]");
                    o.tx(&py_json(&Value::Object(c.arguments.clone())));
                }
                o.sp("</s>");
            }
            Role::Tool => {
                o.sp("[TOOL_RESULTS]");
                o.content(&m.content, &m.images)?;
                o.sp("[/TOOL_RESULTS]");
            }
        }
    }
    if !set {
        settings(&mut o);
    }
    o.tokens()
}
