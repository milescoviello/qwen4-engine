//! The model's output as Anthropic content blocks: thinking up to the reasoning's end token, then text, with each tool
//! call a tool_use block: Qwen4's <tool_call>...</tool_call> (parameters typed by the tool's input schema), or Mistral
//! 5's [TOOL_CALLS] name [ARGS] JSON, which runs to the next call or the end token. Muse Glimmer writes messages,
//! <|start|>assistant to=RECIPIENT<|message|>...<|eom|>: to self its reasoning, to commentary or the user text, to a
//! tool an <atem:function_calls> block (parameters typed as Qwen4's); its turn ends with <|eot|>.

use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq)]
pub enum Ev {
    /// a block opens: thinking, text, or a whole tool call (id, name, input)
    Thinking,
    Text,
    Tool(String, String, Value),
    /// more text for the open thinking or text block
    Delta(String),
    /// the open block closes
    Stop,
}

/// The structural tokens the parser reacts to.
#[derive(Clone, Copy)]
pub struct Marks {
    /// the token that opens a reasoning the model starts itself (Mistral 5); None: the prompt opens it
    pub think_begin: Option<u32>,
    pub think_end: u32,
    pub call: u32,
    /// None: a call ends at the next call or the end token
    pub call_end: Option<u32>,
    /// the token between a call's name and its JSON arguments (Mistral 5); None: Qwen4's XML-like call
    pub args: Option<u32>,
    pub eos: u32,
    /// Muse Glimmer's message tokens; None for the other families
    pub muse: Option<MuseMarks>,
}

#[derive(Clone, Copy)]
pub struct MuseMarks {
    pub start: u32,
    pub message: u32,
    pub eom: u32,
}

#[derive(PartialEq)]
enum Mode {
    Thinking,
    Text,
    Call,
    /// a Muse message's header, to its <|message|>
    Header,
}

pub struct Parser {
    marks: Marks,
    mode: Mode,
    open: bool,
    pending: Vec<u8>,
    call: Vec<u8>,
    header: Vec<u8>,
    recipient: String,
    started_text: bool,
    pub tools: usize,
    schemas: Map<String, Value>,
    next_id: u64,
}

/// The longest valid UTF-8 prefix of b, taken out of it.
fn take_utf8(b: &mut Vec<u8>) -> String {
    let n = match std::str::from_utf8(b) {
        Ok(_) => b.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(e) => e.valid_up_to() + e.error_len().unwrap_or(1),
    };
    let s = String::from_utf8_lossy(&b[..n]).into_owned();
    b.drain(..n);
    s
}

impl Parser {
    /// thinking: the prompt opened a <think> block; schemas: tool name -> its input schema.
    pub fn new(marks: Marks, thinking: bool, schemas: Map<String, Value>, seed: u64) -> Parser {
        Parser {
            marks,
            mode: if marks.muse.is_some() {
                Mode::Header
            } else if thinking {
                Mode::Thinking
            } else {
                Mode::Text
            },
            open: false,
            pending: Vec::new(),
            call: Vec::new(),
            header: Vec::new(),
            recipient: String::new(),
            started_text: false,
            tools: 0,
            schemas,
            next_id: seed,
        }
    }

    fn open(&mut self, out: &mut Vec<Ev>) {
        if !self.open {
            out.push(if self.mode == Mode::Thinking {
                Ev::Thinking
            } else {
                Ev::Text
            });
            self.open = true;
        }
    }
    fn close(&mut self, out: &mut Vec<Ev>) {
        let rest = take_utf8(&mut self.pending);
        if !rest.is_empty() && self.open {
            out.push(Ev::Delta(rest));
        }
        if self.open {
            out.push(Ev::Stop);
            self.open = false;
        }
    }

    fn text(&mut self, bytes: &[u8], out: &mut Vec<Ev>) {
        self.pending.extend_from_slice(bytes);
        if self.mode == Mode::Text && !self.started_text {
            // the reply's leading whitespace (the template trims it when the turn comes back)
            let lead = self.pending.iter().take_while(|b| b.is_ascii_whitespace()).count();
            self.pending.drain(..lead);
            if self.pending.is_empty() {
                return;
            }
            self.started_text = true;
        }
        let s = take_utf8(&mut self.pending);
        if !s.is_empty() {
            self.open(out);
            out.push(Ev::Delta(s));
        }
    }

    // the open Muse message ends: its block closes, a call becomes its tool_use block
    fn end_message(&mut self, out: &mut Vec<Ev>) {
        match self.mode {
            Mode::Thinking | Mode::Text => self.close(out),
            Mode::Call => self.end_call(out),
            Mode::Header => {}
        }
        self.mode = Mode::Header;
        self.header.clear();
    }

    fn push_muse(&mut self, tok: u32, bytes: &[u8], mm: MuseMarks, out: &mut Vec<Ev>) -> bool {
        if tok == self.marks.eos {
            self.end_message(out);
            return true;
        }
        if tok == mm.start || tok == mm.eom {
            self.end_message(out);
            return false;
        }
        match self.mode {
            Mode::Header if tok == mm.message => {
                let h = String::from_utf8_lossy(&self.header).into_owned();
                let to = h.split_once("to=").map_or("", |(_, r)| r.trim()).to_string();
                self.header.clear();
                self.started_text = false;
                self.mode = match to.as_str() {
                    "self" => Mode::Thinking,
                    "" | "user" | "commentary" => Mode::Text,
                    _ => {
                        self.call.clear();
                        Mode::Call
                    }
                };
                self.recipient = to;
            }
            Mode::Header => self.header.extend_from_slice(bytes),
            Mode::Call => self.call.extend_from_slice(bytes),
            _ => self.text(bytes, out),
        }
        false
    }

    /// One token (with its bytes); true when it ends the turn.
    pub fn push(&mut self, tok: u32, bytes: &[u8], out: &mut Vec<Ev>) -> bool {
        let m = self.marks;
        if let Some(mm) = m.muse {
            return self.push_muse(tok, bytes, mm, out);
        }
        if tok == m.eos {
            if self.mode != Mode::Call {
                self.close(out);
            } else if m.call_end.is_none() {
                self.end_call(out);
            }
            return true;
        }
        match self.mode {
            Mode::Text if Some(tok) == m.think_begin && !self.started_text && !self.open => {
                self.mode = Mode::Thinking;
            }
            Mode::Call if tok == m.call && m.call_end.is_none() => {
                self.end_call(out);
                self.mode = Mode::Call;
                self.call.clear();
            }
            Mode::Thinking if tok == m.think_end => {
                self.close(out);
                self.mode = Mode::Text;
            }
            Mode::Text if tok == m.call => {
                self.close(out);
                self.mode = Mode::Call;
                self.call.clear();
            }
            Mode::Call if Some(tok) == m.call_end => self.end_call(out),
            Mode::Call => self.call.extend_from_slice(bytes),
            _ => self.text(bytes, out),
        }
        false
    }

    // the call read so far as a tool_use block, or as the text the model wrote when it does not parse
    fn end_call(&mut self, out: &mut Vec<Ev>) {
        let text = String::from_utf8_lossy(&self.call).into_owned();
        self.mode = Mode::Text;
        let call = if self.marks.muse.is_some() {
            self.parse_atem(&text)
        } else if self.marks.args.is_some() {
            Self::parse_json_call(&text)
        } else {
            self.parse_call(&text)
        };
        if let Some((name, input)) = call {
            self.next_id = self
                .next_id
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push(Ev::Tool(format!("toolu_{:016x}", self.next_id), name, input));
            self.tools += 1;
        } else {
            self.open(out);
            out.push(Ev::Delta(if self.marks.muse.is_some() {
                format!("to={}: {text}", self.recipient)
            } else if self.marks.args.is_some() {
                format!("[TOOL_CALLS]{text}")
            } else {
                format!("<tool_call>{text}</tool_call>")
            }));
            self.close(out);
        }
        // whitespace between calls is not a text block of its own
        self.started_text = false;
    }

    /// Closes what is open (the turn ended without the end token); a call that runs to the end token ends here too.
    pub fn finish(&mut self, out: &mut Vec<Ev>) {
        if self.marks.muse.is_some() {
            self.end_message(out);
            return;
        }
        if self.mode != Mode::Call {
            self.close(out);
        } else if self.marks.call_end.is_none() {
            self.end_call(out);
        }
    }

    // "NAME[ARGS]{...}": the name and its JSON object of arguments
    fn parse_json_call(t: &str) -> Option<(String, Value)> {
        let (name, args) = t.split_once("[ARGS]")?;
        let input: Value = serde_json::from_str(args.trim()).ok()?;
        input.is_object().then(|| (name.trim().to_string(), input))
    }

    // a parameter's value: as written for a string parameter, else the JSON it holds (a string when it holds none)
    fn typed(&self, name: &str, key: &str, raw: &str) -> Value {
        let typ = self
            .schemas
            .get(name)
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.get(key))
            .and_then(|s| s.get("type"))
            .and_then(Value::as_str);
        if typ == Some("string") {
            Value::String(raw.to_string())
        } else {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
    }

    // "<atem:function_calls>\n<atem:invoke name=\"NAME\">\n<atem:parameter name=\"P\">VALUE</atem:parameter>\n...
    // </atem:invoke>\n</atem:function_calls>" (names as HTML attributes). The tool is the invoke tag's last name="..."
    // or, when the model garbled that tag (seen: `name name="Bash"`, `name actions="Agent"`), the message's recipient.
    fn parse_atem(&self, t: &str) -> Option<(String, Value)> {
        let unattr = |s: &str| {
            s.replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&")
        };
        const PARAM: &str = "<atem:parameter name=\"";
        const PEND: &str = "</atem:parameter>";
        let a = t.find("<atem:invoke")?;
        let b = a + t[a..].find('>')?;
        let tag = &t[a..b];
        let name = match tag.rfind("name=\"") {
            Some(n) => {
                let v = &tag[n + 6..];
                unattr(&v[..v.find('"')?])
            }
            None => self.recipient.clone(),
        };
        if name.is_empty() {
            return None;
        }
        let mut input = Map::new();
        let mut rest = &t[b..];
        while let Some(p) = rest.find(PARAM) {
            let k0 = p + PARAM.len();
            let k1 = k0 + rest[k0..].find('"')?;
            let key = unattr(&rest[k0..k1]);
            let body = &rest[k1..];
            let body = &body[body.find('>')? + 1..];
            let end = body.find(PEND)?;
            input.insert(key.clone(), self.typed(&name, &key, &body[..end]));
            rest = &body[end + PEND.len()..];
        }
        t[b..]
            .contains("</atem:invoke>")
            .then_some((name, Value::Object(input)))
    }

    // "\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n"
    fn parse_call(&self, t: &str) -> Option<(String, Value)> {
        let a = t.find("<function=")? + 10;
        let b = a + t[a..].find('>')?;
        let name = t[a..b].trim().to_string();
        let mut input = Map::new();
        let mut rest = &t[b + 1..];
        while let Some(p) = rest.find("<parameter=") {
            let k0 = p + 11;
            let k1 = k0 + rest[k0..].find('>')?;
            let key = rest[k0..k1].trim().to_string();
            let body = &rest[k1 + 1..];
            let end = body.find("</parameter>")?;
            let raw = body[..end].strip_prefix('\n').unwrap_or(&body[..end]);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            let v = self.typed(&name, &key, raw);
            input.insert(key, v);
            rest = &body[end + 12..];
        }
        Some((name, Value::Object(input)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: Marks = Marks {
        think_begin: None,
        think_end: 1,
        call: 2,
        call_end: Some(3),
        args: None,
        eos: 4,
        muse: None,
    };
    // Mistral 5: [THINK] 5 opens the reasoning, [TOOL_CALLS] 2 each call, [ARGS] 6 its arguments
    const MISTRAL: Marks = Marks {
        think_begin: Some(5),
        think_end: 1,
        call: 2,
        call_end: None,
        args: Some(6),
        eos: 4,
        muse: None,
    };
    // Muse: <|start|> 20, <|message|> 21, <|eom|> 22, <|eot|> 4
    const MUSE: Marks = Marks {
        think_begin: None,
        think_end: 22,
        call: 20,
        call_end: None,
        args: None,
        eos: 4,
        muse: Some(MuseMarks {
            start: 20,
            message: 21,
            eom: 22,
        }),
    };

    #[test]
    fn muse_reasoning_commentary_and_a_call() {
        let schema =
            serde_json::json!({"Bash": {"properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}});
        let mut p = Parser::new(MUSE, true, schema.as_object().unwrap().clone(), 3);
        let out = run(
            &mut p,
            &[
                (9, " to=self"),
                (21, ""),
                (9, "need ls"),
                (22, ""),
                (20, ""),
                (9, "assistant to=commentary"),
                (21, ""),
                (9, "Listing."),
                (22, ""),
                (20, ""),
                (9, "assistant to=Bash"),
                (21, ""),
                (
                    9,
                    "<atem:function_calls>\n<atem:invoke name=\"Bash\">\n<atem:parameter name=\"command\">ls -la",
                ),
                (
                    9,
                    "</atem:parameter>\n<atem:parameter name=\"timeout\">5</atem:parameter>\n</atem:invoke>\n",
                ),
                (9, "</atem:function_calls>"),
                (4, ""),
            ],
        );
        assert_eq!(out[0], Ev::Thinking);
        assert_eq!(out[1], Ev::Delta("need ls".into()));
        assert_eq!(out[2], Ev::Stop);
        assert_eq!(out[3], Ev::Text);
        assert_eq!(out[4], Ev::Delta("Listing.".into()));
        assert_eq!(out[5], Ev::Stop);
        match &out[6] {
            Ev::Tool(_, name, input) => {
                assert_eq!(name, "Bash");
                assert_eq!(input, &serde_json::json!({"command": "ls -la", "timeout": 5}));
            }
            e => panic!("not a tool call: {e:?}"),
        }
        assert_eq!((out.len(), p.tools), (7, 1));
    }

    #[test]
    fn muse_garbled_invoke_tag() {
        let mut p = Parser::new(MUSE, true, Map::new(), 3);
        let out = run(
            &mut p,
            &[
                (9, " to=Bash"),
                (21, ""),
                (9, "<atem:function_calls>\n<atem:invoke name name=\"Bash\">\n"),
                (
                    9,
                    "<atem:parameter name=\"command\">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                ),
                (22, ""),
                (20, ""),
                (9, "assistant to=Agent"),
                (21, ""),
                (9, "<atem:function_calls>\n<atem:invoke name actions=\"Agent\">\n"),
                (
                    9,
                    "<atem:parameter name=\"prompt\">go</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                ),
                (4, ""),
            ],
        );
        assert!(
            matches!(&out[0], Ev::Tool(_, n, v) if n == "Bash" && v["command"] == "ls"),
            "{out:?}"
        );
        assert!(
            matches!(&out[1], Ev::Tool(_, n, v) if n == "Agent" && v["prompt"] == "go"),
            "{out:?}"
        );
        assert_eq!(p.tools, 2);
    }

    #[test]
    fn muse_answer_to_user() {
        let mut p = Parser::new(MUSE, true, Map::new(), 3);
        let out = run(&mut p, &[(9, " to=user"), (21, ""), (9, "Hi."), (4, "")]);
        assert_eq!(out, vec![Ev::Text, Ev::Delta("Hi.".into()), Ev::Stop]);
    }

    #[test]
    fn mistral_reasoning_text_and_two_calls() {
        let mut p = Parser::new(MISTRAL, false, Map::new(), 3);
        let out = run(
            &mut p,
            &[
                (5, "[THINK]"),
                (10, "need ls"),
                (1, "[/THINK]"),
                (11, "Sure."),
                (2, "[TOOL_CALLS]"),
                (12, "Bash"),
                (6, "[ARGS]"),
                (13, "{\"command\": \"ls\"}"),
                (2, "[TOOL_CALLS]"),
                (12, "Read"),
                (6, "[ARGS]"),
                (13, "{\"file_path\": \"/a\"}"),
                (4, ""),
            ],
        );
        assert_eq!(out[0], Ev::Thinking);
        assert_eq!(out[1], Ev::Delta("need ls".into()));
        assert_eq!(out[2], Ev::Stop);
        assert_eq!(out[3], Ev::Text);
        assert_eq!(out[4], Ev::Delta("Sure.".into()));
        assert_eq!(out[5], Ev::Stop);
        assert!(matches!(&out[6], Ev::Tool(_, n, v) if n == "Bash" && v["command"] == "ls"));
        assert!(matches!(&out[7], Ev::Tool(_, n, v) if n == "Read" && v["file_path"] == "/a"));
        assert_eq!(p.tools, 2);
    }

    #[test]
    fn mistral_call_cut_short_stays_text() {
        let mut p = Parser::new(MISTRAL, false, Map::new(), 3);
        let mut out = run(
            &mut p,
            &[(2, "[TOOL_CALLS]"), (12, "Bash"), (6, "[ARGS]"), (13, "{\"comm")],
        );
        p.finish(&mut out);
        assert_eq!(out[1], Ev::Delta("[TOOL_CALLS]Bash[ARGS]{\"comm".into()));
    }

    fn run(p: &mut Parser, toks: &[(u32, &str)]) -> Vec<Ev> {
        let mut out = Vec::new();
        for (t, b) in toks {
            if p.push(*t, b.as_bytes(), &mut out) {
                break;
            }
        }
        p.finish(&mut out);
        out
    }

    #[test]
    fn thinking_text_and_a_tool_call() {
        let schema =
            serde_json::json!({"run": {"properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}});
        let mut p = Parser::new(M, true, schema.as_object().unwrap().clone(), 7);
        let out = run(
            &mut p,
            &[
                (9, "Let me"),
                (9, " look."),
                (1, ""),
                (9, "\n\n"),
                (9, "Sure."),
                (2, ""),
                (9, "\n<function=run>\n<parameter=command>\nls -la\n</parameter>\n"),
                (9, "<parameter=timeout>\n5\n</parameter>\n</function>\n"),
                (3, ""),
                (4, ""),
            ],
        );
        assert_eq!(out[0], Ev::Thinking);
        assert_eq!(out[1], Ev::Delta("Let me".into()));
        assert_eq!(out[3], Ev::Stop);
        assert_eq!(out[4], Ev::Text);
        assert_eq!(out[5], Ev::Delta("Sure.".into()));
        assert_eq!(out[6], Ev::Stop);
        match &out[7] {
            Ev::Tool(_, name, input) => {
                assert_eq!(name, "run");
                assert_eq!(input, &serde_json::json!({"command": "ls -la", "timeout": 5}));
            }
            e => panic!("not a tool call: {e:?}"),
        }
        assert_eq!(p.tools, 1);
    }

    #[test]
    fn calls_in_a_row_and_a_broken_one() {
        let mut p = Parser::new(M, false, Map::new(), 7);
        let call = "\n<function=a>\n</function>\n";
        let out = run(
            &mut p,
            &[
                (2, ""),
                (9, call),
                (3, ""),
                (9, "\n"),
                (2, ""),
                (9, "\n<function=b"),
                (3, ""),
                (4, ""),
            ],
        );
        assert!(matches!(&out[0], Ev::Tool(_, n, _) if n == "a"), "{out:?}");
        assert_eq!(out[1], Ev::Text, "no text block for the whitespace between the calls");
        assert_eq!(out[2], Ev::Delta("<tool_call>\n<function=b</tool_call>".into()));
        assert_eq!(out[3], Ev::Stop);
        assert_eq!((out.len(), p.tools), (4, 1));
    }

    #[test]
    fn utf8_split_across_tokens() {
        let mut p = Parser::new(M, false, Map::new(), 1);
        let s = "é".as_bytes();
        let mut out = Vec::new();
        p.push(9, &s[..1], &mut out);
        p.push(9, &s[1..], &mut out);
        p.finish(&mut out);
        assert_eq!(out, vec![Ev::Text, Ev::Delta("é".into()), Ev::Stop]);
    }
}
