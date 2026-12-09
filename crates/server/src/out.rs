//! The model's output as Anthropic content blocks: thinking up to </think>, then text, with each
//! <tool_call>...</tool_call> a tool_use block (parameters typed by the tool's input schema).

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
    pub think_end: u32,
    pub call: u32,
    pub call_end: u32,
    pub eos: u32,
}

#[derive(PartialEq)]
enum Mode {
    Thinking,
    Text,
    Call,
}

pub struct Parser {
    marks: Marks,
    mode: Mode,
    open: bool,
    pending: Vec<u8>,
    call: Vec<u8>,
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
            mode: if thinking { Mode::Thinking } else { Mode::Text },
            open: false,
            pending: Vec::new(),
            call: Vec::new(),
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

    /// One token (with its bytes); true when it ends the turn.
    pub fn push(&mut self, tok: u32, bytes: &[u8], out: &mut Vec<Ev>) -> bool {
        let m = self.marks;
        if tok == m.eos {
            if self.mode != Mode::Call {
                self.close(out);
            }
            return true;
        }
        match self.mode {
            Mode::Thinking if tok == m.think_end => {
                self.close(out);
                self.mode = Mode::Text;
            }
            Mode::Text if tok == m.call => {
                self.close(out);
                self.mode = Mode::Call;
                self.call.clear();
            }
            Mode::Call if tok == m.call_end => {
                let text = String::from_utf8_lossy(&self.call).into_owned();
                self.mode = Mode::Text;
                if let Some((name, input)) = self.parse_call(&text) {
                    self.next_id = self
                        .next_id
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    out.push(Ev::Tool(format!("toolu_{:016x}", self.next_id), name, input));
                    self.tools += 1;
                } else {
                    // a call that does not parse stays visible as the text the model wrote
                    self.open(out);
                    out.push(Ev::Delta(format!("<tool_call>{text}</tool_call>")));
                    self.close(out);
                }
                // whitespace between calls is not a text block of its own
                self.started_text = false;
            }
            Mode::Call => self.call.extend_from_slice(bytes),
            _ => {
                self.pending.extend_from_slice(bytes);
                if self.mode == Mode::Text && !self.started_text {
                    // the reply's leading whitespace (the template trims it when the turn comes back)
                    let lead = self.pending.iter().take_while(|b| b.is_ascii_whitespace()).count();
                    self.pending.drain(..lead);
                    if self.pending.is_empty() {
                        return false;
                    }
                    self.started_text = true;
                }
                let s = take_utf8(&mut self.pending);
                if !s.is_empty() {
                    self.open(out);
                    out.push(Ev::Delta(s));
                }
            }
        }
        false
    }

    /// Closes what is open (the turn ended without the end token).
    pub fn finish(&mut self, out: &mut Vec<Ev>) {
        if self.mode != Mode::Call {
            self.close(out);
        }
    }

    // "\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n"
    fn parse_call(&self, t: &str) -> Option<(String, Value)> {
        let a = t.find("<function=")? + 10;
        let b = a + t[a..].find('>')?;
        let name = t[a..b].trim().to_string();
        let props = self
            .schemas
            .get(&name)
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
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
            let typ = props
                .and_then(|p| p.get(&key))
                .and_then(|s| s.get("type"))
                .and_then(Value::as_str);
            // a string parameter as written; anything else as the JSON it holds (a string when it holds none)
            let v = if typ == Some("string") {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
            };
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
        think_end: 1,
        call: 2,
        call_end: 3,
        eos: 4,
    };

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
