//! The replies this server wrote, as the model generated them, under the ids of the tool calls in them. Claude Code
//! sends a reply's tool calls back rewritten (a command's leading `cd` dropped, default arguments added, keys
//! reordered); rendering such a message from the generated tokens keeps the prompt on the session's cache.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use q4tok::template::{Message, Role};
use serde_json::{json, Value};

/// tool call ids remembered (the oldest forgotten first)
const KEEP: usize = 4096;

struct Reply {
    tokens: Vec<u32>,
    calls: usize,
}

#[derive(Default)]
pub struct Replies {
    by_id: HashMap<String, Arc<Reply>>,
    order: VecDeque<String>,
}

impl Replies {
    /// a reply the model ended itself (its end token last) and the ids of its tool calls
    pub fn add(&mut self, ids: &[String], tokens: Vec<u32>) {
        if ids.is_empty() {
            return;
        }
        let r = Arc::new(Reply {
            tokens,
            calls: ids.len(),
        });
        for id in ids {
            self.by_id.insert(id.clone(), r.clone());
            self.order.push_back(id.clone());
        }
        while self.order.len() > KEEP {
            if let Some(old) = self.order.pop_front() {
                self.by_id.remove(&old);
            }
        }
    }

    /// the table to `path` (JSON, the oldest reply first), written whole then renamed: a restarted server renders the
    /// client's rewritten replies from the tokens as before, so its parked conversations are not read again
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out: Vec<(Arc<Reply>, Vec<&String>)> = Vec::new();
        for id in &self.order {
            let Some(r) = self.by_id.get(id) else { continue };
            match out.iter_mut().find(|(o, _)| Arc::ptr_eq(o, r)) {
                Some((_, ids)) => ids.push(id),
                None => out.push((r.clone(), vec![id])),
            }
        }
        let v: Vec<Value> = out
            .iter()
            .map(|(r, ids)| json!({"ids": ids, "tokens": r.tokens}))
            .collect();
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&v).map_err(|e| e.to_string())?)
            .and_then(|_| std::fs::rename(&tmp, path))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// the table `save` wrote (none at a first start)
    pub fn load(path: &Path) -> Result<Replies, String> {
        let mut t = Replies::default();
        let text = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(t),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let v: Vec<Value> = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        for r in v {
            let ids: Vec<String> = r["ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|i| i.as_str())
                .map(str::to_string)
                .collect();
            let tokens: Vec<u32> = r["tokens"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|x| x.as_u64())
                .map(|x| x as u32)
                .collect();
            t.add(&ids, tokens);
        }
        Ok(t)
    }

    /// each assistant message whose tool calls are exactly one remembered reply's: rendered from its tokens
    pub fn apply(&self, messages: &mut [Message]) {
        for m in messages
            .iter_mut()
            .filter(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
        {
            let mut found: Option<&Arc<Reply>> = None;
            let all = m.tool_calls.iter().all(|c| {
                let r = c.id.as_deref().and_then(|id| self.by_id.get(id));
                match (r, found) {
                    (Some(r), None) => {
                        found = Some(r);
                        true
                    }
                    (Some(r), Some(f)) => Arc::ptr_eq(r, f),
                    _ => false,
                }
            });
            if let Some(r) = found.filter(|r| all && r.calls == m.tool_calls.len()) {
                m.raw = Some(r.tokens.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use q4tok::template::ToolCall;

    // a saved table loads back with every id on its reply (a reply of two calls stays one reply)
    #[test]
    fn the_table_survives_a_restart() {
        let mut t = Replies::default();
        t.add(&["a".into(), "b".into()], vec![1, 2, 3]);
        t.add(&["c".into()], vec![9]);
        let path = std::env::temp_dir().join(format!("q4serve-replies-{}.json", std::process::id()));
        t.save(&path).unwrap();
        let u = Replies::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(u.order, t.order);
        assert!(Arc::ptr_eq(&u.by_id["a"], &u.by_id["b"]) && u.by_id["a"].calls == 2);
        assert_eq!(
            (u.by_id["a"].tokens.clone(), u.by_id["c"].tokens.clone()),
            (vec![1, 2, 3], vec![9])
        );
        assert!(Replies::load(&path).unwrap().order.is_empty());
    }

    fn call(id: &str) -> ToolCall {
        ToolCall {
            id: Some(id.to_string()),
            name: "Bash".to_string(),
            arguments: serde_json::Map::new(),
        }
    }

    #[test]
    fn a_rewritten_reply_renders_as_generated() {
        let mut r = Replies::default();
        r.add(&["toolu_1".into(), "toolu_2".into()], vec![7, 8, 9]);
        let mut both = Message::new(Role::Assistant, "");
        both.tool_calls = vec![call("toolu_1"), call("toolu_2")];
        let mut one = Message::new(Role::Assistant, "");
        one.tool_calls = vec![call("toolu_1")];
        let mut other = Message::new(Role::Assistant, "");
        other.tool_calls = vec![call("toolu_1"), call("toolu_9")];
        let mut ms = vec![both, one, other];
        r.apply(&mut ms);
        assert_eq!(ms[0].raw.as_deref(), Some(&[7u32, 8, 9][..]));
        assert!(ms[1].raw.is_none(), "a reply's calls in part");
        assert!(ms[2].raw.is_none(), "a call this server did not write");
    }
}
