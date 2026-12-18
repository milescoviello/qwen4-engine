//! The replies this server wrote, as the model generated them, under the ids of the tool calls in them. Claude Code
//! sends a reply's tool calls back rewritten (a command's leading `cd` dropped, default arguments added, keys
//! reordered); rendering such a message from the generated tokens keeps the prompt on the session's cache.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use q4tok::template::{Message, Role};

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
