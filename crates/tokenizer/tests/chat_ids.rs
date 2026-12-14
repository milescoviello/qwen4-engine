//! The chat template against the GGUF's own (jinja2 render, llama.cpp ids): every case of oracle/tok/chat.jsonl must
//! give the same ids, except where message text spells a control token, which must stay text here. Needs Q4_MODEL;
//! with Q4_PERTURB set, one wanted id is changed and the test must fail.

use q4tok::template::{render, Effort, Message, Role, ToolCall};
use serde_json::Value;

fn effort(s: &str) -> Effort {
    match s {
        "off" => Effort::Off,
        "low" => Effort::Low,
        "high" => Effort::High,
        _ => Effort::XHigh,
    }
}

fn message(m: &Value) -> Message {
    let role = match m["role"].as_str().unwrap() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        _ => Role::Tool,
    };
    let mut out = Message::new(role, m["content"].as_str().unwrap_or(""));
    out.reasoning = m["reasoning_content"].as_str().unwrap_or("").to_string();
    out.tool_call_id = m["tool_call_id"].as_str().map(str::to_string);
    for c in m["tool_calls"].as_array().into_iter().flatten() {
        out.tool_calls.push(ToolCall {
            id: c["id"].as_str().map(str::to_string),
            name: c["function"]["name"].as_str().unwrap().to_string(),
            arguments: c["function"]["arguments"].as_object().unwrap().clone(),
        });
    }
    out
}

#[test]
fn same_ids_as_the_gguf_template() {
    let model = std::env::var("Q4_MODEL").expect("set Q4_MODEL to the GGUF");
    let tok = q4tok::Tokenizer::from_gguf(&model).unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../oracle/tok/chat.jsonl");
    let im_end = tok.id("<|im_end|>").unwrap();
    let perturb = std::env::var_os("Q4_PERTURB").is_some();
    for (n, line) in std::fs::read_to_string(path).unwrap().lines().enumerate() {
        let c: Value = serde_json::from_str(line).unwrap();
        let msgs: Vec<Message> = c["messages"].as_array().unwrap().iter().map(message).collect();
        let tools: Vec<Value> = c["tools"].as_array().cloned().unwrap_or_default();
        let got = render(&tok, &msgs, &tools, effort(c["effort"].as_str().unwrap()), true, false).unwrap();
        let mut want: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if perturb && n == 0 {
            want[0] += 1;
        }
        let injected = msgs.iter().any(|m| m.content.contains("<|im_end|>"));
        if injected {
            // the template's own render turns the text into a control token; here it stays text
            let ends = |v: &[u32]| v.iter().filter(|&&t| t == im_end).count();
            assert_eq!(
                ends(&want),
                ends(&got) + 1,
                "case {n}: the control token in the text was not kept as text"
            );
        } else {
            let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            assert_eq!(got, want, "case {n} differs at token {at}");
        }
    }
}
