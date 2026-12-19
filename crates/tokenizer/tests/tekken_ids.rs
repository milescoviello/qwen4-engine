//! Mistral 5: every text of oracle/tok-m5/cases.jsonl must tokenize to mistral-common's ids and decode back, and every
//! request of oracle/tok-m5/chat.jsonl and oracle/img-m5/chat.jsonl (with images: their tokens are the image's id,
//! [IMG] in mistral-common's) must render to its prompt's ids. Needs M5_MODEL (the checkpoint directory); with
//! Q4_PERTURB set, one wanted id is changed and the test must fail.

use q4tok::template::{render, Effort, ImageTokens, Message, Role, ToolCall, IMAGE_MARK};
use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

const IMAGE_ID: i32 = -7;

fn lines(name: &str) -> Vec<Value> {
    let path = format!("{}/../../oracle/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn message(m: &Value) -> Message {
    let role = match m["role"].as_str().unwrap() {
        "user" => Role::User,
        "assistant" => Role::Assistant,
        _ => Role::Tool,
    };
    let mut out = Message::new(role, "");
    match &m["content"] {
        Value::Array(parts) => {
            for p in parts {
                match p.as_str() {
                    Some(t) => out.content.push_str(t),
                    None => {
                        out.content.push(IMAGE_MARK);
                        out.images.push(ImageTokens {
                            cols: p["cols"].as_u64().unwrap() as u32,
                            rows: p["rows"].as_u64().unwrap() as u32,
                            id: IMAGE_ID,
                        });
                    }
                }
            }
        }
        c => out.content = c.as_str().unwrap().to_string(),
    }
    out.reasoning = m["reasoning"].as_str().unwrap_or("").to_string();
    for c in m["tool_calls"].as_array().into_iter().flatten() {
        out.tool_calls.push(ToolCall {
            id: None,
            name: c["name"].as_str().unwrap().to_string(),
            arguments: c["arguments"].as_object().unwrap().clone(),
        });
    }
    out
}

#[test]
fn same_ids_as_mistral_common() {
    let dir = std::env::var("M5_MODEL").expect("set M5_MODEL to the checkpoint directory");
    let tok = q4tok::Tokenizer::open(&dir).unwrap();
    let perturb = std::env::var_os("Q4_PERTURB").is_some();
    let mut bad = 0;
    for (n, c) in lines("tok-m5/cases.jsonl").iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let mut want = ids(&c["ids"]);
        if perturb && n == 0 {
            want[0] += 1;
        }
        let got = tok.encode(text);
        if got != want {
            bad += 1;
            let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            eprintln!(
                "text {n}: differs at token {at}: got {:?}, want {:?}",
                &got[at..got.len().min(at + 4)],
                &want[at..want.len().min(at + 4)]
            );
        }
        assert_eq!(
            String::from_utf8_lossy(&tok.decode(&got)),
            text,
            "text {n} does not decode back"
        );
    }
    let chats = [lines("tok-m5/chat.jsonl"), lines("img-m5/chat.jsonl")].concat();
    for (n, c) in chats.iter().enumerate() {
        let mut msgs = vec![Message::new(Role::System, c["system"].as_str().unwrap())];
        msgs.extend(c["messages"].as_array().unwrap().iter().map(message));
        let tools: Vec<Value> = c["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| serde_json::json!({"type": "function", "function": t}))
            .collect();
        let effort = match c["effort"].as_str().unwrap() {
            "low" => Effort::Low,
            "max" => Effort::XHigh,
            _ => Effort::High,
        };
        let img = tok.id("[IMG]").unwrap();
        let got: Vec<u32> = render(&tok, &msgs, &tools, effort, true, false)
            .unwrap()
            .into_iter()
            .map(|t| if t == IMAGE_ID as u32 { img } else { t })
            .collect();
        let want = ids(&c["ids"]);
        if got != want {
            bad += 1;
            let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            eprintln!(
                "chat {n}: differs at token {at}: got {:?}, want {:?}",
                &got[at..got.len().min(at + 6)],
                &want[at..want.len().min(at + 6)]
            );
        }
    }
    assert_eq!(bad, 0, "{bad} cases differ");
}
