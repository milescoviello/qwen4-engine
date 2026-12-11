//! A minimal HTTP/1.0 client for the checks: one request a connection, the body read to the end (the server closes
//! after an HTTP/1.0 response, streamed or not), so no chunked transfer to undo.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use serde_json::Value;

/// A response: its status and body.
pub struct Reply {
    pub status: u16,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

fn send(port: u16, method: &str, path: &str, body: Option<&[u8]>) -> std::io::Result<TcpStream> {
    let mut s = TcpStream::connect(("127.0.0.1", port))?;
    s.set_read_timeout(Some(Duration::from_secs(3600)))?;
    let mut head = format!("{method} {path} HTTP/1.0\r\nHost: 127.0.0.1\r\n");
    if let Some(b) = body {
        head += &format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len());
    }
    head += "\r\n";
    s.write_all(head.as_bytes())?;
    if let Some(b) = body {
        s.write_all(b)?;
    }
    Ok(s)
}

fn status_of(line: &str) -> u16 {
    line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0)
}

/// One request and its whole response.
pub fn request(port: u16, method: &str, path: &str, body: Option<&Value>) -> std::io::Result<Reply> {
    let b = body.map(|v| v.to_string().into_bytes());
    let mut s = send(port, method, path, b.as_deref())?;
    let mut all = Vec::new();
    s.read_to_end(&mut all)?;
    let at = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(all.len());
    let status = status_of(&String::from_utf8_lossy(&all[..at.min(64)]));
    Ok(Reply {
        status,
        body: all.get(at + 4..).unwrap_or_default().to_vec(),
    })
}

/// The server-sent events of a streamed request as (name, data), after hanging up past `stop_after` of them.
pub fn stream(port: u16, body: &Value, stop_after: Option<usize>) -> Result<Vec<(String, Value)>, String> {
    let b = body.to_string().into_bytes();
    let s = send(port, "POST", "/v1/messages", Some(&b)).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    if status_of(&line) != 200 {
        return Err(format!("stream: {}", line.trim()));
    }
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 || line.trim().is_empty() {
            break;
        }
    }
    let (mut events, mut name) = (Vec::new(), String::new());
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let l = line.trim_end();
        if let Some(n) = l.strip_prefix("event: ") {
            name = n.to_string();
        } else if let Some(d) = l.strip_prefix("data: ") {
            events.push((name.clone(), serde_json::from_str(d).map_err(|e| e.to_string())?));
            if stop_after.is_some_and(|n| events.len() >= n) {
                break;
            }
        }
    }
    Ok(events)
}

/// The text blocks of a message's content, joined.
pub fn text_of(content: &Value) -> String {
    content
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .collect::<String>()
        })
        .unwrap_or_default()
}

/// A greedy request without thinking.
pub fn greedy(text: &str, max_tokens: u32) -> Value {
    serde_json::json!({"model": "q4", "max_tokens": max_tokens, "temperature": 0, "thinking": {"type": "disabled"},
                       "messages": [{"role": "user", "content": text}]})
}
