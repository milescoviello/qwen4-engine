//! The control panel: its page, the record of recent requests (token counts and timings, never text) and the web
//! chats, one JSON file each in the chats directory (Q4_CHATS, else $XDG_DATA_HOME/q4serve/chats). Requests from
//! other clients are never written to disk.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use axum::extract::{Path as UrlPath, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

const PAGE: &str = include_str!("panel.html");
const KEEP: usize = 64; // requests the panel shows

pub struct Record {
    pub at_ms: u64,
    pub input: usize,
    pub cached: usize,
    pub output: usize,
    pub rounds: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub stop: String,
}

#[derive(Default)]
pub struct Log(Mutex<VecDeque<Record>>);

impl Log {
    pub fn push(&self, r: Record) {
        let mut q = self.0.lock().unwrap();
        if q.len() == KEEP {
            q.pop_front();
        }
        q.push_back(r);
    }

    pub fn json(&self) -> Value {
        let q = self.0.lock().unwrap();
        Value::Array(
            q.iter()
                .rev()
                .map(|r| {
                    json!({"at_ms": r.at_ms, "input": r.input, "cached": r.cached, "output": r.output,
                           "rounds": r.rounds, "prefill_s": r.prefill_s, "decode_s": r.decode_s, "stop": r.stop})
                })
                .collect(),
        )
    }
}

pub fn chats_dir() -> PathBuf {
    if let Ok(d) = std::env::var("Q4_CHATS") {
        return PathBuf::from(d);
    }
    let data = std::env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".local/share"));
    data.join("q4serve/chats")
}

pub async fn page() -> Html<&'static str> {
    Html(PAGE)
}

fn fail(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({"error": msg}))).into_response()
}

// a chat's file, for an id of 1 to 64 letters, digits, '-' or '_'
fn file(dir: &Path, id: &str) -> Option<PathBuf> {
    let ok =
        !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    ok.then(|| dir.join(format!("{id}.json")))
}

/// Every chat's id, title, message count and last change, the newest first.
pub async fn list(State(dir): State<PathBuf>) -> Response {
    let mut out = Vec::new();
    let mut rd = match tokio::fs::read_dir(&dir).await {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Json(json!([])).into_response(),
        Err(e) => return fail(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };
    while let Ok(Some(ent)) = rd.next_entry().await {
        let Ok(text) = tokio::fs::read_to_string(ent.path()).await else {
            continue;
        };
        let Ok(c) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        out.push(json!({"id": c["id"], "title": c["title"], "updated": c["updated"],
                        "messages": c["messages"].as_array().map_or(0, |m| m.len())}));
    }
    out.sort_by(|a, b| b["updated"].as_u64().cmp(&a["updated"].as_u64()));
    Json(Value::Array(out)).into_response()
}

pub async fn get(State(dir): State<PathBuf>, UrlPath(id): UrlPath<String>) -> Response {
    let Some(f) = file(&dir, &id) else {
        return fail(StatusCode::BAD_REQUEST, "bad chat id");
    };
    match tokio::fs::read_to_string(&f).await {
        Ok(t) => ([(header::CONTENT_TYPE, "application/json")], t).into_response(),
        Err(_) => fail(StatusCode::NOT_FOUND, "no such chat"),
    }
}

/// Saves a chat: an object with this id, a title, an updated time (ms) and its messages; written whole, then renamed.
pub async fn put(State(dir): State<PathBuf>, UrlPath(id): UrlPath<String>, Json(c): Json<Value>) -> Response {
    let Some(f) = file(&dir, &id) else {
        return fail(StatusCode::BAD_REQUEST, "bad chat id");
    };
    if c["id"] != id.as_str() || !c["title"].is_string() || !c["updated"].is_u64() || !c["messages"].is_array() {
        return fail(StatusCode::BAD_REQUEST, "a chat is {id, title, updated, messages}");
    }
    let tmp = f.with_extension("json.tmp");
    let r = async {
        tokio::fs::create_dir_all(&dir).await?;
        tokio::fs::write(&tmp, c.to_string()).await?;
        tokio::fs::rename(&tmp, &f).await
    };
    match r.await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => fail(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub async fn delete(State(dir): State<PathBuf>, UrlPath(id): UrlPath<String>) -> Response {
    let Some(f) = file(&dir, &id) else {
        return fail(StatusCode::BAD_REQUEST, "bad chat id");
    };
    match tokio::fs::remove_file(&f).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(_) => fail(StatusCode::NOT_FOUND, "no such chat"),
    }
}

#[cfg(test)]
mod tests {
    use super::file;
    use std::path::Path;

    #[test]
    fn chat_ids_stay_in_the_directory() {
        let d = Path::new("/c");
        assert_eq!(file(d, "a-1_B"), Some(Path::new("/c/a-1_B.json").to_path_buf()));
        for bad in ["", "../x", "a/b", "a.b", "x y", &"a".repeat(65)] {
            assert_eq!(file(d, bad), None, "{bad}");
        }
    }
}
