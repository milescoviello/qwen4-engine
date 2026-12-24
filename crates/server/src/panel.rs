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
const LINES: usize = 200; // log lines it keeps

pub struct Record {
    pub id: u64, // set by Log::push: requests served before it
    pub session: usize,
    pub at_ms: u64,
    pub input: usize,
    pub cached: usize,
    pub output: usize,
    pub rounds: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub waited: f64, // seconds it waited for a session other conversations had (not in prefill_s)
    pub stop: String,
    pub looped: bool,              // the loop guard ended its reasoning
    pub again: usize,              // prompt tokens read again that a cache or a parked file held
    pub evicted: usize,            // other conversations whose cache it took (parked to a file first when they can be)
    pub lookups: Option<[u64; 3]>, // its expert lookups served from VRAM, host RAM, the model file (when counted)
    pub path: &'static str,        // the API route it came by
}

/// Totals since the server started, the best single request's speeds (64+ tokens out; 512+ read), and what counts
/// against speed: reasoning loops the guard ended, replies cut at max_tokens, prompts refused as too long, tokens
/// read again that a cache or a parked file held (and the reading time they took, in proportion), and the
/// conversations whose cache another one took
#[derive(Default)]
struct Totals {
    looped: u64,
    cut: u64,
    refused: u64,
    again: u64,
    again_s: f64,
    evicted: u64,
    requests: u64,
    input: u64,
    cached: u64,
    output: u64,
    rounds: u64,
    prefill_s: f64,
    decode_s: f64,
    waited: f64,
    best_decode: f64,
    best_read: f64,
    best_decode_req: (u64, u64, usize), // the best request's id, start (ms) and tokens out / read
    best_read_req: (u64, u64, usize),
}

#[derive(Default)]
struct Inner {
    recent: VecDeque<Record>,
    totals: Totals,
    lines: VecDeque<(u64, String)>,
}

#[derive(Default)]
pub struct Log(Mutex<Inner>);

impl Log {
    pub fn push(&self, mut r: Record) {
        let mut g = self.0.lock().unwrap();
        let t = &mut g.totals;
        r.id = t.requests;
        t.requests += 1;
        (t.input, t.cached, t.output) = (
            t.input + r.input as u64,
            t.cached + r.cached as u64,
            t.output + r.output as u64,
        );
        (t.rounds, t.prefill_s, t.decode_s) = (
            t.rounds + r.rounds as u64,
            t.prefill_s + r.prefill_s,
            t.decode_s + r.decode_s,
        );
        t.waited += r.waited;
        t.looped += r.looped as u64;
        t.cut += (r.stop == "max_tokens") as u64;
        t.again += r.again as u64;
        t.evicted += r.evicted as u64;
        if r.input > r.cached {
            t.again_s += r.prefill_s * r.again.min(r.input - r.cached) as f64 / (r.input - r.cached) as f64;
        }
        if r.output >= 64 && r.decode_s > 0.0 && r.output as f64 / r.decode_s > t.best_decode {
            t.best_decode = r.output as f64 / r.decode_s;
            t.best_decode_req = (r.id, r.at_ms, r.output);
        }
        let read = r.input - r.cached;
        if read >= 512 && r.prefill_s > 0.0 && read as f64 / r.prefill_s > t.best_read {
            t.best_read = read as f64 / r.prefill_s;
            t.best_read_req = (r.id, r.at_ms, read);
        }
        if g.recent.len() == KEEP {
            g.recent.pop_front();
        }
        g.recent.push_back(r);
    }

    /// a prompt refused as too long beside the other sessions (counted, and a line in the log)
    pub fn refused(&self, why: &str) {
        self.0.lock().unwrap().totals.refused += 1;
        eprintln!("q4serve: refused: {why}");
    }

    /// a line for the panel's log (the last LINES kept)
    pub fn line(&self, at_ms: u64, text: &str) {
        let mut g = self.0.lock().unwrap();
        if g.lines.len() == LINES {
            g.lines.pop_front();
        }
        g.lines.push_back((at_ms, text.to_string()));
    }

    pub fn json(&self) -> Value {
        let g = self.0.lock().unwrap();
        Value::Array(
            g.recent
                .iter()
                .rev()
                .map(|r| {
                    json!({"id": r.id, "session": r.session, "at_ms": r.at_ms, "input": r.input, "cached": r.cached,
                           "output": r.output, "rounds": r.rounds, "prefill_s": r.prefill_s, "decode_s": r.decode_s,
                           "waited_s": r.waited, "stop": r.stop, "looped": r.looped, "again": r.again, "evicted": r.evicted,
                           "lookups": r.lookups, "path": r.path})
                })
                .collect(),
        )
    }

    pub fn totals(&self) -> Value {
        let t = &self.0.lock().unwrap().totals;
        json!({"requests": t.requests, "input": t.input, "cached": t.cached, "output": t.output, "rounds": t.rounds,
               "prefill_s": t.prefill_s, "decode_s": t.decode_s, "waited_s": t.waited, "best_decode": t.best_decode,
               "best_read": t.best_read, "best_decode_req": t.best_decode_req, "best_read_req": t.best_read_req,
               "loops_closed": t.looped, "max_tokens": t.cut, "refused": t.refused,
               "read_again": t.again, "read_again_s": t.again_s, "evicted": t.evicted})
    }

    pub fn lines(&self) -> Value {
        let g = self.0.lock().unwrap();
        Value::Array(
            g.lines
                .iter()
                .rev()
                .map(|(at, l)| json!({"at_ms": at, "text": l}))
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
