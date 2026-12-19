//! Basalt's console page on this server: its files from Q4_BASALT_WEB (Basalt's serve/web), and the calls its console
//! view makes: the state and log streams, the model controls (Q4_DASH_CONTROL load|unload NAME for the models in
//! Q4_DASH_MODELS, refused while a request runs or waits or another server holds the GPU), and the routes it reads that
//! this engine has nothing behind (request transcripts: none are kept; pricing and sleep: refused with the reason).
//! Lines appended to Q4_DASH_TESTLOG (test runs' results) join the log as `test` lines and stay across engines.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch, Notify};
use tokio_stream::wrappers::ReceiverStream;

use crate::state::{Ctl, Pending, Sampler};
use crate::App;

const LOG_KEEP: usize = 500;

/// The page's live side: the latest frame, the log lines, the controls, and who follows them
pub struct Live {
    pub web: Option<PathBuf>,
    control: Option<String>,
    ctl: Mutex<Ctl>,
    frame: watch::Sender<Arc<String>>,
    logs: Mutex<Logs>,
    followers: AtomicUsize,
    wake: Notify,
    testlog: Option<PathBuf>,
}

#[derive(Default)]
struct Logs {
    lines: VecDeque<Value>,
    next: u64,
    instance: String,
    seen: (u64, Vec<String>), // the newest engine line's time (ms) and the texts at that time already taken
    test_at: Option<u64>,     // how far the test log has been read
}

impl Logs {
    fn add(&mut self, t_ms: u64, src: &str, msg: &str) {
        let lvl = if msg.contains("error") || msg.contains("failed") {
            "err"
        } else if msg.contains("refused") || msg.contains("warning") {
            "warn"
        } else {
            "info"
        };
        self.next += 1;
        if self.lines.len() == LOG_KEEP {
            self.lines.pop_front();
        }
        self.lines
            .push_back(json!({"id": self.next, "t": t_ms as f64 / 1000.0, "src": src, "lvl": lvl, "msg": msg}));
    }

    /// the engine's lines (newest first) not taken yet; an engine started anew starts the log over
    fn take(&mut self, st: &Value, instance: String) {
        if instance != self.instance {
            (self.instance, self.seen) = (instance, (0, Vec::new()));
            self.lines.retain(|l| l["src"] != "eng");
        }
        let Some(lines) = st["lines"].as_array() else { return };
        for l in lines.iter().rev() {
            let (t, text) = (l["at_ms"].as_u64().unwrap_or(0), l["text"].as_str().unwrap_or_default());
            if t < self.seen.0 || (t == self.seen.0 && self.seen.1.iter().any(|x| x == text)) {
                continue;
            }
            if t > self.seen.0 {
                self.seen = (t, Vec::new());
            }
            self.seen.1.push(text.to_string());
            self.add(t, "eng", text);
        }
    }

    /// the test log's lines written since the last read (at the first, its last 16 KiB); a file written anew is read from
    /// its start
    fn tests(&mut self, path: &std::path::Path) {
        let Ok(text) = std::fs::read(path) else { return };
        let len = text.len() as u64;
        let from = match self.test_at {
            Some(at) if at <= len => at,
            Some(_) => 0,
            None => len.saturating_sub(16 << 10),
        };
        let mut chunk = &text[from as usize..];
        if self.test_at.is_none() && from > 0 {
            chunk = chunk
                .iter()
                .position(|&b| b == b'\n')
                .map_or(&[][..], |i| &chunk[i + 1..]);
        }
        let done = chunk.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        for l in String::from_utf8_lossy(&chunk[..done])
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            self.add(now_ms(), "test", l);
        }
        self.test_at = Some(len - (chunk.len() - done) as u64);
    }

    /// the test running now: the newest test line's name ("HH:MM:SS name: ...") when it is under 15 minutes old and
    /// does not say the test ended
    fn active_test(&self) -> Option<String> {
        let l = self.lines.iter().rev().find(|l| l["src"] == "test")?;
        let msg = l["msg"].as_str()?;
        let age = now_ms() as f64 / 1000.0 - l["t"].as_f64()?;
        let ended = [
            "done", "finished", "failed", "MISMATCH", "stopping", "served:", "console:",
        ];
        if age > 900.0 || ended.iter().any(|w| msg.contains(w)) {
            return None;
        }
        let name = msg.split_once(' ').map_or(msg, |x| x.1).split(':').next()?.trim();
        (!name.is_empty()).then(|| name.to_string())
    }

    fn since(&self, after: Option<u64>, limit: usize) -> (Vec<Value>, u64) {
        let fresh: Vec<Value> = self
            .lines
            .iter()
            .filter(|l| after.is_none_or(|a| l["id"].as_u64() > Some(a)))
            .cloned()
            .collect();
        let from = fresh.len().saturating_sub(limit);
        (fresh[from..].to_vec(), self.next)
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn fail(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({"error": {"message": msg}}))).into_response()
}

impl Live {
    pub fn new() -> Live {
        let names = std::env::var("Q4_DASH_MODELS").unwrap_or_default();
        Live {
            web: std::env::var("Q4_BASALT_WEB").ok().map(PathBuf::from),
            control: std::env::var("Q4_DASH_CONTROL").ok().filter(|c| !c.is_empty()),
            ctl: Mutex::new(Ctl {
                names: names
                    .split(',')
                    .map(str::trim)
                    .filter(|n| !n.is_empty())
                    .map(String::from)
                    .collect(),
                pending: None,
                test: None,
            }),
            frame: watch::channel(Arc::new(String::new())).0,
            logs: Mutex::new(Logs::default()),
            followers: AtomicUsize::new(0),
            wake: Notify::new(),
            testlog: std::env::var("Q4_DASH_TESTLOG")
                .ok()
                .filter(|p| !p.is_empty())
                .map(PathBuf::from),
        }
    }
}

/// Builds a frame a second while a page follows the state or the log.
pub async fn sample(app: Arc<App>) {
    let mut s = Sampler::default();
    loop {
        while app.live.followers.load(Ordering::Relaxed) == 0 {
            app.live.wake.notified().await;
        }
        let st = app.status().await;
        let gpu = app.gpu.as_ref().and_then(|g| g.read().ok());
        let test = app.live.logs.lock().unwrap().active_test();
        let frame = {
            let mut ctl = app.live.ctl.lock().unwrap();
            ctl.test = test;
            let served = st.as_ref().and_then(|s| s["model"].as_str());
            let done = ctl
                .pending
                .as_ref()
                .is_some_and(|p| p.error.is_none() && (served == Some(p.model.as_str())) == p.load);
            if done {
                ctl.pending = None;
            }
            s.frame(st.as_ref(), gpu.as_ref(), &ctl)
        };
        {
            let mut logs = app.live.logs.lock().unwrap();
            if let Some(st) = &st {
                let instance = frame["started"]
                    .as_u64()
                    .map_or_else(String::new, |t| format!("{}-{t}", st["model"]));
                logs.take(st, instance);
            }
            if let Some(p) = &app.live.testlog {
                logs.tests(p);
            }
        }
        app.live.frame.send_replace(Arc::new(frame.to_string()));
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// a follower of the page's streams while it is connected
struct Follow(Arc<App>);

impl Follow {
    fn new(app: Arc<App>) -> Follow {
        app.live.followers.fetch_add(1, Ordering::Relaxed);
        app.live.wake.notify_one();
        Follow(app)
    }
}

impl Drop for Follow {
    // the last one gone: sampling stops, so the next page waits for a fresh frame rather than an old one
    fn drop(&mut self) {
        if self.0.live.followers.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.0.live.frame.send_replace(Arc::new(String::new()));
        }
    }
}

type Stream = Sse<axum::response::sse::KeepAliveStream<ReceiverStream<Result<Event, Infallible>>>>;

pub async fn state_stream(State(app): State<Arc<App>>) -> Stream {
    let (tx, rx) = mpsc::channel(4);
    let mut frames = app.live.frame.subscribe();
    let follow = Follow::new(app);
    tokio::spawn(async move {
        let _follow = follow;
        loop {
            let f = frames.borrow_and_update().clone();
            if !f.is_empty()
                && tx
                    .send(Ok(Event::default().event("state").data(f.as_str())))
                    .await
                    .is_err()
            {
                return;
            }
            if frames.changed().await.is_err() {
                return;
            }
        }
    });
    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

/// the log routes' query: after (the last line id taken), instance (the engine's run it came from), limit
struct LogQuery {
    after: Option<u64>,
    instance: Option<String>,
    limit: usize,
}

impl LogQuery {
    fn of(q: &HashMap<String, String>) -> LogQuery {
        LogQuery {
            after: q.get("after").and_then(|a| a.parse().ok()),
            instance: q.get("instance").cloned(),
            limit: q
                .get("limit")
                .and_then(|l| l.parse().ok())
                .unwrap_or(300usize)
                .clamp(1, 500),
        }
    }
}

pub async fn log_stream(State(app): State<Arc<App>>, Query(q): Query<HashMap<String, String>>) -> Stream {
    let q = LogQuery::of(&q);
    let (tx, rx) = mpsc::channel(4);
    let follow = Follow::new(app.clone());
    tokio::spawn(async move {
        let _follow = follow;
        let (mut after, mut instance, mut first) = (q.after, q.instance, true);
        loop {
            let data = {
                let l = app.live.logs.lock().unwrap();
                let reset = instance.as_ref().is_some_and(|i| *i != l.instance);
                let (lines, next) = l.since(if reset { None } else { after }, q.limit);
                (first || reset || !lines.is_empty()).then(|| {
                    json!({"lines": lines, "next": next, "instance_id": l.instance, "reset": reset, "dropped": false})
                })
            };
            if let Some(d) = data {
                (after, instance, first) = (d["next"].as_u64(), d["instance_id"].as_str().map(String::from), false);
                if tx
                    .send(Ok(Event::default().event("logs").data(d.to_string())))
                    .await
                    .is_err()
                {
                    return;
                }
            } else if tx.is_closed() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });
    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

pub async fn logs(State(app): State<Arc<App>>, Query(q): Query<HashMap<String, String>>) -> Json<Value> {
    let q = LogQuery::of(&q);
    let (lines, last) = app.live.logs.lock().unwrap().since(q.after, q.limit);
    Json(json!({"lines": lines, "last": last}))
}

/// a file of the page: index.html for its views, web/NAME (style, scripts, pictures) and fonts/NAME.woff2
async fn file(app: &App, rel: &str, kind: &str) -> Response {
    let Some(dir) = app.live.web.as_ref() else {
        return fail(
            StatusCode::NOT_FOUND,
            "Basalt's page is not set up here (Q4_BASALT_WEB: Basalt's serve/web)",
        );
    };
    match tokio::fs::read(dir.join(rel)).await {
        Ok(b) => ([(header::CONTENT_TYPE, kind), (header::CACHE_CONTROL, "no-cache")], b).into_response(),
        Err(_) => fail(StatusCode::NOT_FOUND, "not found"),
    }
}

pub async fn page(State(app): State<Arc<App>>) -> Response {
    file(&app, "index.html", "text/html; charset=utf-8").await
}

pub async fn web(State(app): State<Arc<App>>, Path(name): Path<String>) -> Response {
    let kind = match name.rsplit_once('.').map(|(_, e)| e) {
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        _ => return fail(StatusCode::NOT_FOUND, "not found"),
    };
    if name.contains(['/', '\\']) || name.starts_with('.') {
        return fail(StatusCode::NOT_FOUND, "not found");
    }
    file(&app, &name, kind).await
}

pub async fn font(State(app): State<Arc<App>>, Path(name): Path<String>) -> Response {
    if name.contains(['/', '\\']) || name.starts_with('.') || !name.ends_with(".woff2") {
        return fail(StatusCode::NOT_FOUND, "not found");
    }
    file(&app, &format!("fonts/{name}"), "font/woff2").await
}

/// POST v1/load and v1/unload {model}: starts or stops a model through Q4_DASH_CONTROL; never while a request runs or
/// waits, and one control at a time
pub async fn control(app: Arc<App>, load: bool, body: Value) -> Response {
    let what = if load { "load" } else { "unload" }.to_string();
    let Some(cmd) = app.live.control.clone() else {
        return fail(
            StatusCode::NOT_IMPLEMENTED,
            "no Q4_DASH_CONTROL here: start and stop models with their launcher",
        );
    };
    let model = body["model"].as_str().unwrap_or_default().to_string();
    if !app.live.ctl.lock().unwrap().names.contains(&model) {
        return fail(StatusCode::NOT_FOUND, &format!("no model {model} in Q4_DASH_MODELS"));
    }
    let st = app.status().await;
    let served = st.as_ref().and_then(|s| s["model"].as_str()).map(String::from);
    if served
        .as_ref()
        .is_some_and(|m| !app.live.ctl.lock().unwrap().names.contains(m))
    {
        return fail(
            StatusCode::CONFLICT,
            &format!(
                "{} holds the GPU (a test run): it stops by itself",
                served.unwrap_or_default()
            ),
        );
    }
    if let Some(s) = &st {
        let c = &s["concurrency"];
        if c["busy"].as_u64().unwrap_or(0) > 0 || c["queued"].as_u64().unwrap_or(0) > 0 {
            return fail(
                StatusCode::CONFLICT,
                "a request is running or waiting: try again when the model is idle",
            );
        }
    }
    if load == (served.as_deref() == Some(model.as_str())) {
        return Json(json!({"ok": true})).into_response();
    }
    {
        let mut ctl = app.live.ctl.lock().unwrap();
        if ctl.pending.as_ref().is_some_and(|p| p.error.is_none()) {
            return fail(StatusCode::CONFLICT, "another start or stop is under way");
        }
        ctl.pending = Some(Pending {
            model: model.clone(),
            load,
            error: None,
        });
    }
    app.live
        .logs
        .lock()
        .unwrap()
        .add(now_ms(), "srv", &format!("{what} {model}"));
    tokio::spawn(run(app, cmd, what, model));
    Json(json!({"ok": true})).into_response()
}

async fn run(app: Arc<App>, cmd: String, what: String, model: String) {
    let out = tokio::process::Command::new(&cmd)
        .arg(&what)
        .arg(&model)
        .stdin(std::process::Stdio::null())
        .output()
        .await;
    let error = match out {
        Ok(o) if o.status.success() => None,
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            Some(format!(
                "{what} {model} failed ({}): {}",
                o.status,
                err.trim().lines().last().unwrap_or_default()
            ))
        }
        Err(e) => Some(format!("{what} {model} failed: {e}")),
    };
    app.live.logs.lock().unwrap().add(
        now_ms(),
        "srv",
        error.as_deref().unwrap_or(&format!("{what} {model}: done")),
    );
    let mut ctl = app.live.ctl.lock().unwrap();
    if let Some(p) = ctl.pending.as_mut().filter(|p| p.model == model) {
        match error {
            Some(e) => p.error = Some(e),
            None if !p.load => ctl.pending = None,
            None => {}
        }
    }
}

/// POST v1/chat/completions (the console's chat and Bench): passed to the engine that answers, its reply streamed back
pub async fn chat(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let Some((addr, st)) = app.engine_at().await else {
        return fail(StatusCode::SERVICE_UNAVAILABLE, "no model is running: load one first");
    };
    if addr == "live" {
        let msg = format!(
            "{} runs without a server: no chat until it ends",
            st["model"].as_str().unwrap_or("a program")
        );
        return fail(StatusCode::SERVICE_UNAVAILABLE, &msg);
    }
    match forward(&addr, "/v1/chat/completions", &body).await {
        Ok(r) => r,
        Err(e) => fail(StatusCode::BAD_GATEWAY, &format!("the engine at {addr}: {e}")),
    }
}

/// one POST to the engine over HTTP/1.0 (it closes the connection at the end of its reply): its status and content
/// type, and the body streamed back as it comes
async fn forward(addr: &str, path: &str, body: &[u8]) -> std::io::Result<Response> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut s = tokio::net::TcpStream::connect(addr).await?;
    let head = format!(
        "POST {path} HTTP/1.0\r\nHost: engine\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await?;
    s.write_all(body).await?;
    let mut buf = Vec::new();
    let at = loop {
        let mut b = [0u8; 4096];
        let n = s.read(&mut b).await?;
        if n == 0 {
            return Err(std::io::Error::other("closed before its reply's headers"));
        }
        buf.extend_from_slice(&b[..n]);
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
    };
    let head = String::from_utf8_lossy(&buf[..at]).to_string();
    let code = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(502);
    let kind = head
        .lines()
        .find_map(|l| {
            l.split_once(':')
                .filter(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                .map(|x| x.1.trim())
        })
        .unwrap_or("application/json")
        .to_string();
    let rest = buf[at + 4..].to_vec();
    let (tx, rx) = mpsc::channel::<std::io::Result<Vec<u8>>>(16);
    tokio::spawn(async move {
        if !rest.is_empty() && tx.send(Ok(rest)).await.is_err() {
            return;
        }
        loop {
            let mut b = vec![0u8; 16384];
            match s.read(&mut b).await {
                Ok(0) => return,
                Ok(n) => {
                    b.truncate(n);
                    if tx.send(Ok(b)).await.is_err() {
                        return;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
            }
        }
    });
    let body = axum::body::Body::from_stream(ReceiverStream::new(rx));
    Ok(Response::builder()
        .status(StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY))
        .header(header::CONTENT_TYPE, kind)
        .header(header::CACHE_CONTROL, "no-cache")
        .body(body)
        .unwrap_or_else(|e| fail(StatusCode::BAD_GATEWAY, &e.to_string())))
}

pub async fn no_sleep() -> Response {
    fail(
        StatusCode::NOT_IMPLEMENTED,
        "this engine does not sleep: stop the model instead",
    )
}

pub async fn no_pricing() -> Response {
    fail(
        StatusCode::NOT_IMPLEMENTED,
        "this server keeps no pricing: its totals are the engine's since it started",
    )
}

/// the Requests view's transcripts: the engine keeps token counts only, never message text
pub async fn monitor(Query(q): Query<HashMap<String, String>>) -> Response {
    if q.contains_key("id") {
        return fail(
            StatusCode::NOT_FOUND,
            "request not found: the engine keeps no transcripts",
        );
    }
    Json(json!({"requests": [], "capacity": 0, "in_flight": 0})).into_response()
}

pub async fn monitor_clear() -> Json<Value> {
    Json(json!({"cleared": 0}))
}

#[cfg(test)]
mod tests {
    use super::Logs;
    use serde_json::json;

    #[test]
    fn test_lines_are_read_once_whole_and_stay_across_engines() {
        let p = std::env::temp_dir().join(format!("q4dash-testlog-{}", std::process::id()));
        std::fs::write(&p, "run a: 61 tok/s\nrun b: 6").unwrap();
        let mut l = Logs::default();
        l.tests(&p);
        assert_eq!(l.lines.len(), 1);
        std::fs::write(&p, "run a: 61 tok/s\nrun b: 63 tok/s\n").unwrap();
        l.tests(&p);
        assert_eq!(l.lines.len(), 2);
        assert_eq!(l.lines[1]["msg"], "run b: 63 tok/s");
        l.add(super::now_ms(), "test", "20:01:02 test-a: replay started");
        assert_eq!(l.active_test().as_deref(), Some("test-a"));
        l.add(super::now_ms(), "test", "20:05:00 test-a: done");
        assert_eq!(l.active_test(), None);
        assert_eq!(l.lines[1]["src"], "test");
        l.take(&json!({"lines": [{"at_ms": 1, "text": "x"}]}), "m-1".into());
        l.take(&json!({"lines": []}), "m-2".into());
        assert_eq!(l.lines.len(), 4); // the four test lines stay; the engine's line went with its engine
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn engine_lines_are_taken_once_and_a_restart_starts_over() {
        let mut l = Logs::default();
        let st = json!({"lines": [{"at_ms": 2, "text": "b"}, {"at_ms": 1, "text": "a"}]});
        l.take(&st, "m-1".into());
        l.take(&st, "m-1".into());
        assert_eq!(l.lines.len(), 2);
        let st2 = json!({"lines": [{"at_ms": 2, "text": "c refused"}, {"at_ms": 2, "text": "b"}]});
        l.take(&st2, "m-1".into());
        assert_eq!(l.lines.len(), 3);
        assert_eq!(l.lines[2]["lvl"], "warn");
        let (since, next) = l.since(Some(2), 300);
        assert_eq!((since.len(), next), (1, 3));
        l.take(&st, "m-2".into());
        assert_eq!(l.lines.len(), 2);
    }
}
