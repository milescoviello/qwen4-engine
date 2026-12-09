//! q4serve: the engine behind the Anthropic Messages API (streaming, thinking, tool use), for Claude Code.
//! Configuration from the environment: Q4_MODEL, Q4_DF2, Q4_DF2_VOCAB (the files), Q4_PORT (8092), Q4_SESSIONS (4),
//! Q4_CTX (cells a session, 262144), Q4_VRAM_CELLS (K/V cells a session keeps in VRAM; 0: all), Q4_MODEL_NAME.
//! Logs carry token counts only, never message text.

mod api;
mod blocks;
mod out;
mod sched;

use std::convert::Infallible;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use q4tok::template::{render, Effort};
use q4tok::Tokenizer;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;

struct App {
    jobs: Mutex<mpsc::Sender<sched::Job>>,
    tok: Tokenizer,
    stats: Arc<Mutex<sched::Stats>>,
    marks: out::Marks,
    max_ctx: usize,
    sessions: usize,
    model: String,
}

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}
fn need(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| {
        eprintln!("q4serve: set {k}");
        std::process::exit(2)
    })
}

fn error(code: StatusCode, kind: &str, msg: &str) -> Response {
    (
        code,
        Json(json!({"type": "error", "error": {"type": kind, "message": msg}})),
    )
        .into_response()
}

fn seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}

async fn models(State(a): State<Arc<App>>) -> Json<Value> {
    Json(
        json!({"data": [{"type": "model", "id": a.model, "display_name": a.model, "created_at": "2026-12-09T00:00:00Z"}],
                "has_more": false, "first_id": a.model, "last_id": a.model}),
    )
}

async fn health(State(a): State<Arc<App>>) -> Json<Value> {
    Json(json!({"status": "ok", "max_context": a.max_ctx, "sessions": a.sessions}))
}

async fn status(State(a): State<Arc<App>>) -> Json<Value> {
    let st = a.stats.lock().unwrap();
    let ses: Vec<Value> = st
        .sessions
        .iter()
        .map(|s| {
            json!({"busy": s.busy, "position": s.position, "reading": s.reading, "generated": s.generated,
                        "tok_s": s.tok_s})
        })
        .collect();
    Json(
        json!({"concurrency": {"serving": a.sessions, "busy": st.sessions.iter().filter(|s| s.busy).count(),
                                "queued": st.queued}, "max_context": a.max_ctx, "sessions": ses}),
    )
}

fn prompt_of(a: &App, req: &api::Request) -> Result<Vec<i32>, Response> {
    let toks = render(&a.tok, &req.messages, &req.tools, req.effort, true)
        .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e.0))?;
    if toks.len() + 9 > a.max_ctx {
        let m = format!("prompt is too long: {} tokens > {} maximum", toks.len(), a.max_ctx - 9);
        return Err(error(StatusCode::BAD_REQUEST, "invalid_request_error", &m));
    }
    Ok(toks.into_iter().map(|t| t as i32).collect())
}

async fn count_tokens(State(a): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    match api::parse(&body, 0) {
        Ok(req) => match render(&a.tok, &req.messages, &req.tools, req.effort, true) {
            Ok(t) => Json(json!({"input_tokens": t.len()})).into_response(),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e.0),
        },
        Err(e) => error(StatusCode::BAD_REQUEST, "invalid_request_error", &e),
    }
}

async fn messages(State(a): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let s = seed();
    let req = match api::parse(&body, s) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", &e),
    };
    let prompt = match prompt_of(&a, &req) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let n_prompt = prompt.len();
    let job = sched::Job {
        prompt,
        sampling: req.sampling,
        max_tokens: req.max_tokens,
        tx,
    };
    if a.jobs.lock().unwrap().send(job).is_err() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "the engine is not running",
        );
    }
    let mut parser = out::Parser::new(a.marks, req.effort != Effort::Off, req.schemas.clone(), s);
    let id = format!("msg_{s:016x}");
    let model = if req.model.is_empty() {
        a.model.clone()
    } else {
        req.model.clone()
    };
    let app = a.clone();
    let mid = id.clone();
    let (etx, erx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(256);
    let stream = req.stream;
    let task = tokio::spawn(async move {
        let mut blocks = blocks::Blocks::default();
        let (mut input, mut cached, mut output) = (n_prompt, 0usize, 0usize);
        let mut done: Result<sched::Stop, String> = Err("the engine stopped".to_string());
        let mut ended = false;
        let send = |etx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>, name: String, v: Value| {
            let ev = Event::default().event(name).data(v.to_string());
            let etx = etx.clone();
            async move { etx.send(Ok(ev)).await.is_ok() }
        };
        while let Some(g) = rx.recv().await {
            let mut evs = Vec::new();
            match g {
                sched::Gen::Start { input: i, cached: c } => {
                    (input, cached) = (i, c);
                    if stream {
                        let m = json!({"type": "message_start", "message": {"id": mid, "type": "message",
                            "role": "assistant", "model": model, "content": [], "stop_reason": null,
                            "stop_sequence": null, "usage": {"input_tokens": input - cached,
                            "cache_read_input_tokens": cached, "output_tokens": 0}}});
                        if !send(&etx, "message_start".into(), m).await {
                            break;
                        }
                    }
                }
                sched::Gen::Tokens(ts) => {
                    for t in ts {
                        output += 1;
                        parser.push(t, &app.tok.token_bytes(t), &mut evs);
                    }
                }
                sched::Gen::Done(stop) => {
                    parser.finish(&mut evs);
                    (done, ended) = (Ok(stop), true);
                }
                sched::Gen::Error(e) => (done, ended) = (Err(e), true),
            }
            for ev in evs {
                for (name, v) in blocks.sse(ev) {
                    if stream && !send(&etx, name, v).await {
                        return (blocks, input, cached, output, Err("the client went away".to_string()));
                    }
                }
            }
            if ended {
                break;
            }
        }
        if stream {
            match &done {
                Ok(stop) => {
                    let d = json!({"type": "message_delta", "delta": {"stop_reason": blocks::stop_reason(*stop, parser.tools),
                        "stop_sequence": null}, "usage": {"output_tokens": output}});
                    send(&etx, "message_delta".into(), d).await;
                    send(&etx, "message_stop".into(), json!({"type": "message_stop"})).await;
                }
                Err(e) => {
                    let ev = json!({"type": "error", "error": {"type": "api_error", "message": e}});
                    send(&etx, "error".into(), ev).await;
                }
            }
        }
        eprintln!("q4serve: request: {input} prompt tokens ({cached} cached), {output} out");
        let reason = done.map(|s| blocks::stop_reason(s, parser.tools).to_string());
        (blocks, input, cached, output, reason)
    });
    if stream {
        return Sse::new(ReceiverStream::new(erx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    drop(erx);
    match task.await {
        Ok((blocks, input, cached, output, Ok(reason))) => Json(json!({"id": id, "type": "message",
            "role": "assistant", "model": a.model, "content": blocks.content, "stop_reason": reason,
            "stop_sequence": null, "usage": {"input_tokens": input - cached, "cache_read_input_tokens": cached,
            "output_tokens": output}}))
        .into_response(),
        Ok((_, _, _, _, Err(e))) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e.to_string()),
    }
}

#[tokio::main]
async fn main() {
    let (model, drafter, vocab) = (need("Q4_MODEL"), need("Q4_DF2"), need("Q4_DF2_VOCAB"));
    let port: u16 = env("Q4_PORT", "8092").parse().expect("Q4_PORT: a port");
    let sessions: usize = env("Q4_SESSIONS", "4").parse().expect("Q4_SESSIONS: 1 to 4");
    let max_ctx: usize = env("Q4_CTX", "262144").parse().expect("Q4_CTX: cells a session");
    let vram: usize = env("Q4_VRAM_CELLS", "0").parse().expect("Q4_VRAM_CELLS: cells");
    let tok = Tokenizer::from_gguf(&model).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    let id = |t: &str| tok.id(t).unwrap_or_else(|| panic!("the vocabulary has no {t}"));
    let marks = out::Marks {
        think_end: id("</think>"),
        call: id("<tool_call>"),
        call_end: id("</tool_call>"),
        eos: tok.eos,
    };
    let cfg = q4sys::Config {
        model: &model,
        drafter: &drafter,
        draft_vocab: &vocab,
        sessions,
        max_ctx,
        vram_cells: vram,
    };
    let engine = q4sys::Engine::open(&cfg).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    let stats = Arc::new(Mutex::new(sched::Stats::default()));
    let (jtx, jrx) = mpsc::channel();
    let eos = tok.eos as i32;
    let st = stats.clone();
    std::thread::spawn(move || sched::run(engine, jrx, eos, st));
    let app = Arc::new(App {
        jobs: Mutex::new(jtx),
        tok,
        stats,
        marks,
        max_ctx,
        sessions,
        model: env("Q4_MODEL_NAME", "qwen4-35b-a3b"),
    });
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .expect("q4serve: cannot bind the port");
    eprintln!("q4serve: listening on 127.0.0.1:{port}, {sessions} sessions of {max_ctx} cells");
    axum::serve(listener, router).await.expect("q4serve: server failed");
}
