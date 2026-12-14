//! q4serve: the engine behind the Anthropic Messages API (streaming, thinking, tool use), for Claude Code.
//! Configuration from the environment: Q4_MODEL, Q4_DF2, Q4_DF2_VOCAB (the files; without the drafter pair, drafts
//! are copies from the session's context only), Q4_PORT (8092), Q4_SESSIONS (4), Q4_CTX (cells a session, 262144),
//! Q4_VRAM_CELLS (K/V cells a session keeps in VRAM; 0: all), Q4_VRAM_FREE_MIB (VRAM left free once loaded, by fewer
//! VRAM cells if needed: the desktop needs room to wake its screens; 500), Q4_EXPERT_VRAM_MIB and Q4_EXPERT_PROFILE
//! (on a card that cannot hold every expert: MiB of the most routed experts in VRAM, ranked by the profile),
//! Q4_EXPERT_COUNTS (a file the routed expert counts are written to after every request, a profile), Q4_PREFILL_CHUNKS
//! (with experts in host memory: prompt chunks read a layer at a time together, their host experts copied once),
//! Q4_EXPERT_ADAPT (1: move the experts decode rounds use most into VRAM as the requests change), Q4_AUX_CTX
//! (cells of every session after the first, for side requests beside a long conversation; 0: Q4_CTX), Q4_MODEL_NAME,
//! Q4_CHATS (the panel's chats). The control panel is at /. Logs carry token counts only, never message text.
//! `q4serve render` reads one request (JSON) on stdin and prints the prompt's token ids as the server would read
//! them, comma-separated (only Q4_MODEL is needed): the drafter's training prompts come from it.

mod api;
mod blocks;
mod out;
mod panel;
mod sched;

use std::convert::Infallible;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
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
    vram_cells: usize,
    model: String,
    log: panel::Log,
    t0: Instant,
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

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}

async fn models(State(a): State<Arc<App>>) -> Json<Value> {
    // context_length: the window a client sizes its compaction to (clients read it from this list)
    let m = json!({"type": "model", "id": a.model, "display_name": a.model, "created_at": "2026-12-09T00:00:00Z",
                   "context_length": a.max_ctx});
    Json(json!({"data": [m], "has_more": false, "first_id": a.model, "last_id": a.model}))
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
    let busy = st.sessions.iter().filter(|s| s.busy).count();
    Json(json!({
        "service": "q4serve",
        "concurrency": {"serving": a.sessions, "busy": busy, "queued": st.queued},
        "max_context": a.max_ctx, "vram_cells": a.vram_cells, "model": a.model,
        "uptime_s": a.t0.elapsed().as_secs_f64(), "generated": st.generated, "read": st.read,
        "sessions": ses, "requests": a.log.json(),
    }))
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
    let s = now_ns();
    let t_start = Instant::now();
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
        min_ctx: 0,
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
        let mut t_first = None;
        let mut rounds = 0usize;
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
                    t_first.get_or_insert_with(Instant::now);
                    for t in ts {
                        output += 1;
                        parser.push(t, &app.tok.token_bytes(t), &mut evs);
                    }
                }
                sched::Gen::Done(stop, r) => {
                    parser.finish(&mut evs);
                    (done, ended, rounds) = (Ok(stop), true, r);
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
                    let why = blocks::stop_reason(*stop, parser.tools);
                    let d = json!({"type": "message_delta", "delta": {"stop_reason": why, "stop_sequence": null},
                        "usage": {"output_tokens": output}});
                    send(&etx, "message_delta".into(), d).await;
                    send(&etx, "message_stop".into(), json!({"type": "message_stop"})).await;
                }
                Err(e) => {
                    let ev = json!({"type": "error", "error": {"type": "api_error", "message": e}});
                    send(&etx, "error".into(), ev).await;
                }
            }
        }
        let first = t_first.unwrap_or_else(Instant::now);
        let (prefill_s, decode_s) = ((first - t_start).as_secs_f64(), first.elapsed().as_secs_f64());
        let reason = done.map(|s| blocks::stop_reason(s, parser.tools).to_string());
        let stop = reason.clone().unwrap_or_else(|e| format!("error: {e}"));
        eprintln!(
            "q4serve: request: {input} prompt tokens ({cached} cached) in {prefill_s:.2} s, \
             {output} out in {decode_s:.2} s ({rounds} rounds), {stop}"
        );
        let at_ms = now_ns() / 1_000_000;
        app.log.push(panel::Record {
            at_ms,
            input,
            cached,
            output,
            rounds,
            prefill_s,
            decode_s,
            stop,
        });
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

fn render_stdin() {
    let tok = Tokenizer::from_gguf(&need("Q4_MODEL")).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    let mut text = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).expect("q4serve render: stdin");
    let body: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        eprintln!("q4serve render: not JSON: {e}");
        std::process::exit(1)
    });
    let ids = api::parse(&body, 0)
        .and_then(|r| render(&tok, &r.messages, &r.tools, r.effort, true).map_err(|e| e.0))
        .unwrap_or_else(|e| {
            eprintln!("q4serve render: {e}");
            std::process::exit(1)
        });
    println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
}

#[tokio::main]
async fn main() {
    if std::env::args().nth(1).as_deref() == Some("render") {
        return render_stdin();
    }
    let model = need("Q4_MODEL");
    let drafter = match (std::env::var("Q4_DF2").ok(), std::env::var("Q4_DF2_VOCAB").ok()) {
        (Some(d), Some(v)) => Some((d, v)),
        (None, None) => None,
        _ => {
            eprintln!("q4serve: Q4_DF2 and Q4_DF2_VOCAB go together");
            std::process::exit(1)
        }
    };
    let expert_vram: usize = env("Q4_EXPERT_VRAM_MIB", "0").parse().expect("Q4_EXPERT_VRAM_MIB: MiB");
    let expert_profile = std::env::var("Q4_EXPERT_PROFILE").ok();
    let expert_counts = std::env::var("Q4_EXPERT_COUNTS").ok();
    let prefill_chunks: usize = env("Q4_PREFILL_CHUNKS", "1")
        .parse()
        .expect("Q4_PREFILL_CHUNKS: chunks");
    let adapt_experts = env("Q4_EXPERT_ADAPT", "0") != "0";
    let aux_ctx: usize = env("Q4_AUX_CTX", "0").parse().expect("Q4_AUX_CTX: cells");
    let cpu_experts: usize = env("Q4_CPU_EXPERTS", "0").parse().expect("Q4_CPU_EXPERTS: threads");
    let attn_tok: usize = env("Q4_ATTN_TOK", "0").parse().expect("Q4_ATTN_TOK: 0, 1 or 2");
    let port: u16 = env("Q4_PORT", "8092").parse().expect("Q4_PORT: a port");
    let sessions: usize = env("Q4_SESSIONS", "4").parse().expect("Q4_SESSIONS: 1 to 4");
    let max_ctx: usize = env("Q4_CTX", "262144").parse().expect("Q4_CTX: cells a session");
    let vram: usize = env("Q4_VRAM_CELLS", "0").parse().expect("Q4_VRAM_CELLS: cells");
    let vram_free: usize = env("Q4_VRAM_FREE_MIB", "500").parse().expect("Q4_VRAM_FREE_MIB: MiB");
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
        drafter: drafter.as_ref().map(|(d, v)| (d.as_str(), v.as_str())),
        sessions,
        max_ctx,
        vram_cells: vram,
        vram_free_mib: vram_free,
        expert_vram_mib: expert_vram,
        expert_profile: expert_profile.as_deref(),
        count_experts: expert_counts.is_some(),
        prefill_chunks,
        adapt_experts,
        aux_ctx,
        cpu_experts,
        attn_tok,
    };
    let engine = q4sys::Engine::open(&cfg).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    let vram_cells = engine.vram_cells();
    let asked = if vram == 0 { max_ctx } else { vram.min(max_ctx) };
    if vram_cells < asked {
        eprintln!("q4serve: {vram_cells} K/V cells a session in VRAM, to keep {vram_free} MiB free");
    }
    let stats = Arc::new(Mutex::new(sched::Stats::default()));
    let (jtx, jrx) = mpsc::channel();
    let eos = tok.eos as i32;
    let open = tok.id("<|im_start|>").map(|t| t as i32);
    let system = tok.id("system").map(|t| t as i32);
    let st = stats.clone();
    let warm = std::env::var("Q4_WARM").ok();
    if let Some((job, mut rx)) = warm.as_deref().and_then(sched::warm_start) {
        let (n, t0) = (job.prompt.len(), Instant::now());
        jtx.send(job).expect("the engine thread takes jobs");
        tokio::spawn(async move {
            while let Some(g) = rx.recv().await {
                match g {
                    sched::Gen::Done(..) => eprintln!("q4serve: warm start: {n} tokens read in {:.2?}", t0.elapsed()),
                    sched::Gen::Error(e) => eprintln!("q4serve: warm start: {e}"),
                    _ => continue,
                }
                break;
            }
        });
    }
    std::thread::spawn(move || sched::run(engine, jrx, eos, open, system, st, expert_counts, prefill_chunks, warm));
    let app = Arc::new(App {
        jobs: Mutex::new(jtx),
        tok,
        stats,
        marks,
        max_ctx,
        sessions,
        vram_cells,
        model: env("Q4_MODEL_NAME", "qwen4-35b-a3b"),
        log: panel::Log::default(),
        t0: Instant::now(),
    });
    let chats = Router::new()
        .route("/panel/chats", get(panel::list))
        .route(
            "/panel/chats/{id}",
            get(panel::get).put(panel::put).delete(panel::delete),
        )
        .with_state(panel::chats_dir());
    let router = Router::new()
        .route("/", get(panel::page))
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .with_state(app)
        .merge(chats)
        .layer(DefaultBodyLimit::max(256 << 20)); // a 1M-token conversation is MBs of JSON, more with pictures
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .expect("q4serve: cannot bind the port");
    eprintln!("q4serve: listening on 127.0.0.1:{port}, {sessions} sessions of {max_ctx} cells");
    axum::serve(listener, router).await.expect("q4serve: server failed");
}
