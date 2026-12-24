mod api;
mod blocks;
mod openai;
mod out;
mod panel;
mod park;
mod pixels;
mod replies;
mod sched;
mod sizes;

use std::convert::Infallible;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use q4tok::template::{render, Effort, ImageTokens, IMAGE_MARK};
use q4tok::{Family, Tokenizer};
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;

struct App {
    jobs: Mutex<mpsc::Sender<sched::Work>>,
    tok: Tokenizer,
    stats: Arc<Mutex<sched::Stats>>,
    marks: out::Marks,
    think_begin: u32,
    loop_guard: bool,
    filler: ([i32; 8], i32),
    max_ctx: usize,
    sessions: usize,
    vram_cells: usize,
    model: String,
    log: panel::Log,
    t0: Instant,
    replies: Mutex<replies::Replies>,
    vision: bool,
}

fn filler_tokens(tok: &Tokenizer) -> ([i32; 8], i32) {
    let mut f = ([-1; 8], 0);
    for id in 0..tok.n_vocab() as u32 {
        let b = tok.token_bytes(id);
        let t = String::from_utf8_lossy(&b);
        let t = t.trim();
        let mut c = t.chars();
        if t.len() >= 3 && matches!(c.next(), Some('h' | 'H')) && c.all(|x| x == 'm') {
            assert!(f.1 < 8, "the vocabulary has more than 8 filler tokens");
            f.0[f.1 as usize] = id as i32;
            f.1 += 1;
        }
    }
    f
}

fn loop_guard() -> bool {
    match env("Q4_LOOP_GUARD", "0").as_str() {
        "0" => false,
        "1" => true,
        v => panic!("Q4_LOOP_GUARD: 0 or 1, not {v}"),
    }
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
    let m = json!({"type": "model", "id": a.model, "display_name": a.model, "created_at": "2026-12-09T00:00:00Z"});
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
                   "tok_s": s.tok_s, "cells": s.cells, "vram_cells": s.vram_cells})
        })
        .collect();
    let busy = st.sessions.iter().filter(|s| s.busy).count();
    Json(json!({
        "service": "q4serve",
        "concurrency": {"serving": a.sessions, "busy": busy, "queued": st.queued},
        "max_context": a.max_ctx, "vram_cells": a.vram_cells, "model": a.model,
        "uptime_s": a.t0.elapsed().as_secs_f64(), "generated": st.generated, "read": st.read,
        "sessions": ses, "requests": a.log.json(), "totals": a.log.totals(), "lines": a.log.lines(),
        "experts": st.experts, "vram_mib": {"free": st.vram_mib.0, "total": st.vram_mib.1}, "budget": st.budget,
        "expert_cells": {"total": st.cells.total, "uses": st.cells.uses, "tier": st.cells.tier},
        "expert_tiers": {"vram": st.tiers[0], "ram": st.tiers[1], "file": st.tiers[2], "in_ram": st.tiers[3]},
        "expert_bytes": st.expert_bytes, "lookups": st.lookups.map(|l| json!({"vram": l[0], "ram": l[1], "file": l[2]})),
    }))
}

fn see(vision: bool, req: &mut api::Request) -> Result<Vec<Arc<pixels::Image>>, String> {
    let sources = std::mem::take(&mut req.images);
    if sources.is_empty() {
        return Ok(Vec::new());
    }
    if !vision {
        for m in &mut req.messages {
            m.content = m.content.replace(IMAGE_MARK, api::NO_IMAGES);
        }
        return Ok(Vec::new());
    }
    let images = sources
        .iter()
        .map(|s| pixels::of_source(s).map(Arc::new))
        .collect::<Result<Vec<_>, _>>()?;
    let mut next = images.iter();
    for m in &mut req.messages {
        m.images = (0..m.content.matches(IMAGE_MARK).count())
            .map(|_| {
                next.next().map(|i| ImageTokens {
                    cols: i.cols as u32,
                    rows: i.rows as u32,
                    id: i.id,
                })
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("more image marks than images")?;
    }
    Ok(images)
}

fn prompt_of(a: &App, req: &api::Request) -> Result<Vec<i32>, Response> {
    let toks = render(&a.tok, &req.messages, &req.tools, req.effort, true, a.loop_guard)
        .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e.0))?;
    if toks.len() + 9 > a.max_ctx {
        let m = format!("prompt is too long: {} tokens > {} maximum", toks.len(), a.max_ctx - 9);
        return Err(error(StatusCode::BAD_REQUEST, "invalid_request_error", &m));
    }
    Ok(toks.into_iter().map(|t| t as i32).collect())
}

async fn count_tokens(State(a): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let parsed = api::parse(&body, 0, a.tok.family).and_then(|mut r| see(a.vision, &mut r).map(|_| r));
    match parsed {
        Ok(req) => match render(&a.tok, &req.messages, &req.tools, req.effort, true, a.loop_guard) {
            Ok(t) => Json(json!({"input_tokens": t.len()})).into_response(),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e.0),
        },
        Err(e) => error(StatusCode::BAD_REQUEST, "invalid_request_error", &e),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Api {
    Messages,
    Chat,
}

async fn messages(State(a): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    serve(a, body, Api::Messages).await
}

async fn chat_completions(State(a): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    serve(a, body, Api::Chat).await
}

async fn serve(a: Arc<App>, body: Value, kind: Api) -> Response {
    let s = now_ns();
    let t_start = Instant::now();
    let parsed = match kind {
        Api::Messages => api::parse(&body, s, a.tok.family),
        Api::Chat => openai::parse(&body, s, a.tok.family),
    };
    let mut req = match parsed {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", &e),
    };
    if matches!(a.tok.family, Family::Mistral5 | Family::Muse) {
        a.replies.lock().unwrap().apply(&mut req.messages);
    }
    let images = match see(a.vision, &mut req) {
        Ok(i) => i,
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
        sampling: q4sys::Sampling {
            think_end: if a.loop_guard && req.effort != Effort::Off {
                a.marks.think_end as i32
            } else {
                -1
            },
            think_begin: a.think_begin as i32,
            filler: a.filler.0,
            n_filler: a.filler.1,
            stop: [a.marks.eos as i32, -1],
            n_stop: 1,
            ..req.sampling
        },
        max_tokens: req.max_tokens,
        client: body["metadata"]["user_id"].as_str().map(str::to_string),
        images,
        tx,
        at: Instant::now(),
        side_request: req.tools.is_empty() && req.effort == Effort::Off,
    };
    if a.jobs.lock().unwrap().send(sched::Work::Job(job)).is_err() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "the engine is not running",
        );
    }
    // the status code goes out before the stream, so it waits for the scheduler to take or refuse the job
    let first = match rx.recv().await {
        Some(sched::Gen::Refused(m)) => {
            a.log.refused(&m);
            return error(StatusCode::BAD_REQUEST, "invalid_request_error", &m);
        }
        Some(g) => g,
        None => {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "the engine stopped",
            )
        }
    };
    // the Qwen4 prompt opens the reasoning; Mistral 5 opens its own ([THINK])
    let opened = a.marks.think_begin.is_none() && req.effort != Effort::Off;
    let mut parser = out::Parser::new(a.marks, opened, req.schemas.clone(), s);
    let id = match kind {
        Api::Messages => format!("msg_{s:016x}"),
        Api::Chat => format!("chatcmpl-{s:016x}"),
    };
    let model = if req.model.is_empty() {
        a.model.clone()
    } else {
        req.model.clone()
    };
    let app = a.clone();
    let mut chunks = openai::Chunks::new(id.clone(), model.clone(), s / 1_000_000_000);
    let mid = id.clone();
    let (etx, erx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(256);
    let stream = req.stream;
    let task = tokio::spawn(async move {
        let mut blocks = blocks::Blocks::default();
        let (mut input, mut cached, mut output, mut session) = (n_prompt, 0usize, 0usize, 0usize);
        let mut done: Result<sched::Stop, String> = Err("the engine stopped".to_string());
        let mut ended = false;
        let mut t_first = None;
        let mut rounds = 0usize;
        let mut looped = false;
        let mut again = 0usize;
        let mut evicted = 0usize;
        let mut waited = 0f64;
        let mut lookups = None;
        let (mut generated, mut calls) = (Vec::new(), Vec::new());
        let send = |etx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>, name: String, v: String| {
            let ev = if name.is_empty() {
                Event::default().data(v)
            } else {
                Event::default().event(name).data(v)
            };
            let etx = etx.clone();
            async move { etx.send(Ok(ev)).await.is_ok() }
        };
        let mut first = Some(first);
        while let Some(g) = match first.take() {
            Some(g) => Some(g),
            None => rx.recv().await,
        } {
            let mut evs = Vec::new();
            match g {
                sched::Gen::Start {
                    input: i,
                    cached: c,
                    session: sl,
                    again: g,
                    evicted: ev,
                    waited: w,
                } => {
                    (input, cached, session, again, evicted, waited) = (i, c, sl, g, ev, w);
                    let first = match kind {
                        Api::Messages => (
                            "message_start",
                            json!({"type": "message_start", "message": {"id": mid,
                            "type": "message", "role": "assistant", "model": model, "content": [],
                            "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": input - cached,
                            "cache_read_input_tokens": cached, "output_tokens": 0}}}),
                        ),
                        Api::Chat => ("", chunks.start()),
                    };
                    if stream && !send(&etx, first.0.into(), first.1.to_string()).await {
                        break;
                    }
                }
                sched::Gen::Tokens(ts) => {
                    t_first.get_or_insert_with(Instant::now);
                    for t in ts {
                        output += 1;
                        generated.push(t);
                        parser.push(t, &app.tok.token_bytes(t), &mut evs);
                    }
                }
                sched::Gen::Done {
                    stop,
                    rounds: r,
                    loop_closed: closed,
                    lookups: l,
                } => {
                    parser.finish(&mut evs);
                    (done, ended, rounds, looped, lookups) = (Ok(stop), true, r, closed, l);
                }
                sched::Gen::Error(e) | sched::Gen::Refused(e) => (done, ended) = (Err(e), true),
            }
            calls.extend(evs.iter().filter_map(|e| match e {
                out::Ev::Tool(id, ..) => Some(id.clone()),
                _ => None,
            }));
            if matches!(done, Ok(sched::Stop::End)) && matches!(app.tok.family, Family::Mistral5 | Family::Muse) {
                app.replies.lock().unwrap().add(&calls, std::mem::take(&mut generated));
            }
            for ev in evs {
                let out = match kind {
                    Api::Messages => blocks.sse(ev),
                    Api::Chat => chunks.event(ev).map(|c| (String::new(), c)).into_iter().collect(),
                };
                for (name, v) in out {
                    if stream && !send(&etx, name, v.to_string()).await {
                        let gone = Err("the client went away".to_string());
                        return (
                            blocks,
                            chunks,
                            input,
                            cached,
                            output,
                            gone.clone(),
                            gone,
                            Value::Null,
                            Value::Null,
                        );
                    }
                }
            }
            if ended {
                break;
            }
        }
        let first = t_first.unwrap_or_else(Instant::now);
        // the prompt's time is its reading, not the wait for a session other conversations had
        let (prefill_s, decode_s) = (
            ((first - t_start).as_secs_f64() - waited).max(0.0),
            first.elapsed().as_secs_f64(),
        );
        let (usage, timings) = (
            openai::usage(input, cached, output),
            openai::timings(input, cached, output, prefill_s, decode_s),
        );
        if stream {
            match (&done, kind) {
                (Ok(stop), Api::Messages) => {
                    let why = blocks::stop_reason(*stop, parser.tools);
                    let d = json!({"type": "message_delta", "delta": {"stop_reason": why, "stop_sequence": null},
                        "usage": {"output_tokens": output}});
                    send(&etx, "message_delta".into(), d.to_string()).await;
                    send(&etx, "message_stop".into(), json!({"type": "message_stop"}).to_string()).await;
                }
                (Err(e), Api::Messages) => {
                    let ev = json!({"type": "error", "error": {"type": "api_error", "message": e}});
                    send(&etx, "error".into(), ev.to_string()).await;
                }
                (Ok(stop), Api::Chat) => {
                    let why = openai::finish_reason(*stop, parser.tools);
                    for c in chunks.end(why, usage.clone(), timings.clone()) {
                        send(&etx, String::new(), c.to_string()).await;
                    }
                    send(&etx, String::new(), "[DONE]".into()).await;
                }
                (Err(e), Api::Chat) => {
                    let ev = json!({"error": {"type": "api_error", "message": e}});
                    send(&etx, String::new(), ev.to_string()).await;
                    send(&etx, String::new(), "[DONE]".into()).await;
                }
            }
        }
        let reason = done.clone().map(|s| blocks::stop_reason(s, parser.tools).to_string());
        let stop = reason.clone().unwrap_or_else(|e| format!("error: {e}"));
        let line = format!(
            "q4serve: request: {input} prompt tokens ({cached} cached) in {prefill_s:.2} s, \
             {output} out in {decode_s:.2} s ({rounds} rounds), {stop}, session {session}{}{}{}{}",
            if waited >= 0.05 {
                format!(" after {waited:.2} s waiting for it")
            } else {
                String::new()
            },
            if looped { ", reasoning loop closed" } else { "" },
            if again > 0 {
                format!(", {again} read again")
            } else {
                String::new()
            },
            if evicted > 0 {
                format!(", {evicted} other conversation(s) parked for room")
            } else {
                String::new()
            }
        );
        eprintln!("{line}");
        let at_ms = now_ns() / 1_000_000;
        app.log.line(at_ms, &line);
        app.log.push(panel::Record {
            id: 0,
            session,
            at_ms,
            input,
            cached,
            output,
            rounds,
            prefill_s,
            decode_s,
            waited,
            stop,
            looped,
            again,
            evicted,
            lookups,
            path: match kind {
                Api::Messages => "/v1/messages",
                Api::Chat => "/v1/chat/completions",
            },
        });
        let finish = done.map(|s| openai::finish_reason(s, parser.tools).to_string());
        (blocks, chunks, input, cached, output, reason, finish, usage, timings)
    });
    if stream {
        return Sse::new(ReceiverStream::new(erx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    drop(erx);
    match task.await {
        Ok((blocks, _, input, cached, output, Ok(reason), _, _, _)) if kind == Api::Messages => Json(
            json!({"id": id, "type": "message", "role": "assistant", "model": a.model,
                "content": blocks.content, "stop_reason": reason, "stop_sequence": null,
                "usage": {"input_tokens": input - cached, "cache_read_input_tokens": cached, "output_tokens": output}}),
        )
        .into_response(),
        Ok((_, chunks, .., Ok(finish), usage, timings)) => Json(chunks.whole(&finish, usage, timings)).into_response(),
        Ok((.., Err(e), _, _)) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &e.to_string()),
    }
}

fn render_stdin() {
    let tok = Tokenizer::open(&need("Q4_MODEL")).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    let mut text = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).expect("q4serve render: stdin");
    let body: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        eprintln!("q4serve render: not JSON: {e}");
        std::process::exit(1)
    });
    let vision = tok.family == Family::Mistral5;
    let ids = api::parse(&body, 0, tok.family)
        .and_then(|mut r| see(vision, &mut r).map(|_| r))
        .and_then(|r| render(&tok, &r.messages, &r.tools, r.effort, true, loop_guard()).map_err(|e| e.0))
        .unwrap_or_else(|e| {
            eprintln!("q4serve render: {e}");
            std::process::exit(1)
        });
    println!(
        "{}",
        ids.iter()
            .map(|&t| (t as i32).to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
}

#[tokio::main]
async fn main() {
    if std::env::args().nth(1).as_deref() == Some("render") {
        return render_stdin();
    }
    let model = need("Q4_MODEL");
    let port: u16 = env("Q4_PORT", "8092").parse().expect("Q4_PORT: a port");
    let sessions: usize = env("Q4_SESSIONS", "4").parse().expect("Q4_SESSIONS: 1 to 4");
    let max_ctx: usize = env("Q4_CTX", "262144").parse().expect("Q4_CTX: cells a session");
    let vram: usize = env("Q4_VRAM_CELLS", "0").parse().expect("Q4_VRAM_CELLS: cells");
    let aux_ctx: usize = env("Q4_AUX_CTX", "0").parse().expect("Q4_AUX_CTX: cells");
    let aux_vram: usize = env("Q4_AUX_VRAM_CELLS", "0").parse().expect("Q4_AUX_VRAM_CELLS: cells");
    let total: usize = env("Q4_TOTAL_CTX", "0").parse().expect("Q4_TOTAL_CTX: cells");
    let ram_free_gb: f64 = env("Q4_RAM_FREE_GB", "4").parse().expect("Q4_RAM_FREE_GB: GiB");
    let ram_free = (ram_free_gb * (1u64 << 30) as f64) as u64;
    let decode_share: f64 = env("Q4_DECODE_SHARE", "0.5")
        .parse()
        .expect("Q4_DECODE_SHARE: 0 to 0.9");
    if !(0.0..=0.9).contains(&decode_share) {
        eprintln!("q4serve: Q4_DECODE_SHARE is 0 to 0.9");
        std::process::exit(1);
    }
    if total > 0 && sched::mem_available().is_none() {
        eprintln!("q4serve: cannot read the available RAM (/proc/meminfo) that Q4_RAM_FREE_GB keeps");
        std::process::exit(1);
    }
    let hot_s: u64 = env("Q4_HOT_S", "60").parse().expect("Q4_HOT_S: seconds");
    let park_gb: u64 = env("Q4_PARK_GB", "16").parse().expect("Q4_PARK_GB: GB");
    let vram_free: usize = env("Q4_VRAM_FREE_MIB", "500").parse().expect("Q4_VRAM_FREE_MIB: MiB");
    let loop_guard = loop_guard();
    let tok = Tokenizer::open(&model).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    let id = |t: &str| tok.id(t).unwrap_or_else(|| panic!("the vocabulary has no {t}"));
    let tok_family = tok.family;
    let (drafter, vocab) = match tok.family {
        Family::Qwen4 => (std::env::var("Q4_DF2").ok(), std::env::var("Q4_DF2_VOCAB").ok()),
        Family::Muse => (std::env::var("Q4_DF2").ok(), None),
        Family::Mistral5 => (None, None),
    };
    let (think_begin, filler, marks, open) = match tok.family {
        Family::Qwen4 => {
            let marks = out::Marks {
                think_begin: None,
                think_end: id("</think>"),
                call: id("<tool_call>"),
                call_end: Some(id("</tool_call>")),
                args: None,
                eos: tok.eos,
                muse: None,
            };
            (id("<think>"), filler_tokens(&tok), marks, id("<|im_start|>") as i32)
        }
        Family::Mistral5 => {
            let marks = out::Marks {
                think_begin: Some(id("[THINK]")),
                think_end: id("[/THINK]"),
                call: id("[TOOL_CALLS]"),
                call_end: None,
                args: Some(id("[ARGS]")),
                eos: tok.eos,
                muse: None,
            };
            (id("[THINK]"), ([-1; 8], 0), marks, id("[INST]") as i32)
        }
        Family::Muse => {
            let marks = out::Marks {
                think_begin: None,
                think_end: id("<|eom|>"),
                call: u32::MAX,
                call_end: None,
                args: None,
                // the GGUF's eos is <|end_of_text|>, which no turn ends with
                eos: id("<|eot|>"),
                muse: Some(out::MuseMarks {
                    start: id("<|start|>"),
                    message: id("<|message|>"),
                    eom: id("<|eom|>"),
                }),
            };
            (id("<|start|>"), ([-1; 8], 0), marks, id("<|start|>") as i32)
        }
    };
    let expert_profile = std::env::var("Q4_EXPERT_PROFILE").ok();
    let experts = q4sys::Experts {
        vram_mib: env("Q4_EXPERT_VRAM_MIB", "0").parse().expect("Q4_EXPERT_VRAM_MIB: MiB"),
        profile: expert_profile.as_deref(),
        prefill_chunks: env("Q4_PREFILL_CHUNKS", "1")
            .parse()
            .expect("Q4_PREFILL_CHUNKS: chunks"),
        adapt: env("Q4_EXPERT_ADAPT", "0") != "0",
        cpu_threads: env("Q4_CPU_EXPERTS", "0").parse().expect("Q4_CPU_EXPERTS: threads"),
    };
    let cfg = q4sys::Config {
        model: &model,
        drafter: drafter.as_deref(),
        draft_vocab: vocab.as_deref(),
        sessions,
        max_ctx,
        vram_cells: vram,
        vram_free_mib: vram_free,
        aux_ctx,
        aux_vram,
        resizable: total > 0,
        experts,
        row_attention: env("Q4_ATTN_TOK", "0") != "0",
    };
    let engine = q4sys::Engine::open(&cfg).unwrap_or_else(|e| {
        eprintln!("q4serve: {e}");
        std::process::exit(1)
    });
    if drafter.is_none() && tok_family == Family::Qwen4 {
        eprintln!("q4serve: no drafter (Q4_DF2, Q4_DF2_VOCAB): drafts are copies from the session's context");
    }
    let vram_cells = engine.vram_cells();
    let vision = engine.has_vision();
    let sizes: Vec<String> = (0..sessions)
        .map(|i| {
            let (cells, vram) = engine.session_ctx(i);
            format!("{cells} cells ({vram} in VRAM)")
        })
        .collect();
    if total > 0 {
        eprintln!("q4serve: {sessions} sessions sized as used, {total} cells shared, each up to {max_ctx}");
    } else {
        eprintln!(
            "q4serve: sessions of {}, {vram_free} MiB of VRAM kept free",
            sizes.join(", ")
        );
    }
    let stats = Arc::new(Mutex::new(sched::Stats::default()));
    let (jtx, jrx) = mpsc::channel();
    let eos = marks.eos as i32;
    let st = stats.clone();
    let hot = std::time::Duration::from_secs(hot_s);
    let call = if marks.muse.is_some() { -1 } else { marks.call as i32 };
    let img_end = match tok_family {
        Family::Mistral5 => id("[IMG_END]") as i32,
        _ => -1,
    };
    let bytes: Vec<Vec<u8>> = (0..tok.n_vocab() as u32).map(|t| tok.token_bytes(t)).collect();
    let park_free: u64 = env("Q4_PARK_FREE_GB", "20").parse().expect("Q4_PARK_FREE_GB: GB");
    let park = (park_gb > 0).then(|| park_store(&model, park_gb, park_free));
    let parked = park.as_ref().map_or(0, |p| p.len());
    let replies_file = park.as_ref().map(|p| {
        let mut f = p.dir().as_os_str().to_owned();
        f.push(".replies.json");
        std::path::PathBuf::from(f)
    });
    let replies = match replies_file.as_deref().map(replies::Replies::load) {
        Some(Ok(r)) => r,
        Some(Err(e)) => {
            eprintln!("q4serve: the replies table not read ({e}); starting without it");
            replies::Replies::default()
        }
        None => replies::Replies::default(),
    };
    let engine = std::thread::spawn(move || {
        sched::run(
            engine,
            jrx,
            sched::Tokens {
                eos,
                open,
                call,
                img_end,
                bytes,
            },
            sched::Budget {
                total,
                ram_free,
                decode_share,
            },
            hot,
            park,
            st,
        )
    });
    let stop_tx = jtx.clone();
    let app = Arc::new(App {
        jobs: Mutex::new(jtx),
        tok,
        stats,
        marks,
        think_begin,
        loop_guard,
        filler,
        max_ctx,
        sessions,
        vram_cells,
        model: env(
            "Q4_MODEL_NAME",
            match tok_family {
                Family::Qwen4 => "qwen4-35b-a3b",
                Family::Mistral5 => "nemochonk-nano",
                Family::Muse => "muse-glimmer",
            },
        ),
        log: panel::Log::default(),
        t0: Instant::now(),
        replies: Mutex::new(replies),
        vision,
    });
    let chats = Router::new()
        .route("/panel/chats", get(panel::list))
        .route(
            "/panel/chats/{id}",
            get(panel::get).put(panel::put).delete(panel::delete),
        )
        .with_state(panel::chats_dir());
    let kept = app.clone();
    let router = Router::new()
        .route("/", get(panel::page))
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/messages", post(messages))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .with_state(app)
        .merge(chats)
        .layer(DefaultBodyLimit::max(256 << 20));
    let host = env("Q4_HOST", "127.0.0.1");
    let listener = tokio::net::TcpListener::bind((host.as_str(), port))
        .await
        .expect("q4serve: cannot bind the address");
    eprintln!("q4serve: listening on {host}:{port}, {sessions} sessions of {max_ctx} cells, {parked} parked");
    let stop = stop_tx;
    let shutdown = async move {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("q4serve: the stop signal");
        tokio::select! {
            _ = term.recv() => {}
            _ = tokio::signal::ctrl_c() => {}
        }
        eprintln!("q4serve: stopping (the sessions parked first)");
        let _ = stop.send(sched::Work::Stop);
    };
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await
        .expect("q4serve: server failed");
    let _ = engine.join();
    if let Some(path) = replies_file {
        if let Err(e) = kept.replies.lock().unwrap().save(&path) {
            eprintln!("q4serve: the replies table not saved: {e}");
        }
    }
}

fn park_store(model: &str, gb: u64, free_gb: u64) -> park::Store {
    let meta = std::fs::metadata(model).unwrap_or_else(|e| {
        eprintln!("q4serve: {model}: {e}");
        std::process::exit(1)
    });
    let since = |t: std::io::Result<SystemTime>| t.ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    let name = std::path::Path::new(model)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model");
    let id = format!(
        "{name}-{}-{}",
        meta.len(),
        since(meta.modified()).map_or(0, |d| d.as_secs())
    );
    let base = std::env::var("Q4_PARK")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::var("XDG_CACHE_HOME")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| std::path::PathBuf::from(env("HOME", ".")).join(".cache"))
                .join("q4serve/park")
        });
    park::Store::open(base.join(id), gb << 30, free_gb << 30).unwrap_or_else(|e| {
        eprintln!("q4serve: the parked conversations: {e}");
        std::process::exit(1)
    })
}
