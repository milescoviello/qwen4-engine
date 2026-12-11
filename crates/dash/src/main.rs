//! q4dash: the console page, up whether the engine runs or not. Its status is the engine's own (the first of
//! Q4_ENGINE's comma-separated addresses that answers, 127.0.0.1:8092 by default) when an engine answers, else an empty one marked "engine": "down"; both carry the GPU's reading
//! (NVML). It never loads CUDA or the model: a few MB, and idle while no page asks. Q4_DASH_HOST (127.0.0.1) and
//! Q4_DASH_PORT (8090) set where it listens.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::response::Html;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const PAGE: &str = include_str!("../../server/src/panel.html");

struct App {
    engine: String,
    gpu: Option<q4nvml::Gpu>,
}

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

/// the engine's /v1/status, or None when it does not answer within a second
async fn engine_status(addr: &str) -> Option<Value> {
    let get = async {
        let mut s = TcpStream::connect(addr).await.ok()?;
        s.write_all(b"GET /v1/status HTTP/1.0\r\nHost: engine\r\n\r\n")
            .await
            .ok()?;
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).await.ok()?;
        let at = buf.windows(4).position(|w| w == b"\r\n\r\n")?;
        serde_json::from_slice::<Value>(&buf[at + 4..]).ok()
    };
    tokio::time::timeout(Duration::from_secs(1), get).await.ok().flatten()
}

fn down() -> Value {
    json!({"service": "q4serve", "engine": "down", "model": "engine stopped",
           "concurrency": {"serving": 0, "busy": 0, "queued": 0}, "max_context": 0, "vram_cells": 0, "uptime_s": 0,
           "generated": 0, "read": 0, "sessions": [], "requests": [], "lines": [], "experts": [],
           "totals": {"requests": 0, "input": 0, "cached": 0, "output": 0, "rounds": 0, "prefill_s": 0.0,
                      "decode_s": 0.0, "best_decode": 0.0, "best_read": 0.0},
           "vram_mib": {"free": 0, "total": 0}})
}

async fn status(State(a): State<Arc<App>>) -> Json<Value> {
    let mut st = None;
    for addr in a.engine.split(',') {
        st = engine_status(addr.trim()).await;
        if st.is_some() {
            break;
        }
    }
    // an engine's status over the empty one, so fields an older engine lacks read as empty
    let mut st = match st {
        Some(Value::Object(m)) => {
            let mut base = down();
            base["engine"] = json!("up");
            for (k, v) in m {
                base[k.as_str()] = v;
            }
            base
        }
        _ => down(),
    };
    st["dash"] = json!(true);
    st["gpu"] = match a.gpu.as_ref().map(|g| g.read()) {
        Some(Ok(r)) => json!({"name": r.name, "mem_used_mib": r.mem_used_mib, "mem_total_mib": r.mem_total_mib,
                              "load_pct": r.load_pct, "mem_load_pct": r.mem_load_pct, "power_w": r.power_w,
                              "temp_c": r.temp_c, "sm_mhz": r.sm_mhz, "mem_mhz": r.mem_mhz}),
        Some(Err(e)) => json!({"error": e}),
        None => json!({"error": "NVML did not start"}),
    };
    Json(st)
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let gpu = match q4nvml::Gpu::open() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("q4dash: {e}; the GPU's reading is left out");
            None
        }
    };
    let app = Arc::new(App {
        engine: env("Q4_ENGINE", "127.0.0.1:8092"),
        gpu,
    });
    let router = Router::new()
        .route("/", get(|| async { Html(PAGE) }))
        .route("/v1/status", get(status))
        .with_state(app);
    let (host, port) = (env("Q4_DASH_HOST", "127.0.0.1"), env("Q4_DASH_PORT", "8090"));
    let listener = tokio::net::TcpListener::bind(format!("{host}:{port}"))
        .await
        .expect("q4dash: cannot bind the address");
    eprintln!("q4dash: listening on {host}:{port}");
    axum::serve(listener, router).await.expect("q4dash: server failed");
}
