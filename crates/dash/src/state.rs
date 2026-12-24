//! The state Basalt's console view draws, built once a second from the engine's /v1/status, the GPU's reading and the
//! host's while a page follows it: live state and rates, slots, recent requests, the best runs, totals, the expert map,
//! hardware and a minute of history.

use std::collections::VecDeque;
use std::time::Instant;

use serde_json::{json, Value};

use crate::sys;

const HIST: usize = 60; // seconds of history the charts show

/// What the last sample left for the next one: counters to take rates from, and the history
#[derive(Default)]
pub struct Sampler {
    last: Option<Counters>,
    recent: Vec<f64>, // each map cell's lookups a second, smoothed over about ten seconds
    tok_s: VecDeque<Option<f64>>,
    prefill: VecDeque<Option<f64>>,
    util: VecDeque<Option<f64>>,
    power: VecDeque<Option<f64>>,
    temp: VecDeque<Option<f64>>,
    disk: VecDeque<Option<f64>>,
    slots: Vec<VecDeque<Option<f64>>>,
}

struct Counters {
    at: Instant,
    generated: u64,
    read: u64,
    per_session: Vec<u64>,
    cells: Vec<u64>,
    cpu: Option<(u64, u64)>,
    disk: Option<u64>,
}

fn push(q: &mut VecDeque<Option<f64>>, v: Option<f64>) {
    if q.len() == HIST {
        q.pop_front();
    }
    q.push_back(v);
}

fn u(v: &Value) -> u64 {
    v.as_u64().unwrap_or(0)
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

/// rates a second between two readings of a counter
fn rate(now: u64, then: u64, dt: f64) -> f64 {
    now.saturating_sub(then) as f64 / dt
}

/// A control in flight from the page (a model starting or stopping), for the models list
pub struct Pending {
    pub model: String,
    pub load: bool,
    pub error: Option<String>,
}

impl Sampler {
    /// one sample: `st` the engine's status (None while no engine answers), `gpu` the GPU's reading
    pub fn frame(&mut self, st: Option<&Value>, gpu: Option<&q4nvml::Reading>, ctl: &Ctl) -> Value {
        let now = Instant::now();
        let empty = json!({});
        let s = st.unwrap_or(&empty);
        let sessions = s["sessions"].as_array().cloned().unwrap_or_default();
        let c = Counters {
            at: now,
            generated: u(&s["generated"]),
            read: u(&s["read"]),
            per_session: sessions.iter().map(|x| u(&x["generated"])).collect(),
            cells: s["expert_cells"]["uses"]
                .as_array()
                .map_or_else(Vec::new, |a| a.iter().map(u).collect()),
            cpu: sys::cpu_jiffies(),
            disk: sys::disk_read_bytes(),
        };
        let last = self
            .last
            .take()
            .filter(|l| l.generated <= c.generated && l.read <= c.read);
        let dt = last.as_ref().map(|l| (now - l.at).as_secs_f64().max(1e-3));
        let busy = |x: &Value| x["busy"].as_bool() == Some(true);
        let reading = sessions.iter().any(|x| busy(x) && u(&x["reading"]) > 0);
        let writing = sessions.iter().any(|x| busy(x) && u(&x["reading"]) == 0);
        let gen_rate = last.as_ref().zip(dt).map(|(l, dt)| rate(c.generated, l.generated, dt));
        let read_rate = last.as_ref().zip(dt).map(|(l, dt)| rate(c.read, l.read, dt));
        let routed: Vec<f64> = match (&last, dt) {
            (Some(l), Some(dt)) if l.cells.len() == c.cells.len() => {
                c.cells.iter().zip(&l.cells).map(|(a, b)| rate(*a, *b, dt)).collect()
            }
            _ => vec![0.0; c.cells.len()],
        };
        if self.recent.len() != routed.len() {
            self.recent = routed.clone();
        }
        for (r, x) in self.recent.iter_mut().zip(&routed) {
            *r += (x - *r) * 0.1;
        }
        let slot_rates: Vec<f64> = sessions
            .iter()
            .enumerate()
            .map(|(i, x)| match (&last, dt) {
                (Some(l), Some(dt)) if busy(x) && i < l.per_session.len() => {
                    rate(c.per_session[i], l.per_session[i], dt)
                }
                _ => 0.0,
            })
            .collect();
        let cpu = match (&last, c.cpu) {
            (
                Some(Counters {
                    cpu: Some((a0, i0)), ..
                }),
                Some((a1, i1)),
            ) if a1 > *a0 => Some(100.0 * (1.0 - (i1 - i0) as f64 / (a1 - a0) as f64)),
            _ => None,
        };
        let disk_mb = match (&last, c.disk, dt) {
            (Some(Counters { disk: Some(d0), .. }), Some(d1), Some(dt)) => Some(rate(d1, *d0, dt) / 1e6),
            _ => None,
        };
        push(
            &mut self.tok_s,
            Some(if writing { gen_rate.unwrap_or(0.0) } else { 0.0 }),
        );
        push(
            &mut self.prefill,
            Some(if reading { read_rate.unwrap_or(0.0) } else { 0.0 }),
        );
        push(&mut self.util, gpu.map(|g| g.load_pct as f64));
        push(&mut self.power, gpu.map(|g| g.power_w));
        push(&mut self.temp, gpu.map(|g| g.temp_c as f64));
        push(&mut self.disk, disk_mb);
        self.slots.resize_with(sessions.len(), VecDeque::new);
        for (q, r) in self.slots.iter_mut().zip(&slot_rates) {
            push(q, Some(*r));
        }
        let starting = ctl.pending.as_ref().is_some_and(|p| p.load && p.error.is_none()) || ctl.test.is_some();
        let state = if starting && st.is_none() {
            "loading"
        } else if st.is_none() {
            "unloaded"
        } else if writing {
            "generating"
        } else if reading {
            "reading"
        } else {
            "idle"
        };
        let tok = if writing { gen_rate } else { None };
        let pre = if reading { read_rate } else { None };
        let frame = Frame {
            s,
            st: st.is_some(),
            sessions: &sessions,
            slot_rates: &slot_rates,
            gpu,
            cpu,
            disk_mb,
        };
        let out = json!({
            "live": frame.live(state, tok, pre),
            "engine": frame.engine(),
            "slots": frame.slots(),
            "requests": requests(&s["requests"]),
            "best": best(&s["totals"]),
            "totals": totals(s),
            "started": started(s),
            "conversation": {},
            "experts_map": self.map(s, &routed),
            "gaps": null,
            "hardware": frame.hardware(),
            "hardware_static": {"gpus": gpu.map_or_else(Vec::new, |g| vec![json!({"index": 0, "name": g.name})]),
                                "cpu_name": sys::cpu_name(), "driver": null},
            "history": self.history(),
            "models": ctl.models(st.map(|s| s["model"].as_str().unwrap_or_default()), u(&s["max_context"])),
            "swap": null,
        });
        self.last = Some(c);
        out
    }

    fn map(&self, s: &Value, routed: &[f64]) -> Value {
        let cells = &s["expert_cells"];
        let total = u(&cells["total"]);
        if total == 0 {
            return Value::Null;
        }
        json!({"kind": "experts", "total": total, "tier": cells["tier"], "recent": self.recent, "routed": routed})
    }

    fn history(&self) -> Value {
        json!({"tok_s": self.tok_s, "prefill_tok_s_mean": self.prefill,
               "gpus": [{"index": 0, "util": self.util, "power": self.power, "temp": self.temp}],
               "slot_tok_s": self.slots, "disk_read_mb": self.disk})
    }
}

/// What the models list needs from the page's controls: the models it may start, and the control in flight
pub struct Ctl {
    pub names: Vec<String>,
    pub pending: Option<Pending>,
    /// a test running now (its name, from the test log), shown as loading while no server answers
    pub test: Option<String>,
}

impl Ctl {
    pub fn models(&self, served: Option<&str>, ctx: u64) -> Value {
        let mut names = self.names.clone();
        if let Some(m) = served.filter(|m| !m.is_empty() && !names.iter().any(|n| n == m)) {
            names.insert(0, m.to_string());
        }
        let testing = self.test.as_ref().filter(|_| served.is_none());
        if let Some(t) = testing {
            names.insert(0, t.clone());
        }
        let rows: Vec<Value> = names
            .iter()
            .map(|n| {
                let p = self.pending.as_ref().filter(|p| &p.model == n);
                let status = match (p, served == Some(n.as_str())) {
                    _ if testing == Some(n) => json!({"value": "loading"}),
                    (Some(Pending { error: Some(e), .. }), _) => json!({"value": "failed", "error": e}),
                    (Some(Pending { load: true, .. }), false) => json!({"value": "loading"}),
                    (_, true) => json!({"value": "loaded"}),
                    _ => json!({"value": "unloaded"}),
                };
                let mut row = json!({"id": n, "object": "model", "status": status});
                if served == Some(n.as_str()) {
                    row["context_length"] = json!(ctx);
                }
                row
            })
            .collect();
        Value::Array(rows)
    }
}

struct Frame<'a> {
    s: &'a Value,
    st: bool,
    sessions: &'a [Value],
    slot_rates: &'a [f64],
    gpu: Option<&'a q4nvml::Reading>,
    cpu: Option<f64>,
    disk_mb: Option<f64>,
}

impl Frame<'_> {
    fn busy(&self) -> Vec<&Value> {
        self.sessions
            .iter()
            .filter(|x| x["busy"].as_bool() == Some(true))
            .collect()
    }

    fn live(&self, state: &str, tok_s: Option<f64>, prefill: Option<f64>) -> Value {
        let busy = self.busy();
        let first = busy.first();
        let queued = u(&self.s["concurrency"]["queued"]);
        let total = u(&self.s["concurrency"]["serving"]).max(1);
        let budget = u(&self.s["budget"]);
        json!({
            "state": state,
            "prompt_tokens": first.map(|x| (u(&x["position"]) + u(&x["reading"])).saturating_sub(u(&x["generated"]))),
            "generated": first.map(|x| u(&x["generated"])),
            "elapsed_s": null, "phase": null,
            "tok_s": tok_s, "prefill_tok_s_mean": prefill,
            "load": if state == "loading" { json!({"kind": "weights", "percent": null}) } else { Value::Null },
            "queued": queued,
            "slots": {"total": total, "active": busy.len(), "queue_depth": queued},
            "queue": [],
            "kv": {"used_tokens": busy.iter().map(|x| u(&x["position"])).sum::<u64>(),
                   "capacity_tokens": if budget > 0 { json!(budget) } else { Value::Null }},
            "preempted": null,
        })
    }

    fn engine(&self) -> Value {
        if !self.st {
            return json!({});
        }
        let (t, bytes) = (&self.s["expert_tiers"], u(&self.s["expert_bytes"]));
        let file = u(&t["file"]);
        let spill = if file > 0 && bytes > 0 {
            json!({"experts": file, "bytes": file * bytes})
        } else {
            Value::Null
        };
        json!({"model": self.s["model"], "max_context": self.s["max_context"], "spill": spill,
               "expert_slots": t["vram"], "expert_total": self.s["expert_cells"]["total"]})
    }

    fn slots(&self) -> Value {
        let model = &self.s["model"];
        let ctx = u(&self.s["max_context"]);
        let rows: Vec<Value> = self
            .sessions
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let (busy, pos, left, gen) = (
                    x["busy"].as_bool() == Some(true),
                    u(&x["position"]),
                    u(&x["reading"]),
                    u(&x["generated"]),
                );
                let state = if !busy {
                    "idle"
                } else if left > 0 {
                    "prefill"
                } else {
                    "decoding"
                };
                json!({"id": i, "n_ctx": if u(&x["cells"]) > 0 { u(&x["cells"]) } else { ctx },
                       "is_processing": busy, "state": state,
                       "api": if busy { json!("anthropic") } else { Value::Null },
                       "model": if busy { model.clone() } else { Value::Null },
                       "tok_s": if state == "decoding" { self.slot_rates.get(i).copied().unwrap_or(0.0) } else { 0.0 },
                       "generated": gen, "max_tokens": null,
                       "prompt_tokens": if busy { (pos + left).saturating_sub(gen) } else { 0 },
                       "prefill_done": if busy { json!(pos) } else { Value::Null },
                       "reused": null, "ttft_s": null, "draft_len": null, "ctx_used": pos,
                       "drafts_offered": null, "drafts_accepted": null, "started": null,
                       "path": if busy { json!("/v1/messages") } else { Value::Null },
                       "prompt_ms": null, "accept_pos": null, "accept_hist": null, "hit": null})
            })
            .collect();
        Value::Array(rows)
    }

    fn hardware(&self) -> Value {
        let (t, bytes) = (&self.s["expert_tiers"], u(&self.s["expert_bytes"]));
        let gpus: Vec<Value> = self
            .gpu
            .map(|g| {
                let used = g.mem_used_mib << 20;
                let experts = u(&t["vram"]) * bytes;
                let parts =
                    (bytes > 0 && self.st).then(|| json!({"experts": experts, "other": used.saturating_sub(experts)}));
                json!({"index": 0, "util": g.load_pct, "mem_used": used, "mem_total": g.mem_total_mib << 20,
                       "power": g.power_w, "power_limit": null, "temp": g.temp_c, "sm_clock": g.sm_mhz,
                       "mem_clock": g.mem_mhz, "vram_parts": parts,
                       "expert_slots": if self.st { t["vram"].clone() } else { Value::Null }})
            })
            .into_iter()
            .collect();
        let ram = sys::ram();
        let ram_parts = ram.as_ref().filter(|_| bytes > 0 && self.st).map(|r| {
            let experts = u(&t["in_ram"]) * bytes;
            json!({"experts": experts, "other": r.used.saturating_sub(experts), "page_cache": r.cached})
        });
        json!({"gpus": gpus, "cpu": self.cpu, "cpu_ccd": [],
               "ram_used": ram.as_ref().map(|r| r.used), "ram_total": ram.as_ref().map(|r| r.total),
               "ram_parts": ram_parts, "disk_read_mb": self.disk_mb})
    }
}

fn finish(stop: &str) -> &'static str {
    match stop {
        "max_tokens" => "length",
        s if s.starts_with("error") => "error",
        _ => "stop",
    }
}

fn requests(rs: &Value) -> Value {
    let rows: Vec<Value> = rs
        .as_array()
        .map_or(&[][..], |a| a.as_slice())
        .iter()
        .map(|r| {
            let (pre, dec, out) = (f(&r["prefill_s"]), f(&r["decode_s"]), u(&r["output"]));
            let l = r["lookups"].as_array().map(|a| a.iter().map(u).collect::<Vec<u64>>());
            let all = l.as_ref().map_or(0, |l| l.iter().sum::<u64>());
            let share = |k: usize| l.as_ref().filter(|_| all > 0).map(|l| l[k] as f64 / all as f64);
            json!({"id": r["id"], "time": u(&r["at_ms"]) as f64 / 1000.0 - pre - dec, "slot": r["session"],
                   "api": if r["path"] == "/v1/chat/completions" { "openai" } else { "anthropic" },
                   "path": r["path"].as_str().unwrap_or("/v1/messages"), "output_tokens": out,
                   "decode_tok_s": (dec > 0.0 && out > 0).then(|| out as f64 / dec),
                   "duration_s": pre + dec, "finish": finish(r["stop"].as_str().unwrap_or_default()),
                   "prompt_tokens": r["input"], "reused": r["cached"], "prompt_ms": pre * 1000.0, "ttft_s": pre,
                   "hit_rate": share(0), "ssd_share": share(2)})
        })
        .collect();
    Value::Array(rows)
}

fn best(t: &Value) -> Value {
    let mut b = json!({});
    if f(&t["best_decode"]) > 0.0 {
        let r = &t["best_decode_req"];
        b["decode"] = json!({"tok_s": t["best_decode"], "id": r[0], "time": u(&r[1]) as f64 / 1000.0,
                             "output_tokens": r[2]});
    }
    if f(&t["best_read"]) > 0.0 {
        let r = &t["best_read_req"];
        b["prefill"] = json!({"tok_s": t["best_read"], "id": r[0], "time": u(&r[1]) as f64 / 1000.0,
                              "read_tokens": r[2]});
    }
    b
}

fn started(s: &Value) -> Value {
    let up = f(&s["uptime_s"]);
    if up <= 0.0 {
        return Value::Null;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    json!((now - up) as u64)
}

fn totals(s: &Value) -> Value {
    let t = &s["totals"];
    json!({"since": started(s), "requests": t["requests"], "prompt": t["input"], "reused": t["cached"],
           "written": t["output"], "prompt_ms": f(&t["prefill_s"]) * 1000.0, "decode_ms": f(&t["decode_s"]) * 1000.0})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status() -> Value {
        json!({"model": "m", "max_context": 1000, "uptime_s": 10.0, "generated": 50, "read": 400,
               "concurrency": {"serving": 1, "busy": 1, "queued": 0}, "budget": 0,
               "sessions": [{"busy": true, "position": 420, "reading": 0, "generated": 20, "cells": 1000}],
               "expert_cells": {"total": 1152, "uses": [5, 7], "tier": [0, 3]},
               "expert_tiers": {"vram": 10, "ram": 5, "file": 2, "in_ram": 8}, "expert_bytes": 100,
               "requests": [{"id": 3, "session": 0, "at_ms": 20_000, "input": 400, "cached": 100, "output": 60,
                             "prefill_s": 1.0, "decode_s": 2.0, "stop": "max_tokens", "lookups": [6, 2, 2]}],
               "totals": {"requests": 4, "input": 900, "cached": 100, "output": 200, "prefill_s": 2.0, "decode_s": 4.0,
                          "best_decode": 30.0, "best_decode_req": [3, 20_000, 60], "best_read": 0.0,
                          "best_read_req": [0, 0, 0]}})
    }

    #[test]
    fn a_frame_carries_what_the_page_reads() {
        let ctl = Ctl {
            names: vec!["m".into(), "other".into()],
            pending: None,
            test: None,
        };
        let mut s = Sampler::default();
        let st = status();
        s.frame(Some(&st), None, &ctl);
        let mut st2 = st.clone();
        st2["generated"] = json!(80);
        st2["expert_cells"]["uses"] = json!([15, 7]);
        let fr = s.frame(Some(&st2), None, &ctl);
        assert_eq!(fr["live"]["state"], "generating");
        assert!(f(&fr["live"]["tok_s"]) > 0.0);
        assert_eq!(fr["engine"]["spill"]["experts"], 2);
        assert_eq!(fr["engine"]["spill"]["bytes"], 200);
        assert_eq!(fr["hardware"]["ram_parts"]["experts"], 800);
        assert_eq!(fr["slots"][0]["state"], "decoding");
        assert_eq!(fr["requests"][0]["finish"], "length");
        assert_eq!(fr["requests"][0]["hit_rate"], 0.6);
        assert_eq!(fr["requests"][0]["time"], 17.0);
        assert_eq!(fr["best"]["decode"]["output_tokens"], 60);
        assert!(fr["best"].get("prefill").is_none());
        assert!(f(&fr["experts_map"]["routed"][0]) > 0.0);
        assert_eq!(fr["experts_map"]["routed"][1], 0.0);
        assert_eq!(fr["models"][0]["status"]["value"], "loaded");
        assert_eq!(fr["models"][1]["status"]["value"], "unloaded");
        assert_eq!(fr["history"]["tok_s"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn no_engine_is_unloaded_and_a_start_is_loading() {
        let mut ctl = Ctl {
            names: vec!["m".into()],
            pending: None,
            test: None,
        };
        let mut s = Sampler::default();
        let fr = s.frame(None, None, &ctl);
        assert_eq!(fr["live"]["state"], "unloaded");
        assert_eq!(fr["models"][0]["status"]["value"], "unloaded");
        assert!(fr["experts_map"].is_null());
        ctl.pending = Some(Pending {
            model: "m".into(),
            load: true,
            error: None,
        });
        let fr = s.frame(None, None, &ctl);
        assert_eq!(fr["live"]["state"], "loading");
        assert_eq!(fr["models"][0]["status"]["value"], "loading");
        ctl.pending = None;
        ctl.test = Some("test-x".into());
        let fr = s.frame(None, None, &ctl);
        assert_eq!(fr["live"]["state"], "loading");
        assert_eq!(
            (
                fr["models"][0]["id"].as_str(),
                fr["models"][0]["status"]["value"].as_str()
            ),
            (Some("test-x"), Some("loading"))
        );
    }
}
