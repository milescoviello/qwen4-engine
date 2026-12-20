//! End-to-end check of q4serve: starts it on a free port (one session of 65536 cells and three short ones) and tests
//! the Anthropic Messages API it serves. Greedy replies are the same streamed and not, repeated (from the cache), and
//! four at once in batched sessions; a side request between two turns of a conversation leaves the conversation's
//! cache alone; a new conversation with the same tools and system prompt starts from another's state; a tool call comes back as a typed tool_use block; a client that goes away frees its session; the
//! panel's page, its request record and its chats on disk work; the log holds no message text; with every session
//! holding another client's conversation, a client's summary of its conversation (the same messages after another
//! system prompt) and then its new conversation take that client's session, not another conversation's; after a client
//! hangs up mid-reply, its new message reads only what follows where that reply opened. Then a server
//! of resizable sessions (four of up to 8192 cells sharing 16384): three long conversations fit, the third taking an
//! older one's cells; a prompt past its fair share gets the API's prompt-too-long error; the sizes never add up past
//! the total; past the hot window only the session in use keeps VRAM. Then two sessions of 16384 cells: a third long
//! conversation parks one of the first two to a file, which its next turn reads back, and after a stop a new server
//! reads a conversation back from its file. Then one session: a client's side request after its turn ended parks the
//! conversation, whose next turn comes back from its file; and two new conversations whose first message starts with
//! the same long context leave a checkpoint where they part, pinned at a stop, so a third after the restart reads only
//! its own words.
//!   q4servecheck Q4SERVE   (with Q4_MODEL, Q4_DF2 and Q4_DF2_VOCAB set)

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use q4checks::{greedy, request, stream, text_of};
use serde_json::{json, Value};

static SERVER_PID: AtomicU32 = AtomicU32::new(0);
static SERVER_LOG: Mutex<Option<Arc<Mutex<Vec<String>>>>> = Mutex::new(None);
// the tokens that open a reply: a prompt the cache holds is read again from where its reply opens
const OPENING: u64 = 8;

struct Server {
    port: u16,
    chats: std::path::PathBuf,
    proc: Child,
    log: Arc<Mutex<Vec<String>>>,
}

impl Server {
    fn start(binary: &str, env: &[(&str, &str)]) -> Server {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let chats = std::env::temp_dir().join(format!("q4chats-{}-{port}", std::process::id()));
        std::fs::create_dir_all(&chats).unwrap();
        let mut proc = Command::new(binary)
            .env("Q4_PORT", port.to_string())
            .envs(env.iter().copied())
            .env("Q4_CHATS", &chats)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| fail("start", &e.to_string()));
        SERVER_PID.store(proc.id(), Ordering::SeqCst);
        let log = Arc::new(Mutex::new(Vec::new()));
        let (err, l) = (proc.stderr.take().unwrap(), log.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                l.lock().unwrap().push(line);
            }
        });
        *SERVER_LOG.lock().unwrap() = Some(log.clone());
        let srv = Server { port, chats, proc, log };
        for _ in 0..600 {
            if let Ok(r) = request(port, "GET", "/health", None) {
                if r.json()["status"] == "ok" {
                    return srv;
                }
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        let log = srv.log.lock().unwrap().join("\n");
        fail("the server did not come up", &log)
    }
    fn get(&self, path: &str) -> Value {
        request(self.port, "GET", path, None)
            .map(|r| r.json())
            .unwrap_or(Value::Null)
    }
    fn post(&self, path: &str, body: &Value) -> (u16, Value) {
        request(self.port, "POST", path, Some(body))
            .map(|r| (r.status, r.json()))
            .unwrap_or((0, Value::Null))
    }
}

// a failure prints the last lines of the server it started, then stops it
fn fail(name: &str, detail: &str) -> ! {
    eprintln!("serve_check: FAIL: {name} {detail}");
    if let Some(log) = SERVER_LOG.lock().unwrap().as_ref() {
        let log = log.lock().unwrap();
        eprintln!("serve_check: the server's last lines:");
        for line in &log[log.len().saturating_sub(40)..] {
            eprintln!("  {line}");
        }
    }
    let pid = SERVER_PID.load(Ordering::SeqCst);
    if pid != 0 {
        let _ = Command::new("kill").arg(pid.to_string()).status();
    }
    std::process::exit(1)
}

fn check(name: &str, cond: bool, detail: impl Fn() -> String) {
    if !cond {
        fail(name, &detail());
    }
    println!("ok: {name}");
}

/// The text of a stream, after checking the order of its events.
fn streamed_text(events: &[(String, Value)]) -> String {
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    let ok = names.first() == Some(&"message_start") && names.ends_with(&["message_delta", "message_stop"]);
    check("stream events in order", ok, || format!("{names:?}"));
    let (mut open, mut out) = (None, String::new());
    for (n, d) in &events[1..events.len() - 2] {
        match n.as_str() {
            "content_block_start" => {
                check("no block inside another", open.is_none(), String::new);
                open = Some(d["index"].clone());
            }
            "content_block_delta" => {
                check(
                    "a delta of the open block",
                    open.as_ref() == Some(&d["index"]),
                    String::new,
                );
                out += d["delta"]["text"].as_str().unwrap_or("");
            }
            "content_block_stop" => {
                check("the open block stops", open.as_ref() == Some(&d["index"]), String::new);
                open = None;
            }
            _ => fail("unexpected event", n),
        }
    }
    check("no block left open", open.is_none(), String::new);
    out
}

fn run(srv: &Server) {
    let st = srv.get("/v1/status");
    let cells: Vec<u64> = (0..4)
        .map(|i| st["sessions"][i]["cells"].as_u64().unwrap_or(0))
        .collect();
    check(
        "status serves four sessions: one of 65536 cells, three of 16384",
        st["concurrency"]["serving"] == 4 && cells == [65536, 16384, 16384, 16384],
        || st["sessions"].to_string(),
    );
    check(
        "models lists one",
        srv.get("/v1/models")["data"].as_array().map_or(0, |a| a.len()) == 1,
        String::new,
    );
    let req = greedy("Count from 1 to 30, separated by spaces.", 48);
    let (st, n) = srv.post("/v1/messages/count_tokens", &req);
    check(
        "count_tokens",
        st == 200 && n["input_tokens"].as_u64().unwrap_or(0) > 10,
        || n.to_string(),
    );
    // a long conversation is several MB of JSON: past the window it gets the API's error, not a size limit's
    let big = request(
        srv.port,
        "POST",
        "/v1/messages",
        Some(&greedy(&"word ".repeat(700_000), 48)),
    )
    .unwrap();
    let ok = big.status == 400 && String::from_utf8_lossy(&big.body).contains("invalid_request_error");
    check("a 3.5 MB request answered in JSON", ok, || format!("{}", big.status));
    let (st, a) = srv.post("/v1/messages", &req);
    let ta = text_of(&a["content"]);
    check("a reply", st == 200 && !ta.is_empty(), || a.to_string());
    let u = &a["usage"];
    let used = u["input_tokens"].as_u64().unwrap_or(0) + u["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "input tokens as counted",
        used == n["input_tokens"].as_u64().unwrap_or(1),
        || format!("{used} vs {n}"),
    );
    let (_, b) = srv.post("/v1/messages", &req);
    check("the same reply again", text_of(&b["content"]) == ta, String::new);
    let cached = b["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check("read from the cache", cached + OPENING >= used, || {
        b["usage"].to_string()
    });
    let s = streamed_text(&stream(srv.port, &json_stream(&req), None).unwrap_or_else(|e| fail("stream", &e)));
    check("streamed equals not streamed", s == ta, String::new);
    let mut side = greedy("Give this conversation a title of three words.", 16);
    side["system"] = json!("You name conversations.");
    let (st, _) = srv.post("/v1/messages", &side);
    check("a side request", st == 200, String::new);
    let mut turn = req.clone();
    turn["messages"] = json!([req["messages"][0], {"role": "assistant", "content": ta},
                              {"role": "user", "content": "Now count down from 30 to 1."}]);
    let (_, t) = srv.post("/v1/messages", &turn);
    let kept = t["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "the next turn after a side request reads its earlier turn from the cache",
        kept + OPENING >= used,
        || t["usage"].to_string(),
    );
    // a second conversation with the same tools and system prompt starts from the first one's state, in a session of
    // its own: the first one's next turn still reads everything from the cache
    let system = "You answer briefly. ".repeat(600);
    let tool = json!({"name": "lookup", "description": "Looks a word up.",
        "input_schema": {"type": "object", "properties": {"word": {"type": "string"}}}});
    let conv = |text: &str| {
        let mut r = greedy(text, 16);
        r["system"] = json!(system);
        r["tools"] = json!([tool]);
        r
    };
    let first = conv("Name three colors.");
    let (_, f) = srv.post("/v1/messages", &first);
    let (_, g) = srv.post("/v1/messages", &conv("Name three animals."));
    let fin = f["usage"]["input_tokens"].as_u64().unwrap_or(0);
    let gc = g["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "a new conversation starts from another's tools and system prompt",
        gc + 40 >= fin,
        || format!("{} {}", f["usage"], g["usage"]),
    );
    let mut again = first.clone();
    again["messages"] = json!([first["messages"][0], {"role": "assistant", "content": text_of(&f["content"])},
                               {"role": "user", "content": "And three more."}]);
    let (_, h) = srv.post("/v1/messages", &again);
    let hc = h["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "the first conversation's next turn reads it from the cache",
        hc + OPENING >= fin,
        || h["usage"].to_string(),
    );
    // a reply that ended (its end token the session's pending token, nothing after it read): the next turn goes on
    // from the reply's end, with no token of it read again
    let one = greedy("Answer with one word: is water wet?", 64);
    let (_, oa) = srv.post("/v1/messages", &one);
    let mut next = one.clone();
    next["messages"] = json!([one["messages"][0], {"role": "assistant", "content": text_of(&oa["content"])},
                              {"role": "user", "content": "Why?"}]);
    let (_, ob) = srv.post("/v1/messages", &next);
    let st = srv.get("/v1/status");
    let last = st["requests"]
        .as_array()
        .and_then(|r| r.last())
        .cloned()
        .unwrap_or(Value::Null);
    check(
        "after a reply that ended, the next turn reads none of it again",
        oa["stop_reason"] == "end_turn" && ob["stop_reason"].is_string() && last["again"].as_u64() == Some(0),
        || format!("{} {} {}", oa["stop_reason"], ob["usage"], last),
    );
    // the client sends the same prompt again with a note appended to its last message (as Claude Code adds a
    // reminder): it goes on from where that message's text ended, with none of it read again
    let long = greedy(&format!("{}Say ok.", "pine ".repeat(1500)), 16);
    let (_, la) = srv.post("/v1/messages", &long);
    let mut noted = long.clone();
    noted["messages"][0]["content"] = json!(format!("{}Say ok.\n\n<note>again</note>", "pine ".repeat(1500)));
    let (_, lb) = srv.post("/v1/messages", &noted);
    let st = srv.get("/v1/status");
    let last = st["requests"]
        .as_array()
        .and_then(|r| r.last())
        .cloned()
        .unwrap_or(Value::Null);
    check(
        "a note appended to the last message reads none of it again",
        la["stop_reason"].is_string() && lb["stop_reason"].is_string() && last["again"].as_u64() == Some(0),
        || format!("{} {}", lb["usage"], last),
    );
    let prompts = [
        "Name the planets of the solar system in order.",
        "Write a Python function that reverses a string.",
        "List five prime numbers above 100.",
        "Count from 1 to 30, separated by spaces.",
    ];
    let alone: Vec<String> = prompts
        .iter()
        .map(|p| text_of(&srv.post("/v1/messages", &greedy(p, 96)).1["content"]))
        .collect();
    let port = srv.port;
    let together: Vec<String> = prompts
        .iter()
        .map(|p| {
            let body = json_stream(&greedy(p, 96));
            std::thread::spawn(move || stream(port, &body, None))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| streamed_text(&h.join().unwrap().unwrap_or_else(|e| fail("stream", &e))))
        .collect();
    check("four at once equal each alone", together == alone, || {
        format!("{alone:?} {together:?}")
    });
    let tool = json!({"name": "get_weather", "description": "The current weather in a city.",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}});
    let mut call = greedy("What is the weather in Paris for the next 3 days? Use the tool.", 256);
    call["tools"] = json!([tool]);
    let (_, c) = srv.post("/v1/messages", &call);
    let uses: Vec<&Value> = c["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|x| x["type"] == "tool_use")
        .collect();
    let called = c["stop_reason"] == "tool_use" && uses.first().is_some_and(|u| u["name"] == "get_weather");
    check("a tool call", called, || c.to_string());
    check("typed tool input", uses[0]["input"]["city"].is_string(), || {
        uses[0]["input"].to_string()
    });
    let _ = stream(
        srv.port,
        &json_stream(&greedy("Write a long story about a lighthouse.", 4000)),
        Some(8),
    );
    let busy = || {
        srv.get("/v1/status")["sessions"]
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["busy"] == true))
    };
    for _ in 0..100 {
        if !busy() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    check("a client that hangs up frees its session", !busy(), String::new);
    let (_, d) = srv.post("/v1/messages", &req);
    check("serving after a hang-up", text_of(&d["content"]) == ta, String::new);
    let page = request(srv.port, "GET", "/", None).unwrap();
    let ok = page.status == 200 && String::from_utf8_lossy(&page.body).contains("<title>q4serve</title>");
    check("the panel page", ok, String::new);
    let reqs = srv.get("/v1/status")["requests"].clone();
    let ok = reqs
        .as_array()
        .is_some_and(|r| r.len() >= 8 && r[0]["input"].as_u64().unwrap_or(0) > 0 && r[0].get("stop").is_some());
    check("the panel's request record", ok, || reqs.to_string());
    let chat = json!({"id": "t-1", "title": "a test", "updated": 1, "messages": [{"role": "user", "content": "hi"}]});
    let put = request(srv.port, "PUT", "/panel/chats/t-1", Some(&chat)).unwrap();
    check(
        "a chat saves",
        put.status == 204 && srv.chats.join("t-1.json").exists(),
        || format!("{}", put.status),
    );
    let list = srv.get("/panel/chats");
    let want = json!([{"id": "t-1", "title": "a test", "updated": 1, "messages": 1}]);
    check("the chat list", list == want, || list.to_string());
    check("a chat reads back", srv.get("/panel/chats/t-1") == chat, String::new);
    let bad = request(srv.port, "PUT", "/panel/chats/..%2Fx", Some(&chat))
        .map(|r| r.status)
        .unwrap_or(0);
    check("a bad chat id is refused", bad == 400 || bad == 404, || {
        format!("{bad}")
    });
    let del = request(srv.port, "DELETE", "/panel/chats/t-1", None)
        .map(|r| r.status)
        .unwrap_or(0);
    check(
        "a chat deletes",
        del == 204 && srv.get("/panel/chats") == json!([]),
        String::new,
    );
    let log = srv.log.lock().unwrap().join("\n");
    check(
        "the log holds no message text",
        !log.contains("lighthouse") && !log.contains("Paris"),
        String::new,
    );
}

impl Server {
    // the stop signal, and the wait while it parks its sessions
    fn term(&mut self) {
        let _ = Command::new("kill").arg(self.proc.id().to_string()).status();
        let _ = self.proc.wait();
    }
    fn stop(&mut self) {
        let _ = self.proc.kill();
        let _ = self.proc.wait();
        let _ = std::fs::remove_dir_all(&self.chats);
    }
}

fn run_resizable(srv: &Server) {
    let long = |w: &str, n: usize| greedy(&format!("{}Reply with one word.", w.repeat(n)), 16);
    for (k, w) in ["apple ", "river ", "stone "].iter().enumerate() {
        let (st, r) = srv.post("/v1/messages", &long(w, 2800));
        check(&format!("long conversation {} of 3", k + 1), st == 200, || {
            r.to_string()
        });
        let st = srv.get("/v1/status");
        let cells: u64 = (0..4).map(|i| st["sessions"][i]["cells"].as_u64().unwrap_or(0)).sum();
        check("the sessions' sizes within the total", cells <= 16384, || {
            st["sessions"].to_string()
        });
    }
    let (st, r) = srv.post("/v1/messages", &long("cloud ", 7000));
    let m = r["error"]["message"].as_str().unwrap_or("");
    check(
        "a prompt past its fair share: prompt is too long",
        st == 400 && m.starts_with("prompt is too long: ") && m.ends_with(" maximum"),
        || format!("{st} {r}"),
    );
    let (st, r) = srv.post("/v1/messages", &long("apple ", 2800));
    check("the first conversation again", st == 200, || r.to_string());
    // past the hot window the idle sessions' VRAM goes to the one in use
    std::thread::sleep(Duration::from_secs(3));
    let (st, r) = srv.post("/v1/messages", &greedy("Say yes.", 4));
    check("a short request", st == 200, || r.to_string());
    let s = srv.get("/v1/status");
    let warm = (0..4)
        .filter(|&i| s["sessions"][i]["vram_cells"].as_u64().unwrap_or(0) > 544)
        .count();
    check(
        "past the hot window only the session in use keeps VRAM",
        warm == 1,
        || s["sessions"].to_string(),
    );
    // the VRAM margin (Q4_VRAM_FREE_MIB, 500 by default) still free once the steps have allocated what they use
    check(
        "the VRAM margin holds after the steps",
        s["vram_mib"]["free"].as_u64().is_some_and(|f| f >= 500),
        || s["vram_mib"].to_string(),
    );
}

// four clients' conversations fill the four sessions; the summary and the new conversation of one of them leave the
// smallest of the others in its cache
// client `who`'s conversation: n words, then a request for a one-word reply
fn conv(who: &str, word: &str, n: usize) -> Value {
    let mut r = greedy(&format!("{}Reply with one word.", word.repeat(n)), 16);
    r["system"] = json!(format!("You are agent {who}."));
    r["metadata"] = json!({"user_id": who});
    r
}

// the conversation of request r with its reply and a new user message
fn turn(r: &Value, reply: &Value, text: &str) -> Value {
    let mut t = r.clone();
    let mut m = r["messages"].as_array().cloned().unwrap_or_default();
    m.push(json!({"role": "assistant", "content": text_of(&reply["content"])}));
    m.push(json!({"role": "user", "content": text}));
    t["messages"] = json!(m);
    t
}

// the prompt tokens of a reply, cached or not
fn read(a: &Value) -> u64 {
    a["usage"]["input_tokens"].as_u64().unwrap_or(0) + a["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0)
}

fn run_takeover(srv: &Server) {
    let first: Vec<(Value, Value)> = [
        ("a", "apple ", 3000),
        ("b", "river ", 3000),
        ("c", "stone ", 3000),
        ("d", "cloud ", 1500),
    ]
    .iter()
    .map(|&(who, w, n)| {
        let r = conv(who, w, n);
        let (st, a) = srv.post("/v1/messages", &r);
        check(&format!("client {who}'s conversation"), st == 200, || a.to_string());
        (r, a)
    })
    .collect();

    let (a, d) = (&first[0], &first[3]);
    let mut summary = turn(&a.0, &a.1, "Summarize the conversation above in one word.");
    summary["max_tokens"] = json!(64);
    summary["system"] = json!("You summarize conversations.");
    let (st, r) = srv.post("/v1/messages", &summary);
    check("client a's summary of its conversation", st == 200, || r.to_string());
    let d2 = turn(&d.0, &d.1, "Again.");
    let (_, r2) = srv.post("/v1/messages", &d2);
    let cached = r2["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after another client's summary, a conversation's next turn reads it from the cache",
        cached + OPENING >= read(&d.1),
        || r2["usage"].to_string(),
    );
    let (st, r) = srv.post("/v1/messages", &conv("a", "grass ", 1000));
    check("client a's new conversation", st == 200, || r.to_string());
    let (_, r3) = srv.post("/v1/messages", &turn(&d2, &r2, "Once more."));
    let cached = r3["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after another client's new conversation, a conversation's next turn reads it from the cache",
        cached + OPENING >= read(&r2),
        || r3["usage"].to_string(),
    );
}

// a client that hangs up mid-reply and then sends a new message reads only that message
fn run_interrupt(srv: &Server) {
    let mut first = greedy("Name a color.", 4000);
    first["system"] = json!("You are a storyteller.");
    first["messages"] = json!([first["messages"][0], {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": format!("{}Now write a long story about these waves.", "wave ".repeat(2000))}]);
    let (_, n) = srv.post("/v1/messages/count_tokens", &first);
    let _ = stream(srv.port, &json_stream(&first), Some(8));
    for _ in 0..100 {
        let st = srv.get("/v1/status")["sessions"].clone();
        if st.as_array().is_some_and(|a| a.iter().all(|s| s["busy"] == false)) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let mut next = first.clone();
    let mut m = first["messages"].as_array().cloned().unwrap_or_default();
    m.push(json!({"role": "user", "content": "[Request interrupted by user]\nA short one, please."}));
    next["messages"] = json!(m);
    next["max_tokens"] = json!(16);
    let (st, r) = srv.post("/v1/messages", &next);
    let cached = r["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after a hang-up mid-reply, a new message reads only what follows",
        st == 200 && cached + OPENING >= n["input_tokens"].as_u64().unwrap_or(u64::MAX),
        || format!("{} {n}", r["usage"]),
    );
    // a client that marks the interrupted reply inside the last message instead (that message changes): the prompt is
    // read again from that message's start, not from the start of the conversation's second or third message
    let mut long = greedy("Name a color.", 4000);
    long["system"] = json!("You are a storyteller.");
    let last = format!("{}Now write a long story about these waves.", "wave ".repeat(1500));
    long["messages"] = json!([long["messages"][0], {"role": "assistant", "content": "Blue. ".repeat(400)},
        {"role": "user", "content": last}]);
    let _ = stream(srv.port, &json_stream(&long), Some(8));
    for _ in 0..100 {
        let st = srv.get("/v1/status")["sessions"].clone();
        if st.as_array().is_some_and(|a| a.iter().all(|s| s["busy"] == false)) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let mut short = long.clone();
    short["messages"][2]["content"] = json!("x");
    let (_, ns) = srv.post("/v1/messages/count_tokens", &short);
    let start = ns["input_tokens"].as_u64().unwrap_or(0).saturating_sub(16);
    let mut changed = long.clone();
    changed["messages"][2]["content"] = json!(format!("{last}\n[Request interrupted by user]"));
    changed["max_tokens"] = json!(16);
    let (st, r) = srv.post("/v1/messages", &changed);
    let cached = r["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after a hang-up, the last message changed: read again from its start",
        st == 200 && cached >= start,
        || format!("{} (its start about {start})", r["usage"]),
    );
}

// two sessions of 16384 cells: a third conversation parks one of the first two, whose next turn comes back from its
// file; after a stop (the sessions parked), a new server reads a conversation back from its file too
fn run_park(binary: &str, env: &[(&str, &str)]) {
    let mut srv = Server::start(binary, env);
    let first: Vec<(Value, Value)> = [("a", "apple "), ("b", "river "), ("c", "stone ")]
        .iter()
        .map(|&(who, w)| {
            let r = conv(who, w, 9000);
            let (st, a) = srv.post("/v1/messages", &r);
            check(&format!("client {who}'s long conversation"), st == 200, || {
                a.to_string()
            });
            (r, a)
        })
        .collect();
    let logged = |srv: &Server, what: &str| srv.log.lock().unwrap().iter().any(|l| l.contains(what));
    check(
        "a third long conversation parks one of two",
        logged(&srv, "parked ("),
        || srv.log.lock().unwrap().join("\n"),
    );
    let tot = srv.get("/v1/status")["totals"].clone();
    check(
        "the conversation parked for room is counted",
        tot["evicted"].as_u64() == Some(1),
        || tot.to_string(),
    );
    for (r, a) in &first[..2] {
        let (st, t) = srv.post("/v1/messages", &turn(r, a, "Again."));
        let cached = t["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
        check(
            "each of the first two goes on from its cache or its file",
            st == 200 && cached + OPENING >= read(a),
            || t["usage"].to_string(),
        );
    }
    check(
        "a parked conversation read back",
        logged(&srv, "unparked ("),
        String::new,
    );
    srv.term();
    let srv = Server::start(binary, env);
    let (r, a) = &first[2];
    let (st, t) = srv.post("/v1/messages", &turn(r, a, "Again."));
    let cached = t["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after a stop, a conversation goes on from its file",
        st == 200 && cached + OPENING >= read(a),
        || t["usage"].to_string(),
    );
    // a parked conversation read back keeps its checkpoints, marks too: after a stop and a turn from its file, a
    // prompt that parts from it at its reply (before the checkpoints near its end) starts from the mark where its
    // first user message starts (after a long system prompt), not from the beginning
    let mut d = greedy("Name a color.", 16);
    d["system"] = json!(format!("{}You are agent d.", "lantern ".repeat(9000)));
    d["metadata"] = json!({"user_id": "d"});
    let (st, ra) = srv.post("/v1/messages", &d);
    check("client d's long system prompt", st == 200, || ra.to_string());
    let mut srv = srv;
    srv.term();
    let mut srv = Server::start(binary, env);
    let (st, t) = srv.post("/v1/messages", &turn(&d, &ra, "Again."));
    let cached = t["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "client d's turn from its file",
        st == 200 && cached + OPENING >= read(&ra),
        || t["usage"].to_string(),
    );
    let changed = turn(
        &d,
        &json!({"content": [{"type": "text", "text": "Changed."}]}),
        "Again.",
    );
    let (st, tc) = srv.post("/v1/messages", &changed);
    let cached = tc["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "read back, then parted from at its reply: from the mark at its first user message",
        st == 200 && cached + 32 >= read(&ra),
        || tc["usage"].to_string(),
    );
    // the tokens between that mark and where the prompt parts, which the session held, count as read again
    let tot = srv.get("/v1/status")["totals"].clone();
    check(
        "the tokens read again are counted",
        tot["read_again"].as_u64().is_some_and(|n| n > 0) && tot["loops_closed"].is_u64(),
        || tot.to_string(),
    );
    // after a stop, client e shares only d's system prompt: it starts from d's file at the mark, and the file stays,
    // so d's conversation still goes on from it whole
    srv.term();
    let mut srv = Server::start(binary, env);
    let mut e = greedy("Name a fruit.", 16);
    e["system"] = d["system"].clone();
    e["metadata"] = json!({"user_id": "e"});
    let (st, re) = srv.post("/v1/messages", &e);
    let cached = re["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "client e, d's system prompt: from d's file at the mark",
        st == 200 && cached + 32 >= read(&ra),
        || re["usage"].to_string(),
    );
    let (st, t) = srv.post("/v1/messages", &turn(&changed, &tc, "More."));
    let cached = t["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "a file another conversation read part of: its own conversation still goes on from it",
        st == 200 && cached + OPENING >= read(&tc),
        || t["usage"].to_string(),
    );
    srv.stop();
}

// one session: a long conversation ends its turn and a short side request of the same client (another system prompt,
// as Claude Code's session title) takes the session; the conversation parks first, so its next turn comes back from
// its file
fn run_side(binary: &str, env: &[(&str, &str)]) {
    let mut srv = Server::start(binary, env);
    let r = conv("f", "harbor ", 9000);
    let (st, a) = srv.post("/v1/messages", &r);
    check(
        "client f's long conversation ends its turn",
        st == 200 && a["stop_reason"] == "end_turn",
        || a.to_string(),
    );
    let mut side = greedy("Name a color.", 16);
    side["system"] = json!("Write a short title for the conversation.");
    side["metadata"] = json!({"user_id": "f"});
    let (st, sa) = srv.post("/v1/messages", &side);
    check("client f's side request", st == 200, || sa.to_string());
    let logged = srv.log.lock().unwrap().iter().any(|l| l.contains("parked ("));
    check(
        "the conversation parks before the side request writes over it",
        logged,
        || srv.log.lock().unwrap().join("\n"),
    );
    let (st, t) = srv.post("/v1/messages", &turn(&r, &a, "Again."));
    let cached = t["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after the side request, its next turn comes back from its file",
        st == 200 && cached + OPENING >= read(&a),
        || t["usage"].to_string(),
    );
    srv.stop();
}

// three clients' first messages after the same long system prompt (an agent client's tools and instructions): the
// same long context (a client's files and memory), then words of their own
fn run_learned(binary: &str, env: &[(&str, &str)]) {
    let first = |who: &str, words: &str| {
        let mut r = greedy(&format!("{}{words}", "lantern ".repeat(9000)), 16);
        r["system"] = json!(format!("{}You are an agent.", "harbor ".repeat(3000)));
        r["metadata"] = json!({"user_id": who});
        r
    };
    let mut srv = Server::start(binary, env);
    for (who, words) in [("g", "Name a color."), ("h", "Name a fruit.")] {
        let (st, a) = srv.post("/v1/messages", &first(who, words));
        check(&format!("client {who}'s first message"), st == 200, || a.to_string());
    }
    let logged = |srv: &Server, what: &str| srv.log.lock().unwrap().iter().any(|l| l.contains(what));
    check(
        "the second conversation keeps a checkpoint where the two part",
        logged(&srv, "where recent conversations part"),
        || srv.log.lock().unwrap().join("\n"),
    );
    srv.term();
    check("at the stop, that start is pinned", logged(&srv, "pinned"), || {
        srv.log.lock().unwrap().join("\n")
    });
    let mut srv = Server::start(binary, env);
    let (st, a) = srv.post("/v1/messages", &first("i", "Name a tree."));
    let cached = a["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    check(
        "after the restart, a third conversation reads only its own words",
        st == 200 && cached + 32 >= read(&a),
        || a["usage"].to_string(),
    );
    srv.stop();
}

// a free-disk floor the disk cannot keep: a third long conversation parks nothing, and the log says why
fn run_park_floor(binary: &str, env: &[(&str, &str)]) {
    let mut srv = Server::start(binary, env);
    for (who, w) in [("a", "apple "), ("b", "river "), ("c", "stone ")] {
        let (st, a) = srv.post("/v1/messages", &conv(who, w, 9000));
        check(&format!("client {who}'s long conversation"), st == 200, || {
            a.to_string()
        });
    }
    let log = srv.log.lock().unwrap().clone();
    check(
        "with the disk short of the floor, nothing parks",
        log.iter().any(|l| l.contains("not parked")) && !log.iter().any(|l| l.contains("parked (")),
        || log.join("\n"),
    );
    srv.stop();
}

fn json_stream(body: &Value) -> Value {
    let mut b = body.clone();
    b["stream"] = json!(true);
    b
}

fn main() {
    let binary = std::env::args()
        .nth(1)
        .unwrap_or_else(|| fail("usage", "q4servecheck Q4SERVE"));
    let park = std::env::temp_dir().join(format!("q4park-{}", std::process::id()));
    let park = park.to_str().unwrap_or_else(|| fail("the park folder", "not UTF-8"));
    let fixed = [
        ("Q4_SESSIONS", "4"),
        ("Q4_CTX", "65536"),
        ("Q4_AUX_CTX", "16384"),
        ("Q4_AUX_VRAM_CELLS", "2048"),
        ("Q4_PARK", park),
    ];
    let mut srv = Server::start(&binary, &fixed);
    run(&srv);
    srv.stop();
    // the takeover case starts from four empty sessions: a session the earlier cases left waiting for its client's
    // next tool turn is held from new conversations, which then share three sessions
    let mut srv = Server::start(&binary, &fixed);
    run_takeover(&srv);
    run_interrupt(&srv);
    srv.stop();
    let resizable = [
        ("Q4_SESSIONS", "4"),
        ("Q4_CTX", "8192"),
        ("Q4_TOTAL_CTX", "16384"),
        ("Q4_HOT_S", "2"),
        ("Q4_PARK", park),
    ];
    let mut srv = Server::start(&binary, &resizable);
    run_resizable(&srv);
    srv.stop();
    let _ = std::fs::remove_dir_all(park);
    // the folder is in the temporary filesystem, which may hold less than the default floor
    run_park(
        &binary,
        &[
            ("Q4_SESSIONS", "2"),
            ("Q4_CTX", "16384"),
            ("Q4_PARK", park),
            ("Q4_PARK_FREE_GB", "0"),
        ],
    );
    let _ = std::fs::remove_dir_all(park);
    run_side(
        &binary,
        &[
            ("Q4_SESSIONS", "1"),
            ("Q4_CTX", "16384"),
            ("Q4_PARK", park),
            ("Q4_PARK_FREE_GB", "0"),
        ],
    );
    let _ = std::fs::remove_dir_all(park);
    run_learned(
        &binary,
        &[
            ("Q4_SESSIONS", "1"),
            ("Q4_CTX", "16384"),
            ("Q4_PARK", park),
            ("Q4_PARK_FREE_GB", "0"),
        ],
    );
    let _ = std::fs::remove_dir_all(park);
    run_park_floor(
        &binary,
        &[
            ("Q4_SESSIONS", "2"),
            ("Q4_CTX", "16384"),
            ("Q4_PARK", park),
            ("Q4_PARK_FREE_GB", "1000000"),
        ],
    );
    let _ = std::fs::remove_dir_all(park);
    println!("serve_check: ok");
}
