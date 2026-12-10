#!/usr/bin/env python3
"""End-to-end check of q4serve: starts it on a free port and tests the Anthropic Messages API it serves.

Greedy replies are the same streamed and not, repeated (from the cache), and four at once in batched sessions;
a tool call comes back as a typed tool_use block; a client that goes away frees its session; the panel's page, its
request record and its chats on disk work.
Usage: serve_check.py Q4SERVE (with Q4_MODEL, Q4_DF2 and Q4_DF2_VOCAB set).
"""

import http.client
import json
import tempfile
import os
import shutil
import socket
import subprocess
import sys
import threading
import time


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary):
        self.port = free_port()
        self.chats = tempfile.mkdtemp(prefix="q4chats")
        env = dict(os.environ, Q4_PORT=str(self.port), Q4_SESSIONS="4", Q4_CTX="65536", Q4_CHATS=self.chats)
        self.proc = subprocess.Popen([binary], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.log = []
        threading.Thread(target=self._drain, daemon=True).start()
        for _ in range(600):
            if self.proc.poll() is not None:
                sys.exit("serve_check: the server exited:\n" + "".join(self.log[-20:]))
            try:
                if self.get("/health")["status"] == "ok":
                    return
            except OSError:
                time.sleep(1)
        sys.exit("serve_check: the server did not come up")

    def _drain(self):
        for line in self.proc.stderr:
            self.log.append(line)

    def conn(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        return json.loads(c.getresponse().read())

    def post(self, path, body, method="POST"):
        c = self.conn()
        c.request(method, path, json.dumps(body), {"content-type": "application/json"})
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if data else None

    def raw(self, path, body):
        c = self.conn()
        c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    def call(self, method, path):
        c = self.conn()
        c.request(method, path)
        r = c.getresponse()
        return r.status, r.read()

    def stream(self, body, stop_after=None):
        """The SSE events of a streamed request as (name, data); with stop_after, hangs up after that many."""
        c = self.conn()
        c.request("POST", "/v1/messages", json.dumps(dict(body, stream=True)), {"content-type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise AssertionError(f"stream: HTTP {r.status}: {r.read()[:300]}")
        events, name = [], None
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
                if stop_after and len(events) >= stop_after:
                    c.close()
                    return events
        return events

    def stop(self):
        self.proc.terminate()
        self.proc.wait(30)


def greedy(text, max_tokens=48):
    return {
        "model": "q4",
        "max_tokens": max_tokens,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": text}],
    }


def text_of(content):
    return "".join(b.get("text", "") for b in content if b["type"] == "text")


def streamed_text(events):
    """The text of a stream, after checking the order of its events."""
    names = [n for n, _ in events]
    assert names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"], names
    open_block = None
    out = []
    for n, d in events[1:-2]:
        if n == "content_block_start":
            assert open_block is None, "a block opened inside another"
            open_block = d["index"]
        elif n == "content_block_delta":
            assert d["index"] == open_block
            out.append(d["delta"].get("text", ""))
        elif n == "content_block_stop":
            assert d["index"] == open_block
            open_block = None
        else:
            raise AssertionError(f"unexpected event {n}")
    assert open_block is None, "a block was left open"
    return "".join(out)


def check(name, cond, detail=""):
    if not cond:
        sys.exit(f"serve_check: FAIL: {name} {detail}")
    print(f"ok: {name}")


def main():
    srv = Server(sys.argv[1])
    try:
        check("status serves four sessions", srv.get("/v1/status")["concurrency"]["serving"] == 4)
        check("models lists one", len(srv.get("/v1/models")["data"]) == 1)
        req = greedy("Count from 1 to 30, separated by spaces.")
        st, n = srv.post("/v1/messages/count_tokens", req)
        check("count_tokens", st == 200 and n["input_tokens"] > 10, str(n))
        # a long conversation is several MB of JSON: past the window it gets the API's error, not a size limit's
        st, raw = srv.raw("/v1/messages", greedy("word " * 700_000))
        check("a 3.5 MB request answered in JSON", st == 400 and b"invalid_request_error" in raw, f"{st} {raw[:120]}")
        st, a = srv.post("/v1/messages", req)
        check("a reply", st == 200 and text_of(a["content"]), str(a)[:300])
        used = a["usage"]["input_tokens"] + a["usage"]["cache_read_input_tokens"]
        check("input tokens as counted", used == n["input_tokens"], f"{used} vs {n['input_tokens']}")
        st, b = srv.post("/v1/messages", req)
        check("the same reply again", text_of(b["content"]) == text_of(a["content"]))
        check("read from the cache", b["usage"]["cache_read_input_tokens"] >= used - 1, str(b["usage"]))
        check("streamed equals not streamed", streamed_text(srv.stream(req)) == text_of(a["content"]))
        prompts = [
            "Name the planets of the solar system in order.",
            "Write a Python function that reverses a string.",
            "List five prime numbers above 100.",
            "Count from 1 to 30, separated by spaces.",
        ]
        alone = [text_of(srv.post("/v1/messages", greedy(p, 96))[1]["content"]) for p in prompts]
        together = [None] * 4

        def run(i):
            together[i] = streamed_text(srv.stream(greedy(prompts[i], 96)))

        ts = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        check("four at once equal each alone", together == alone, json.dumps([alone, together])[:600])
        tool = {
            "name": "get_weather",
            "description": "The current weather in a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        }
        call = dict(greedy("What is the weather in Paris for the next 3 days? Use the tool.", 256), tools=[tool])
        st, c = srv.post("/v1/messages", call)
        uses = [x for x in c["content"] if x["type"] == "tool_use"]
        check("a tool call", c["stop_reason"] == "tool_use" and uses and uses[0]["name"] == "get_weather", str(c))
        check("typed tool input", isinstance(uses[0]["input"].get("city"), str), str(uses[0]["input"]))
        srv.stream(greedy("Write a long story about a lighthouse.", 4000), stop_after=8)
        for _ in range(100):
            if not any(s["busy"] for s in srv.get("/v1/status")["sessions"]):
                break
            time.sleep(0.1)
        check("a client that hangs up frees its session", not any(s["busy"] for s in srv.get("/v1/status")["sessions"]))
        st, d = srv.post("/v1/messages", req)
        check("serving after a hang-up", text_of(d["content"]) == text_of(a["content"]))
        st, page = srv.call("GET", "/")
        check("the panel page", st == 200 and b"<title>q4serve</title>" in page)
        reqs = srv.get("/v1/status")["requests"]
        ok = len(reqs) >= 8 and reqs[0]["input"] > 0 and "stop" in reqs[0]
        check("the panel's request record", ok, str(reqs[:1]))
        chat = {"id": "t-1", "title": "a test", "updated": 1, "messages": [{"role": "user", "content": "hi"}]}
        st, _ = srv.post("/panel/chats/t-1", chat, "PUT")
        check("a chat saves", st == 204 and os.path.exists(os.path.join(srv.chats, "t-1.json")))
        lst = srv.get("/panel/chats")
        check("the chat list", lst == [{"id": "t-1", "title": "a test", "updated": 1, "messages": 1}], str(lst))
        check("a chat reads back", srv.get("/panel/chats/t-1") == chat)
        check("a bad chat id is refused", srv.post("/panel/chats/..%2Fx", chat, "PUT")[0] in (400, 404))
        check("a chat deletes", srv.call("DELETE", "/panel/chats/t-1")[0] == 204 and srv.get("/panel/chats") == [])
        log = "".join(srv.log)
        check("the log holds no message text", "lighthouse" not in log and "Paris" not in log)
    finally:
        srv.stop()
        shutil.rmtree(srv.chats, ignore_errors=True)
    print("serve_check: ok")


if __name__ == "__main__":
    main()
