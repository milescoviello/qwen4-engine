#!/usr/bin/env python3
"""Real Claude Code against q4serve served as it is used: the release gate's agent runs (BENCH.md).

    gate.py four Q4SERVE TOTAL OUT.json   four agents at once on deep reading tasks, sharing TOTAL cells: they compact
    gate.py one Q4SERVE TOTAL OUT.json    one agent with the 1M window on a deeper task
    gate.py upgrade OLD NEW OUT.json      a conversation parked when OLD stops goes on in NEW from its file

Each agent reads every listed source file of a llama.cpp checkout in full and writes notes; then its session is
compacted with /compact and asked a question it can answer only from the compacted session. Needs Q4_MODEL, Q4_DF2,
Q4_DF2_VOCAB, LLAMA_CPP_DIR and Claude Code (`claude`) on PATH. A run's folder (the servers' park files, GBs) is made
under TMPDIR, which must be on disk with room (the server parks nothing below its free-disk floor). Exit 1 when an
agent or the upgrade fails.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

NAME = "qwen4-35b-a3b"
CELL = 5760  # host bytes of one K/V cell: 10 attention layers x K and V x 2 heads x 144-byte rows
TASK_S = 5400
TASKS = {
    "D0": "common/common.cpp ggml/src/ggml.c ggml/src/ggml-cuda/fattn-common.cuh ggml/src/ggml-cuda/ggml-cuda.cu "
          "ggml/src/ggml-cuda/mmq.cuh ggml/src/ggml-cuda/mmvq.cu src/llama-batch.cpp src/llama-context.cpp "
          "src/llama-graph.cpp src/llama-kv-cache.cpp src/llama-model.cpp src/llama-vocab.cpp",
    "D1": "common/common.cpp src/llama-batch.cpp src/llama-context.cpp src/llama-graph.cpp src/llama-kv-cache.cpp "
          "src/llama-model.cpp",
    "D2": "ggml/src/ggml.c ggml/src/ggml-cuda/fattn-common.cuh ggml/src/ggml-cuda/ggml-cuda.cu "
          "ggml/src/ggml-cuda/mmq.cuh ggml/src/ggml-cuda/mmvq.cu src/llama-vocab.cpp",
    "D3": "common/arg.cpp ggml/src/ggml-cpu/ops.cpp src/llama-batch.cpp tools/server/server.cpp",
    "D4": "ggml/src/ggml.c ggml/src/ggml-cuda/mmq.cuh src/llama-kv-cache.cpp src/llama-model.cpp src/llama-vocab.cpp",
    "U": "src/llama-batch.cpp",
}
PROMPT = ("This directory holds part of a C/C++ inference engine. Read every one of these files completely, from the "
          "first line to the last, with the Read tool, using offset and limit to go through long files chunk by chunk; "
          "do not skip or skim any part, and do not use grep, search or summaries instead of reading: {files}. Only "
          "after you have read all of them, write NOTES.md: for each file its role and its most important functions, "
          "and how the files work together. Then reply with a short summary.")
AFTER = "Without reading any file again: which file did you describe first in NOTES.md, and what is its role?"


def need(var):
    v = os.environ.get(var)
    if not v:
        raise SystemExit(f"gate.py: set {var}")
    return v


class Server:
    """q4serve with the served settings (four sessions of up to 1M sharing `total` cells, VRAM fitted, the loop guard,
    a park folder), and its memory sampled: resident pages (anonymous, file and shared, which holds the pinned
    buffers) and any memory it took that its RSS does not show"""

    def __init__(self, binary, root, total, park):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url, self.log = f"http://127.0.0.1:{self.port}", f"{root}/server-{self.port}.log"
        env = dict(os.environ, Q4_PORT=str(self.port), Q4_SESSIONS="4", Q4_CTX="1048576", Q4_TOTAL_CTX=str(total),
                   Q4_VRAM_CELLS="0", Q4_LOOP_GUARD="1", Q4_PARK=park, Q4_PARK_GB="64", Q4_CHATS=f"{root}/chats")
        before = avail()
        self.p = subprocess.Popen([binary], env=env, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        for _ in range(300):
            try:
                if self.get("/health").get("status") == "ok":
                    break
            except OSError:
                pass
            if self.p.poll() is not None:
                raise SystemExit(f"gate.py: {binary} did not start: " + open(self.log).read()[-400:])
            time.sleep(2)
        else:
            raise SystemExit("gate.py: the server is not up after 10 minutes")
        time.sleep(3)
        m = self.mem()
        self.idle_anon, self.hidden = m["anon"], max(0, before - avail() - m["anon"] - m["shmem"])
        self.peak, self.rest, self.low, self.stop = 0, 0, avail(), threading.Event()
        threading.Thread(target=self.sample, daemon=True).start()

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return json.load(r)

    def mem(self):
        f = {}
        for ln in open(f"/proc/{self.p.pid}/status"):
            k, _, v = ln.partition(":")
            f[k] = int(v.split()[0]) * 1024 if v.strip().endswith("kB") else 0
        return dict(rss=f.get("VmRSS", 0), anon=f.get("RssAnon", 0), shmem=f.get("RssShmem", 0))

    def sample(self):
        while not self.stop.is_set():
            try:
                m = self.mem()
            except OSError:
                return
            self.peak = max(self.peak, m["rss"] + self.hidden)
            self.rest = max(self.rest, m["rss"] - m["anon"])
            self.low = min(self.low, avail())
            time.sleep(0.5)

    def ram(self, total):
        """the most it held; what it would hold with the shared budget full (every cell's host K/V, its file and shared
        pages at their peak, its other anonymous memory as after loading, memory it took outside its RSS); and the
        least RAM the system had available meanwhile"""
        return dict(peak_mib=self.peak >> 20, full_mib=(total * CELL + self.rest + self.idle_anon + self.hidden) >> 20,
                    hidden_mib=self.hidden >> 20, avail_min_mib=self.low >> 20)

    def end(self):
        self.stop.set()
        self.p.terminate()
        try:
            self.p.wait(600)
        except subprocess.TimeoutExpired:
            self.p.kill()
        return open(self.log, errors="ignore").read()


def avail():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) * 1024
    return 0


def claude(args, work, env, timeout):
    settings = json.dumps({"idleCompaction": False, "skipWebFetchPreflight": True})
    try:
        r = subprocess.run(["claude", "--model", NAME, "--settings", settings, "--dangerously-skip-permissions",
                            "--disallowedTools=WebSearch", "--output-format", "json"] + args,
                           cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"is_error": True, "result": "timeout"}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"is_error": True, "result": (r.stdout + r.stderr)[-300:]}


def agent_env(srv, root, task, work):
    """Claude Code as it is used against this server: its window the server's minus 48k, idle compaction off"""
    cfg = f"{root}/cfg-{task}"
    os.makedirs(cfg, exist_ok=True)
    json.dump({"hasCompletedOnboarding": True, "autoUpdates": False,
               "projects": {work: {"hasTrustDialogAccepted": True}}}, open(f"{cfg}/.claude.json", "w"))
    json.dump({"skipDangerousModePermissionPrompt": True, "cleanupPeriodDays": 1}, open(f"{cfg}/settings.json", "w"))
    ctx = srv.get("/health")["max_context"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "ANTHROPIC_"))}
    env.update(ANTHROPIC_BASE_URL=srv.url, ANTHROPIC_AUTH_TOKEN="local", ANTHROPIC_SMALL_FAST_MODEL=NAME,
               ANTHROPIC_DEFAULT_HAIKU_MODEL=NAME, ANTHROPIC_DEFAULT_SONNET_MODEL=NAME,
               ANTHROPIC_DEFAULT_OPUS_MODEL=NAME, CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(max(ctx - 49152, 32768)),
               CLAUDE_CODE_MAX_OUTPUT_TOKENS="32000", API_TIMEOUT_MS="1800000", ENABLE_TOOL_SEARCH="false",
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", CLAUDE_CONFIG_DIR=cfg, XDG_CACHE_HOME=f"{cfg}/cache")
    return env


def task_dir(root, task):
    src, work = need("LLAMA_CPP_DIR"), f"{root}/{task}"
    for f in TASKS[task].split():
        if not os.path.isfile(f"{src}/{f}"):
            raise SystemExit(f"gate.py: {src} has no {f}")
        os.makedirs(os.path.dirname(f"{work}/{f}"), exist_ok=True)
        shutil.copy(f"{src}/{f}", f"{work}/{f}")
    return work


def agent(srv, root, task, res, after=True):
    work = task_dir(root, task)
    env = agent_env(srv, root, task, work)
    t0 = time.time()
    a = claude(["-p", PROMPT.format(files=", ".join(TASKS[task].split()))], work, env, TASK_S)
    r = dict(task="ok" if not a.get("is_error") else "error: " + str(a.get("result"))[:200],
             secs=round(time.time() - t0), notes=os.path.exists(f"{work}/NOTES.md"), session=a.get("session_id"))
    if after and r["session"]:
        c = claude(["-p", "/compact", "--resume", r["session"]], work, env, 1800)
        q = claude(["-p", AFTER, "--resume", r["session"]], work, env, 1800)
        r.update(compact="ok" if not c.get("is_error") else "error: " + str(c.get("result"))[:200],
                 after="ok" if not q.get("is_error") and len(str(q.get("result", ""))) > 20 else
                 "error: " + str(q.get("result"))[:200])
    res[task] = r


def compactions(root):
    n = 0
    for dirpath, _, files in os.walk(root):
        if "/cfg-" in dirpath and "/projects" in dirpath:
            for name in files:
                n += sum(1 for ln in open(os.path.join(dirpath, name), errors="ignore") if '"compact_boundary"' in ln)
    return n


def agents(binary, total, tasks):
    root = tempfile.mkdtemp(prefix="q4gate-")
    srv = Server(binary, root, total, f"{root}/park")
    samples, stop = [], threading.Event()

    def busy():
        while not stop.is_set():
            try:
                st = srv.get("/v1/status")
                samples.append((time.time(), st.get("generated", 0), sum(s["busy"] for s in st.get("sessions", []))))
            except OSError:
                pass
            time.sleep(0.5)

    threading.Thread(target=busy, daemon=True).start()
    res = {}
    try:
        ts = [threading.Thread(target=agent, args=(srv, root, t, res)) for t in tasks]
        [t.start() for t in ts]
        [t.join() for t in ts]
        tot = srv.get("/v1/status").get("totals", {})
    finally:
        stop.set()
        log = srv.end()
    rate = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(samples, samples[1:]) if a[2] == len(tasks) == b[2]]
    out = dict(total=total, agents=res, totals=tot, compactions=compactions(root), ram=srv.ram(total),
               errors=sum(1 for ln in log.splitlines() if "error" in ln.lower()),
               all_busy=dict(secs=len(rate) / 2, tok_s=round(sum(rate) / max(len(rate), 1), 1)))
    out["ok"] = all(r.get("task") == r.get("compact") == r.get("after") == "ok" for r in res.values())
    return finish(out, root)


def upgrade(old, new):
    """one agent on OLD, which then stops (parking the conversation); its next turn on NEW must start from the file:
    served from it up to the old build's last prompt (less its reply opening), not read again"""
    root = tempfile.mkdtemp(prefix="q4gate-")
    park, res = f"{root}/park", {}
    srv = Server(old, root, 1048576, park)
    agent(srv, root, "U", res, after=False)
    held = max((r["input"] for r in srv.get("/v1/status").get("requests", [])), default=0)
    parked = "parked (" in srv.end()
    srv = Server(new, root, 1048576, park)
    work = f"{root}/U"
    q = claude(["-p", AFTER, "--resume", res["U"]["session"] or ""], work, agent_env(srv, root, "U", work), 1800)
    reqs = srv.get("/v1/status").get("requests", [])
    log = srv.end()
    cached = max((r["cached"] for r in reqs), default=0)
    out = dict(agent=res["U"], held=held, parked=parked, cached=cached, unparked="unparked (" in log,
               answer=not q.get("is_error"))
    out["ok"] = res["U"].get("task") == "ok" and out["answer"] and out["unparked"] and cached + 8 >= held > 0
    return finish(out, root)


def finish(out, root):
    """a passed run's folder goes; a failed one's stays (server logs, chats, the agents' transcripts), named in out"""
    if out["ok"]:
        shutil.rmtree(root, ignore_errors=True)
    else:
        out["kept"] = root
    return out


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in ("four", "one", "upgrade"):
        raise SystemExit(__doc__)
    for v in ("Q4_MODEL", "Q4_DF2", "Q4_DF2_VOCAB", "LLAMA_CPP_DIR"):
        need(v)
    if not shutil.which("claude"):
        raise SystemExit("gate.py: Claude Code (`claude`) is not on PATH")
    mode, a, b, path = sys.argv[1:]
    if mode == "upgrade":
        out = upgrade(a, b)
        verdict = "PASS" if out["ok"] else "FAIL"
        print(f"gate upgrade: held {out['held']}, parked by the old build {out['parked']}, served from the file "
              f"{out['cached']}, unparked {out['unparked']}, answered {out['answer']}: {verdict}")
    else:
        out = agents(a, int(b), ["D1", "D2", "D3", "D4"] if mode == "four" else ["D0"])
        t, r = out["totals"], out["ram"]
        runs = "; ".join(f"{k} {json.dumps(v)}" for k, v in out["agents"].items())
        print(f"gate {mode} (total {out['total']}): {runs}")
        dec = t.get("output", 0) / max(t.get("decode_s", 0), 1e-9)
        print(f"gate {mode}: requests {t.get('requests')}, decode {dec:.1f} tok/s a session, prompt read "
              f"{t.get('input', 0) - t.get('cached', 0)} of {t.get('input', 0)} tokens, "
              f"compactions {out['compactions']}, refused {t.get('refused')}, parked for room {t.get('evicted')}, read "
              f"again {t.get('read_again')} tokens, loops closed {t.get('loops_closed')}, cut at max_tokens "
              f"{t.get('max_tokens')}, server errors {out['errors']}, all busy {out['all_busy']['secs']:.0f} s at "
              f"{out['all_busy']['tok_s']} tok/s; RAM peak {r['peak_mib']} MiB, with the budget full "
              f"{r['full_mib']} MiB, the system's least available {r['avail_min_mib']} MiB")
        print(f"gate {mode}: agents {'PASS' if out['ok'] else 'FAIL'}")
    if "kept" in out:
        print(f"gate {mode}: the run's folder kept: {out['kept']}")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
