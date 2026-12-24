#!/usr/bin/env python3
"""The hard benchmark: results, time and speed of a served model on items it cannot ace (BENCH.md).

    hard.py selftest                         generators and graders checked against second methods (CPU only)
    hard.py run --url URL --out RUN.json [--seed N] [--parts math,code,long,agent] [--workers 4]
    hard.py report RUN.json [--base BASE.json]   the report; with a baseline, the gates (exit 1 if one fails)
"""

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hardagent  # noqa: E402
import hardcode  # noqa: E402
import hardlong  # noqa: E402
import hardmath  # noqa: E402

PARTS = ("math", "code", "long", "agent")
FILLER = re.compile(r"h+m+")


# --- the server ---

def post(url, body, timeout=7200):
    req = urllib.request.Request(f"{url}/v1/messages", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def totals(url):
    with urllib.request.urlopen(f"{url}/v1/status", timeout=30) as r:
        return json.load(r).get("totals", {})


def ask(url, model, item, client):
    body = {"model": model, "max_tokens": item["max_tokens"], "messages": [{"role": "user", "content": item["prompt"]}],
            "metadata": {"user_id": client}}
    if item.get("system"):
        body["system"] = item["system"]
    t0 = time.time()
    try:
        r = post(url, body)
    except Exception as e:  # a refused or failed request is an unsolved item, recorded with its error
        return dict(text="", thinking="", error=str(e)[:300], wall=time.time() - t0, usage={}, stop="error")
    text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    thinking = "".join(b.get("thinking", "") for b in r.get("content", []) if b.get("type") == "thinking")
    return dict(text=text, thinking=thinking, wall=time.time() - t0, usage=r.get("usage", {}),
                stop=r.get("stop_reason", ""))


# --- grading ---

def final_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)", text)
    return m[-1].strip().strip("`").strip() if m else None


def same(got, want):
    if got is None:
        return False
    g, w = re.sub(r"\s+", "", got).lower().rstrip("."), re.sub(r"\s+", "", want).lower()
    if re.fullmatch(r"-?\d+", w):
        g = g.replace(",", "")
    return g == w


def sandbox(argv, cwd, timeout, stdin=None):
    """argv in a sandbox: read-only system, no network, no home, writable cwd only; (exit code, output)"""
    if not shutil.which("bwrap"):
        raise SystemExit("hard.py: bwrap is needed to run the model's code (no sandbox, no run)")
    wrap = ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/home", "--tmpfs", "/tmp", "--tmpfs", "/run",
            "--bind", cwd, cwd, "--dev", "/dev", "--proc", "/proc", "--unshare-net", "--unshare-pid",
            "--die-with-parent", "--chdir", cwd, "--setenv", "HOME", "/tmp", "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    try:
        p = subprocess.run(wrap + argv, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr if stdin is None else p.stdout
    except subprocess.TimeoutExpired:
        return -9, "timeout"


def grade_code(text, tests):
    blocks = re.findall(r"```python[ \t]*\n(.*?)```", text, re.S)
    if not blocks:
        return 0, len(tests)
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "main.py"), "w") as f:
            f.write(blocks[-1])
        passed = 0
        for inp, want in tests:
            code, out = sandbox([sys.executable, "main.py"], tmp, hardcode.LIMIT, stdin=inp)
            passed += code == 0 and out.strip() == want.strip()
        return passed, len(tests)


def behavior(thinking):
    words = [w for w in (re.sub(r"[^a-z]", "", x.lower()) for x in thinking.split()) if w]
    return len(words), sum(1 for w in words if FILLER.fullmatch(w))


# --- running the parts ---

def run_items(url, model, items, workers, grade):
    """items in parallel (one worker a client); groups of items that share a document go in order in one worker"""
    groups = {}
    for it in items:
        groups.setdefault(it.get("group", it["id"]), []).append(it)

    def work(group):
        out = []
        for it in groups[group]:
            r = ask(url, model, it, f"hard-{group}")
            ok, detail = grade(it, r)
            words, filler = behavior(r["thinking"])
            out.append(dict(id=it["id"], part=it["part"], ok=ok, detail=detail, wall=round(r["wall"], 1),
                            output_tokens=r["usage"].get("output_tokens", 0), stop=r["stop"],
                            reasoning_words=words, filler_words=filler, error=r.get("error"),
                            reasoning=r["thinking"], answer_text=r["text"]))
        return out

    with cf.ThreadPoolExecutor(workers) as ex:
        return [x for res in ex.map(work, list(groups)) for x in res]


def grade_answer(it, r):
    got = final_answer(r["text"])
    return same(got, it["answer"]), {"got": got, "want": it["answer"]}


def grade_tests(it, r):
    p, n = grade_code(r["text"], it["tests"])
    return p == n, {"passed": p, "tests": n}


def claude_task(task, url, model, root, timeout):
    """Claude Code on one agent task in its own directory and config; the hidden tests' result"""
    work, cfg = os.path.join(root, task), os.path.join(root, f"cfg-{task}")
    hardagent.make(task, work)
    os.makedirs(cfg)
    json.dump({"hasCompletedOnboarding": True, "autoUpdates": False,
               "projects": {work: {"hasTrustDialogAccepted": True}}}, open(f"{cfg}/.claude.json", "w"))
    json.dump({"skipDangerousModePermissionPrompt": True, "cleanupPeriodDays": 1}, open(f"{cfg}/settings.json", "w"))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "ANTHROPIC_"))}
    env.update(ANTHROPIC_BASE_URL=url, ANTHROPIC_AUTH_TOKEN="local", ANTHROPIC_SMALL_FAST_MODEL=model,
               ANTHROPIC_DEFAULT_HAIKU_MODEL=model, ANTHROPIC_DEFAULT_SONNET_MODEL=model,
               ANTHROPIC_DEFAULT_OPUS_MODEL=model, CLAUDE_CODE_MAX_OUTPUT_TOKENS="32000", API_TIMEOUT_MS="1800000",
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", CLAUDE_CONFIG_DIR=cfg, XDG_CACHE_HOME=f"{cfg}/cache")
    t0 = time.time()
    try:
        subprocess.run(["claude", "--model", model, "--dangerously-skip-permissions",
                        "--disallowedTools=Agent,WebSearch,WebFetch", "-p", hardagent.PROMPT],
                       cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)
        end = "done"
    except subprocess.TimeoutExpired:
        end = "timeout"
    wall = time.time() - t0
    passed, total = hardagent.grade(task, work, lambda a, c, t: sandbox(a, c, t))
    words = filler = 0
    for dirpath, _, files in os.walk(os.path.join(cfg, "projects")):
        for name in files:
            for ln in open(os.path.join(dirpath, name), errors="ignore"):
                try:
                    m = json.loads(ln)
                except ValueError:
                    continue
                for b in (m.get("message") or {}).get("content") or []:
                    if isinstance(b, dict) and b.get("type") == "thinking":
                        w, f = behavior(b.get("thinking", ""))
                        words, filler = words + w, filler + f
    return dict(id=f"agent-{task}", part="agent", ok=passed == total, detail={"passed": passed, "tests": total,
                "end": end}, wall=round(wall, 1), output_tokens=0, stop=end, reasoning_words=words,
                filler_words=filler, error=None)


def run_agent(url, model, workers, timeout):
    if not shutil.which("claude"):
        raise SystemExit("hard.py: the agent part needs Claude Code (`claude`) on PATH")
    with tempfile.TemporaryDirectory() as root:
        with cf.ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda t: claude_task(t, url, model, root, timeout), hardagent.TASKS))


def items_of(part, seed):
    if part == "math":
        return hardmath.items(seed, 3)
    if part == "code":
        return hardcode.items(seed)
    its = hardlong.items(seed)
    for it in its:
        it["group"] = it["id"].rsplit("-", 1)[0]
    return its


def run(args):
    parts = args.parts.split(",")
    for p in parts:
        if p not in PARTS:
            raise SystemExit(f"hard.py: no part {p} (parts: {', '.join(PARTS)})")
    out = dict(meta=dict(seed=args.seed, url=args.url, model=args.model, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                         workers=args.workers), parts={}, items=[])
    for p in parts:
        before, t0 = totals(args.url), time.time()
        if p == "agent":
            res = run_agent(args.url, args.model, args.workers, args.agent_timeout)
        else:
            its = items_of(p, args.seed)
            res = run_items(args.url, args.model, its, args.workers, grade_tests if p == "code" else grade_answer)
        after = totals(args.url)
        d = {k: after.get(k, 0) - before.get(k, 0) for k in after if isinstance(after.get(k), (int, float))}
        out["parts"][p] = dict(wall=round(time.time() - t0, 1), server=d)
        out["items"] += res
        print(f"{p}: {sum(r['ok'] for r in res)}/{len(res)} in {time.time() - t0:.0f} s", flush=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    print(report(out, None)[0])


# --- the report and the gates ---

def wilson(k, n):
    if n == 0:
        return 0.0, 0.0
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def speed(s):
    dec = s.get("output", 0) / s["decode_s"] if s.get("decode_s") else 0.0
    read = (s.get("input", 0) - s.get("cached", 0)) / s["prefill_s"] if s.get("prefill_s") else 0.0
    rnd = s.get("output", 0) / s["rounds"] if s.get("rounds") else 0.0
    return dec, read, rnd


def report(run_, base):
    lines, fails = [], []
    items = run_["items"]
    wall = sum(p["wall"] for p in run_["parts"].values())
    solved = sum(r["ok"] for r in items)
    lines.append(f"hard benchmark, seed {run_['meta']['seed']}, {run_['meta']['started']}: {solved}/{len(items)} "
                 f"solved in {wall / 60:.1f} min = {solved / max(wall, 1e-9) * 3600:.1f} solved per hour")
    lines.append(f"{'part':6s} {'solved':>9s} {'95% interval':>14s} {'min':>6s} {'per h':>6s} {'out tok':>8s} "
                 f"{'dec t/s':>8s} {'read t/s':>9s} {'t/round':>8s} {'cut':>4s} {'filler':>7s}")
    for p, info in run_["parts"].items():
        rs = [r for r in items if r["part"] == p]
        k, n = sum(r["ok"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        dec, read, rnd = speed(info["server"])
        words = sum(r["reasoning_words"] for r in rs)
        filler = sum(r["filler_words"] for r in rs)
        cut = sum(1 for r in rs if r["stop"] in ("max_tokens", "timeout"))
        lines.append(f"{p:6s} {k:>4d}/{n:<4d} {100 * lo:6.0f}-{100 * hi:3.0f}% {info['wall'] / 60:6.1f} "
                     f"{k / max(info['wall'], 1e-9) * 3600:6.1f} {info['server'].get('output', 0):8d} {dec:8.1f} "
                     f"{read:9.0f} {rnd:8.2f} {cut:4d} {100 * filler / max(words, 1):6.2f}%")
    if base is not None:
        fails = gates(run_, base, lines)
        lines.append("gates: " + ("all pass" if not fails else "FAILED: " + "; ".join(fails)))
    return "\n".join(lines), fails


def gates(run_, base, lines):
    """better answers or the same work no slower, against a baseline run of the same seed: accuracy (paired items,
    one-sided exact tests at 5%) decides first; a run that gains items beyond chance passes whatever its speed (the
    owner: if the benchmark gets better, speed does not matter); a run level within chance does the same work, so its
    wall time stays at 105% and each part's decode speed at 97% of the baseline's. Prompt reading is gated by
    tools/speed.sh: a part's reading rate here moves with the decode work beside its prompts."""
    fails = []
    b = {r["id"]: r["ok"] for r in base["items"]}
    pairs = [(b[r["id"]], r["ok"]) for r in run_["items"] if r["id"] in b]
    lost = sum(1 for x, y in pairs if x and not y)
    won = sum(1 for x, y in pairs if y and not x)
    n = lost + won
    p = sum(math.comb(n, i) for i in range(lost, n + 1)) / 2 ** n if n else 1.0
    q = sum(math.comb(n, i) for i in range(won, n + 1)) / 2 ** n if n else 1.0
    lines.append(f"accuracy against the baseline: {won} gained, {lost} lost of {len(pairs)} paired items "
                 f"(p = {p:.3f} that the losses are chance, {q:.3f} that the gains are)")
    if p < 0.05:
        return [f"accuracy dropped ({lost} lost, {won} gained, p = {p:.3f})"]
    if q < 0.05:
        return fails
    for part, info in run_["parts"].items():
        if part not in base["parts"]:
            continue
        d0, _, _ = speed(base["parts"][part]["server"])
        d1, _, _ = speed(info["server"])
        if d0 and d1 < 0.97 * d0:
            fails.append(f"{part} decode {d1:.1f} < 97% of {d0:.1f} tok/s")
    w0 = sum(p["wall"] for k, p in base["parts"].items() if k in run_["parts"])
    w1 = sum(p["wall"] for p in run_["parts"].values())
    if w0 and w1 > 1.05 * w0:
        fails.append(f"wall time {w1 / 60:.1f} > 105% of {w0 / 60:.1f} min for the same work")
    return fails


def selftest():
    bad = hardmath.selftest() + hardcode.selftest() + hardlong.selftest() + hardagent.selftest()
    checks = [same("12,345", "12345"), same(" Riga, Lima ", "riga,lima"), not same("12", "13"), not same(None, "1"),
              final_answer("x\nANSWER: 7\n") == "7", final_answer("ANSWER: `a,b`") == "a,b"]
    if not all(checks):
        bad.append(f"answer grading {checks}")
    bad += gate_selftest()
    return bad


def gate_selftest():
    """the gates on made-up runs: more answers pass however slow; the same work taking longer, fewer answers and slower
    decode for the same answers fail"""
    def run(ok, wall, dec):
        items = [dict(id=f"i{k}", part="math", ok=v) for k, v in enumerate(ok)]
        return dict(items=items, parts={"math": dict(wall=wall, server=dict(output=dec, decode_s=1.0))})
    short = run([True] * 14 + [False] * 38, 17.2 * 60, 182)
    fuller = run([True] * 29 + [False] * 23, 25.6 * 60, 192)
    same = run([True] * 14 + [False] * 38, 22.0 * 60, 182)
    worse = run([False] * 10 + [True] * 4 + [False] * 38, 17.2 * 60, 182)
    slower = run([True] * 14 + [False] * 38, 17.2 * 60, 170)
    fuller_slow = run([True] * 29 + [False] * 23, 60.0 * 60, 120)
    want = [(fuller, short, []), (fuller_slow, short, []), (same, short, ["wall time"]), (worse, short, ["accuracy"]),
            (slower, short, ["decode"])]
    bad = []
    for r, b, w in want:
        got = gates(r, b, [])
        if len(got) != len(w) or not all(x in g for x, g in zip(w, got)):
            bad.append(f"gates: want {w}, got {got}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--parts", default=",".join(PARTS))
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--model", default="qwen4-35b-a3b")
    r.add_argument("--agent-timeout", type=int, default=1500)
    p = sub.add_parser("report")
    p.add_argument("run")
    p.add_argument("--base")
    a = ap.parse_args()
    if a.cmd == "selftest":
        bad = selftest()
        print("selftest: " + ("ok" if not bad else "FAILED\n" + "\n".join(bad)))
        sys.exit(1 if bad else 0)
    if a.cmd == "run":
        run(a)
        return
    text, fails = report(json.load(open(a.run)), json.load(open(a.base)) if a.base else None)
    print(text)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
