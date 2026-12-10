"""Drafter training prompts from real agent sessions: Claude Code transcripts (JSONL), cut where the model speaks next.

    python3 train/session_prompts.py OUT.ids N SEED REQUEST.json TRANSCRIPT.jsonl [TRANSCRIPT.jsonl ...]

Each transcript's main thread (not its side chains) becomes Anthropic messages; N cut points, spread over the
transcripts at random, each end after a user turn (a prompt or tool results). A prompt keeps the session's first
message and as many of the latest messages before the cut as fit MAX_CHARS, under the system prompt and tools of
REQUEST.json (one captured request, as for agent_prompts.py), so every prompt starts the same. Q4SERVE names the q4serve
binary (its `render` subcommand gives the ids the server reads) and Q4_MODEL the GGUF.
"""

import json
import os
import random
import subprocess
import sys

MAX_CHARS = 90_000
KINDS = {"text", "thinking", "tool_use", "tool_result", "image"}


def blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    return [b for b in content if isinstance(b, dict) and b.get("type") in KINDS]


def messages(path):
    """The main thread as alternating user/assistant messages (an assistant message's blocks share one id)."""
    out, last_id = [], None
    for line in open(path, errors="replace"):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") not in ("user", "assistant") or ev.get("isSidechain") or ev.get("isMeta"):
            continue
        msg = ev.get("message") or {}
        role, bs = msg.get("role"), blocks(msg.get("content", ""))
        if role not in ("user", "assistant") or not bs:
            continue
        for b in bs:
            if b["type"] == "thinking":
                b.setdefault("signature", "q4")
        mid = msg.get("id")
        if out and out[-1]["role"] == role and (role == "user" or mid == last_id):
            out[-1]["content"] += bs
        else:
            out.append({"role": role, "content": bs})
        last_id = mid
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def size(m):
    return len(json.dumps(m["content"]))


def window(msgs, cut):
    """The first message and the latest messages before cut that fit MAX_CHARS, starting on a user turn."""
    keep, total = [], size(msgs[0])
    for m in reversed(msgs[1:cut]):
        if total + size(m) > MAX_CHARS:
            break
        keep.append(m)
        total += size(m)
    keep.reverse()
    while keep and keep[0]["role"] != "assistant":
        keep.pop(0)  # after the first (user) message the next must be the model's
    return [msgs[0]] + keep


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    out, n, seed, req = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    text = open(req).read()
    base = json.loads(text[text.index("{"):].split("\n")[0])
    sessions = []
    for path in sys.argv[5:]:
        msgs = messages(path)
        cuts = [i for i in range(2, len(msgs)) if msgs[i]["role"] == "assistant" and msgs[i - 1]["role"] == "user"]
        if cuts:
            sessions.append((msgs, cuts))
    if not sessions:
        sys.exit("session_prompts.py: no usable transcripts")
    rng = random.Random(seed)
    with open(out, "w") as f:
        for i in range(n):
            msgs, cuts = rng.choice(sessions)
            body = dict(base, messages=window(msgs, rng.choice(cuts)))
            r = rng.random()
            body["thinking"] = {"type": "disabled"} if r < 0.1 else {"type": "adaptive"}
            body["output_config"] = {"effort": "low" if r < 0.25 else "high"}
            run = subprocess.run([os.environ["Q4SERVE"], "render"], input=json.dumps(body), capture_output=True,
                                 text=True)
            if run.returncode != 0:
                print(f"prompt {i + 1} / {n}: skipped ({run.stderr.strip()[:120]})", file=sys.stderr)
                continue
            ids = run.stdout.strip()
            f.write(ids + "\n")
            print(f"prompt {i + 1} / {n}: {ids.count(',') + 1} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
