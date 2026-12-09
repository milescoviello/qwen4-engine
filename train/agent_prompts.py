"""Agent-session training prompts for the drafter: conversations shaped like Claude Code's, rendered by the server.

    python3 train/agent_prompts.py OUT.ids N SEED REQUEST.json SOURCE_DIR [SOURCE_DIR ...]

REQUEST.json is one captured Anthropic Messages request from the agent (its first line may be the request path); its
system prompt, tools and first user message's context blocks start every conversation. Each conversation then has a
coding task about a source file from the given directories and zero to three earlier agent steps (Read, Bash, Edit
calls with their results), and ends where the model writes its next turn. Q4SERVE names the q4serve binary (its
`render` subcommand turns a request into the ids the server reads) and Q4_MODEL the GGUF.
"""

import json
import os
import random
import subprocess
import sys

from prompts import sources

TASKS = [
    "Explain how {f} works and how its parts fit together.",
    "There is a report that {f} misbehaves when an error happens. Find the likely cause and fix it.",
    "Add a short doc comment to each public function in {f} that lacks one.",
    "Make the hot path in {f} faster. Measure first if you can.",
    "Write unit tests for the main functions in {f}.",
    "Refactor the longest function in {f} into smaller ones without changing behaviour.",
    "Review {f} for bugs, races and unclear names, and list what you would change.",
    "Add input validation with clear error messages to {f}.",
    "Port the core logic of {f} to Rust and keep the same behaviour.",
    "Add logging around the error paths in {f}.",
    "Find every place {f} could leak a resource and fix it.",
    "Rename the confusing identifiers in {f} and update their uses.",
    "Summarize what changed recently around {f} and whether it looks safe.",
    "Remove dead code from {f}.",
    "Make {f} handle empty and very large inputs correctly.",
    "Add a command-line flag to {f} that turns on verbose output.",
]
NOTES = [
    "I'll start by reading {f}.",
    "Let me look at {f} first.",
    "First I need to see the file.",
    "Reading the file before changing anything.",
]


def numbered(lines, start=1):
    return "\n".join(f"{start + i:6}\t{line}" for i, line in enumerate(lines))


def tool_use(i, name, args, note):
    blocks = [{"type": "thinking", "thinking": note, "signature": "q4"}] if note else []
    return {"role": "assistant", "content": blocks + [{"type": "tool_use", "id": f"toolu_{i:04d}", "name": name,
                                                       "input": args}]}


def tool_result(i, text):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_{i:04d}", "content": text}]}


def steps(rng, path, root, lines):
    """Zero to three earlier agent steps about the file: a Read, then a Bash look around or an Edit."""
    rel = os.path.relpath(path, root)
    shown = "/work/" + os.path.basename(root) + "/" + rel
    out = []
    n = rng.choice([0, 1, 1, 2, 2, 3])
    if n >= 1:
        lim = rng.randint(80, 400)
        out += [tool_use(1, "Read", {"file_path": shown}, rng.choice(NOTES).format(f=os.path.basename(path))),
                tool_result(1, numbered(lines[:lim]))]
    if n >= 2:
        d = os.path.dirname(path)
        listing = "\n".join(sorted(os.listdir(d))[:60])
        out += [tool_use(2, "Bash", {"command": f"ls {os.path.dirname(shown)}", "description": "List the folder"},
                         "Let me see what else is in this folder."), tool_result(2, listing)]
    if n >= 3 and len(lines) > 20:
        k = rng.randint(0, len(lines) - 4)
        old = "\n".join(lines[k:k + 3])
        out += [tool_use(3, "Edit", {"file_path": shown, "old_string": old, "new_string": old + "\n"},
                         "I'll make the first change."),
                tool_result(3, f"The file {shown} has been updated successfully.")]
    return out


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    out, n, seed, req = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    text = open(req).read()
    base = json.loads(text[text.index("{"):].split("\n")[0])
    context = [b for b in base["messages"][0]["content"] if b["type"] == "text"][:-1]
    rest = [m for m in base["messages"][1:] if m["role"] == "system"]
    roots = sys.argv[5:]
    files = [(f, r) for r in roots for f in sources([r]) if 2_000 < os.path.getsize(f) < 80_000]
    if not files:
        sys.exit("agent_prompts.py: no source files in the given directories")
    rng = random.Random(seed)
    with open(out, "w") as f:
        for i in range(n):
            path, root = rng.choice(files)
            lines = open(path, errors="replace").read().splitlines()
            task = rng.choice(TASKS).format(f=os.path.basename(path))
            body = dict(base, messages=[{"role": "user", "content": context + [{"type": "text", "text": task}]}]
                        + rest + steps(rng, path, root, lines))
            r = rng.random()
            body["thinking"] = {"type": "disabled"} if r < 0.1 else {"type": "adaptive"}
            body["output_config"] = {"effort": "low" if r < 0.25 else "high"}
            ids = subprocess.run([os.environ["Q4SERVE"], "render"], input=json.dumps(body), capture_output=True,
                                 text=True, check=True).stdout.strip()
            f.write(ids + "\n")
            print(f"prompt {i + 1} / {n}: {ids.count(',') + 1} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
