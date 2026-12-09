"""Builds the drafter's training prompts: chat-formatted Qwen4 prompts, one line of comma-separated token ids each.

    python3 train/prompts.py OUT.ids N_TASKS SEED SOURCE_DIR [SOURCE_DIR ...]

Half are coding and general tasks; half put a source file from the given directories in front of a request about
it, the way an agent's tool results do. Both thinking off and on, with a plain or an agent system prompt. Token ids
come from LLAMA_TOKENIZE (a llama-tokenize binary) with Q4_MODEL (the GGUF), so special tokens map exactly as the
engine reads them.
"""

import os
import random
import subprocess
import sys
import tempfile

LANGS = ["C", "C++", "Rust", "Python", "Go", "TypeScript", "Java", "Bash", "CUDA C++", "SQL", "Haskell", "Zig"]
TASKS = [
    "Implement {thing} in {lang}. Keep it short and explain the tricky parts in comments.",
    "Write {lang} code for {thing}, with tests.",
    "Explain how {thing} works, then sketch it in {lang}.",
    "Review this plan for {thing} in {lang} and list what could go wrong.",
    "Write a {lang} command-line tool that does {thing}. Handle errors properly.",
    "What is the fastest way to do {thing} in {lang}? Show the code and measure it.",
]
THINGS = [
    "a lock-free queue", "an LRU cache", "a JSON parser", "a thread pool", "a rate limiter", "a trie",
    "a ring buffer", "Dijkstra's shortest paths", "a bloom filter", "a CSV to Parquet converter", "an HTTP client "
    "with retries", "a file watcher", "a consistent hash ring", "a B-tree", "an arena allocator", "a regex matcher",
    "a merge of sorted files", "a websocket echo server", "a SHA-256 hasher", "a Markdown to HTML converter",
    "a sparse matrix multiply", "a top-k over a stream", "a retrying job scheduler", "a config file loader",
    "a diff of two directories", "a tokenizer for arithmetic expressions", "a TCP port scanner for localhost",
    "an interval tree", "a union-find", "a k-means clustering", "a log rotator", "a dependency resolver",
]
ASKS = [
    "Explain what this file does and how its parts fit together.",
    "Find bugs or risky spots in this file and show fixes.",
    "Write unit tests for the main functions in this file.",
    "Refactor the longest function here into smaller ones and show the result.",
    "Add documentation comments to the public functions in this file.",
    "Speed this code up where it matters and explain each change.",
]
GENERAL = [
    "Summarize the trade-offs between processes and threads.",
    "How does TCP congestion control work?",
    "Explain how a CPU cache hierarchy affects a matrix transpose.",
    "Write a short guide to git rebase versus merge.",
    "What happens between typing a URL and seeing the page?",
    "Explain floating point rounding with examples.",
    "Give a plan to migrate a service from REST to gRPC.",
    "How do I profile a slow Python program?",
]
AGENT_SYSTEM = (
    "You are a coding agent working in the user's repository. You can call tools: read_file(path), "
    "write_file(path, text), run(command), search(pattern). Think about the task, call tools when you need them by "
    "writing a JSON object {\"tool\": name, \"args\": {...}}, and finish with a short summary of what you changed."
)
SOURCE_EXT = {".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".rs", ".py", ".go", ".ts", ".js", ".java", ".sh"}


def chat(system, user, think):
    s = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    return s + ("<think>\n" if think else "<think></think>")


def sources(dirs):
    out = []
    for d in dirs:
        for root, _, files in os.walk(d):
            if "/." in root or "/build" in root:
                continue
            out += [os.path.join(root, f) for f in files if os.path.splitext(f)[1] in SOURCE_EXT]
    return out


def tokenize(text):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        r = subprocess.run([os.environ["LLAMA_TOKENIZE"], "-m", os.environ["Q4_MODEL"], "-f", path, "--ids",
                            "--log-disable"], capture_output=True, text=True, check=True)
    finally:
        os.unlink(path)
    ids = r.stdout.strip().splitlines()[-1].strip("[] ")
    return [int(x) for x in ids.split(",")]


def main():
    if len(sys.argv) < 5:
        sys.exit("usage: prompts.py OUT.ids N_TASKS SEED SOURCE_DIR [SOURCE_DIR ...]")
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    files = sources(sys.argv[4:])
    if not files:
        sys.exit("prompts.py: no source files in the given directories")
    rng = random.Random(seed)
    lines = []
    for i in range(n):
        think = rng.random() < 0.5
        system = AGENT_SYSTEM if rng.random() < 0.5 else "Reasoning effort is set to " + ("high." if think else "off.")
        if i % 2 == 0:
            task = rng.choice(GENERAL) if rng.random() < 0.2 else rng.choice(TASKS).format(
                thing=rng.choice(THINGS), lang=rng.choice(LANGS))
            user = task
        else:
            path = rng.choice(files)
            with open(path, errors="replace") as f:
                text = "".join(f.readlines()[: rng.randint(60, 400)])
            user = f"{os.path.basename(path)}:\n```\n{text}\n```\n\n{rng.choice(ASKS)}"
        lines.append(",".join(map(str, tokenize(chat(system, user, think)))))
        print(f"prompt {i + 1} / {n}: {len(lines[-1].split(','))} tokens", file=sys.stderr)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
