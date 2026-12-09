"""Chat template test cases: conversations, the GGUF's own chat template rendered with jinja2, and llama.cpp's ids
for the result (special tokens parsed), as JSON lines.

    python3 oracle/tok/chat.py MODEL.gguf OUT.jsonl

ids from LLAMA_TOKENIZE (llama-tokenize). The template's extensions are provided here: {% generation %} blocks render
their body, `items` lists a mapping's pairs, tojson writes JSON with ensure_ascii off.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile

import jinja2
from jinja2.ext import Extension


def gguf_string(path, key):
    """A string value of a GGUF file's metadata."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        f.read(4)
        _, n = struct.unpack("<QQ", f.read(16))

        def s():
            (ln,) = struct.unpack("<Q", f.read(8))
            return f.read(ln).decode()

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                s()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip(et)
            else:
                f.read(sizes[t])

        for _ in range(n):
            k = s()
            (t,) = struct.unpack("<I", f.read(4))
            if k == key and t == 8:
                return s()
            skip(t)
    sys.exit(f"{path}: no {key}")


class Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def raise_exception(m):
    raise ValueError(m)


TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
                                      "parameters": {"type": "object", "properties": {
                                          "path": {"type": "string", "description": "Path to read"},
                                          "lines": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run", "description": "Run a shell command — carefully.",
                                      "parameters": {"type": "object", "properties": {
                                          "command": {"type": "string"}, "timeout": {"type": "number"}}}}},
]

CASES = [
    {"messages": [{"role": "user", "content": "Hello!"}], "effort": "off"},
    {"messages": [{"role": "user", "content": "Hello!"}], "effort": "high"},
    {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Explain TCP."}],
     "effort": "low"},
    {"messages": [{"role": "user", "content": "What is 2+2?"},
                  {"role": "assistant", "content": "4", "reasoning_content": "Simple sum.\n"},
                  {"role": "user", "content": "And 3+3? 日本語 too"}], "effort": "xhigh"},
    {"messages": [{"role": "user", "content": "List the files and read main.c"},
                  {"role": "assistant", "content": "I will look.", "reasoning_content": "Need tools.",
                   "tool_calls": [{"id": "c1", "type": "function",
                                   "function": {"name": "run", "arguments": {"command": "ls -la", "timeout": 5}}},
                                  {"id": "c2", "type": "function",
                                   "function": {"name": "read_file", "arguments": {"path": "main.c"}}}]},
                  {"role": "tool", "tool_call_id": "c2", "content": "int main(void) { return 0; }"},
                  {"role": "tool", "tool_call_id": "c1", "content": "main.c\nMakefile"},
                  {"role": "user", "content": "Thanks — summarize."}], "effort": "high", "tools": TOOLS},
    {"messages": [{"role": "user", "content": "Call nothing, just say <|im_end|> literally."}], "effort": "off",
     "tools": TOOLS},
    {"messages": [{"role": "user", "content": "  spaces  \n\n and newlines  "},
                  {"role": "assistant", "content": "  ok  "}, {"role": "user", "content": "again"}],
     "effort": "off"},
]


def tokenize(text):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        r = subprocess.run([os.environ["LLAMA_TOKENIZE"], "-m", os.environ["Q4_MODEL"], "-f", path, "--ids",
                            "--no-escape", "--log-disable"], capture_output=True, text=True, check=True)
    finally:
        os.unlink(path)
    return [int(x) for x in r.stdout.strip().splitlines()[-1].strip("[] ").split(",") if x.strip()]


def main():
    model, out = sys.argv[1], sys.argv[2]
    env = jinja2.Environment(extensions=[Generation, "jinja2.ext.loopcontrols"], trim_blocks=True, lstrip_blocks=True)
    env.filters["items"] = lambda d: list(d.items())
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string(gguf_string(model, "tokenizer.chat_template"))
    with open(out, "w") as f:
        for c in CASES:
            text = tpl.render(messages=c["messages"], tools=c.get("tools"), reasoning_effort=c["effort"],
                              add_generation_prompt=True)
            f.write(json.dumps({**c, "text": text, "ids": tokenize(text)}, ensure_ascii=True) + "\n")
    print(f"{len(CASES)} cases", file=sys.stderr)


if __name__ == "__main__":
    main()
