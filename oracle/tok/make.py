"""Tokenizer test cases: texts and the token ids llama.cpp gives them (special tokens parsed), as JSON lines.

    python3 oracle/tok/make.py OUT.jsonl SOURCE_FILE [SOURCE_FILE ...]

Hand-written edge cases plus slices of the given files; ids from LLAMA_TOKENIZE (llama-tokenize) with Q4_MODEL.
"""

import json
import os
import random
import subprocess
import sys
import tempfile

CASES = [
    "Hello world", "  leading", "trailing  ", "a  b   c\t\td", "x\n\ny", "line\r\nwindows\r\n", "\n\n\n",
    "it's they're we've I'm we'll he'd IT'S THEY'RE", "don't 'quoted' 's", "12345 3.14159 1e-9 0x1F",
    "a1b2c3 ver2.0", "café naïve façade résumé", "日本語のテキスト、句読点。", "中文字符和标点，测试。",
    "한국어 텍스트", "Привет, мир!", "مرحبا بالعالم", "עברית", "हिन्दी पाठ", "emoji \U0001f642\U0001f44d\U0001f3fd \U0001f1fa\U0001f1f8",
    "e\u0301 combining", "tab\tsep\tvals", "   \n   x", "x    \n", "x \n y", "..., !!! ??? ;;; :::",
    "fn main() {\n    println!(\"hi\");\n}\n", "if (a && b || !c) { return -1; }", "<html><body>ok</body></html>",
    "$ ls -la | grep \"x\" > out.txt", "path/to/file.py:42:7", "C:\\Windows\\System32", "a\u00a0b\u2003c",
    "\u3000full width space", "ＡＢＣ１２３", "Ⅻ ② ¾", "x²+y³", "\U0001f642", " ", "", "<|im_start|>user\nhi<|im_end|>\n",
    "<think>\nreasoning\n</think>\n\nanswer", "<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n"
    "</function>\n</tool_call>",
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
    line = r.stdout.strip().splitlines()[-1].strip("[] ") if r.stdout.strip() else ""
    return [int(x) for x in line.split(",") if x.strip()]


def main():
    out, files = sys.argv[1], sys.argv[2:]
    rng = random.Random(3)
    texts = [c for c in CASES if c]
    for path in files:
        with open(path, errors="replace") as f:
            data = f.read()
        for _ in range(12):
            a = rng.randrange(0, max(1, len(data) - 1))
            texts.append(data[a : a + rng.randint(50, 3000)])
    with open(out, "w") as f:
        for t in texts:
            f.write(json.dumps({"text": t, "ids": tokenize(t)}, ensure_ascii=True) + "\n")
    print(f"{len(texts)} cases", file=sys.stderr)


if __name__ == "__main__":
    main()
