"""q4taps with a shared start equals q4taps on each prompt alone: three prompts made from one (a common start, then
different tails), run together and alone with a TAIL, must give the same tokens and bit-identical taps.

    python3 train/taps_check.py Q4TAPS MODEL.gguf PACK VOCAB PROMPT.ids OUT_DIR

With Q4_PERTURB set each run together is held to another prompt's run alone, which must fail.
"""

import os
import subprocess
import sys

import numpy as np

ROW = 5 * 2048


def run(q4taps, model, pack, vocab, prompts, out):
    os.makedirs(out, exist_ok=True)
    with open(out + "/prompts.ids", "w") as f:
        f.write("".join(",".join(map(str, p)) + "\n" for p in prompts))
    subprocess.run([q4taps, model, pack, vocab, out + "/prompts.ids", out, "32", "96"], check=True,
                   capture_output=True)
    seqs = [tuple(map(int, line.split())) for line in open(out + "/seqs.txt")]
    tok = np.fromfile(out + "/tokens.i32", dtype=np.int32)
    taps = np.fromfile(out + "/taps.bf16", dtype=np.uint16)
    return [(tok[a:a + n], taps[a * ROW:(a + n) * ROW]) for a, _, n in seqs]


def main():
    q4taps, model, pack, vocab, prompt, out = sys.argv[1:7]
    ids = [int(x) for x in open(prompt).read().strip().split(",")]
    if len(ids) < 420:
        sys.exit("taps_check: the prompt needs 420 tokens")
    prompts = [ids[:300] + ids[300 + 40 * k:340 + 40 * k] for k in range(3)]
    together = run(q4taps, model, pack, vocab, prompts, out + "/together")
    alone = [run(q4taps, model, pack, vocab, [p], f"{out}/alone{k}")[0] for k, p in enumerate(prompts)]
    shift = 1 if os.environ.get("Q4_PERTURB") else 0
    bad = 0
    for k, (tok, taps) in enumerate(together):
        atok, ataps = alone[(k + shift) % 3]
        n = min(len(tok), len(atok))  # a run's last round may go a token or two past 32
        same = np.array_equal(tok[:n], atok[:n]) and np.array_equal(taps[:n * ROW], ataps[:n * ROW])
        bad += not same
        print(f"prompt {k}: {n} positions {'equal' if same else 'DIFFER'}")
    print("FAIL" if bad else "PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
