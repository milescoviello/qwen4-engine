"""The PyTorch drafter against the engine's: every draft q4taps recorded (DATA_DIR/drafts.i32) is drafted again here
from the same context and anchor, and the drafts must agree.

    python3 train/check.py PACK DATA_DIR EMBED.bf16 HEAD.bf16 VOCAB

The engine computes in int8 activations and fp16 tensor cores, this in fp32, so a near-tie can flip a pick: every
first draft and at least 97% of all the drafts up to the first difference must match.
"""

import os
import sys

import numpy as np
import torch

from dflash2 import B, N, DFlash2, Pack
from finetune import Data, bf16_file

ND = B - 1


def main():
    if len(sys.argv) != 6:
        sys.exit("usage: check.py PACK DATA_DIR EMBED.bf16 HEAD.bf16 VOCAB")
    pack_path, data_dir, embed_path, head_path, vocab_path = sys.argv[1:]
    dev = torch.device("cuda")
    vocab = torch.from_numpy(np.fromfile(vocab_path, dtype=np.int32).astype(np.int64))
    model = DFlash2(Pack(pack_path), bf16_file(embed_path, N), bf16_file(head_path, N), vocab).to(dev)
    if os.environ.get("Q4_PERTURB"):  # the negative control
        with torch.no_grad():
            model.w("norm.weight").mul_(-1.0)
    data = Data([data_dir])
    rec = np.fromfile(f"{data_dir}/drafts.i32", dtype=np.int32).reshape(-1, 2 + ND)
    first = same = total = 0
    with torch.no_grad():
        for i in np.unique(rec[:, 0]):
            tok, taps, _ = data.seq(int(i), dev)
            kv = model.context(taps)
            r = rec[rec[:, 0] == i]
            s = torch.from_numpy(r[:, 1].astype(np.int64)).to(dev)
            want = torch.from_numpy(r[:, 2:].astype(np.int64)).to(dev)
            got = model.walk(model.blocks(kv, tok[s], s)[:, 1:], tok[s])
            run = (got == want).int().cumprod(1)
            first += int(run[:, 0].sum())
            same += int(run.sum())
            # drafts compared: up to and including the first difference
            total += int(torch.minimum(run.sum(1) + 1, torch.full_like(run[:, 0], ND)).sum())
    n = len(rec)
    print(f"{n} drafts: first draft equal {first} / {n}, drafts equal up to the first difference {same} / {total}")
    ok = first == n and same >= 0.97 * total
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
