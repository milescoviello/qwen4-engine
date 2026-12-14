"""Fine-tunes the DFlash2 drafter on the target's own continuations (q4taps output) and writes a new pack.

    python3 train/finetune.py PACK DATA_DIR[,DATA_DIR...] EMBED.bf16 HEAD.bf16 VOCAB OUT.pack [STEPS]

Each DATA_DIR holds tokens.i32, taps.bf16 and seqs.txt from core/build/q4taps; EMBED and HEAD are the target's token
embedding and draft-vocabulary head rows from core/build/q4rows; VOCAB the draft vocabulary (int32 ids). A step takes
one sequence's context and up to NB anchors in its generated part (each a block: the anchor, then the next B - 1
target tokens to predict); the last tenth of each directory's sequences is held out and reported.
"""

import math
import os
import random
import sys
import time

import numpy as np
import torch

from dflash2 import B, N, DFlash2, Pack

NB, LR, WARMUP, SEL_WEIGHT = 48, 2e-5, 50, 0.5


def bf16_file(path, cols):
    raw = np.memmap(path, dtype=np.uint16, mode="r")
    return torch.from_numpy(np.array(raw).view(np.int16).reshape(-1, cols)).view(torch.bfloat16)


class Data:
    """The sequences of one or more q4taps directories; seqs[i] = (directory, first position, prompt length, length)
    and held the indices of each directory's last tenth."""

    def __init__(self, dirs):
        self.tokens, self.taps, self.seqs, self.held = [], [], [], []
        for k, d in enumerate(dirs):
            self.tokens.append(np.memmap(os.path.join(d, "tokens.i32"), dtype=np.int32, mode="r"))
            self.taps.append(np.memmap(os.path.join(d, "taps.bf16"), dtype=np.uint16, mode="r"))
            with open(os.path.join(d, "seqs.txt")) as f:
                seqs = [(k, *map(int, line.split())) for line in f if line.strip()]
            first = len(self.seqs) + len(seqs) - max(1, len(seqs) // 10)
            self.held += range(first, len(self.seqs) + len(seqs))
            self.seqs += seqs
        self.ntap = self.taps[0].size // self.tokens[0].size // N

    def seq(self, i, dev):
        k, at, plen, n = self.seqs[i]
        tok = torch.from_numpy(np.array(self.tokens[k][at : at + n], dtype=np.int64)).to(dev)
        raw = np.array(self.taps[k][at * self.ntap * N : (at + n) * self.ntap * N]).view(np.int16)
        taps = torch.from_numpy(raw).view(torch.bfloat16).to(dev).view(n, self.ntap * N).float()
        return tok, taps, plen


def run(model, tok, taps, anchors):
    """The block and selector losses and accuracies for the given anchor positions of one sequence."""
    kv = model.context(taps)
    s = torch.tensor(anchors, device=tok.device)
    fn = model.blocks(kv, tok[s], s)[:, 1:]
    idx = s[:, None] + torch.arange(1, B, device=tok.device)
    return model.losses(fn, tok[idx - 1], tok[idx])


def anchors_of(n, plen):
    """The anchors whose B - 1 targets are all target tokens: positions plen .. n - B."""
    return list(range(plen, n - B + 1))


def evaluate(model, data, seqs, dev):
    """Held-out losses and accuracies, and the mean run of drafts the engine's walk would get accepted (0 to B - 1)."""
    tot = np.zeros(5)
    cnt = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in seqs:
            tok, taps, plen = data.seq(i, dev)
            kv = model.context(taps)
            a = anchors_of(len(tok), plen)
            for j in range(0, len(a), NB):
                s = torch.tensor(a[j : j + NB], device=dev)
                fn = model.blocks(kv, tok[s], s)[:, 1:]
                idx = s[:, None] + torch.arange(1, B, device=dev)
                r = [x.item() for x in model.losses(fn, tok[idx - 1], tok[idx])]
                ok = (model.walk(fn, tok[s])[0] == tok[idx]).int().cumprod(1).sum(1).float().mean().item()
                tot += np.array(r + [ok]) * len(s)
                cnt += len(s)
    return tot / max(cnt, 1)


def main():
    if len(sys.argv) < 7:
        sys.exit("usage: finetune.py PACK DATA_DIR EMBED.bf16 HEAD.bf16 VOCAB OUT.pack [STEPS]")
    pack_path, data_dir, embed_path, head_path, vocab_path, out = sys.argv[1:7]
    steps = int(sys.argv[7]) if len(sys.argv) > 7 else 2000
    dev = torch.device("cuda")
    torch.manual_seed(0)
    random.seed(0)
    pack = Pack(pack_path)
    vocab = torch.from_numpy(np.fromfile(vocab_path, dtype=np.int32).astype(np.int64))
    model = DFlash2(pack, bf16_file(embed_path, N), bf16_file(head_path, N), vocab).to(dev)
    data = Data(data_dir.split(","))
    held = set(data.held)
    train = [i for i in range(len(data.seqs)) if i not in held and anchors_of(data.seqs[i][3], data.seqs[i][2])]
    opt = torch.optim.AdamW(model.p.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(k, steps) / max(steps, 1))))
    base = evaluate(model, data, sorted(held), dev)
    print(f"held out before: ce {base[0]:.4f} sel {base[1]:.4f} top-1 {base[2]:.4f} selector {base[3]:.4f} "
          f"accepted run {base[4]:.3f}", flush=True)
    t0, run_avg = time.time(), np.zeros(4)
    for step in range(steps):
        i = random.choice(train)
        tok, taps, plen = data.seq(i, dev)
        a = anchors_of(len(tok), plen)
        pick = sorted(random.sample(a, min(NB, len(a))))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce, sel, acc1, accs = run(model, tok, taps, pick)
            loss = ce + SEL_WEIGHT * sel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.p.parameters(), 1.0)
        opt.step()
        sched.step()
        run_avg = 0.98 * run_avg + 0.02 * np.array([ce.item(), sel.item(), acc1.item(), accs.item()])
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}: ce {run_avg[0]:.4f} sel {run_avg[1]:.4f} top-1 {run_avg[2]:.4f} "
                  f"selector {run_avg[3]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if (step + 1) % 500 == 0 or step + 1 == steps:
            ev = evaluate(model, data, sorted(held), dev)
            print(f"held out at {step + 1}: ce {ev[0]:.4f} sel {ev[1]:.4f} top-1 {ev[2]:.4f} selector {ev[3]:.4f} "
                  f"accepted run {ev[4]:.3f}", flush=True)
    pack.write(out, model.values())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
