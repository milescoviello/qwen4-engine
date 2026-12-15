"""The DFlash2 drafter in PyTorch, for fine-tuning: DF2P pack I/O and the forward pass of the engine's drafter
(core/src/df2.cu, checked against q4draft's double-precision reference), batched over many blocks of one sequence.

Trainable: fc, the norms, every layer's matrices and conv base kernels, the selector. Frozen (borrowed from the
target): the token embedding rows and the output head rows of the draft vocabulary.
"""

import re
import struct

import numpy as np
import torch
import torch.nn.functional as F

N, L, NH, NKV, HD, FF, WIN, B = 2048, 5, 16, 2, 128, 6144, 2048, 8
NG, RANK, TOPK, THETA, EPS = N // 16, 256, 16, 1e7, 1e-6


IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
MIDS = (IQ4NL[1:] + IQ4NL[:-1]) / 2  # a value's nearest code: how many midpoints lie below it


def iq4nl_decode(raw, rows, cols):
    """GGUF IQ4_NL blocks of 18 bytes (fp16 scale, 16 bytes: element j in the low nibble of byte j, j + 16 in the
    high one) as floats"""
    b = raw.reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:]
    v = np.concatenate([IQ4NL[q & 15], IQ4NL[q >> 4]], axis=1)
    return (d * v).reshape(rows, cols)


def iq4nl_encode(x, chunk=1 << 16):
    """floats [rows, cols] as IQ4_NL blocks: per 32, the scale of the 15 tried (around amax / 127) with the least
    x^2-weighted squared error, each value at its nearest code"""
    g = x.astype(np.float32).reshape(-1, 32)
    out = np.empty((len(g), 18), dtype=np.uint8)
    for a in range(0, len(g), chunk):
        xb = g[a : a + chunk]
        w = xb * xb
        imax = np.argmax(np.abs(xb), axis=1)
        mx = xb[np.arange(len(xb)), imax]
        best_d = np.zeros(len(xb), dtype=np.float32)
        best_q = np.zeros(xb.shape, dtype=np.int64)
        best_s = np.full(len(xb), -1.0, dtype=np.float64)
        for t in range(-7, 8):
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = np.where(mx != 0, (t + IQ4NL[0]) / mx, 0.0)
            q = np.searchsorted(MIDS, xb * inv[:, None])
            v = IQ4NL[q]
            sqx, sq2 = (w * xb * v).sum(1), (w * v * v).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                score = np.where(sq2 > 0, sqx * sqx / sq2, 0.0)
                d = np.where(sq2 > 0, sqx / sq2, 0.0)
            take = score > best_s
            best_s = np.where(take, score, best_s)
            best_d = np.where(take, d, best_d).astype(np.float32)
            best_q = np.where(take[:, None], q, best_q)
        out[a : a + chunk, :2] = best_d.astype(np.float16).view(np.uint8).reshape(-1, 2)
        out[a : a + chunk, 2:] = (best_q[:, :16] | (best_q[:, 16:] << 4)).astype(np.uint8)
    return out.tobytes()


class Pack:
    """A DF2P v1 pack: "DF2P", version, index length, a text index ("cfg KEY VALUE", "t NAME DTYPE ROWS COLS OFFSET
    BYTES"), then the tensors (q8_0 in GGUF blocks of 34 bytes, iq4_nl in blocks of 18, f32 or bf16)."""

    def __init__(self, path):
        with open(path, "rb") as f:
            magic, version, n = struct.unpack("<4sII", f.read(12))
            if magic != b"DF2P" or version != 1:
                raise ValueError(f"{path}: not a DF2P v1 pack")
            self.index = f.read(n).decode()
        self.path, self.start = path, 12 + n
        self.tensors = {}
        for line in self.index.splitlines():
            p = line.split()
            if p and p[0] == "t":
                self.tensors[p[1]] = (p[2], int(p[3]), int(p[4]), int(p[5]), int(p[6]))
        self.data = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name):
        dtype, rows, cols, off, nbytes = self.tensors[name]
        raw = self.data[self.start + off : self.start + off + nbytes]
        if dtype == "f32":
            return torch.from_numpy(raw.view(np.float32).reshape(rows, cols).copy()).squeeze(-1)
        if dtype == "bf16":
            return torch.from_numpy(raw.view(np.uint16).reshape(rows, cols).copy().view(np.int16)).view(torch.bfloat16)
        if dtype == "iq4_nl":
            return torch.from_numpy(iq4nl_decode(np.asarray(raw), rows, cols))
        blocks = raw.reshape(-1, 34)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
        return torch.from_numpy((d * q).reshape(rows, cols))

    def to_iq4nl(self, path, only=None):
        """A copy of this pack with its q8_0 matrices (those whose name matches the regex `only`, if given) as iq4_nl
        (the drafter's weights in 4.5 bits instead of 8.5; its drafts are checked by the target, so the output does
        not change)"""
        out, meta = bytearray(), {}
        for name, (dtype, rows, cols, off, nbytes) in self.tensors.items():
            raw = np.asarray(self.data[self.start + off : self.start + off + nbytes])
            if dtype == "q8_0" and (only is None or re.search(only, name)):
                b = raw.reshape(-1, 34)
                x = b[:, :2].copy().view(np.float16).astype(np.float32) * b[:, 2:].copy().view(np.int8)
                blob, dtype = iq4nl_encode(x.reshape(rows, cols)), "iq4_nl"
            else:
                blob = raw.tobytes()
            meta[name] = (dtype, len(out), len(blob))
            out += blob
        index = []
        for line in self.index.splitlines(keepends=True):
            p = line.split()
            if p and p[0] == "t":
                p[2], p[5], p[6] = meta[p[1]][0], str(meta[p[1]][1]), str(meta[p[1]][2])
                line = " ".join(p) + line[len(line.rstrip("\n")) :]
            index.append(line)
        idx = "".join(index).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"DF2P", 1, len(idx)))
            f.write(idx)
            f.write(out)

    def write(self, path, values):
        """A copy of this pack with the tensors in `values` (name -> float tensor) replaced, q8_0 ones requantized
        (per 32: scale amax / 127 as fp16, values rounded to nearest)."""
        out = bytearray()
        offsets = {}
        for name, (dtype, rows, cols, off, nbytes) in self.tensors.items():
            if name in values:
                x = values[name].detach().float().cpu().reshape(rows, cols).numpy()
                if dtype == "f32":
                    blob = x.astype(np.float32).tobytes()
                elif dtype == "bf16":
                    blob = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().tobytes()
                else:
                    g = x.reshape(-1, 32)
                    d = (np.abs(g).max(axis=1) / 127.0).astype(np.float16)
                    df = d.astype(np.float32)
                    q = np.where(df[:, None] > 0, np.rint(g / np.where(df > 0, df, 1)[:, None]), 0)
                    q = np.clip(q, -127, 127).astype(np.int8)
                    blob = np.concatenate([d.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], axis=1).tobytes()
            else:
                blob = bytes(self.data[self.start + off : self.start + off + nbytes])
            if len(blob) != nbytes:
                raise ValueError(f"{name}: {len(blob)} bytes, the pack has {nbytes}")
            offsets[name] = len(out)
            out += blob
        index = []
        for line in self.index.splitlines(keepends=True):
            p = line.split()
            if p and p[0] == "t":
                p[5] = str(offsets[p[1]])
                line = " ".join(p) + line[len(line.rstrip("\n")) :]
            index.append(line)
        idx = "".join(index).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"DF2P", 1, len(idx)))
            f.write(idx)
            f.write(out)


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def norm_rope(x, w, pos):
    """RMS norm over each head of 128, then NeoX rope over all 128 dims at pos ([..., heads, 128], pos [...])."""
    x = rms(x, w)
    inv = THETA ** (-torch.arange(0, HD // 2, device=x.device, dtype=torch.float64) * 2 / HD)
    ang = pos.double()[..., None] * inv  # [..., heads, 64], in double like the engine
    c, s = torch.cos(ang).float(), torch.sin(ang).float()
    a, b = x[..., : HD // 2], x[..., HD // 2 :]
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def conv(x, dyn, base):
    """The grouped dynamic 2-tap convolution over each block's rows ([nb, B, N]): row b gets
    sum over o in {0, 1} with b - o >= 0 of (base[o] + dyn[b][o][c / 16]) x[b - o]."""
    d = dyn.view(*dyn.shape[:-1], 2, NG).repeat_interleave(16, -1)  # [nb, B, 2, N]
    out = (base[0] + d[..., 0, :]) * x
    shifted = F.pad(x[:, :-1], (0, 0, 1, 0))
    return out + (base[1] + d[..., 1, :]) * shifted


class DFlash2(torch.nn.Module):
    def __init__(self, pack, embed, head, vocab):
        """embed: [V, N] target token embedding (frozen); head: [len(vocab), N] the target head's draft-vocabulary rows
        (frozen); vocab: [len(vocab)] their token ids."""
        super().__init__()
        self.names = [n for n in pack.tensors]
        self.p = torch.nn.ParameterDict({n.replace(".", "__"): torch.nn.Parameter(pack.get(n).float()) for n in self.names})
        self.register_buffer("embed", embed, persistent=False)
        self.register_buffer("head", head.float(), persistent=False)
        self.register_buffer("vocab", vocab, persistent=False)
        index = torch.full((embed.shape[0],), -1, dtype=torch.long)
        index[vocab] = torch.arange(len(vocab))
        self.register_buffer("draft_index", index, persistent=False)
        self.mask = int([ln.split()[2] for ln in pack.index.splitlines() if ln.startswith("cfg mask_token")][0])

    def w(self, name):
        return self.p[name.replace(".", "__")]

    def values(self):
        return {n: self.w(n) for n in self.names}

    def context(self, taps):
        """Per layer the context K and V of every position ([T, taps * N] -> [T, NKV, HD] each)."""
        T = taps.shape[0]
        cx = rms(taps @ self.w("fc.weight").t(), self.w("hidden_norm.weight"))
        pos = torch.arange(T, device=taps.device)
        kv = []
        for l in range(L):
            p = f"layers.{l}."
            k = (cx @ self.w(p + "self_attn.k_proj.weight").t()).view(T, NKV, HD)
            v = (cx @ self.w(p + "self_attn.v_proj.weight").t()).view(T, NKV, HD)
            kv.append((norm_rope(k, self.w(p + "self_attn.k_norm.weight"), pos[:, None].expand(T, NKV)), v))
        return kv

    def blocks(self, kv, anchors, s):
        """The final-norm rows of nb blocks: block i is anchors[i] at position s[i] then B - 1 masks, attending to the
        context positions in (s + b - WIN, s) and to its own B rows."""
        nb, dev = len(s), s.device
        tok = torch.full((nb, B), self.mask, dtype=torch.long, device=dev)
        tok[:, 0] = anchors
        h = self.embed[tok].float()
        rows = s[:, None] + torch.arange(B, device=dev)  # positions [nb, B]
        T = kv[0][0].shape[0]
        cpos = torch.arange(T, device=dev)
        # context visibility [nb, B, T]: s + b - WIN < p < s
        cvis = (cpos[None, None] < s[:, None, None]) & (cpos[None, None] > rows[..., None] - WIN)
        xn = rms(h, self.w("layers.0.input_layernorm.weight"))
        for l in range(L):
            p = f"layers.{l}."
            abase, mbase = self.w(p + "attention_conv.base_kernel"), self.w(p + "mlp_conv.base_kernel")
            dyn = xn @ self.w(p + "attention_conv.kernel_projection.weight").t()
            xc = conv(xn, dyn[..., : 2 * NG], abase[:2])
            q = (xc @ self.w(p + "self_attn.q_proj.weight").t()).view(nb, B, NH, HD)
            k = (xc @ self.w(p + "self_attn.k_proj.weight").t()).view(nb, B, NKV, HD)
            v = (xc @ self.w(p + "self_attn.v_proj.weight").t()).view(nb, B, NKV, HD)
            q = norm_rope(q, self.w(p + "self_attn.q_norm.weight"), rows[..., None].expand(nb, B, NH))
            k = norm_rope(k, self.w(p + "self_attn.k_norm.weight"), rows[..., None].expand(nb, B, NKV))
            kc, vc = kv[l]
            qg = q.view(nb, B, NKV, NH // NKV, HD)
            sc_c = torch.einsum("nbghd,tgd->nbght", qg, kc) / HD**0.5
            sc_b = torch.einsum("nbghd,njgd->nbghj", qg, k) / HD**0.5
            sc_c = sc_c.masked_fill(~cvis[:, :, None, None, :], float("-inf"))
            pr = torch.softmax(torch.cat([sc_c, sc_b], -1), -1)
            att = torch.einsum("nbght,tgd->nbghd", pr[..., :T], vc) + torch.einsum("nbghj,njgd->nbghd", pr[..., T:], v)
            o = att.reshape(nb, B, NH * HD) @ self.w(p + "self_attn.o_proj.weight").t()
            h = h + conv(o, dyn[..., 2 * NG :], abase[2:])
            xn = rms(h, self.w(p + "post_attention_layernorm.weight"))
            dyn = xn @ self.w(p + "mlp_conv.kernel_projection.weight").t()
            xc = conv(xn, dyn[..., : 2 * NG], mbase[:2])
            g = F.silu(xc @ self.w(p + "mlp.gate_proj.weight").t()) * (xc @ self.w(p + "mlp.up_proj.weight").t())
            h = h + conv(g @ self.w(p + "mlp.down_proj.weight").t(), dyn[..., 2 * NG :], mbase[2:])
            nxt = f"layers.{l + 1}.input_layernorm.weight" if l + 1 < L else "norm.weight"
            xn = rms(h, self.w(nxt))
        return xn

    def losses(self, fn, prev, target):
        """Block and selector cross-entropy of the draft rows fn [nb, B - 1, N] against target token ids (with prev,
        the token before each, for the selector), and top-1 / selector accuracies."""
        logits = fn.float() @ self.head.t()  # [nb, ND, V']
        tgt = self.draft_index[target]
        ok = tgt >= 0
        ce = F.cross_entropy(logits[ok], tgt[ok])
        top = logits.topk(TOPK, -1).indices  # [nb, ND, 16]
        cand = self.vocab[top]
        hs = fn @ self.w("candidate_selector.hidden_projection.weight").t()  # [nb, ND, RANK]
        pred = self.w("candidate_selector.predecessor_codebook")[prev].float()
        succ = self.w("candidate_selector.successor_codebook")[cand].float()
        score = logits.gather(-1, top) + torch.einsum("ndkr,ndr->ndk", succ, pred * hs)
        hit = cand == target[..., None]
        has = hit.any(-1)
        sel = F.cross_entropy(score[has], hit[has].float().argmax(-1)) if has.any() else score.sum() * 0
        acc1 = (self.vocab[logits.argmax(-1)] == target).float().mean()
        accs = (cand.gather(-1, score.argmax(-1, keepdim=True)).squeeze(-1) == target).float().mean()
        return ce, sel, acc1, accs

    def walk(self, fn, anchors):
        """The engine's draft: the selector's greedy walk over the draft rows from each block's anchor ([nb, ND]),
        and the first step's candidates and their scores ([nb, TOPK] each)."""
        logits = fn.float() @ self.head.t()
        top = logits.topk(TOPK, -1)
        hs = fn.float() @ self.w("candidate_selector.hidden_projection.weight").float().t()
        prev, out, first = anchors, [], None
        for i in range(fn.shape[1]):
            cand = self.vocab[top.indices[:, i]]
            pred = self.w("candidate_selector.predecessor_codebook")[prev].float()
            succ = self.w("candidate_selector.successor_codebook")[cand].float()
            score = top.values[:, i] + torch.einsum("nkr,nr->nk", succ, pred * hs[:, i])
            if i == 0:
                first = (cand, score)
            prev = cand.gather(-1, score.argmax(-1, keepdim=True)).squeeze(-1)
            out.append(prev)
        return torch.stack(out, 1), first
