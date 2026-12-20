# Fine-tunes Mistral 5 Nano's MTP block (its drafter) toward the model's own picks: at position t the block reads the
# model's final hidden at t and the token at t + 1, and its draft should be the token the model picks after t + 1 (what
# a verification keeps). Data from core/build/m5taps (PREFIX.ids: int32 token, pick per position, -1 -1 between
# sequences; PREFIX.h16: [n][3072] fp16 hiddens). The routed experts stay frozen (MXFP4 as shipped, widened once);
# the input linear, the attention, the norms, the latent projections and the shared expert train. Writes the tuned
# tensors under the checkpoint's names (safetensors: BF16 weights, F32 FP8 scales) for the engine's MTP override.
# usage: python m5mtp.py CHECKPOINT_DIR DATA_PREFIX OUT.safetensors [--steps N] [--window W] [--lr LR] [--eval-only]
import argparse, json, struct, sys, time
import numpy as np
import torch
import torch.nn.functional as F

E, NE, K, LAT, FE, NQ, HD = 3072, 512, 10, 768, 4096, 16, 256
dev = 'cuda'


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.idx = json.load(open(d + '/consolidated.safetensors.index.json'))['weight_map']
        self.hdr = {}

    def raw(self, name):
        f = self.d + '/' + self.idx[name]
        if f not in self.hdr:
            with open(f, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                self.hdr[f] = (8 + n, json.loads(fh.read(n)))
        off, h = self.hdr[f]
        v = h[name]
        a, b = v['data_offsets']
        return np.memmap(f, dtype=np.uint8, mode='r', offset=off + a, shape=(b - a,)), v

    def t(self, name, dtype=torch.float32):
        r, v = self.raw(name)
        if v['dtype'] == 'BF16':
            x = torch.from_numpy(np.array(r).view(np.int16)).view(torch.bfloat16)
        elif v['dtype'] == 'F32':
            x = torch.from_numpy(np.array(r).view(np.float32))
        else:
            x = torch.from_numpy(np.array(r))
        return x.reshape(v['shape']).to(dev).to(dtype) if x.dtype != torch.uint8 else x.reshape(v['shape']).to(dev)

    def w(self, name):  # a matrix as shipped (BF16; a qscale beside it only says how the engine serves it in FP8)
        return self.t(name + '.weight')

    def mx(self, name, rows, cols):  # MXFP4 codes and E8M0 scales to bf16
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)
        c = self.t(name + '.weight').to(torch.int32)
        s = self.t(name + '.weight_scale').to(torch.int32)
        v = torch.empty(rows, cols, device=dev)
        v[:, 0::2], v[:, 1::2] = lut[c & 15], lut[c >> 4]
        sc = torch.where(s == 0, torch.tensor(2.0 ** -127, device=dev), torch.pow(2.0, (s - 127).float()))
        return (v.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols).to(torch.bfloat16)


def fp8(w):  # as served: BF16, then FP8 E4M3 with a power-of-two scale per 32 (the smallest at or above amax / 448)
    r, c = w.shape
    b = w.to(torch.bfloat16).float().reshape(r, c // 32, 32)
    sc = torch.pow(2.0, torch.ceil(torch.log2(b.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448)))
    q = ((b / sc).to(torch.float8_e4m3fn).float() * sc).reshape(r, c)
    return w + (q - w).detach()  # the served values forward, the gradient straight through


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt((x.float() ** 2).mean(-1, keepdim=True) + eps) * w


def sqrelu(x):
    x = 16 * torch.tanh(x / 16)
    return torch.where(x > 0, x * x, torch.zeros_like(x))


class MTP(torch.nn.Module):
    P = 'mtp_layers.0.'
    TRAIN = {  # parameter: checkpoint name
        'lin': 'mtp_linear', 'wq': P + 'attention.wq', 'wk': P + 'attention.wk', 'wv': P + 'attention.wv',
        'wo': P + 'attention.wo', 'down': P + 'routed_expert_down_proj', 'up': P + 'routed_expert_up_proj',
        'sh1': P + 'shared_experts.w1', 'sh2': P + 'shared_experts.w2',
    }
    NORMS = {'norm_e': 'mtp_norm_e', 'norm_h': 'mtp_norm_h', 'norm': 'mtp_norm', 'attn_norm': P + 'attention_norm',
             'ffn_norm': P + 'ffn_norm', 'sc_norm': P + 'shortcut_moe_pre_norm', 'lat_norm': P + 'routed_expert_norm'}

    def __init__(self, c):
        super().__init__()
        for k, n in self.TRAIN.items():
            setattr(self, k, torch.nn.Parameter(c.w(n)))
        for k, n in self.NORMS.items():
            setattr(self, k, torch.nn.Parameter(c.t(n + '.weight')))
        self.gate = c.w(self.P + 'gate')
        self.bias = c.t(self.P + 'router_biases')
        self.emb = c.t('tok_embeddings.weight', torch.bfloat16)
        self.head = c.w('output').to(torch.bfloat16)
        print('widening the 512 routed experts', file=sys.stderr)
        self.w1 = torch.stack([c.mx(f'{self.P}experts.{e}.w1', FE, LAT) for e in range(NE)])
        self.w2 = torch.stack([c.mx(f'{self.P}experts.{e}.w2', LAT, FE) for e in range(NE)])

    def forward(self, h, nxt):  # h [W][E] the model's hiddens, nxt [W] the next tokens; one window, causal
        lin, wq, wk, wv, wo, sh1, sh2 = (fp8(getattr(self, k)) for k in ('lin', 'wq', 'wk', 'wv', 'wo', 'sh1', 'sh2'))
        e = rms(self.emb[nxt].float(), self.norm_e)
        u = torch.cat([e, rms(h.float(), self.norm_h)], -1) @ lin.T
        x = rms(u, self.attn_norm)
        q = (x @ wq.T).view(-1, NQ, HD).transpose(0, 1)
        k, v = x @ wk.T, x @ wv.T
        a = F.scaled_dot_product_attention(q, k[None].expand(NQ, -1, -1), v[None].expand(NQ, -1, -1),
                                           is_causal=True, scale=1 / 16)
        um = u + a.transpose(0, 1).reshape(-1, NQ * HD) @ wo.T
        rx = rms(u, self.sc_norm)
        lg = rx @ self.gate.T
        top = torch.topk(torch.sigmoid(lg) + self.bias, K, -1).indices
        ls = F.logsigmoid(torch.gather(lg, 1, top))
        wts = 3.16 * torch.softmax(ls, -1)
        lat = rx @ self.down.T
        acc = torch.zeros_like(lat)
        for ex in torch.unique(top).tolist():
            rows, slot = (top == ex).nonzero(as_tuple=True)
            hh = sqrelu(lat[rows].to(torch.bfloat16) @ self.w1[ex].T)
            acc.index_add_(0, rows, wts[rows, slot, None] * (hh @ self.w2[ex].T).float())
        out = rms(acc, self.lat_norm) @ self.up.T + sqrelu(rms(um, self.ffn_norm) @ sh1.T) @ sh2.T
        return rms(um + out, self.norm).to(torch.bfloat16) @ self.head.T

    FP8 = {'lin', 'wq', 'wk', 'wv', 'wo', 'sh1', 'sh2'}  # served as FP8 (fp8 above)

    def export(self):
        out = {}
        for k, n in self.TRAIN.items():
            w = getattr(self, k).detach()
            out[n + '.weight'] = w
            if k in self.FP8:  # the smallest power of two at or above each block's largest magnitude over 448
                amax = w.abs().reshape(w.shape[0], -1, 32).amax(-1).float().clamp_min(1e-30)
                out[n + '.qscale_weight'] = torch.pow(2.0, torch.ceil(torch.log2(amax / 448)))
        for k, n in self.NORMS.items():
            out[n + '.weight'] = getattr(self, k).detach()
        return out


def windows(prefix, window):
    pairs = np.fromfile(prefix + '.ids', dtype=np.int32).reshape(-1, 2)
    hid = np.memmap(prefix + '.h16', dtype=np.float16, mode='r').reshape(-1, E)
    rows = np.cumsum(pairs[:, 0] >= 0) - 1  # hidden row of each pair (separators have none)
    out, start = [], 0
    for i in np.nonzero(pairs[:, 0] < 0)[0].tolist() + [len(pairs)]:
        seq = list(range(start, i))
        for a in range(0, len(seq) - 2, window):
            s = seq[a:a + window + 1]
            if len(s) > 2:
                out.append((rows[s[0]], len(s), s[0]))
        start = i + 1
    return pairs, hid, out


def batch(pairs, hid, w):
    r0, n, p0 = w  # positions p0 .. p0 + n - 1: inputs h[t], token[t + 1]; target pick[t + 1]
    h = torch.from_numpy(np.array(hid[r0:r0 + n - 1])).to(dev)
    nxt = torch.from_numpy(pairs[p0 + 1:p0 + n, 0].astype(np.int64)).to(dev)
    tgt = torch.from_numpy(pairs[p0 + 1:p0 + n, 1].astype(np.int64)).to(dev)
    return h, nxt, tgt


@torch.no_grad()
def agreement(m, pairs, hid, ws):
    hit = tot = 0
    for w in ws:
        h, nxt, tgt = batch(pairs, hid, w)
        hit += (m(h, nxt).argmax(-1) == tgt).sum().item()
        tot += len(tgt)
    return hit / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--eval-only', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(0)
    m = MTP(Ckpt(a.ckpt))
    pairs, hid, ws = windows(a.data, a.window)
    rng = np.random.default_rng(0)
    rng.shuffle(ws)
    held = ws[:max(4, len(ws) // 20)]
    train = ws[len(held):]
    print(f'{len(train)} training windows, {len(held)} held out', file=sys.stderr)
    print(f'held-out agreement before: {agreement(m, pairs, hid, held):.4f}', file=sys.stderr)
    if a.eval_only:
        return
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    t0 = time.time()
    for step in range(a.steps):
        h, nxt, tgt = batch(pairs, hid, train[step % len(train)])
        loss = F.cross_entropy(m(h, nxt).float(), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f'step {step} loss {loss.item():.4f} ({time.time() - t0:.0f} s)', file=sys.stderr)
        if step and step % 1000 == 0:
            print(f'held-out agreement at {step}: {agreement(m, pairs, hid, held):.4f}', file=sys.stderr)
    print(f'held-out agreement after: {agreement(m, pairs, hid, held):.4f}', file=sys.stderr)
    save(m.export(), a.out)


def save(tensors, path):  # safetensors, BF16 (no package: the format is a JSON header and raw bytes)
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        f32 = name.endswith('.qscale_weight')
        b = (t.float().contiguous().cpu().numpy() if f32 else t.to(torch.bfloat16).contiguous().cpu().view(torch.int16).numpy()).tobytes()
        header[name] = {'dtype': 'F32' if f32 else 'BF16', 'shape': list(t.shape), 'data_offsets': [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b' ' * ((8 - len(h) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
    print(f'{len(tensors)} tensors written to {path}', file=sys.stderr)


if __name__ == '__main__':
    main()
