import argparse, json, os, struct, sys, time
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

    def w(self, name):  # the qscale beside it only says how the engine serves it in FP8
        return self.t(name + '.weight')

    def mx(self, name, rows, cols):
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)
        c = self.t(name + '.weight').to(torch.int32)
        s = self.t(name + '.weight_scale').to(torch.int32)
        v = torch.empty(rows, cols, device=dev)
        v[:, 0::2], v[:, 1::2] = lut[c & 15], lut[c >> 4]
        sc = torch.where(s == 0, torch.tensor(2.0 ** -127, device=dev), torch.pow(2.0, (s - 127).float()))
        return (v.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols).to(torch.bfloat16)


def fp8(w):  # rounded as the engine serves it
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
    TRAIN = {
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

    def residual(self, h, tok):
        e = rms(self.emb[tok].float(), self.norm_e)
        return torch.cat([e, rms(h.float(), self.norm_h)], -1) @ fp8(self.lin).T

    def qkv(self, u):
        x = rms(u, self.attn_norm)
        return (x @ fp8(self.wq).T).view(-1, NQ, HD).transpose(0, 1), x @ fp8(self.wk).T, x @ fp8(self.wv).T

    def after_attention(self, u, a):
        wo, sh1, sh2 = fp8(self.wo), fp8(self.sh1), fp8(self.sh2)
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
        hout = rms(um + out, self.norm)
        return hout, hout.to(torch.bfloat16) @ self.head.T

    def forward(self, h, nxt):
        u = self.residual(h, nxt)
        q, k, v = self.qkv(u)
        a = F.scaled_dot_product_attention(q, k[None].expand(NQ, -1, -1), v[None].expand(NQ, -1, -1),
                                           is_causal=True, scale=1 / 16)
        hout, logits = self.after_attention(u, a)
        return logits, hout, k, v

    def second(self, hout, tok, k0, v0):
        u = self.residual(hout, tok)
        q, k, v = self.qkv(u)
        n = k.shape[0]
        i = torch.arange(n, device=k.device)
        mask = torch.cat([i[None, :] <= i[:, None], torch.eye(n, dtype=torch.bool, device=k.device)], 1)
        kk, vv = torch.cat([k0, k], 0), torch.cat([v0, v], 0)
        a = F.scaled_dot_product_attention(q, kk[None].expand(NQ, -1, -1), vv[None].expand(NQ, -1, -1),
                                           attn_mask=mask, scale=1 / 16)
        return self.after_attention(u, a)[1]

    FP8 = {'lin', 'wq', 'wk', 'wv', 'wo', 'sh1', 'sh2'}

    def export(self):
        out = {}
        for k, n in self.TRAIN.items():
            w = getattr(self, k).detach()
            out[n + '.weight'] = w
            if k in self.FP8:
                amax = w.abs().reshape(w.shape[0], -1, 32).amax(-1).float().clamp_min(1e-30)
                out[n + '.qscale_weight'] = torch.pow(2.0, torch.ceil(torch.log2(amax / 448)))
        for k, n in self.NORMS.items():
            out[n + '.weight'] = getattr(self, k).detach()
        return out


TOP, TOP_K, TOP_P = 32, 20, 0.95  # the server's sampler: temperature 1, top_k 20, top_p 0.95 over the top 32


def windows(prefix, window):
    pairs = np.fromfile(prefix + '.ids', dtype=np.int32).reshape(-1, 2)
    hid = np.memmap(prefix + '.h16', dtype=np.float16, mode='r').reshape(-1, E)
    mask = np.load(prefix + '.mask.npy') if os.path.exists(prefix + '.mask.npy') else np.ones(len(pairs), np.uint8)
    if len(mask) != len(pairs):
        sys.exit(f'{prefix}.mask.npy holds {len(mask)} positions for {len(pairs)} pairs')
    topv = np.memmap(prefix + '.topv', dtype=np.float32, mode='r').reshape(-1, TOP)
    topi = np.memmap(prefix + '.topi', dtype=np.int32, mode='r').reshape(-1, TOP)
    rows = np.cumsum(pairs[:, 0] >= 0) - 1  # separators have no hidden row
    out, start = [], 0
    for seq, i in enumerate(np.nonzero(pairs[:, 0] < 0)[0].tolist() + [len(pairs)]):
        idx = list(range(start, i))
        for a in range(0, len(idx) - 2, window):
            s = idx[a:a + window + 1]
            if len(s) > 2 and mask[s[1]:s[-1] + 1].sum() >= 16:
                out.append((rows[s[0]], len(s), s[0], seq))
        start = i + 1
    return (pairs, hid, mask, topv, topi, rows), out


def served(v, i):
    p = torch.softmax(v[:, :TOP_K], -1)
    before = torch.cumsum(p, -1) - p
    p = torch.where(before < TOP_P, p, torch.zeros_like(p))
    return p / p.sum(-1, keepdim=True), i[:, :TOP_K]


def batch(d, w):
    pairs, hid, mask, topv, topi, rows = d
    r0, n, p0, _ = w  # positions p0 .. p0 + n - 1: inputs h[t], token[t + 1]; target: the model after t + 1
    h = torch.from_numpy(np.array(hid[r0:r0 + n - 1])).to(dev)
    nxt = torch.from_numpy(pairs[p0 + 1:p0 + n, 0].astype(np.int64)).to(dev)
    tgt = torch.from_numpy(pairs[p0 + 1:p0 + n, 1].astype(np.int64)).to(dev)
    keep = torch.from_numpy(mask[p0 + 1:p0 + n].astype(bool)).to(dev)
    tr = rows[p0 + 1:p0 + n]
    p, pi = served(torch.from_numpy(np.array(topv[tr])).to(dev), torch.from_numpy(np.array(topi[tr]).astype(np.int64)).to(dev))
    return h, nxt, tgt, keep, p, pi


def second_rows(nxt, tgt, keep):
    return keep[1:] & (nxt[1:] == tgt[:-1]), tgt[1:]


def soft_ce(logits, p, pi):
    return -(p * torch.gather(torch.log_softmax(logits.float(), -1), 1, pi)).sum(-1).mean()


def losses(m, h, nxt, tgt, keep, p, pi, two):
    logits, hout, k, v = m(h, nxt)
    loss = soft_ce(logits[keep], p[keep], pi[keep])
    if two > 0:
        keep2, _ = second_rows(nxt, tgt, keep)
        if keep2.any():
            logits2 = m.second(hout[:-1], tgt[:-1], k[:-1], v[:-1])
            loss = loss + two * soft_ce(logits2[keep2], p[1:][keep2], pi[1:][keep2])
    return loss


def accepted(logits, p, pi):
    """a draft drawn from q is kept with min(1, p/q), so the share kept is the sum of min(p, q)"""
    q, qi = served(*torch.topk(logits.float(), TOP, -1))
    qp = torch.zeros(len(p), logits.shape[-1], device=dev).scatter_(1, qi, q)
    return torch.minimum(p, torch.gather(qp, 1, pi)).sum().item()


@torch.no_grad()
def agreement(m, d, ws):
    hit = tot = acc = hit2 = tot2 = acc2 = 0
    for w in ws:
        h, nxt, tgt, keep, p, pi = batch(d, w)
        logits, hout, k, v = m(h, nxt)
        hit += ((logits.argmax(-1) == tgt) & keep).sum().item()
        acc += accepted(logits[keep], p[keep], pi[keep])
        tot += keep.sum().item()
        keep2, tgt2 = second_rows(nxt, tgt, keep)
        if keep2.any():
            second = m.second(hout[:-1], tgt[:-1], k[:-1], v[:-1])
            hit2 += ((second.argmax(-1) == tgt2) & keep2).sum().item()
            acc2 += accepted(second[keep2], p[1:][keep2], pi[1:][keep2])
            tot2 += keep2.sum().item()
    return (f'picks {hit / max(tot, 1):.4f}, kept {acc / max(tot, 1):.4f} (second draft: picks {hit2 / max(tot2, 1):.4f}, '
            f'kept {acc2 / max(tot2, 1):.4f})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--two', type=float, default=1.0)
    ap.add_argument('--freeze-attn', action='store_true')
    ap.add_argument('--freeze-front', action='store_true')
    ap.add_argument('--held-seq', type=int, default=1)
    ap.add_argument('--held-every', type=int, default=0)
    a = ap.parse_args()
    if a.window >= 2048:
        sys.exit('--window under 2048: the served attention reads at most 2,048 keys, all of them below that')
    torch.manual_seed(0)
    m = MTP(Ckpt(a.ckpt))
    if a.freeze_attn:
        for k in ('wq', 'wk', 'wv', 'wo'):
            getattr(m, k).requires_grad_(False)
    if a.freeze_front:  # the served indexer picks the attention's keys from inputs these set, and it is not trained
        for k in ('lin', 'norm_e', 'norm_h', 'attn_norm', 'wq', 'wk', 'wv', 'wo'):
            getattr(m, k).requires_grad_(False)
    d, ws = windows(a.data, a.window)
    out = (lambda q: q % a.held_every == 0) if a.held_every else (lambda q: q == a.held_seq)
    held = [w for w in ws if out(w[3])]
    train = [w for w in ws if not out(w[3])]
    np.random.default_rng(0).shuffle(train)
    print(f'{len(train)} training windows, {len(held)} held out', file=sys.stderr)
    print(f'held-out before: {agreement(m, d, held)}', file=sys.stderr)
    if a.eval_only:
        return
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    t0 = time.time()
    for step in range(a.steps):
        h, nxt, tgt, keep, p, pi = batch(d, train[step % len(train)])
        loss = losses(m, h, nxt, tgt, keep, p, pi, a.two)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f'step {step} loss {loss.item():.4f} ({time.time() - t0:.0f} s)', file=sys.stderr)
        if step and step % 500 == 0:
            print(f'held-out at {step}: {agreement(m, d, held)}', file=sys.stderr)
    print(f'held-out after: {agreement(m, d, held)}', file=sys.stderr)
    save(m.export(), a.out)


def save(tensors, path):  # no package: the format is a JSON header and raw bytes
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
