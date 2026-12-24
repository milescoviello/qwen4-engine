# Exact NumPy reference of Mistral 5 Nano for a few tokens (fp32/fp64 math on the checkpoint's BF16 and MXFP4 weights).
# usage: python3 m5ref.py CHECKPOINT_DIR 1,17,8683 OUT.f32 [fp8]   (fp8: round the weights that ship FP8 scales)
import json, struct, sys, numpy as np
D = sys.argv[1]
ids = [int(x) for x in sys.argv[2].split(',')]
out = sys.argv[3]
FP8 = len(sys.argv) > 4 and sys.argv[4] == 'fp8'
idx = json.load(open(D + '/consolidated.safetensors.index.json'))['weight_map']
P = json.load(open(D + '/params.json'))
hdr = {}
def raw(name):
    f = D + '/' + idx[name]
    if f not in hdr:
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]; hdr[f] = (8 + n, json.loads(fh.read(n)))
    off, h = hdr[f]; v = h[name]; a, b = v['data_offsets']
    return np.memmap(f, dtype=np.uint8, mode='r', offset=off + a, shape=(b - a,)), v
def T(name):
    r, v = raw(name)
    if v['dtype'] == 'BF16': x = (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif v['dtype'] == 'F32': x = r.view(np.float32)
    else: x = np.array(r)
    return np.array(x).reshape(v['shape'])
E4 = []
for e in range(16):
    for m in range(8):
        if e == 15 and m == 7: continue
        E4.append((m / 8) * 2 ** -6 if e == 0 else (1 + m / 8) * 2 ** (e - 7))
E4 = np.array(sorted(set(E4 + [-x for x in E4])), dtype=np.float64)
def e4m3(x):
    x = np.clip(x, -448, 448); i = np.clip(np.searchsorted(E4, x), 1, len(E4) - 1)
    lo, hi = E4[i - 1], E4[i]
    return np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)
cache = {}
def W(name):
    if name in cache: return cache[name]
    w = T(name + '.weight')
    if FP8 and (name + '.qscale_weight') in idx:
        s = T(name + '.qscale_weight'); r, c = w.shape
        w = (e4m3(w.reshape(r, c // 32, 32) / s[:, :, None]) * s[:, :, None]).reshape(r, c).astype(np.float32)
    cache[name] = w
    return w
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
def mx(name, rows, cols):
    c = T(name + '.weight'); s = T(name + '.weight_scale')
    v = np.empty((rows, cols), np.float32); v[:, 0::2] = LUT[c & 15]; v[:, 1::2] = LUT[c >> 4]
    sc = np.where(s == 0, 2.0 ** -127, np.ldexp(1.0, s.astype(np.int32) - 127)).astype(np.float32)
    return (v.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols)
sig = lambda x: 1 / (1 + np.exp(-x))
def rms(x, w, eps=1e-5): return x / np.sqrt((x.astype(np.float64) ** 2).mean() + eps) * w
def ln(x, w, b, eps=1e-6):
    m = x.mean(); v = ((x - m) ** 2).mean(); return (x - m) / np.sqrt(v + eps) * w + b
def sqrelu(x):
    x = 16 * np.tanh(x / 16); return np.where(x > 0, x * x, 0)
def rd(R, l): return sum(sig(l[k]) * R[k] for k in range(3))
def wr(R, u, wl, rl):
    for k in range(3): R[k] = (1 - 0.1 * sig(-rl[k])) * R[k] + 2 * sig(wl[k]) * u
pat = P['hybrid_layer_pattern']; blocks = []; i = 0
while i < 72:
    c = pat[i]
    if c in 'M*':
        moe = i + 1 < 72 and pat[i + 1] == 'E'; blocks.append((c, moe, i)); i += 2 if moe else 1
    else: blocks.append(('-', False, i)); i += 1
emb = T('tok_embeddings.weight'); outw = W('output'); state = {}
L = lambda k, n: 'layers.%d.%s' % (k, n)
def gdp(k, x):
    q = W(L(k, 'attention.wq')) @ x; kk = W(L(k, 'attention.wk')) @ x; v = W(L(k, 'attention.wv')) @ x
    gate = W(L(k, 'attention.wo_gate')) @ x; beta = W(L(k, 'attention.w_beta')) @ x; dec = W(L(k, 'attention.w_decay')) @ x
    st = state.setdefault(k, {'S': np.zeros((24, 128, 64)), 'h': np.zeros((3, 16896))})
    raw_ = np.concatenate([q, kk, v]); cw = np.concatenate([T(L(k, 'attention.q_conv1d.weight')), T(L(k, 'attention.k_conv1d.weight')), T(L(k, 'attention.v_conv1d.weight'))])
    s = (cw[:, :3] * st['h'].T).sum(1) + cw[:, 3] * raw_
    st['h'] = np.vstack([st['h'][1:], raw_[None]]); a = s * sig(s)
    q = a[:3072].reshape(24, 128); kk = a[3072:3072 + 9216].reshape(24, 3, 128); v = a[12288:].reshape(24, 3, 64)
    q = q / np.sqrt((q ** 2).sum(1, keepdims=True) + 1e-6) / np.sqrt(128)
    kk = kk / np.sqrt((kk ** 2).sum(2, keepdims=True) + 1e-6)
    A = T(L(k, 'attention.decay.A_log')); dtb = T(L(k, 'attention.decay.dt_bias'))
    g = np.exp(-np.exp(A) * np.log1p(np.exp(dec + dtb))); b = sig(beta).reshape(24, 3)
    o = np.zeros((24, 64)); S = st['S']
    for h in range(24):
        S[h] *= g[h]
        for u in range(3):
            pred = S[h].T @ kk[h, u]; S[h] += np.outer(kk[h, u], b[h, u] * (v[h, u] - pred))
        o[h] = S[h].T @ q[h]
    z = o.reshape(-1) * gate * sig(gate); z = z.reshape(24, 64)
    z = z / np.sqrt((z ** 2).mean(1, keepdims=True) + 1e-5) * T(L(k, 'attention.o_norm.weight')).reshape(24, 64)
    return W(L(k, 'attention.wo')) @ z.reshape(-1)
def attn(k, x, pos):
    st = state.setdefault(k, {'K': [], 'V': []})
    q = (W(L(k, 'attention.wq')) @ x).reshape(16, 256); kk = W(L(k, 'attention.wk')) @ x; v = W(L(k, 'attention.wv')) @ x
    def r8(y):
        y = y.reshape(-1, 128); s = np.abs(y).max(1, keepdims=True) / 448
        s = np.where(s > 0, 2.0 ** np.ceil(np.log2(np.maximum(s, 1e-38))), 0)
        return (np.where(s > 0, e4m3(np.where(s > 0, y / np.where(s > 0, s, 1), 0)), 0) * s).reshape(-1)
    st['K'].append(r8(kk)); st['V'].append(r8(v))
    K = np.array(st['K']); V = np.array(st['V'])
    sc = q @ K.T / 16; sc = np.exp(sc - sc.max(1, keepdims=True)); sc /= sc.sum(1, keepdims=True)
    return W(L(k, 'attention.wo')) @ (sc @ V).reshape(-1)
def moe(k, rx, xn):
    lg = W(L(k, 'gate')) @ rx; sc = sig(lg) + T(L(k, 'router_biases'))
    top = sorted(range(512), key=lambda e: (-sc[e], e))[:10]
    ls = -np.log1p(np.exp(-lg[top])); wts = np.exp(ls - ls.max()); wts = 3.16 * wts / wts.sum()
    lat = W(L(k, 'routed_expert_down_proj')) @ rx; acc = np.zeros(768)
    for e, wt in zip(top, wts):
        h = sqrelu(mx(L(k, 'experts.%d.w1' % e), 4096, 768) @ lat)
        acc += wt * (mx(L(k, 'experts.%d.w2' % e), 768, 4096) @ h)
    out = W(L(k, 'routed_expert_up_proj')) @ rms(acc, T(L(k, 'routed_expert_norm.weight')))
    return out + W(L(k, 'shared_experts.w2')) @ sqrelu(W(L(k, 'shared_experts.w1')) @ xn), top
res = []
for pos, tok in enumerate(ids):
    R = [emb[tok].astype(np.float64).copy() for _ in range(3)]
    trace = []
    for c, ismoe, k in blocks:
        Rin = [r.copy() for r in R]
        if c in 'M*':
            xn = rms(rd(R, T(L(k, 'attention_connection.reader.read_logit'))), T(L(k, 'attention_norm.weight')))
            u = gdp(k, xn) if c == 'M' else attn(k, xn, pos)
            wr(R, u, T(L(k, 'attention_connection.writer.write_logit')), T(L(k, 'attention_connection.writer.discount.retention_logit')))
        if ismoe:
            rx = rms(rd(Rin, T(L(k, 'shortcut_moe_reader.read_logit'))), T(L(k, 'shortcut_moe_pre_norm.weight')))
            xn = rms(rd(R, T(L(k, 'ffn_connection.reader.read_logit'))), T(L(k, 'ffn_norm.weight')))
            u, top = moe(k, rx, xn)
            wr(R, u, T(L(k, 'ffn_connection.writer.write_logit')), T(L(k, 'ffn_connection.writer.discount.retention_logit')))
        if c == '-':
            xn = rms(rd(R, T(L(k, 'ffn_connection.reader.read_logit'))), T(L(k, 'ffn_norm.weight')))
            u = W(L(k, 'ffn.ffn.w2')) @ sqrelu(W(L(k, 'ffn.ffn.w1')) @ xn)
            wr(R, u, T(L(k, 'ffn_connection.writer.write_logit')), T(L(k, 'ffn_connection.writer.discount.retention_logit')))
        trace.append(float(np.sqrt((np.array(R) ** 2).mean())))
    h = rms(rd(R, T('wide_residual_readout.read_logit')), T('norm.weight'))
    logits = (outw @ h).astype(np.float32); res.append(logits)
    print(pos, tok, 'argmax', int(np.argmax(logits)), 'max %.3f' % logits.max(), 'R', ' '.join('%.4f' % t for t in trace), flush=True)
np.array(res).tofile(out)
