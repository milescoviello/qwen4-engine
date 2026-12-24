# NumPy reference of Mistral 5 Nano's vision encoder (fp64 math on the checkpoint's BF16 weights), one layer in memory at a
# time: a preprocessed image (channels first, sides multiples of 28) to the rows that replace its [IMG] tokens.
# usage: python3 m5vision.py CHECKPOINT_DIR IMAGE.f32 HEIGHT WIDTH OUT.f32
import json, struct, sys, numpy as np

D, img_path, H, Wd, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
idx = json.load(open(D + '/consolidated.safetensors.index.json'))['weight_map']
V = json.load(open(D + '/params.json'))['vision_encoder']
hdr = {}


def T(name):
    f = D + '/' + idx[name]
    if f not in hdr:
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr[f] = (8 + n, json.loads(fh.read(n)))
    off, h = hdr[f]
    v = h[name]
    a, b = v['data_offsets']
    r = np.memmap(f, dtype=np.uint8, mode='r', offset=off + a, shape=(b - a,))
    assert v['dtype'] == 'BF16', name
    return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(v['shape'])


def rms(x, w, eps=1e-5):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


P, S = V['patch_size'], V['spatial_merge_size']
NH, HD = V['num_attention_heads'], V['hidden_size'] // V['num_attention_heads']
assert H % (P * S) == 0 and Wd % (P * S) == 0
img = np.fromfile(img_path, dtype=np.float32).astype(np.float64).reshape(3, H, Wd)
ph, pw = H // P, Wd // P
# patch convolution: each patch's 3 x 14 x 14 values against the kernel, row-major over patches
conv = T('vision_encoder.patch_conv.weight').reshape(V['hidden_size'], -1)
patches = img.reshape(3, ph, P, pw, P).transpose(1, 3, 0, 2, 4).reshape(ph * pw, -1)
x = rms(patches @ conv.T, T('vision_encoder.ln_pre.weight'))
# 2D RoPE as complex pairs: the first half of the pairs turn by the row, the second half by the column
f = 1.0 / V['rope_theta'] ** (np.arange(0, HD, 2) / HD)
rows, cols = np.meshgrid(np.arange(ph), np.arange(pw), indexing='ij')
ang = np.concatenate([np.outer(rows.ravel(), f[0::2]), np.outer(cols.ravel(), f[1::2])], axis=1)
rot = np.exp(1j * ang)  # [patches][HD / 2]


def rope(q):  # q [patches][NH][HD]
    c = q.reshape(q.shape[0], NH, HD // 2, 2)
    z = (c[..., 0] + 1j * c[..., 1]) * rot[:, None, :]
    return np.stack([z.real, z.imag], -1).reshape(q.shape)


n = ph * pw
for l in range(V['num_hidden_layers']):
    p = f'vision_encoder.transformer.layers.{l}.'
    h = rms(x, T(p + 'attention_norm.weight'))
    q = rope((h @ T(p + 'attention.wq.weight').T).reshape(n, NH, HD))
    k = rope((h @ T(p + 'attention.wk.weight').T).reshape(n, NH, HD))
    v = (h @ T(p + 'attention.wv.weight').T).reshape(n, NH, HD)
    s = np.einsum('qhd,khd->hqk', q, k) / np.sqrt(HD)
    s = np.exp(s - s.max(-1, keepdims=True))
    a = np.einsum('hqk,khd->qhd', s / s.sum(-1, keepdims=True), v).reshape(n, -1)
    x = x + a @ T(p + 'attention.wo.weight').T
    h = rms(x, T(p + 'ffn_norm.weight'))
    g = h @ T(p + 'feed_forward.w1.weight').T
    x = x + ((g / (1 + np.exp(-g))) * (h @ T(p + 'feed_forward.w3.weight').T)) @ T(p + 'feed_forward.w2.weight').T
    print(f'layer {l} done', file=sys.stderr)
x = rms(x, T('pre_mm_projector_norm.weight'))
# 2 x 2 patch merge: channel c of patch (2i + kh, 2j + kw) at c * 4 + kh * 2 + kw, blocks row-major
g = x.reshape(ph // S, S, pw // S, S, -1).transpose(0, 2, 4, 1, 3).reshape((ph // S) * (pw // S), -1)
x = g @ T('patch_merger.merging_layer.weight').T
u = x @ T('vision_language_adapter.w_in.weight').T
u = 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u ** 3)))
y = u @ T('vision_language_adapter.w_out.weight').T
y.astype(np.float32).tofile(out)
print(f'{y.shape[0]} rows of {y.shape[1]} written to {out}', file=sys.stderr)
