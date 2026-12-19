"""IQ4_NL blocks (GGUF): decode and the least-error encoder, without torch."""

import numpy as np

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
