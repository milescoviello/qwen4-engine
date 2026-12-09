# kl.py A.f32 B.f32 [V]: mean / max KL(A||B) and top-1 agreement between two logits files (rows of V floats)
import sys, numpy as np
V = int(sys.argv[3]) if len(sys.argv) > 3 else 248320
a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, V).astype(np.float64)
b = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, V).astype(np.float64)
n = min(len(a), len(b)); a, b = a[:n], b[:n]
la = a - a.max(1, keepdims=True); la -= np.log(np.exp(la).sum(1, keepdims=True))
lb = b - b.max(1, keepdims=True); lb -= np.log(np.exp(lb).sum(1, keepdims=True))
kl = (np.exp(la) * (la - lb)).sum(1)
print(f"{n} positions: KL mean {kl.mean():.5f} median {np.median(kl):.5f} max {kl.max():.4f}; top-1 agree {(a.argmax(1) == b.argmax(1)).sum()}/{n}")
