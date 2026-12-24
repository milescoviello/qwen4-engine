"""A DFlash2 drafter release (config.json + model.safetensors, BF16; Muse Glimmer's assistant) as a DF2P v1 pack for the
engine: the matrices in IQ4_NL but the convolutions' kernel projections and the selector's (Q8_0; --q8: all Q8_0), the
norms and convolution base kernels as f32, the selector's codebooks as bf16; its geometry in the cfg lines. Drafts are
checked by the target, so the drafter's rounding changes only the speed.

usage: python3 -I train/df2_pack.py RELEASE_DIR OUT.df2 [--q8]
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iq4nl import iq4nl_encode  # noqa: E402


def tensors(path):
    """name -> (dtype, shape, the bytes) of a safetensors file, mapped"""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = struct.unpack("<Q", bytes(raw[:8]))[0]
    head = json.loads(bytes(raw[8 : 8 + n]))
    base = 8 + n
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = (v["dtype"], v["shape"], raw[base + a : base + b])
    return out


def bf16_to_f32(b):
    return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def q8_0(x):
    g = x.reshape(-1, 32)
    d = (np.abs(g).max(axis=1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    q = np.where(df[:, None] > 0, np.rint(g / np.where(df > 0, df, 1)[:, None]), 0)
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], axis=1).tobytes()


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    rel, out_path = Path(sys.argv[1]), sys.argv[2]
    q8_only = "--q8" in sys.argv[3:]
    cfg = json.loads((rel / "config.json").read_text())
    dc = cfg["dflash_config"]
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        raise SystemExit("not a DFlash2DraftModel release")
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    theta = cfg.get("rope_theta") or rope.get("rope_theta")
    lines = [
        f"cfg hidden {cfg['hidden_size']}",
        f"cfg layers {cfg['num_hidden_layers']}",
        f"cfg heads {cfg['num_attention_heads']}",
        f"cfg kv_heads {cfg['num_key_value_heads']}",
        f"cfg head_dim {cfg['head_dim']}",
        f"cfg inter {cfg['intermediate_size']}",
        f"cfg window {cfg['sliding_window']}",
        f"cfg block {dc['block_size']}",
        f"cfg conv_group {dc['conv_group_size']}",
        f"cfg conv_kernel {dc['conv_kernel_size']}",
        f"cfg rank {dc['selector_rank']}",
        f"cfg top_k {dc['selector_top_k']}",
        f"cfg rope_theta {float(theta)!r}",
        f"cfg eps {float(cfg['rms_norm_eps'])!r}",
        f"cfg taps {','.join(str(t) for t in dc['target_layer_ids'])}",
        f"cfg mask_token {dc['mask_token_id']}",
        f"cfg causal {1 if cfg.get('is_causal', True) else 0}",
    ]
    ts = tensors(rel / "model.safetensors")
    blob = bytearray()
    for name in sorted(ts):
        dtype, shape, raw = ts[name]
        if dtype != "BF16":
            raise SystemExit(f"{name}: {dtype}, expected BF16")
        rows = shape[0] if len(shape) == 2 else 1
        cols = shape[1] if len(shape) == 2 else int(np.prod(shape))
        if "codebook" in name:
            kind, data = "bf16", bytes(raw)
        elif len(shape) == 2:
            x = bf16_to_f32(np.asarray(raw)).reshape(rows, cols)
            small = "kernel_projection" in name or "hidden_projection" in name
            kind, data = ("q8_0", q8_0(x)) if small or q8_only else ("iq4_nl", iq4nl_encode(x))
        else:
            kind, data = "f32", bf16_to_f32(np.asarray(raw)).tobytes()
        lines.append(f"t {name} {kind} {rows} {cols} {len(blob)} {len(data)}")
        blob += data
        print(f"{name}: {kind} {rows}x{cols}", file=sys.stderr)
    idx = ("\n".join(lines) + "\n").encode()
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"DF2P", 1, len(idx)))
        f.write(idx)
        f.write(blob)


if __name__ == "__main__":
    main()
