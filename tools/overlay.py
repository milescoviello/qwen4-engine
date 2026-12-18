#!/usr/bin/env python3
"""An overlay GGUF: tensors of a remote GGUF fetched by HTTP range, for the engine to load over a full model
(Q4_MODEL=model.gguf,overlay.gguf: the overlay's tensors replace those of the same name and shape).

    tools/overlay.py URL OUT.gguf NAME...

A NAME is a tensor name (output.weight, blk.3.attn_q.weight) or, for every layer, the part after blk.N.
(attn_q.weight). Only the header and the chosen tensors are downloaded."""
import concurrent.futures as cf
import struct
import sys
import urllib.request

BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18),
         23: (256, 136), 30: (1, 2)}  # type: (values, bytes) a block
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def fetch(url, a, n):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{a + n - 1}", "User-Agent": "q4-overlay/1"})
    for _ in range(5):
        try:
            b = urllib.request.urlopen(req, timeout=300).read()
            if len(b) == n:
                return b
        except OSError:
            pass
    raise RuntimeError(f"cannot fetch {n} bytes at {a}")


def header(url):
    buf, pos = fetch(url, 0, 64 << 20), 4
    def get(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, buf, pos)
        pos += struct.calcsize("<" + fmt)
        return v
    def text():
        nonlocal pos
        n = get("Q")[0]
        pos += n
        return buf[pos - n:pos].decode()
    def skip(t):
        nonlocal pos
        if t == 8:
            text()
        elif t == 9:
            et, n = get("IQ")
            for _ in range(n):
                skip(et)
        else:
            pos += SIZE[t]
    if buf[:4] != b"GGUF":
        raise RuntimeError("not a GGUF file")
    _, nt, nkv = get("IQQ")
    align = 32
    for _ in range(nkv):
        key, t = text(), get("I")[0]
        if key == "general.alignment":
            align = get("I")[0]
        else:
            skip(t)
    tensors = []
    for _ in range(nt):
        name = text()
        dims = get("Q" * get("I")[0])
        t, off = get("IQ")
        n = 1
        for d in dims:
            n *= d
        tensors.append(dict(name=name, dims=dims, type=t, off=off, bytes=n // BLOCK[t][0] * BLOCK[t][1]))
    data = (pos + align - 1) // align * align
    for x in tensors:
        x["at"] = data + x["off"]
    return tensors


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    url, out, names = sys.argv[1], sys.argv[2], set(sys.argv[3:])
    sel = [t for t in header(url)
           if t["name"] in names or (t["name"].startswith("blk.") and t["name"].split(".", 2)[2] in names)]
    if not sel:
        sys.exit("no tensor matches")
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    info, off = b"", 0
    for t in sel:
        t["o"] = off
        info += s(t["name"]) + struct.pack("<I", len(t["dims"])) + b"".join(struct.pack("<Q", d) for d in t["dims"])
        info += struct.pack("<IQ", t["type"], off)
        off += (t["bytes"] + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(sel), 1) + s("general.alignment") + struct.pack("<II", 4, 32) + info
    data = (len(head) + 31) // 32 * 32
    with open(out, "wb") as f:
        f.write(head + b"\0" * (data - len(head)))
        f.truncate(data + off)
    def one(t):
        b = fetch(url, t["at"], t["bytes"])
        with open(out, "r+b") as f:
            f.seek(data + t["o"])
            f.write(b)
        return len(b)
    with cf.ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(one, sel))
    print(f"{len(sel)} tensors, {n / 1e9:.2f} GB, into {out}")


if __name__ == "__main__":
    main()
