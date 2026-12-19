// geo.hpp - Muse Glimmer 1.5 30B (dense) text geometry, checked against the GGUF at load.
#pragma once

namespace mg::geo {

constexpr int NL = 52;              // blocks
constexpr int NE = 6656;            // hidden
constexpr int QH = 32, KVH = 2;     // query and key/value heads
constexpr int HD = 128;             // head dim
constexpr int GQ = QH / KVH;        // query heads a key/value head serves
constexpr int QD = QH * HD;         // 4096: q, the gate and the attention output
constexpr int KVD = KVH * HD;       // 256: k and v
constexpr int QKG = QD + KVD + QD;  // the fused q | k | gate projection's rows
constexpr int FF = 19968;           // SwiGLU width
constexpr int WIN = 2048;           // a windowed block's keys: positions p - WIN + 1 .. p
constexpr int V = 202048;           // vocabulary
constexpr int MAXQT = 16;           // most tokens a decoding window (a verification) reads
constexpr float EPS = 1e-5f;        // pre-norms, q/k norms, the final norm, the embedding's norm
constexpr float POST_EPS = 1e-8f;   // the post-attention and post-FFN norms

/// every fourth block (3, 7, ..., 51) attends over the whole context without positions; the others within the window,
/// roped
constexpr bool global(int layer) {
    return layer % 4 == 3;
}

}  // namespace mg::geo
