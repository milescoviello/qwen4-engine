#pragma once

namespace mg::geo {

constexpr int NL = 52;
constexpr int NE = 6656;
constexpr int QH = 32, KVH = 2;
constexpr int HD = 128;
constexpr int GQ = QH / KVH;
constexpr int QD = QH * HD;
constexpr int KVD = KVH * HD;
constexpr int QKG = QD + KVD + QD;
constexpr int FF = 19968;
constexpr int WIN = 2048;
constexpr int V = 202048;
constexpr int MAXQT = 16;
constexpr float EPS = 1e-5f;
constexpr float POST_EPS = 1e-8f;

constexpr bool global(int layer) {
    return layer % 4 == 3;
}

}  // namespace mg::geo
