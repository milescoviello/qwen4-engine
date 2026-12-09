// q4rows: rows of a GGUF matrix as bf16 (round to nearest even), for the drafter's fine-tuning (the target's token
// embedding and output head rows it borrows).
//   q4rows MODEL.gguf TENSOR OUT.bf16 [IDS]
// Without IDS every row; with IDS (int32 row ids) those rows in that order.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "gguf.hpp"
#include "quant.cuh"

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: q4rows MODEL.gguf TENSOR OUT.bf16 [IDS]\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    const q4::TensorInfo& t = f.need(argv[2]);
    if (t.shape.size() != 2) throw std::runtime_error("q4rows: not a matrix");
    const int64_t K = t.shape[0], rows = t.shape[1];
    const uint64_t rb = t.bytes / (uint64_t)rows;
    std::vector<int32_t> ids;
    if (argc == 5) {
        std::ifstream in(argv[4], std::ios::binary);
        if (!in) throw std::runtime_error("q4rows: cannot open the ids");
        int32_t v;
        while (in.read(reinterpret_cast<char*>(&v), 4)) ids.push_back(v);
    } else {
        for (int64_t r = 0; r < rows; ++r) ids.push_back((int32_t)r);
    }
    std::FILE* out = std::fopen(argv[3], "wb");
    if (out == nullptr) throw std::runtime_error("q4rows: cannot write the output");
    std::vector<uint16_t> row(K);
    for (int32_t id : ids) {
        if (id < 0 || id >= rows) throw std::runtime_error("q4rows: row id out of range");
        const uint8_t* src = f.data(t) + (uint64_t)id * rb;
        for (int64_t i = 0; i < K; ++i) {
            const float x = q4::q4_elem((int)t.type, src, i);
            uint32_t u;
            std::memcpy(&u, &x, 4);
            row[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        if (std::fwrite(row.data(), 2, K, out) != (size_t)K) throw std::runtime_error("q4rows: write failed");
    }
    std::fclose(out);
    std::printf("%zu rows of %lld from %s\n", ids.size(), (long long)K, argv[2]);
    return 0;
}
