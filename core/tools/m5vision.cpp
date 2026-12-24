// m5vision - Mistral 5 Nano's vision encoder on one preprocessed image: its rows for the [IMG] tokens to a file
// (checked against oracle/m5vision.py), and the time an encode takes.
//   m5vision CHECKPOINT_DIR IMAGE.f32 HEIGHT WIDTH OUT.f32   (IMAGE: 3 x HEIGHT x WIDTH floats, sides multiples of 28)
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "m5/geo.hpp"
#include "m5/st.hpp"
#include "m5/vision.hpp"

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: m5vision CHECKPOINT_DIR IMAGE.f32 HEIGHT WIDTH OUT.f32\n");
        return 2;
    }
    try {
        const int h = std::atoi(argv[3]), w = std::atoi(argv[4]);
        std::vector<float> img(size_t(3) * h * w);
        std::ifstream f(argv[2], std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(img.data()), std::streamsize(img.size() * 4)))
            throw std::runtime_error(std::string(argv[2]) + ": not 3 x h x w floats");
        m5::Checkpoint c(argv[1]);
        m5::Vision vis(c);
        const int cells = (h / m5::Vision::CELL) * (w / m5::Vision::CELL);
        uint8_t* work;
        float* out;
        if (cudaMalloc(&work, m5::Vision::work_bytes(h, w)) != cudaSuccess ||
            cudaMalloc(&out, size_t(cells) * m5::geo::E * 4) != cudaSuccess)
            throw std::runtime_error("no VRAM for the encode");
        cudaStream_t st;
        cudaStreamCreate(&st);
        const auto t0 = std::chrono::steady_clock::now();
        vis.encode(img.data(), h, w, work, out, st);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> y(size_t(cells) * m5::geo::E);
        cudaMemcpy(y.data(), out, y.size() * 4, cudaMemcpyDeviceToHost);
        std::ofstream(argv[5], std::ios::binary)
            .write(reinterpret_cast<const char*>(y.data()), std::streamsize(y.size() * 4));
        std::printf("%d rows for a %d x %d image in %.3f s (work %.0f MiB)\n", cells, h, w, s,
                    double(m5::Vision::work_bytes(h, w)) / (1 << 20));
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5vision: %s\n", x.what());
        return 1;
    }
}
