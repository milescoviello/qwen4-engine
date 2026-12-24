// m5repack: writes Mistral 5 Nano's expert file from its checkpoint: every routed expert's blob (the MoE blocks' in
// order, then the MTP block's) 4 KiB aligned, its down projection in the grouped order; M5_EXPERTS (m5run --experts)
// reads the experts from it. Lossless: the same bytes, reordered.
// usage: m5repack CHECKPOINT_DIR OUT_FILE [THREADS]
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "m5/experts.hpp"
#include "m5/geo.hpp"
#include "m5/json.hpp"
#include "m5/st.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: m5repack CHECKPOINT_DIR OUT_FILE [THREADS]\n");
        return 2;
    }
    try {
        const std::string dir = argv[1];
        m5::Checkpoint c(dir);
        const std::string params = m5::read_file(dir + "/params.json");
        const m5::Json p = m5::Json::parse(params.data(), params.data() + params.size());
        const auto blocks = m5::blocks_of(p.at("hybrid_layer_pattern").str);
        const auto parts = m5::expert_parts(c, blocks, true);
        std::fprintf(stderr, "m5repack: %zu experts into %s\n", parts.size(), argv[2]);
        m5::write_expert_file(argv[2], parts, argc > 3 ? std::atoi(argv[3]) : 8);
        m5::expert_file_parts(argv[2], parts);  // read back: header and size as the engine checks them
        std::fprintf(stderr, "m5repack: done\n");
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5repack: %s\n", x.what());
        return 1;
    }
    return 0;
}
