#include "geo.hpp"

#include <stdexcept>

namespace m5 {

std::vector<Block> blocks_of(const std::string& pat) {
    if (pat.size() != geo::SUB) throw std::runtime_error("hybrid_layer_pattern: expected 72 sublayers");
    std::vector<Block> out;
    int ng = 0, na = 0, nm = 0, nd = 0;
    for (size_t i = 0; i < pat.size();) {
        Block b;
        b.ck = int(i);
        char c = pat[i];
        if (c == 'M' || c == '*') {
            b.mixer = c == 'M' ? Mixer::Gdp : Mixer::Attn;
            (c == 'M' ? b.gdp : b.attn) = c == 'M' ? ng++ : na++;
            if (i + 1 < pat.size() && pat[i + 1] == 'E') b.moe = true, b.moe_i = nm++, ++i;
        } else if (c == '-') {
            b.dense = true, b.dense_i = nd++;
        } else {
            throw std::runtime_error(std::string("hybrid_layer_pattern: unexpected '") + c + "'");
        }
        ++i;
        out.push_back(b);
    }
    return out;
}

}  // namespace m5
