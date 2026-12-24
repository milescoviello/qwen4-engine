#include "place.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace q4 {

std::vector<uint64_t> read_profile(const std::string& path, int layers) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("expert profile: cannot read " + path);
    std::vector<uint64_t> c((size_t)layers * 256);
    for (auto& v : c)
        if (!(in >> v)) throw std::runtime_error("expert profile: " + path + " needs 256 counts for each layer");
    uint64_t extra;
    if (in >> extra) throw std::runtime_error("expert profile: " + path + " has more than 256 counts a layer");
    return c;
}

void write_profile(const std::string& path, const std::vector<uint64_t>& counts, int layers) {
    std::ofstream out(path);
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < 256; ++e) out << counts[(size_t)l * 256 + e] << (e == 255 ? '\n' : ' ');
    if (!out) throw std::runtime_error("expert profile: cannot write " + path);
}

std::vector<ExpertRow> place_experts(int layers, int64_t n, const std::string& profile) {
    const int64_t all = (int64_t)layers * 256;
    if (n < 0 || n > all) throw std::runtime_error("place_experts: 0 to " + std::to_string(all) + " experts");
    std::vector<ExpertRow> home(layers);
    for (auto& r : home) r.fill(false);
    if (profile.empty()) {
        for (int l = 0; l < layers; ++l) {
            const int64_t k = n / layers + (l < n % layers ? 1 : 0);
            for (int e = 0; e < k; ++e) home[l][e] = true;
        }
        return home;
    }
    const std::vector<uint64_t> c = read_profile(profile, layers);
    std::vector<int64_t> order(all);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return c[a] > c[b]; });
    for (int64_t i = 0; i < n; ++i) home[order[i] / 256][order[i] % 256] = true;
    return home;
}

}  // namespace q4
