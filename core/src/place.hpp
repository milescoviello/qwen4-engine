// Which routed experts stay in VRAM when not all of them fit: the rest live in pinned host memory (MoeWeights).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

using ExpertRow = std::array<bool, 256>;  // a layer's experts: in VRAM or not

/// The n most routed (layer, expert) pairs of the profile in VRAM (ties to the lower layer, then the lower expert);
/// without a profile an equal share of each layer, the lowest ids first and the first layers taking what is left.
std::vector<ExpertRow> place_experts(int layers, int64_t n, const std::string& profile);
/// A profile: one line per layer of its 256 experts' routing counts.
std::vector<uint64_t> read_profile(const std::string& path, int layers);
void write_profile(const std::string& path, const std::vector<uint64_t>& counts, int layers);

}  // namespace q4
