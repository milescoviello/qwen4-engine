#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

using ExpertRow = std::array<bool, 256>;

std::vector<ExpertRow> place_experts(int layers, int64_t n, const std::string& profile);
std::vector<uint64_t> read_profile(const std::string& path, int layers);
void write_profile(const std::string& path, const std::vector<uint64_t>& counts, int layers);

}  // namespace q4
