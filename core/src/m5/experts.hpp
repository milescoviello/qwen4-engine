// experts.hpp - the routed experts' blobs (w1, its scales, w2, its scales back to back): where each is in the
// checkpoint, in the expert store's key order, and the expert file (m5repack; M5_EXPERTS names it) holding the same
// blobs 4 KiB aligned with each down projection already in the grouped order the kernels and the CPU read, so that a
// read needs no regrouping and a blob in RAM can be read in place.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "geo.hpp"
#include "st.hpp"
#include "store.hpp"

namespace m5 {

/// every MoE block's experts in block order, then the MTP block's when `mtp`
std::vector<std::array<Part, 4>> expert_parts(const Checkpoint& c, const std::vector<Block>& blocks, bool mtp);

/// the expert file's blobs in place of `ckpt` (it must hold exactly those experts, from the same checkpoint files: else
/// a clear error); its parts are opened for direct reads
std::vector<std::array<Part, 4>> expert_file_parts(const std::string& path,
                                                   const std::vector<std::array<Part, 4>>& ckpt);

/// writes the expert file for `ckpt` with `threads` readers (written to path.tmp, renamed when whole)
void write_expert_file(const std::string& path, const std::vector<std::array<Part, 4>>& ckpt, int threads);

}  // namespace m5
