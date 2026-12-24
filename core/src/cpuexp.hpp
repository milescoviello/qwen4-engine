// The int8 kernel's sums bit for bit (the same integer dots, the same fused multiply-adds in the same order), so a
// row's result does not depend on where its expert ran.
#pragma once

#include <cstdint>

namespace q4 {

// the export kernel writes a new seq last, the CPU done = seq last, and the import kernel reads only once done is seq
struct CpuIo {
    static constexpr int kSlots = 16 * 8 + 1, kFragWords = 129 * 4096, kScales = 129 * 512, kOut = 129 * 16 * 2048;
    alignas(64) uint32_t seq;
    alignas(64) uint32_t done;
    alignas(64) int T;
    int count;
    int ids[kSlots];
    int host[kSlots];
    const uint8_t* at[kSlots];
    int slot_of[16 * 8];
    alignas(16) uint32_t frag[kFragWords];
    alignas(16) float scale[kScales];
    alignas(16) float y[kOut];
};

struct CpuPass {
    int rows, K, ks;
    bool per_slot;
};

struct CpuExperts;
CpuExperts* cpu_experts_open(int threads);
void cpu_experts_close(CpuExperts* c);
void cpu_experts_run(CpuExperts* c, const CpuPass& p, CpuIo* io);
void cpu_experts_watch(CpuExperts* c, const CpuPass* p, CpuIo* const* io, int n);

}  // namespace q4
