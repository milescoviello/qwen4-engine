// The experts in host memory multiplied on the CPU, beside the GPU's VRAM pass: the int8 kernel's sums bit for bit
// (the same integer dots, the same fused multiply-adds in the same order), read from the same tiled bytes in pinned
// host memory, so a row's result does not depend on where its expert ran.
#pragma once

#include <cstdint>

namespace q4 {

// one host pass's inputs and outputs, in pinned, mapped memory: the export kernel writes the window's slots, their
// matrices and activations and then a new seq; the CPU, seeing it, the outputs of the tokens routed to each slot in
// host memory and then done = seq; the import kernel, once done is seq, takes those back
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
    alignas(16) uint32_t frag[kFragWords];  // QAct fragments: one set (shared) or a set per slot
    alignas(16) float scale[kScales];
    alignas(16) float y[kOut];  // [slot][16][rows]
};

// a host pass's shape: rows x K matrices, the int8 kernel's warp split ks of the super-blocks, and whether each slot
// has activations of its own
struct CpuPass {
    int rows, K, ks;
    bool per_slot;
};

struct CpuExperts;
// threads workers; null when threads < 1 or the CPU lacks AVX2, FMA, F16C or AVX-VNNI
CpuExperts* cpu_experts_open(int threads);
void cpu_experts_close(CpuExperts* c);
// the pass over io's slots in host memory, for their routed tokens, into io->y; returns when done
void cpu_experts_run(CpuExperts* c, const CpuPass& p, CpuIo* io);
// a thread (with the workers) that runs pass p[i] on io[i] whenever its seq moves, then sets done (n up to 2)
void cpu_experts_watch(CpuExperts* c, const CpuPass* p, CpuIo* const* io, int n);

}  // namespace q4
