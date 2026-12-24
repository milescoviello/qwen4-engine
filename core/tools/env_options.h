#pragma once
#include <stdlib.h>

#include "q4.h"

static inline int env_int(const char* name, int unset) {
    const char* v = getenv(name);
    return v != NULL ? atoi(v) : unset;
}

static inline void options_from_env(q4_options* o) {
    o->expert_vram_mib = env_int("Q4_EXPERT_VRAM_MIB", 0);
    o->expert_profile = getenv("Q4_EXPERT_PROFILE");
    o->prefill_chunks = env_int("Q4_PREFILL_CHUNKS", 1);
    o->adapt_experts = env_int("Q4_EXPERT_ADAPT", 0);
    o->cpu_experts = env_int("Q4_CPU_EXPERTS", 0);
    o->row_attention = env_int("Q4_ATTN_TOK", 0);
}
