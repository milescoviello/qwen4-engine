/* q4samp: sampled decoding speed through the C interface, as a client runs it: a prompt read, then N tokens sampled
 * (temperature 1, top-k 20, top-p 0.95, the seed given) in drafted rounds; tokens a round, time and tok/s.
 *   q4samp MODEL.gguf PACK VOCAB PROMPT.ids N [SEED] */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "q4.h"

static char err[512];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: q4samp MODEL.gguf PACK VOCAB PROMPT.ids N [SEED]\n");
        return 2;
    }
    static int32_t prompt[1 << 20];
    FILE* f = fopen(argv[4], "r");
    long v;
    int np = 0;
    if (f == NULL) return 2;
    while (np < (1 << 20) && fscanf(f, "%ld,", &v) == 1) prompt[np++] = (int32_t)v;
    fclose(f);
    const int n = atoi(argv[5]);
    const unsigned seed = argc > 6 ? (unsigned)atoi(argv[6]) : 1u;
    q4_options o = {argv[1],
                    argv[2],
                    argv[3],
                    1,
                    ((np + n + 64) / 64 + 1) * 64,
                    0,
                    0,
                    getenv("Q4_EXPERT_VRAM_MIB") ? atoi(getenv("Q4_EXPERT_VRAM_MIB")) : 0,
                    getenv("Q4_EXPERT_PROFILE"),
                    0,
                    getenv("Q4_PREFILL_CHUNKS") ? atoi(getenv("Q4_PREFILL_CHUNKS")) : 1,
                    getenv("Q4_EXPERT_ADAPT") != NULL,
                    0,
                    getenv("Q4_CPU_EXPERTS") ? atoi(getenv("Q4_CPU_EXPERTS")) : 0,
                    getenv("Q4_ATTN_TOK") ? atoi(getenv("Q4_ATTN_TOK")) : 0};
    q4_engine* e = q4_open(&o, err, sizeof err);
    if (e == NULL) {
        fprintf(stderr, "q4samp: %s\n", err);
        return 1;
    }
    const q4_sampling s = {1.0f, 20, 0.95f, seed};
    int32_t t[Q4_DECODE_MAX], next;
    int s0 = 0, got = 1, rounds = 0, cnt;
    if (q4_feed(e, 0, prompt, np, &s, &next, err, sizeof err) != 0) {
        fprintf(stderr, "q4samp: %s\n", err);
        return 1;
    }
    const double t0 = now();
    while (got < n) {
        if (q4_decode(e, &s0, 1, &s, t, &cnt, err, sizeof err) != 0) {
            fprintf(stderr, "q4samp: %s\n", err);
            return 1;
        }
        got += cnt;
        ++rounds;
    }
    const double dt = now() - t0;
    printf("prompt %d, %d tokens sampled in %d rounds: %.2f tokens a round, %.2f ms a round, %.1f tok/s\n", np, got - 1,
           rounds, (double)(got - 1) / rounds, 1e3 * dt / rounds, (got - 1) / dt);
    q4_close(e);
    return 0;
}
