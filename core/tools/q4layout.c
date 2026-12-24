#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4.h"

static char err[512];

static void need(int ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "q4layout: %s: %s\n", what, err);
        exit(1);
    }
}

static int read_ids(const char* path, int32_t* ids, int cap) {
    FILE* f = fopen(path, "r");
    int n = 0;
    long v;
    if (f == NULL) return 0;
    while (n < cap && fscanf(f, "%ld,", &v) == 1) ids[n++] = (int32_t)v;
    fclose(f);
    return n;
}

static int decode(q4_engine* e, int s, int32_t* out, int got, int until) {
    const q4_sampling greedy = {0.0f, 1, 1.0f, 0.0f, 1, -1, -1, {0}, 0, {-1, -1}, 0};
    int32_t t[Q4_DECODE_MAX];
    int cnt;
    while (got < until) {
        need(q4_decode(e, &s, 1, &greedy, t, &cnt, err, sizeof err) == 0, "decode");
        for (int i = 0; i < cnt && got < 4096; ++i) out[got++] = t[i];
    }
    return got;
}

int main(int argc, char** argv) {
    if (argc != 6 && argc != 8) {
        fprintf(stderr, "usage: q4layout MODEL.gguf PACK VOCAB PROMPT.ids N [PROMPT_TOKENS VRAM_CELLS]\n");
        return 2;
    }
    const int want = argc == 8 ? atoi(argv[6]) : 3000, vram_cells = argc == 8 ? atoi(argv[7]) : 1024;
    static int32_t base[65536], prompt[1 << 18], a[4096], b[4096], c[4096];
    const int nb = read_ids(argv[4], base, 65536), n = atoi(argv[5]);
    if (nb < 8 || n < 8 || n > 4096 || want < 1 || want > (1 << 18) - nb) return 2;
    int np = 0;
    while (np < want) {
        memcpy(prompt + np, base, nb * sizeof(int32_t));
        np += nb;
    }
    const int max_ctx = ((np + 3 * n) / 1024 + 2) * 1024;
    q4_options o = {.model = argv[1],
                    .drafter = argv[2],
                    .draft_vocab = argv[3],
                    .sessions = 2,
                    .max_ctx = max_ctx,
                    .vram_cells = vram_cells,
                    .vram_free_mib = 500,
                    .resizable = 1};
    q4_engine* e = q4_open(&o, err, sizeof err);
    need(e != NULL, "open");
    const q4_sampling greedy = {0.0f, 1, 1.0f, 0.0f, 1, -1, -1, {0}, 0, {-1, -1}, 0};
    int vram = 0, failures = 0;
    const int one[2] = {max_ctx, 0}, hot1[2] = {1, 0};
    need(q4_layout(e, one, hot1, err, sizeof err) == 0, "layout");
    need(q4_feed(e, 0, prompt, np, &greedy, &a[0], err, sizeof err) == 0, "feed");
    decode(e, 0, a, 1, n);
    const int c_alone = q4_session_ctx(e, 0, &vram);
    printf("session 0 alone: %d cells, %d in VRAM\n", c_alone, vram);
    need(q4_reset(e, 0, err, sizeof err) == 0, "reset");
    need(q4_feed(e, 0, prompt, np, &greedy, &b[0], err, sizeof err) == 0, "feed");
    int got = decode(e, 0, b, 1, n / 4);
    const int two[2] = {max_ctx, max_ctx / 2}, hot2[2] = {1, 1};
    need(q4_layout(e, two, hot2, err, sizeof err) == 0, "layout: a second session");
    const int c0 = q4_session_ctx(e, 0, &vram);
    printf("a second session opened: session 0 %d cells, %d in VRAM\n", c0, vram);
    got = decode(e, 0, b, got, n / 2);
    const int pos = q4_position(e, 0), tight[2] = {pos + n + 64, max_ctx / 2};
    need(q4_layout(e, tight, hot2, err, sizeof err) == 0, "layout: session 0 to what it read");
    need(q4_feed(e, 1, base, nb, &greedy, &c[0], err, sizeof err) == 0, "feed session 1");
    decode(e, 1, c, 1, 16);
    got = decode(e, 0, b, got, 3 * n / 4);
    need(q4_layout(e, one, hot1, err, sizeof err) == 0, "layout: session 1 closed");
    decode(e, 0, b, got, n);
    if (getenv("Q4_PERTURB") != NULL) b[n - 1] ^= 1;
    const int same = memcmp(a, b, n * sizeof(int32_t)) == 0;
    printf("greedy across three layouts: %s (%d tokens after %d)\n", same ? "the same" : "DIFFERENT", n, np);
    failures += !same;
    const int under[2] = {q4_position(e, 0) - 1, 0};
    const int refused = q4_layout(e, under, hot1, err, sizeof err) != 0;
    printf("a size under what a session read: %s\n", refused ? err : "ACCEPTED");
    failures += !refused;
    q4_close(e);
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
