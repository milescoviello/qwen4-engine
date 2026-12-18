/* q4layout: sessions resized while they decode. Greedy tokens of session 0 after a long prompt must be the same when,
 * halfway, a second session opens (session 0's VRAM ring shrinks, its newest cells copied back from host memory), when
 * session 0 then shrinks to what it read plus room and session 1 reads a prompt of its own, and when session 1 closes
 * again; a size under what a session read is refused. VRAM rings are capped at 1024 cells, so the copies matter;
 * with a longer prompt and rings as large as the VRAM allows, a layout's copies cross the host copy's pinned blocks.
 *   q4layout MODEL.gguf PACK VOCAB PROMPT.ids N [PROMPT_TOKENS (3000) VRAM_CELLS (1024)] */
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

/* session s's greedy tokens from out[got] on, by whole rounds, until it has `until` of them (out holds 4096) */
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
    int np = 0; /* the prompt repeated past `want` tokens */
    while (np < want) {
        memcpy(prompt + np, base, nb * sizeof(int32_t));
        np += nb;
    }
    const int max_ctx = ((np + 3 * n) / 1024 + 2) * 1024;
    q4_options o = {argv[1], argv[2], argv[3], 2, max_ctx, vram_cells, 500, 0, 0, 1};
    q4_engine* e = q4_open(&o, err, sizeof err);
    need(e != NULL, "open");
    const q4_sampling greedy = {0.0f, 1, 1.0f, 0.0f, 1, -1, -1, {0}, 0, {-1, -1}, 0};
    int vram = 0, failures = 0;
    const int one[2] = {max_ctx, 0}, hot1[2] = {1, 0};
    /* session 0 alone, all the way */
    need(q4_layout(e, one, hot1, err, sizeof err) == 0, "layout");
    need(q4_feed(e, 0, prompt, np, &greedy, &a[0], err, sizeof err) == 0, "feed");
    decode(e, 0, a, 1, n);
    const int c_alone = q4_session_ctx(e, 0, &vram);
    printf("session 0 alone: %d cells, %d in VRAM\n", c_alone, vram);
    /* again, the sizes changed three times on the way */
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
    /* a size under what session 0 read */
    const int under[2] = {q4_position(e, 0) - 1, 0};
    const int refused = q4_layout(e, under, hot1, err, sizeof err) != 0;
    printf("a size under what a session read: %s\n", refused ? err : "ACCEPTED");
    failures += !refused;
    q4_close(e);
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
