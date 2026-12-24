#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "env_options.h"
#include "q4.h"

static char err[512];

static void need(int ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "q4capi: %s: %s\n", what, err);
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

static void decode(q4_engine* e, int s, const int32_t* p, int np, const q4_sampling* q, int32_t* out, int n) {
    int got = 0, cnt;
    int32_t t[Q4_DECODE_MAX];
    need(q4_reset(e, s, err, sizeof err) == 0, "reset");
    need(q4_feed(e, s, p, np, q, &out[got++], err, sizeof err) == 0, "feed");
    while (got < n) {
        need(q4_decode(e, &s, 1, q, t, &cnt, err, sizeof err) == 0, "decode");
        for (int i = 0; i < cnt && got < n; ++i) out[got++] = t[i];
    }
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: q4capi MODEL.gguf PACK VOCAB PROMPT.ids N\n");
        return 2;
    }
    static int32_t prompt[65536], a[4096], b[4096], c[4096], d[4096];
    /* the prompt read in two halves: chunks split elsewhere round differently from one read */
    static int32_t halves[4096];
    const int np = read_ids(argv[4], prompt, 65536), n = atoi(argv[5]);
    const int perturb = getenv("Q4_PERTURB") != NULL;
    if (np < 8 || n < 2 || n > 4096) return 2;
    static int32_t lp[65536];
    int nl = 0;
    while (nl < 700) {
        memcpy(lp + nl, prompt, np * sizeof(int32_t));
        nl += np;
    }
    const int short_ctx = ((nl + n + 64) / 64 + 1) * 64;
    q4_options o = {.model = argv[1],
                    .drafter = argv[2],
                    .draft_vocab = argv[3],
                    .sessions = 2,
                    .max_ctx = ((np + 3 * n + 64) / 64 + 1) * 64,
                    .aux_ctx = short_ctx,
                    .aux_vram = 544};
    options_from_env(&o);
    q4_engine* e = q4_open(&o, err, sizeof err);
    need(e != NULL, "open");
    const q4_sampling greedy = {0.0f, 1, 1.0f, 0.0f, 1, -1, -1, {0}, 0, {-1, -1}, 0},
                      warm = {1.0f, 20, 0.95f, 0.0f, 42, -1, -1, {0}, 0, {-1, -1}, 0};
    int failures = 0;
    need(q4_reset(e, 0, err, sizeof err) == 0, "reset");
    need(q4_feed(e, 0, prompt, np, &greedy, &a[0], err, sizeof err) == 0, "feed");
    for (int i = 1; i < n; ++i) need(q4_feed(e, 0, &a[i - 1], 1, &greedy, &a[i], err, sizeof err) == 0, "feed");
    decode(e, 0, prompt, np, &greedy, b, n);
    if (perturb) b[n / 2] ^= 1;
    const int same_greedy = memcmp(a, b, n * sizeof(int32_t)) == 0;
    printf("drafted greedy against a token at a time: %s (%d tokens)\n", same_greedy ? "the same" : "DIFFERENT", n);
    failures += !same_greedy;
    {
        int32_t t[Q4_DECODE_MAX], next;
        int cnt, got = 0;
        need(q4_reset(e, 0, err, sizeof err) == 0, "reset");
        need(q4_feed(e, 0, prompt, np, &greedy, &next, err, sizeof err) == 0, "feed");
        need(q4_save(e, 0, 3, err, sizeof err) == 0, "save");
        for (int round = 0; round < 2; ++round) {
            int32_t* dst = round == 0 ? c : d;
            got = 0;
            dst[got++] = next;
            if (round == 1) need(q4_restore(e, 0, 3, err, sizeof err) == 0, "restore");
            while (got < n) {
                need(q4_decode(e, (const int[]){0}, 1, &greedy, t, &cnt, err, sizeof err) == 0, "decode");
                for (int i = 0; i < cnt && got < n; ++i) dst[got++] = t[i];
            }
        }
        const int ok = memcmp(c, d, n * sizeof(int32_t)) == 0 && memcmp(c, a, n * sizeof(int32_t)) == 0;
        printf("decoded again from a checkpoint: %s\n", ok ? "the same" : "DIFFERENT");
        failures += !ok;
    }
    {
        int32_t ref1[4096], x[2][4096], t[2 * Q4_DECODE_MAX];
        int cnt[2], got[2] = {0, 0};
        decode(e, 1, lp, nl, &greedy, ref1, n);
        for (int s = 0; s < 2; ++s) {
            need(q4_reset(e, s, err, sizeof err) == 0, "reset");
            need(q4_feed(e, s, s ? lp : prompt, s ? nl : np, &greedy, &x[s][got[s]++], err, sizeof err) == 0, "feed");
        }
        while (got[0] < n || got[1] < n) {
            const int ss[2] = {0, 1};
            const q4_sampling qs[2] = {greedy, greedy};
            need(q4_decode(e, ss, 2, qs, t, cnt, err, sizeof err) == 0, "decode");
            for (int s = 0; s < 2; ++s)
                for (int i = 0; i < cnt[s] && got[s] < n; ++i) x[s][got[s]++] = t[s * Q4_DECODE_MAX + i];
        }
        const int ok = memcmp(x[0], a, n * sizeof(int32_t)) == 0 && memcmp(x[1], ref1, n * sizeof(int32_t)) == 0;
        int vram = 0;
        const int cells = q4_session_ctx(e, 1, &vram);
        printf("two sessions decoded together (the second %d tokens in, of %d cells, %d in VRAM): %s\n", nl, cells,
               vram, ok ? "each the same as alone" : "DIFFERENT");
        failures += !ok;
    }
    {
        int32_t t[Q4_DECODE_MAX], next;
        int cnt, got = 0;
        const int half = np / 2;
        need(q4_reset(e, 0, err, sizeof err) == 0, "reset");
        need(q4_feed(e, 0, prompt, half, &greedy, &next, err, sizeof err) == 0, "feed");
        need(q4_save(e, 0, 5, err, sizeof err) == 0, "save");
        need(q4_feed(e, 0, prompt + half, np - half, &greedy, &halves[got++], err, sizeof err) == 0, "feed");
        while (got < n) {
            need(q4_decode(e, (const int[]){0}, 1, &greedy, t, &cnt, err, sizeof err) == 0, "decode");
            for (int i = 0; i < cnt && got < n; ++i) halves[got++] = t[i];
        }
        got = 0;
        need(q4_copy(e, 0, 5, 1, err, sizeof err) == 0, "copy");
        need(q4_feed(e, 1, prompt + half, np - half, &greedy, &c[got++], err, sizeof err) == 0, "feed");
        while (got < n) {
            need(q4_decode(e, (const int[]){1}, 1, &greedy, t, &cnt, err, sizeof err) == 0, "decode");
            for (int i = 0; i < cnt && got < n; ++i) c[got++] = t[i];
        }
        const int ok = memcmp(c, halves, n * sizeof(int32_t)) == 0;
        printf("a session started from another's checkpoint: %s\n", ok ? "the same" : "DIFFERENT");
        failures += !ok;
        need(q4_reset(e, 1, err, sizeof err) == 0, "reset");
    }
    {
        int32_t t[Q4_DECODE_MAX], next;
        int cnt, got = 0, pos = -1;
        const int half = np / 2;
        char path[512];
        const char* dir = getenv("TMPDIR");
        snprintf(path, sizeof path, "%s/q4capi-park", dir != NULL ? dir : "/tmp");
        need(q4_reset(e, 0, err, sizeof err) == 0, "reset");
        need(q4_feed(e, 0, prompt, half, &greedy, &next, err, sizeof err) == 0, "feed");
        need(q4_save(e, 0, 6, err, sizeof err) == 0, "save");
        need(q4_feed(e, 0, prompt + half, 64, &greedy, &next, err, sizeof err) == 0, "feed");
        need(q4_save(e, 0, 7, err, sizeof err) == 0, "save");
        need(q4_park(e, 0, (const int[]){7, 6}, 2, path, err, sizeof err) == 0, "park");
        need(q4_reset(e, 0, err, sizeof err) == 0, "reset");
        need(q4_unpark(e, 1, path, half + 63, NULL, 0, &pos, err, sizeof err) == 0, "unpark");
        need(q4_feed(e, 1, prompt + half, np - half, &greedy, &c[got++], err, sizeof err) == 0, "feed");
        while (got < n) {
            need(q4_decode(e, (const int[]){1}, 1, &greedy, t, &cnt, err, sizeof err) == 0, "decode");
            for (int i = 0; i < cnt && got < n; ++i) c[got++] = t[i];
        }
        const int ok = pos == half && memcmp(c, halves, n * sizeof(int32_t)) == 0;
        printf("a session parked to a file and put in another: %s\n", ok ? "the same" : "DIFFERENT");
        failures += !ok;
        got = 0;
        need(q4_unpark(e, 1, path, half + 64, (const int[]){3, 2}, 2, &pos, err, sizeof err) == 0, "unpark");
        need(pos == half + 64 && q4_restore(e, 1, 2, err, sizeof err) == 0, "back to the earlier checkpoint");
        need(q4_feed(e, 1, prompt + half, np - half, &greedy, &c[got++], err, sizeof err) == 0, "feed");
        while (got < n) {
            need(q4_decode(e, (const int[]){1}, 1, &greedy, t, &cnt, err, sizeof err) == 0, "decode");
            for (int i = 0; i < cnt && got < n; ++i) c[got++] = t[i];
        }
        const int back = memcmp(c, halves, n * sizeof(int32_t)) == 0;
        printf("a parked file's earlier checkpoint, back after a put-in: %s\n", back ? "the same" : "DIFFERENT");
        failures += !back;
        FILE* f = fopen(path, "rb");
        need(f != NULL && fseek(f, 0, SEEK_END) == 0, "open the parked file");
        const long size = ftell(f) / 2;
        char* head = malloc((size_t)size);
        need(head != NULL && fseek(f, 0, SEEK_SET) == 0 && fread(head, 1, (size_t)size, f) == (size_t)size,
             "read the parked file");
        fclose(f);
        f = fopen(path, "wb");
        need(f != NULL && fwrite(head, 1, (size_t)size, f) == (size_t)size, "cut the parked file");
        fclose(f);
        free(head);
        const int cut = q4_unpark(e, 1, path, half, NULL, 0, &pos, err, sizeof err) != 0;
        printf("a cut parked file: %s\n", cut ? err : "ACCEPTED");
        failures += !cut;
        remove(path);
        need(q4_reset(e, 1, err, sizeof err) == 0, "reset");
    }
    {
        static int32_t longer[65536];
        int32_t next;
        for (int i = 0; i < short_ctx + 1; ++i) longer[i] = lp[i % nl];
        need(q4_reset(e, 1, err, sizeof err) == 0, "reset");
        const int ok = q4_feed(e, 1, longer, short_ctx + 1, &greedy, &next, err, sizeof err) != 0;
        printf("a prompt past the short session's cells: %s\n", ok ? err : "ACCEPTED");
        failures += !ok;
        need(q4_reset(e, 1, err, sizeof err) == 0, "reset");
    }
    decode(e, 0, prompt, np, &warm, c, n);
    decode(e, 0, prompt, np, &warm, d, n);
    {
        int differ = 0;
        for (int i = 0; i < n; ++i) differ += a[i] != c[i];
        const int ok = memcmp(c, d, n * sizeof(int32_t)) == 0;
        printf("sampled at temperature 1 twice with one seed: %s (%d of %d tokens differ from greedy)\n",
               ok ? "the same" : "DIFFERENT", differ, n);
        failures += !ok;
    }
    q4_close(e);
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
