/* q4.h: the engine's C interface (for the server). One model, up to four sessions; each session reads tokens, then
 * decodes in drafted rounds that sample exactly from the target (the drafts only change the speed). Functions that
 * can fail return 0 on success and -1 with the reason in err (err_len bytes, always terminated). */
#ifndef Q4_H
#define Q4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_engine q4_engine;

typedef struct {
    const char* model;          /* the target GGUF */
    const char* drafter;        /* the DFlash2 pack (NULL: drafts are copies from the session's context only) */
    const char* draft_vocab;    /* the drafter head's token ids (int32; NULL with no drafter) */
    int sessions;               /* 1 to 4 */
    int max_ctx;                /* cells a session */
    int vram_cells;             /* K/V cells a session keeps in VRAM, the rest in pinned host memory (0: all in VRAM) */
    int vram_free_mib;          /* VRAM left free once loaded, by fewer VRAM cells if needed (0: no limit) */
    int expert_vram_mib;        /* VRAM for routed experts, the rest in pinned host memory (0: all in VRAM) */
    const char* expert_profile; /* the expert usage profile that ranks them (NULL: an equal share of each layer) */
    int count_experts;          /* count each layer's experts routed in decode rounds (q4_expert_counts) */
    int prefill_chunks; /* with experts in host memory: prompt chunks read a layer at a time together (0, 1: one) */
    int adapt_experts;  /* with experts in host memory: move the experts decode rounds use most into VRAM */
    int aux_ctx;        /* cells of every session after the first (0: max_ctx), for side requests */
    int cpu_experts;    /* with experts in host memory: CPU threads that multiply them in decode (0: the GPU) */
    int attn_tok;       /* attention a row at a time over its own pools: 1 prompts, 2 decode too (0: the window's) */
} q4_options;

typedef struct {
    float temperature; /* 0: greedy */
    int top_k;         /* 1 to 32 */
    float top_p;       /* (0, 1] */
    uint64_t seed;     /* a session's sampler starts from this at q4_reset (and at its first use) */
} q4_sampling;

q4_engine* q4_open(const q4_options* o, char* err, size_t err_len);
void q4_close(q4_engine* e);
int q4_n_vocab(const q4_engine* e);
int q4_max_ctx(const q4_engine* e);
int q4_session_ctx(const q4_engine* e,
                   int session);       /* the cells a session holds (max_ctx, or aux_ctx after the first) */
int q4_vram_cells(const q4_engine* e); /* the K/V cells a session keeps in VRAM, after vram_free_mib */
int q4_sessions(const q4_engine* e);
/* the cells a session has read */
int q4_position(const q4_engine* e, int session);

/* Session s reads tokens[0..n) after its position and samples the token after them into *next, which is pending: the
 * next q4_decode reads it (a later q4_feed drops it). */
int q4_feed(q4_engine* e, int session, const int32_t* tokens, int n, const q4_sampling* s, int32_t* next, char* err,
            size_t err_len);
/* q4_feed, taking checkpoint ids[i] (as q4_save would there, but with no pending token: read on after restoring it)
 * when the session reaches marks[i] on the way. Up to 8 marks, ascending past the session's position up to its end,
 * each a multiple of 16 tokens on from the position. */
int q4_feed_marked(q4_engine* e, int session, const int32_t* tokens, int n, const int* marks, const int* ids,
                   int nmarks, const q4_sampling* s, int32_t* next, char* err, size_t err_len);
/* The most tokens one session gets from a q4_decode round. */
#define Q4_DECODE_MAX 16

/* One round for each of sessions[0..n): it reads its pending token and the drafts after it (the drafter's, or a copy
 * from the session's own context) in one batched step, and keeps the drafts the sampler accepts plus one sampled token.
 * out[i * Q4_DECODE_MAX ..] gets session i's new tokens, nout[i] their count (1 to Q4_DECODE_MAX); the last of them is
 * the session's new pending token. s[i] samples session i. */
int q4_decode(q4_engine* e, const int* sessions, int n, const q4_sampling* s, int32_t* out, int* nout, char* err,
              size_t err_len);
/* Checkpoint id of a session at its position (its pending token included); restore puts it back there. */
int q4_save(q4_engine* e, int session, int id, char* err, size_t err_len);
int q4_restore(q4_engine* e, int session, int id, char* err, size_t err_len);
/* A session back to position 0, its checkpoints dropped. */
int q4_reset(q4_engine* e, int session, char* err, size_t err_len);
/* With count_experts: how often each (layer, expert) was routed since open, 40 x 256 counts into out (n >= 10240). */
int q4_expert_counts(q4_engine* e, uint64_t* out, size_t n, char* err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif
