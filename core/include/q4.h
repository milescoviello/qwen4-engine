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
    const char* model;       /* the target GGUF */
    const char* drafter;     /* the DFlash2 pack */
    const char* draft_vocab; /* the drafter head's token ids (int32) */
    int sessions;            /* 1 to 4 */
    int max_ctx;             /* cells a session */
    int vram_cells;          /* K/V cells a session keeps in VRAM, the rest in pinned host memory (0: all in VRAM) */
    int vram_free_mib;       /* VRAM left free once loaded, by fewer VRAM cells if needed (0: no limit) */
    int aux_ctx;             /* above 0: the cells of each session after the first (short sessions for side requests) */
    int aux_vram;            /* above 0: the most K/V cells each of those keeps in VRAM */
    int resizable;           /* nonzero: sessions sized by q4_layout, each up to max_ctx (needs vram_free_mib) */
} q4_options;

typedef struct {
    float temperature;   /* 0: greedy */
    int top_k;           /* 1 to 32 */
    float top_p;         /* (0, 1] */
    float min_p;         /* keep tokens with probability >= min_p x the top token's (0: off); Mistral's sampler */
    uint64_t seed;       /* a session's sampler starts from this at q4_reset (and at its first use) */
    int32_t think_end;   /* the token that ends a reply's reasoning: until it, the reasoning is kept from going round a
                            loop of its own text or an earlier reply's reasoning (the loop guard); -1: no guard */
    int32_t think_begin; /* the token that opens a reasoning, to find the earlier replies' */
    int32_t filler[8];   /* filler tokens ("Hmm"): with the guard, a reply's reasoning holds at most four of them in its
                            last 64 tokens, past that they are no candidates */
    int32_t n_filler;    /* how many of filler (0 to 8; 0: no cap) */
    int32_t stop[2];     /* tokens that end a reply: one drawn or kept becomes the session's pending token and nothing
                            after it is read, so a checkpoint after the reply is where the next prompt goes on */
    int32_t n_stop;      /* how many of stop (0 to 2; 0: none) */
} q4_sampling;

q4_engine* q4_open(const q4_options* o, char* err, size_t err_len);
void q4_close(q4_engine* e);
int q4_n_vocab(const q4_engine* e);
int q4_max_ctx(const q4_engine* e);
/* the prompt tokens one q4_feed should take: what a session reads between two rounds (an engine that streams its
   experts once a call reads a prompt fastest in large calls) */
int q4_prompt_chunk(const q4_engine* e);
int q4_vram_cells(const q4_engine* e); /* the K/V cells the first session keeps in VRAM, after vram_free_mib */
/* session s: the cells it holds, and in *vram how many of them it keeps in VRAM; -1 for no such session */
int q4_session_ctx(const q4_engine* e, int session, int* vram);
/* the pinned host bytes one K/V cell takes over the attention layers (the copy a cell past the VRAM ring lives in) */
int64_t q4_cell_host_bytes(const q4_engine* e);
/* Tokens routed to each expert, [layer][q4_experts_per_layer], since load (Mistral 5: counted on from its hits file):
   up to cap counters into out; returns how many there are (-1 on a CUDA error). Call between steps, from the thread
   that runs them. */
int q4_expert_hits(const q4_engine* e, uint32_t* out, int cap);
/* the routed experts of a layer: the length of a layer's row in q4_expert_hits and q4_expert_tiers */
int q4_experts_per_layer(const q4_engine* e);
/* Where each expert is now, in q4_expert_hits' order: 0 VRAM, 1 VRAM with a copy in host RAM, 2 host RAM, 3 only the
   model file; up to cap into out; returns how many there are (-1 on failure). Call between steps, from the thread that
   runs them. */
int q4_expert_tiers(const q4_engine* e, uint8_t* out, int cap);
/* the bytes one routed expert takes; -1 when the engine does not report it */
int64_t q4_expert_bytes(const q4_engine* e);
/* Expert lookups since load: out[0] served from VRAM, out[1] from host RAM, out[2] read from the model file; 0, or -1
   when the engine keeps every expert in VRAM and does not count them. Call between steps. */
int q4_expert_lookups(const q4_engine* e, uint64_t* out);
/* free and total VRAM of the device in MiB; 0, or -1 on a CUDA error */
int q4_vram_info(int* free_mib, int* total_mib);
/* Bytes free to an unprivileged writer on the filesystem that holds path; -1 when it cannot be read. */
int64_t q4_disk_free(const char* path);
int q4_sessions(const q4_engine* e);
/* the cells a session has read */
int q4_position(const q4_engine* e, int session);
/* 1 when the loop guard ended the session's current reply's reasoning, stuck in a loop (q4_sampling.think_end). */
int q4_loop_closed(const q4_engine* e, int session);

/* Session s reads tokens[0..n) after its position and samples the token after them into *next, which is pending: the
 * next q4_decode reads it (a later q4_feed drops it). */
int q4_feed(q4_engine* e, int session, const int32_t* tokens, int n, const q4_sampling* s, int32_t* next, char* err,
            size_t err_len);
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
/* With q4_options.resizable: session s holds up to cells[s] cells from now on (0: closed and reset), and the VRAM K/V
 * goes to the sessions with hot[s] nonzero, as evenly as their sizes allow; a session keeps what it read and may not
 * have read past its new size. Between rounds; costs a copy of the sessions' newest cells into VRAM. */
int q4_layout(q4_engine* e, const int* cells, const int* hot, char* err, size_t err_len);
/* Session dst as if it had read what session src read up to src's checkpoint id (dst's checkpoints dropped): a prompt
 * that starts like another session's reads only the rest. */
int q4_copy(q4_engine* e, int src, int id, int dst, char* err, size_t err_len);
/* Checkpoints ids[0 .. n) (1 to 8) of a session to the file at path: the tokens to the furthest, each one's states, the
 * cells and pooled keys (about 6 KB a cell). q4_unpark puts such a file in a session as that session was at its
 * furthest checkpoint to position upto (the session's own checkpoints dropped; it reads on from there), that position
 * to *position, and the file's checkpoints to there the session's again: the file's i-th as ids[i] (n = 0: none; or n
 * the file's count, -1 to leave one out). */
int q4_park(q4_engine* e, int session, const int* ids, int n, const char* path, char* err, size_t err_len);
int q4_unpark(q4_engine* e, int session, const char* path, int upto, const int* ids, int n, int* position, char* err,
              size_t err_len);
/* A session back to position 0, its checkpoints dropped. */
int q4_reset(q4_engine* e, int session, char* err, size_t err_len);
/* Waits until the engine's queued GPU work (a prompt chunk q4_feed left running) is done. */
int q4_wait(q4_engine* e, char* err, size_t err_len);
/* 1 when the engine reads images (its model has a vision encoder), else 0. */
int q4_has_vision(const q4_engine* e);
/* Encodes an image for the session's next q4_feed calls: pixels 3 x h x w floats as the model's preprocessor leaves
 * them, h and w multiples of 28 up to 1540; its rows from `skip` on are kept (the image tokens before them were read).
 * The feeds read image tokens (negative ids) in order, one row each; q4_restore, q4_reset and q4_unpark drop the rows
 * not read. The encoder is on the card only during the call. Returns the rows kept, or -1 (no vision, a bad size). */
int q4_image(q4_engine* e, int session, const float* pixels, int h, int w, int skip, char* err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif
