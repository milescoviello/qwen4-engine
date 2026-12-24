/* Calls that can fail return 0, or -1 with the reason in err (always terminated). One thread at a time calls into an
 * engine, between its steps. */
#ifndef Q4_H
#define Q4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_engine q4_engine;

typedef struct {
    const char* model;
    const char* drafter; /* NULL: drafts are copies from the session's context only */
    const char* draft_vocab;
    int sessions;
    int max_ctx;
    int vram_cells;             /* 0: every cell */
    int vram_free_mib;          /* 0: no limit */
    int aux_ctx;                /* 0: every session is max_ctx */
    int aux_vram;               /* 0: no limit */
    int resizable;              /* needs vram_free_mib; q4_layout sizes the sessions */
    int expert_vram_mib;        /* 0: every routed expert */
    const char* expert_profile; /* NULL: an equal share of each layer in VRAM */
    int prefill_chunks;         /* this and the next two act only with expert_vram_mib set */
    int adapt_experts;
    int cpu_experts;
    int row_attention;
} q4_options;

typedef struct {
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    uint64_t seed;
    int32_t think_end; /* -1: no loop guard */
    int32_t think_begin;
    int32_t filler[8];
    int32_t n_filler;
    /* a stop token drawn or kept stays pending, nothing after it read: the checkpoint after a reply is where the next
     * prompt goes on */
    int32_t stop[2];
    int32_t n_stop;
} q4_sampling;

q4_engine* q4_open(const q4_options* o, char* err, size_t err_len);
void q4_close(q4_engine* e);
int q4_n_vocab(const q4_engine* e);
int q4_max_ctx(const q4_engine* e);
/* an engine that streams its experts once a call reads a prompt fastest in large calls */
int q4_prompt_chunk(const q4_engine* e);
int q4_vram_cells(const q4_engine* e);
int q4_session_ctx(const q4_engine* e, int session, int* vram);
int64_t q4_cell_host_bytes(const q4_engine* e);
int q4_expert_hits(const q4_engine* e, uint32_t* out, int cap);
int q4_experts_per_layer(const q4_engine* e);
/* 0 VRAM, 1 VRAM with a copy in host RAM, 2 host RAM, 3 only the model file */
int q4_expert_tiers(const q4_engine* e, uint8_t* out, int cap);
int64_t q4_expert_bytes(const q4_engine* e);
/* out[3]: from VRAM, host RAM, the model file; -1 when every expert is in VRAM */
int q4_expert_lookups(const q4_engine* e, uint64_t* out);
int q4_vram_info(int* free_mib, int* total_mib);
int64_t q4_disk_free(const char* path);
int q4_sessions(const q4_engine* e);
int q4_position(const q4_engine* e, int session);
int q4_loop_closed(const q4_engine* e, int session);

int q4_feed(q4_engine* e, int session, const int32_t* tokens, int n, const q4_sampling* s, int32_t* next, char* err,
            size_t err_len);
#define Q4_DECODE_MAX 16

/* the drafts change only the speed: every token follows the target's own distribution. The last of a session's new
 * tokens is its pending one, which the next round reads (a q4_feed drops it). */
int q4_decode(q4_engine* e, const int* sessions, int n, const q4_sampling* s, int32_t* out, int* nout, char* err,
              size_t err_len);
int q4_save(q4_engine* e, int session, int id, char* err, size_t err_len);
int q4_restore(q4_engine* e, int session, int id, char* err, size_t err_len);
/* cells[s] 0 closes session s; a session may not have read past its new size */
int q4_layout(q4_engine* e, const int* cells, const int* hot, char* err, size_t err_len);
/* dst's own checkpoints are dropped */
int q4_copy(q4_engine* e, int src, int id, int dst, char* err, size_t err_len);
int q4_park(q4_engine* e, int session, const int* ids, int n, const char* path, char* err, size_t err_len);
/* ids[i] names the file's i-th checkpoint in the session, -1 leaves it out; the session's own are dropped */
int q4_unpark(q4_engine* e, int session, const char* path, int upto, const int* ids, int n, int* position, char* err,
              size_t err_len);
int q4_reset(q4_engine* e, int session, char* err, size_t err_len);
int q4_wait(q4_engine* e, char* err, size_t err_len);
int q4_has_vision(const q4_engine* e);
/* q4_restore, q4_reset and q4_unpark drop the rows no feed has read; h and w are multiples of 28 up to 1540 */
int q4_image(q4_engine* e, int session, const float* pixels, int h, int w, int skip, char* err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif
