/* cputail.h -- the CPU tail: routed experts that sit in the pinned host pool computed on the CPU at
 * decode, beside the card computing the VRAM-resident ones. Off unless RADIANCE_CPU_TAIL=1.
 *
 * This form serves the GGUF-block MoE path (MoeQ with expert_ggml, `moe_gemm_ggml`): whole
 * experts a rank (expert parallel), IQ3_XXS or IQ2_XXS gate_up and down, bf16 activations, a clamped SwiGLU
 * between them (DeepSeek-V4.1-Flash at TP2). The 2.1 tail served int8 rotated experts (format 10).
 *
 * Per routed layer and rank, for a pass of at most kCtMaxRows tokens:
 *
 *   Ctx::ct_post (host, at issue) first brings the layer's two weight tables up to date (the
 *     refresh the GEMMs' own issue would do later, recorded the same way on a tape), so the card's
 *     table entries are the mover's current residency. Then:
 *   ct_post (one block, after the scatter, before the layer's first expert op and so before the
 *     file stager's trigger): finds every routed expert whose two table entries point into the
 *     host pool, marks its rows of `sorted` dead (-1: the decode GEMM gg_md_kernel skips a dead row
 *     and writes it zeros), and writes a mailbox in pinned host memory: the experts' weight
 *     pointers, their rows and slots, and the pass's activation rows. The mailbox number comes from
 *     a device counter, so the dispatch's arguments are the same at every play and the kernel is
 *     recorded into the pass's tape like any other. Rows stay where the scatter put them.
 *   the card runs the layer (file stager trigger, grouped GEMMs, SwiGLU) over the other experts;
 *   the worker pool (cputail.cpp, one for the process) sees the number, computes gate_up -> SwiGLU
 *     -> down for the mailbox's jobs with AVX-512 BF16 (ct_iq3.h, ct_iq2.h), writes bf16 rows to a pinned
 *     plane and the number to the done word. Under RADIANCE_CPU_TAIL_SHARE (default 1) any worker
 *     takes any rank's work, so a layer whose pool experts fall on one rank is computed by the whole
 *     socket and the two ranks' tails end together;
 *   ct_merge (after the down GEMM): waits for the done word, copies the plane's rows into `edn` and
 *     restores `sorted`. The gather that follows sees what the card alone would have written.
 *
 * RADIANCE_CPU_TAIL_CHECK=1: the card also computes the tail experts (nothing is marked) and
 * ct_merge compares the CPU rows with the card's instead of copying them (by-value check: rel l2
 * over all rows, and the worst single row).
 *
 * A late CPU never yields wrong rows and never fails a request: the merge waits for the CPU up to a
 * watchdog (RADIANCE_CPU_TAIL_WATCHDOG_MS, default 2000; the CPU normally needs well under 1 ms),
 * and past it the card recomputes the layer's CPU jobs itself from the mailbox (one block a job,
 * the same arithmetic as gg_md_kernel), so the step's output is correct; the late CPU rows are
 * never read. After RADIANCE_CPU_TAIL_MAX_TIMEOUTS events (default 3) the merge sets the sticky
 * `dead` word and ct_post hands nothing more to the CPU; one rank switching off switches every rank
 * off (ct_poll). RADIANCE_CPU_TAIL_TEST_STALL=<layer> makes the pool sleep 2.5 s once on rank 0's
 * work at that layer (after RADIANCE_CPU_TAIL_TEST_STALL_AFTER layers, default 20000).
 */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kCtMaxRows   = 8;       /* tokens a pass */
constexpr int kCtMaxSlots  = 64;      /* rows * top_k */
constexpr int kCtMaxNe     = 512;     /* experts a rank's layer */
constexpr int kCtMaxJobs   = 64;
constexpr int kCtMaxEmbd   = 8192;
constexpr int kCtMaxFf     = 4096;    /* an expert's intermediate width */
constexpr int kCtMaxPools  = 4;
constexpr int kCtMaxLayers = 128;
constexpr int kCtMaxRanks  = 8;
/* A projection's weight type (RadCpuTail::wtype_gu / wtype_dn). */
constexpr int kCtTyIq3     = 0;       /* IQ3_XXS, 98-byte blocks */
constexpr int kCtTyIq2     = 1;       /* IQ2_XXS, 66-byte blocks */

struct CtJob {
    uint64_t gu, dn;                /* host addresses: IQ3_XXS / IQ2_XXS rows, gate_up [2 n_ff, n_embd], down [n_embd, n_ff] */
    int32_t  row0, n;               /* its first `sorted` row; rows */
};
/* The mailbox, pinned host memory; ct_post writes everything, then `seq`. */
struct CtBox {
    CtJob    jobs[kCtMaxJobs];
    int32_t  slot[kCtMaxSlots];     /* by `sorted` row: the flat (token * top_k + j) slot it held */
    int32_t  n_jobs, rows, top_k, layer;
    int32_t  n_embd, check, pad[2];
    alignas(64) uint16_t x[kCtMaxRows * kCtMaxEmbd];   /* the pass's activation rows, bf16 */
    alignas(64) volatile uint32_t seq;
    uint32_t pad2[15];
};
/* The merge's counts (check mode compares instead of copying). */
struct CtStats {
    unsigned long long timeouts;
    unsigned long long checked_rows;
    double   sum_d2, sum_r2, max_abs, max_row_rel;
    uint32_t dead;                  /* sticky: too many timeouts, the tail is off */
    int32_t  err_layer;             /* the layer the last timeout was at */
    uint32_t fallback_jobs;         /* the jobs the card recomputed at the last timeout */
    uint32_t pad;
    unsigned long long wait_ticks;  /* how long the last timed-out merge waited (wall clock) */
};
/* Device control words: the mailbox counter, the rows the merge copies, the merge's counts, and
 * the IQ3_XXS and IQ2_XXS grids the fallback decodes with (uploaded at open). */
struct CtCtl {
    uint32_t ctr;
    int32_t  n_list;
    int32_t  list[kCtMaxSlots];
    CtStats  st;
    uint32_t dead;                  /* sticky, read by ct_post */
    int32_t  layer;                 /* the layer ct_post last ran for */
    uint32_t verdict_seq, verdict_ok;   /* the merge's block 0 tells the others */
    uint32_t grid[256];             /* lq::ggml::iq3xxs_grid */
    uint64_t grid2[256];            /* lq::ggml::iq2xxs_grid */
};
struct CtPools {
    uint64_t lo[kCtMaxPools], hi[kCtMaxPools];
    int32_t  n;
};

/* The worker pool on the host alone, for tests (cputail.cpp). */
int ct_pool_selftest(int n_ranks, int n_layers, int nthr, int share, int burst, int idle_ms,
                     int64_t* layers_done, uint64_t* sleeps, int ty = kCtTyIq3);

}  /* namespace rad */

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int T, int ne, void* const* map,
                                  rad::CtPools pools, const uint16_t* x, int rows, int n_embd,
                                  int top_k, int cap, int check, rad::CtBox* box, rad::CtCtl* ctl,
                                  int layer, void* stream);
extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int32_t* sorted, int n_embd, int check,
                                   rad::CtStats* host_st, const rad::CtBox* box, float* fb,
                                   unsigned long long limit, int max_timeouts, int n_ff,
                                   float swiglu_limit, int swiglu_step, int wty, void* stream);
