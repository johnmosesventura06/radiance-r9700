/* cputail8.h -- the int8 CPU tail (ported from 2.1's cputail.h, branch cpu-tail f33663a7): routed experts that sit in the pinned host pool computed on the CPU at
 * decode, beside the card computing the VRAM-resident ones. Off unless RADIANCE_CPU_TAIL=1. This form
 * serves MoeQ's int8 rotated experts (i8a8h, two parity classes: Qwen3.8-Flash-Next TRUE-Q8 lanes);
 * cputail.h serves the GGUF-block IQ2_XXS / IQ3_XXS experts (DeepSeek-V4.1). A process opens both and
 * each starts its workers only when a layer of its form binds.
 *
 * Per routed layer and rank, for a pass of at most kCt8MaxRows tokens (int8 rotated experts, i8a8h,
 * two parity classes, no protected experts):
 *
 *   ct_post (one block, after the scatter): finds every routed expert whose four table entries all
 *     point into the host pool, rewrites `sorted` and `eoff` in place so those experts' runs are
 *     empty and their rows sit past the live count (eoff[n]), and writes a mailbox in pinned host
 *     memory: the experts' weight pointers, their rows' slots, and the pass's activation rows. The
 *     mailbox number comes from a device counter, so the dispatch's arguments are the same at every
 *     play and the kernel is recorded into the pass's tape like any other.
 *   the card runs the grouped GEMMs over the VRAM experts only (their runs are what is left);
 *   a worker pool per rank (cputail.cpp) sees the number, computes gate_up -> silu*up -> FWHT128 ->
 *     int8 -> down for the tail rows with AVX-512 VNNI, writes bf16 rows to a pinned plane and the
 *     number to the done word;
 *   ct_merge (after the down GEMM): waits for the done word, copies the plane's rows into `edn`.
 * The gather that follows reads `sorted` and `edn`, both permuted consistently.
 *
 * RADIANCE_CPU_TAIL_CHECK=1: the card also computes the tail experts (nothing is permuted) and
 * ct_merge compares the CPU rows with the card's instead of copying them (by-value check).
 *
 * A late CPU never yields wrong rows and never fails a request: the merge waits for the CPU up to a
 * watchdog (RADIANCE_CPU_TAIL_WATCHDOG_MS, default 2000; the CPU normally needs ~0.35 ms), and past
 * it the card recomputes the layer's CPU jobs itself from the mailbox (one block a job, the same
 * arithmetic as the CPU), so the step's output is correct; the late CPU rows are never read. The
 * wait is bounded so a stuck worker cannot hold a kernel past the driver's lockup timeout. After
 * RADIANCE_CPU_TAIL_MAX_TIMEOUTS events (default 3) the merge sets the sticky `dead` word and ct_post
 * hands nothing more to the CPU (pure GPU path, in stream order, recorded passes included). The
 * host logs a WARN per event and an ERR at the switch-off (Ctx::ct8_poll, from the step loop).
 * RADIANCE_CPU_TAIL_TEST_STALL=<layer> makes rank 0's workers sleep 2.5 s once on that layer (after
 * RADIANCE_CPU_TAIL_TEST_STALL_AFTER layers, default 20000) to prove the path.
 */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kCt8MaxRows  = 16;      /* tokens a pass */
constexpr int kCt8MaxSlots = 256;     /* rows * top_k */
constexpr int kCt8MaxNe    = 512;     /* experts a rank's layer */
constexpr int kCt8MaxJobs  = 128;
constexpr int kCt8MaxEmbd  = 4096;
constexpr int kCt8MaxFf    = 1024;    /* widest class slice of an expert on a rank */
constexpr int kCt8MaxPools = 4;
constexpr int kCt8MaxLayers = 128;
/* The largest layer the merge's on-card fallback serves (its LDS tile); ct_post engages only
 * layers within it, so a timeout always has the fallback. */
constexpr int kCt8FbEmbd = 2560;
constexpr int kCt8FbFf   = 384;

struct Ct8Job {
    uint64_t gu, gus, dn, dns;      /* host addresses: codes [N, K] int8, scales [N, K/128] bf16 */
    int32_t  cls, row0, n, pad;     /* parity class; first `edn` row; rows */
};
/* The mailbox, pinned host memory; ct_post writes everything, then `seq`. */
struct Ct8Box {
    Ct8Job    jobs[kCt8MaxJobs];
    int32_t  slot[kCt8MaxSlots];     /* by edn row: the flat (token * top_k + j) slot */
    int32_t  n_jobs, rows, top_k, layer;
    int32_t  n_embd, a_group, check, pad;
    int32_t  wq0, wq1, wmax, pad3;
    alignas(64) int8_t aq[kCt8MaxRows * kCt8MaxEmbd];
    alignas(64) float  as[kCt8MaxRows * kCt8MaxEmbd / 128];
    alignas(64) volatile uint32_t seq;
    uint32_t pad2[15];
};
/* The merge's counts (check mode compares instead of copying). */
struct Ct8Stats {
    unsigned long long timeouts;
    unsigned long long checked_rows;
    double   sum_d2, sum_r2, max_abs;
    uint32_t dead;                  /* sticky: too many timeouts, the tail is off */
    int32_t  err_layer;             /* the layer the last timeout was at */
    uint32_t fallback_jobs;         /* the jobs the card recomputed at the last timeout */
    uint32_t pad;
    unsigned long long wait_ticks;  /* how long the last timed-out merge waited (wall clock) */
};
/* Device control words: the mailbox counter, the rows the merge copies, and the merge's counts. */
struct Ct8Ctl {
    uint32_t ctr;
    int32_t  n_list;
    int32_t  list[kCt8MaxSlots];
    Ct8Stats  st;
    uint32_t dead;                  /* sticky, read by ct_post */
    int32_t  layer;                 /* the layer ct_post last ran for */
    uint32_t verdict_seq, verdict_ok;   /* the merge's block 0 tells the others */
};
struct Ct8Pools {
    uint64_t lo[kCt8MaxPools], hi[kCt8MaxPools];
    int32_t  n;
};

}  /* namespace rad */

extern "C" int rad_ct8_post_launch(int32_t* eoff, int32_t* sorted, int T,
                                  int ne, void* const* map, rad::Ct8Pools pools, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int check, rad::Ct8Box* box, rad::Ct8Ctl* ctl, int layer,
                                  int wq0, int wq1, int wmax, void* stream);
extern "C" int rad_ct8_merge_launch(rad::Ct8Ctl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::Ct8Stats* host_st,
                                   const rad::Ct8Box* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream);
