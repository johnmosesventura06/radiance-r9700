/* cputail_state.h -- the CPU tail's host state: one CtState a rank (Ctx::ct_), and the worker pool
 * the process's ranks share (cputail.cpp). See cputail.h. */
#pragma once
#include "cputail.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>

namespace rad {

/* A routed layer as the tail knows it: its expert width and SwiGLU, and whether its map is bound. */
struct CtLayer {
    int64_t n_ff = 0;
    float   limit = 0.f;
    int     step = 0;
    int     ty_gu = kCtTyIq3, ty_dn = kCtTyIq3;   /* the projections' weight types */
    bool    bound = false;
    bool    seen = false;
};

/* One rank's layer as the pool works it, written by the worker that lays it out (ct_layout) while
 * `free` is false; stable until the last item finishes. Items [0, n_gu) are gate_up chunks: kCtGuCols
 * columns of one job's gate and up rows each, which also apply the SwiGLU to their columns; items
 * [n_gu, n_items) are down chunks of kCtDnRows output rows, which wait for their job's gate_up. */
struct CtWork {
    uint32_t seq = 0;
    int      n_jobs = 0, rows = 0, top_k = 0, layer = 0, n_embd = 0, n_ff = 0, step = 0;
    int      ty_gu = kCtTyIq3, ty_dn = kCtTyIq3;
    float    limit = 0.f;
    int      n_gu = 0, n_items = 0;
    CtJob    jobs[kCtMaxJobs];
    int32_t  slot[kCtMaxSlots];
    int32_t  gu0[kCtMaxJobs + 1], dn0[kCtMaxJobs + 1];
    std::atomic<int32_t>  gu_left[kCtMaxJobs];
    std::atomic<uint32_t> ready[kCtMaxJobs];    /* == seq once the job's down input is written */
    uint64_t t0_ns = 0;
    int64_t  bytes = 0;
    int      n_rows = 0;
};

struct CtState {
    int      rank = 0;
    int      cap = kCtMaxJobs;
    int      check = 0;
    CtPools  pools{};
    /* Pinned host memory (same address on the card). */
    CtBox*    box = nullptr;
    uint32_t* done = nullptr;          /* its own 64-byte line */
    uint16_t* plane = nullptr;         /* [kCtMaxSlots][kCtMaxEmbd] bf16, by `sorted` row */
    void**    maps = nullptr;          /* [kCtMaxLayers][kCtMaxNe][2]: table entry addresses */
    CtStats*  hst = nullptr;
    /* Device. */
    CtCtl*    ctl = nullptr;
    float*    fb = nullptr;            /* the merge fallback's gate_up rows */
    std::vector<CtLayer> layers;
    /* The down input: [kCtMaxSlots][kCtMaxFf] bf16, by `sorted` row. */
    std::vector<uint16_t> eff;
    bool     started = false;           /* workers spawned (at the first bound layer) */

    /* ---- the pool's side. `free`: no layer in progress, a new mailbox may be laid out. */
    alignas(64) std::atomic<uint32_t> taken{ 0 };      /* the last mailbox laid out */
    std::atomic<int>      free{ 1 };
    std::atomic<int>      laying{ 0 };
    alignas(64) std::atomic<uint64_t> claim{ 0 };      /* (seq << 32) | (items << 16) | next item */
    std::atomic<uint32_t> work_seq{ 0 };
    alignas(64) std::atomic<int32_t>  left{ 0 };       /* items not yet finished */
    alignas(64) std::atomic<int>      refs{ 0 };       /* workers inside this rank's work */
    std::atomic<int>      stop{ 0 };                   /* its home workers leave */
    CtWork   w;

    /* Set by the step loop's idle branch (Ctx::ct_idle: nothing issued, everything collected, so no
     * mailbox can come), cleared by every step issued (Ctx::ct_kick). The pool sleeps only after
     * every rank has been idle for the pool's idle_ns: a time since the last host event is no proof,
     * because the card can run queued work (a long prefill chunk) far past it. */
    std::atomic<int>      eng_idle{ 1 };
    std::atomic<uint64_t> idle_since_ns{ 0 };

    /* The merge's watchdog (wall-clock ticks, 100 MHz) and the events before the tail switches off;
     * the events the host has reported. */
    unsigned long long limit = 200000000ull;
    int      max_timeouts = 3;
    unsigned long long told_timeouts = 0;
    bool     dead_told = false;
    int      stall_layer = -1;
    uint64_t stall_after = 20000;
    bool     stalled = false;

    /* Counters, by the worker finishing a layer (one at a time a rank). */
    uint64_t n_layers = 0, n_jobs_tot = 0, n_rows_tot = 0, bytes_tot = 0, busy_ns = 0;
    uint64_t items_tot = 0;
    std::atomic<uint64_t> items_helped{ 0 };          /* items another rank's workers did */
    std::chrono::steady_clock::time_point last_log{};
};

}  /* namespace rad */
