/* cputail_state.h -- the CPU tail's host state, held by the Ctx (Ctx::ct8_). See cputail.h. */
#pragma once
#include "cputail8.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace rad {

/* A routed layer as the tail knows it: its class widths and whether its map is bound. */
struct Ct8Layer {
    std::vector<int32_t> slots;       /* the weight tables its four parts live in */
    int64_t wq[2] = { 0, 0 };
    int64_t wmax = 0;
    bool    bound = false;
    bool    seen = false;
};

struct Ct8State {
    int      rank = 0;
    int      nthr = 0;
    int      cap = kCt8MaxJobs;
    int      check = 0;
    Ct8Pools  pools{};
    /* Pinned host memory (same address on the card). */
    Ct8Box*    box = nullptr;
    uint32_t* done = nullptr;          /* its own 64-byte line */
    uint16_t* plane = nullptr;         /* [kCt8MaxSlots][kCt8MaxEmbd] bf16, by edn row */
    void**    maps = nullptr;          /* [kCt8MaxLayers][kCt8MaxNe][4]: table entry addresses */
    Ct8Stats*  hst = nullptr;
    /* Device. */
    Ct8Ctl*    ctl = nullptr;
    float*    fb = nullptr;            /* the merge fallback's gate_up rows */
    std::vector<Ct8Layer> layers;

    /* The workers. Thread 0 waits for the mailbox and lays out the work; all of them run it. */
    std::vector<std::thread> thr;
    bool     started = false;          /* workers spawned (at the first bound layer) */
    std::atomic<bool>        stop{ false };
    alignas(64) std::atomic<uint32_t> go{ 0 };
    /* Idle blocking: thread 0 polls the mailbox only while steps are being issued (Ctx::ct8_kick);
     * past `idle_ns` without a step it sleeps on the `kick` futex, and the helpers past `idle_ns`
     * without work sleep on `go`'s. */
    alignas(64) std::atomic<uint32_t> kick{ 0 };
    alignas(64) std::atomic<uint64_t> last_kick_ns{ 0 };
    std::atomic<int>      t0_sleeping{ 0 };
    /* Set by the step loop's idle branch (Ctx::ct8_idle: nothing issued, everything collected, so no
     * mailbox can come), cleared by every step issued (Ctx::ct8_kick). Thread 0 sleeps only after
     * the engine has been idle for idle_ns: a time since the last host event is no proof, because
     * the card can run queued work (a long prefill chunk) far past it. */
    std::atomic<int>      eng_idle{ 1 };
    std::atomic<uint64_t> idle_since_ns{ 0 };
    std::atomic<int>      sleepers{ 0 };
    std::atomic<uint64_t> last_go_ns{ 0 };
    uint64_t idle_ns = 50000000ull;
    /* RADIANCE_CPU_TAIL_TEST_STALL: one 1.5 s stall of rank 0's workers on this layer. */
    int      stall_layer = -1;
    uint64_t stall_after = 20000;
    bool     stalled = false;
    bool     dead_told = false;
    /* The merge's watchdog (wall-clock ticks, 100 MHz) and the events before the tail switches off;
     * the events the host has reported. */
    unsigned long long limit = 200000000ull;
    int      max_timeouts = 3;
    unsigned long long told_timeouts = 0;
    /* Thread 0's futex sleeps, and those it left with a mailbox already waiting (a late wake). */
    uint64_t t0_sleeps = 0, t0_late = 0;
    alignas(64) std::atomic<uint64_t> bar{ 0 };
    alignas(64) std::atomic<uint64_t> items[3] = {};
    uint64_t base[3] = { 0, 0, 0 };
    int      n_items[3] = { 0, 0, 0 };

    /* The layer being worked (written by thread 0 before `go`). */
    int      n_jobs = 0, rows = 0, top_k = 0, layer = 0, n_embd = 0, a_group = 128;
    int64_t  wq[2] = { 0, 0 }, wmax = 0;
    Ct8Job    jobs[kCt8MaxJobs];
    int32_t  job_ti[kCt8MaxJobs + 1];      /* first tail index of each job */
    int32_t  item0[3][kCt8MaxJobs + 1];    /* first item of each job, per phase */
    int32_t  ti_tok[kCt8MaxSlots], ti_row[kCt8MaxSlots], ti_job[kCt8MaxSlots];
    int      n_tail = 0;

    /* Scratch: the pass's activation rows prepared for VNNI, the gate_up output, the down input. */
    std::vector<uint8_t>  a_abs;       /* [kCt8MaxRows][kCt8MaxEmbd] */
    std::vector<uint64_t> a_neg;       /* [kCt8MaxRows][kCt8MaxEmbd / 64] */
    std::vector<float>    a_sc;        /* [kCt8MaxRows][kCt8MaxEmbd / 128] */
    std::vector<float>    gbuf;        /* [kCt8MaxSlots][2 * kCt8MaxFf] */
    std::vector<uint8_t>  q_abs;       /* [kCt8MaxSlots][kCt8MaxFf] */
    std::vector<uint64_t> q_neg;       /* [kCt8MaxSlots][kCt8MaxFf / 64] */
    std::vector<float>    q_sc;        /* [kCt8MaxSlots][kCt8MaxFf / 128] */

    /* Counters, thread 0's. */
    uint64_t n_layers = 0, n_jobs_tot = 0, n_rows_tot = 0, bytes_tot = 0;
    double   busy_us = 0;
    uint64_t last_timeouts = 0;
    std::chrono::steady_clock::time_point last_log{};
};

}  /* namespace rad */
