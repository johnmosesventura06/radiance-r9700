/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "ct_iq2.h"
#include "ct_iq3.h"
#include "rad_internal.h"

#include "lq_ggml_port.h"   /* lq::ggml::iq3xxs_grid / iq2xxs_grid, uploaded for the merge's fallback */

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <x86intrin.h>   // Clang keeps MONITORX/MWAITX here, not in immintrin.h
#include <linux/futex.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int, int, void* const*, rad::CtPools,
                                  const uint16_t*, int, int, int, int, int, rad::CtBox*,
                                  rad::CtCtl*, int, void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint16_t*, uint16_t*,
                                   int32_t*, int, int, rad::CtStats*, const rad::CtBox*, float*,
                                   unsigned long long, int, int, float, int, int, void*) {
    return -1;
}
#endif

namespace rad {

namespace {

constexpr int kCtGuCols = 64;    /* gate_up item: this many columns of the gate and of the up rows */
constexpr int kCtDnRows = 256;   /* down item: this many output rows */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4.6 us) */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

uint64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

inline float bf16f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float bfr(float f) { return bf16f(f2bf(f)); }

/* A projection's block bytes and its rows kernel, by weight type (kCtTyIq3 / kCtTyIq2). */
inline int64_t ct_bb(int ty) { return ty == kCtTyIq2 ? kCtIq2BlockBytes : kCtIq3BlockBytes; }
inline void ct_rows(int ty, const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                    const uint16_t* const* x, int R, float* y, int64_t y_ld) {
    if (ty == kCtTyIq2) ct_iq2_rows(W, ld, K, n0, n1, x, R, y, y_ld);
    else ct_iq3_rows(W, ld, K, n0, n1, x, R, y, y_ld);
}

/* swiglu_clamped_kernel / swiglu_step_kernel (r4d_glm.hip) and silu_mul, on bf16 inputs. */
inline float swiglu(float g, float u, float lim, int step) {
    if (lim > 0.f) {
        u = std::fmin(std::fmax(u, -lim), lim);
        if (step) return std::fmin(g / (1.0f + std::exp(-g)), lim) * u;
        g = std::fmin(g, lim);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

bool in_pools(uint64_t p, const CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

/* ---------------------------------------------------------------- the process's worker pool */

struct CtPool {
    std::mutex mu;
    std::atomic<CtState*> rank[kCtMaxRanks] = {};
    std::vector<std::thread> thr[kCtMaxRanks];
    int      nthr = 7;
    int      share = 1;
    uint64_t idle_ns = 50000000ull;
    alignas(64) std::atomic<uint32_t> kick{ 0 };
    std::atomic<int> sleepers{ 0 };
    std::atomic<uint64_t> sleeps{ 0 }, late{ 0 };
};
CtPool& pool() {
    static CtPool p;
    return p;
}

/* Every registered rank idle (Ctx::ct_idle) for idle_ns: no mailbox can come. */
bool all_idle(CtPool& P) {
    const uint64_t t = now_ns();
    bool any = false;
    for (int r = 0; r < kCtMaxRanks; ++r) {
        CtState* s = P.rank[r].load(std::memory_order_acquire);
        if (!s) continue;
        any = true;
        if (!s->eng_idle.load() || t - s->idle_since_ns.load() < P.idle_ns) return false;
    }
    return any;
}

/* Lays out rank s's new mailbox, when its last layer is finished and the box holds a new one. */
bool ct_layout(CtState& s) {
    if (!s.free.load(std::memory_order_acquire)) return false;
    volatile CtBox* b = s.box;
    const uint32_t seq = b->seq;
    if (seq == s.taken.load(std::memory_order_relaxed)) return false;
    int z = 0;
    if (!s.laying.compare_exchange_strong(z, 1)) return false;
    if (!s.free.load(std::memory_order_acquire) || b->seq == s.taken.load()) {
        s.laying.store(0);
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t q = b->seq;
    CtWork& w = s.w;
    w.seq = q;
    w.t0_ns = now_ns();
    w.rows = std::clamp((int)b->rows, 1, kCtMaxRows);
    w.top_k = std::max(1, (int)b->top_k);
    w.layer = std::clamp((int)b->layer, 0, kCtMaxLayers - 1);
    w.n_embd = (int)b->n_embd;
    const CtLayer& L = s.layers[(size_t)w.layer];
    w.n_ff = (int)L.n_ff;
    w.limit = L.limit;
    w.step = L.step;
    w.ty_gu = L.ty_gu;
    w.ty_dn = L.ty_dn;
    const int nj = std::clamp((int)b->n_jobs, 0, kCtMaxJobs);
    const bool geom = w.n_embd > 0 && w.n_embd % kCtIq3Block == 0 && w.n_embd <= kCtMaxEmbd &&
                      w.n_ff > 0 && w.n_ff % kCtIq3Block == 0 && w.n_ff <= kCtMaxFf;
    std::memcpy(w.slot, (const void*)b->slot, sizeof w.slot);
    int n = 0, gu = 0, dn = 0, rows = 0;
    int64_t bytes = 0;
    const int64_t ldg = (int64_t)w.n_embd / kCtIq3Block * ct_bb(w.ty_gu);
    const int64_t ldd = (int64_t)w.n_ff / kCtIq3Block * ct_bb(w.ty_dn);
    for (int j = 0; geom && j < nj; ++j) {
        CtJob jb;
        std::memcpy(&jb, (const void*)&b->jobs[j], sizeof jb);
        /* A box the card rewrote under a late pool (after a merge timed out) can be torn; such a
         * layer's rows are never read, but nothing may leave the pool's memory. */
        if (jb.n <= 0 || jb.n > kCtMaxRows || jb.row0 < 0 || jb.row0 + jb.n > kCtMaxSlots ||
            !in_pools(jb.gu, s.pools) || !in_pools(jb.dn, s.pools))
            continue;
        bool ok = true;
        for (int i = 0; i < jb.n; ++i) {
            const int sl = w.slot[jb.row0 + i];
            if (sl < 0 || sl / w.top_k >= w.rows) ok = false;
        }
        if (!ok) continue;
        w.jobs[n] = jb;
        w.gu0[n] = gu;
        w.dn0[n] = dn;
        gu += (w.n_ff + kCtGuCols - 1) / kCtGuCols;
        dn += (w.n_embd + kCtDnRows - 1) / kCtDnRows;
        w.gu_left[n].store((w.n_ff + kCtGuCols - 1) / kCtGuCols, std::memory_order_relaxed);
        w.ready[n].store(0, std::memory_order_relaxed);
        bytes += 2 * (int64_t)w.n_ff * ldg + (int64_t)w.n_embd * ldd;
        rows += jb.n;
        ++n;
    }
    w.gu0[n] = gu;
    w.dn0[n] = dn;
    w.n_jobs = n;
    w.n_gu = gu;
    w.n_items = gu + dn;
    w.bytes = bytes;
    w.n_rows = rows;
    s.taken.store(q, std::memory_order_relaxed);
    /* The test hook: one late answer, which the merge must survive. */
    if (s.stall_layer >= 0 && !s.stalled && s.rank == 0 && w.layer == s.stall_layer &&
        s.n_layers >= s.stall_after) {
        s.stalled = true;
        RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                 "sleep 2500 ms at layer %d, mailbox %u", s.rank, w.layer, q);
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    }
    if (w.n_items == 0) {
        /* Nothing usable (a torn box): answer at once, the merge copies what the plane holds. */
        _mm_sfence();
        __atomic_store_n(s.done, q, __ATOMIC_RELEASE);
        s.laying.store(0);
        return true;
    }
    s.free.store(0, std::memory_order_relaxed);
    s.left.store(w.n_items, std::memory_order_relaxed);
    /* The claim word carries its layer's item count, so a claim can never land on another
     * layer's items: a worker holding a stale word fails its exchange. */
    s.claim.store(((uint64_t)q << 32) | ((uint64_t)w.n_items << 16), std::memory_order_release);
    s.work_seq.store(q, std::memory_order_release);
    s.laying.store(0);
    return true;
}

/* Item k of rank s's layer. */
void ct_item(CtState& s, int k) {
    CtWork& w = s.w;
    const int64_t ldg = (int64_t)w.n_embd / kCtIq3Block * ct_bb(w.ty_gu);
    const int64_t ldd = (int64_t)w.n_ff / kCtIq3Block * ct_bb(w.ty_dn);
    if (k < w.n_gu) {
        int j = 0;
        while (j + 1 < w.n_jobs && w.gu0[j + 1] <= k) ++j;
        const CtJob& jb = w.jobs[j];
        const int c0 = (k - w.gu0[j]) * kCtGuCols, c1 = std::min(c0 + kCtGuCols, w.n_ff);
        const uint16_t* xr[kCtMaxRows];
        for (int r = 0; r < jb.n; ++r)
            xr[r] = s.box->x + (size_t)(w.slot[jb.row0 + r] / w.top_k) * (size_t)w.n_embd;
        float g[kCtMaxRows * kCtGuCols], u[kCtMaxRows * kCtGuCols];
        const uint8_t* W = (const uint8_t*)(uintptr_t)jb.gu;
        ct_rows(w.ty_gu, W, ldg, w.n_embd, c0, c1, xr, jb.n, g, kCtGuCols);
        ct_rows(w.ty_gu, W, ldg, w.n_embd, w.n_ff + c0, w.n_ff + c1, xr, jb.n, u, kCtGuCols);
        for (int r = 0; r < jb.n; ++r) {
            uint16_t* e = s.eff.data() + (size_t)(jb.row0 + r) * kCtMaxFf;
            for (int c = c0; c < c1; ++c)
                e[c] = f2bf(swiglu(bfr(g[r * kCtGuCols + c - c0]), bfr(u[r * kCtGuCols + c - c0]),
                                   w.limit, w.step));
        }
        if (w.gu_left[j].fetch_sub(1, std::memory_order_acq_rel) == 1)
            w.ready[j].store(w.seq, std::memory_order_release);
    } else {
        const int kd = k - w.n_gu;
        int j = 0;
        while (j + 1 < w.n_jobs && w.dn0[j + 1] <= kd) ++j;
        const CtJob& jb = w.jobs[j];
        const int o0 = (kd - w.dn0[j]) * kCtDnRows, o1 = std::min(o0 + kCtDnRows, w.n_embd);
        /* Every gate_up item was claimed before any down item, so this waits only on work in
         * progress. */
        while (w.ready[j].load(std::memory_order_acquire) != w.seq) _mm_pause();
        const uint16_t* er[kCtMaxRows];
        for (int r = 0; r < jb.n; ++r) er[r] = s.eff.data() + (size_t)(jb.row0 + r) * kCtMaxFf;
        float y[kCtMaxRows * kCtDnRows];
        ct_rows(w.ty_dn, (const uint8_t*)(uintptr_t)jb.dn, ldd, w.n_ff, o0, o1, er, jb.n, y, kCtDnRows);
        for (int r = 0; r < jb.n; ++r) {
            uint16_t* p = s.plane + (size_t)(jb.row0 + r) * (size_t)w.n_embd;
            for (int o = o0; o < o1; ++o) p[o] = f2bf(y[r * kCtDnRows + o - o0]);
        }
    }
}

/* The worker that finished rank s's last item: the done word, then the counters. */
void ct_finish(CtState& s) {
    CtWork& w = s.w;
    _mm_sfence();
    __atomic_store_n(s.done, w.seq, __ATOMIC_RELEASE);
    const uint64_t t1 = now_ns();
    ++s.n_layers;
    s.n_jobs_tot += (uint64_t)w.n_jobs;
    s.n_rows_tot += (uint64_t)w.n_rows;
    s.bytes_tot += (uint64_t)w.bytes;
    s.busy_ns += t1 - w.t0_ns;
    s.items_tot += (uint64_t)w.n_items;
    const auto tn = std::chrono::steady_clock::now();
    if (tn - s.last_log > std::chrono::seconds(20)) {
        s.last_log = tn;
        CtPool& P = pool();
        const double nl = (double)s.n_layers;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, %.1f us a "
                 "layer, %.1f GB/s; %.1f%% of items by the other rank's workers; merge timeouts "
                 "%llu; pool sleeps %llu, late wakes %llu",
                 s.rank, (unsigned long long)s.n_layers, (double)s.n_jobs_tot / nl,
                 (double)s.n_rows_tot / nl, (double)s.busy_ns / 1e3 / nl,
                 s.busy_ns ? (double)s.bytes_tot / (double)s.busy_ns : 0.0,
                 s.items_tot ? 100.0 * (double)s.items_helped.load() / (double)s.items_tot : 0.0,
                 (unsigned long long)s.hst->timeouts, (unsigned long long)P.sleeps.load(),
                 (unsigned long long)P.late.load());
        if (s.check)
            RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, worst row "
                     "%.3e, max abs %.3e", s.rank, (unsigned long long)s.hst->checked_rows,
                     s.hst->sum_r2 > 0 ? std::sqrt(s.hst->sum_d2 / s.hst->sum_r2) : 0.0,
                     s.hst->max_row_rel, s.hst->max_abs);
    }
    s.free.store(1, std::memory_order_release);
}

/* Lays out and works rank s's layer while there is something to do; true if it did anything. */
bool ct_serve(CtState& s, bool home) {
    bool did = ct_layout(s);
    for (;;) {
        const uint32_t ws = s.work_seq.load(std::memory_order_acquire);
        uint64_t c = s.claim.load(std::memory_order_acquire);
        if ((uint32_t)(c >> 32) != ws || s.free.load(std::memory_order_acquire)) break;
        const int k = (int)(c & 0xffffu), n = (int)((c >> 16) & 0xffffu);
        if (k >= n) break;
        if (!s.claim.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel)) continue;
        ct_item(s, k);
        if (!home) s.items_helped.fetch_add(1, std::memory_order_relaxed);
        did = true;
        if (s.left.fetch_sub(1, std::memory_order_acq_rel) == 1) ct_finish(s);
    }
    return did;
}

void ct_worker(CtState* home, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", home->rank, id);
    pthread_setname_np(pthread_self(), nm);
    CtPool& P = pool();
    {
        /* Rank r's workers on the top cores of CCD r (cpus 8r + 8 - n .. 8r + 7), leaving each
         * CCD's first core and every SMT sibling to the rank threads, the file tier's relay pool
         * and the rest of the process. */
        const int ncpu = std::max(1, (int)std::thread::hardware_concurrency());
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const int cpu = base >= 0 ? base + home->rank * P.nthr + id
                                  : home->rank * 8 + 8 - P.nthr + id;
        if (cpu >= 0 && cpu < CPU_SETSIZE && cpu < ncpu) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof s, &s);
        }
    }
    const bool nap = ct_have_mwaitx();
    const int hr = home->rank;
    uint32_t spins = 0;
    while (!home->stop.load(std::memory_order_relaxed)) {
        bool did = false;
        for (int k = 0; k < kCtMaxRanks; ++k) {
            if (k > 0 && !P.share) break;
            const int r = (hr + k) % kCtMaxRanks;
            CtState* s = P.rank[r].load(std::memory_order_acquire);
            if (!s) continue;
            s->refs.fetch_add(1, std::memory_order_acq_rel);
            if (P.rank[r].load(std::memory_order_acquire) == s) did = ct_serve(*s, k == 0) || did;
            s->refs.fetch_sub(1, std::memory_order_acq_rel);
        }
        if (did) { spins = 0; continue; }
        /* Nothing to do: spin a little (a layout by another worker lands within microseconds),
         * then nap on the home mailbox line (the card's write wakes it; the timer bounds the wait
         * for the other rank's work), and every ~1 ms of naps ask whether the engine is idle. */
        if (++spins < 512) { _mm_pause(); continue; }
        if (nap) {
            ct_arm(&home->box->seq);
            if (home->box->seq == home->taken.load(std::memory_order_relaxed)) ct_nap();
        } else {
            _mm_pause();
        }
        if ((spins & 255u) == 0 && all_idle(P)) {
            P.sleepers.fetch_add(1);
            bool slept = false;
            for (;;) {
                const uint32_t kk = P.kick.load();
                if (!all_idle(P) || home->stop.load() || home->box->seq != home->taken.load()) break;
                slept = true;
                futex_wait(&P.kick, kk, 1000);
            }
            P.sleepers.fetch_sub(1);
            if (slept) {
                P.sleeps.fetch_add(1);
                if (home->box->seq != home->taken.load()) P.late.fetch_add(1);
            }
            spins = 0;
        }
    }
}

}  // namespace

/* The pool on the host alone (tests/ct_iq3_test.cpp): `n_ranks` fake ranks, each a driver thread
 * standing in for its card -- it writes a mailbox of random routed jobs over its own weight arena,
 * bumps `seq` as ct_post does, waits for the done word as ct_merge does, and checks every plane row
 * against the type's rows kernel run alone (the same arithmetic, so the same bits); `ty` picks
 * the weight type (kCtTyIq3 / kCtTyIq2) of both projections. Every `burst` layers the
 * drivers report the engine idle and pause past idle_ms, so the workers sleep and must wake on the
 * next mailbox. Returns the number of wrong rows plus timeouts; `layers_done` counts the layers. */
int ct_pool_selftest(int n_ranks, int n_layers, int nthr, int share, int burst, int idle_ms,
                     int64_t* layers_done, uint64_t* sleeps, int ty) {
    if (n_ranks < 1 || n_ranks > kCtMaxRanks || !ct_iq3_supported()) return -1;
    if (ty != kCtTyIq3 && ty != kCtTyIq2) return -1;
    const int64_t bb = ct_bb(ty);
    CtPool& P = pool();
    for (int r = 0; r < n_ranks; ++r)
        if (P.rank[r].load()) return -1;   /* a live engine's pool */
    constexpr int E = 512, F = 512, NE = 6, K = 2;
    const int64_t ldg = E / kCtIq3Block * bb, ldd = F / kCtIq3Block * bb;
    const int64_t gub = 2 * F * ldg, dnb = (int64_t)E * ldd, eb = gub + dnb;
    struct Rank {
        std::unique_ptr<CtState> s;
        std::vector<uint8_t> w;
        std::unique_ptr<CtBox> box;
        std::vector<uint16_t> plane;
        std::unique_ptr<CtStats> hst;
        alignas(64) uint32_t done[16] = {};
    };
    std::vector<std::unique_ptr<Rank>> rk;
    uint64_t seed = 0x5DEECE66Dull;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(seed >> 33); };
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.nthr = std::clamp(nthr, 1, 16);
        P.share = share;
        P.idle_ns = (uint64_t)std::max(1, idle_ms) * 1000000ull;
    }
    for (int r = 0; r < n_ranks; ++r) {
        auto R = std::make_unique<Rank>();
        R->w.resize((size_t)(NE * eb));
        for (auto& b : R->w) b = (uint8_t)rnd();
        for (int64_t i = 0; i < (int64_t)R->w.size() / bb; ++i) {
            const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((4u + rnd() % 3u) << 10) | (rnd() & 0x3FFu));
            std::memcpy(R->w.data() + i * bb, &h, 2);
        }
        R->box = std::make_unique<CtBox>();
        std::memset((void*)R->box.get(), 0, sizeof(CtBox));
        R->plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0);
        R->hst = std::make_unique<CtStats>();
        std::memset((void*)R->hst.get(), 0, sizeof(CtStats));
        R->s = std::make_unique<CtState>();
        CtState& x = *R->s;
        x.rank = r;
        x.box = R->box.get();
        x.done = R->done;
        x.plane = R->plane.data();
        x.hst = R->hst.get();
        x.pools.n = 1;
        x.pools.lo[0] = (uint64_t)(uintptr_t)R->w.data();
        x.pools.hi[0] = x.pools.lo[0] + (uint64_t)R->w.size();
        x.layers.resize(kCtMaxLayers);
        x.eff.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.idle_since_ns.store(now_ns());
        x.last_log = std::chrono::steady_clock::now();
        rk.push_back(std::move(R));
    }
    for (int r = 0; r < n_ranks; ++r) {
        CtState* xs = rk[(size_t)r]->s.get();
        std::lock_guard<std::mutex> lk(P.mu);
        P.rank[r].store(xs, std::memory_order_release);
        for (int i = 0; i < P.nthr; ++i) P.thr[r].emplace_back([xs, i] { ct_worker(xs, i); });
    }
    std::atomic<int> bad{ 0 };
    std::atomic<int64_t> done_layers{ 0 };
    std::vector<std::thread> drivers;
    for (int r = 0; r < n_ranks; ++r)
        drivers.emplace_back([&, r] {
            Rank& R = *rk[(size_t)r];
            CtState& x = *R.s;
            uint64_t sd = 0x9E3779B97F4A7C15ull * (uint64_t)(r + 1);
            auto rn = [&]() { sd = sd * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(sd >> 33); };
            std::vector<float> g((size_t)2 * F), d((size_t)E);
            std::vector<uint16_t> ef((size_t)F);
            for (int it = 0; it < n_layers; ++it) {
                if (burst > 0 && it % burst == 0) {
                    x.idle_since_ns.store(now_ns());
                    x.eng_idle.store(1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2 * std::max(1, idle_ms)));
                    x.eng_idle.store(0);
                    P.kick.fetch_add(1);
                    if (P.sleepers.load()) futex_wake_all(&P.kick);
                }
                const int layer = it % 40;
                CtLayer& L = x.layers[(size_t)layer];
                L.n_ff = F; L.limit = 10.f; L.step = 0; L.ty_gu = L.ty_dn = ty; L.seen = true;
                CtBox& b = *R.box;
                const int rows = 1 + (int)(rn() % 3);
                /* each token two distinct experts; the jobs are the experts some token routes */
                int ids[kCtMaxRows][K];
                for (int t = 0; t < rows; ++t) {
                    ids[t][0] = (int)(rn() % NE);
                    ids[t][1] = (ids[t][0] + 1 + (int)(rn() % (NE - 1))) % NE;
                }
                int nj = 0, row = 0;
                for (int e = 0; e < NE; ++e) {
                    const int r0 = row;
                    for (int t = 0; t < rows; ++t)
                        for (int j = 0; j < K; ++j)
                            if (ids[t][j] == e) b.slot[row++] = t * K + j;
                    if (row == r0 || (rn() & 3u) == 0) continue;   /* some routed experts stay "on the card" */
                    b.jobs[nj].gu = (uint64_t)(uintptr_t)(R.w.data() + e * eb);
                    b.jobs[nj].dn = (uint64_t)(uintptr_t)(R.w.data() + e * eb + gub);
                    b.jobs[nj].row0 = r0;
                    b.jobs[nj].n = row - r0;
                    ++nj;
                }
                if (nj == 0) { done_layers.fetch_add(1); continue; }
                for (int i = 0; i < rows * E; ++i)
                    b.x[i] = f2bf(std::sin(0.01f * (float)(i + 7 * it)) * (1.0f + (float)(rn() % 4)));
                b.n_jobs = nj; b.rows = rows; b.top_k = K; b.layer = layer; b.n_embd = E; b.check = 0;
                const uint32_t q = b.seq + 1;
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n((uint32_t*)&b.seq, q, __ATOMIC_RELEASE);
                const uint64_t t0 = now_ns();
                while (__atomic_load_n(R.done, __ATOMIC_ACQUIRE) != q) {
                    if (now_ns() - t0 > 2000000000ull) { bad.fetch_add(1000); return; }
                    _mm_pause();
                }
                for (int j = 0; j < nj; ++j) {
                    const CtJob& jb = b.jobs[j];
                    for (int i = 0; i < jb.n; ++i) {
                        const int rw = jb.row0 + i;
                        const uint16_t* xp = b.x + (size_t)(b.slot[rw] / K) * E;
                        ct_rows(ty, (const uint8_t*)(uintptr_t)jb.gu, ldg, E, 0, 2 * F, &xp, 1, g.data(), 2 * F);
                        for (int c = 0; c < F; ++c) ef[(size_t)c] = f2bf(swiglu(bfr(g[(size_t)c]), bfr(g[(size_t)(F + c)]), 10.f, 0));
                        const uint16_t* ep = ef.data();
                        ct_rows(ty, (const uint8_t*)(uintptr_t)jb.dn, ldd, F, 0, E, &ep, 1, d.data(), E);
                        for (int o = 0; o < E; ++o)
                            if (R.plane[(size_t)rw * E + o] != f2bf(d[(size_t)o])) { bad.fetch_add(1); break; }
                    }
                }
                done_layers.fetch_add(1);
            }
        });
    for (auto& t : drivers) t.join();
    /* Close as ct_close does: home workers out, then unregister and wait for the other ranks'. */
    for (int r = 0; r < n_ranks; ++r) {
        CtState& x = *rk[(size_t)r]->s;
        std::vector<std::thread> mine;
        {
            std::lock_guard<std::mutex> lk(P.mu);
            mine.swap(P.thr[r]);
        }
        x.stop.store(1);
        P.kick.fetch_add(1);
        futex_wake_all(&P.kick);
        for (auto& t : mine) t.join();
        P.rank[r].store(nullptr, std::memory_order_release);
        while (x.refs.load() != 0) std::this_thread::yield();
    }
    uint64_t helped = 0, items = 0;
    for (auto& R : rk) { helped += R->s->items_helped.load(); items += R->s->items_tot; }
    if (layers_done) *layers_done = done_layers.load();
    if (sleeps) *sleeps = P.sleeps.load();
    RAD_INFO("cpu tail pool selftest (%s): %d ranks x %d layers, %d workers a rank, share %d: %d bad, "
             "%llu of %llu items by another rank's workers, %llu sleeps",
             ty == kCtTyIq2 ? "IQ2_XXS" : "IQ3_XXS", n_ranks, n_layers, P.nthr, share, bad.load(), (unsigned long long)helped, (unsigned long long)items,
             (unsigned long long)P.sleeps.load());
    return bad.load();
}

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n) {
    if (ct_ || device_is_host()) return;
    if (rank_ < 0 || rank_ >= kCtMaxRanks) return;
    if (!ct_iq3_supported()) {
        RAD_WARN("rank %d: cpu tail off: the host has no AVX-512 BF16 / VPOPCNTDQ", rank_);
        return;
    }
    if (env_int("RADIANCE_FILE_PREFETCH", 0) != 0) {
        /* A prefetched file-tier unit can be published into a pool slot whose copy is still in
         * flight ahead of the layer's ct_post; the card waits on that copy, the CPU would not. */
        RAD_WARN("rank %d: cpu tail off: RADIANCE_FILE_PREFETCH is on", rank_);
        return;
    }
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    x->cap = std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs);
    x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    /* The device wall clock is 100 MHz on RDNA 3/4. */
    x->limit = (unsigned long long)std::clamp(env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000), 1, 5000) *
               100000ull;
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    if (rad_dev_set(device_) < 0) return;
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)kCtMaxSlots * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 2 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    x->fb    = (float*)rad_dev_alloc((int64_t)kCtMaxSlots * 2 * kCtMaxFf * 4, RAD_MEM_DEVICE);
    bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
              rad_dev_device_ptr(x->box) == (void*)x->box &&
              rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) == (void*)(uintptr_t)x->pools.lo[0];
    if (ok) {
        /* The control words zeroed and the fallback's grid, through a pinned staging copy. */
        CtCtl* h = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_HOST_PINNED);
        ok = h != nullptr;
        if (ok) {
            std::memset((void*)h, 0, sizeof(CtCtl));
            std::memcpy(h->grid, lq::ggml::iq3xxs_grid, sizeof h->grid);
            std::memcpy(h->grid2, lq::ggml::iq2xxs_grid, sizeof h->grid2);
            ok = rad_memcpy_async(x->ctl, h, (int64_t)sizeof(CtCtl), stream_) >= 0 &&
                 rad_stream_sync(stream_) >= 0;
            rad_dev_free(h, RAD_MEM_HOST_PINNED);
        }
    }
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    std::memset(x->done, 0, 64);
    std::memset(x->plane, 0, (size_t)kCtMaxSlots * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 2 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->layers.resize(kCtMaxLayers);
    x->eff.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
    x->last_log = std::chrono::steady_clock::now();
    x->idle_since_ns.store(now_ns());

    CtPool& P = pool();
    CtState* xs = x.get();
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", 7), 1, 16);
        P.share = env_int("RADIANCE_CPU_TAIL_SHARE", 1) != 0;
        P.idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
        P.rank[rank_].store(xs, std::memory_order_release);
        /* The workers start when a layer of this form first binds (ct_post): a process serving
         * another form (the int8 tail, cputail8.h) never runs them. */
    }
    RAD_INFO("rank %d: cpu tail on (IQ3_XXS / IQ2_XXS GGUF-block experts): %d workers on cpus %d-%d%s, at "
             "most %d experts a layer%s, %d pool range(s), workers block after %llu ms idle, "
             "watchdog %llu ms then the card recomputes, off after %d timeouts%s",
             rank_, P.nthr, rank_ * 8 + 8 - P.nthr, rank_ * 8 + 7,
             P.share ? ", shared with the other ranks" : ", this rank's work only", xs->cap,
             xs->check ? ", CHECK mode (the card computes them too)" : "", xs->pools.n,
             (unsigned long long)(P.idle_ns / 1000000ull), xs->limit / 100000ull, xs->max_timeouts,
             xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                        xs->stall_layer, (unsigned long long)xs->stall_after).c_str()
                                  : "");
    ct_ = std::move(x);
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    CtPool& P = pool();
    std::vector<std::thread> mine;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        mine.swap(P.thr[rank_]);
    }
    x.stop.store(1);
    P.kick.fetch_add(1);
    futex_wake_all(&P.kick);
    for (auto& t : mine)
        if (t.joinable()) t.join();
    /* Other ranks' workers may be inside this rank's work: unregister, then wait them out. */
    P.rank[rank_].store(nullptr, std::memory_order_release);
    while (x.refs.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    if (x.n_layers) {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, %.1f GB/s, "
                 "%.1f%% of items by the other rank's workers, merge timeouts %llu; check rows %llu "
                 "rel l2 %.3e worst row %.3e max abs %.3e", x.rank, (unsigned long long)x.n_layers,
                 (double)x.n_jobs_tot / (double)x.n_layers, (double)x.busy_ns / 1e3 / (double)x.n_layers,
                 x.busy_ns ? (double)x.bytes_tot / (double)x.busy_ns : 0.0,
                 x.items_tot ? 100.0 * (double)x.items_helped.load() / (double)x.items_tot : 0.0,
                 (unsigned long long)x.hst->timeouts, (unsigned long long)x.hst->checked_rows, rel,
                 x.hst->max_row_rel, x.hst->max_abs);
    }
    ct_free(x);
    ct_.reset();
}

/* The layer's (op, operand 1) table: its slot, once the table exists and was first uploaded. */
Ctx::WeightTable* Ctx::ct_table(rad_op op, rad_weight first, int64_t n) {
    const uint64_t key = ((uint64_t)op << 32) | 1u;
    const auto it = wtab_of_.find(key);
    if (it == wtab_of_.end()) return nullptr;
    WeightTable& t = wtabs_[it->second];
    if (t.first != first || t.n != n || !t.dev || !t.checked) return nullptr;
    return &t;
}

/* ct_post's refresh, ahead of the layer's file stager trigger. Not table_refresh: a file-tier unit
 * the trigger has not staged yet has no pointer (the stager published it null when the last layer
 * was released), and table_refresh refuses such an entry -- the GEMM's refresh runs after the
 * trigger, when it has one. Here such an entry is written null (ct_post leaves it to the card, and
 * the stager reads it), and every entry stays pending (`full` and `pend` untouched), so the GEMM's
 * refresh resolves them again and patches only what the trigger changed. */
int Ctx::ct_refresh_live(WeightTable& t) {
    if (!t.checked || !t.dev) return RAD_OK;
    WtabPatch pt;
    auto one = [&](int64_t e) -> int {
        if (e < 0 || e >= t.n) return RAD_OK;
        void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
        if (t.cur[(size_t)e] == p) return RAD_OK;
        t.cur[(size_t)e] = p;
        pt.dst[pt.n] = static_cast<void**>(t.dev) + e;
        pt.val[pt.n] = p;
        if (++pt.n == (uint32_t)kWtabPatch) {
            RAD_TRY(wtab_patch(pt, cur_stream()));
            ++n_wtab_patches_;
            pt.n = 0;
        }
        return RAD_OK;
    };
    if (t.full) {
        for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
    } else {
        for (int32_t e : t.pend) RAD_TRY(one(e));
    }
    if (pt.n > 0) {
        ++n_wtab_patches_;
        RAD_TRY(wtab_patch(pt, cur_stream()));
    }
    return RAD_OK;
}

/* Recorded the way the GEMM's refresh is (resolve_weight_table): on a tape, a step a play runs
 * again with whatever the mover has changed by then. */
int Ctx::ct_refresh(rad_op op, WeightTable& t) {
    const uint64_t key = ((uint64_t)op << 32) | 1u;
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtTable;
        st.lane = (uint8_t)lane_;
        st.opd = 1;
        st.a = (int32_t)wtab_of_[key];
        st.b = (int32_t)op;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (t.full || !t.pend.empty()) rc = ct_refresh_live(t);
    if (rec_) tape_pause(false);
    return rc;
}

int Ctx::ct_refresh_tables(rad_op op, rad_weight first, int64_t n) {
    WeightTable* t = ct_table(op, first, n);
    if (!t) return 0;
    RAD_TRY(ct_refresh(op, *t));
    return 1;
}

/* The layer's map from expert place to its two table entries' device addresses. Host memory only,
 * so it may run inside a recorded pass. */
bool Ctx::ct_bind(int layer, const RadCpuTail& d) {
    CtState& x = *ct_;
    WeightTable* tg = ct_table(d.op_gu, d.w_gu, d.n_reg);
    WeightTable* td = ct_table(d.op_dn, d.w_dn, d.n_reg);
    if (!tg || !td) return false;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 2;
    for (int64_t e = 0; e < d.n_reg; ++e) {
        __atomic_store_n(&map[e * 2 + 0], (void*)((void**)tg->dev + e), __ATOMIC_RELAXED);
        __atomic_store_n(&map[e * 2 + 1], (void*)((void**)td->dev + e), __ATOMIC_RELAXED);
    }
    return true;
}

int Ctx::ct_post(const RadCpuTail* d) {
    if (!ct_ || !d) return 0;
    CtState& x = *ct_;
    if (d->layer < 0 || d->layer >= kCtMaxLayers || d->rows <= 0 || d->rows > kCtMaxRows ||
        d->rows * d->top_k > kCtMaxSlots || d->n_reg <= 0 || d->n_reg > kCtMaxNe ||
        d->n_embd <= 0 || d->n_embd > kCtMaxEmbd || d->n_embd % kCtIq3Block || d->n_ff <= 0 ||
        d->n_ff > kCtMaxFf || d->n_ff % kCtIq3Block || !d->op_gu || !d->op_dn ||
        (d->wtype_gu != kCtTyIq3 && d->wtype_gu != kCtTyIq2) ||
        (d->wtype_dn != kCtTyIq3 && d->wtype_dn != kCtTyIq2))
        return 0;
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.ty_gu = d->wtype_gu;
        L.ty_dn = d->wtype_dn;
        L.n_ff = d->n_ff;
        L.limit = (float)d->swiglu_limit;
        L.step = d->swiglu_step;
        L.seen = true;
    }
    if (!ct_table(d->op_gu, d->w_gu, d->n_reg) || !ct_table(d->op_dn, d->w_dn, d->n_reg)) {
        /* Before the GEMMs' first issue: this pass stays on the card, and a recording of it would
         * not match the next issue's (which posts), so run_pass drops it. A table that exists but
         * never matches stays on the card every pass, consistently. */
        for (rad_op op : { d->op_gu, d->op_dn }) {
            const auto it = wtab_of_.find(((uint64_t)op << 32) | 1u);
            if (it == wtab_of_.end() || !wtabs_[it->second].dev || !wtabs_[it->second].checked)
                ct_unready_ = true;
        }
        return 0;
    }
    /* The card's entries as the mover has them now, not as the last pass left them: an expert
     * promoted out of the pool since may have its old slot refilled. */
    RAD_TRY(ct_refresh_tables(d->op_gu, d->w_gu, d->n_reg));
    RAD_TRY(ct_refresh_tables(d->op_dn, d->w_dn, d->n_reg));
    if (!L.bound) L.bound = ct_bind(d->layer, *d);
    if (!L.bound) return 0;
    if (!x.started) {
        x.started = true;
        CtPool& P = pool();
        std::lock_guard<std::mutex> lk(P.mu);
        CtState* xs = &x;
        for (int i = 0; i < P.nthr; ++i) P.thr[rank_].emplace_back([xs, i] { ct_worker(xs, i); });
        RAD_INFO("rank %d: cpu tail (GGUF-block): %d workers started at layer %d", rank_, P.nthr, d->layer);
    }
    if (!L.bound) return 0;
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    const char* xb = (const char*)buf_ptr(d->x);
    if (!eoff || !sorted || !xb) return 0;
    if (rad_ct_post_launch(eoff, sorted, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 2), x.pools,
                           (const uint16_t*)(xb + d->r0 * d->n_embd * 2), (int)d->rows,
                           (int)d->n_embd, (int)d->top_k, x.cap, x.check, x.box, x.ctl, d->layer,
                           (void*)cur_stream()))
        return RAD_E_DEVICE;
    return 1;
}

int Ctx::ct_merge(const RadCpuTail* d) {
    if (!ct_ || !d) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(d->edn);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    if (!y || !sorted) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, sorted, (int)d->n_embd, x.check, x.hst, x.box,
                            x.fb, x.limit, x.max_timeouts, (int)d->n_ff, (float)d->swiglu_limit,
                            d->swiglu_step, d->wtype_gu | (d->wtype_dn << 8), (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    x.eng_idle.store(0);
    CtPool& P = pool();
    P.kick.fetch_add(1);
    if (P.sleepers.load()) futex_wake_all(&P.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(now_ns());
        x.eng_idle.store(1);
    }
}

/* One rank switching its tail off switches every rank off (both cards on the same
 * path). The rank whose merge hit the limit sets this; every other rank's ct_poll sees it and
 * writes its own sticky dead word in stream order, so its next ct_post leaves all experts on the
 * card. */
static std::atomic<int> g_ct_any_dead{ 0 };

/* After a step's collect: one WARN per merge that ran past the watchdog (the card recomputed its
 * jobs, the output is correct), one ERR when the tail switched itself off. */
void Ctx::ct_poll() {
    if (!ct_) return;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t != x.told_timeouts) {
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers "
                 "(watchdog %llu ms); the card recomputed its %u CPU experts, the step's output is "
                 "unaffected (event %llu of %d before the tail switches off%s)",
                 rank_, x.hst->err_layer, (double)x.hst->wait_ticks / 1e5, x.limit / 100000ull,
                 x.hst->fallback_jobs, t, x.max_timeouts,
                 t - x.told_timeouts > 1 ? fmt("; %llu events since the last step",
                                               t - x.told_timeouts).c_str() : "");
        x.told_timeouts = t;
    }
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for the rest of the "
                "process (pure GPU path, requests unaffected)", rank_, t);
        g_ct_any_dead.store(1, std::memory_order_release);
    }
    if (!x.dead_told && g_ct_any_dead.load(std::memory_order_acquire)) {
        x.dead_told = true;
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset "
                    "failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too "
                    "for the rest of the process (pure GPU path, requests unaffected)", rank_);
    }
}

}  /* namespace rad */
