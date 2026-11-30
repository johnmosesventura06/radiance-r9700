// ct_kern_test.cpp -- the CPU tail's ct_post / ct_merge kernels on a card, outside the engine:
// a fake routed layer (8 experts, 3 in a pinned "pool"), the CPU half done here with ct_iq3_rows,
// then the merge's three paths: copy, watchdog fallback (the card recomputes), check.
// build: hipcc -O2 --offload-arch=gfx1201 -I$S/core/runtime -I$S/libquant -o ct_kern_test ct_kern_test.cpp
//          $S/core/runtime/cputail.hip $S/core/runtime/ct_iq3.cpp $S/libquant/lq_ggml_tables.cpp $S/libquant/lq_ggml_dequant.cpp
// run with radiance-env.sh and ROCR_VISIBLE_DEVICES set to one card (a few MB of VRAM).
#include <hip/hip_runtime.h>
#include "cputail.h"
#include "ct_iq3.h"
#include "lq_ggml_port.h"
#include "lq_ggml_dequant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace rad;
#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %s at %d\n", hipGetErrorString(e_), __LINE__); return 1; } } while (0)

static uint64_t g_seed = 0x1234567;
static uint32_t rnd() { g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(g_seed >> 33); }
static float bf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static void fill(uint8_t* p, int64_t rows, int64_t K) {
    const int64_t nb = K / 256;
    for (int64_t i = 0; i < rows * nb * 98; ++i) p[i] = (uint8_t)rnd();
    for (int64_t i = 0; i < rows * nb; ++i) { const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((4u + rnd() % 3u) << 10) | (rnd() & 0x3FFu)); std::memcpy(p + i * 98, &h, 2); }
}
static float swi(float g, float u, float L) { g = std::fmin(g, L); u = std::fmin(std::fmax(u, -L), L); return (g / (1.0f + std::exp(-g))) * u; }

int main() {
    const int E = 512, F = 512, NE = 8, K = 2, ROWS = 3, T = ROWS * K;
    const float LIM = 10.f;
    const int64_t ldg = E / 256 * 98, ldd = F / 256 * 98;
    const int64_t gub = 2 * F * ldg, dnb = E * ldd;
    /* expert 7, the last, is pooled: its range runs to T over a dropped slot (another rank's) */
    const bool in_pool[NE] = { false, true, false, true, false, false, false, true };
    // weights: pool experts in one pinned block, the rest in device memory
    uint8_t* pool = nullptr;
    HC(hipHostMalloc((void**)&pool, (size_t)NE * (gub + dnb), hipHostMallocDefault));
    void* dp = nullptr;
    HC(hipHostGetDevicePointer(&dp, pool, 0));
    std::printf("pool host %p device %p\n", (void*)pool, dp);
    if (dp != (void*)pool) { std::printf("pool not at its host address\n"); return 1; }
    std::vector<uint8_t> hw((size_t)NE * (gub + dnb));
    fill(hw.data(), (int64_t)NE * (2 * F), E);   // gate_up part: rows of ldg ... (fill below per expert)
    for (int e = 0; e < NE; ++e) { fill(hw.data() + e * (gub + dnb), 2 * F, E); fill(hw.data() + e * (gub + dnb) + gub, E, F); }
    std::memcpy(pool, hw.data(), hw.size());
    uint8_t* dev_w = nullptr;
    HC(hipMalloc((void**)&dev_w, hw.size()));
    HC(hipMemcpy(dev_w, hw.data(), hw.size(), hipMemcpyHostToDevice));
    std::vector<void*> tg(NE), td(NE);
    for (int e = 0; e < NE; ++e) {
        uint8_t* base = in_pool[e] ? pool : dev_w;
        tg[e] = base + e * (gub + dnb);
        td[e] = base + e * (gub + dnb) + gub;
    }
    void **dtg, **dtd;
    HC(hipMalloc((void**)&dtg, NE * 8)); HC(hipMalloc((void**)&dtd, NE * 8));
    HC(hipMemcpy(dtg, tg.data(), NE * 8, hipMemcpyHostToDevice));
    HC(hipMemcpy(dtd, td.data(), NE * 8, hipMemcpyHostToDevice));
    void** map = nullptr;
    HC(hipHostMalloc((void**)&map, NE * 2 * 8, hipHostMallocDefault));
    for (int e = 0; e < NE; ++e) { map[e * 2] = (void*)(dtg + e); map[e * 2 + 1] = (void*)(dtd + e); }
    CtPools pools{};
    pools.n = 1; pools.lo[0] = (uint64_t)(uintptr_t)pool; pools.hi[0] = pools.lo[0] + (uint64_t)hw.size();
    // routing: token -> experts
    const int ids[ROWS][K] = { { 1, 4 }, { 3, 1 }, { 7, -1 } };   /* -1: another rank's expert */
    std::vector<int> sorted, eoff(NE + 1, 0);
    for (int e = 0; e < NE; ++e) {
        eoff[e] = (int)sorted.size();
        for (int t = 0; t < ROWS; ++t) for (int j = 0; j < K; ++j) if (ids[t][j] == e) sorted.push_back(t * K + j);
    }
    eoff[NE] = (int)sorted.size();
    while ((int)sorted.size() < T) sorted.push_back(-1);   /* the dropped slots, at the end */
    int32_t *d_sorted, *d_eoff;
    HC(hipMalloc((void**)&d_sorted, T * 4)); HC(hipMalloc((void**)&d_eoff, (NE + 1) * 4));
    HC(hipMemcpy(d_eoff, eoff.data(), (NE + 1) * 4, hipMemcpyHostToDevice));
    std::vector<uint16_t> x((size_t)ROWS * E);
    for (size_t i = 0; i < x.size(); ++i) x[i] = to_bf(std::sin(0.37f * (float)i) * 2.f);
    uint16_t* d_x; HC(hipMalloc((void**)&d_x, x.size() * 2)); HC(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    uint16_t* d_edn; HC(hipMalloc((void**)&d_edn, (size_t)T * E * 2));
    CtBox* box; uint32_t* done; uint16_t* plane; CtStats* hst;
    HC(hipHostMalloc((void**)&box, sizeof(CtBox), hipHostMallocDefault));
    HC(hipHostMalloc((void**)&done, 64, hipHostMallocDefault));
    HC(hipHostMalloc((void**)&plane, (size_t)kCtMaxSlots * kCtMaxEmbd * 2, hipHostMallocDefault));
    HC(hipHostMalloc((void**)&hst, sizeof(CtStats), hipHostMallocDefault));
    std::memset((void*)box, 0, sizeof(CtBox)); std::memset(done, 0, 64); std::memset((void*)hst, 0, sizeof(CtStats));
    CtCtl* ctl; HC(hipMalloc((void**)&ctl, sizeof(CtCtl)));
    {
        std::vector<uint8_t> h(sizeof(CtCtl), 0);
        std::memcpy(h.data() + offsetof(CtCtl, grid), lq::ggml::iq3xxs_grid, 1024);
        HC(hipMemcpy(ctl, h.data(), sizeof(CtCtl), hipMemcpyHostToDevice));
    }
    float* fb; HC(hipMalloc((void**)&fb, (size_t)kCtMaxSlots * 2 * kCtMaxFf * 4));
    hipStream_t s; HC(hipStreamCreate(&s));

    // the expected rows of every slot, by the tail's arithmetic on the host
    std::vector<uint16_t> want((size_t)T * E);
    for (int e = 0; e < NE; ++e)
        for (int i = eoff[e]; i < eoff[e + 1]; ++i) {
            const int t = sorted[i] / K;
            const uint16_t* xp = x.data() + (size_t)t * E;
            std::vector<float> g(2 * F), d(E);
            ct_iq3_rows(hw.data() + e * (gub + dnb), ldg, E, 0, 2 * F, &xp, 1, g.data(), 2 * F);
            std::vector<uint16_t> ef(F);
            for (int c = 0; c < F; ++c) ef[c] = to_bf(swi(bf(to_bf(g[c])), bf(to_bf(g[F + c])), LIM));
            const uint16_t* ep = ef.data();
            ct_iq3_rows(hw.data() + e * (gub + dnb) + gub, ldd, F, 0, E, &ep, 1, d.data(), E);
            for (int o = 0; o < E; ++o) want[(size_t)i * E + o] = to_bf(d[o]);
        }
    int fails = 0;
    auto run = [&](int check, unsigned long long limit, bool answer, const char* name) -> int {
        HC(hipMemcpy(d_sorted, sorted.data(), T * 4, hipMemcpyHostToDevice));
        // the card's GEMMs: rows not in the pool get their rows, pool rows zeros (dead) -- here every
        // row starts as `want` for card experts and zero for dead ones (check: all rows the card's)
        std::vector<uint16_t> e0((size_t)T * E, 0);
        for (int e = 0; e < NE; ++e)
            for (int i = eoff[e]; i < eoff[e + 1]; ++i)
                if (!in_pool[e] || check) std::memcpy(&e0[(size_t)i * E], &want[(size_t)i * E], E * 2);
        HC(hipMemcpy(d_edn, e0.data(), e0.size() * 2, hipMemcpyHostToDevice));
        const uint32_t seq0 = box->seq;
        if (rad_ct_post_launch(d_eoff, d_sorted, T, NE, (void* const*)map, pools, d_x, ROWS, E, K, kCtMaxJobs, check, box, ctl, 7, s)) return 1;
        HC(hipStreamSynchronize(s));
        std::vector<int> so(T);
        HC(hipMemcpy(so.data(), d_sorted, T * 4, hipMemcpyDeviceToHost));
        int dead = 0;
        for (int i = 0; i < T; ++i) dead += so[i] < 0 && sorted[i] >= 0;
        std::printf("[%s] mailbox %u -> %u, %d jobs, %d rows marked dead\n", name, seq0, (uint32_t)box->seq, box->n_jobs, dead);
        int pool_rows = 0;
        for (int e = 0; e < NE; ++e) if (in_pool[e]) pool_rows += eoff[e + 1] - eoff[e];
        if (box->n_jobs != 3 || dead != (check ? 0 : pool_rows)) { std::printf("  FAIL: jobs/dead\n"); ++fails; }
        // the CPU half
        if (answer) {
            for (int j = 0; j < box->n_jobs; ++j) {
                const CtJob jb = box->jobs[j];
                for (int r = 0; r < jb.n; ++r) {
                    const int row = jb.row0 + r;
                    const int t = box->slot[row] / K;
                    const uint16_t* xp = box->x + (size_t)t * E;
                    std::vector<float> g(2 * F), d(E);
                    ct_iq3_rows((const uint8_t*)(uintptr_t)jb.gu, ldg, E, 0, 2 * F, &xp, 1, g.data(), 2 * F);
                    std::vector<uint16_t> ef(F);
                    for (int c = 0; c < F; ++c) ef[c] = to_bf(swi(bf(to_bf(g[c])), bf(to_bf(g[F + c])), LIM));
                    const uint16_t* ep = ef.data();
                    ct_iq3_rows((const uint8_t*)(uintptr_t)jb.dn, ldd, F, 0, E, &ep, 1, d.data(), E);
                    for (int o = 0; o < E; ++o) plane[(size_t)row * E + o] = to_bf(d[o]) ^ (check && o == 5 ? 1 : 0);
                }
            }
            __atomic_store_n(done, (uint32_t)box->seq, __ATOMIC_RELEASE);
        }
        if (rad_ct_merge_launch(ctl, done, plane, d_edn, d_sorted, E, check, hst, box, fb, limit, 100, F, LIM, 0, s)) return 1;
        HC(hipStreamSynchronize(s));
        std::vector<uint16_t> got((size_t)T * E);
        HC(hipMemcpy(got.data(), d_edn, got.size() * 2, hipMemcpyDeviceToHost));
        HC(hipMemcpy(so.data(), d_sorted, T * 4, hipMemcpyDeviceToHost));
        double d2 = 0, r2 = 0; int bad_sorted = 0, diff = 0;
        for (int i = 0; i < T; ++i) {
            bad_sorted += so[i] != sorted[i];
            for (int o = 0; o < E; ++o) {
                const double a = bf(got[(size_t)i * E + o]), b = bf(want[(size_t)i * E + o]);
                d2 += (a - b) * (a - b); r2 += b * b; diff += got[(size_t)i * E + o] != want[(size_t)i * E + o];
            }
        }
        std::printf("  edn vs the tail's rows: rel l2 %.3e (%d of %d values differ), sorted restored: %s, timeouts %llu",
                    std::sqrt(d2 / r2), diff, T * E, bad_sorted ? "NO" : "yes", (unsigned long long)hst->timeouts);
        if (check) std::printf(", check rows %llu rel %.3e worst row %.3e max abs %.3e", (unsigned long long)hst->checked_rows,
                               std::sqrt(hst->sum_d2 / hst->sum_r2), hst->max_row_rel, hst->max_abs);
        std::printf("\n");
        if (bad_sorted) ++fails;
        if (answer && !check && diff) ++fails;
        if (!answer && std::sqrt(d2 / r2) > 2e-3) ++fails;
        return 0;
    };
    if (run(0, 200000000ull, true, "copy")) return 1;
    if (run(0, 100000ull, false, "watchdog 1 ms, card recomputes")) return 1;
    if (run(1, 200000000ull, true, "check")) return 1;
    std::printf(fails ? "FAILED %d\n" : "ALL OK\n", fails);
    return fails ? 1 : 0;
}
