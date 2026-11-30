// bench_iq3.cpp -- ct_iq3_rows: correctness vs the scalar reference, hot compute ceiling, and cold
// multi-thread streaming over DS41-shaped experts (gate_up [4608, 5120], down [5120, 2304]).
// usage: bench_iq3 <cpu list, e.g. 1-7,9-15> [pool MiB] [iters] [rows]
// build (from this directory, S = the worktree):
//   g++ -O3 -std=c++17 -I$S/core/runtime -I$S/libquant -o bench_iq3 bench_iq3.cpp $S/core/runtime/ct_iq3.cpp $S/libquant/lq_ggml_tables.cpp -lpthread
#include "ct_iq3.h"

#include <atomic>
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

using namespace rad;
using clk = std::chrono::steady_clock;

static uint16_t f2h(float f) {  // f32 -> f16, normal range only
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u; int e = (int)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3ffu;
    if (e <= 0) return (uint16_t)s;
    return (uint16_t)(s | (e << 10) | m);
}
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

static void fill_blocks(uint8_t* p, size_t nblk, uint64_t seed) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<float> dd(2e-4f, 2e-3f);
    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* b = p + i * kCtIq3BlockBytes;
        const uint16_t h = f2h(dd(g));
        std::memcpy(b, &h, 2);
        for (int j = 2; j < kCtIq3BlockBytes; j += 8) { const uint64_t v = g(); std::memcpy(b + j, &v, j + 8 <= kCtIq3BlockBytes ? 8 : kCtIq3BlockBytes - j); }
    }
}

static std::vector<int> parse_cpus(const char* s) {
    std::vector<int> v; std::string t(s); size_t p = 0;
    while (p < t.size()) {
        size_t q = t.find(',', p); if (q == std::string::npos) q = t.size();
        std::string a = t.substr(p, q - p); size_t d = a.find('-');
        if (d == std::string::npos) v.push_back(std::atoi(a.c_str()));
        else for (int i = std::atoi(a.substr(0, d).c_str()); i <= std::atoi(a.substr(d + 1).c_str()); ++i) v.push_back(i);
        p = q + 1;
    }
    return v;
}
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }

int main(int argc, char** argv) {
    if (!ct_iq3_supported()) { std::printf("no avx512 bf16\n"); return 1; }
    const auto cpus = parse_cpus(argc > 1 ? argv[1] : "1-7");
    const size_t pool_mib = argc > 2 ? std::atol(argv[2]) : 1024;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 3;
    const int R = argc > 4 ? std::atoi(argv[4]) : 1;
    pin(cpus[0]);
    // 1. correctness
    {
        const int64_t K = 5120, N = 96, ld = K / 256 * 98;
        std::vector<uint8_t> W((size_t)(N * ld));
        fill_blocks(W.data(), (size_t)(N * K / 256), 7);
        std::mt19937 g(3); std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<std::vector<uint16_t>> xs(8, std::vector<uint16_t>(K));
        for (auto& x : xs) for (auto& v : x) v = f2bf(nd(g));
        const uint16_t* xp[8]; for (int r = 0; r < 8; ++r) xp[r] = xs[r].data();
        for (int rr = 1; rr <= 8; ++rr) {
            std::vector<float> a((size_t)(rr * N)), b((size_t)(rr * N));
            ct_iq3_rows(W.data(), ld, K, 0, N, xp, rr, a.data(), N);
            ct_iq3_rows_ref(W.data(), ld, K, 0, N, xp, rr, b.data(), N);
            double d2 = 0, r2 = 0, mx = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = (double)a[i] - b[i]; d2 += d * d; r2 += (double)b[i] * b[i]; mx = std::fmax(mx, std::fabs(d)); }
            std::printf("check R=%d: rel l2 %.3e max abs %.3e (|ref| rms %.3e)\n", rr, std::sqrt(d2 / r2), mx, std::sqrt(r2 / a.size()));
        }
    }
    // 2. hot single thread
    for (int rr : {1, 2, 4, 8}) {
        const int64_t K = 5120, N = 128, ld = K / 256 * 98;
        std::vector<uint8_t> W((size_t)(N * ld));
        fill_blocks(W.data(), (size_t)(N * K / 256), 9);
        std::vector<uint16_t> x((size_t)(8 * K), f2bf(0.5f));
        const uint16_t* xp[8]; for (int r = 0; r < 8; ++r) xp[r] = x.data() + r * K;
        std::vector<float> y((size_t)(8 * N));
        const int reps = 400;
        ct_iq3_rows(W.data(), ld, K, 0, N, xp, rr, y.data(), N);
        const auto t0 = clk::now();
        for (int i = 0; i < reps; ++i) ct_iq3_rows(W.data(), ld, K, 0, N, xp, rr, y.data(), N);
        const double s = std::chrono::duration<double>(clk::now() - t0).count();
        std::printf("hot 1 thread R=%d: %.2f GB/s of IQ3_XXS (%.1f Gweights/s)\n", rr, (double)reps * N * ld / s / 1e9, (double)reps * N * K / s / 1e9);
    }
    // 3. cold, threads over DS41 experts
    const int64_t E = 5120, F = 2304, ldg = E / 256 * 98, ldd = F / 256 * 98;
    const size_t eb = (size_t)(2 * F * ldg + E * ldd);
    const size_t ne = pool_mib * 1048576ull / eb;
    std::vector<uint8_t> pool(ne * eb);
    {
        std::vector<std::thread> fs;
        for (int t = 0; t < 8; ++t) fs.emplace_back([&, t] { const size_t nbk = pool.size() / 98; fill_blocks(pool.data() + nbk * t / 8 * 98, nbk * (t + 1) / 8 - nbk * t / 8, 100 + t); });
        for (auto& f : fs) f.join();
    }
    const int nt = (int)cpus.size();
    std::vector<uint16_t> xg((size_t)(8 * E), f2bf(0.25f)), xd((size_t)(8 * F), f2bf(0.25f));
    std::vector<float> yg((size_t)(8 * 2 * F)), yd((size_t)(8 * E));
    std::atomic<uint64_t> bar{0};
    std::atomic<int> start{0};
    double best = 0;
    for (int it = 0; it < iters; ++it) {
        bar = 0;
        start = 0;
        clk::time_point t0, t1;
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                pin(cpus[t]);
                uint64_t ep = 0;
                auto barrier = [&] { const uint64_t tg = (++ep) * nt; bar.fetch_add(1); while (bar.load() < tg) _mm_pause(); };
                const uint16_t* xpg[8]; const uint16_t* xpd[8];
                for (int r = 0; r < 8; ++r) { xpg[r] = xg.data() + r * E; xpd[r] = xd.data() + r * F; }
                barrier();
                if (t == 0) t0 = clk::now();
                for (size_t e = 0; e < ne; ++e) {
                    const uint8_t* gu = pool.data() + e * eb; const uint8_t* dn = gu + 2 * F * ldg;
                    const int64_t a = 2 * F * t / nt, b = 2 * F * (t + 1) / nt;
                    ct_iq3_rows(gu, ldg, E, a, b, xpg, R, yg.data() + a, 2 * F);
                    barrier();
                    const int64_t c = E * t / nt, d = E * (t + 1) / nt;
                    ct_iq3_rows(dn, ldd, F, c, d, xpd, R, yd.data() + c, E);
                    barrier();
                }
                if (t == 0) t1 = clk::now();
            });
        for (auto& x : th) x.join();
        const double s = std::chrono::duration<double>(t1 - t0).count();
        const double gbs = (double)ne * eb / s / 1e9;
        best = gbs > best ? gbs : best;
        std::printf("cold %d threads R=%d: %zu experts (%.1f MB each) in %.1f ms = %.2f GB/s, %.0f us an expert\n", nt, R, ne, eb / 1e6, s * 1e3, gbs, s * 1e6 / ne);
    }
    std::printf("best %.2f GB/s\n", best);
    return 0;
}
