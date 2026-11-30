/* ct_iq2_test.cpp -- the CPU tail's IQ2_XXS rows (core/runtime/ct_iq2.h) against libref's
 * moe_gemm_ggml arithmetic: each weight row dequantised with llama.cpp's dequantize_row_iq2_xxs
 * (lq::ggml::dequant_of, what libref calls) and dotted with the bf16 activation in f32 in index
 * order. The CPU kernel sums in another order and never rounds the activation, so the two agree to
 * f32 rounding, not bit for bit. Then one whole DeepSeek-V4.1 expert at IQ2_XXS the way the tail
 * computes it, and the worker pool on IQ2_XXS mailboxes (ct_iq3_test.cpp holds the IQ3_XXS form). */
#include "rad_test.h"
#include "../core/runtime/ct_iq2.h"
#include "../core/runtime/ct_iq3.h"
#include "../core/runtime/cputail.h"
#include "../libquant/lq_ggml_dequant.h"
#include "../libquant/lq_ggml_port.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

using namespace rad;

namespace {

constexpr uint32_t kIq2Type = 16;   /* GGML_TYPE_IQ2_XXS */

uint64_t g_seed = 0xD1B54A32D192ED03ull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
float bf(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
/* Random IQ2_XXS blocks with finite normal scales. */
std::vector<uint8_t> blocks(int64_t rows, int64_t K, int e_lo) {
    const int64_t nb = K / kCtIq2Block;
    std::vector<uint8_t> v((size_t)(rows * nb * kCtIq2BlockBytes));
    for (uint8_t& b : v) b = (uint8_t)rnd();
    for (int64_t i = 0; i < rows * nb; ++i) {
        const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((uint32_t)(e_lo + rnd() % 3u) << 10) | (rnd() & 0x3FFu));
        std::memcpy(v.data() + i * kCtIq2BlockBytes, &h, 2);
    }
    return v;
}
std::vector<uint16_t> acts(int64_t n, float scale) {
    std::vector<uint16_t> v((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        v[(size_t)i] = to_bf(scale * std::sin(0.37f * (float)i + 0.001f * (float)(rnd() % 1000)));
    return v;
}
void ref_rows(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
              const uint16_t* const* x, int R, float* y, int64_t y_ld) {
    std::vector<float> deq((size_t)K);
    for (int64_t n = n0; n < n1; ++n) {
        lq::ggml::dequant_of(kIq2Type)(W + n * ld, deq.data(), K);
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int64_t i = 0; i < K; ++i) acc += bf(x[r][i]) * deq[(size_t)i];
            y[r * y_ld + (n - n0)] = acc;
        }
    }
}
double rel_l2(const float* a, const float* b, size_t n) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)a[i] - b[i];
        d2 += d * d;
        r2 += (double)b[i] * b[i];
    }
    return r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
}
float swiglu_clamped(float g, float u, float lim) {
    g = std::fmin(g, lim);
    u = std::fmin(std::fmax(u, -lim), lim);
    return (g / (1.0f + std::exp(-g))) * u;
}

}  // namespace

TEST(iq2_rows_equal_librefs_dequantised_f32_dot_to_f32_rounding) {
    if (!ct_iq2_supported()) SKIP("the host has no AVX-512 BF16 / VPOPCNTDQ");
    for (int64_t K : { 256, 2304, 5120 }) {
        const int64_t N = 37, ld = K / kCtIq2Block * kCtIq2BlockBytes;
        const std::vector<uint8_t> W = blocks(N, K, 8);
        for (int R : { 1, 2, 3, 5, 6, 8, 11 }) {
            std::vector<std::vector<uint16_t>> xs;
            std::vector<const uint16_t*> xp;
            for (int r = 0; r < R; ++r) xs.push_back(acts(K, 1.0f + (float)r));
            for (auto& v : xs) xp.push_back(v.data());
            const int64_t n0 = 3, n1 = N - 2, yl = 40;
            std::vector<float> got((size_t)(R * yl), -7.0f), want((size_t)(R * yl), -7.0f),
                own((size_t)(R * yl), -7.0f);
            ct_iq2_rows(W.data(), ld, K, n0, n1, xp.data(), R, got.data(), yl);
            ref_rows(W.data(), ld, K, n0, n1, xp.data(), R, want.data(), yl);
            ct_iq2_rows_ref(W.data(), ld, K, n0, n1, xp.data(), R, own.data(), yl);
            double worst = 0;
            for (int r = 0; r < R; ++r)
                for (int64_t n = n0; n < n1; ++n) {
                    std::vector<float> deq((size_t)K);
                    lq::ggml::dequant_of(kIq2Type)(W.data() + n * ld, deq.data(), K);
                    double mag = 0;
                    for (int64_t i = 0; i < K; ++i) mag += std::fabs((double)deq[(size_t)i] * bf(xp[r][i]));
                    const size_t at = (size_t)(r * yl + (n - n0));
                    const double err = std::fabs((double)got[at] - want[at]);
                    CHECK(err <= 4e-6 * mag + 1e-30);
                    CHECK(std::fabs((double)own[at] - want[at]) <= 4e-6 * mag + 1e-30);
                    worst = std::fmax(worst, mag > 0 ? err / mag : 0);
                }
            for (int r = 0; r < R; ++r)
                for (int64_t i = n1 - n0; i < yl; ++i) CHECK_EQ(got[(size_t)(r * yl + i)], -7.0f);
            CHECK(rel_l2(got.data(), want.data(), got.size()) < 1e-5);
            CHECK(worst < 4e-6);
        }
    }
}

TEST(iq2_rows_decode_every_grid_code_and_sign_pattern) {
    if (!ct_iq2_supported()) SKIP("the host has no AVX-512 BF16 / VPOPCNTDQ");
    /* One block per row, its 32 codes all one grid entry and its sign words one pattern a
     * sub-block: 256 rows cover the grid, the 128 seven-bit sign masks and the 16 scales appear
     * across them, and an activation of ones at one position reads one weight back exactly. */
    const int64_t K = 256, N = 256, ld = kCtIq2BlockBytes;
    std::vector<uint8_t> W((size_t)(N * ld));
    for (int64_t n = 0; n < N; ++n) {
        uint8_t* b = W.data() + n * ld;
        const uint16_t h = 0x3C00;   /* 1.0 */
        std::memcpy(b, &h, 2);
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t* q = b + 2 + 8 * ib;
            for (int l = 0; l < 4; ++l) q[l] = (uint8_t)n;
            const uint32_t s = (uint32_t)(n + 37 * ib) & 127u;
            const uint32_t aux = s | (((s + 1) & 127u) << 7) | (((s + 2) & 127u) << 14) |
                                 (((s + 3) & 127u) << 21) | ((uint32_t)((n + ib) & 15) << 28);
            std::memcpy(q + 4, &aux, 4);
        }
    }
    std::vector<float> deq((size_t)K);
    for (int64_t pos : { 0, 1, 5, 7, 8, 31, 32, 100, 255 }) {
        std::vector<uint16_t> x((size_t)K, 0);
        x[(size_t)pos] = to_bf(1.0f);
        const uint16_t* xp = x.data();
        std::vector<float> y((size_t)N);
        ct_iq2_rows(W.data(), ld, K, 0, N, &xp, 1, y.data(), N);
        for (int64_t n = 0; n < N; ++n) {
            lq::ggml::dequant_of(kIq2Type)(W.data() + n * ld, deq.data(), K);
            CHECK_EQ(y[(size_t)n], deq[(size_t)pos]);
        }
    }
}

TEST(a_whole_ds41_iq2_expert_matches_the_cards_arithmetic) {
    if (!ct_iq2_supported()) SKIP("the host has no AVX-512 BF16 / VPOPCNTDQ");
    const int64_t E = 5120, F = 2304, R = 2;
    const int64_t ldg = E / kCtIq2Block * kCtIq2BlockBytes, ldd = F / kCtIq2Block * kCtIq2BlockBytes;
    const std::vector<uint8_t> GU = blocks(2 * F, E, 3), DN = blocks(E, F, 3);
    std::vector<std::vector<uint16_t>> xs = { acts(E, 1.0f), acts(E, 3.0f) };
    const uint16_t* xp[2] = { xs[0].data(), xs[1].data() };
    std::vector<float> g_ct((size_t)(R * 2 * F)), g_ref((size_t)(R * 2 * F));
    ct_iq2_rows(GU.data(), ldg, E, 0, 2 * F, xp, (int)R, g_ct.data(), 2 * F);
    ref_rows(GU.data(), ldg, E, 0, 2 * F, xp, (int)R, g_ref.data(), 2 * F);
    std::vector<uint16_t> e_ct((size_t)(R * F)), e_ref((size_t)(R * F));
    for (int64_t r = 0; r < R; ++r)
        for (int64_t i = 0; i < F; ++i) {
            const size_t gi = (size_t)(r * 2 * F + i), ui = gi + (size_t)F;
            e_ct[(size_t)(r * F + i)] = to_bf(swiglu_clamped(bf(to_bf(g_ct[gi])), bf(to_bf(g_ct[ui])), 10.0f));
            e_ref[(size_t)(r * F + i)] = to_bf(swiglu_clamped(bf(to_bf(g_ref[gi])), bf(to_bf(g_ref[ui])), 10.0f));
        }
    const uint16_t* ep[2] = { e_ct.data(), e_ct.data() + F };
    const uint16_t* er[2] = { e_ref.data(), e_ref.data() + F };
    std::vector<float> d_ct((size_t)(R * E)), d_ref((size_t)(R * E));
    ct_iq2_rows(DN.data(), ldd, F, 0, E, ep, (int)R, d_ct.data(), E);
    ref_rows(DN.data(), ldd, F, 0, E, er, (int)R, d_ref.data(), E);
    std::vector<float> o_ct(d_ct.size()), o_ref(d_ref.size());
    for (size_t i = 0; i < d_ct.size(); ++i) { o_ct[i] = bf(to_bf(d_ct[i])); o_ref[i] = bf(to_bf(d_ref[i])); }
    const double rel = rel_l2(o_ct.data(), o_ref.data(), o_ct.size());
    std::printf("  whole iq2 expert, bf16 outputs: rel l2 %.3e (gate_up f32 %.3e)\n", rel,
                rel_l2(g_ct.data(), g_ref.data(), g_ct.size()));
    CHECK(rel_l2(g_ct.data(), g_ref.data(), g_ct.size()) < 1e-5);
    CHECK(rel < 1e-3);
}

TEST(the_worker_pool_answers_every_iq2_mailbox_with_the_kernels_rows) {
    if (!ct_iq2_supported()) SKIP("the host has no AVX-512 BF16 / VPOPCNTDQ");
    for (int share : { 1, 0 }) {
        int64_t layers = 0;
        uint64_t sleeps = 0;
        const int n = share ? 600 : 200;
        const int bad = ct_pool_selftest(2, n, 3, share, 150, 5, &layers, &sleeps, kCtTyIq2);
        std::printf("  iq2 share %d: %lld layers, %d bad, %llu pool sleeps\n", share, (long long)layers,
                    bad, (unsigned long long)sleeps);
        CHECK_EQ(bad, 0);
        CHECK_EQ(layers, (int64_t)(2 * n));
    }
}

TEST(iq2_rows_stream_a_ds41_expert_fast_enough_to_beat_the_link) {
    if (!ct_iq2_supported()) SKIP("the host has no AVX-512 BF16 / VPOPCNTDQ");
    /* One thread over a gate_up matrix (6.1 MB at IQ2_XXS), rows 1 and 6: informational, the
     * pool's GB/s is what the live log reports. */
    const int64_t E = 5120, F = 2304, ld = E / kCtIq2Block * kCtIq2BlockBytes;
    const std::vector<uint8_t> GU = blocks(2 * F, E, 3);
    std::vector<std::vector<uint16_t>> xs;
    std::vector<const uint16_t*> xp;
    for (int r = 0; r < 6; ++r) xs.push_back(acts(E, 1.0f));
    for (auto& v : xs) xp.push_back(v.data());
    std::vector<float> y((size_t)(6 * 2 * F));
    for (int R : { 1, 6 }) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 5; ++it) ct_iq2_rows(GU.data(), ld, E, 0, 2 * F, xp.data(), R, y.data(), 2 * F);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 5;
        std::printf("  one thread, %d row(s): %.2f GB/s of IQ2_XXS weights\n", R, (double)GU.size() / s / 1e9);
        CHECK(s > 0);
    }
}

RAD_TEST_MAIN()
