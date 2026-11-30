/* ct_iq2.cpp -- IQ2_XXS rows against bf16 rows on the CPU (see ct_iq2.h). */
#include "ct_iq2.h"

#include "lq_ggml_port.h"   /* lq::ggml::iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs (MIT, the ggml authors) */

#include <cstring>
#include <immintrin.h>

namespace rad {

namespace {

/* The grid in bf16: entry i's eight bytes as eight bf16 values, v[2i] lanes 0-3, v[2i+1] lanes
 * 4-7, lane j at bits 16j. The grid's bytes (8, 25, 43) are exact in bf16. */
struct Grid16x8 {
    alignas(64) uint64_t v[512];
    Grid16x8() {
        for (int i = 0; i < 256; ++i) {
            const uint64_t g = lq::ggml::iq2xxs_grid[i];
            for (int h = 0; h < 2; ++h) {
                uint64_t e = 0;
                for (int j = 0; j < 4; ++j) {
                    const float f = (float)((g >> (8 * (4 * h + j))) & 0xffu);
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    e |= (uint64_t)(u >> 16) << (16 * j);
                }
                v[2 * i + h] = e;
            }
        }
    }
};
const Grid16x8& grid16x8() {
    static const Grid16x8 g;
    return g;
}

float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        float f = (float)m * 0x1p-24f;
        std::memcpy(&u, &f, 4);
        u |= s;
    } else if (e == 0x1f) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

#define CT_IQ2_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,avx512vpopcntdq,f16c")))

/* Rows [n0, n1) against R activation rows. */
template <int R>
CT_IQ2_TARGET void rows_t(const uint8_t* W, int64_t ld, int nb, int64_t n0, int64_t n1,
                          const uint16_t* const* x, float* y, int64_t y_ld) {
    const long long* G = (const long long*)grid16x8().v;
    /* The block's 64 code bytes as 16 dwords: dword 2 ib holds sub-block ib's four grid codes,
     * dword 2 ib + 1 its sign masks and scale. */
    const __m512i idx_lo = _mm512_set_epi32(7, 7, 7, 7, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1);
    const __m512i idx_hi = _mm512_set_epi32(15, 15, 15, 15, 13, 13, 13, 13, 11, 11, 11, 11, 9, 9, 9, 9);
    const __m512i idx_sc = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 15, 13, 11, 9, 7, 5, 3, 1);
    const __m512i shv = _mm512_set_epi32(21, 14, 7, 0, 21, 14, 7, 0, 21, 14, 7, 0, 21, 14, 7, 0);
    const __m512i m127 = _mm512_set1_epi32(127), one = _mm512_set1_epi32(1);
    const __m512i sgn = _mm512_set1_epi16((short)0x8000);
    const __m256 half = _mm256_set1_ps(0.5f);
    const uint16_t* xr[R];
    for (int r = 0; r < R; ++r) xr[r] = x[r];
    for (int64_t n = n0; n < n1; ++n) {
        const uint8_t* row = W + n * ld;
        __m512 acc[R];
        for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (int64_t)b * kCtIq2BlockBytes;
            /* Two rows ahead: the stream the hardware prefetcher also follows, kept full. */
            _mm_prefetch((const char*)(blk + 2 * ld), _MM_HINT_T0);
            _mm_prefetch((const char*)(blk + 2 * ld + 64), _MM_HINT_T0);
            const __m512i q = _mm512_loadu_si512((const void*)(blk + 2));
            __m512i s0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_lo, q), shv), m127);
            __m512i s1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_hi, q), shv), m127);
            s0 = _mm512_or_si512(s0, _mm512_slli_epi32(_mm512_and_si512(_mm512_popcnt_epi32(s0), one), 7));
            s1 = _mm512_or_si512(s1, _mm512_slli_epi32(_mm512_and_si512(_mm512_popcnt_epi32(s1), one), 7));
            alignas(32) uint32_t mk[8];
            _mm_store_si128((__m128i*)(void*)mk, _mm512_cvtepi32_epi8(s0));
            _mm_store_si128((__m128i*)(void*)(mk + 4), _mm512_cvtepi32_epi8(s1));
            /* db = d (0.5 + s) 0.25 per sub-block: the card's (gg_h2f(d) * (0.5f + s) * 0.25f) to
             * the bit, a power-of-two factor commuting with the rounding. */
            const __m256i aux = _mm512_castsi512_si256(_mm512_permutexvar_epi32(idx_sc, q));
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = _cvtsh_ss(dh);
            alignas(32) float db[8];
            _mm256_store_ps(db, _mm256_mul_ps(_mm256_set1_ps(d * 0.25f),
                                              _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(aux, 28)), half)));
            const uint16_t* xo[R];
            for (int r = 0; r < R; ++r) xo[r] = xr[r] + (int64_t)b * kCtIq2Block;
#pragma GCC unroll 8
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* cc = blk + 2 + 8 * ib;
                const long long* g0 = G + 2 * cc[0];
                const long long* g1 = G + 2 * cc[1];
                const long long* g2 = G + 2 * cc[2];
                const long long* g3 = G + 2 * cc[3];
                __m512i w = _mm512_set_epi64(g3[1], g3[0], g2[1], g2[0], g1[1], g1[0], g0[1], g0[0]);
                w = _mm512_xor_si512(w, _mm512_maskz_mov_epi16(_cvtu32_mask32(mk[ib]), sgn));
                const __m512 dbb = _mm512_set1_ps(db[ib]);
#pragma GCC unroll 8
                for (int r = 0; r < R; ++r) {
                    const __m512i xv = _mm512_loadu_si512((const void*)(xo[r] + 32 * ib));
                    const __m512 p = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)w, (__m512bh)xv);
                    acc[r] = _mm512_fmadd_ps(p, dbb, acc[r]);
                }
            }
        }
        for (int r = 0; r < R; ++r) y[r * y_ld + (n - n0)] = _mm512_reduce_add_ps(acc[r]);
    }
}

}  // namespace

bool ct_iq2_supported() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512vpopcntdq") &&
           __builtin_cpu_supports("f16c");
}

void ct_iq2_rows(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                 const uint16_t* const* x, int R, float* y, int64_t y_ld) {
    const int nb = (int)(K / kCtIq2Block);
    if (n1 <= n0 || nb <= 0) return;
    for (int r0 = 0; r0 < R; r0 += kCtIq2MaxR) {
        const int rr = R - r0 < kCtIq2MaxR ? R - r0 : kCtIq2MaxR;
        const uint16_t* const* xx = x + r0;
        float* yy = y + (int64_t)r0 * y_ld;
        switch (rr) {
        case 1: rows_t<1>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        case 2: rows_t<2>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        case 3: rows_t<3>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        case 4: rows_t<4>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        case 5: rows_t<5>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        case 6: rows_t<6>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        case 7: rows_t<7>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        default: rows_t<8>(W, ld, nb, n0, n1, xx, yy, y_ld); break;
        }
    }
}

void ct_iq2_rows_ref(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                     const uint16_t* const* x, int R, float* y, int64_t y_ld) {
    const int64_t nb = K / kCtIq2Block;
    float wv[kCtIq2Block];
    for (int64_t n = n0; n < n1; ++n) {
        float acc[64] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = W + n * ld + b * kCtIq2BlockBytes;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = h2f(dh);
            float* o = wv;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* q = blk + 2 + 8 * ib;
                uint32_t a1;
                std::memcpy(&a1, q + 4, 4);
                const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g = lq::ggml::iq2xxs_grid[q[l]];
                    const uint8_t sg = lq::ggml::ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j)
                        o[j] = db * (float)((g >> (8 * j)) & 0xffu) * (sg & lq::ggml::kmask_iq2xs[j] ? -1.f : 1.f);
                    o += 8;
                }
            }
            for (int r = 0; r < R && r < 64; ++r) {
                float a = acc[r];
                const uint16_t* xb = x[r] + b * kCtIq2Block;
                for (int i = 0; i < kCtIq2Block; ++i) a += wv[i] * bf2f(xb[i]);
                acc[r] = a;
            }
        }
        for (int r = 0; r < R && r < 64; ++r) y[r * y_ld + (n - n0)] = acc[r];
    }
}

}  /* namespace rad */
