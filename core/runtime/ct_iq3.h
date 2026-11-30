/* ct_iq3.h -- IQ3_XXS weight rows against bf16 activation rows on the CPU, for the CPU tail
 * (cputail.h) on the GGUF-block MoE path (DeepSeek-V4.1's routed experts).
 *
 * A weight row is K / 256 llama.cpp blocks of 98 bytes (d f16, 64 grid codes, eight aux words: four
 * seven-bit sign masks and a four-bit scale each), the native form `moe_gemm_ggml` reads. The
 * activations stay bf16: no quantiser. Each 32-value sub-block's weights are decoded to bf16
 * exactly (grid * sign, every value an integer of at most 62, so bf16 holds it) by eight 64-bit
 * loads from a 2 KiB table of the grid in bf16, the signs applied as a 16-bit mask from the aux words
 * (seven bits and their parity, VPOPCNTDQ), then VDPBF16PS against the activation's 32 values and
 * one FMA by the sub-block's scale d * (0.5 + s) * 0.5. Every product is exact in f32 and the sums
 * are f32: the card's arithmetic (dequantise to f32, f32 FMA) up to summation order, with no
 * activation rounding at all (llama.cpp's CPU path quantises the activation to q8_K).
 *
 * AVX-512 F/BW/VL, BF16 and VPOPCNTDQ (Zen 4/5, Sapphire Rapids); ct_iq3_supported() says so.
 */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kCtIq3MaxR = 8;            /* activation rows a call */
constexpr int kCtIq3Block = 256;         /* values a block */
constexpr int kCtIq3BlockBytes = 98;

bool ct_iq3_supported();

/* y[r * y_ld + (n - n0)] = sum_k W[n][k] x_r[k] for rows n in [n0, n1) and r < R (1..8). W's rows
 * are `ld` bytes apart, each K / 256 blocks; x_r holds K bf16 values. */
void ct_iq3_rows(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                 const uint16_t* const* x, int R, float* y, int64_t y_ld);

/* The same by libref's arithmetic, scalar: each row dequantised to f32 with llama.cpp's
 * dequantize_row_iq3_xxs formula, then dotted with the row in f32 in index order. */
void ct_iq3_rows_ref(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                     const uint16_t* const* x, int R, float* y, int64_t y_ld);

}  /* namespace rad */
