/* ct_iq2.h -- IQ2_XXS weight rows against bf16 activation rows on the CPU, for the CPU tail
 * (cputail.h) on the GGUF-block MoE path: the IQ2_XXS form of ct_iq3.h, by the same recipe.
 *
 * A weight row is K / 256 llama.cpp blocks of 66 bytes (d f16, then eight 8-byte groups, one per
 * 32 values: four grid codes, then a word of four seven-bit sign masks and a four-bit scale), the
 * native form `moe_gemm_ggml` reads. Each 32-value sub-block's weights are decoded to bf16 exactly
 * (grid * sign, every value one of 8, 25, 43) by eight 64-bit loads from a 4 KiB table of the grid
 * in bf16 (eight values an entry), the signs applied as a 32-bit mask (seven bits and their parity,
 * VPOPCNTDQ), then VDPBF16PS against the activation's 32 values and one FMA by the sub-block's
 * scale d * (0.5 + s) * 0.25. Every product is exact in f32 and the sums are f32: the card's
 * arithmetic (dequantise to f32, f32 FMA) up to summation order, with no activation rounding.
 *
 * AVX-512 F/BW/VL, BF16 and VPOPCNTDQ (Zen 4/5, Sapphire Rapids); ct_iq2_supported() says so.
 */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kCtIq2MaxR = 8;            /* activation rows a call */
constexpr int kCtIq2Block = 256;         /* values a block */
constexpr int kCtIq2BlockBytes = 66;

bool ct_iq2_supported();

/* y[r * y_ld + (n - n0)] = sum_k W[n][k] x_r[k] for rows n in [n0, n1) and r < R (any R >= 1).
 * W's rows are `ld` bytes apart, each K / 256 blocks; x_r holds K bf16 values. */
void ct_iq2_rows(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                 const uint16_t* const* x, int R, float* y, int64_t y_ld);

/* The same by libref's arithmetic, scalar: each row dequantised to f32 with llama.cpp's
 * dequantize_row_iq2_xxs formula, then dotted with the row in f32 in index order. */
void ct_iq2_rows_ref(const uint8_t* W, int64_t ld, int64_t K, int64_t n0, int64_t n1,
                     const uint16_t* const* x, int R, float* y, int64_t y_ld);

}  /* namespace rad */
