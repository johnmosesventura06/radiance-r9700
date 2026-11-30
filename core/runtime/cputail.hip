/* cputail.hip -- the CPU tail's two kernels (see cputail.h): ct_post after the scatter, ct_merge
 * after the routed down GEMM. Both take only arguments that are the same at every play, so a
 * recorded pass records them like any other dispatch. */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "cputail.h"

namespace {

constexpr int kPostThreads = 512;

/* Exclusive prefix of `v` over the block, every thread calling; `*tot` gets the sum. */
__device__ int ct_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

/* ct_post: expert e (thread e) owns the sorted rows gg_md_kernel gives it -- libref's search, the
 * last offset <= i, so expert 0 from row 0 and the last expert up to T. A routed expert whose
 * gate_up and down entries both point into the pool, every row live, is a CPU job: its rows are
 * marked dead (-1) so the card's GEMMs skip them, and the mailbox names them. */
__global__ __launch_bounds__(kPostThreads) void ct_post(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::CtPools pools, const uint16_t* __restrict__ x, int rows, int n_embd, int top_k, int cap,
    int check, rad::CtBox* box, rad::CtCtl* ctl, int layer) {
    __shared__ int s_sorted[rad::kCtMaxSlots];
    __shared__ int s_w[33];
    __shared__ int s_dead;
    const int tid = threadIdx.x;
    /* A merge timed out earlier: the tail is off, every expert stays on the card. */
    if (tid == 0) {
        s_dead = __hip_atomic_load(&ctl->dead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0;
        ctl->layer = layer;
        if (s_dead) ctl->n_list = 0;
    }
    __syncthreads();
    if (s_dead) return;
    for (int i = tid; i < T; i += blockDim.x) s_sorted[i] = sorted[i];
    __syncthreads();
    int c0 = 0, cnt = 0, host = 0;
    uint64_t p[2] = { 0, 0 };
    if (tid < ne && map) {
        int a = tid == 0 ? 0 : eoff[tid];
        int b = tid == ne - 1 ? T : eoff[tid + 1];
        a = a < 0 ? 0 : (a > T ? T : a);
        b = b < a ? a : (b > T ? T : b);
        /* The last expert's range runs to T, over the slots the scatter dropped (another rank's
         * experts under expert parallelism, -1 at the end): those are no one's rows. */
        while (b > a && s_sorted[b - 1] < 0) --b;
        c0 = a;
        cnt = b - a;
        if (cnt > 0) {
            host = 1;
            for (int k = 0; k < 2; ++k) {
                void* const* ent = (void* const*)__hip_atomic_load(
                    (uint64_t*)&map[(size_t)tid * 2 + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!ent) { host = 0; break; }
                p[k] = (uint64_t)(uintptr_t)*ent;
                if (!ct_in_pool(p[k], pools)) { host = 0; break; }
            }
            for (int i = 0; host && i < cnt; ++i)
                if (s_sorted[c0 + i] < 0 || s_sorted[c0 + i] >= rows * top_k) host = 0;
        }
    }
    int n_host = 0;
    const int hpos = ct_scan(host, s_w, &n_host);
    const int eff = host && hpos < cap && hpos < rad::kCtMaxJobs;
    int nj = 0, nl = 0;
    const int j = ct_scan(eff, s_w, &nj);
    const int lpos = ct_scan(eff ? cnt : 0, s_w, &nl);
    if (eff) {
        rad::CtJob jb;
        jb.gu = p[0]; jb.dn = p[1]; jb.row0 = c0; jb.n = cnt;
        box->jobs[j] = jb;
        for (int i = 0; i < cnt; ++i) {
            box->slot[c0 + i] = s_sorted[c0 + i];
            ctl->list[lpos + i] = c0 + i;
            if (!check) sorted[c0 + i] = -1;
        }
    }
    if (tid == 0) ctl->n_list = nj > 0 ? nl : 0;
    if (nj > 0) {
        /* The pass's activation rows: n_embd bf16 each. */
        const int nq = rows * n_embd / 8;
        for (int i = tid; i < nq; i += blockDim.x) ((uint4*)box->x)[i] = ((const uint4*)x)[i];
        if (tid == 0) {
            box->n_jobs = nj; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->check = check;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && nj > 0) {
        const uint32_t s = ctl->ctr + 1;
        ctl->ctr = s;
        __threadfence_system();
        __hip_atomic_store((uint32_t*)&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks = 16;

__device__ __forceinline__ float ct_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t ct_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
/* IEEE half -> float exactly (lq::ggml::f16_to_f32). */
__device__ __forceinline__ float ct_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sub = __uint_as_float(__float_as_uint((float)m * 0x1p-24f) | s);
    const uint32_t nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : __uint_as_float(nb);
}

/* One IQ3_XXS row (nb blocks at `w`, host memory over the link) against f32 `xs` (LDS). */
__device__ float ct_iq3_dot(const uint8_t* w, const float* xs, int nb, const uint32_t* grid) {
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t)b * 98;
        const float d = ct_h2f((uint32_t)blk[0] | ((uint32_t)blk[1] << 8));
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* sa = blk + 66 + 4 * ib;
            const uint32_t aux = (uint32_t)sa[0] | ((uint32_t)sa[1] << 8) | ((uint32_t)sa[2] << 16) |
                                 ((uint32_t)sa[3] << 24);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            const float* xb = xs + b * 256 + ib * 32;
            for (int l = 0; l < 4; ++l) {
                const uint32_t sx = (aux >> (7 * l)) & 127u;
                const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
                const uint32_t g0 = grid[blk[2 + 8 * ib + 2 * l]], g1 = grid[blk[2 + 8 * ib + 2 * l + 1]];
                for (int t = 0; t < 8; ++t) {
                    const float m = db * (float)(((t < 4 ? g0 : g1) >> (8 * (t & 3))) & 0xffu);
                    acc = fmaf((sg >> t) & 1u ? -m : m, xb[8 * l + t], acc);
                }
            }
        }
    }
    return acc;
}

/* One IQ2_XXS row (nb blocks of 66 bytes at `w`, host memory over the link) against f32 `xs`. */
__device__ float ct_iq2_dot(const uint8_t* w, const float* xs, int nb, const uint64_t* grid) {
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t)b * 66;
        const float d = ct_h2f((uint32_t)blk[0] | ((uint32_t)blk[1] << 8));
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* q = blk + 2 + 8 * ib;
            const uint32_t aux = (uint32_t)q[4] | ((uint32_t)q[5] << 8) | ((uint32_t)q[6] << 16) |
                                 ((uint32_t)q[7] << 24);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
            const float* xb = xs + b * 256 + ib * 32;
            for (int l = 0; l < 4; ++l) {
                const uint32_t sx = (aux >> (7 * l)) & 127u;
                const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
                const uint64_t g = grid[q[l]];
                for (int t = 0; t < 8; ++t) {
                    const float m = db * (float)((g >> (8 * t)) & 0xffu);
                    acc = fmaf((sg >> t) & 1u ? -m : m, xb[8 * l + t], acc);
                }
            }
        }
    }
    return acc;
}
/* A projection's row by its type (kCtTyIq3 / kCtTyIq2). */
__device__ __forceinline__ float ct_dot(int ty, const uint8_t* w, const float* xs, int nb,
                                        const rad::CtCtl* ctl) {
    return ty == rad::kCtTyIq2 ? ct_iq2_dot(w, xs, nb, ctl->grid2) : ct_iq3_dot(w, xs, nb, ctl->grid);
}

__device__ __forceinline__ float ct_swiglu(float g, float u, float lim, int step) {
    if (lim > 0.f) {
        u = fminf(fmaxf(u, -lim), lim);
        if (step) return fminf(g / (1.0f + expf(-g)), lim) * u;
        g = fminf(g, lim);
    }
    return (g / (1.0f + expf(-g))) * u;
}

constexpr int kFbX = rad::kCtMaxEmbd;     /* f32 activation row in LDS */

/* The on-card fallback for one job, by one block, reading the weights over the link: the GEMMs'
 * arithmetic (dequantise to f32, f32 FMA), gate_up rounded to bf16, SwiGLU rounded to bf16, down
 * rounded to bf16 into `edn`. Only after a timeout. `fb` holds the job rows' gate_up outputs. */
__device__ void ct_fallback_job(const rad::CtBox* box, const rad::CtJob& jb, const rad::CtCtl* ctl,
                                float* fb, uint16_t* edn, int n_embd, int n_ff, float lim, int step,
                                float* s_x, int wty) {
    const int tg = wty & 0xff, td = (wty >> 8) & 0xff;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int top_k = box->top_k, nbg = n_embd / 256, nbd = n_ff / 256;
    const size_t rbg = (size_t)nbg * (tg == rad::kCtTyIq2 ? 66 : 98),
                 rbd = (size_t)nbd * (td == rad::kCtTyIq2 ? 66 : 98);
    const uint8_t* WG = (const uint8_t*)(uintptr_t)jb.gu;
    const uint8_t* WD = (const uint8_t*)(uintptr_t)jb.dn;
    for (int r = 0; r < jb.n; ++r) {
        const int row = jb.row0 + r;
        const int t = box->slot[row] / top_k;
        float* g = fb + (size_t)row * (2 * rad::kCtMaxFf);
        for (int i = tid; i < n_embd; i += nt) s_x[i] = ct_bf(box->x[(size_t)t * n_embd + i]);
        __syncthreads();
        for (int o = tid; o < 2 * n_ff; o += nt) g[o] = ct_bf(ct_f2bf(ct_dot(tg, WG + (size_t)o * rbg, s_x, nbg, ctl)));
        __syncthreads();
        for (int i = tid; i < n_ff; i += nt) s_x[i] = ct_bf(ct_f2bf(ct_swiglu(g[i], g[n_ff + i], lim, step)));
        __syncthreads();
        for (int o = tid; o < n_embd; o += nt)
            edn[(size_t)row * n_embd + o] = ct_f2bf(ct_dot(td, WD + (size_t)o * rbd, s_x, nbd, ctl));
        __syncthreads();
    }
}

__global__ __launch_bounds__(kMergeThreads) void ct_merge(rad::CtCtl* ctl, const uint32_t* done,
                                                          const uint16_t* plane, uint16_t* edn,
                                                          int32_t* sorted, int n_embd, int check,
                                                          rad::CtStats* host_st,
                                                          const rad::CtBox* box, float* fb,
                                                          unsigned long long limit,
                                                          int max_timeouts, int n_ff,
                                                          float lim, int step, int wty) {
    const int n = ctl->n_list;
    if (n <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    __shared__ double s_d2[kMergeThreads / 32], s_r2[kMergeThreads / 32], s_mx[kMergeThreads / 32];
    __shared__ __attribute__((aligned(16))) float s_x[kFbX];
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            /* Block 0 waits for the CPU and tells the others, so every block takes the same path. */
            const uint64_t t0 = wall_clock64();
            uint64_t t1 = t0;
            while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                t1 = wall_clock64();
                if (t1 - t0 > limit) { ok = 0; break; }
                __builtin_amdgcn_s_sleep(8);
            }
            if (!ok) {
                const unsigned long long t = ++ctl->st.timeouts;
                __hip_atomic_store(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->fallback_jobs, (uint32_t)box->n_jobs, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->wait_ticks, (unsigned long long)(t1 - t0), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                if (t >= (unsigned long long)max_timeouts) {
                    ctl->dead = 1;
                    __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                __hip_atomic_store(&host_st->timeouts, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    const int w64 = n_embd / 4;
    if (!s_ok) {
        /* Late CPU: in check mode the card already computed these rows; otherwise compute them. */
        if (check) return;
        const int nj = box->n_jobs;
        for (int j = blockIdx.x; j < nj; j += gridDim.x) {
            const rad::CtJob jb = box->jobs[j];
            ct_fallback_job(box, jb, ctl, fb, edn, n_embd, n_ff, lim, step, s_x, wty);
            if (threadIdx.x == 0)
                for (int r = 0; r < jb.n; ++r) sorted[jb.row0 + r] = box->slot[jb.row0 + r];
        }
        return;
    }
    if (!check) {
        for (int r = blockIdx.x; r < n; r += gridDim.x) {
            const int row = ctl->list[r];
            const uint64_t* src = (const uint64_t*)(plane + (size_t)row * n_embd);
            uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
            for (int w = threadIdx.x; w < w64; w += blockDim.x)
                dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if (threadIdx.x == 0) sorted[row] = box->slot[row];
        }
        return;
    }
    /* Check: one block (the launcher's grid), compare the CPU's rows with the card's. */
    double d2 = 0, r2 = 0, mx = 0, worst = 0;
    for (int r = 0; r < n; ++r) {
        const int row = ctl->list[r];
        const uint16_t* src = plane + (size_t)row * n_embd;
        const uint16_t* ref = edn + (size_t)row * n_embd;
        double rd2 = 0, rr2 = 0;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const uint16_t a = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const double fa = (double)ct_bf(a), fr = (double)ct_bf(ref[i]);
            const double d = fa - fr;
            rd2 += d * d;
            rr2 += fr * fr;
            if (fabs(d) > mx) mx = fabs(d);
        }
        for (int o = warpSize / 2; o > 0; o >>= 1) {
            rd2 += __shfl_down(rd2, o, warpSize);
            rr2 += __shfl_down(rr2, o, warpSize);
        }
        const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
        __syncthreads();
        if (lane == 0) { s_d2[wave] = rd2; s_r2[wave] = rr2; }
        __syncthreads();
        if (threadIdx.x == 0) {
            double a = 0, b = 0;
            for (int w = 0; w < (int)(blockDim.x / warpSize); ++w) { a += s_d2[w]; b += s_r2[w]; }
            d2 += a;
            r2 += b;
            const double rel = b > 0 ? sqrt(a / b) : (a > 0 ? 1.0 : 0.0);
            if (rel > worst) worst = rel;
        }
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) mx = fmax(mx, __shfl_down(mx, o, warpSize));
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    __syncthreads();
    if (lane == 0) s_mx[wave] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 0; w < (int)(blockDim.x / warpSize); ++w) mx = fmax(mx, s_mx[w]);
        rad::CtStats& st = ctl->st;
        st.sum_d2 += d2;
        st.sum_r2 += r2;
        if (mx > st.max_abs) st.max_abs = mx;
        if (worst > st.max_row_rel) st.max_row_rel = worst;
        st.checked_rows += (unsigned long long)n;
        __hip_atomic_store(&host_st->sum_d2, st.sum_d2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->sum_r2, st.sum_r2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->max_abs, st.max_abs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->max_row_rel, st.max_row_rel, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->checked_rows, st.checked_rows, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int T, int ne, void* const* map,
                                  rad::CtPools pools, const uint16_t* x, int rows, int n_embd,
                                  int top_k, int cap, int check, rad::CtBox* box, rad::CtCtl* ctl,
                                  int layer, void* stream) {
    if (ne > kPostThreads || T > rad::kCtMaxSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || n_embd % 8)
        return -1;
    hipLaunchKernelGGL(ct_post, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream, eoff, sorted, T,
                       ne, map, pools, x, rows, n_embd, top_k, cap, check, box, ctl, layer);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int32_t* sorted, int n_embd, int check,
                                   rad::CtStats* host_st, const rad::CtBox* box, float* fb,
                                   unsigned long long limit, int max_timeouts, int n_ff,
                                   float swiglu_limit, int swiglu_step, int wty, void* stream) {
    if (n_embd % 256 || n_embd > rad::kCtMaxEmbd || n_ff % 256 || n_ff > rad::kCtMaxFf) return -1;
    hipLaunchKernelGGL(ct_merge, dim3(check ? 1 : kMergeBlocks), dim3(kMergeThreads), 0,
                       (hipStream_t)stream, ctl, done, plane, edn, sorted, n_embd, check, host_st,
                       box, fb, limit, max_timeouts, n_ff, swiglu_limit, swiglu_step, wty);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
