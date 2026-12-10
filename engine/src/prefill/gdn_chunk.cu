// src/prefill/gdn_chunk.cu - see include/strata/prefill/gdn_chunk.hpp for the math and the contract.
//
// Three kernels, the same three stages as llama.cpp-v100's gdn-chunk-sm70 (cumsum / kkt / fwd), hand-written
// plain CUDA - FP32 throughout, no FP16 staging and no tensor cores yet (the TileLang m8n8k4 output of the
// reference is a later, speed-only step).  What the chunking buys is the shape of the serial chain: T tokens
// become T/64 chunk steps, each step a batch of dense matmuls over 64 tokens instead of one token's rank-1
// update behind two __syncthreads.
//
// Per CTA: one (v head, 32-column slice) of the state, all chunks in order (the state slice lives in
// registers - the chunk-serial scan of the reference's fwd kernel).  The per-chunk 64x64 matrices A and P are
// computed once per (chunk, head) by the kkt kernel and read by the four column slices.
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/kernels/gdn_pairing.hpp"

#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <mma.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;  // as src/prefill/kernels.cu
#if defined(__HIPCC__)
constexpr int KKT_SMEM_BYTES = 2 * 64 * strata::core::kCompiledGeometry.ssm_state_size * (int) sizeof(float);   // 64 KiB: the HIP workgroup LDS limit (swizzled tiles, no row pad)
#else
constexpr int KKT_SMEM_BYTES = 2 * 64 * (strata::core::kCompiledGeometry.ssm_state_size + 1) * (int) sizeof(float);
#endif
constexpr int CH = 64;                              // tokens per chunk (the reference's chunk)
constexpr int NS = 32;                               // value columns per fwd CTA
constexpr int NSE = S / NS;                          // 4 slices per head
constexpr int SEG = 32;                              // chunks per pipeline segment (sizes the workspace)
// the wmma kernel's dynamic shared memory: Ks/Qs f16, W16 f16, Ug f32 (Gram scratch / U out), As/Ps f16,
// dlt f32 and its f16 image - 84 KB, past the 48 KB default (opt-in), under the 96 KB Volta ceiling
constexpr int WMMA_SMEM = (2 * CH * S + S * NS) * (int) sizeof(__half) + S * NS * (int) sizeof(float) +
                          2 * CH * CH * (int) sizeof(__half) + CH * NS * (int) sizeof(float) +
                          CH * NS * (int) sizeof(__half);

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_chunk %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// g_cumsum[lt * HV + h] = inclusive cumsum of gate over the segment's tokens (lt = segment-local token).
// One block of 64 per (chunk, head): a Kogge-Stone scan of 64 values, two tokens' worth of nothing.
__global__ void __launch_bounds__(CH) gdn_chunk_cumsum_kernel(float* __restrict__ gcum,
                                                              const float* __restrict__ gate, int ntok) {
    const int h = blockIdx.y;
    const int lt = blockIdx.x * CH + threadIdx.x;
    __shared__ float sh[CH];
    sh[threadIdx.x] = lt < ntok ? gate[(size_t) lt * HV + h] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int off = 1; off < CH; off <<= 1) {
        const float add = threadIdx.x >= off ? sh[threadIdx.x - off] : 0.0f;
        __syncthreads();
        sh[threadIdx.x] += add;
        __syncthreads();
    }
    if (lt < ntok) gcum[(size_t) lt * HV + h] = sh[threadIdx.x];
}

// Per (chunk, head): the decayed Gram matrices the fwd kernel's solve and output sum read,
//   A[t][s] = beta_t exp(c_t - c_s) (k_t . k_s)  for s < t   (the (I + strict_lower) solve matrix)
//   P[t][s] = exp(c_t - c_s) (q_t . k_s)          for s <= t  (the output sum)
// in f32 (CH x CH per chunk-head; the upper triangle of A and P is never written and never read).  Every
// decay factor is a decay from a LATER token back to an EARLIER one - <= 1 for a real GDN gate - so nothing
// here can overflow, and delta stays O(beta v) in the fwd solve (gdn_chunk.hpp derives the form).
template <bool INV>
__global__ void __launch_bounds__(128) gdn_chunk_kkt_kernel(float* __restrict__ A, float* __restrict__ P,
                                                            const float* __restrict__ h,
                                                            const float* __restrict__ beta,
                                                            const float* __restrict__ gcum, int nchunks) {
    // 2 * CH * SP f32: the k and q tiles (opt-in, > 48 KB).  SP pads the row so the dot loop's row-strided
    // reads do not all land in one shared bank (S = 128 floats is a whole number of bank rows).
#if defined(__HIPCC__)
    // HIP: a workgroup has 64 KiB of LDS, so the two tiles are exactly 2 * CH * S floats (no row pad); the bank spread comes from XOR-ing the low 5 bits of the column with the row
    constexpr int SP = S;
#define KKT_AT(row, col) ((row) * SP + ((col) ^ ((row) & 31)))
#else
    constexpr int SP = S + 1;
#define KKT_AT(row, col) ((row) * SP + (col))
#endif
    extern __shared__ float sh[];
    float* ks = sh;
    float* qs = sh + CH * SP;
    const int hh = blockIdx.y, ch = blockIdx.x, qh = STRATA_GDN_QH(hh, HK, HV);
    const int64_t base = (size_t) ch * CH;
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
    for (int i = threadIdx.x; i < CH * S; i += blockDim.x) {
        const int t = i / S, j = i % S;
        ks[KKT_AT(t, j)] = kh[(size_t) t * C + j];
        qs[KKT_AT(t, j)] = qh_[(size_t) t * C + j];
    }
    __syncthreads();
    float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
    float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
    for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
        const int t = p / CH, s = p % CH;
        if (s > t) continue;
        const float dec = expf(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
        float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 4
        for (int i = 0; i < S; i += 2) {
            pq = fmaf(qs[KKT_AT(t, i)], ks[KKT_AT(s, i)], pq);
            pq1 = fmaf(qs[KKT_AT(t, i + 1)], ks[KKT_AT(s, i + 1)], pq1);
        }
        Pp[t * CH + s] = (pq + pq1) * dec;
        if (s < t) {
            float pk = 0.0f, pk1 = 0.0f;
#pragma unroll 4
            for (int i = 0; i < S; i += 2) {
                pk = fmaf(ks[KKT_AT(t, i)], ks[KKT_AT(s, i)], pk);
                pk1 = fmaf(ks[KKT_AT(t, i + 1)], ks[KKT_AT(s, i + 1)], pk1);
            }
            const float a = (pk + pk1) * dec * beta[(base + t) * HV + hh];
            if (INV) sh[2 * CH * SP + t * (CH + 1) + s] = a;
            else Ap[t * CH + s] = a;
        }
    }
    if (INV) {   // q4dev: T = (I + A)^-1 (unit lower triangular), column j by thread j, written over A (fwd2 reads T)
        __syncthreads();   // every A entry is in shared memory; the q tile is free for T
        const float* As = sh + 2 * CH * SP;
        float* Ts = qs;   // [CH][CH + 1]
        const int j = threadIdx.x;
        if (j < CH) {
            for (int i = 1; i < CH; ++i) {
                if (i <= j) continue;
                float acc = -As[i * (CH + 1) + j], acc1 = 0.0f;
                for (int s2 = j + 1; s2 < i; s2 += 2) {
                    acc = fmaf(-As[i * (CH + 1) + s2], Ts[s2 * (CH + 1) + j], acc);
                    if (s2 + 1 < i) acc1 = fmaf(-As[i * (CH + 1) + s2 + 1], Ts[(s2 + 1) * (CH + 1) + j], acc1);
                }
                Ts[i * (CH + 1) + j] = acc + acc1;
            }
        }
        __syncthreads();
        for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
            const int t = p / CH, s2 = p % CH;
            if (s2 < t) Ap[t * CH + s2] = Ts[t * (CH + 1) + s2];
        }
    }
}

// The chunk-serial scan: one CTA per (v head, 32-column slice), state in registers, all chunks in order.
// Per token: the two row-block reductions (k_t.W_in, q_t.W_in) give u_t and qW_t; the w==0 lane of each
// column solves its delta and writes o.  The A/P tiles are staged to shared memory at the top of each chunk:
// the solve and output sums are serial FMA chains, and a global load inside the chain (L2, ~200 cycles)
// throttles the whole CTA to it.  One __syncthreads per token (the shared dlt row plus the partials), one
// after the token loop (the last dlt row before the state update).
__global__ void __launch_bounds__(128) gdn_chunk_fwd_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                            const float* __restrict__ h,
                                                            const float* __restrict__ beta,
                                                            const float* __restrict__ gcum,
                                                            const float* __restrict__ A,
                                                            const float* __restrict__ P, int nchunks) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    // red is double-buffered by token parity: the w==0 lane reads token t's partials while the other warps
    // may already be staging token t+1's into the other slot (one barrier per token, no reader/writer race)
    __shared__ float red[2][2][4][NS], dlt[CH][NS], As[CH][CH], Ps[CH][CH], ex[CH][2];
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = state[((size_t) (w * NS + r) * HV + hh) * S + col];
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];  // sigma: the chunk's total log-decay
        const float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
        const float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
        // stage the two 64x64 tiles and the per-token decay factors (exp(c_t), exp(sigma - c_t))
        for (int i = threadIdx.x; i < CH * CH; i += blockDim.x) {
            As[i / CH][i % CH] = Ap[i];
            Ps[i / CH][i % CH] = Pp[i];
        }
        if (threadIdx.x < CH) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[threadIdx.x][0] = expf(gc);
            ex[threadIdx.x][1] = expf(sg - gc);
        }
        __syncthreads();
        const float sg_exp = ex[CH - 1][0];  // exp(sigma)
        for (int t = 0; t < CH; ++t) {
            const float* kt = h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + w * NS;
            const float* qt = h + (base + t) * C + (size_t) qh * S + w * NS;
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r = 0; r < NS; r += 2) {
                const float w0 = W[r], w1 = W[r + 1];
                up = fmaf(kt[r], w0, up);
                up1 = fmaf(kt[r + 1], w1, up1);
                qp = fmaf(qt[r], w0, qp);
                qp1 = fmaf(qt[r + 1], w1, qp1);
            }
            red[t & 1][0][w][c] = up + up1;
            red[t & 1][1][w][c] = qp + qp1;
            __syncthreads();
            if (w == 0) {
                const float u_t = red[t & 1][0][0][c] + red[t & 1][0][1][c] + red[t & 1][0][2][c] + red[t & 1][0][3][c];
                const float qW_t =
                    red[t & 1][1][0][c] + red[t & 1][1][1][c] + red[t & 1][1][2][c] + red[t & 1][1][3][c];
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                // delta_t = beta_t (v_t - exp(c_t) u_t) - sum_{s<t} A[t][s] delta_s
                float d = b * (v_t - ex[t][0] * u_t), d1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    d = fmaf(-As[t][s], dlt[s][c], d);
                    if (s + 1 < t) d1 = fmaf(-As[t][s + 1], dlt[s + 1][c], d1);
                }
                d += d1;
                dlt[t][c] = d;
                float o = ex[t][0] * qW_t + Ps[t][t] * d, o1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    o = fmaf(Ps[t][s], dlt[s][c], o);
                    if (s + 1 < t) o1 = fmaf(Ps[t][s + 1], dlt[s + 1][c], o1);
                }
                oc[((base + t) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
            }
        }
        __syncthreads();  // the last dlt row is visible for the update
        // W_out = exp(sigma) W_in + sum_s k_s exp(sigma - c_s) delta_s^T   (the decay folded into the delta)
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float* kt = h + (base + s) * C + (size_t) HK * S + (size_t) qh * S + w * NS;
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r = 0; r < NS; ++r) W[r] = fmaf(kt[r], ds, W[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = W[r];
}

// ---------------------------------------------------------------- q4dev: kkt + inverse for fwd2 (FP32)
// P (s <= t) as gdn_chunk_kkt_kernel, and T = (I + A)^-1 (strict lower part) in place of A.  The Gram products are register-tiled
// (thread = 4 t rows x 8 s columns, interleaved so the float4 reads of a quarter warp hit distinct banks; the whole 64x64 square is
// computed, the upper triangle dropped); the inverse is blocked: the four 16x16 diagonal blocks by substitution (a column per thread),
// then T_ij = -T_ii sum_{k=j}^{i-1} A_ik T_kj by block distance.  FP32 throughout.
constexpr int KI_SP = S + 4;
constexpr int KI_SMEM = (2 * CH * KI_SP + 2 * CH * (CH + 1) + CH) * (int) sizeof(float);
__global__ void __launch_bounds__(128) gdn_chunk_kkt_inv_kernel(float* __restrict__ T, float* __restrict__ P,
                                                                const float* __restrict__ h,
                                                                const float* __restrict__ beta,
                                                                const float* __restrict__ gcum, int nchunks) {
    extern __shared__ __align__(16) float ski[];
    float* ks = ski;                    // [CH][KI_SP]
    float* qs = ks + CH * KI_SP;        // [CH][KI_SP]
    float* As = qs + CH * KI_SP;        // [CH][CH + 1]
    float* Ts = As + CH * (CH + 1);     // [CH][CH + 1]
    float* gs = Ts + CH * (CH + 1);     // [CH]
    constexpr int L = CH + 1;
    const int hh = blockIdx.y, ch = blockIdx.x, qh = STRATA_GDN_QH(hh, HK, HV), tid = threadIdx.x;
    const int64_t base = (size_t) ch * CH;
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
    for (int i4 = tid; i4 < CH * S / 4; i4 += 128) {
        const int t = (i4 * 4) / S, j = (i4 * 4) % S;
        *reinterpret_cast<float4*>(ks + t * KI_SP + j) = *reinterpret_cast<const float4*>(kh + (size_t) t * C + j);
        *reinterpret_cast<float4*>(qs + t * KI_SP + j) = *reinterpret_cast<const float4*>(qh_ + (size_t) t * C + j);
    }
    for (int i = tid; i < CH * L; i += 128) Ts[i] = 0.0f;
    if (tid < CH) gs[tid] = gcum[(base + tid) * HV + hh];
    __syncthreads();
    float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
    float* Tp = T + ((size_t) ch * HV + hh) * CH * CH;
    {
        const int ty = tid >> 3, tx = tid & 7;   // t = ty + 16 i, s = tx + 8 j
        float pq[4][8], pk[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) pq[i][j] = pk[i][j] = 0.0f;
#pragma unroll 1
        for (int k = 0; k < S; k += 4) {
            float4 qa[4], ka[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qa[i] = *reinterpret_cast<const float4*>(qs + (ty + 16 * i) * KI_SP + k);
                ka[i] = *reinterpret_cast<const float4*>(ks + (ty + 16 * i) * KI_SP + k);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 kb = *reinterpret_cast<const float4*>(ks + (tx + 8 * j) * KI_SP + k);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pq[i][j] = fmaf(qa[i].w, kb.w, fmaf(qa[i].z, kb.z, fmaf(qa[i].y, kb.y, fmaf(qa[i].x, kb.x, pq[i][j]))));
                    pk[i][j] = fmaf(ka[i].w, kb.w, fmaf(ka[i].z, kb.z, fmaf(ka[i].y, kb.y, fmaf(ka[i].x, kb.x, pk[i][j]))));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = ty + 16 * i;
            const float gt = gs[t], bt = beta[(base + t) * HV + hh];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int s2 = tx + 8 * j;
                if (s2 > t) continue;
                const float dec = expf(gt - gs[s2]);
                Pp[t * CH + s2] = pq[i][j] * dec;
                if (s2 < t) As[t * L + s2] = pk[i][j] * dec * bt;
            }
        }
    }
    __syncthreads();
    // the diagonal blocks: T_bb = (I + A_bb)^-1, column c of block b by thread b*16 + c
    if (tid < CH) {
        const int b0 = (tid >> 4) * 16, cl = tid & 15, col = b0 + cl;
        Ts[col * L + col] = 1.0f;
        for (int i = cl + 1; i < 16; ++i) {
            const int row = b0 + i;
            float acc = -As[row * L + col];
            for (int m = cl + 1; m < i; ++m) acc = fmaf(-As[row * L + b0 + m], Ts[(b0 + m) * L + col], acc);
            Ts[row * L + col] = acc;
        }
    }
    __syncthreads();
    // off-diagonal blocks by distance d: X = sum_{k=j}^{i-1} A_ik T_kj (into ks, dead now), then T_ij = -T_ii X
    float* X = ks;   // [3][16][16]
    for (int d = 1; d < 4; ++d) {
        const int np = 4 - d;
        for (int o = tid; o < np * 256; o += 128) {
            const int pj = o >> 8, r = (o >> 4) & 15, cc = o & 15;
            const int bi = (pj + d) * 16, bj = pj * 16;
            float acc = 0.0f, acc1 = 0.0f;
            for (int m = bj; m < bi; m += 2) {   // block columns j .. i-1 of row bi + r of A, T rows m (zeros above the diagonal)
                acc = fmaf(As[(bi + r) * L + m], Ts[m * L + bj + cc], acc);
                acc1 = fmaf(As[(bi + r) * L + m + 1], Ts[(m + 1) * L + bj + cc], acc1);
            }
            X[o] = acc + acc1;
        }
        __syncthreads();
        for (int o = tid; o < np * 256; o += 128) {
            const int pj = o >> 8, r = (o >> 4) & 15, cc = o & 15;
            const int bi = (pj + d) * 16, bj = pj * 16;
            float acc = 0.0f;
            for (int m = 0; m <= r; ++m) acc = fmaf(Ts[(bi + r) * L + bi + m], X[(pj << 8) + (m << 4) + cc], acc);
            Ts[(bi + r) * L + bj + cc] = -acc;
        }
        __syncthreads();
    }
    for (int p = tid; p < CH * CH; p += 128) {
        const int t = p / CH, s2 = p % CH;
        if (s2 < t) Tp[p] = Ts[t * L + s2];
    }
}

// ---------------------------------------------------------------- q4dev: fwd2 (FP32, parallel solve)
// The same chunk math as gdn_chunk_fwd_kernel with the triangular solve as a product: the kkt kernel (INV) leaves T = (I + A)^-1 in A, so
// delta = T rhs, and every per-chunk step is a small dense product spread over all 128 threads (warp w = tokens w*16..w*16+15 for U / QW,
// the solve and o; rows w*32..w*32+31 of the state for its update; lane = value column).  No serial per-token chain, no per-token barrier.
// FP32 throughout (rounding-level differences from the substitution).  Shared memory: the chunk's k and q rows, the state slice, rhs, delta.
static_assert(S == 128 && NS == 32 && CH == 64, "fwd2: 4 warps x 16 tokens / x 32 state rows, 32 value columns");
constexpr int FWD2_SMEM = (2 * CH * S + S * NS + 2 * CH * NS + 2 * CH) * (int) sizeof(float);
__global__ void __launch_bounds__(128) gdn_chunk_fwd2_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                             const float* __restrict__ h,
                                                             const float* __restrict__ beta,
                                                             const float* __restrict__ gcum,
                                                             const float* __restrict__ T,
                                                             const float* __restrict__ P, int nchunks) {
    extern __shared__ __align__(16) float sm2[];
    float* Ks = sm2;               // [CH][S]
    float* Qs = Ks + CH * S;       // [CH][S]
    float* Wsm = Qs + CH * S;      // [S][NS]
    float* R = Wsm + S * NS;       // [CH][NS]
    float* D = R + CH * NS;        // [CH][NS]
    float* ex = D + CH * NS;       // [CH][2]
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    float Wr[32];
#pragma unroll
    for (int rr = 0; rr < 32; ++rr) {
        Wr[rr] = state[((size_t) (w * 32 + rr) * HV + hh) * S + col];
        Wsm[(w * 32 + rr) * NS + c] = Wr[rr];
    }
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        for (int i4 = threadIdx.x; i4 < CH * S / 4; i4 += blockDim.x) {
            const int t = (i4 * 4) / S, j4 = (i4 * 4) % S;
            *reinterpret_cast<float4*>(Ks + t * S + j4) = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + j4);
            *reinterpret_cast<float4*>(Qs + t * S + j4) = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + j4);
        }
        const float sg = gcum[(base + CH - 1) * HV + hh];
        if (threadIdx.x < CH) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[2 * threadIdx.x] = expf(gc);
            ex[2 * threadIdx.x + 1] = expf(sg - gc);
        }
        __syncthreads();   // k, q, the decays and the state slice (last chunk's update) are visible
        const float* Tp = T + ((size_t) ch * HV + hh) * CH * CH;
        const float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
        float u[16], qw[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) u[i] = qw[i] = 0.0f;
#pragma unroll 2
        for (int r = 0; r < S; r += 4) {
            const float w0 = Wsm[r * NS + c], w1 = Wsm[(r + 1) * NS + c], w2 = Wsm[(r + 2) * NS + c], w3 = Wsm[(r + 3) * NS + c];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int t = w * 16 + i;
                const float4 k4 = *reinterpret_cast<const float4*>(Ks + t * S + r);
                const float4 q4 = *reinterpret_cast<const float4*>(Qs + t * S + r);
                u[i] = fmaf(k4.w, w3, fmaf(k4.z, w2, fmaf(k4.y, w1, fmaf(k4.x, w0, u[i]))));
                qw[i] = fmaf(q4.w, w3, fmaf(q4.z, w2, fmaf(q4.y, w1, fmaf(q4.x, w0, qw[i]))));
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int t = w * 16 + i;
            const float b = beta[(base + t) * HV + hh];
            const float v = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
            R[t * NS + c] = b * (v - ex[2 * t] * u[i]);
        }
        __syncthreads();   // every rhs row; Qs is dead: T and P go there (a global load inside the serial sums below is an L2 round trip per step)
        float* Ts = Qs;
        float* Ps = Qs + CH * CH;
        for (int i4 = threadIdx.x; i4 < CH * CH / 4; i4 += blockDim.x) {
            reinterpret_cast<float4*>(Ts)[i4] = reinterpret_cast<const float4*>(Tp)[i4];
            reinterpret_cast<float4*>(Ps)[i4] = reinterpret_cast<const float4*>(Pp)[i4];
        }
        __syncthreads();
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const int t = w * 16 + i;
            float d = R[t * NS + c], d1 = 0.0f;
            for (int s2 = 0; s2 < t; s2 += 2) {
                d = fmaf(Ts[t * CH + s2], R[s2 * NS + c], d);
                if (s2 + 1 < t) d1 = fmaf(Ts[t * CH + s2 + 1], R[(s2 + 1) * NS + c], d1);
            }
            D[t * NS + c] = d + d1;
        }
        __syncthreads();   // every delta row
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const int t = w * 16 + i;
            float o = ex[2 * t] * qw[i], o1 = 0.0f;
            for (int s2 = 0; s2 <= t; s2 += 2) {
                o = fmaf(Ps[t * CH + s2], D[s2 * NS + c], o);
                if (s2 + 1 <= t) o1 = fmaf(Ps[t * CH + s2 + 1], D[(s2 + 1) * NS + c], o1);
            }
            oc[((base + t) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
        }
        // W_out = exp(sigma) W_in + sum_s k_s exp(sigma - c_s) delta_s^T, rows w*32 .. w*32+31
        const float sg_exp = ex[2 * (CH - 1)];
#pragma unroll
        for (int rr = 0; rr < 32; ++rr) Wr[rr] *= sg_exp;
        for (int s2 = 0; s2 < CH; ++s2) {
            const float ds = D[s2 * NS + c] * ex[2 * s2 + 1];
#pragma unroll
            for (int r4 = 0; r4 < 32; r4 += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(Ks + s2 * S + w * 32 + r4);
                Wr[r4] = fmaf(k4.x, ds, Wr[r4]);
                Wr[r4 + 1] = fmaf(k4.y, ds, Wr[r4 + 1]);
                Wr[r4 + 2] = fmaf(k4.z, ds, Wr[r4 + 2]);
                Wr[r4 + 3] = fmaf(k4.w, ds, Wr[r4 + 3]);
            }
        }
        __syncthreads();   // every reader of Ks / Qs / Wsm / D is done before the next chunk restages them
#pragma unroll
        for (int rr = 0; rr < 32; ++rr) Wsm[(w * 32 + rr) * NS + c] = Wr[rr];
    }
#pragma unroll
    for (int rr = 0; rr < 32; ++rr) state[((size_t) (w * 32 + rr) * HV + hh) * S + col] = Wr[rr];
}

// ---------------------------------------------------------------- wmma (m16n16k16) variant
//
// The FMA scan above is correct but latency-bound: per token it streams k_t and q_t from global into
// dependent FMA chains, and V100 FMA throughput cannot pay for that at this granularity (measured on the
// V100: ~2x slower than the recurrence it was meant to beat).  This variant runs the same math the way
// llama.cpp-v100's gdn-chunk-sm70 does it - q/k/v and the state staged through FP16, the matmuls on the
// FP16 tensor cores with FP32 accumulate, the triangular solve still FMA - and folds the kkt stage's Gram
// matrices into the same CTA (recomputed per column slice, which the tensor cores make cheap).
//
// Per chunk: stage k/q, -> f16; Gram K K^T and Q K^T -> A and P (decay + beta baked); the GEMM
// U = [K; Q] W gives u_t and qW_t for every token at once; the solve and output sums are the FMA scan's;
// W += K^T (delta * decay) on the tensor cores with W itself as the f32 accumulator fragments - the state
// never leaves the registers across chunks.  W's f16 image exists only as the U GEMM's operand.
//
// Precision: the FP16 staging is the reference's "f32 -> f16 暂存" (10-bit mantissa on the operands);
// accumulations, the solve and the state are f32.  FP32-level, not bit-exact - see gdn_chunk_parity.
#if !defined(__HIPCC__)

__global__ void __launch_bounds__(128) gdn_chunk_wmma_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                             const float* __restrict__ h,
                                                             const float* __restrict__ beta,
                                                             const float* __restrict__ gcum, int nchunks) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // named in every device pass of a multi-arch build; only sm_70+ has wmma
    namespace wmma = ::nvcuda::wmma;
    // smem (84.5 KB, opt-in):  Ks/Qs the chunk's k and q rows f16; W16 the state slice f16 (U's operand);
    //  Ug[128][32] f32 aliasing the 64x64 Gram scratch and then U = [K;Q] W;  As/Ps f16;  dlt f32 + f16.
    extern __shared__ __align__(1024) unsigned char smem[];
    __half* Ks = (__half*) smem;                                   // [CH][S]
    __half* Qs = Ks + CH * S;                                      // [CH][S]
    __half* W16 = Qs + CH * S;                                     // [S][NS]
    float* Ug = (float*) (W16 + S * NS);                           // [S][NS] f32  (Gram scratch / U out)
    __half* As = (__half*) (Ug + S * NS);                          // [CH][CH]
    __half* Ps = As + CH * CH;                                     // [CH][CH]
    float* dlt = (float*) (Ps + CH * CH);                          // [CH][NS]
    __half* dlt16 = (__half*) (dlt + CH * NS);                     // [CH][NS]

    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    // the state slice in through smem (load_matrix_sync of an accumulator tile is a shared-memory op on
    // sm_70): Ug first as the f32 staging, then W's f32 image in the fragments and its f16 image in W16
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        Ug[i] = state[(size_t) r * HV * S + (size_t) hh * S + j0 + j];
        W16[i] = __float2half_rn(Ug[i]);
    }
    __syncthreads();
    // W as f32 accumulator fragments: warp w owns rows w*32..w*32+31 of the 128x32 slice, 2x2 tiles
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> wF[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::load_matrix_sync(wF[mi][nj], Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, NS,
                                   wmma::mem_row_major);
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];  // sigma: the chunk's total log-decay
        // stage the chunk's k and q rows through f16 - float4 loads, four in flight per thread: a scalar
        // load loop here is a serial global-latency chain per thread (measured: it WAS the kernel's floor)
        for (int i4 = threadIdx.x; i4 < CH * S / 4; i4 += blockDim.x) {
            const int t = (i4 * 4) / S, j4 = (i4 * 4) % S;
            const float4 k4 = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + j4);
            const float4 q4 = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + j4);
            Ks[t * S + j4 + 0] = __float2half_rn(k4.x);
            Ks[t * S + j4 + 1] = __float2half_rn(k4.y);
            Ks[t * S + j4 + 2] = __float2half_rn(k4.z);
            Ks[t * S + j4 + 3] = __float2half_rn(k4.w);
            Qs[t * S + j4 + 0] = __float2half_rn(q4.x);
            Qs[t * S + j4 + 1] = __float2half_rn(q4.y);
            Qs[t * S + j4 + 2] = __float2half_rn(q4.z);
            Qs[t * S + j4 + 3] = __float2half_rn(q4.w);
        }
        // the state slice as f16: the fragments to Ug, then to W16
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                        wmma::mem_row_major);
        __syncthreads();
        for (int i = threadIdx.x; i < S * NS; i += blockDim.x) W16[i] = __float2half_rn(Ug[i]);
        __syncthreads();  // W16 done before Ug becomes the Gram scratch
        // Gram:  Ug = K K^T, then As[t][s] = beta_t exp(c_t-c_s) Ug[t][s];  Ug = Q K^T, then Ps (no beta)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> gF[4];
            for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) wmma::fill_fragment(gF[nj], 0.0f);
                for (int kk = 0; kk < S / 16; ++kk) {
                    wmma::load_matrix_sync(aF, (pass ? Qs : Ks) + (size_t) (w * 16) * S + kk * 16, S);
                    for (int nj = 0; nj < 4; ++nj) {
                        wmma::load_matrix_sync(bF, Ks + kk * 16 + (size_t) (16 * nj) * S, S);
                        wmma::mma_sync(gF[nj], aF, bF, gF[nj]);
                    }
                }
                for (int nj = 0; nj < 4; ++nj)
                    wmma::store_matrix_sync(Ug + (size_t) (w * 16) * CH + 16 * nj, gF[nj], CH, wmma::mem_row_major);
                __syncthreads();
                // fold decay (and beta) into the f16 tiles
                for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
                    const int t = p / CH, s = p % CH;
                    const float dec = expf(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
                    if (pass)  // Ps: s <= t live, the upper triangle zeroed - the o GEMM reads the whole tile
                        Ps[t * CH + s] = s <= t ? __float2half_rn(Ug[t * CH + s] * dec) : __float2half_rn(0.0f);
                    else if (s < t)  // As: strict lower only, the solve reads exactly that
                        As[t * CH + s] = __float2half_rn(Ug[t * CH + s] * dec * beta[(base + t) * HV + hh]);
                }
                __syncthreads();
            }
        }
        // U = [K; Q] W16 : rows 0..63 are u_t = k_t.W_in, rows 64..127 are qW_t = q_t.W_in.  The 128 output
        // rows split as 32 per warp: warps 0-1 the K half, warps 2-3 the Q half.
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> uF[2][2];
            const __half* src = w < 2 ? Ks : Qs;
            const int row0 = (w & 1) * 32;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(uF[mi][nj], 0.0f);
            for (int kk = 0; kk < S / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], W16 + kk * 16 * NS + 16 * nj, NS);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, src + (size_t) (row0 + 16 * mi) * S + kk * 16, S);
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(uF[mi][nj], aF, bF[nj], uF[mi][nj]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
                    wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, uF[mi][nj], NS,
                                            wmma::mem_row_major);
            __syncthreads();
        }
        // the solve - 8 independent accumulator chains so the smem loads of one group hide behind the FMAs
        // of the last (the 2-chain was smem-latency-bound and WAS half the kernel's runtime)
        for (int t = 0; t < CH; ++t) {
            if (w == 0) {
                const float gc = gcum[(base + t) * HV + hh];
                const float ex0 = expf(gc);
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                float d[8];
                d[0] = b * (v_t - ex0 * Ug[t * NS + c]);
#pragma unroll
                for (int q = 1; q < 8; ++q) d[q] = 0.0f;
                int s0 = 0;
#pragma unroll 1
                for (; s0 + 8 <= t; s0 += 8) {
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                        d[q] = fmaf(-__half2float(As[t * CH + s0 + q]), dlt[(s0 + q) * NS + c], d[q]);
                }
#pragma unroll 1
                for (; s0 < t; ++s0) d[0] = fmaf(-__half2float(As[t * CH + s0]), dlt[s0 * NS + c], d[0]);
                dlt[t * NS + c] = (d[0] + d[1] + d[2] + d[3]) + (d[4] + d[5] + d[6] + d[7]);
            }
        }
        __syncthreads();  // the deltas are complete
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) dlt16[i] = __float2half_rn(dlt[i]);
        __syncthreads();
        // o_intra = Ps delta on the tensor cores (the o FMA sum was the other latency chain), staged into the
        // As tile (dead since the solve); 64 output rows split 16 per warp
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oF[2];
            for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(oF[nj], 0.0f);
            for (int kk = 0; kk < CH / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], dlt16 + (size_t) (kk * 16) * NS + 16 * nj, NS);
                wmma::load_matrix_sync(aF, Ps + (size_t) (w * 16) * CH + kk * 16, CH);
                for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(oF[nj], aF, bF[nj], oF[nj]);
            }
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + S * NS + (size_t) (w * 16) * NS + 16 * nj, oF[nj], NS,
                                        wmma::mem_row_major);  // (the As tile's byte range)
        }
        __syncthreads();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int t = i / NS;
            oc[((base + t) * HV + hh) * S + j0 + (i % NS)] =
                (Ug[S * NS + i] + expf(gcum[(base + t) * HV + hh]) * Ug[(64 + t) * NS + (i % NS)]) * rsqrt_S;
        }
        __syncthreads();
        // dlt16 = f16(delta_s * exp(sigma - c_s)) - the decay folded in for the state update
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int s = i / NS;
            dlt16[i] = __float2half_rn(__half2float(dlt16[i]) * expf(sg - gcum[(base + s) * HV + hh]));
        }
        const float sg_exp = expf(sg);
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                for (int q = 0; q < 8; ++q) wF[mi][nj].x[q] *= sg_exp;
        {
            {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            for (int kk = 0; kk < CH / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], dlt16 + (size_t) (kk * 16) * NS + 16 * nj, NS);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, Ks + (w * 32 + 16 * mi) + (size_t) (kk * 16) * S, S);
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(wF[mi][nj], aF, bF[nj], wF[mi][nj]);
                }
            } }
        }
    }
    // the state slice out through smem as well
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                    wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        state[(size_t) r * HV * S + (size_t) hh * S + j0 + j] = Ug[i];
    }
#endif
}
#endif  // !HIPCC

// The grow-only workspace, one per (thread, device): a layer split runs the chunked recurrence on more than
// one card, and each card's pointers are only valid on that card - a single per-thread buffer would hand a
// second card the first card's pointers.
struct Ws {
    float* A = nullptr;      // [SEG][HV][CH][CH]
    float* P = nullptr;      // [SEG][HV][CH][CH]
    float* gcum = nullptr;   // [SEG*CH][HV]
    size_t cap = 0;          // in chunks
    void ensure(size_t chunks) {
        if (chunks <= cap) return;
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
        cudaGetLastError();   // a free of another device's pointer must not surface in the mallocs below
        cap = chunks;
        const size_t mat = chunks * HV * CH * CH;
        if (cudaMalloc((void**) &A, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &P, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &gcum, (size_t) chunks * CH * HV * sizeof(float)) != cudaSuccess) {
            int dev = 0;
            cudaGetDevice(&dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gdn_chunk: workspace alloc failed (%zu chunks, device %d, %.1f of %.1f MiB free): %s\n",
                         chunks, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
    }
    ~Ws() {
        // A prompt's stage threads are created per request (std::async in the layer split): without this, each
        // request would leak its device's ~50 MB workspace until the card runs out.
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
    }
};

Ws& ws() {
    static thread_local Ws w[8];   // [device]: the cards a layer split can run on in one process
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 8) dev = 0;
    return w[dev];
}

int gdn_chunk_cc_of(int dev) {
    // Per DEVICE: a layer split runs on more than one card, and the capability is a card property - a
    // process-global cache would dispatch a second card by the first card's capability.
    static int cc[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (cc[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = p.major * 10 + p.minor;
    }
    return cc[dev];
}

int gdn_chunk_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return gdn_chunk_cc_of(dev);
}

}  // namespace

bool gdn_chunk_available() {
#if defined(__HIPCC__) || !defined(STRATA_EXPERIMENTAL_SM60)
    return false;  // the chunked path is compiled and dispatched only in the Volta experimental build
#else
    return gdn_chunk_cc() == 70;
#endif
}

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream) {
    // HIP: the FP32 chunk scan (cumsum / kkt / fwd kernels, plain float code) runs as it does below sm_70; the wmma variant is CUDA-only
    if (T <= 0) return;
    const int64_t T64 = T - T % CH;
    if (T64 <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    // the wmma path is the default; STRATA_GDN_CHUNK=2 selects the FP32-only FMA scan (the parity test's
    // oracle - same math, no FP16 staging) and anything below sm_70 has no wmma to use.  Read per call (the
    // tests flip it between launches).
    const char* forced_v = std::getenv("STRATA_GDN_CHUNK");
    const int forced = forced_v && *forced_v ? std::atoi(forced_v) : -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
#if !defined(__HIPCC__)
    const bool wmma_ok = gdn_chunk_cc_of(dev) == 70 || (gdn_chunk_cc_of(dev) >= 80 && forced == 1);   // q4dev: STRATA_GDN_CHUNK=1 = the wmma variant on sm_80+ too
#else
    const bool wmma_ok = false;
#endif
    // The shared-memory opt-in is a property of the DEVICE's context, not the process: a layer split runs
    // this call on more than one card, and each card needs its own cudaFuncSetAttribute before that card's
    // past-48KB launches (a process-global std::call_once left the second card at the 48 KB default, and its
    // first chunked launch failed with "invalid argument").  Per device, once; every attempt clears the
    // runtime error so a refused opt-in cannot surface in a later check() as a spurious failure.
    static std::mutex attr_mu;
    static bool attr_done[64] = {};
    static bool wmma_attr[64] = {};
    static bool fwd2_attr[64] = {};
    {
        std::lock_guard<std::mutex> lk(attr_mu);
        if (dev >= 0 && dev < 64 && !attr_done[dev]) {
            const cudaError_t ek = cudaFuncSetAttribute(gdn_chunk_kkt_kernel<false>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        KKT_SMEM_BYTES);
            cudaFuncSetAttribute(gdn_chunk_kkt_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, KKT_SMEM_BYTES + CH * (CH + 1) * (int) sizeof(float));
            cudaFuncSetAttribute(gdn_chunk_kkt_inv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, KI_SMEM);
            fwd2_attr[dev] = cudaFuncSetAttribute(gdn_chunk_fwd2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FWD2_SMEM) == cudaSuccess;
#if !defined(__HIPCC__)
            const cudaError_t ew = cudaFuncSetAttribute(gdn_chunk_wmma_kernel,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize, WMMA_SMEM);
#else
            const cudaError_t ew = cudaErrorInvalidValue;   // no wmma variant on HIP
#endif
            cudaGetLastError();
            (void) ek;   // a refused opt-in leaves the FMA path's own launch to report it
            wmma_attr[dev] = ew == cudaSuccess;
            attr_done[dev] = true;
        }
    }
    const bool use_wmma = wmma_ok && forced != 2 && dev >= 0 && dev < 64 && wmma_attr[dev];
    // q4dev: the parallel-solve FP32 scan (fwd2) is the default on sm_80+ (STRATA_GDN_CHUNK=2: the serial FMA scan, =1: wmma)
#if !defined(__HIPCC__)
    const bool use_fwd2 = !use_wmma && (forced == 3 || (forced < 0 && gdn_chunk_cc_of(dev) >= 80)) && dev >= 0 && dev < 64 && fwd2_attr[dev];
#else
    const bool use_fwd2 = false;
#endif
    Ws& w = ws();
    const size_t chunks_total = (size_t) (T64 / CH);
    w.ensure(chunks_total < SEG ? (chunks_total ? chunks_total : 1) : SEG);
    // STRATA_GDN_CHUNK_PROF=1: per-stage milliseconds over the whole call (a dev tool, not a hot path)
    static const bool prof = std::getenv("STRATA_GDN_CHUNK_PROF") != nullptr;
    cudaEvent_t pe0{}, pe1{};
    float ms[3] = {0, 0, 0};
    if (prof) cudaEventCreate(&pe0), cudaEventCreate(&pe1);
    for (int64_t t0 = 0; t0 < T64; t0 += (int64_t) SEG * CH) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = (int) (left < SEG ? left : SEG);
        const int ntok = nch * CH;
        if (prof) cudaEventRecord(pe0, cs);
        gdn_chunk_cumsum_kernel<<<dim3((unsigned) nch, HV), CH, 0, cs>>>(w.gcum, gate + t0 * HV, ntok);
        check("cumsum");
        if (prof) {
            cudaEventRecord(pe1, cs);
            cudaEventSynchronize(pe1);
            cudaEventElapsedTime(&ms[0], pe0, pe1);
            cudaEventRecord(pe0, cs);
        }
        if (use_wmma) {
#if !defined(__HIPCC__)
            gdn_chunk_wmma_kernel<<<dim3(NSE, HV), 128, WMMA_SMEM, cs>>>(
                state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            check("wmma");
#endif
        } else {
            static const bool ki_old = std::getenv("STRATA_GDN_KKT_OLD") != nullptr;
            if (use_fwd2 && !ki_old)
                gdn_chunk_kkt_inv_kernel<<<dim3((unsigned) nch, HV), 128, KI_SMEM, cs>>>(w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            else if (use_fwd2)
                gdn_chunk_kkt_kernel<true><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_BYTES + CH * (CH + 1) * (int) sizeof(float), cs>>>(
                    w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            else
                gdn_chunk_kkt_kernel<false><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_BYTES, cs>>>(
                    w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            check("kkt");
        }
        if (prof) {
            cudaEventRecord(pe1, cs);
            cudaEventSynchronize(pe1);
            cudaEventElapsedTime(&ms[1], pe0, pe1);
            cudaEventRecord(pe0, cs);
        }
        if (use_fwd2) {
            gdn_chunk_fwd2_kernel<<<dim3(NSE, HV), 128, FWD2_SMEM, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                       w.gcum, w.A, w.P, nch);
            check("fwd2");
        } else if (!use_wmma) {
            gdn_chunk_fwd_kernel<<<dim3(NSE, HV), 128, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                w.gcum, w.A, w.P, nch);
            check("fwd");
        }
        if (prof) {
            cudaEventRecord(pe1, cs);
            cudaEventSynchronize(pe1);
            cudaEventElapsedTime(&ms[2], pe0, pe1);
        }
    }
    if (prof) {
        std::printf("gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms\n", (long long) T, ms[0],
                    ms[1], ms[2]);
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
}

}  // namespace strata::prefill
