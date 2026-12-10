// src/q4lite/q4_moe.cu - see q4_moe.hpp.  One warp computes a row of a weight matrix: lane l owns the 8 weights 8l .. 8l+7 of every 256-weight superblock (the arithmetic of
// ling32_dev.cuh row_dot, so the codes shared with Ling give the same bits), accumulates s = fma chain over its 8 products, acc = fma(eff, s, acc) over the superblocks, and the 32
// lane sums are added by the xor butterfly 16, 8, 4, 2, 1.  RB rows are decoded and dotted together (more loads in flight) and NT tokens share one decode of the weights.
#include "q4_moe.hpp"
#include "q4_prefill.hpp"
#include "ling32_kernels.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>

#include "ling32_dev.cuh"

namespace strata::q4lite::gpu {

namespace {

namespace dk = strata::ling32::gpu::dev;

#if defined(STRATA_USE_HIP)
#define Q4_LDCG(p) (*reinterpret_cast<const volatile float*>(p))   // data of other blocks, read after their fence
#else
#define Q4_LDCG(p) __ldcg(p)
#endif
constexpr unsigned kFull = 0xFFFFFFFFu;
#ifndef Q4_RB
#define Q4_RB 2
#endif
#ifndef Q4_SB_UNROLL
#if defined(STRATA_USE_HIP)
#define Q4_SB_UNROLL 2   // HIP: plain decode on the R9700 87.1 tok/s at 2, 83.9 at 8 (unroll 1: 86.9; 4 rows per warp 86.3)
#else
#define Q4_SB_UNROLL 8
#endif
#endif
#ifndef Q4_FRB
#define Q4_FRB 4
#endif
constexpr int kFRB = Q4_FRB;   // rows per warp in the fused kernel
constexpr int kRB = Q4_RB;   // rows per warp in the per-pair kernels
constexpr int kSbUnroll = Q4_SB_UNROLL;
constexpr int kGRB = 2;      // rows per warp in the grouped kernels
constexpr int kGNT = 16;     // pairs per tile in the grouped kernels

// ---------------------------------------------------------------------------------------------------------------------------------------------- small helpers
__device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;   // sm_60 and the host pass: four signed byte products in plain integer arithmetic (no asm)
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {   // per-byte x - y modulo 256
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255.0f correctly rounded without the slow division (reciprocal, then one fma residual step): checked against the true division for all 256 values by q4_moe_test
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

template <class F>
__device__ __forceinline__ void dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the shared table
// Codes 1 and 7 need a 2 KiB table in shared memory: the E8P codebook (256 x 8 bytes, copied from global memory) or the S1.5 trit LUT (byte b -> its 5 signed trits as 5 bytes, 8 bytes per entry).
// A block-uniform call: it contains a __syncthreads().
template <int C>
__device__ __forceinline__ void fill_tab(uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        __syncthreads();
    } else if constexpr (C == 1) {
        for (int b = tid; b < 256; b += nt) {
            uint32_t lo = 0, hi = 0;
            if (b < 243) {
                int x = b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                    x /= 3;
                }
                hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
            }
            s_tab[2 * b] = lo;
            s_tab[2 * b + 1] = hi;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- weight unpack: 8 weights of a lane as 2 words of 4 bytes
// bytes are the unsigned bit patterns of codes 2..6 (q = byte - half) and signed int8 integers for codes 1, 7, 8
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 7) {
        const uint32_t v = ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0 = tab[idx * 2], m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;   // weights p .. p+7 sit in payload bytes k0 .. k0+2, starting at trit o of byte k0
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);          // trit bytes 0..7 of the 15-trit window
        const uint64_t hi = (u1 >> 24) | (u2 << 16);  // trit bytes 8..14
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else {
        uint32_t w[2];
        dk::load_w8<C>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    }
}

template <int C>
__device__ __forceinline__ uint32_t qprep(uint32_t w) { return code_signed(C) ? (w ^ 0x80808080u) : w; }   // signed codes: bytes become q + 128 (unsigned)
// weight j (0..3) of a word (after qprep) as the float q of the CPU reference, without the slow int -> float conversion: 2^23 + byte as float bits, minus 2^23 (+ 128 / - half), all exact
template <int C>
__device__ __forceinline__ float qval(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (code_signed(C)) return f - 8388736.0f;
    else return (f - 8388608.0f) - sk_half(C);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the row dot
// rowp[r]: the first superblock of RB rows; act[t]: the activation row of token t (float [K] or Q8Blk [K/64]); only the first ntok tokens are used.  acc[r][t] gets the butterfly-summed row dots.
template <int C, bool Q8, int RB, int NT>
__device__ __forceinline__ void row_dot(const uint8_t* const (&rowp)[RB], int nsb, const void* const (&act)[NT], int ntok, int lane, const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3, idx0 = lane * 8;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll kSbUnroll
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t w0[RB], w1[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
            eff[r] = D * div255(blk[2 + g]);
            unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(qprep<C>(j < 4 ? w0[r] : w1[r]), j & 3);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(act[t]) + sb * 256 + idx0);
                    const float4 xa = xp[0], xb = xp[1];
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) s = fmaf(q[r][j], xs[j], s);
                        acc[r][t] = fmaf(eff[r], s, acc[r][t]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const Q8Blk& xb = static_cast<const Q8Blk*>(act[t])[sb * 4 + g];
                    const int x0 = *reinterpret_cast<const int*>(xb.qs + (lane & 7) * 8), x1 = *reinterpret_cast<const int*>(xb.qs + (lane & 7) * 8 + 4);
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        int isum = q4_dp4a(static_cast<int>(w0[r]), x0, 0);
                        isum = q4_dp4a(static_cast<int>(w1[r]), x1, isum);
                        if constexpr (code_signed(C)) {
                            acc[r][t] = fmaf(eff[r] * xb.d, static_cast<float>(isum), acc[r][t]);
                        } else {
                            const float tt = fmaf(xb.d, static_cast<float>(isum), -((sk_half(C) * 0.125f) * xb.s));
                            acc[r][t] = fmaf(eff[r], tt, acc[r][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok) acc[r][t] = warp_sum(acc[r][t]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- per-pair gate/up and down
// DN = false: gu[p][r] = W_gu(row r) . act[token], rows = 2I, K = D;  DN = true: ye[p][r] = W_dn(row r) . act[p], rows = D, K = I
template <bool DN, bool Q8>
__global__ void __launch_bounds__(128) k_gemv(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int rows, int K, int I,
                                              const void* __restrict__ act, float* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = layer_base + idx[p];
    const ExpertDesc d = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
    if (!slab) return;   // another pass of the layer (tiering); uniform for the block
    const int code = DN ? d.dn_code : d.gu_code;
    const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kRB];
#pragma unroll
        for (int r = 0; r < kRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kRB][1];
        const void* ap[1] = {a};
        row_dot<C, Q8, kRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kRB; ++r)
                if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
        }
    });
}

// pair p: a = swiglu(gu[p]) / S_xd[e] -> FWHT-128 -> Q8_1 (or float).  grid P, block (I / 128) * 32
template <bool Q8>
__global__ void k_act(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, const float* __restrict__ gu, int I, float lim, int post_silu,
                      void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = b * 128 + lane * 4 + i;
        v[i] = q4_swiglu(g[e], g[I + e], lim, post_silu) / __half2float(sxd[e]);
    }
    dk::fwht128_warp(v, lane);
    if (Q8) dk::q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- one token, all three stages
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

// A persistent grid takes work units from a queue (RB rows per warp, one unit = nwarps * RB rows): the gate/up rows of all experts first, then the down rows.  A down unit of expert p waits until all
// gate/up units of p are done (a counter per expert; the queue order guarantees that every unit it waits for is already running), builds the expert's activation vector in shared memory (the arithmetic
// of k_act, once per block and expert) and streams its rows.  The last block to leave resets the queue and the counters.
template <int C>
__device__ __forceinline__ void ensure_tab(int& kind, uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    constexpr int want = (C == 1) ? 1 : (C == 7) ? 7 : 0;
    if constexpr (want != 0) {
        if (kind != want) {
            __syncthreads();   // nobody may still read the old table
            fill_tab<C>(s_tab, e8p, tid, nt);
            kind = want;
        }
    }
}

__global__ void __launch_bounds__(256) k_fused(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                               const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr, const uint8_t* const* __restrict__ slab_ptrs,
                                               const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) float act_s[1024];
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5, nt = blockDim.x;
    const int per_unit = nw * kFRB;
    const int rows1 = 2 * I, u1 = (rows1 + per_unit - 1) / per_unit, u2 = (D + per_unit - 1) / per_unit;
    const int n1 = top_k * u1, n2 = top_k * u2;
    int cur = -1, tab_kind = 0;
    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        __syncthreads();
        const int u = s_unit;
        __syncthreads();
        if (u >= n1 + n2) break;
        if (u < n1) {   // gate/up rows of expert slot p
            const int p = u / u1, rbase = ((u % u1) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (slab) {
                dispatch_code(d.gu_code, [&](auto cc) {
                    constexpr int C = decltype(cc)::value;
                    ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                    const int nsb = D >> 8;
                    const uint8_t* rp[kFRB];
#pragma unroll
                    for (int r = 0; r < kFRB; ++r) rp[r] = slab + 2 * I + static_cast<size_t>(min(rbase + r, rows1 - 1)) * nsb * sb_bytes(C);
                    float acc[kFRB][1];
                    const void* ap[1] = {act_in};
                    row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kFRB; ++r)
                            if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r][0];
                    }
                });
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {   // down rows of expert slot p
            const int v = u - n1, p = v / u2, rbase = ((v % u2) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (!slab) continue;
            if (cur != p) {   // the activation vector of this expert: wait for its gate/up rows, then the arithmetic of k_act
                if (tid == 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700 || defined(STRATA_USE_HIP)
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
#else
                    while (ld_volatile_int(&ctr[2 + p]) < u1) {}   // __nanosleep is sm_70+ (Pascal: plain spin on the volatile counter)
#endif
                    __threadfence();
                }
                __syncthreads();
                if (warp * 128 < I) {
                    const __half* sxd = reinterpret_cast<const __half*>(slab);
                    const float* g = gu + static_cast<size_t>(p) * rows1;
                    float vv[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int e = warp * 128 + lane * 4 + i;
                        vv[i] = q4_swiglu(Q4_LDCG(g + e), Q4_LDCG(g + I + e), lim, post_silu) / __half2float(sxd[e]);
                    }
                    dk::fwht128_warp(vv, lane);
                    *reinterpret_cast<float4*>(act_s + warp * 128 + lane * 4) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                }
                __syncthreads();
                cur = p;
            }
            dispatch_code(d.dn_code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                const int nsb = I >> 8;
                const uint8_t* rp[kFRB];
#pragma unroll
                for (int r = 0; r < kFRB; ++r) rp[r] = slab + d.dn_off + static_cast<size_t>(min(rbase + r, D - 1)) * nsb * sb_bytes(C);
                float acc[kFRB][1];
                const void* ap[1] = {act_s};
                row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < kFRB; ++r)
                        if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r][0];
                }
            });
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {   // the last block out resets the queue and the counters for the next layer / step
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- grouped by expert
// one block: sort the pairs by expert (counting sort), list the tiles of up to kGNT pairs
__global__ void __launch_bounds__(1024) k_route(const int* __restrict__ idx, int P, int E, int* perm, int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles, int tn) {
    extern __shared__ int sm[];   // cnt[E], cur[E]
    int* cnt = sm;
    int* cur = sm + E;
    for (int e = threadIdx.x; e < 2 * E; e += blockDim.x) sm[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            exp_start[e] = run;
            exp_cnt[e] = cnt[e];
            run += cnt[e];
            for (int j = 0; j * tn < cnt[e]; ++j) {
                tile_e[nt] = e;
                tile_j[nt] = j;
                ++nt;
            }
        }
        ntiles[0] = nt;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = idx[p];
        perm[exp_start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// grid (row blocks, max_tiles), block 128 = 4 warps x kGRB rows.  DN = false: gu[pp][r] = W_gu(r) . x[pp / top_k]; DN = true: ye[pp][r] = W_dn(r) . act[pp]
template <bool DN>
__global__ void __launch_bounds__(128) k_grouped(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const float* __restrict__ act,
                                                 float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
    if (!slab) return;
    const int start = exp_start[e] + j * kGNT;
    const int cnt = min(kGNT, exp_cnt[e] - j * kGNT);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const void* ap[kGNT];
    int pp[kGNT];
#pragma unroll
    for (int t = 0; t < kGNT; ++t) {
        pp[t] = t < cnt ? perm[start + t] : perm[start];
        ap[t] = act + static_cast<size_t>(DN ? pp[t] : pp[t] / top_k) * K;
    }
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kGRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kGRB][kGNT];
        row_dot<C, false, kGRB, kGNT>(rp, nsb, ap, cnt, lane, s_tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kGRB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < kGNT; ++t)
                        if (t < cnt) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- tensor-core grouped kernels (prefill)
// out[pair][r] = W_row(r) . x(pair) for the pairs of one expert tile.  The weights of a 64-row block are decoded to fp16 INTEGERS (exact: ternary, E8P, S8_K q, the doubled S3..S6_K q), the float
// activations come pre-split by k_split_act into fp16 terms (hi + lo = 22 bits, mid for the 3-term mode, MODE & 4: hi only) with a power-of-two scale per 64-group; the tensor cores form the
// group sums in fp32 (mma m16n8k16 on sm_80+, two k8 steps on sm_75, WMMA on sm_70: Ling's helpers) and each group sum is scaled by eff * (1 / activation scale) in fp32.  This is the arithmetic of
// Ling's moe_tc (ling32_moe_tc.cu) for the codes it has, extended by the codes 1 (S1.5) and 7 (S2_E8P) and by the activation pre-split.  Not on HIP (the scalar grouped kernels stay there).
constexpr int kTcM = 64, kTcLd = 72, kTcCl = kTcM + 4;

#if !defined(STRATA_USE_HIP)
template <int C>
struct TcStage {   // the staged superblock of 64 rows (4-byte cp.async words covering a span of sb_bytes(C) at any byte offset), padded to 128 B
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNw = (kB + 3 + 3) / 4;
    static constexpr int kBytes = ((64 * kNw * 4) + 127) / 128 * 128;
};
template <int C>
__device__ __forceinline__ void tc_stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows, int nsb, int sb, int tid) {
    constexpr int NW = TcStage<C>::kNw, B = TcStage<C>::kB;
    for (int i = tid; i < 64 * NW; i += 128) {
        const int r = i / NW, w = i - r * NW;
        const int gr = row0 + r < rows ? row0 + r : row0;
        const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * nsb * B + static_cast<size_t>(sb) * B);
        if (w * 4 < static_cast<int>(ua & 3) + B) dk::cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * w));
    }
}
template <int C>
__device__ __forceinline__ const uint8_t* tc_stage_row(const uint8_t* stage, const uint8_t* wbase, int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(row) * nsb * TcStage<C>::kB + static_cast<size_t>(sb) * TcStage<C>::kB);
    return stage + r * TcStage<C>::kNw * 4 + (ua & 3);
}
#endif   // !STRATA_USE_HIP
#if !defined(STRATA_USE_HIP)
// q4dev: the MODE 8 weight stage: each row's superblock copied as the 16-byte aligned span that covers it (16-byte cp.async, the bytes past the superblock's end
// zero-filled, never read from global memory), row stride kRw (16-byte multiple, = 4 words mod 8: the two decode lanes of a row and the 16 rows of a warp spread over the banks)
template <int C>
struct TcStage16 {
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNc = (kB + 15 + 15) / 16;
    static constexpr int kRw = kNc * 16 + (((kNc * 4) % 8) == 0 && C != 8 ? 16 : 0);   // S8: no pad (49.8 KB at TN 32: two tiles per SM)
    static constexpr int kBytes = 64 * kRw;
};
#endif
constexpr int tc_nterms(int mode) { return (mode & 4) ? 1 : (mode & 1) ? 3 : 2; }
// q4dev MODE 8 (sm_80+): int8 tensor cores.  Weights are int8 integers already (the same values decode8_int makes as fp16); each activation group is scaled by a power of two to
// a maximum in [64, 128) and split into 3 int8 terms a1 + a2 / 128 + a3 / 16384 (error <= 2^-14 of the scaled unit, ~2^-20 of the group maximum); the group sums are exact int32,
// combined in fp32.  3 int8 m16n8k32 MMAs per k32 = 0.75 of one fp16 k16 MMA's issue time, vs 2 for the 2-term fp16 split (GeForce Ampere: int8 4x fp16 with fp32 accumulation).
constexpr int kI8Ld = 80;   // bytes per row of the int8 tiles (64 used): 16-byte aligned rows, conflict-free ldmatrix
template <int C>
constexpr size_t tc_smem_bytes(int mode, int tn, size_t vx) {
#if !defined(STRATA_USE_HIP)
    if (mode == 8 || mode == 9) {
        const size_t b = 2 * TcStage16<C>::kBytes + static_cast<size_t>(kTcM) * kI8Ld + 3 * static_cast<size_t>(tn) * kI8Ld + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
        const size_t cb = static_cast<size_t>(tn) * kTcCl * 4;
        return b > cb ? b : cb;
    }
#endif
#if defined(STRATA_USE_HIP)
    // HIP: no staging buffers (plain loads from global memory); the epilogue tile Cb aliases the start of the area and is at most TN * kTcCl * 4 = 17.4 KiB
    return kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
#else
    return 2 * TcStage<C>::kBytes + kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
#endif
}

// x [n_groups * 64] floats -> hi / lo / mid fp16 [n_groups * 64] and isc [n_groups] (the inverse of the group's power-of-two scale).  One warp per 64-group.
template <int MODE>
__global__ void __launch_bounds__(256) k_split_act(const float* __restrict__ x, size_t n_groups, __half* __restrict__ xh, __half* __restrict__ xl, __half* __restrict__ xm, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    if constexpr (MODE == 8) {   // q4dev: 3 int8 terms (xh = a1, xm = a2, xl = a3, as int8), the group maximum scaled to [64, 128)
        int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
        e = max(e, -100);
        const float sc8 = __uint_as_float(static_cast<unsigned>(127 + 6 - e) << 23);
        float r0 = v.x * sc8, r1 = v.y * sc8;
        int8_t* dst[3] = {reinterpret_cast<int8_t*>(xh), reinterpret_cast<int8_t*>(xm), reinterpret_cast<int8_t*>(xl)};
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float a0 = fminf(rintf(r0), 127.0f), a1 = fminf(rintf(r1), 127.0f);
            r0 = (r0 - a0) * 128.0f;
            r1 = (r1 - a1) * 128.0f;
            const unsigned u = (static_cast<unsigned>(static_cast<int>(a0)) & 0xFFu) | ((static_cast<unsigned>(static_cast<int>(a1)) & 0xFFu) << 8);
            *reinterpret_cast<uint16_t*>(dst[t] + gi * 64 + lane * 2) = static_cast<uint16_t>(u);
        }
        if (lane == 0) isc_out[gi] = __uint_as_float(static_cast<unsigned>(127 + e - 6) << 23);
        return;
    }
    float sc, isc;
    dk::group_pow2(am, sc, isc);
    uint2 hi, mid, lo;
    dk::split_x4<(MODE & 1) != 0>(make_float4(v.x * sc, v.y * sc, 0.0f, 0.0f), hi, mid, lo);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = hi.x;
    if (!(MODE & 4)) *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = lo.x;
    if (MODE & 1) *reinterpret_cast<uint32_t*>(xm + gi * 64 + lane * 2) = mid.x;
    if (lane == 0) isc_out[gi] = isc;
}

// grid (row blocks of 64, tiles), block 128 = 4 warps x 16 weight rows.  DN = false: out[p][r] = W_gu(r) . x[p / top_k] (x [N][K]); DN = true: out[p][r] = W_dn(r) . x[p] (x [P][K]).  Only the tiles whose
// expert has code C do any work (the launcher runs one grid per code that occurs).  Tokens of a tile beyond nt are not loaded and their 16-token MMA groups are skipped.
//
// tc_body: the tile itself.  wbase: the weight rows (row stride K / 256 superblocks); the K range is the superblocks [sb0, sb1) (split-K slices of the dense GEMM; the experts do all of them); pairs: the tile's
// pair ids (null: the tokens tok0 .. tok0 + nt - 1 of a dense GEMM); the x row of pair p is p (DN) or p / top_k, its output row is p, out[row * out_stride + r].
#if defined(STRATA_USE_HIP)
// HIP (wave32 WMMA, gfx11 / gfx12): the same tile, group arithmetic and epilogue as the CUDA body below; no cp.async / ldmatrix / mma.sync: the 64-row weight tile is decoded straight from global memory
// (each lane decodes 4 chunks of 8 weights of one row), the group step is 16x16x16 f16 WMMA with A = the weight tile (rows), B = the activation tile (tokens) from LDS, fp32 accumulators.  The accumulator
// element i of a lane is (row wmma_row_of(i, lane), token lane & 15), so the per-row group scale is read per element.
template <int C, bool DN, int MODE, int TN>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int NQ = TN / 16, SBB = sb_bytes(C);
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 128);   // block-uniform (C is compile-time): contains a __syncthreads
    // accumulator rows of this lane (same for every token tile)
    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + dk::wmma_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * nsb * SBB;
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(sb0 * 4);
    store_x();
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(abase[i] + static_cast<size_t>(sb) * SBB))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            __syncthreads();   // the weight tile of the group and the activation tile are complete
            dk::wacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = dk::wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const dk::wfrag_t a = dk::wmma_load(Ws + (warp * 16 + (lane & 15)) * kTcLd + k16 * 16, lane);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                        const int off = (q * 16 + (lane & 15)) * kTcLd + k16 * 16;
                        cg[q] = dk::wmma_f16(a, dk::wmma_load(Xh + off, lane), cg[q]);
                        if (MODE & 1) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xm + off, lane), cg[q]);
                        if (!(MODE & 4)) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xl + off, lane), cg[q]);
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = aok[i] ? Dh[i] * (static_cast<float>(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) / 255.0f) * kHalfScale : 0.0f;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float c0 = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] += (eff[i] * c0) * cg[q][i];
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}
#else
__device__ __forceinline__ void mma_s8_16832(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// 8 weights (the two words of unpack8) -> 8 int8 integers: the signed codes are int8 already, the unsigned ones become 2 b - (2^bits - 1) (the doubled q of decode8_int)
template <int C>
__device__ __forceinline__ uint2 decode8_i8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t c = (C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u) * 0x01010101u;
        return make_uint2(__vsub4(w0 << 1, c), __vsub4(w1 << 1, c));
    }
}

// q4dev: decode8_i8(unpack8(...)) for the codes 4, 5, 6, 8 with word loads (blk: a 2-byte aligned superblock in shared memory) and carry-free byte arithmetic, the same 8 int8 values:
// u -> 2u - c as ((2u + 128 - c) ^ 0x80) per byte (no __vsub4, which Ampere emulates); the S5 / S6 high bit planes spread into bit 4 / bits 4-5 of each byte.
__device__ __forceinline__ uint32_t lds_u32_at(const uint8_t* p) {   // 4 bytes at a 2-byte aligned shared-memory address (aligned by pointer arithmetic: the compiler keeps LDS)
    const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 3u;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p - mis);
    return __funnelshift_r(w[0], w[1], mis * 8u);
}
template <int C>
__device__ __forceinline__ uint2 unpack8_i8(const uint8_t* blk, int unit, const uint32_t* tab) {
    if constexpr (C == 8) {
        const uint8_t* p = blk + 6 + 8 * unit;
        const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 3u;
        const uint32_t* w = reinterpret_cast<const uint32_t*>(p - mis);
        const uint32_t sh = mis * 8u;
        const uint32_t w0 = w[0], w1 = w[1], w2 = w[2];
        return make_uint2(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh));
    } else if constexpr (C == 4 || C == 5 || C == 6) {
        const uint32_t x = lds_u32_at(blk + 6 + 4 * unit);
        const uint32_t lo = x & 0x0F0F0F0Fu, hi = (x >> 4) & 0x0F0F0F0Fu;
        uint32_t a = __byte_perm(lo, hi, 0x5140), b = __byte_perm(lo, hi, 0x7362);
        if constexpr (C == 5) {
            const uint32_t hb = blk[6 + 128 + unit];
            a |= (((hb & 15u) * 0x00204081u) & 0x01010101u) << 4;
            b |= (((hb >> 4) * 0x00204081u) & 0x01010101u) << 4;
        } else if constexpr (C == 6) {
            const uint32_t h = ld16(blk + 6 + 128 + 2 * unit);
            uint32_t t0 = h & 0xFFu, t1 = h >> 8;
            t0 |= t0 << 12;
            t1 |= t1 << 12;
            a |= ((t0 | (t0 << 6)) & 0x03030303u) << 4;
            b |= ((t1 | (t1 << 6)) & 0x03030303u) << 4;
        }
        constexpr uint32_t k = (128u - (C == 4 ? 15u : C == 5 ? 31u : 63u)) * 0x01010101u;
        return make_uint2(((a << 1) + k) ^ 0x80808080u, ((b << 1) + k) ^ 0x80808080u);
    } else {
        uint32_t w0, w1;
        unpack8<C>(blk, unit, tab, w0, w1);
        return decode8_i8<C>(w0, w1);
    }
}

// q4dev MODE 8: the tile of tc_body (same staging, rows, tokens, group scales and epilogue) on int8 tensor cores; x1 / x2 / x3 = the int8 terms of k_split_act<8>
__device__ __forceinline__ void cp_async16z(void* dst, const void* src, int n) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(src), "r"(n));
}

template <int C, bool DN, int TN, int NTERM = 3>
__device__ __forceinline__ void tc_body_i8(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const int8_t* __restrict__ x1,
                                           const int8_t* __restrict__ x2, const int8_t* __restrict__ x3, const float* __restrict__ xs, float* __restrict__ out, int out_stride,
                                           const uint32_t* __restrict__ e8p) {
    constexpr int SB = TcStage16<C>::kBytes, NQ = TN / 16, BSB = TcStage16<C>::kB, NC = TcStage16<C>::kNc, RW = TcStage16<C>::kRw;
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    int8_t* Wi = reinterpret_cast<int8_t*>(smem + 2 * SB);
    int8_t* X1 = Wi + kTcM * kI8Ld;
    int8_t* X2 = X1 + TN * kI8Ld;
    int8_t* X3 = X2 + TN * kI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(X3 + TN * kI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;   // 8 bytes of the 64 of a group row
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 128);
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint2 r1[NQ], r2[NQ], r3[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
                r3[q] = *reinterpret_cast<const uint2*>(x3 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
                *reinterpret_cast<uint2*>(X3 + tk * kI8Ld + xc8) = r3[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    // the thread's staging row = its decode row wr (two threads per row, alternate 16-byte chunks); row pointers once, per-superblock offsets in 32 bits
    const size_t rowbytes = static_cast<size_t>(nsb) * BSB;
    const uint8_t* rowp = wbase + static_cast<size_t>(grow) * rowbytes;
    const uint32_t wlo = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wbase));
    const uint32_t loA = wlo + static_cast<uint32_t>((row0 + rA < rows ? row0 + rA : row0) * rowbytes), loB = wlo + static_cast<uint32_t>((row0 + rB < rows ? row0 + rB : row0) * rowbytes);
    const uint32_t loW = wlo + static_cast<uint32_t>(grow * rowbytes);
    auto issue = [&](int sb, int buf) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(rowp) + static_cast<uintptr_t>(sb) * BSB;
        const uintptr_t a16 = a & ~static_cast<uintptr_t>(15), end = a + BSB;
        uint8_t* dst = smem + buf * SB + wr * RW;
#pragma unroll
        for (int c = (tid & 1); c < NC; c += 2) {
            const uintptr_t cs = a16 + 16u * c;
            const int n = cs >= end ? 0 : (end - cs >= 16 ? 16 : static_cast<int>(end - cs));
            if (n > 0) cp_async16z(dst + 16 * c, reinterpret_cast<const void*>(cs), n);
        }
    };
    issue(sb0, 0);
    dk::cp_async_commit();
    fetch_x(sb0 * 4);
    store_x();
    for (int sb = sb0; sb < sb1; ++sb) {
        if (sb + 1 < sb1) {
            issue(sb + 1, (sb - sb0 + 1) & 1);
            dk::cp_async_commit();
            dk::cp_async_wait<1>();
        } else {
            dk::cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* cur = smem + ((sb - sb0) & 1) * SB;
        const uint32_t sbo = static_cast<uint32_t>(sb) * BSB;
        const uint8_t* blk = cur + wr * RW + ((loW + sbo) & 15u);
        const uint8_t* blkA = cur + rA * RW + ((loA + sbo) & 15u);
        const uint8_t* blkB = cur + rB * RW + ((loB + sbo) & 15u);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA)))), DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Wi + wr * kI8Ld + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) wd[c] = unpack8_i8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab);
            __syncthreads();
            uint32_t a[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) dk::ldsm_x4(a[kk], Wi + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kI8Ld + kk * 32 + (lane >> 4) * 16);
            // q4dev: the group sums of the int8 terms in int32: hi = a1 . w; lo = (a2 . w) * 128 + a3 . w (exact: |a . w| <= 64 * 127 * 128 < 2^20, * 128 < 2^27), then
            // cg = hi + lo / 16384 (3 terms) or (hi * 128 + a2 . w) / 128 (MODE 9, 2 terms: one int32 set).  Each term's MMAs: 2 k32 steps x the token tiles present.
            float cg[TN / 8][4];
            auto mma_term = [&](int (&acc)[TN / 8][4], const int8_t* Xt) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        if (q * 16 < nt) {
                            uint32_t b[4];
                            dk::ldsm_x4(b, Xt + (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kI8Ld + kk * 32 + ((lane >> 3) & 1) * 16);
                            mma_s8_16832(acc[2 * q], a[kk], b[0], b[1]);
                            mma_s8_16832(acc[2 * q + 1], a[kk], b[2], b[3]);
                        }
                    }
                }
            };
            auto shl7 = [&](int (&acc)[TN / 8][4]) {
#pragma unroll
                for (int jj = 0; jj < TN / 8; ++jj)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[jj][i] <<= 7;
            };
            int hi[TN / 8][4];
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) hi[jj][0] = hi[jj][1] = hi[jj][2] = hi[jj][3] = 0;
            mma_term(hi, X1);
            if constexpr (NTERM == 2) {
                shl7(hi);
                mma_term(hi, X2);
#pragma unroll
                for (int jj = 0; jj < TN / 8; ++jj)
#pragma unroll
                    for (int i = 0; i < 4; ++i) cg[jj][i] = static_cast<float>(hi[jj][i]) * (1.0f / 128.0f);
            } else {
                int lo[TN / 8][4];
#pragma unroll
                for (int jj = 0; jj < TN / 8; ++jj) lo[jj][0] = lo[jj][1] = lo[jj][2] = lo[jj][3] = 0;
                mma_term(lo, X2);
                shl7(lo);
                mma_term(lo, X3);
#pragma unroll
                for (int jj = 0; jj < TN / 8; ++jj)
#pragma unroll
                    for (int i = 0; i < 4; ++i) cg[jj][i] = fmaf(static_cast<float>(lo[jj][i]), 1.0f / 16384.0f, static_cast<float>(hi[jj][i]));
            }
            const float effA = okA ? DhA * div255(blkA[2 + g]) * kHalfScale : 0.0f, effB = okB ? DhB * div255(blkB[2 + g]) * kHalfScale : 0.0f;   // q4dev: div255 = u / 255.0f, no IEEE division
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
                tot[jj][0] += (effA * c0) * cg[jj][0];
                tot[jj][1] += (effA * c1) * cg[jj][1];
                tot[jj][2] += (effB * c0) * cg[jj][2];
                tot[jj][3] += (effB * c1) * cg[jj][3];
            }
            __syncthreads();
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}

// q4dev: tc_body_i8 for 256 threads (8 warps): warp w takes the 16-row slice w & 3 and the token half w >> 2 (half of the tile's n8 tiles); the decode, the staging and the
// activation loads are spread over all 256 threads (2 units / 16-byte chunks per thread).  Same staging, int8 terms, group combine and epilogue as tc_body_i8; twice the warps per
// tile for the same shared memory (the 4-warp tile ran 8 warps per SM, latency bound).
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
template <int C, bool DN, int TN, int NTERM = 3>
__device__ __forceinline__ void tc_body_i8w(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const int8_t* __restrict__ x1,
                                            const int8_t* __restrict__ x2, const int8_t* __restrict__ x3, const float* __restrict__ xs, float* __restrict__ out, int out_stride,
                                            const uint32_t* __restrict__ e8p) {
    constexpr int SB = TcStage16<C>::kBytes, BSB = TcStage16<C>::kB, NC = TcStage16<C>::kNc, RW = TcStage16<C>::kRw;
    constexpr int NT8W = TN / 16, NQ2 = (TN + 31) / 32;   // n8 tiles per warp; 32-token rows of the activation loads
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    int8_t* Wi = reinterpret_cast<int8_t*>(smem + 2 * SB);
    int8_t* X1 = Wi + kTcM * kI8Ld;
    int8_t* X2 = X1 + TN * kI8Ld;
    int8_t* X3 = X2 + TN * kI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(X3 + TN * kI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wrow = warp & 3, jt0 = (warp >> 2) * NT8W;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int dr = tid >> 2, du = (tid & 3) * 2;   // decode / staging row, first of the thread's 2 units of a group
    const int grow = row0 + dr < rows ? row0 + dr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = wrow * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;   // 8 bytes of the 64 of a group row, token rows xr0 + 32 q
    const int aoff = (wrow * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kI8Ld + (lane >> 4) * 16;                              // A: ldmatrix x4 lane address
    const int boff4 = (jt0 * 8 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kI8Ld + ((lane >> 3) & 1) * 16;                        // B: x4 (two n8 tiles)
    const int boff2 = (jt0 * 8 + (lane & 7)) * kI8Ld + ((lane >> 3) & 1) * 16;                                                 // B: x2 (one n8 tile)
    int xrow[NQ2];
#pragma unroll
    for (int q = 0; q < NQ2; ++q) {
        const int tk = xr0 + 32 * q;
        xrow[q] = (tk < TN && tk < nt) ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 256);
    float tot[NT8W][4];
#pragma unroll
    for (int jj = 0; jj < NT8W; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint2 r1[NQ2], r2[NQ2], r3[NQ2];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ2; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
                if (NTERM == 3) r3[q] = *reinterpret_cast<const uint2*>(x3 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ2; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 32 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
                if (NTERM == 3) *reinterpret_cast<uint2*>(X3 + tk * kI8Ld + xc8) = r3[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    const size_t rowbytes = static_cast<size_t>(nsb) * BSB;
    const uint8_t* rowp = wbase + static_cast<size_t>(grow) * rowbytes;
    const uint32_t wlo = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wbase));
    const uint32_t loA = wlo + static_cast<uint32_t>((row0 + rA < rows ? row0 + rA : row0) * rowbytes), loB = wlo + static_cast<uint32_t>((row0 + rB < rows ? row0 + rB : row0) * rowbytes);
    const uint32_t loW = wlo + static_cast<uint32_t>(grow * rowbytes);
    auto issue = [&](int sb, int buf) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(rowp) + static_cast<uintptr_t>(sb) * BSB;
        const uintptr_t a16 = a & ~static_cast<uintptr_t>(15), end = a + BSB;
        uint8_t* dst = smem + buf * SB + dr * RW;
#pragma unroll
        for (int c = (tid & 3); c < NC; c += 4) {
            const uintptr_t cs = a16 + 16u * c;
            const int n = cs >= end ? 0 : (end - cs >= 16 ? 16 : static_cast<int>(end - cs));
            if (n > 0) cp_async16z(dst + 16 * c, reinterpret_cast<const void*>(cs), n);
        }
    };
    issue(sb0, 0);
    dk::cp_async_commit();
    fetch_x(sb0 * 4);
    store_x();
    for (int sb = sb0; sb < sb1; ++sb) {
        if (sb + 1 < sb1) {
            issue(sb + 1, (sb - sb0 + 1) & 1);
            dk::cp_async_commit();
            dk::cp_async_wait<1>();
        } else {
            dk::cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* cur = smem + ((sb - sb0) & 1) * SB;
        const uint32_t sbo = static_cast<uint32_t>(sb) * BSB;
        const uint8_t* blk = cur + dr * RW + ((loW + sbo) & 15u);
        const uint8_t* blkA = cur + rA * RW + ((loA + sbo) & 15u);
        const uint8_t* blkB = cur + rB * RW + ((loB + sbo) & 15u);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA)))), DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {   // q4dev: unrolled: the row / misalignment arithmetic of the superblock is shared by its 4 groups
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            {
                const uint2 u0 = unpack8_i8<C>(blk, g * 8 + du, s_tab), u1 = unpack8_i8<C>(blk, g * 8 + du + 1, s_tab);
                *reinterpret_cast<uint4*>(Wi + dr * kI8Ld + du * 8) = make_uint4(u0.x, u0.y, u1.x, u1.y);
            }
            __syncthreads();
            uint32_t a[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) dk::ldsm_x4(a[kk], Wi + aoff + kk * 32);
            auto mma_term = [&](int (&acc)[NT8W][4], const int8_t* Xt) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    if constexpr (NT8W == 1) {
                        if (jt0 * 8 < nt) {
                            uint32_t b0, b1;
                            ldsm_x2(b0, b1, Xt + boff2 + kk * 32);
                            mma_s8_16832(acc[0], a[kk], b0, b1);
                        }
                    } else {
#pragma unroll
                        for (int p = 0; p < NT8W / 2; ++p) {
                            const int tb = (jt0 + 2 * p) * 8;
                            if (tb < nt) {
                                uint32_t b[4];
                                dk::ldsm_x4(b, Xt + boff4 + p * 16 * kI8Ld + kk * 32);
                                mma_s8_16832(acc[2 * p], a[kk], b[0], b[1]);
                                if (tb + 8 < nt) mma_s8_16832(acc[2 * p + 1], a[kk], b[2], b[3]);
                            }
                        }
                    }
                }
            };
            auto shl7 = [&](int (&acc)[NT8W][4]) {
#pragma unroll
                for (int jj = 0; jj < NT8W; ++jj)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[jj][i] <<= 7;
            };
            float cg[NT8W][4];
            int hi[NT8W][4];
#pragma unroll
            for (int jj = 0; jj < NT8W; ++jj) hi[jj][0] = hi[jj][1] = hi[jj][2] = hi[jj][3] = 0;
            mma_term(hi, X1);
            if constexpr (NTERM == 2) {
                shl7(hi);
                mma_term(hi, X2);
#pragma unroll
                for (int jj = 0; jj < NT8W; ++jj)
#pragma unroll
                    for (int i = 0; i < 4; ++i) cg[jj][i] = static_cast<float>(hi[jj][i]) * (1.0f / 128.0f);
            } else {
                int lo[NT8W][4];
#pragma unroll
                for (int jj = 0; jj < NT8W; ++jj) lo[jj][0] = lo[jj][1] = lo[jj][2] = lo[jj][3] = 0;
                mma_term(lo, X2);
                shl7(lo);
                mma_term(lo, X3);
#pragma unroll
                for (int jj = 0; jj < NT8W; ++jj)
#pragma unroll
                    for (int i = 0; i < 4; ++i) cg[jj][i] = fmaf(static_cast<float>(lo[jj][i]), 1.0f / 16384.0f, static_cast<float>(hi[jj][i]));
            }
            const float effA = okA ? DhA * div255(blkA[2 + g]) * kHalfScale : 0.0f, effB = okB ? DhB * div255(blkB[2 + g]) * kHalfScale : 0.0f;   // div255 = the correctly rounded u / 255.0f
#pragma unroll
            for (int jj = 0; jj < NT8W; ++jj) {
                const int tk = (jt0 + jj) * 8 + 2 * tq;
                const float c0 = Sx[tk], c1 = Sx[tk + 1];
                tot[jj][0] += (effA * c0) * cg[jj][0];
                tot[jj][1] += (effA * c1) * cg[jj][1];
                tot[jj][2] += (effB * c0) * cg[jj][2];
                tot[jj][3] += (effB * c1) * cg[jj][3];
            }
            __syncthreads();
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int jj = 0; jj < NT8W; ++jj) {
        const int tk = (jt0 + jj) * 8 + 2 * tq;
        Cb[tk * kTcCl + rA] = tot[jj][0];
        Cb[(tk + 1) * kTcCl + rA] = tot[jj][1];
        Cb[tk * kTcCl + rB] = tot[jj][2];
        Cb[(tk + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 256) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}

// the 8-warp expert kernel (MODE 8 / 9 on sm_80+): k_tc's tile selection, tc_body_i8w
template <int C, bool DN, int MODE, int TN>
__global__ void __launch_bounds__(256) k_tc8(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                             const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                             const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                             const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
    tc_body_i8w<C, DN, TN, MODE == 9 ? 2 : 3>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, reinterpret_cast<const int8_t*>(xh),
                                             reinterpret_cast<const int8_t*>(xm), reinterpret_cast<const int8_t*>(xl), xs, out, rows, e8p);
#endif
}

template <int C, bool DN, int MODE, int TN>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    if constexpr (MODE == 8 || MODE == 9) {
        tc_body_i8<C, DN, TN, MODE == 9 ? 2 : 3>(smem, wbase, rows, K, sb0, sb1, pairs, tok0, nt, top_k, reinterpret_cast<const int8_t*>(xh), reinterpret_cast<const int8_t*>(xm), reinterpret_cast<const int8_t*>(xl), xs, out,
                              out_stride, e8p);
        return;
    }
    constexpr int SB = TcStage<C>::kBytes, NQ = TN / 16;
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    uint8_t* stg[2] = {smem, smem + SB};
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the staging area and the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;   // nsb: superblocks per weight row
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    // activation tile: thread = (row phase tid >> 3, 16-byte chunk tid & 7 of the 64 halves of a group)
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 128);   // block-uniform (C is compile-time): contains a __syncthreads
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    tc_stage_issue<C>(stg[0], wbase, row0, rows, nsb, sb0, tid);
    dk::cp_async_commit();
    fetch_x(sb0 * 4);
    store_x();
    for (int sb = sb0; sb < sb1; ++sb) {
        if (sb + 1 < sb1) {
            tc_stage_issue<C>(stg[(sb - sb0 + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
            dk::cp_async_commit();
            dk::cp_async_wait<1>();
        } else {
            dk::cp_async_wait<0>();
        }
        __syncthreads();   // the staged superblock (and the first activation tile) is visible
        const uint8_t* cur = stg[(sb - sb0) & 1];
        const uint8_t* blk = tc_stage_row<C>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc_stage_row<C>(cur, wbase, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = tc_stage_row<C>(cur, wbase, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA)))), DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            __syncthreads();   // the weight tile of the group is complete
            float cg[TN / 8][4];
#if defined(L32_VOLTA_PATH)   // sm_70: WMMA group step (ling32_dev.cuh); the host passes MODE without bit 2 there
            dk::volta_group_step<MODE & 3, NQ>(Ws + warp * 16 * kTcLd, Xh, Xl, Xm, kTcLd, Sx + TN + warp * 16 * dk::kVoltaCwLd, lane, cg);
#else
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0.0f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a[4];
                dk::ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                        uint32_t bh[4], bl[4], bm[4];
                        const int off = (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                        dk::ldsm_x4(bh, Xh + off);
                        if (!(MODE & 4)) dk::ldsm_x4(bl, Xl + off);
                        if (MODE & 1) dk::ldsm_x4(bm, Xm + off);
                        dk::mma16816(cg[2 * q], a, bh[0], bh[1]);
                        dk::mma16816(cg[2 * q + 1], a, bh[2], bh[3]);
                        if (MODE & 1) {
                            dk::mma16816(cg[2 * q], a, bm[0], bm[1]);
                            dk::mma16816(cg[2 * q + 1], a, bm[2], bm[3]);
                        }
                        if (!(MODE & 4)) {
                            dk::mma16816(cg[2 * q], a, bl[0], bl[1]);
                            dk::mma16816(cg[2 * q + 1], a, bl[2], bl[3]);
                        }
                    }
                }
            }
#endif
            const float effA = okA ? DhA * div255(blkA[2 + g]) * kHalfScale : 0.0f, effB = okB ? DhB * div255(blkB[2 + g]) * kHalfScale : 0.0f;   // q4dev: div255 = u / 255.0f, no IEEE division
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
                tot[jj][0] += (effA * c0) * cg[jj][0];
                tot[jj][1] += (effA * c1) * cg[jj][1];
                tot[jj][2] += (effB * c0) * cg[jj][2];
                tot[jj][3] += (effB * c1) * cg[jj][3];
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}

#endif   // STRATA_USE_HIP: tc_body

// the expert kernel: one tile of one expert per blockIdx.y; only the tiles whose expert has code C work
template <int C, bool DN, int MODE, int TN>
__global__ void __launch_bounds__(128) k_tc(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                            const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                            const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                            const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;   // no tensor cores below Volta: the host never launches this there
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
    tc_body<C, DN, MODE, TN>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, xh, xl, xm, xs, out, rows, e8p);
#endif
}

// dense GEMM: out[t][r] = W_row(r) . x[t] for tokens t < N (x pre-split like the experts' activations), tile (row block blockIdx.x, token tile blockIdx.y, K slice blockIdx.z of nz): the slice's
// partial sums go to out + z * zstride (the caller sums the slices)
template <int C, int MODE, int TN>
__global__ void __launch_bounds__(128) k_tc_dense(const uint8_t* __restrict__ W, int rows, int K, int N, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                                  const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int nsb = K >> 8, per = nsb / gridDim.z;
    const int tok0 = blockIdx.y * TN;
    tc_body<C, true, MODE, TN>(smem, W, rows, K, blockIdx.z * per, (blockIdx.z + 1) * per, nullptr, tok0, min(TN, N - tok0), 1, xh, xl, xm, xs, out + blockIdx.z * zstride, out_stride, e8p);
#endif
}
// ---------------------------------------------------------------------------------------------------------------------------------------------- utilities
template <bool FWHT>
__global__ void k_quant_q8(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (FWHT) dk::fwht128_warp(v, lane);
    dk::q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}
__global__ void k_fwht128(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    dk::fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(blk) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

__global__ void __launch_bounds__(32) k_debug_decode(int code, const uint8_t* __restrict__ blocks, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, lane, 32);
        const uint8_t* blk = blocks + static_cast<size_t>(blockIdx.x) * sb_bytes(C);
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
        const float eff = D * div255(blk[2 + (lane >> 3)]);
        uint32_t w0, w1;
        unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(blockIdx.x) * 256 + lane * 8 + j] = qval<C>(qprep<C>(j < 4 ? w0 : w1), j & 3) * eff;
    });
}

__global__ void k_div255(float* out) { out[threadIdx.x] = div255(threadIdx.x); }

template <bool Q8>
__global__ void __launch_bounds__(128) k_debug_dot(int code, const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[1] = {W + static_cast<size_t>(min(row, rows - 1)) * nsb * sb_bytes(C)};
        float acc[1][1];
        const void* ap[1] = {act};
        row_dot<C, Q8, 1, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0 && row < rows) out[row] = acc[0][0];
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side: the E8P table per device
std::mutex g_mu;
const uint32_t* g_e8p_dev[64] = {};

const uint32_t* e8p_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63];
    }
    return p;
}

}  // namespace

bool moe_set_e8p_table(const uint8_t* host_2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t* p = const_cast<uint32_t*>(g_e8p_dev[dev & 63]);
    if (!p) {
        void* q = nullptr;
        if (cudaMalloc(&q, 2048) != cudaSuccess) return false;
        p = static_cast<uint32_t*>(q);
        g_e8p_dev[dev & 63] = p;
    }
    return cudaMemcpy(p, host_2048, 2048, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool moe_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) return false;
    uint8_t tab[2048];
    build_e8p_codebook(tab);
    bool ok = true;
    int dev = 0;
    cudaGetDevice(&dev);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        ok = g_e8p_dev[dev & 63] != nullptr;
    }
    if (!ok) ok = moe_set_e8p_table(tab);
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    k_fwht128<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    if (fwht) {
        const int n128 = M * (K / 128);
        k_quant_q8<true><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
    } else {
        // plain Q8_1 without the rotation: treat as 128-blocks too (K % 128 == 0 for every matrix of this model)
        const int n128 = M * (K / 128);
        k_quant_q8<false><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
    }
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    const dim3 grid((2 * I + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) k_gemv<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
    else k_gemv<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (out_q8) k_act<true><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
    else k_act<false><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    const dim3 grid((D + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) k_gemv<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
    else k_gemv<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
}

bool moe_experts_fused_ok(int top_k, int D, int I) { return top_k == 8 && I >= 128 && I <= 1024 && (I % 128) == 0 && (D & 255) == 0 && (I & 255) == 0; }

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s) {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev & 63].load();
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev & 63].store(n);
    }
    const int nw = I / 128, per_unit = nw * kFRB;
    const int units = top_k * ((2 * I + per_unit - 1) / per_unit) + top_k * ((D + per_unit - 1) / per_unit);
    static const int mult = std::getenv("Q4_FUSED_BLK") ? std::atoi(std::getenv("Q4_FUSED_BLK")) : 4;
    const int blocks = std::min(units, mult * n);
    k_fused<<<blocks, nw * 32, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs, e8p_dev());
}

bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp) {
    grouped_free(w);
    w.max_pairs = max_pairs;
    w.n_exp = n_exp;
    w.max_tiles = max_pairs / kGNT + n_exp + 1;
    bool ok = true;
    ok = ok && cudaMalloc(&w.perm, sizeof(int) * max_pairs) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_e, sizeof(int) * w.max_tiles) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_j, sizeof(int) * w.max_tiles) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_start, sizeof(int) * n_exp) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_cnt, sizeof(int) * n_exp) == cudaSuccess;
    ok = ok && cudaMalloc(&w.ntiles, sizeof(int)) == cudaSuccess;
    if (!ok) grouped_free(w);
    return ok;
}

void grouped_free(GroupWork& w) {
    cudaFree(w.perm); cudaFree(w.tile_e); cudaFree(w.tile_j); cudaFree(w.exp_start); cudaFree(w.exp_cnt); cudaFree(w.ntiles);
    cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
    w = GroupWork{};
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT);
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side of the tensor-core grouped kernels
namespace {
struct TcArgs {
    const GroupWork* w;
    const uint8_t* sec4;
    const ExpertDesc* desc;
    int layer_base;
    const uint8_t* const* slab_ptrs;
    int P, top_k, rows, K, I;
    float* out;
    unsigned mask;
    cudaStream_t s;
};

// MODE 8: the int8 terms are a1 = xh bytes [0, elems), a2 = xh bytes [elems, 2 elems) (xh holds 2 bytes per element), a3 = xl bytes [0, elems): no third buffer
__half* i8_mid(const GroupWork& w, size_t elems) { return reinterpret_cast<__half*>(reinterpret_cast<int8_t*>(w.xh) + elems); }

template <bool DN, int MODE, int TN, int C>
void tc_run(const TcArgs& a) {
#if defined(STRATA_USE_HIP)
    const size_t smem = tc_smem_bytes<C>(MODE, TN, 0);
#else
    const size_t smem = tc_smem_bytes<C>(MODE, TN, dk::volta_extra_smem());
#endif
    auto kern = k_tc<C, DN, MODE, TN>;
    int nth = 128;
#if !defined(STRATA_USE_HIP)
    static const bool wide = [] { const char* e = std::getenv("STRATA_Q4_TC8W"); return !(e && *e == '0'); }();   // q4dev: the 8-warp int8 tile (=0: the 4-warp one)
    if constexpr (MODE == 8 || MODE == 9) {
        if (wide) {
            kern = k_tc8<C, DN, MODE, TN>;
            nth = 256;
        }
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
#endif
    const GroupWork& w = *a.w;
    const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    const __half* xm = (MODE == 8 || MODE == 9) ? i8_mid(w, static_cast<size_t>(DN ? a.P : a.P / a.top_k) * a.K) : w.xm;
    kern<<<grid, nth, smem, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I, w.xh, w.xl, xm, w.xs, a.out, e8p_dev());
    {
        static bool said = false;
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess && !said) {
            said = true;
            std::fprintf(stderr, "q4lite: tensor-core expert kernel (code %d, TN %d) did not launch: %s (dynamic smem %zu, grid %u x %u)\n", C, TN, cudaGetErrorString(le), smem, grid.x, grid.y);
        }
    }
}
template <bool DN, int MODE, int TN>
void tc_codes(const TcArgs& a) {
    if (a.mask & (1u << 1)) tc_run<DN, MODE, TN, 1>(a);
    if (a.mask & (1u << 3)) tc_run<DN, MODE, TN, 3>(a);
    if (a.mask & (1u << 4)) tc_run<DN, MODE, TN, 4>(a);
    if (a.mask & (1u << 5)) tc_run<DN, MODE, TN, 5>(a);
    if (a.mask & (1u << 6)) tc_run<DN, MODE, TN, 6>(a);
    if (a.mask & (1u << 7)) tc_run<DN, MODE, TN, 7>(a);
    if (a.mask & (1u << 8)) tc_run<DN, MODE, TN, 8>(a);
}
template <bool DN, int MODE>
void tc_tn(const TcArgs& a) {
    switch (a.w->tn) {
    case 64: tc_codes<DN, MODE, 64>(a); break;
    case 32: tc_codes<DN, MODE, 32>(a); break;
    default: tc_codes<DN, MODE, 16>(a); break;
    }
}
template <bool DN>
void tc_mode(int mode, const TcArgs& a) {
    switch (mode) {
    case 1: tc_tn<DN, 1>(a); break;
    case 4: tc_tn<DN, 4>(a); break;
#if !defined(STRATA_USE_HIP)
    case 8: tc_tn<DN, 8>(a); break;
    case 9: tc_tn<DN, 9>(a); break;
#endif
    default: tc_tn<DN, 0>(a); break;
    }
}

bool tc_is_volta(int dev) {
#if defined(STRATA_USE_HIP)
    (void) dev;
    return false;
#else
    int maj = 0, mnr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
    return maj == 7 && mnr == 0;
#endif
}
bool tc_has_i8(int dev) {   // q4dev MODE 8: mma m16n8k32 s8 (sm_80+)
#if defined(STRATA_USE_HIP)
    (void) dev;
    return false;
#else
    int maj = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    return maj >= 8;
#endif
}

// x [n_rows][K] floats -> the fp16 terms and scales in w
bool tc_split(GroupWork& w, const float* x, size_t n_rows, int K, int mode, cudaStream_t s) {
    const size_t elems = n_rows * static_cast<size_t>(K);
    const bool want_mid = (mode & 1) != 0;
    if (elems > w.x_cap || (want_mid && !w.xm)) {
        cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
        w.xh = w.xl = w.xm = nullptr;
        w.xs = nullptr;
        const size_t cap = std::max(elems, w.x_cap);
        bool ok = cudaMalloc(reinterpret_cast<void**>(&w.xh), cap * 2) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.xl), cap * 2) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&w.xs), cap / 64 * 4) == cudaSuccess && (!want_mid || cudaMalloc(reinterpret_cast<void**>(&w.xm), cap * 2) == cudaSuccess);
        if (!ok) { cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs); w.xh = w.xl = w.xm = nullptr; w.xs = nullptr; w.x_cap = 0; return false; }
        w.x_cap = cap;
    }
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (mode == 8) k_split_act<8><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, i8_mid(w, elems), w.xs);
    else if (mode & 1) k_split_act<1><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else if (mode & 4) k_split_act<4><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else k_split_act<0><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    return true;
}

bool tc_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* out, int mode,
           unsigned mask, cudaStream_t s) {
    if (w.tn == 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (tc_is_volta(dev)) mode &= ~4;   // the WMMA group step uses both terms
    if (mode == 8 && !tc_has_i8(dev)) mode = 0;
    const int K = dn ? I : D;
    if (!tc_split(w, x, dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k), K, mode, s)) return false;
    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, dn ? D : 2 * I, K, I, out, mask, s};
    {   // q4dev: STRATA_Q4_MOE_I8_TERMS=2: the experts use 2 of the 3 int8 activation terms (MODE 9)
        static const int terms = [] { const char* e = std::getenv("STRATA_Q4_MOE_I8_TERMS"); return e && *e ? std::atoi(e) : 3; }();
        if (mode == 8 && terms == 2) mode = 9;
    }
    if (dn) tc_mode<true>(mode, a);
    else tc_mode<false>(mode, a);
    return true;
}
}  // namespace

bool grouped_tc_available(int device) {
#if defined(STRATA_USE_HIP)
    // wave32 WMMA: gfx11 (RDNA3 / 3.5) and gfx12 (RDNA4)
    cudaDeviceProp dp{};
    return cudaGetDeviceProperties(&dp, device < 0 ? 0 : device) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
#else
    int maj = 0;
    return cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device < 0 ? 0 : device) == cudaSuccess && maj >= 7;
#endif
}
bool grouped_tc_code_ok(int code) { return code == 1 || (code >= 3 && code <= 8); }

// ---------------------------------------------------------------------------------------------------------------------------------------------- dense GEMM on the tensor cores (q4_prefill.hpp)
namespace {
__global__ void k_swiglu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q4_swiglu(g[i], u[i], 0.0f, 0);
}
}  // namespace
void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s) { k_swiglu_mul<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(g, u, out, n); }

int g_dense_tc_min_n = 0;
int g_dense_tc_mode = 0;

#if !defined(STRATA_USE_HIP)
namespace {

struct DenseWs {
    GroupWork g;   // only the pre-split activation buffers are used
    float* part = nullptr;
    size_t part_cap = 0;
    uint8_t* rp = nullptr;   // q4dev MODE 8: an S8_K matrix without a packed copy, repacked for this call (int8 [rows][K] + fp32 group scales)
    size_t rp_cap = 0;
};
std::mutex g_dw_mu;
std::map<cudaStream_t, DenseWs>& dense_map() {
    static std::map<cudaStream_t, DenseWs> m;
    return m;
}

template <int C, int MODE, int TN>
void dense_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t smem = tc_smem_bytes<C>(MODE, TN, dk::volta_extra_smem());
    auto kern = k_tc_dense<C, MODE, TN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(W, rows, K, N, g.xh, g.xl, MODE == 8 ? i8_mid(g, static_cast<size_t>(N) * K) : g.xm, g.xs, out, out_stride, zstride, e8p_dev());
}
template <int C, int MODE>
void dense_tn(int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (tn == 64) dense_run<C, MODE, 64>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else if (tn == 32) dense_run<C, MODE, 32>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dense_run<C, MODE, 16>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
}
template <int C>
void dense_mode(int mode, int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    switch (mode) {
    case 1: dense_tn<C, 1>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    case 4: dense_tn<C, 4>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    case 8: dense_tn<C, 8>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    default: dense_tn<C, 0>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    }
}

// out[t][r] = sum_z part[z][t][r], fixed order
__global__ void k_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}


// ---------------------------------------------------------------------------------------------------------------------------------------------- q4dev: int8 GEMM on the packed S8_K layout (MODE 8)
// out[t][r] = sum_g ep[r][g] * xs[t][g] * (S1 + S2 / 128 + S3 / 16384), S_i = the exact int32 group sums of the int8 weights q[r][64 g ..] with the activation terms x_i[t][64 g ..]
// (k_split_act<8>): the arithmetic of tc_body_i8 / repack_s8 (ep = Dh * (byte / 255)), in a conventional multistage GEMM: CTA 128 rows x 64 tokens, 8 warps of 32 x 32, one 64-group
// per stage, 3 stages of 16-byte cp.async, m16n8k32 s8 MMAs, the group combine in registers.  Grid (row blocks, token tiles, K slices); slice z covers the groups [z per, (z + 1) per).
constexpr int kI8pM = 128, kI8pN = 64, kI8pS = 3;
constexpr int kI8pA = kI8pM * kI8Ld, kI8pX = kI8pN * kI8Ld;
constexpr int kI8pStage = kI8pA + 3 * kI8pX + kI8pM * 4 + kI8pN * 4;
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(src));
}
__device__ __forceinline__ void cp_async4g(void* dst, const void* src) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(a), "l"(src));
}
template <int W>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(W)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
// S8_K -> packed (repack_s8's layout and scale formula): one thread per 16 output bytes; the source superblock (262 bytes) is 2-byte aligned
__global__ void k_repack8(const uint8_t* __restrict__ W, int rows, int K, int8_t* __restrict__ q, float* __restrict__ sc) {
    const int nsb = K >> 8;
    const size_t total = static_cast<size_t>(rows) * nsb * 16;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t sbi = i >> 4, row = sbi / nsb, sb = sbi - row * nsb;
        const int c = static_cast<int>(i & 15);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(W + sbi * 262);
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = static_cast<uint32_t>(src[3 + c * 8 + 2 * j]) | (static_cast<uint32_t>(src[3 + c * 8 + 2 * j + 1]) << 16);
        *reinterpret_cast<uint4*>(q + row * K + sb * 256 + c * 16) = make_uint4(w[0], w[1], w[2], w[3]);
        if (c < 4) {
            const uint8_t* blk = W + sbi * 262;
            const float Dh = __half2float(__ushort_as_half(src[0]));
            sc[row * (K >> 6) + sb * 4 + c] = Dh * (static_cast<float>(blk[2 + c]) / 255.0f);
        }
    }
}
__device__ __forceinline__ float i2f_exact(int v) { return __int_as_float(v + 0x4B400000) - 12582912.0f; }   // |v| < 2^22: exact, full-rate ALU

__global__ void __launch_bounds__(256, 1) k_i8p(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                 const int8_t* __restrict__ x3, const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 3, wn = warp >> 2;
    const int row0 = blockIdx.x * kI8pM, tok0 = blockIdx.y * kI8pN;
    const int nt = min(kI8pN, N - tok0);
    const int ngr = K >> 6, per = ngr / gridDim.z, g0 = blockIdx.z * per, g1 = g0 + per;
    out += blockIdx.z * zstride;
    const int8_t* xt[3] = {x1, x2, x3};
    auto load = [&](int st, int gi) {
        uint8_t* S = smem + st * kI8pStage;
#pragma unroll
        for (int j = 0; j < 2; ++j) {   // weights: 128 rows x 4 chunks
            const int idx = tid + 256 * j, r = idx >> 2, c = idx & 3;
            const int gr = min(row0 + r, rows - 1);
            cp_async16(S + r * kI8Ld + c * 16, q + static_cast<size_t>(gr) * K + gi * 64 + c * 16);
        }
#pragma unroll
        for (int t = 0; t < 3; ++t) {   // activation terms: 64 tokens x 4 chunks each
            const int tk = tid >> 2, c = tid & 3;
            const int gt = min(tok0 + tk, N - 1);
            cp_async16(S + kI8pA + t * kI8pX + tk * kI8Ld + c * 16, xt[t] + static_cast<size_t>(gt) * K + gi * 64 + c * 16);
        }
        float* E = reinterpret_cast<float*>(S + kI8pA + 3 * kI8pX);
        if (tid < kI8pM) cp_async4g(E + tid, ep + static_cast<size_t>(min(row0 + tid, rows - 1)) * ngr + gi);
        else if (tid < kI8pM + kI8pN) cp_async4g(E + tid, xs + static_cast<size_t>(min(tok0 + tid - kI8pM, N - 1)) * ngr + gi);
    };
    float tot[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) tot[a][b][0] = tot[a][b][1] = tot[a][b][2] = tot[a][b][3] = 0.0f;
#pragma unroll
    for (int st = 0; st < kI8pS - 1; ++st) {
        if (g0 + st < g1) load(st, g0 + st);
        cp_commit();
    }
    const int gq = lane >> 2, tq = lane & 3;
    const bool n0ok = wn * 32 < nt, n1ok = wn * 32 + 16 < nt;
#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        cp_wait<kI8pS - 2>();
        __syncthreads();
        {
            const int gp = gi + kI8pS - 1;
            if (gp < g1) load((gp - g0) % kI8pS, gp);
            cp_commit();
        }
        const uint8_t* S = smem + ((gi - g0) % kI8pS) * kI8pStage;
        const int8_t* A = reinterpret_cast<const int8_t*>(S);
        const float* E = reinterpret_cast<const float*>(S + kI8pA + 3 * kI8pX);
        int ci[3][2][4][4];
#pragma unroll
        for (int t = 0; t < 3; ++t)
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) ci[t][a][b][0] = ci[t][a][b][1] = ci[t][a][b][2] = ci[t][a][b][3] = 0;
        if (n0ok) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) dk::ldsm_x4(a[mt], A + (wm * 32 + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kI8Ld + kk * 32 + (lane >> 4) * 16);
#pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const int8_t* X = reinterpret_cast<const int8_t*>(S + kI8pA + t * kI8pX);
#pragma unroll
                    for (int nq = 0; nq < 2; ++nq) {
                        if (nq == 0 || n1ok) {
                            uint32_t b[4];
                            dk::ldsm_x4(b, X + (wn * 32 + nq * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kI8Ld + kk * 32 + ((lane >> 3) & 1) * 16);
#pragma unroll
                            for (int mt = 0; mt < 2; ++mt) {
                                mma_s8_16832(ci[t][mt][2 * nq], a[mt], b[0], b[1]);
                                mma_s8_16832(ci[t][mt][2 * nq + 1], a[mt], b[2], b[3]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float eA = E[wm * 32 + mt * 16 + gq], eB = E[wm * 32 + mt * 16 + gq + 8];
#pragma unroll
                for (int n8 = 0; n8 < 4; ++n8) {
                    const float c0 = E[kI8pM + wn * 32 + n8 * 8 + 2 * tq], c1 = E[kI8pM + wn * 32 + n8 * 8 + 2 * tq + 1];
                    float cg[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) cg[i] = fmaf(i2f_exact(ci[2][mt][n8][i]), 1.0f / 16384.0f, fmaf(i2f_exact(ci[1][mt][n8][i]), 1.0f / 128.0f, i2f_exact(ci[0][mt][n8][i])));
                    tot[mt][n8][0] += (eA * c0) * cg[0];
                    tot[mt][n8][1] += (eA * c1) * cg[1];
                    tot[mt][n8][2] += (eB * c0) * cg[2];
                    tot[mt][n8][3] += (eB * c1) * cg[3];
                }
            }
        }
    }
    cp_wait<0>();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int n8 = 0; n8 < 4; ++n8)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = row0 + wm * 32 + mt * 16 + gq + (i >> 1) * 8, c = wn * 32 + n8 * 8 + 2 * tq + (i & 1);
                if (r < rows && c < nt) out[static_cast<size_t>(tok0 + c) * out_stride + r] = tot[mt][n8][i];
            }
#endif
}

// R <= 8 rows of a packed S8_K matrix, one warp per token, fp32 arithmetic on the float activations
template <int R>
__global__ void __launch_bounds__(128) k_s8_rows_tok(const int8_t* __restrict__ q, const float* __restrict__ ep, int K, int N, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0), xb = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(r) * K + sb * 256 + idx0);
            const float eff = ep[static_cast<size_t>(r) * (K >> 6) + sb * 4 + g];
            const uint32_t ww[2] = {w.x, w.y};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
        if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
    }
}
}  // namespace

namespace {
// the int8 GEMM on activations already split by tc_split(ws.g, ..., mode 8)
bool i8p_launch(DenseWs& ws, const int8_t* q, const float* e, int rows, int K, int N, float* out, int out_stride, int dev, cudaStream_t s) {
        const int rb8 = (rows + kI8pM - 1) / kI8pM, tt8 = (N + kI8pN - 1) / kI8pN, ngr = K >> 6;
        int nz8 = 1;
        while (rb8 * tt8 * nz8 < 164 && nz8 < 16 && ngr % (nz8 * 2) == 0 && ngr / (nz8 * 2) >= 4) nz8 *= 2;
        float* dst = out;
        int stride = out_stride;
        size_t zs = 0;
        if (nz8 > 1) {
            const size_t needp = static_cast<size_t>(nz8) * N * rows;
            if (needp > ws.part_cap) {
                cudaFree(ws.part);
                ws.part = nullptr;
                ws.part_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws.part), needp * 4) != cudaSuccess) { ws.part = nullptr; return false; }
                ws.part_cap = needp;
            }
            dst = ws.part;
            stride = rows;
            zs = static_cast<size_t>(N) * rows;
        }
        constexpr int smem8 = kI8pS * kI8pStage;
        static std::atomic<bool> attr[16];
        if (dev < 0 || dev >= 16 || !attr[dev].load()) { cudaFuncSetAttribute(k_i8p, cudaFuncAttributeMaxDynamicSharedMemorySize, smem8); if (dev >= 0 && dev < 16) attr[dev] = true; }
        const int8_t* xb = reinterpret_cast<const int8_t*>(ws.g.xh);
        k_i8p<<<dim3(rb8, tt8, nz8), 256, smem8, s>>>(q, e, rows, K, N, xb, xb + static_cast<size_t>(N) * K, reinterpret_cast<const int8_t*>(ws.g.xl), ws.g.xs, dst, stride, zs);
        if (nz8 > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws.part, nz8, zs, N, rows, out, out_stride);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool i8p_gemm(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (!q || !ep || (K & 63) || N < 1 || rows < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (!tc_has_i8(dev)) return false;
    DenseWs* ws;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    if (!tc_split(ws->g, x, static_cast<size_t>(N), K, 8, s)) return false;
    return i8p_launch(*ws, q, ep, rows, K, N, out, out_stride, dev, s);
}

__global__ void k_quant_rows_i8(const float* __restrict__ W, int rows, int K, int8_t* __restrict__ q, float* __restrict__ ep) {
    const size_t ng = static_cast<size_t>(rows) * (K >> 6);
    const int lane = threadIdx.x & 31;
    for (size_t gi = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; gi < ng; gi += (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5) {
        const float2 v = *reinterpret_cast<const float2*>(W + gi * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = am > 0.0f ? am / 127.0f : 1.0f, inv = 1.0f / sc;
        const int a0 = __float2int_rn(v.x * inv), a1 = __float2int_rn(v.y * inv);
        *reinterpret_cast<uint16_t*>(q + gi * 64 + lane * 2) = static_cast<uint16_t>((a0 & 0xFF) | ((a1 & 0xFF) << 8));
        if (lane == 0) ep[gi] = sc;
    }
}
void quant_rows_i8(const float* W, int rows, int K, int8_t* q, float* ep, cudaStream_t s) { k_quant_rows_i8<<<1024, 256, 0, s>>>(W, rows, K, q, ep); }

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if ((!W && !(code == 8 && qp && ep)) || (K & 255) || N < 1 || rows < 1) return false;   // q4dev: W == nullptr = the original was freed (packed copy only)
    {
        int dv = 0;
        cudaGetDevice(&dv);
        if (!grouped_tc_available(dv)) return false;   // Pascal and older: no tensor cores, the scalar GEMV stays
    }
    if (rows <= 8 && code == 8 && qp && ep) {
        const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
        switch (rows) {
        case 1: k_s8_rows_tok<1><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 2: k_s8_rows_tok<2><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 3: k_s8_rows_tok<3><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 4: k_s8_rows_tok<4><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        default: k_s8_rows_tok<8><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        }
        return true;
    }
    if (code != 4 && code != 5 && code != 6 && code != 8) return false;
    if (!W && (g_dense_tc_mode != 8)) return false;   // q4dev: only the int8 path reads the packed copy
    int dev = 0;
    cudaGetDevice(&dev);
    int mode = g_dense_tc_mode;
    if (tc_is_volta(dev)) mode &= ~4;
    if (mode == 8 && !tc_has_i8(dev)) mode = 0;
    if (mode != 1 && mode != 4 && mode != 8) mode = 0;
    DenseWs* ws;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    if (!tc_split(ws->g, x, static_cast<size_t>(N), K, mode, s)) return false;
    static const bool i8p_on = [] { const char* e = std::getenv("STRATA_Q4_I8P"); return !e || std::atoi(e) != 0; }();
    if (mode == 8 && code == 8 && i8p_on) {   // q4dev: the int8 GEMM on the packed layout (a matrix without a packed copy is repacked first)
        const int8_t* q = qp;
        const float* e = ep;
        if (!q || !e) {
            const size_t qb = static_cast<size_t>(rows) * K, need = qb + static_cast<size_t>(rows) * (K / 64) * 4;
            if (need > ws->rp_cap) {
                cudaFree(ws->rp);
                ws->rp = nullptr;
                ws->rp_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws->rp), need) != cudaSuccess) { ws->rp = nullptr; return false; }
                ws->rp_cap = need;
            }
            k_repack8<<<1024, 256, 0, s>>>(W, rows, K, reinterpret_cast<int8_t*>(ws->rp), reinterpret_cast<float*>(ws->rp + qb));
            q = reinterpret_cast<const int8_t*>(ws->rp);
            e = reinterpret_cast<const float*>(ws->rp + qb);
        }
        return i8p_launch(*ws, q, e, rows, K, N, out, out_stride, dev, s);
    }
    if (!W) return false;   // q4dev: no packed int8 path on this card / setting
    const int rb = (rows + kTcM - 1) / kTcM, nsb = K >> 8;
    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= 160) { tn = cand; break; }
    }
    static const int force_tn = std::getenv("STRATA_Q4_DENSE_TN") ? std::atoi(std::getenv("STRATA_Q4_DENSE_TN")) : 0;
    if (force_tn == 16 || force_tn == 32 || force_tn == 64) tn = force_tn;
    const int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < 256 && nz < 8 && nsb % (nz * 2) == 0 && nsb / (nz * 2) >= 4) nz *= 2;
    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    if (nz > 1) {
        const size_t need = static_cast<size_t>(nz) * N * rows;
        if (need > ws->part_cap) {
            cudaFree(ws->part);
            ws->part = nullptr;
            ws->part_cap = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&ws->part), need * 4) != cudaSuccess) { ws->part = nullptr; return false; }
            ws->part_cap = need;
        }
        dst = ws->part;
        stride = rows;
        zstride = static_cast<size_t>(N) * rows;
    }
    switch (code) {
    case 4: dense_mode<4>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 5: dense_mode<5>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 6: dense_mode<6>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    default: dense_mode<8>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    }
    if (nz > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, nz, zstride, N, rows, out, out_stride);
    return true;
}

void dense_release() {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (auto& kv : dense_map()) {
        grouped_free(kv.second.g);
        cudaFree(kv.second.part);
        cudaFree(kv.second.rp);
    }
    dense_map().clear();
}
#else
bool dense_gemm(const uint8_t*, int, int, int, const int8_t*, const float*, const float*, int, float*, int, cudaStream_t) { return false; }
bool i8p_gemm(const int8_t*, const float*, int, int, const float*, int, float*, int, cudaStream_t) { return false; }
void quant_rows_i8(const float*, int, int, int8_t*, float*, cudaStream_t) {}
void dense_release() {}
#endif

void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s) {
    static const int force = std::getenv("STRATA_Q4_TC_TN") ? std::atoi(std::getenv("STRATA_Q4_TC_TN")) : 0;
    const int avg = P / std::max(1, w.n_exp);
    w.tn = (force == 16 || force == 32 || force == 64) ? force : avg >= 40 ? 64 : avg >= 12 ? 32 : 16;
    k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, w.tn);
}

bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, gu, mode, code_mask, s);
}

bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, mode, code_mask, s);
}

namespace debug {
void div255_all(float* out256, cudaStream_t s) { k_div255<<<1, 256, 0, s>>>(out256); }
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) { k_debug_decode<<<n_sb, 32, 0, s>>>(code, blocks, out, e8p_dev()); }
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) {
    const int grid = (rows + 3) / 4;
    if (q8) k_debug_dot<true><<<grid, 128, 0, s>>>(code, W, rows, K, q8, out, e8p_dev());
    else k_debug_dot<false><<<grid, 128, 0, s>>>(code, W, rows, K, x, out, e8p_dev());
}
}  // namespace debug

}  // namespace strata::q4lite::gpu
