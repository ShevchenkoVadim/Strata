// src/q4lite/q4_gemv.cu - GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]) for 1..4 tokens.
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight; NT tokens share the weight
// reads (speculative verify windows).  The result differs from gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"

#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#include <cstdlib>

#include <cstdint>

namespace strata::q4lite::gpu {

constexpr int Sk_bytes(int code) { return strata::ling32::gpu::dev::sk_sb_bytes(code); }
int g_gemv_v2 = [] { const char* e = std::getenv("STRATA_Q4_GEMV_V2"); return e ? std::atoi(e) : 1; }();

namespace {

// q4dev: S_K rows kernel (see gemv_sk_rows).  Block = 4 warps, warp w = rows (blockIdx.x * 4 + w) * R ... + R - 1, the whole K.
template <int CODE, int R, int NT>
__global__ void __launch_bounds__(128) k_sk_rows(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    using namespace strata::ling32::gpu::dev;
    extern __shared__ uint4 sk_smem[];
    constexpr int kB = Sk<CODE>::kBytes;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;
    const int nsb = K >> 8, rb = nsb * kB, n16 = rb >> 4;
    uint8_t* sw = reinterpret_cast<uint8_t*>(sk_smem) + static_cast<size_t>(warp) * R * rb;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint4* src = reinterpret_cast<const uint4*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * rb);
        uint4* dst = reinterpret_cast<uint4*>(sw + r * rb);
        for (int i = lane; i < n16; i += 32) dst[i] = __ldcs(src + i);
    }
    __syncwarp();
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        float xs[NT][8];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb2 = xp[1];
            xs[t][0] = xa.x; xs[t][1] = xa.y; xs[t][2] = xa.z; xs[t][3] = xa.w; xs[t][4] = xb2.x; xs[t][5] = xb2.y; xs[t][6] = xb2.z; xs[t][7] = xb2.w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = sw + r * rb + sb * kB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
            const float eff = D * (static_cast<float>(blk[2 + g]) / 255.0f);
            uint32_t w[2];
            load_w8<CODE>(blk + 6, idx0, w);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t word = w[j >> 2];
                    const uint32_t byte = (word >> (8 * (j & 3))) & 0xFFu;
                    const float qv = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - Sk<CODE>::kHalf;
                    sum += qv * xs[t][j];
                }
                acc[r][t] += eff * sum;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (row0 + r < rows)
#pragma unroll
                for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
}

// q4dev: gemv_sk's own structure (one row per warp, row_dot's lane mapping and expressions), with the NSB superblocks of a row fully unrolled (every load in
// flight at once) and exactly NT tokens: bit-identical to gemv_sk
template <int CODE, int NT, int NSB>
__global__ void __launch_bounds__(128) k_sk_unr(const uint8_t* __restrict__ W, int rows, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    using namespace strata::ling32::gpu::dev;
    constexpr int kB = Sk<CODE>::kBytes, K = NSB * 256;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    const uint8_t* rowp = W + static_cast<size_t>(row) * NSB * kB;
    float eff[NSB];
    uint32_t w[NSB][2];
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
        const uint8_t* blk = rowp + sb * kB;
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(blk) | (__ldg(blk + 1) << 8))));
        eff[sb] = D * (static_cast<float>(__ldg(blk + 2 + g)) / 255.0f);
        load_w8<CODE>(blk + 6, idx0, w[sb]);
    }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb2 = xp[1];
            float sum = 0.0f;
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb2.x, xb2.y, xb2.z, xb2.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = w[sb][j >> 2];
                const uint32_t byte = (word >> (8 * (j & 3))) & 0xFFu;
                const float qv = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - Sk<CODE>::kHalf;
                sum += qv * xs[j];
            }
            acc[t] += eff[sb] * sum;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
}

template <int CODE, int NT>
bool launch_sk_rows(const uint8_t* W, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    if (K == 2048 && g_gemv_v2 & 8) {   // q4dev: the unrolled one-row kernel (bench mode 3 and gemv_dense)
        k_sk_unr<CODE, NT, 8><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, x, out, out_stride);
        return true;
    }
    const int rb = (K >> 8) * Sk_bytes(CODE);
    // R rows per warp while the grid keeps >= 160 blocks and the block's staging fits 48 KiB
    int R = 4;
    while (R > 1 && ((rows + 4 * R - 1) / (4 * R) < 160 || 4 * R * rb > 48 * 1024)) R >>= 1;
    if (4 * R * rb > 48 * 1024) return false;
    const size_t sh = static_cast<size_t>(4) * R * rb;
    switch (R) {
        case 4: k_sk_rows<CODE, 4, NT><<<(rows + 15) / 16, 128, sh, s>>>(W, rows, K, x, out, out_stride); break;
        case 2: k_sk_rows<CODE, 2, NT><<<(rows + 7) / 8, 128, sh, s>>>(W, rows, K, x, out, out_stride); break;
        default: k_sk_rows<CODE, 1, NT><<<(rows + 3) / 4, 128, sh, s>>>(W, rows, K, x, out, out_stride); break;
    }
    return true;
}
template <int CODE>
bool launch_sk_code(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: return launch_sk_rows<CODE, 1>(W, rows, K, x, out, out_stride, s);
        case 2: return launch_sk_rows<CODE, 2>(W, rows, K, x, out, out_stride, s);
        case 3: return launch_sk_rows<CODE, 3>(W, rows, K, x, out, out_stride, s);
        default: return launch_sk_rows<CODE, 4>(W, rows, K, x, out, out_stride, s);
    }
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8_split(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int NT>
void launch(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_split<4, 8, NT><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride);
    else if (nsb >= 4) k_s8_split<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride);
    else k_s8_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride);
}

// q4dev v2: block = WPR warps over R rows; warp `part` takes the 512-wide K chunks part, part + WPR, ...; lane l the 16 codes at l * 16 of a chunk
// (one fp32 group scale per 4 lanes).  Partial sums: lane products in order, x scale, warp butterfly, then the warps in a fixed order.
template <int R, int NT, int WPR>
__global__ void __launch_bounds__(32 * WPR) k_s8_rows(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * R;
    const int nch = K >> 9, ng = K >> 6;
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int c = warp; c < nch; c += WPR) {
        const int k0 = (c << 9) + (lane << 4);
        float xv[NT][16];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + k0);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 f = __ldg(xp + v);
                xv[t][4 * v] = f.x; xv[t][4 * v + 1] = f.y; xv[t][4 * v + 2] = f.z; xv[t][4 * v + 3] = f.w;
            }
        }
        uint4 w[R];
        float e[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(r0 + r, rows - 1);   // a tail tile reads a valid row and drops it at the end
            w[r] = __ldcs(reinterpret_cast<const uint4*>(q + static_cast<size_t>(row) * K + k0));
            e[r] = __ldg(ep + static_cast<size_t>(row) * ng + (k0 >> 6));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t ww[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float sacc = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) sacc += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xv[t][j];
                acc[r][t] += e[r] * sacc;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    if (WPR == 1) {
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (r0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r0 + r] = acc[r][t];
        return;
    }
    __shared__ float ps[WPR][R][NT];
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) ps[warp][r][t] = acc[r][t];
    __syncthreads();
    for (int i = threadIdx.x; i < R * NT; i += 32 * WPR) {
        const int r = i / NT, t = i % NT;
        if (r0 + r >= rows) continue;
        float v = ps[0][r][t];
        for (int p = 1; p < WPR; ++p) v += ps[p][r][t];   // fixed order
        out[static_cast<size_t>(t) * out_stride + r0 + r] = v;
    }
}

template <int NT>
bool launch_rows(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    const int nch = K >> 9;
    // enough blocks for every SM (>= 160 tiles) with the widest row tile; the K chunks spread over up to 4 warps
#define Q4_ROWS_GO(RR, WW) k_s8_rows<RR, NT, WW><<<(rows + RR - 1) / RR, 32 * WW, 0, s>>>(q, ep, rows, K, x, out, out_stride)
    const int wpr = nch >= 4 ? 4 : nch >= 2 ? 2 : 1;
    const int R = rows >= 8 * 160 ? 8 : rows >= 4 * 160 ? 4 : rows >= 2 * 160 ? 2 : 1;
    switch (R * 10 + wpr) {
        case 84: Q4_ROWS_GO(8, 4); break;
        case 82: Q4_ROWS_GO(8, 2); break;
        case 81: Q4_ROWS_GO(8, 1); break;
        case 44: Q4_ROWS_GO(4, 4); break;
        case 42: Q4_ROWS_GO(4, 2); break;
        case 41: Q4_ROWS_GO(4, 1); break;
        case 24: Q4_ROWS_GO(2, 4); break;
        case 22: Q4_ROWS_GO(2, 2); break;
        case 21: Q4_ROWS_GO(2, 1); break;
        case 14: Q4_ROWS_GO(1, 4); break;
        case 12: Q4_ROWS_GO(1, 2); break;
        default: Q4_ROWS_GO(1, 1); break;
    }
#undef Q4_ROWS_GO
    return true;
}

}  // namespace

bool gemv_sk_rows(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (N < 1 || N > 4 || rows < 1 || (K & 255) != 0 || ((K >> 8) * Sk_bytes(code)) % 16 != 0 || (reinterpret_cast<uintptr_t>(W) & 15) != 0) return false;
    switch (code) {
        case 4: return launch_sk_code<4>(W, rows, K, x, N, out, out_stride, s);
        case 5: return launch_sk_code<5>(W, rows, K, x, N, out, out_stride, s);
        case 6: return launch_sk_code<6>(W, rows, K, x, N, out, out_stride, s);
        case 8: return launch_sk_code<8>(W, rows, K, x, N, out, out_stride, s);
        default: return false;
    }
}

bool gemv_s8_rows(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (K % 512 != 0 || N < 1 || N > 4 || rows < 1) return false;
    switch (N) {
        case 1: return launch_rows<1>(q, ep, rows, K, x, out, out_stride, s);
        case 2: return launch_rows<2>(q, ep, rows, K, x, out, out_stride, s);
        case 3: return launch_rows<3>(q, ep, rows, K, x, out, out_stride, s);
        default: return launch_rows<4>(q, ep, rows, K, x, out, out_stride, s);
    }
}

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch<1>(q, ep, rows, K, x, out, out_stride, s); break;
        case 2: launch<2>(q, ep, rows, K, x, out, out_stride, s); break;
        case 3: launch<3>(q, ep, rows, K, x, out, out_stride, s); break;
        default: launch<4>(q, ep, rows, K, x, out, out_stride, s); break;
    }
}

}  // namespace strata::q4lite::gpu
