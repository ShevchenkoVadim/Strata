// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N = 1..4 tokens, K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// q4dev v2 (Ampere decode): the same product, each warp R rows x one 512-wide K chunk per step (16-byte weight loads; the activations in registers serve
// R rows).  K % 512 == 0, N = 1..4; returns false (nothing launched) otherwise.  Float summation order differs from gemv_s8_split (rounding level).
// q4dev: an S_K matrix (code 4/5/6/8, its own superblock bytes) for N = 1..4 rows: each warp stages R weight rows into shared memory with 16-byte loads and
// decodes them as Ling's row_dot does (the same lane mapping, expressions and reduction): bit-identical to gemv_sk.  Needs row bytes % 16 == 0; false otherwise.
bool gemv_sk_rows(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// q4dev: decode GEMV kernels of gemv_dense, a bit mask (env STRATA_Q4_GEMV_V2, default 1): 1 = gemv_s8_rows for packed matrices of >= 512 rows,
// 2 = gemv_sk_rows for S6_K matrices, 4 = gemv_sk_rows for the other S_K codes, 8 = gemv_sk_rows uses the unrolled one-row kernel at K = 2048
// (else the shared-memory staging kernel); 0 = the kernels before (split / gemv_sk)
extern int g_gemv_v2;

bool gemv_s8_rows(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
