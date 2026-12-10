// q4dev: top-64 of each logit row on the card (see q4_topk.hpp).  Two passes: every 4096-wide tile of a row is sorted in shared memory
// (bitonic, descending 64-bit keys) and gives its 64 best; then each row's candidates (<= 4096) are sorted once more.
#include "q4_topk.hpp"

namespace strata::q4lite::gpu {
namespace {
constexpr int TILE = 4096, TPB = 512;

__device__ __forceinline__ uint64_t key_of(float v, int i) {
    if (v == 0.0f) v = 0.0f;   // -0 == +0 for the host's comparisons: one key
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(~static_cast<uint32_t>(i));
}

__device__ __forceinline__ void sort_desc(uint64_t* s) {
    for (int k = 2; k <= TILE; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = threadIdx.x; t < TILE; t += TPB) {
                const int o = t ^ j;
                if (o > t) {
                    const uint64_t a = s[t], b = s[o];
                    if (((t & k) == 0) ? (a < b) : (a > b)) { s[t] = b; s[o] = a; }
                }
            }
            __syncthreads();
        }
}

__global__ void __launch_bounds__(TPB) tile_top(const float* __restrict__ lg, int V, int nb, uint64_t* __restrict__ cand, int* __restrict__ nf) {
    extern __shared__ uint64_t sk[];
    const int row = blockIdx.y, b = blockIdx.x;
    const float* r = lg + static_cast<size_t>(row) * V;
    const int lo = b * TILE;
    int bad = 0;
    for (int t = threadIdx.x; t < TILE; t += TPB) {
        const int i = lo + t;
        uint64_t k = 0;
        if (i < V) {
            const float v = r[i];
            if (!isfinite(v)) ++bad;
            else k = key_of(v, i);
        }
        sk[t] = k;
    }
    if (bad) atomicAdd(nf + row, bad);
    __syncthreads();
    sort_desc(sk);
    for (int t = threadIdx.x; t < kTopK; t += TPB) cand[(static_cast<size_t>(row) * nb + b) * kTopK + t] = sk[t];
}

__global__ void __launch_bounds__(TPB) row_top(const uint64_t* __restrict__ cand, int nb, uint64_t* __restrict__ out) {
    extern __shared__ uint64_t sk[];
    const int row = blockIdx.x, n = nb * kTopK;
    for (int t = threadIdx.x; t < TILE; t += TPB) sk[t] = t < n ? cand[static_cast<size_t>(row) * n + t] : 0;
    __syncthreads();
    sort_desc(sk);
    for (int t = threadIdx.x; t < kTopK; t += TPB) out[static_cast<size_t>(row) * kTopK + t] = sk[t];
}
}  // namespace

size_t topk64_scratch_elems(int n_rows, int V) { return static_cast<size_t>(n_rows) * ((V + TILE - 1) / TILE) * kTopK; }

bool topk64_rows(const float* lg, int n_rows, int V, uint64_t* scratch, uint64_t* out, int* nf, cudaStream_t s) {
    const int nb = (V + TILE - 1) / TILE;
    if (n_rows < 1 || nb * kTopK > TILE) return false;
    const size_t sh = TILE * sizeof(uint64_t);
    if (cudaMemsetAsync(nf, 0, n_rows * sizeof(int), s) != cudaSuccess) return false;
    tile_top<<<dim3(nb, n_rows), TPB, sh, s>>>(lg, V, nb, scratch, nf);
    row_top<<<n_rows, TPB, sh, s>>>(scratch, nb, out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::q4lite::gpu
