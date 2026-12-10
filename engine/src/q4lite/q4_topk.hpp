// q4dev: the 64 best logits of each row on the card (sampling without copying 248K logits per row to the host).
//
// Order = the host samplers' (serve pick(), mtp make_dist()): descending value, ascending index on ties, -0 == +0.  Each candidate is one
// 64-bit key: (order-preserving bits of the value) << 32 | ~index, sorted descending.  A row with a non-finite logit is counted in nf[row]
// (the caller falls back to the full row: its order is not defined by these keys).
#pragma once
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

namespace strata::q4lite {

constexpr int kTopK = 64;

namespace gpu {
// scratch: topk64_scratch_elems(n_rows, V) uint64; out: n_rows x 64 keys; nf: n_rows ints (written, not accumulated).  False: V too large.
size_t topk64_scratch_elems(int n_rows, int V);
bool topk64_rows(const float* lg, int n_rows, int V, uint64_t* scratch, uint64_t* out, int* nf, cudaStream_t s);
}  // namespace gpu

inline float topk_val(uint64_t key) {
    uint32_t u = static_cast<uint32_t>(key >> 32);
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline int topk_idx(uint64_t key) { return static_cast<int>(~static_cast<uint32_t>(key)); }

}  // namespace strata::q4lite
