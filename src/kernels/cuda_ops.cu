// CUDA ops for the forward pass (DESIGN.md D22). Naive first versions: correct and
// simple, checked against the CPU ops. Phase 3 makes them fast.
#include "kernels/cuda_ops.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "runtime/cuda_check.h"

namespace llm::cuda {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument(msg);
}

constexpr int kEmbedThreads = 256;
constexpr int kNormThreads = 256;  // a power of two: the tree reduction halves it each step
constexpr int kElementwiseThreads = 256;

// One block per token. The block's threads copy the row together: thread i copies
// elements i, i + 256, i + 512, ... Neighbouring threads touch neighbouring addresses,
// so each warp's 32 reads (and writes) combine into a few wide memory transactions
// (coalescing). Every thread of the block reads the same tokens[t]; the hardware
// serves that as one broadcast. Row starts are computed in 64 bits: vocab * dim is
// 262,668,288 for Llama 3.2 1B, inside int32, but a larger model would not be.
__global__ void embed_kernel(const float* __restrict__ table, int dim, const int32_t* __restrict__ tokens,
                             float* __restrict__ out) {
  const int t = blockIdx.x;
  const float* src = table + static_cast<int64_t>(tokens[t]) * dim;
  float* dst = out + static_cast<int64_t>(t) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
}

// RMSNorm: one block per row, 256 threads (D23).
// 1. Each thread sums the squares of elements i, i+256, ... in fp32 with fma (one
//    rounding per element: the first fma rounds the square itself).
// 2. The 256 partial sums are added in a tree in shared memory: 128 threads add pairs,
//    then 64, ..., then 1. __syncthreads() between steps, so no thread reads a partial
//    sum before the thread writing it has finished. The order is fixed, so the result
//    is the same on every run.
// 3. Every thread reads the total and computes the same inv_rms, then scales its own
//    elements in HF's order: w * (x * inv_rms).
// Every fp32 operation is an explicit round-to-nearest intrinsic (__fmaf_rn, __fadd_rn,
// __fdiv_rn, __fsqrt_rn, __fmul_rn). The arithmetic is then fixed by the source, not by
// nvcc's contraction or precision flags, and tools/rmsnorm_fp32_model.py repeats it bit
// for bit; the tests require the GPU to equal that model exactly (D23).
// In place (out == x) is safe: every read for the sum happens before the first barrier,
// and in step 3 each element is read and then written by the same thread. So x and
// out carry no __restrict__.
__global__ void rmsnorm_kernel(const float* x, const float* w, int dim, float eps, float* out) {
  __shared__ float partial[kNormThreads];
  const float* xr = x + static_cast<int64_t>(blockIdx.x) * dim;
  float* yr = out + static_cast<int64_t>(blockIdx.x) * dim;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum = __fmaf_rn(xr[i], xr[i], sum);
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (static_cast<int>(threadIdx.x) < stride) partial[threadIdx.x] = __fadd_rn(partial[threadIdx.x], partial[threadIdx.x + stride]);
    __syncthreads();
  }

  const float mean_sq = __fdiv_rn(partial[0], static_cast<float>(dim));
  const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
  for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = __fmul_rn(w[i], __fmul_rn(xr[i], inv_rms));
}

// SiLU-multiply: one thread per element, 64-bit index (n reaches T * hidden_dim).
// Consecutive threads read consecutive elements, so accesses are coalesced. The
// formula is the CPU op's, in fp32: expf (within 2 ULP without fast-math), one add,
// a correctly rounded division, one multiply. out may alias gate or up: each element
// is read and then written by the same thread, so no __restrict__.
__global__ void silu_mul_kernel(const float* gate, const float* up, int64_t n, float* out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = g / (1.0f + expf(-g)) * up[i];
  }
}

}  // namespace

void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out) {
  // The same argument checks and messages as llm::cpu::embed.
  require(vocab > 0 && dim > 0 && T >= 0, "embed: need vocab > 0, dim > 0, T >= 0");
  require(table && out && (tokens || T == 0), "embed: null pointer");
  if (T == 0) return;  // a launch with zero blocks is an error, and there is nothing to do
  embed_kernel<<<T, kEmbedThreads>>>(table, dim, tokens, out);
  CUDA_CHECK(cudaGetLastError());  // launch errors; the copy itself runs asynchronously
}

void rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out) {
  // The same argument checks and messages as llm::cpu::rmsnorm.
  require(dim > 0 && T >= 0, "rmsnorm: need dim > 0, T >= 0");
  require(eps >= 0.0f, "rmsnorm: eps must be >= 0");
  require(x && w && out, "rmsnorm: null pointer");
  if (T == 0) return;
  rmsnorm_kernel<<<T, kNormThreads>>>(x, w, dim, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  // The same argument checks and messages as llm::cpu::silu_mul.
  require(n >= 0, "silu_mul: need n >= 0");
  require((gate && up && out) || n == 0, "silu_mul: null pointer");
  if (n == 0) return;
  const int64_t blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  require(blocks <= 2147483647, "silu_mul: n too large for one launch");  // grid x limit 2^31 - 1
  silu_mul_kernel<<<static_cast<unsigned int>(blocks), kElementwiseThreads>>>(gate, up, n, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace llm::cuda
