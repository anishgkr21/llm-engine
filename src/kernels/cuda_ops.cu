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
// 1. Each thread sums the squares of elements i, i+256, ... in fp32 (nvcc fuses
//    sum + x*x into one fma, which rounds once instead of twice).
// 2. The 256 partial sums are added in a tree in shared memory: 128 threads add pairs,
//    then 64, ..., then 1. __syncthreads() between steps, so no thread reads a partial
//    sum before the thread writing it has finished. The order is fixed, so the result
//    is the same on every run.
// 3. Every thread reads the total and computes the same inv_rms (correctly rounded
//    sqrtf and division: no fast-math), then scales its own elements in HF's order.
// In place (out == x) is safe: every read for the sum happens before the first barrier,
// and in step 3 each element is read and then written by the same thread. So x and
// out carry no __restrict__.
__global__ void rmsnorm_kernel(const float* x, const float* w, int dim, float eps, float* out) {
  __shared__ float partial[kNormThreads];
  const float* xr = x + static_cast<int64_t>(blockIdx.x) * dim;
  float* yr = out + static_cast<int64_t>(blockIdx.x) * dim;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i] * xr[i];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (static_cast<int>(threadIdx.x) < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }

  const float inv_rms = 1.0f / sqrtf(partial[0] / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = w[i] * (xr[i] * inv_rms);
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

}  // namespace llm::cuda
