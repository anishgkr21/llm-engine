// Kernels for the bandwidth ceiling of the benchmarks (DESIGN.md D27).
#include "kernels/bench_kernels.h"

#include <cuda_runtime.h>

#include <stdexcept>

#include "runtime/cuda_check.h"

namespace llm::cuda {

namespace {

// Thread t reads float4 elements t, t + stride, ... Consecutive threads read consecutive
// 16-byte elements, so each warp's load is one 512-byte coalesced transaction set.
__global__ void read_kernel(const float4* __restrict__ x, int64_t n4, float* __restrict__ partial) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float s = 0.0f;
  for (int64_t i = tid; i < n4; i += stride) {
    const float4 v = x[i];
    s += (v.x + v.y) + (v.z + v.w);
  }
  partial[tid] = s;
}

}  // namespace

void bench_read(const float* x, int64_t n, float* partial, int blocks, int threads) {
  if (n <= 0 || n % 4 != 0 || !x || !partial || blocks <= 0 || threads <= 0) {
    throw std::invalid_argument("bench_read: need n > 0, a multiple of 4, and non-null buffers");
  }
  read_kernel<<<blocks, threads>>>(reinterpret_cast<const float4*>(x), n / 4, partial);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace llm::cuda
