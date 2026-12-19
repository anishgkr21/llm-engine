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

}  // namespace

void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out) {
  // The same argument checks and messages as llm::cpu::embed.
  require(vocab > 0 && dim > 0 && T >= 0, "embed: need vocab > 0, dim > 0, T >= 0");
  require(table && out && (tokens || T == 0), "embed: null pointer");
  if (T == 0) return;  // a launch with zero blocks is an error, and there is nothing to do
  embed_kernel<<<T, kEmbedThreads>>>(table, dim, tokens, out);
  CUDA_CHECK(cudaGetLastError());  // launch errors; the copy itself runs asynchronously
}

}  // namespace llm::cuda
