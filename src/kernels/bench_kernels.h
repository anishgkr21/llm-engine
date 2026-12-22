// Kernels for the bandwidth ceiling of the benchmarks (DESIGN.md D27). Built only with LLM_CUDA.
#pragma once

#include <cstdint>

namespace llm::cuda {

// Reads n floats (n a multiple of 4, x 16-byte aligned) with coalesced float4 loads in a
// grid-stride loop; each thread adds what it read and writes its sum to partial[thread]
// (blocks * threads floats), so the loads cannot be optimized away. The reads dominate the
// traffic: the bytes to count are 4 * n. Launches on the default stream and returns.
void bench_read(const float* x, int64_t n, float* partial, int blocks, int threads);

}  // namespace llm::cuda
