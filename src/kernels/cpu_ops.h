// CPU reference ops for the forward pass (DESIGN.md D11, D13).
//
// These are the oracle for the CUDA kernels later, so they favour accuracy and
// clarity over speed: fp32 inputs and outputs, sums accumulated in double and
// rounded to fp32 once. All matrices are row-major. Invalid arguments throw
// std::invalid_argument.
#pragma once

#include <cstdint>

namespace llm::cpu {

// Embedding lookup: out[t, :] = table[tokens[t], :].
//   table: [vocab, dim]   tokens: [T]   out: [T, dim]
// Throws if any token id is outside [0, vocab).
void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out);

// RMSNorm, as in LlamaRMSNorm:
//   out[t, i] = w[i] * x[t, i] / sqrt(mean_j(x[t, j]^2) + eps)
//   x, out: [T, dim]   w: [dim]
// out may be the same buffer as x (in-place).
void rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out);

}  // namespace llm::cpu
