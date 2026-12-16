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

// Linear layer without bias, as in nn.Linear / F.linear:
//   y[t, r] = sum_k x[t, k] * W[r, k]
//   x: [T, in]   W: [out, in] (HF layout, row-major)   y: [T, out]
// Output rows r are split across OpenMP threads. Each y[t, r] is computed by one
// thread, summing k in ascending order in double, so results are bit-identical
// for any thread count. y must not overlap x.
void matmul(const float* x, const float* W, int T, int in, int out, float* y);

// SwiGLU activation, as in LlamaMLP:  out[i] = silu(gate[i]) * up[i],
// with silu(z) = z / (1 + exp(-z)). n elements. out may be gate or up.
void silu_mul(const float* gate, const float* up, int64_t n, float* out);

// OpenMP thread control (no-ops returning 1 when built without OpenMP).
void set_num_threads(int n);
int max_threads();

}  // namespace llm::cpu
