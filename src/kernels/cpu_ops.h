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

// ---- RoPE (DESIGN.md D12). All three repeat Hugging Face's fp32 arithmetic step
// by step, so results match HF bit for bit (or within cos/sin's last bit).

enum RopeScalingType : int { kRopeNone = 0, kRopeLlama3 = 1 };

// inv_freq[i] for i in [0, head_dim/2): 1 / theta^(2i/head_dim), then (for Llama 3
// scaling) the band adjustment of transformers' _compute_llama3_parameters.
void rope_inv_freq(int head_dim, float theta, int scaling_type, float factor, float low_freq_factor,
                   float high_freq_factor, int orig_max_pos, float* inv_freq);

// cos/sin tables for positions start_pos .. start_pos+T-1, laid out like HF's
// LlamaRotaryEmbedding output: [T, head_dim], with columns i and i + head_dim/2 equal.
// angle = float(pos) * inv_freq[i] in fp32; cos/sin of that angle rounded once.
void rope_cos_sin(const float* inv_freq, int head_dim, int start_pos, int T, float* cos_out,
                  float* sin_out);

// In-place rotation of x: [T, n_heads, head_dim] (row t is n_heads*head_dim floats),
// as HF's apply_rotary_pos_emb: x*cos + rotate_half(x)*sin, where dims i and
// i + head_dim/2 form a pair. cos/sin: [T, head_dim] from rope_cos_sin.
void rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin);

// OpenMP thread control (no-ops returning 1 when built without OpenMP).
void set_num_threads(int n);
int max_threads();

}  // namespace llm::cpu
