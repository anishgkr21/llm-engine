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
// Throws if any token id is outside [0, vocab); then nothing is written.
void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out);

// The token-id check embed() runs, on its own: throws std::invalid_argument naming the
// first id outside [0, vocab) and its position. The GPU path runs it on the host
// before copying tokens to the device, since a kernel cannot throw (DESIGN.md D22);
// sharing it keeps the two error messages identical.
void check_embed_tokens(const int32_t* tokens, int T, int vocab);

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

// The argument checks matmul() runs, on their own: shapes, null pointers, and y not
// overlapping x. Throws std::invalid_argument. The GPU path runs the same checks, so the
// two error messages stay identical (as check_embed_tokens, D22). Pointers are only
// compared, never read, so device pointers can be checked too.
void check_matmul(const float* x, const float* W, int T, int in, int out, const float* y);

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

// The argument checks rope_apply() runs, on their own (as check_matmul): the GPU op runs
// them too, so the messages stay identical. Pointers are only compared, never read.
void check_rope(const float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin);

// ---- Attention (DESIGN.md D10, D11, D14)

// Causal grouped-query attention, as HF's eager attention with repeat_kv:
//   q:    [T, n_heads, head_dim], queries for positions start_pos .. start_pos+T-1
//   k, v: [>= start_pos+T, n_kv_heads, head_dim], row i = position i (one layer of
//         the KV cache, already holding this call's keys/values)
//   out:  [T, n_heads, head_dim]  (may be the same buffer as q)
// Query head h uses KV head h / (n_heads / n_kv_heads). Query t sees keys
// 0 .. start_pos+t only; rows after that are never read. Scores are scaled by
// 1/sqrt(head_dim); softmax subtracts the row max. All sums are in double, each
// output rounds to fp32 once. (t, h) pairs are split across OpenMP threads; each
// output is computed by one thread, so results are identical for any thread count.
void attention(const float* q, const float* k, const float* v, int T, int start_pos, int n_heads,
               int n_kv_heads, int head_dim, float* out);

// The argument checks attention() runs, on their own (as check_matmul): the GPU op runs
// them too, so the messages stay identical. Pointers are only compared, never read.
void check_attention(const float* q, const float* k, const float* v, int T, int start_pos, int n_heads,
                     int n_kv_heads, int head_dim, const float* out);

// OpenMP thread control (no-ops returning 1 when built without OpenMP).
void set_num_threads(int n);
int max_threads();

}  // namespace llm::cpu
