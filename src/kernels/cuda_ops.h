// CUDA ops for the forward pass (DESIGN.md D22). The GPU counterparts of cpu_ops.h,
// with the same arguments, checked against those CPU ops. Built only with LLM_CUDA.
//
// Conventions:
//   - Every array argument is a DEVICE pointer, fp32 row-major as in cpu_ops.h.
//   - Arithmetic is fp32, so results are not bit-identical to the CPU ops (which sum in
//     double, D11). Each kernel equals an fp32 model bit for bit and is within a bound
//     derived before measuring of its CPU op (D23-D26). Compiled without --use_fast_math.
//   - Ops are launched on the default stream and return without waiting. Errors in
//     the launch itself throw (CUDA_CHECK); errors while the kernel runs show up at
//     the next synchronizing call (cudaDeviceSynchronize, cudaMemcpy).
//   - Invalid sizes or null pointers throw std::invalid_argument, as on the CPU.
//   - Plain C++ header: no CUDA headers, so host-only code can include it.
#pragma once

#include <cstdint>

namespace llm::cuda {

// Embedding lookup: out[t, :] = table[tokens[t], :].
//   table: [vocab, dim]   tokens: [T]   out: [T, dim]   (all on the device)
// The token ids are NOT checked: a kernel cannot throw, and an out-of-range id would
// read outside the table. Whoever copies the ids to the device checks them on the
// host first with llm::cpu::check_embed_tokens (D22). T == 0 launches nothing.
void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out);

// RMSNorm, as in LlamaRMSNorm, in fp32:
//   out[t, i] = w[i] * (x[t, i] * (1 / sqrt(mean_j(x[t, j]^2) + eps)))
//   x, out: [T, dim]   w: [dim]
// out may equal x (in place). Each row is computed the same way whatever T is, so a
// row's result does not depend on the other rows (decode == prefill, D13), and the
// fixed summation order gives the same bits on every run.
void rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out);

// SwiGLU's elementwise part, in fp32 (D26 16a):
//   out[i] = fl(fl(gate[i] / fl(1 + exp_rn(-gate[i]))) * up[i])   (silu(gate) * up), n elements.
// Bit for bit equal to tools/silu_fp32_model.py, and within 6.97 u relative of the CPU op
// where every intermediate is normal (g >= -80, ...). For gate below about -88.7,
// exp_rn(-gate) is inf and the result is -0 (times up), where the exact value is a tiny
// subnormal. out may equal gate or up.
void silu_mul(const float* gate, const float* up, int64_t n, float* out);

// Residual add, in place: x[i] = x[i] + y[i] in fp32, n elements (D26 16b). One correctly
// rounded add per element, so bit-identical to the CPU forward pass's add_inplace (and to
// numpy's float32 add). y must not be x.
void add_inplace(float* x, const float* y, int64_t n);

// Linear layer without bias, as llm::cpu::matmul, in fp32 (D24):
//   y[t, o] = sum_k x[t, k] * W[o, k]
//   x: [T, in]   W: [out, in] (HF layout)   y: [T, out]   (all on the device)
// One warp per output. Lane j accumulates k = j, j+32, ... in order with fma; the 32
// partial sums are added in a 5-step shuffle tree. Every operation is round-to-nearest,
// so the result is fixed by the source (tools/matmul_fp32_model.py repeats it bit for
// bit). Each output is computed the same way whatever T is (decode == prefill).
// Argument checks and messages are llm::cpu::check_matmul's; y must not overlap x.
// T must be at most 65535 (the grid's y limit).
void matmul(const float* x, const float* W, int T, int in, int out, float* y);

// RoPE, in place, as llm::cpu::rope_apply (D25):
//   x: [T, n_heads, head_dim]   cos, sin: [T, head_dim], rows for positions
//   start_pos .. start_pos+T-1 (from llm::cpu::rope_cos_sin, computed on the host).
// Dims i and i + head_dim/2 form a pair: x[i]*cos - x[i+half]*sin, x[i+half]*cos + x[i]*sin,
// each product rounded, then the sum: the CPU op's fp32 arithmetic, so the result is
// bit-identical to it. Argument checks and messages are llm::cpu::check_rope's.
void rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin);

// Causal grouped-query attention, as llm::cpu::attention, in fp32 (D25 15):
//   q, out: [T, n_heads, head_dim]   k, v: [>= start_pos+T, n_kv_heads, head_dim], one layer
//   of the KV cache (e.g. DeviceKVCache::k(layer, 0)), already holding this call's rows.
// One warp per (row, head): scores as in matmul, max, exp_rn, the sum, a sequential fma
// over the keys for each output, one division; every operation round-to-nearest, so
// tools/attention_fp32_model.py repeats it bit for bit. out may equal q. Argument checks
// and messages are llm::cpu::check_attention's, plus start_pos + T <= 2048 (shared memory).
void attention(const float* q, const float* k, const float* v, int T, int start_pos, int n_heads, int n_kv_heads,
               int head_dim, float* out);

// exp_rn (kernels/exp_rn.cuh, D25), the softmax's exp, elementwise over n floats, for
// testing it against its fp32 model. y must not overlap x.
void exp_rn(const float* x, int64_t n, float* y);

// The exhaustive check of exp_rn: every float whose bit pattern lies in
// [first_bits, last_bits], compared on the device with double exp. Synchronous.
struct ExpSweep {
  int64_t count = 0;                  // floats checked
  double max_ulp = 0;                 // worst |exp_rn(x) - e^x| in ULPs of e^x
  uint32_t worst_bits = 0;            // the x where it occurred, as bits
  int64_t not_correctly_rounded = 0;  // results that differ from e^x rounded to nearest
};
ExpSweep exp_rn_sweep(uint32_t first_bits, uint32_t last_bits);

}  // namespace llm::cuda
