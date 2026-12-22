// CUDA ops for the forward pass (DESIGN.md D22). Naive first versions: correct and
// simple, checked against the CPU ops. Phase 3 makes them fast.
#include "kernels/cuda_ops.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/cpu_ops.h"
#include "kernels/exp_rn.cuh"
#include "runtime/cuda_check.h"
#include "runtime/device_buffer.h"

namespace llm::cuda {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument(msg);
}

constexpr int kEmbedThreads = 256;
constexpr int kNormThreads = 256;  // a power of two: the tree reduction halves it each step
constexpr int kElementwiseThreads = 256;
constexpr int kWarp = 32;
constexpr int kMatmulThreads = 256;  // 8 warps per block, so 8 outputs per block
constexpr int kMatmulMaxT = 65535;   // gridDim.y limit
constexpr int kRopeThreads = 256;
constexpr int kSweepBlocks = 2048;
constexpr int kAttnWarps = 4;        // warps per attention block, one (row, head) each
constexpr int kAttnMaxCtx = 2048;    // scores in shared memory: 4 * 2048 floats = 32 KB per block  // the exp sweep's grid: 2048 x 256 threads, each a strided share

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

// SiLU-multiply: one thread per element, 64-bit index (n reaches T * hidden_dim) (D26 16a).
// Consecutive threads read consecutive elements, so accesses are coalesced.
// out = fl(fl(g / fl(1 + exp_rn(-g))) * up): exp_rn (the softmax's exp, D25 14c) and three
// round-to-nearest intrinsics, so tools/silu_fp32_model.py repeats it bit for bit (expf is
// not specified to the bit). Negating g is exact. out may alias gate or up: each element
// is read and then written by the same thread, so no __restrict__.
__global__ void silu_mul_kernel(const float* gate, const float* up, int64_t n, float* out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, exp_rn(-g))), up[i]);
  }
}

// Residual add, in place: x[i] = fl(x[i] + y[i]) (D26 16b). One correctly rounded fp32 add,
// the CPU's add_inplace exactly, so the result is bit-identical to it. One thread per element.
__global__ void add_inplace_kernel(float* __restrict__ x, const float* __restrict__ y, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = __fadd_rn(x[i], y[i]);
}

// Matmul: one warp per output y[t, o] (D24). Block (x, y) holds 8 warps, for outputs
// o = 8 * blockIdx.x + warp of token t = blockIdx.y.
// 1. Lane j accumulates x[t, k] * W[o, k] for k = j, j+32, j+64, ... in ascending order
//    with __fmaf_rn (the first fma rounds the product itself). In each step the warp's
//    32 lanes read 32 consecutive floats of W's row and of x's row: one 128-byte
//    transaction each (coalesced). Every warp of a block reads the same x row.
// 2. The 32 partial sums are added in a tree with warp shuffles: at offset 16, 8, 4, 2, 1
//    lane i adds the value of lane i + offset (__shfl_down_sync, __fadd_rn). After 5
//    steps lane 0 holds the total and writes it. No shared memory and no barrier: a
//    warp's lanes exchange registers directly.
// A warp whose o is past the end returns before the shuffles. o is the same for all 32
// lanes of a warp, so a warp either runs whole or exits whole, and the full-mask shuffle
// never waits for a lane that has left.
__global__ void matmul_kernel(const float* __restrict__ x, const float* __restrict__ W, int in, int out,
                              float* __restrict__ y) {
  const int lane = threadIdx.x % kWarp;
  const int o = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
  if (o >= out) return;
  const float* xr = x + static_cast<int64_t>(blockIdx.y) * in;
  const float* wr = W + static_cast<int64_t>(o) * in;

  float acc = 0.0f;
  for (int k = lane; k < in; k += kWarp) acc = __fmaf_rn(xr[k], wr[k], acc);
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, offset));
  }
  if (lane == 0) y[static_cast<int64_t>(blockIdx.y) * out + o] = acc;
}

// RoPE: one thread per rotated pair (t, h, i), i < head_dim/2 (D25). The thread reads
// a = x[i] and b = x[i + half] of its (t, h) row and writes both rotated values, so no
// other thread touches them and in place is safe. Consecutive threads take consecutive
// i, so a warp reads 32 consecutive floats of each half (coalesced).
// The arithmetic is the CPU op's, which is HF's: two products, each rounded, then one
// rounded sum. Written with __fmul_rn/__fadd_rn because nvcc would otherwise contract
// a*c + (-b)*s into an fma (one rounding fewer), giving different bits from the CPU op.
// The intrinsics are never contracted. Negating b is exact.
__global__ void rope_kernel(float* x, int n_heads, int half, int64_t n, const float* __restrict__ cos,
                            const float* __restrict__ sin) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const int i = static_cast<int>(idx % half);
  const int64_t row = idx / half;                    // t * n_heads + h
  const int64_t t = row / n_heads;
  float* v = x + row * 2 * half;
  const float* c = cos + t * 2 * half;
  const float* s = sin + t * 2 * half;
  const float a = v[i], b = v[i + half];
  v[i] = __fadd_rn(__fmul_rn(a, c[i]), __fmul_rn(-b, s[i]));
  v[i + half] = __fadd_rn(__fmul_rn(b, c[i + half]), __fmul_rn(a, s[i + half]));
}

// exp_rn elementwise, for testing it against its model (D25 14c).
__global__ void exp_rn_kernel(const float* __restrict__ x, int64_t n, float* __restrict__ y) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = exp_rn(x[i]);
}

// The exhaustive check of exp_rn: every float whose bits lie in [first, first + count).
// Each thread keeps its own worst error (in ULPs of the exact e^x, taken from double exp,
// whose error is ~1e-16 relative), the bits where it occurred, and how many results differ
// from e^x correctly rounded; the host combines the threads' results.
__global__ void exp_sweep_kernel(uint32_t first, int64_t count, double* max_err, uint32_t* worst_bits,
                                 unsigned long long* not_cr) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double m = -1.0;
  uint32_t wb = first;
  unsigned long long bad = 0;
  for (int64_t i = tid; i < count; i += stride) {
    const uint32_t bits = first + static_cast<uint32_t>(i);
    const float x = __uint_as_float(bits);
    const float y = exp_rn(x);
    const double e = exp(static_cast<double>(x));
    int ex = 0;
    frexp(fmax(e, 0x1p-126), &ex);             // e in [2^(ex-1), 2^ex); subnormal spacing below 2^-126
    double err = fabs(static_cast<double>(y) - e) / ldexp(1.0, ex - 24);
    if (err != err) err = INFINITY;            // a NaN result is the worst possible
    if (err > m) {
      m = err;
      wb = bits;
    }
    bad += (y != __double2float_rn(e)) ? 1 : 0;
  }
  max_err[tid] = m;
  worst_bits[tid] = wb;
  not_cr[tid] = bad;
}

// Naive attention: one warp per (query row t, head h), 4 warps per block (D25 15).
// Warp w = t * n_heads + h; query head h reads KV head h / (n_heads / n_kv_heads). Row t
// sits at position start_pos + t and sees keys 0 .. n_keys - 1, n_keys = start_pos + t + 1:
// the causal mask is the loop bound, so no later key is ever read. Each warp keeps its
// scores, then its weights, in its own slice of shared memory (start_pos + T floats).
// 1. Scores: for each key j the lanes split q.k_j over d (fma, stride 32), the shuffle tree
//    adds the 32 partial sums (as in matmul), and lane 0 stores fl(dot * scale).
// 2. Max over the scores: each lane over its strided j, then a butterfly (xor) max, so every
//    lane ends with it. Exact.
// 3. Weights e_j = exp_rn(fl(s_j - max)), stored over the scores; each lane sums its own
//    strided j from 0, then the tree; lane 0's total is broadcast.
// 4. Output: lane l owns d = l, l + 32, ...: A_d = fma(e_j, v_jd, A_d) over j in order (the
//    32 lanes read one V row together: coalesced), then out_d = fl(A_d / sum).
// Every operation is round-to-nearest, so tools/attention_fp32_model.py repeats the result
// bit for bit. In place (out == q) is safe: a warp reads only its own q slice, in step 1,
// before it writes the same slice in step 4. So q and out carry no __restrict__.
__global__ void attention_kernel(const float* q, const float* __restrict__ k, const float* __restrict__ v,
                                 int T, int start_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
                                 float* out) {
  extern __shared__ float smem[];
  const int lane = threadIdx.x % kWarp;
  const int warp_in_block = threadIdx.x / kWarp;
  const int64_t w = static_cast<int64_t>(blockIdx.x) * kAttnWarps + warp_in_block;
  if (w >= static_cast<int64_t>(T) * n_heads) return;  // whole warps only
  const int t = static_cast<int>(w / n_heads);
  const int h = static_cast<int>(w % n_heads);
  const int g = h / (n_heads / n_kv_heads);
  const int n_keys = start_pos + t + 1;
  const int64_t kv_row = static_cast<int64_t>(n_kv_heads) * head_dim;
  const float* qv = q + w * head_dim;
  const float* kb = k + static_cast<int64_t>(g) * head_dim;
  const float* vb = v + static_cast<int64_t>(g) * head_dim;
  float* s = smem + static_cast<int64_t>(warp_in_block) * (start_pos + T);

  for (int j = 0; j < n_keys; ++j) {
    const float* kj = kb + j * kv_row;
    float acc = 0.0f;
    for (int d = lane; d < head_dim; d += kWarp) acc = __fmaf_rn(qv[d], kj[d], acc);
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
      acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, offset));
    }
    if (lane == 0) s[j] = __fmul_rn(acc, scale);
  }
  __syncwarp();  // lane 0's stores are visible to the whole warp

  float m = -INFINITY;
  for (int j = lane; j < n_keys; j += kWarp) m = fmaxf(m, s[j]);
  for (int offset = kWarp / 2; offset > 0; offset /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));

  float sum = 0.0f;
  for (int j = lane; j < n_keys; j += kWarp) {
    const float e = exp_rn(__fsub_rn(s[j], m));
    s[j] = e;
    sum = __fadd_rn(sum, e);
  }
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
  }
  sum = __shfl_sync(0xffffffffu, sum, 0);
  __syncwarp();  // every lane's weights are visible to the whole warp

  for (int d = lane; d < head_dim; d += kWarp) {
    float acc = 0.0f;
    for (int j = 0; j < n_keys; ++j) acc = __fmaf_rn(s[j], vb[j * kv_row + d], acc);
    out[w * head_dim + d] = __fdiv_rn(acc, sum);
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

void add_inplace(float* x, const float* y, int64_t n) {
  require(n >= 0, "add_inplace: need n >= 0");
  require((x && y) || n == 0, "add_inplace: null pointer");
  if (n == 0) return;
  require(x != y, "add_inplace: y must not be x");
  const int64_t blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  require(blocks <= 2147483647, "add_inplace: n too large for one launch");
  add_inplace_kernel<<<static_cast<unsigned int>(blocks), kElementwiseThreads>>>(x, y, n);
  CUDA_CHECK(cudaGetLastError());
}

void matmul(const float* x, const float* W, int T, int in, int out, float* y) {
  llm::cpu::check_matmul(x, W, T, in, out, y);  // the CPU op's checks and messages
  require(T <= kMatmulMaxT, "matmul: T too large for one launch (at most 65535)");
  if (T == 0) return;
  const int outputs_per_block = kMatmulThreads / kWarp;
  const dim3 grid(static_cast<unsigned int>((out + outputs_per_block - 1) / outputs_per_block),
                  static_cast<unsigned int>(T));
  matmul_kernel<<<grid, kMatmulThreads>>>(x, W, in, out, y);
  CUDA_CHECK(cudaGetLastError());
}

void exp_rn(const float* x, int64_t n, float* y) {
  require(n >= 0, "exp_rn: need n >= 0");
  require((x && y) || n == 0, "exp_rn: null pointer");
  if (n == 0) return;
  const int64_t blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  require(blocks <= 2147483647, "exp_rn: n too large for one launch");
  exp_rn_kernel<<<static_cast<unsigned int>(blocks), kElementwiseThreads>>>(x, n, y);
  CUDA_CHECK(cudaGetLastError());
}

ExpSweep exp_rn_sweep(uint32_t first_bits, uint32_t last_bits) {
  require(first_bits <= last_bits, "exp_rn_sweep: need first_bits <= last_bits");
  const int64_t count = static_cast<int64_t>(last_bits) - first_bits + 1;
  const int threads = kSweepBlocks * kElementwiseThreads;
  DeviceBuffer d_err(threads * sizeof(double)), d_bits(threads * sizeof(uint32_t)),
      d_bad(threads * sizeof(unsigned long long));
  exp_sweep_kernel<<<kSweepBlocks, kElementwiseThreads>>>(first_bits, count, d_err.as<double>(),
                                                         d_bits.as<uint32_t>(), d_bad.as<unsigned long long>());
  CUDA_CHECK(cudaGetLastError());
  std::vector<double> err(threads);
  std::vector<uint32_t> bits(threads);
  std::vector<unsigned long long> bad(threads);
  CUDA_CHECK(cudaMemcpy(err.data(), d_err.get(), d_err.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bits.data(), d_bits.get(), d_bits.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bad.data(), d_bad.get(), d_bad.size(), cudaMemcpyDeviceToHost));
  ExpSweep s;
  s.count = count;
  s.max_ulp = -1.0;
  for (int t = 0; t < threads; ++t) {
    if (err[t] > s.max_ulp) {
      s.max_ulp = err[t];
      s.worst_bits = bits[t];
    }
    s.not_correctly_rounded += static_cast<int64_t>(bad[t]);
  }
  return s;
}

void attention(const float* q, const float* k, const float* v, int T, int start_pos, int n_heads, int n_kv_heads,
               int head_dim, float* out) {
  llm::cpu::check_attention(q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, out);  // the CPU's messages
  require(static_cast<int64_t>(start_pos) + T <= kAttnMaxCtx,
          "attention: start_pos + T must be at most 2048 on the GPU (scores are kept in shared memory)");
  if (T == 0) return;
  const int64_t warps = static_cast<int64_t>(T) * n_heads;
  const int64_t blocks = (warps + kAttnWarps - 1) / kAttnWarps;
  require(blocks <= 2147483647, "attention: too many rows for one launch");
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
  const std::size_t smem = static_cast<std::size_t>(kAttnWarps) * (start_pos + T) * sizeof(float);
  attention_kernel<<<static_cast<unsigned int>(blocks), kAttnWarps * kWarp, smem>>>(
      q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, scale, out);
  CUDA_CHECK(cudaGetLastError());
}

void rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin) {
  llm::cpu::check_rope(x, T, n_heads, head_dim, cos, sin);  // the CPU op's checks and messages
  if (T == 0) return;
  const int half = head_dim / 2;
  const int64_t n = static_cast<int64_t>(T) * n_heads * half;
  const int64_t blocks = (n + kRopeThreads - 1) / kRopeThreads;
  require(blocks <= 2147483647, "rope_apply: too many elements for one launch");
  rope_kernel<<<static_cast<unsigned int>(blocks), kRopeThreads>>>(x, n_heads, half, n, cos, sin);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace llm::cuda
