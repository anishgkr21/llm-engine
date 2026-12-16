#include "kernels/cpu_ops.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace llm::cpu {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument(msg);
}

}  // namespace

void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out) {
  require(vocab > 0 && dim > 0 && T >= 0, "embed: need vocab > 0, dim > 0, T >= 0");
  require(table && out && (tokens || T == 0), "embed: null pointer");
  const size_t row = static_cast<size_t>(dim);
  for (int t = 0; t < T; ++t) {
    const int32_t id = tokens[t];
    require(id >= 0 && id < vocab, "embed: token id " + std::to_string(id) + " at position " +
                                       std::to_string(t) + " out of range [0, " +
                                       std::to_string(vocab) + ")");
    // A plain copy: the output is bit-identical to the table row.
    std::memcpy(out + t * row, table + static_cast<size_t>(id) * row, row * sizeof(float));
  }
}

void rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out) {
  require(dim > 0 && T >= 0, "rmsnorm: need dim > 0, T >= 0");
  require(eps >= 0.0f, "rmsnorm: eps must be >= 0");
  require(x && w && out, "rmsnorm: null pointer");
  const size_t row = static_cast<size_t>(dim);
  for (int t = 0; t < T; ++t) {
    const float* xr = x + t * row;
    float* yr = out + t * row;
    // Mean of squares in double (DESIGN.md D11). Every x*x is exact in double.
    double sum_sq = 0.0;
    for (size_t i = 0; i < row; ++i) sum_sq += static_cast<double>(xr[i]) * xr[i];
    const double inv_rms = 1.0 / std::sqrt(sum_sq / dim + static_cast<double>(eps));
    // Read xr[i] before writing yr[i], so out == x works.
    // w*x is exact in double; one rounding for *inv_rms, one to fp32.
    for (size_t i = 0; i < row; ++i) {
      yr[i] = static_cast<float>(static_cast<double>(w[i]) * static_cast<double>(xr[i]) * inv_rms);
    }
  }
}

void matmul(const float* x, const float* W, int T, int in, int out, float* y) {
  require(T >= 0 && in > 0 && out > 0, "matmul: need T >= 0, in > 0, out > 0");
  require((x && y) || T == 0, "matmul: null pointer");
  require(W != nullptr, "matmul: null weight pointer");
  const size_t n_in = static_cast<size_t>(in), n_out = static_cast<size_t>(out);
  if (T > 0) {
    const float* x_end = x + static_cast<size_t>(T) * n_in;
    const float* y_end = y + static_cast<size_t>(T) * n_out;
    require(y_end <= x || x_end <= y, "matmul: y must not overlap x");
  }

  // Outer loop over weight rows: each row of W (in floats) is read from memory once
  // and reused for all T tokens. schedule(static) splits rows into fixed blocks.
#pragma omp parallel for schedule(static)
  for (int r = 0; r < out; ++r) {
    const float* wr = W + static_cast<size_t>(r) * n_in;
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * n_in;
      // Each product of two floats is exact in double; the sum rounds in double
      // (about 2^-53 relative per add), then once to fp32 at the end.
      double acc = 0.0;
      for (size_t k = 0; k < n_in; ++k) acc += static_cast<double>(xt[k]) * static_cast<double>(wr[k]);
      y[static_cast<size_t>(t) * n_out + r] = static_cast<float>(acc);
    }
  }
}

void silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  require(n >= 0, "silu_mul: need n >= 0");
  require((gate && up && out) || n == 0, "silu_mul: null pointer");
  for (int64_t i = 0; i < n; ++i) {
    const double g = gate[i];
    // exp(-g) overflows to +inf for g < about -709; g / inf = -0, the correct limit.
    out[i] = static_cast<float>(g / (1.0 + std::exp(-g)) * static_cast<double>(up[i]));
  }
}

// ---------------------------------------------------------------- RoPE
//
// Every float expression below mirrors one torch operation on fp32 tensors, in the
// same order, with Python scalars rounded to fp32 the way torch does. This build
// uses ISO C++ (-std=c++17, no GNU extensions), so GCC does not fuse a*b+c into an
// FMA, and SSE floats round to fp32 after every operation, just like torch.

void rope_inv_freq(int head_dim, float theta, int scaling_type, float factor, float low_freq_factor,
                   float high_freq_factor, int orig_max_pos, float* inv_freq) {
  require(head_dim > 0 && head_dim % 2 == 0, "rope_inv_freq: head_dim must be positive and even");
  require(theta > 0.0f, "rope_inv_freq: theta must be positive");
  require(scaling_type == kRopeNone || scaling_type == kRopeLlama3,
          "rope_inv_freq: unknown scaling_type " + std::to_string(scaling_type));
  require(inv_freq != nullptr, "rope_inv_freq: null pointer");
  const int half = head_dim / 2;

  // inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
  for (int i = 0; i < half; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim);
    inv_freq[i] = 1.0f / std::pow(theta, exponent);  // float overload: powf
  }
  if (scaling_type == kRopeNone) return;

  require(factor > 0.0f && low_freq_factor > 0.0f && high_freq_factor > low_freq_factor &&
              orig_max_pos > 0,
          "rope_inv_freq: invalid llama3 scaling parameters");
  // transformers.modeling_rope_utils._compute_llama3_parameters. Python-level scalars
  // are computed in double, then torch rounds them to fp32 when they meet a tensor.
  const double old_ctx = orig_max_pos;
  const float low_freq_wavelen = static_cast<float>(old_ctx / low_freq_factor);
  const float high_freq_wavelen = static_cast<float>(old_ctx / high_freq_factor);
  const float two_pi = static_cast<float>(2.0 * 3.141592653589793);  // 2 * math.pi
  const float old_ctx_f = static_cast<float>(old_ctx);
  const float denom = static_cast<float>(static_cast<double>(high_freq_factor) - low_freq_factor);

  for (int i = 0; i < half; ++i) {
    const float inv = inv_freq[i];
    // wavelen = 2 * math.pi / inv_freq. torch implements scalar / tensor as
    // tensor.reciprocal() * scalar: two roundings, not one division.
    const float wavelen = (1.0f / inv) * two_pi;
    // inv_freq_llama = where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    const float llama = wavelen > low_freq_wavelen ? inv / factor : inv;
    // smooth = (old_ctx / wavelen - low) / (high - low); tensor / scalar IS a division.
    const float smooth = ((1.0f / wavelen) * old_ctx_f - low_freq_factor) / denom;
    // smoothed = (1 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
    const float smoothed = (1.0f - smooth) * llama / factor + smooth * llama;
    const bool medium = !(wavelen < high_freq_wavelen) && !(wavelen > low_freq_wavelen);
    inv_freq[i] = medium ? smoothed : llama;
  }
}

void rope_cos_sin(const float* inv_freq, int head_dim, int start_pos, int T, float* cos_out,
                  float* sin_out) {
  require(head_dim > 0 && head_dim % 2 == 0, "rope_cos_sin: head_dim must be positive and even");
  require(start_pos >= 0 && T >= 0, "rope_cos_sin: need start_pos >= 0, T >= 0");
  require(inv_freq && ((cos_out && sin_out) || T == 0), "rope_cos_sin: null pointer");
  const int half = head_dim / 2;
  for (int t = 0; t < T; ++t) {
    const float pos = static_cast<float>(start_pos + t);  // exact below 2^24
    float* c = cos_out + static_cast<size_t>(t) * head_dim;
    float* s = sin_out + static_cast<size_t>(t) * head_dim;
    for (int i = 0; i < half; ++i) {
      // freqs = position_ids.float() * inv_freq: one fp32 multiply, as in HF.
      const float angle = pos * inv_freq[i];
      // cos/sin of that exact fp32 angle, computed in double and rounded once.
      c[i] = c[i + half] = static_cast<float>(std::cos(static_cast<double>(angle)));
      s[i] = s[i + half] = static_cast<float>(std::sin(static_cast<double>(angle)));
    }
  }
}

void rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin) {
  require(head_dim > 0 && head_dim % 2 == 0, "rope_apply: head_dim must be positive and even");
  require(T >= 0 && n_heads > 0, "rope_apply: need T >= 0, n_heads > 0");
  require((x && cos && sin) || T == 0, "rope_apply: null pointer");
  const int half = head_dim / 2;
  for (int t = 0; t < T; ++t) {
    const float* c = cos + static_cast<size_t>(t) * head_dim;
    const float* s = sin + static_cast<size_t>(t) * head_dim;
    for (int h = 0; h < n_heads; ++h) {
      float* v = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
      for (int i = 0; i < half; ++i) {
        const float a = v[i], b = v[i + half];
        // HF: q * cos + rotate_half(q) * sin, rotate_half(q) = cat(-q[half:], q[:half]).
        // Each product rounds to fp32, then the sum rounds: same as torch.
        v[i] = a * c[i] + (-b) * s[i];
        v[i + half] = b * c[i + half] + a * s[i + half];
      }
    }
  }
}

void set_num_threads(int n) {
  require(n > 0, "set_num_threads: need n > 0");
#ifdef _OPENMP
  omp_set_num_threads(n);
#endif
}

int max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

}  // namespace llm::cpu
