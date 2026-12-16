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
