#include "kernels/cpu_ops.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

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

}  // namespace llm::cpu
