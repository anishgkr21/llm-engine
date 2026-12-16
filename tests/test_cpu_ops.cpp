// Hand-checkable unit tests for the CPU ops. Comparisons against Hugging Face
// on random and real data live in tests/python/test_cpu_ops.py.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "kernels/cpu_ops.h"
#include "test_framework.h"

namespace {

bool near(float a, float b, float tol = 1e-6f) { return std::fabs(a - b) <= tol; }

template <typename F>
bool throws_invalid_argument(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

TEST(rmsnorm_hand_computed) {
  // x = [3, 4]: mean of squares = 12.5, rms = 3.5355339. w = [1, 2], eps = 0.
  const float x[2] = {3.0f, 4.0f}, w[2] = {1.0f, 2.0f};
  float y[2];
  llm::cpu::rmsnorm(x, w, 1, 2, 0.0f, y);
  CHECK(near(y[0], 0.84852814f));
  CHECK(near(y[1], 2.26274170f));
}

TEST(rmsnorm_rows_are_independent_and_scale_free) {
  // Row 1 is row 0 times 1000; with eps = 0 RMSNorm removes the scale.
  const float x[4] = {1.0f, -2.0f, 1000.0f, -2000.0f}, w[2] = {1.0f, 1.0f};
  float y[4];
  llm::cpu::rmsnorm(x, w, 2, 2, 0.0f, y);
  CHECK(near(y[0], y[2]) && near(y[1], y[3]));
}

TEST(rmsnorm_in_place) {
  std::vector<float> x = {0.5f, -1.5f, 2.0f, 0.25f}, w = {0.5f, 1.0f, 1.5f, 2.0f};
  std::vector<float> expected(4);
  llm::cpu::rmsnorm(x.data(), w.data(), 1, 4, 1e-5f, expected.data());
  llm::cpu::rmsnorm(x.data(), w.data(), 1, 4, 1e-5f, x.data());
  CHECK(std::memcmp(x.data(), expected.data(), sizeof(float) * 4) == 0);
}

TEST(rmsnorm_zero_row_is_zero_thanks_to_eps) {
  const float x[3] = {0.0f, 0.0f, 0.0f}, w[3] = {1.0f, 1.0f, 1.0f};
  float y[3] = {7.0f, 7.0f, 7.0f};
  llm::cpu::rmsnorm(x, w, 1, 3, 1e-5f, y);
  CHECK(y[0] == 0.0f && y[1] == 0.0f && y[2] == 0.0f);
}

TEST(embed_copies_rows_exactly) {
  const float table[6] = {0.1f, 0.2f, 1.1f, 1.2f, 2.1f, 2.2f};  // vocab 3, dim 2
  const int32_t tokens[4] = {2, 0, 2, 1};
  float out[8];
  llm::cpu::embed(table, 3, 2, tokens, 4, out);
  const float expected[8] = {2.1f, 2.2f, 0.1f, 0.2f, 2.1f, 2.2f, 1.1f, 1.2f};
  CHECK(std::memcmp(out, expected, sizeof expected) == 0);
}

TEST(embed_rejects_out_of_range_tokens) {
  const float table[4] = {0, 0, 0, 0};
  float out[2];
  const int32_t too_big[1] = {2}, negative[1] = {-1};
  CHECK(throws_invalid_argument([&] { llm::cpu::embed(table, 2, 2, too_big, 1, out); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::embed(table, 2, 2, negative, 1, out); }));
}

TEST(matmul_hand_computed) {
  // x = [[1, 2, 3], [4, 5, 6]] (T=2, in=3); W = [[1, 0, -1], [2, 1, 0]] (out=2, [out, in]).
  // y = x @ W^T = [[1-3, 2+2], [4-6, 8+5]] = [[-2, 4], [-2, 13]].
  const float x[6] = {1, 2, 3, 4, 5, 6}, W[6] = {1, 0, -1, 2, 1, 0};
  float y[4];
  llm::cpu::matmul(x, W, 2, 3, 2, y);
  CHECK(y[0] == -2.0f && y[1] == 4.0f && y[2] == -2.0f && y[3] == 13.0f);
}

TEST(matmul_identity_returns_input) {
  const int n = 5;
  std::vector<float> I(n * n, 0.0f), x(2 * n), y(2 * n);
  for (int i = 0; i < n; ++i) I[i * n + i] = 1.0f;
  for (int i = 0; i < 2 * n; ++i) x[i] = 0.1f * static_cast<float>(i) - 0.3f;
  llm::cpu::matmul(x.data(), I.data(), 2, n, n, y.data());
  CHECK(std::memcmp(x.data(), y.data(), sizeof(float) * 2 * n) == 0);
}

TEST(matmul_rejects_overlapping_output) {
  float buf[8] = {};
  const float W[4] = {1, 0, 0, 1};
  CHECK(throws_invalid_argument([&] { llm::cpu::matmul(buf, W, 2, 2, 2, buf + 2); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::matmul(buf, W, 1, 0, 2, buf + 4); }));
}

TEST(silu_mul_known_values) {
  // silu(0) = 0, silu(1) = 1/(1+e^-1) = 0.7310586, silu(-1) = -0.2689414.
  // Very negative inputs go to -0 (no NaN from exp overflow); large positive -> identity.
  const float gate[5] = {0.0f, 1.0f, -1.0f, -1000.0f, 50.0f};
  const float up[5] = {3.0f, 2.0f, 2.0f, 5.0f, 0.5f};
  float out[5];
  llm::cpu::silu_mul(gate, up, 5, out);
  CHECK(out[0] == 0.0f);
  CHECK(near(out[1], 1.4621172f));
  CHECK(near(out[2], -0.5378828f));
  CHECK(out[3] == 0.0f && !std::isnan(out[3]));
  CHECK(out[4] == 25.0f);
}

TEST(ops_reject_bad_shapes) {
  float buf[4] = {};
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, buf, 1, 0, 1e-5f, buf); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, buf, -1, 2, 1e-5f, buf); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, nullptr, 1, 2, 1e-5f, buf); }));
}
