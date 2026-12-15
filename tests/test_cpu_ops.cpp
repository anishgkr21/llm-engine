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

TEST(ops_reject_bad_shapes) {
  float buf[4] = {};
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, buf, 1, 0, 1e-5f, buf); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, buf, -1, 2, 1e-5f, buf); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, nullptr, 1, 2, 1e-5f, buf); }));
}
