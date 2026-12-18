// Hand-checkable unit tests for the CPU ops. Comparisons against Hugging Face
// on random and real data live in tests/python/test_cpu_ops.py.
#include <cmath>
#include <cstddef>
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

TEST(rope_inv_freq_unscaled_hand_computed) {
  // head_dim 4, theta 10000: inv_freq = [10000^0, 10000^-0.5] = [1, 0.01].
  float inv[2];
  llm::cpu::rope_inv_freq(4, 10000.0f, llm::cpu::kRopeNone, 0, 0, 0, 0, inv);
  CHECK(inv[0] == 1.0f);
  CHECK(near(inv[1], 0.01f, 1e-9f));
}

TEST(rope_inv_freq_llama3_bands) {
  // Llama 3.2 1B: head_dim 64, theta 500000, factor 32, low 1, high 4, original 8192.
  float base[32], scaled[32];
  llm::cpu::rope_inv_freq(64, 500000.0f, llm::cpu::kRopeNone, 0, 0, 0, 0, base);
  llm::cpu::rope_inv_freq(64, 500000.0f, llm::cpu::kRopeLlama3, 32.0f, 1.0f, 4.0f, 8192, scaled);
  for (int i = 0; i <= 14; ++i) CHECK(scaled[i] == base[i]);          // high frequencies: unchanged
  for (int i = 15; i <= 17; ++i) CHECK(scaled[i] < base[i] && scaled[i] > base[i] / 32.0f);  // smoothed
  for (int i = 18; i < 32; ++i) CHECK(scaled[i] == base[i] / 32.0f);  // low frequencies: / factor
}

TEST(rope_position_zero_is_identity) {
  const float inv[2] = {1.0f, 0.01f};
  float c[4], s[4];
  llm::cpu::rope_cos_sin(inv, 4, 0, 1, c, s);
  float x[4] = {0.5f, -1.0f, 2.0f, 3.0f};
  const float before[4] = {0.5f, -1.0f, 2.0f, 3.0f};
  llm::cpu::rope_apply(x, 1, 1, 4, c, s);
  CHECK(std::memcmp(x, before, sizeof x) == 0);
}

TEST(rope_rotates_pairs_i_and_i_plus_half) {
  // head_dim 4: pairs are (0, 2) and (1, 3). With inv_freq[0] = 1 at position 1, pair
  // (0, 2) = (1, 0) rotates by 1 rad to (cos 1, sin 1). Pair (1, 3) has inv_freq 0: unchanged.
  const float inv[2] = {1.0f, 0.0f};
  float c[4], s[4];
  llm::cpu::rope_cos_sin(inv, 4, 1, 1, c, s);
  float x[4] = {1.0f, 0.25f, 0.0f, -0.5f};
  llm::cpu::rope_apply(x, 1, 1, 4, c, s);
  CHECK(near(x[0], 0.5403023f) && near(x[2], 0.8414710f));
  CHECK(x[1] == 0.25f && x[3] == -0.5f);
}

TEST(rope_preserves_pair_lengths) {
  float inv[32];
  llm::cpu::rope_inv_freq(64, 500000.0f, llm::cpu::kRopeLlama3, 32.0f, 1.0f, 4.0f, 8192, inv);
  std::vector<float> c(64 * 3), s(64 * 3), x(64 * 3);
  llm::cpu::rope_cos_sin(inv, 64, 2045, 3, c.data(), s.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37f * static_cast<float>(i)) * 3.0f;
  const std::vector<float> before = x;
  llm::cpu::rope_apply(x.data(), 3, 1, 64, c.data(), s.data());
  for (int t = 0; t < 3; ++t)
    for (int i = 0; i < 32; ++i) {
      const size_t a = t * 64 + i, b = a + 32;
      const float r0 = before[a] * before[a] + before[b] * before[b];
      const float r1 = x[a] * x[a] + x[b] * x[b];
      CHECK(std::fabs(r1 - r0) <= 1e-5f * (1.0f + r0));
    }
}

TEST(rope_rejects_bad_arguments) {
  float inv[4], buf[8];
  CHECK(throws_invalid_argument([&] { llm::cpu::rope_inv_freq(5, 1e4f, 0, 0, 0, 0, 0, inv); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rope_inv_freq(8, 1e4f, 7, 0, 0, 0, 0, inv); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rope_inv_freq(8, 1e4f, 1, 32, 4, 1, 8192, inv); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rope_cos_sin(inv, 8, -1, 1, buf, buf); }));
}

TEST(attention_single_key_returns_its_value) {
  // One position: softmax over one score is 1, so the output is exactly v[0].
  const float q[2] = {0.3f, -2.0f}, k[2] = {5.0f, 1.0f}, v[2] = {0.25f, -4.0f};
  float out[2];
  llm::cpu::attention(q, k, v, 1, 0, 1, 1, 2, out);
  CHECK(out[0] == 0.25f && out[1] == -4.0f);
}

TEST(attention_equal_scores_average_values) {
  // q orthogonal to both keys: equal scores, weights 1/2 each.
  const float q[2] = {0.0f, 0.0f};
  const float k[4] = {1.0f, 2.0f, -3.0f, 0.5f}, v[4] = {1.0f, 10.0f, 3.0f, 20.0f};
  float out[2];
  llm::cpu::attention(q, k, v, 1, 1, 1, 1, 2, out);  // query at position 1 sees keys 0 and 1
  CHECK(near(out[0], 2.0f) && near(out[1], 15.0f));
}

TEST(attention_is_causal) {
  // T=2 from position 0: token 0 sees only key 0, token 1 sees keys 0 and 1.
  const float q[4] = {1.0f, 0.0f, 1.0f, 0.0f};
  const float k[4] = {1.0f, 0.0f, 1.0f, 0.0f};  // equal scores for token 1
  const float v[4] = {2.0f, 0.0f, 4.0f, 8.0f};
  float out[4];
  llm::cpu::attention(q, k, v, 2, 0, 1, 1, 2, out);
  CHECK(out[0] == 2.0f && out[1] == 0.0f);         // token 0: only v[0]
  CHECK(near(out[2], 3.0f) && near(out[3], 4.0f));  // token 1: average of v[0], v[1]
}

TEST(attention_gqa_head_mapping) {
  // 4 query heads, 2 KV heads (group of 2), head_dim 1, one position: out[h] = v[h / 2].
  const float q[4] = {1, 1, 1, 1}, k[2] = {1, 1}, v[2] = {10.0f, 20.0f};
  float out[4];
  llm::cpu::attention(q, k, v, 1, 0, 4, 2, 1, out);
  CHECK(out[0] == 10.0f && out[1] == 10.0f && out[2] == 20.0f && out[3] == 20.0f);
}

TEST(attention_rejects_bad_head_ratio) {
  float buf[16] = {};
  CHECK(throws_invalid_argument([&] { llm::cpu::attention(buf, buf, buf, 1, 0, 4, 3, 1, buf); }));
}

TEST(ops_reject_bad_shapes) {
  float buf[4] = {};
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, buf, 1, 0, 1e-5f, buf); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, buf, -1, 2, 1e-5f, buf); }));
  CHECK(throws_invalid_argument([&] { llm::cpu::rmsnorm(buf, nullptr, 1, 2, 1e-5f, buf); }));
}
