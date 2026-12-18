// Unit tests for temperature, top-k and top-p filtering (DESIGN.md D18). The comparison
// with Hugging Face's warpers is tests/python/test_filter.py.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

#include "runtime/philox.h"
#include "runtime/sampler.h"
#include "test_framework.h"

namespace {

template <typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// Logits whose softmax is exactly proportional to p (up to fp32 rounding of the logs).
std::vector<float> logits_for(const std::vector<double>& p) {
  std::vector<float> l;
  for (double x : p) l.push_back(static_cast<float>(std::log(x)));
  return l;
}

llm::FilteredLogits filter(const std::vector<float>& l, float t, int k, double p) {
  llm::SamplingParams s;
  s.temperature = t;
  s.top_k = k;
  s.top_p = p;
  llm::FilteredLogits f;
  llm::filter_logits(l.data(), static_cast<int>(l.size()), s, &f);
  return f;
}

using Ids = std::vector<int32_t>;
const float kInf = std::numeric_limits<float>::infinity();

}  // namespace

TEST(temperature_is_fp32_division) {
  const float x[] = {1.0f, -3.0f, 0.1f, 25.5f, -kInf};
  float out[5];
  llm::apply_temperature(x, 5, 0.6f, out);
  for (int i = 0; i < 5; ++i) CHECK(out[i] == x[i] / 0.6f);
  llm::apply_temperature(x, 5, 1.0f, out);
  for (int i = 0; i < 5; ++i) CHECK(out[i] == x[i]);
  for (float bad : {0.0f, -1.0f, kInf, std::numeric_limits<float>::quiet_NaN()}) {
    CHECK(throws([&] { llm::apply_temperature(x, 5, bad, out); }));
  }
}

TEST(filter_off_keeps_every_finite_token_in_order) {
  const std::vector<float> l = {1.0f, 5.0f, 3.0f, 5.0f, -kInf, 2.0f};
  const llm::FilteredLogits f = filter(l, 1.0f, 0, 1.0);
  CHECK(f.ids == (Ids{1, 3, 2, 5, 0}));  // equal values: lower id first; -inf dropped
  double sum = 0;
  for (double p : f.probs) sum += p;
  CHECK(std::fabs(sum - 1.0) < 1e-15);
  CHECK(f.probs[0] == f.probs[1]);
}

TEST(top_k_keeps_ties_at_the_cutoff) {
  const std::vector<float> l = {1.0f, 5.0f, 3.0f, 5.0f, 2.0f};
  CHECK(filter(l, 1.0f, 1, 1.0).ids == (Ids{1, 3}));  // k-th largest is 5: both 5s stay
  CHECK(filter(l, 1.0f, 2, 1.0).ids == (Ids{1, 3}));
  CHECK(filter(l, 1.0f, 3, 1.0).ids == (Ids{1, 3, 2}));
  CHECK(filter(l, 1.0f, 5, 1.0).ids.size() == 5);
  CHECK(filter(l, 1.0f, 99, 1.0).ids.size() == 5);
  // Fewer finite tokens than k: every finite one stays.
  const std::vector<float> m = {-kInf, 2.0f, -kInf};
  CHECK(filter(m, 1.0f, 2, 1.0).ids == (Ids{1}));
}

TEST(top_p_follows_hf_rule) {
  // p = 0.5, 0.3, 0.15, 0.05. Cumulative from the least likely: 0.05, 0.2, 0.5, 1.
  const std::vector<float> l = logits_for({0.5, 0.3, 0.15, 0.05});
  CHECK(filter(l, 1.0f, 0, 0.9).ids == (Ids{0, 1, 2}));   // remove cum <= 0.1
  CHECK(filter(l, 1.0f, 0, 0.75).ids == (Ids{0, 1}));     // remove cum <= 0.25
  CHECK(filter(l, 1.0f, 0, 0.4).ids == (Ids{0}));         // remove cum <= 0.6
  CHECK(filter(l, 1.0f, 0, 0.0).ids == (Ids{0}));         // the top token always stays
  CHECK(filter(l, 1.0f, 0, 1.0).ids.size() == 4);         // off
  const llm::FilteredLogits f = filter(l, 1.0f, 0, 0.75);
  CHECK(std::fabs(f.probs[0] - 0.5 / 0.8) < 1e-6 && std::fabs(f.probs[1] - 0.3 / 0.8) < 1e-6);
  CHECK(f.probs[0] + f.probs[1] == 1.0);
}

TEST(top_p_runs_on_the_top_k_survivors) {
  // p = 0.4, 0.3, 0.2, 0.1. Alone, top-p 0.5 keeps {0, 1}. After top-k 2 the survivors
  // have probabilities 4/7 and 3/7, and 3/7 <= 0.5 is removed.
  const std::vector<float> l = logits_for({0.4, 0.3, 0.2, 0.1});
  CHECK(filter(l, 1.0f, 0, 0.5).ids == (Ids{0, 1}));
  CHECK(filter(l, 1.0f, 2, 0.5).ids == (Ids{0}));
}

TEST(top_p_tie_at_the_cutoff_keeps_the_lower_id) {
  // p = 0.6, 0.2, 0.2 with top-p 0.75 (remove cum <= 0.25): exactly one of the two
  // tied tokens goes, and it is the higher id.
  CHECK(filter(logits_for({0.6, 0.2, 0.2}), 1.0f, 0, 0.75).ids == (Ids{0, 1}));
  CHECK(filter(logits_for({0.2, 0.6, 0.2}), 1.0f, 0, 0.75).ids == (Ids{1, 0}));
  CHECK(filter(logits_for({0.2, 0.2, 0.6}), 1.0f, 0, 0.75).ids == (Ids{2, 0}));
}

TEST(temperature_comes_before_top_p) {
  // Logits 2, 1, 0 and top-p 0.8 (remove cum <= 0.2). Probabilities at T = 1:
  // 0.665, 0.245, 0.090; at T = 0.25: 0.982, 0.018, 0.0003; at T = 4: 0.419, 0.326, 0.254.
  const std::vector<float> l = {2.0f, 1.0f, 0.0f};
  CHECK(filter(l, 1.0f, 0, 0.8).ids == (Ids{0, 1}));
  CHECK(filter(l, 0.25f, 0, 0.8).ids == (Ids{0}));
  CHECK(filter(l, 4.0f, 0, 0.8).ids == (Ids{0, 1, 2}));
}

TEST(filter_rejects_bad_input) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  CHECK(throws([&] { filter({1.0f, nan}, 1.0f, 0, 1.0); }));
  CHECK(throws([&] { filter({1.0f, kInf}, 1.0f, 0, 1.0); }));
  CHECK(throws([&] { filter({3e38f, 1.0f}, 0.5f, 0, 1.0); }));  // overflows to +inf
  CHECK(throws([&] { filter({-kInf, -kInf}, 1.0f, 0, 1.0); }));
  CHECK(throws([&] { filter({1.0f}, 0.0f, 0, 1.0); }));
  CHECK(throws([&] { filter({1.0f}, 1.0f, 0, 1.5); }));
  CHECK(throws([&] { filter({1.0f}, 1.0f, 0, -0.1); }));
  CHECK(throws([&] { filter({1.0f}, 1.0f, 0, static_cast<double>(nan)); }));
  CHECK(throws([&] { filter({}, 1.0f, 0, 1.0); }));
  CHECK(filter({7.0f}, 1.0f, 0, 0.5).ids == (Ids{0}));
}

TEST(sample_filtered_is_inverse_cdf_in_kept_order) {
  llm::FilteredLogits f;
  f.ids = {7, 3, 9};
  f.probs = {0.5, 0.3, 0.2};
  CHECK(llm::sample_filtered(f, 0.0) == 7);
  CHECK(llm::sample_filtered(f, 0.4999) == 7);
  CHECK(llm::sample_filtered(f, 0.5) == 3);
  CHECK(llm::sample_filtered(f, 0.7999) == 3);
  CHECK(llm::sample_filtered(f, 0.8) == 9);
  CHECK(llm::sample_filtered(f, 1.0 - 0x1p-53) == 9);
  CHECK(throws([&] { llm::sample_filtered(f, 1.0); }));
  CHECK(throws([&] { llm::sample_filtered(f, -0.1); }));
  CHECK(throws([&] { llm::sample_filtered(llm::FilteredLogits{}, 0.5); }));
}

TEST(sample_filtered_never_returns_a_zero_probability_token) {
  // The rounded total is below u: the last token with nonzero probability is chosen,
  // not the zero-probability one after it.
  llm::FilteredLogits f;
  f.ids = {4, 6, 8};
  f.probs = {0.6, 0.4 - 1e-12, 0.0};
  CHECK(llm::sample_filtered(f, 1.0 - 0x1p-53) == 6);
  CHECK(llm::sample_filtered(f, 0.0) == 4);
}

TEST(sample_token_is_filter_plus_philox_draw) {
  const std::vector<float> l = {1.0f, 2.5f, 0.5f, 2.0f, -1.0f, 1.5f};
  llm::SamplingParams p;
  p.temperature = 0.8f;
  p.top_k = 4;
  p.top_p = 0.95;
  llm::FilteredLogits f;
  llm::filter_logits(l.data(), 6, p, &f);
  int differs_from_first = 0;
  for (uint64_t step = 0; step < 200; ++step) {
    const llm::Draw d = llm::sample_token(l.data(), 6, p, 42, 3, step);
    CHECK(d.token == llm::sample_filtered(f, llm::philox_uniform(42, 3, step)));
    CHECK(d.n_kept == static_cast<int>(f.ids.size()));
    for (size_t j = 0; j < f.ids.size(); ++j)
      if (f.ids[j] == d.token) CHECK(d.prob == f.probs[j]);
    const llm::Draw again = llm::sample_token(l.data(), 6, p, 42, 3, step);  // no hidden state
    CHECK(again.token == d.token);
    differs_from_first += d.token != llm::sample_token(l.data(), 6, p, 42, 3, 0).token;
  }
  CHECK(differs_from_first > 0);
  // Temperature 0 is greedy, whatever the other settings.
  p.temperature = 0.0f;
  const llm::Draw g = llm::sample_token(l.data(), 6, p, 42, 3, 0);
  CHECK(g.token == 1 && g.prob == 1.0 && g.n_kept == 1);
  p.temperature = -1.0f;
  CHECK(throws([&] { llm::sample_token(l.data(), 6, p, 0, 0, 0); }));
}
