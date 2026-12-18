#include "runtime/sampler.h"

#include "runtime/philox.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace llm {

namespace {

void check(const float* logits, int n) {
  if (!logits || n <= 0) throw std::runtime_error("sampler: need n > 0 logits");
}

}  // namespace

int argmax(const float* logits, int n) {
  check(logits, n);
  int best = 0;
  for (int i = 0; i < n; ++i) {
    if (std::isnan(logits[i])) throw std::runtime_error("sampler: NaN logit at index " + std::to_string(i));
    if (logits[i] > logits[best]) best = i;  // strict: an equal later value never wins
  }
  return best;
}

float top2_gap(const float* logits, int n) {
  check(logits, n);
  if (n == 1) return std::numeric_limits<float>::infinity();
  float first = -std::numeric_limits<float>::infinity(), second = first;
  for (int i = 0; i < n; ++i) {
    const float x = logits[i];
    if (x > first) {
      second = first;
      first = x;
    } else if (x > second) {
      second = x;
    }
  }
  return first - second;
}

void apply_temperature(const float* logits, int n, float temperature, float* out) {
  check(logits, n);
  if (!out) throw std::invalid_argument("sampler: null output");
  if (!(temperature > 0.0f) || !std::isfinite(temperature)) {
    throw std::invalid_argument("sampler: temperature must be > 0 and finite, got " +
                                std::to_string(temperature));
  }
  // A true fp32 division, not a multiply by 1/T: that is what torch does on the CPU
  // for `scores / temperature`, and x * (1/T) rounds differently.
  for (int i = 0; i < n; ++i) out[i] = logits[i] / temperature;
}

void filter_logits(const float* logits, int n, const SamplingParams& params, FilteredLogits* out) {
  check(logits, n);
  if (!out) throw std::invalid_argument("sampler: null output");
  if (!(params.top_p >= 0.0 && params.top_p <= 1.0)) {  // also rejects NaN
    throw std::invalid_argument("sampler: top_p must be in [0, 1], got " + std::to_string(params.top_p));
  }
  std::vector<float> v(n);
  apply_temperature(logits, n, params.temperature, v.data());

  // Candidates: every token that could be sampled (-inf has probability 0).
  std::vector<int32_t> ids;
  ids.reserve(n);
  for (int i = 0; i < n; ++i) {
    if (std::isnan(v[i])) throw std::runtime_error("sampler: NaN logit at index " + std::to_string(i));
    if (v[i] == std::numeric_limits<float>::infinity()) {
      throw std::runtime_error("sampler: +inf scaled logit at index " + std::to_string(i));
    }
    if (v[i] != -std::numeric_limits<float>::infinity()) ids.push_back(i);
  }
  if (ids.empty()) throw std::runtime_error("sampler: every logit is -inf");

  // Top-k: keep every token >= the k-th largest value, so ties at the cutoff are all
  // kept (HF: remove scores < topk(scores, k).values[-1]). With fewer than k finite
  // tokens the k-th largest is -inf and every finite token stays.
  if (params.top_k > 0 && params.top_k < static_cast<int>(ids.size())) {
    std::vector<float> vals(ids.size());
    for (size_t j = 0; j < ids.size(); ++j) vals[j] = v[ids[j]];
    std::nth_element(vals.begin(), vals.begin() + (params.top_k - 1), vals.end(), std::greater<float>());
    const float kth = vals[params.top_k - 1];
    ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int32_t i) { return v[i] < kth; }), ids.end());
  }

  // Most likely first; equal values by token id, lower first (D18).
  std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });

  // Probabilities over the survivors, in double (D18). exp(v - max) <= 1, so no overflow.
  const size_t m = ids.size();
  const double vmax = v[ids[0]];
  std::vector<double> e(m);
  double total = 0.0;
  for (size_t j = m; j-- > 0;) {  // smallest first: a slightly more accurate sum
    e[j] = std::exp(static_cast<double>(v[ids[j]]) - vmax);
    total += e[j];
  }

  // Top-p, HF's rule: walking from the least likely token, remove it while the
  // cumulative probability (itself included) is <= float32(1 - top_p). Torch compares
  // an fp32 tensor with a Python float by rounding the float to fp32 first, so the
  // threshold is rounded the same way. The most likely token is always kept.
  size_t keep = m;
  if (params.top_p < 1.0) {
    const double threshold = static_cast<float>(1.0 - params.top_p);
    double cum = 0.0;
    for (size_t j = m - 1; j >= 1; --j) {
      cum += e[j] / total;
      if (cum > threshold) break;
      keep = j;
    }
  }

  double kept_total = 0.0;
  for (size_t j = keep; j-- > 0;) kept_total += e[j];
  out->ids.assign(ids.begin(), ids.begin() + keep);
  out->probs.resize(keep);
  for (size_t j = 0; j < keep; ++j) out->probs[j] = e[j] / kept_total;
}

int32_t sample_filtered(const FilteredLogits& f, double u) {
  if (f.ids.empty() || f.ids.size() != f.probs.size()) throw std::invalid_argument("sampler: empty distribution");
  if (!(u >= 0.0 && u < 1.0)) throw std::invalid_argument("sampler: u must be in [0, 1)");
  double cum = 0.0;
  size_t last_nonzero = 0;
  for (size_t j = 0; j < f.ids.size(); ++j) {
    if (f.probs[j] <= 0.0) continue;
    cum += f.probs[j];
    last_nonzero = j;
    if (u < cum) return f.ids[j];
  }
  return f.ids[last_nonzero];  // u >= the rounded total (just below 1)
}

Draw sample_token(const float* logits, int n, const SamplingParams& params, uint64_t seed,
                  uint64_t stream, uint64_t step) {
  if (params.temperature == 0.0f) return {static_cast<int32_t>(argmax(logits, n)), 1.0, 1};
  FilteredLogits f;
  filter_logits(logits, n, params, &f);
  const int32_t tok = sample_filtered(f, philox_uniform(seed, stream, step));
  const size_t j = static_cast<size_t>(std::find(f.ids.begin(), f.ids.end(), tok) - f.ids.begin());
  return {tok, f.probs[j], static_cast<int>(f.ids.size())};
}

}  // namespace llm
