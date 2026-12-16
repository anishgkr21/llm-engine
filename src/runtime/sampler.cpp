#include "runtime/sampler.h"

#include <cmath>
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

}  // namespace llm
