// What generation needs from a model (DESIGN.md D26 16d): CpuModel and GpuModel both
// implement it, so generate_greedy and generate_sample have one loop for both.
#pragma once

#include <cstdint>
#include <functional>

#include "model/config.h"

namespace llm {

// Called with each intermediate value, named as in tests/python/hf_reference.py
// ("embed", "layer03.q_rope", "logits", ...). data is [rows, cols] row-major, in host
// memory, and only valid during the call. Tracing never changes the computation.
using TraceFn = std::function<void(const char* name, const float* data, int rows, int cols)>;

class LanguageModel {
 public:
  virtual ~LanguageModel() = default;

  virtual const ModelConfig& config() const = 0;
  virtual int max_seq() const = 0;
  virtual void reset() = 0;  // start a new sequence: empty the KV cache

  // Runs tokens[0..T) at positions start_pos .. start_pos+T-1 and appends their K/V to
  // the cache. Requires start_pos == the cache's length and start_pos + T <= max_seq();
  // T >= 1. tokens and logits are host arrays. logits: [T, vocab] if all_positions,
  // else [1, vocab] for the last token only; may be null (only the cache is filled).
  virtual void forward(const int32_t* tokens, int T, int start_pos, float* logits, bool all_positions,
                       const TraceFn& trace = nullptr) = 0;
};

}  // namespace llm
