// Autoregressive generation on the CPU model (DESIGN.md D15, D17).
//
// Prefill the prompt in one forward call, then repeatedly: pick the next token from
// the last logits, report it, and feed it back as a one-token forward call. The
// last token generated is never fed back (its logits would not be used).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "model/cpu_model.h"

namespace llm {

struct GenerateOptions {
  int max_new_tokens = 32;
  std::vector<int32_t> stop_ids;  // e.g. EOS; a stop token is included in the output
};

struct GenerateResult {
  std::vector<int32_t> tokens;    // generated tokens only (not the prompt)
  std::vector<float> top2_gaps;   // per step: largest minus second-largest logit
  bool stopped = false;           // true if a stop token ended generation
};

// Greedy decoding. Starts a new sequence (resets the model's cache). Requires
// n_prompt >= 1 and n_prompt + max_new_tokens - 1 <= model.max_seq().
// on_token, if set, is called with each token as soon as it is chosen.
GenerateResult generate_greedy(CpuModel& model, const int32_t* prompt, int n_prompt,
                               const GenerateOptions& options,
                               const std::function<void(int32_t)>& on_token = nullptr);

}  // namespace llm
