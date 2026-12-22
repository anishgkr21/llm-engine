// Autoregressive generation (DESIGN.md D15, D17, D18) on any LanguageModel: the CPU
// model or the GPU model (D26 16d). The logits come back to the host either way, and the
// host sampler picks each token.
//
// Prefill the prompt in one forward call, then repeatedly: pick the next token from
// the last logits, report it, and feed it back as a one-token forward call. The
// last token generated is never fed back (its logits would not be used).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "model/language_model.h"
#include "runtime/sampler.h"

namespace llm {

struct GenerateOptions {
  int max_new_tokens = 32;
  std::vector<int32_t> stop_ids;  // e.g. EOS; a stop token is included in the output
};

// Sampled generation (D18). Generated token i uses Philox draw (seed, stream, step = i),
// so the same (seed, stream) reproduces the same output, whatever ran before.
struct SampleOptions {
  SamplingParams params;  // temperature 0: greedy
  uint64_t seed = 0;
  uint64_t stream = 0;    // e.g. a request id; separates requests that share a seed
};

struct GenerateResult {
  std::vector<int32_t> tokens;    // generated tokens only (not the prompt)
  std::vector<float> top2_gaps;   // per step: largest minus second-largest logit
  std::vector<double> probs;      // generate_sample only: chosen token's filtered probability
  std::vector<int> n_kept;        // generate_sample only: tokens that survived filtering
  bool stopped = false;           // true if a stop token ended generation
};

// Greedy decoding. Starts a new sequence (resets the model's cache). Requires
// n_prompt >= 1 and n_prompt + max_new_tokens - 1 <= model.max_seq().
// on_token, if set, is called with each token as soon as it is chosen.
GenerateResult generate_greedy(LanguageModel& model, const int32_t* prompt, int n_prompt,
                               const GenerateOptions& options,
                               const std::function<void(int32_t)>& on_token = nullptr);

// Sampled decoding with llm::sample_token. Same contract as generate_greedy; with
// temperature 0 it returns exactly what generate_greedy does.
GenerateResult generate_sample(LanguageModel& model, const int32_t* prompt, int n_prompt,
                               const GenerateOptions& options, const SampleOptions& sampling,
                               const std::function<void(int32_t)>& on_token = nullptr);

}  // namespace llm
