#include "runtime/generate.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace llm {

namespace {

// The shared loop. pick(logits, step, result) chooses the token for `step` and may
// record per-step extras in result; it returns the token.
template <typename Pick>
GenerateResult run(LanguageModel& model, const int32_t* prompt, int n_prompt, const GenerateOptions& options,
                   const std::function<void(int32_t)>& on_token, Pick&& pick) {
  const int max_new = options.max_new_tokens;
  if (!prompt || n_prompt < 1) throw std::invalid_argument("generate: need a prompt of >= 1 tokens");
  if (max_new < 0) throw std::invalid_argument("generate: max_new_tokens must be >= 0");
  // Positions used: the prompt, plus every generated token except the last.
  if (n_prompt + std::max(max_new - 1, 0) > model.max_seq()) {
    throw std::invalid_argument("generate: " + std::to_string(n_prompt) + " prompt tokens + " +
                                std::to_string(max_new) + " new tokens exceed max_seq " +
                                std::to_string(model.max_seq()));
  }
  GenerateResult r;
  if (max_new == 0) return r;

  const int vocab = model.config().vocab_size;
  std::vector<float> logits(vocab);
  model.reset();
  model.forward(prompt, n_prompt, 0, logits.data(), false);  // prefill: last row only
  for (int step = 0;; ++step) {
    const int32_t tok = pick(logits.data(), vocab, step, r);
    r.tokens.push_back(tok);
    r.top2_gaps.push_back(top2_gap(logits.data(), vocab));
    if (on_token) on_token(tok);
    const auto& stop = options.stop_ids;
    if (std::find(stop.begin(), stop.end(), tok) != stop.end()) {
      r.stopped = true;
      break;
    }
    if (step + 1 == max_new) break;
    model.forward(&tok, 1, n_prompt + step, logits.data(), false);  // decode one token
  }
  return r;
}

}  // namespace

GenerateResult generate_greedy(LanguageModel& model, const int32_t* prompt, int n_prompt,
                               const GenerateOptions& options,
                               const std::function<void(int32_t)>& on_token) {
  return run(model, prompt, n_prompt, options, on_token,
             [](const float* logits, int vocab, int, GenerateResult&) { return argmax(logits, vocab); });
}

GenerateResult generate_sample(LanguageModel& model, const int32_t* prompt, int n_prompt,
                               const GenerateOptions& options, const SampleOptions& sampling,
                               const std::function<void(int32_t)>& on_token) {
  const SamplingParams& p = sampling.params;
  if (!(p.temperature >= 0.0f)) throw std::invalid_argument("generate: temperature must be >= 0");
  return run(model, prompt, n_prompt, options, on_token,
             [&](const float* logits, int vocab, int step, GenerateResult& r) {
               const Draw d = sample_token(logits, vocab, p, sampling.seed, sampling.stream,
                                           static_cast<uint64_t>(step));
               r.probs.push_back(d.prob);
               r.n_kept.push_back(d.n_kept);
               return d.token;
             });
}

}  // namespace llm
