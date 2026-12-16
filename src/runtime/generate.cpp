#include "runtime/generate.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "runtime/sampler.h"

namespace llm {

GenerateResult generate_greedy(CpuModel& model, const int32_t* prompt, int n_prompt,
                               const GenerateOptions& options,
                               const std::function<void(int32_t)>& on_token) {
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
    const int32_t tok = argmax(logits.data(), vocab);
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

}  // namespace llm
