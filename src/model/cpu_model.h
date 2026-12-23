// CPU reference forward pass for Llama (DESIGN.md D10).
//
//   llm::WeightFile file = llm::WeightFile::load("weights/model.bin");
//   llm::CpuModel model(file.weights(), 2048);
//   std::vector<float> logits(vocab);
//   model.forward(prompt, T, 0, logits.data(), false);      // prefill, last row's logits
//   model.forward(&next, 1, T, logits.data(), false);       // one decode step
//
// One code path for prefill and decode: forward() runs T tokens at positions
// start_pos .. start_pos+T-1, appends their K/V to the cache, and returns logits for
// the last row (or all rows). The weights are not owned: the WeightFile must outlive
// the model. Invalid use throws std::invalid_argument.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "model/config.h"
#include "model/language_model.h"  // LanguageModel, TraceFn
#include "model/weights.h"
#include "runtime/kv_cache.h"

namespace llm {

class CpuModel : public LanguageModel {
 public:
  CpuModel(const ModelWeights& weights, int max_seq);

  const ModelConfig& config() const override { return w_.config; }
  const KVCache& cache() const { return cache_; }
  int max_seq() const override { return cache_.max_seq(); }
  void reset() override { cache_.clear(); }  // start a new sequence

  // A copy of the KV cache (its contents and length), and putting one back (D28): the
  // CPU benchmark prefills once and restores the cache before each repetition, which is
  // equivalent to prefilling again because forward() is deterministic. restore_cache
  // requires a cache of the same dimensions (layers, max_seq, KV heads, head_dim).
  KVCache save_cache() const { return cache_; }
  void restore_cache(const KVCache& saved);

  // Runs tokens[0..T) at positions start_pos .. start_pos+T-1. Requires start_pos ==
  // cache().length() and start_pos + T <= max_seq(); T >= 1. logits: [T, vocab] if
  // all_positions, else [1, vocab] for the last token only. logits may be null (only
  // the cache is filled, e.g. a prompt prefix).
  void forward(const int32_t* tokens, int T, int start_pos, float* logits, bool all_positions,
               const TraceFn& trace = nullptr) override;

  // ---- Pieces of forward(), public for the isolated-mode tests (DESIGN.md D13).

  // One decoder layer, in place on x: [T, dim]. Writes this layer's K/V for positions
  // start_pos .. start_pos+T-1 into the cache but does not advance it (forward() does,
  // after the last layer). Requires start_pos == cache().length().
  void run_layer(int layer, float* x, int T, int start_pos, const TraceFn& trace = nullptr);

  // Final RMSNorm and lm_head for rows x: [T, dim] -> logits: [T, vocab].
  void run_head(const float* x, int T, float* logits, const TraceFn& trace = nullptr);

 private:
  void layer(int i, float* x, int T, int start_pos, const float* cos, const float* sin,
             const TraceFn& trace);
  void ensure_scratch(int T);

  ModelWeights w_;
  KVCache cache_;
  std::vector<float> inv_freq_;  // [head_dim / 2]
  // Scratch, grown to the largest T seen: x and h [T, dim], q and att [T, q_dim],
  // k and v [T, kv_dim], gate and up [T, hidden_dim], cos and sin [T, head_dim].
  std::vector<float> x_, h_, q_, att_, k_, v_, gate_, up_, cos_, sin_;
  int scratch_T_ = 0;
};

}  // namespace llm
