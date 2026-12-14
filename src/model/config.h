// Model hyperparameters, as stored in the model.bin header (DESIGN.md D6).
#pragma once

#include <cstdint>

namespace llm {

enum class RopeScaling : int32_t { None = 0, Llama3 = 1 };

struct ModelConfig {
  int32_t dim = 0;          // hidden size
  int32_t n_layers = 0;
  int32_t n_heads = 0;      // query heads
  int32_t n_kv_heads = 0;   // key/value heads (grouped-query attention)
  int32_t head_dim = 0;
  int32_t hidden_dim = 0;   // MLP intermediate size
  int32_t vocab_size = 0;
  int32_t max_seq_len = 0;  // from HF config; the runtime picks its own limit
  float norm_eps = 0.0f;
  float rope_theta = 0.0f;
  RopeScaling rope_scaling = RopeScaling::None;
  // The four fields below are 0 and unused when rope_scaling == None.
  float rope_factor = 0.0f;
  float rope_low_freq_factor = 0.0f;
  float rope_high_freq_factor = 0.0f;
  int32_t rope_orig_max_pos = 0;
  bool tied_embeddings = false;  // true: lm_head shares embed_tokens' memory

  int32_t q_dim() const { return n_heads * head_dim; }
  int32_t kv_dim() const { return n_kv_heads * head_dim; }
};

// Throws std::runtime_error if the config is not internally consistent.
void validate_config(const ModelConfig& c);

}  // namespace llm
