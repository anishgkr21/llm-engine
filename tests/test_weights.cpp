// Unit tests for the parts of the loader that don't need a model file.
// Loading real and corrupted files is tested from tests/python/test_loader.py.
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "model/config.h"
#include "model/weights.h"
#include "test_framework.h"

namespace {

llm::ModelConfig llama32_1b() {
  llm::ModelConfig c;
  c.dim = 2048; c.n_layers = 16; c.n_heads = 32; c.n_kv_heads = 8; c.head_dim = 64;
  c.hidden_dim = 8192; c.vocab_size = 128256; c.max_seq_len = 131072;
  c.norm_eps = 1e-5f; c.rope_theta = 500000.0f; c.tied_embeddings = true;
  return c;
}

uint64_t total_params(const llm::ModelConfig& c) {
  uint64_t n = 0;
  for (const auto& t : llm::expected_tensors(c)) {
    uint64_t numel = 1;
    for (uint64_t d : t.second) numel *= d;
    n += numel;
  }
  return n;
}

}  // namespace

TEST(expected_tensors_llama32_1b) {
  const llm::ModelConfig c = llama32_1b();
  const auto t = llm::expected_tensors(c);
  CHECK(t.size() == 146);  // embed + 16 * 9 + final norm; tied, so no lm_head
  CHECK(t.front().first == "model.embed_tokens.weight");
  CHECK(t.back().first == "model.norm.weight");
  CHECK(t[3].first == "model.layers.0.self_attn.k_proj.weight");
  CHECK((t[3].second == std::vector<uint64_t>{512, 2048}));  // GQA: 8 kv heads * 64
  CHECK(total_params(c) == 1235814400ull);
}

TEST(expected_tensors_untied_adds_lm_head_last) {
  llm::ModelConfig c = llama32_1b();
  c.tied_embeddings = false;
  const auto t = llm::expected_tensors(c);
  CHECK(t.size() == 147);
  CHECK(t.back().first == "lm_head.weight");
}

TEST(validate_config_rejects_bad_gqa_ratio) {
  llm::ModelConfig c = llama32_1b();
  c.n_kv_heads = 5;  // 32 % 5 != 0
  bool threw = false;
  try {
    llm::validate_config(c);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(load_missing_file_throws) {
  bool threw = false;
  try {
    llm::WeightFile::load("this/file/does/not/exist.bin");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}
