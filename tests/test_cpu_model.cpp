// Unit tests for llm::CpuModel on a tiny random model (DESIGN.md D10, D13).
// Comparison with Hugging Face is in tests/python/test_forward.py.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/cpu_ops.h"
#include "model/config.h"
#include "model/cpu_model.h"
#include "model/weights.h"
#include "test_framework.h"

namespace {

// A 2-layer GQA model with random weights; owns the storage ModelWeights points into.
struct TinyModel {
  llm::ModelConfig c;
  std::vector<std::vector<float>> store;
  llm::ModelWeights w;

  TinyModel() {
    c.dim = 16;
    c.n_layers = 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.head_dim = 4;
    c.hidden_dim = 24;
    c.vocab_size = 11;
    c.max_seq_len = 64;
    c.norm_eps = 1e-5f;
    c.rope_theta = 10000.0f;
    c.rope_scaling = llm::RopeScaling::Llama3;
    c.rope_factor = 8.0f;
    c.rope_low_freq_factor = 1.0f;
    c.rope_high_freq_factor = 4.0f;
    c.rope_orig_max_pos = 16;
    c.tied_embeddings = true;
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.0f, 0.5f);
    auto make = [&](size_t n, float base) {
      store.emplace_back(n);
      for (float& x : store.back()) x = base + normal(rng);
      return store.back().data();
    };
    store.reserve(64);  // pointers into store must stay valid
    w.config = c;
    w.embed = make(size_t(c.vocab_size) * c.dim, 0.0f);
    for (int i = 0; i < c.n_layers; ++i) {
      llm::LayerWeights L;
      L.attn_norm = make(c.dim, 1.0f);
      L.wq = make(size_t(c.q_dim()) * c.dim, 0.0f);
      L.wk = make(size_t(c.kv_dim()) * c.dim, 0.0f);
      L.wv = make(size_t(c.kv_dim()) * c.dim, 0.0f);
      L.wo = make(size_t(c.dim) * c.q_dim(), 0.0f);
      L.ffn_norm = make(c.dim, 1.0f);
      L.w_gate = make(size_t(c.hidden_dim) * c.dim, 0.0f);
      L.w_up = make(size_t(c.hidden_dim) * c.dim, 0.0f);
      L.w_down = make(size_t(c.dim) * c.hidden_dim, 0.0f);
      w.layers.push_back(L);
    }
    w.final_norm = make(c.dim, 1.0f);
    w.lm_head = w.embed;
  }
};

const int32_t kTokens[8] = {3, 1, 4, 1, 5, 9, 2, 6};

template <typename F>
bool throws_invalid_argument(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool same_bits(const float* a, const float* b, size_t n) {
  return std::memcmp(a, b, n * sizeof(float)) == 0;
}

}  // namespace

TEST(cpu_model_decode_is_bit_identical_to_prefill) {
  TinyModel tm;
  const int V = tm.c.vocab_size, T = 8;
  llm::CpuModel full(tm.w, 32);
  std::vector<float> all(size_t(T) * V);
  full.forward(kTokens, T, 0, all.data(), true);
  CHECK(full.cache().length() == T);

  // Prefill 5, then 3 single-token steps: every row's logits must be the same bits.
  llm::CpuModel inc(tm.w, 32);
  std::vector<float> row(V);
  inc.forward(kTokens, 5, 0, row.data(), false);
  CHECK(same_bits(row.data(), &all[size_t(4) * V], V));
  for (int pos = 5; pos < T; ++pos) {
    inc.forward(kTokens + pos, 1, pos, row.data(), false);
    CHECK(same_bits(row.data(), &all[size_t(pos) * V], V));
  }
  CHECK(inc.cache().length() == T);
  for (int i = 0; i < tm.c.n_layers; ++i) {
    const size_t n = size_t(T) * tm.c.kv_dim();
    CHECK(same_bits(inc.cache().k(i, 0), full.cache().k(i, 0), n));
    CHECK(same_bits(inc.cache().v(i, 0), full.cache().v(i, 0), n));
  }
}

TEST(cpu_model_last_row_logits_equal_all_rows_logits) {
  TinyModel tm;
  const int V = tm.c.vocab_size;
  llm::CpuModel a(tm.w, 32), b(tm.w, 32);
  std::vector<float> all(size_t(6) * V), last(V);
  a.forward(kTokens, 6, 0, all.data(), true);
  b.forward(kTokens, 6, 0, last.data(), false);
  CHECK(same_bits(last.data(), &all[size_t(5) * V], V));
}

TEST(cpu_model_reset_starts_a_new_sequence) {
  TinyModel tm;
  const int V = tm.c.vocab_size;
  llm::CpuModel m(tm.w, 32);
  std::vector<float> first(V), again(V);
  m.forward(kTokens, 4, 0, first.data(), false);
  m.reset();
  CHECK(m.cache().length() == 0);
  m.forward(kTokens, 4, 0, again.data(), false);
  CHECK(same_bits(first.data(), again.data(), V));
}

TEST(cpu_model_restored_cache_equals_a_new_prefill) {
  // D28: the CPU benchmark prefills once, then restores the saved cache before each
  // repetition. Decoding after a restore must equal decoding after a fresh prefill.
  TinyModel tm;
  const int V = tm.c.vocab_size;
  llm::CpuModel m(tm.w, 32);
  std::vector<float> row(V), want(size_t(3) * V), got(V);
  m.forward(kTokens, 5, 0, row.data(), false);
  const llm::KVCache saved = m.save_cache();
  for (int pos = 5; pos < 8; ++pos) m.forward(kTokens + pos, 1, pos, &want[size_t(pos - 5) * V], false);
  for (int rep = 0; rep < 2; ++rep) {
    m.restore_cache(saved);
    CHECK(m.cache().length() == 5);
    for (int pos = 5; pos < 8; ++pos) {
      m.forward(kTokens + pos, 1, pos, got.data(), false);
      CHECK(same_bits(got.data(), &want[size_t(pos - 5) * V], V));
    }
  }
  llm::CpuModel other(tm.w, 16);  // different max_seq
  CHECK(throws_invalid_argument([&] { other.restore_cache(saved); }));
}

TEST(cpu_model_rejects_wrong_positions) {
  TinyModel tm;
  llm::CpuModel m(tm.w, 6);
  std::vector<float> logits(tm.c.vocab_size);
  CHECK(throws_invalid_argument([&] { m.forward(kTokens, 2, 1, logits.data(), false); }));  // gap
  m.forward(kTokens, 4, 0, nullptr, false);  // prefix only, no logits
  CHECK(m.cache().length() == 4);
  CHECK(throws_invalid_argument([&] { m.forward(kTokens, 1, 3, logits.data(), false); }));  // past
  CHECK(throws_invalid_argument([&] { m.forward(kTokens, 3, 4, logits.data(), false); }));  // > max_seq
  CHECK(throws_invalid_argument([&] { m.forward(kTokens, 0, 4, logits.data(), false); }));  // T = 0
  const int32_t bad[1] = {11};  // == vocab_size (an array: GCC 7 can't take & of a captured constant)
  CHECK(throws_invalid_argument([&] { m.forward(bad, 1, 4, logits.data(), false); }));
  CHECK(m.cache().length() == 4);  // failed calls leave the sequence unchanged
  m.forward(kTokens + 4, 2, 4, logits.data(), false);
  CHECK(m.cache().length() == 6);
}

TEST(cpu_model_trace_names_and_no_side_effects) {
  TinyModel tm;
  const int V = tm.c.vocab_size, T = 3;
  llm::CpuModel plain(tm.w, 32), traced(tm.w, 32);
  std::vector<float> a(size_t(T) * V), b(size_t(T) * V);
  plain.forward(kTokens, T, 0, a.data(), true);
  std::vector<std::string> names;
  traced.forward(kTokens, T, 0, b.data(), true,
                 [&](const char* name, const float*, int rows, int cols) {
                   names.push_back(name);
                   CHECK(rows > 0 && cols > 0);
                 });
  CHECK(same_bits(a.data(), b.data(), a.size()));
  CHECK(names.size() == 4 + 18 * 2 + 2);
  CHECK(names.front() == "embed");
  CHECK(names[4] == "layer00.in");
  CHECK(names[4 + 18] == "layer01.in");
  CHECK(names[4 + 18 + 17] == "layer01.out");
  CHECK(names.back() == "logits");
}

TEST(cpu_model_layers_and_head_compose_to_forward) {
  // The isolated-mode pieces (run_layer, run_head) chained by hand give forward()'s bits.
  TinyModel tm;
  const int V = tm.c.vocab_size, D = tm.c.dim, T = 5;
  llm::CpuModel ref(tm.w, 32), pieces(tm.w, 32);
  std::vector<float> want(size_t(T) * V), got(size_t(T) * V), x(size_t(T) * D);
  ref.forward(kTokens, T, 0, want.data(), true);
  llm::cpu::embed(tm.w.embed, V, D, kTokens, T, x.data());
  for (int i = 0; i < tm.c.n_layers; ++i) pieces.run_layer(i, x.data(), T, 0);
  pieces.run_head(x.data(), T, got.data());
  CHECK(same_bits(want.data(), got.data(), want.size()));
  CHECK(pieces.cache().length() == 0);  // run_layer never advances the cache
}
