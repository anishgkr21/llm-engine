// Unit tests for the greedy sampler and the generation loop (DESIGN.md D17).
// The milestone comparison with Hugging Face generate() is tests/python/test_generate.py.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "model/config.h"
#include "model/cpu_model.h"
#include "model/weights.h"
#include "runtime/generate.h"
#include "runtime/sampler.h"
#include "test_framework.h"

namespace {

template <typename E, typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const E&) {
    return true;
  }
  return false;
}

// Same tiny random model as test_cpu_model.cpp, with a larger vocabulary so greedy
// choices vary.
struct Tiny {
  llm::ModelConfig c;
  std::vector<std::vector<float>> store;
  llm::ModelWeights w;

  Tiny() {
    c.dim = 16;
    c.n_layers = 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.head_dim = 4;
    c.hidden_dim = 24;
    c.vocab_size = 37;
    c.max_seq_len = 64;
    c.norm_eps = 1e-5f;
    c.rope_theta = 10000.0f;
    c.tied_embeddings = true;
    std::mt19937 rng(99);
    std::normal_distribution<float> normal(0.0f, 0.7f);
    store.reserve(64);
    auto make = [&](size_t n, float base) {
      store.emplace_back(n);
      for (float& x : store.back()) x = base + normal(rng);
      return store.back().data();
    };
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

const int32_t kPrompt[3] = {5, 17, 2};

}  // namespace

TEST(argmax_picks_largest_and_lowest_index_on_ties) {
  const float a[] = {1.0f, 3.0f, -2.0f, 3.0f};
  CHECK(llm::argmax(a, 4) == 1);
  const float b[] = {-INFINITY, -1e30f, -1e31f};
  CHECK(llm::argmax(b, 3) == 1);
  const float c[] = {INFINITY, INFINITY};
  CHECK(llm::argmax(c, 2) == 0);
  const float one[] = {7.0f};
  CHECK(llm::argmax(one, 1) == 0);
  const float nan[] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
  CHECK(throws<std::runtime_error>([&] { llm::argmax(nan, 2); }));
  CHECK(throws<std::runtime_error>([&] { llm::argmax(a, 0); }));
}

TEST(top2_gap_values) {
  const float a[] = {1.0f, 3.0f, -2.0f, 2.5f};
  CHECK(llm::top2_gap(a, 4) == 0.5f);
  const float tie[] = {3.0f, 1.0f, 3.0f};
  CHECK(llm::top2_gap(tie, 3) == 0.0f);
  const float desc[] = {9.0f, 4.0f, 1.0f};
  CHECK(llm::top2_gap(desc, 3) == 5.0f);
}

TEST(generate_greedy_equals_manual_forward_argmax_loop) {
  Tiny t;
  const int V = t.c.vocab_size, N = 10;
  llm::CpuModel a(t.w, 32), b(t.w, 32);
  llm::GenerateOptions opt;
  opt.max_new_tokens = N;
  std::vector<int32_t> streamed;
  const llm::GenerateResult r =
      llm::generate_greedy(a, kPrompt, 3, opt, [&](int32_t id) { streamed.push_back(id); });
  CHECK(static_cast<int>(r.tokens.size()) == N && !r.stopped);
  CHECK(streamed == r.tokens);
  CHECK(r.top2_gaps.size() == r.tokens.size());
  // The last token is never fed back: prompt + N - 1 positions in the cache.
  CHECK(a.cache().length() == 3 + N - 1);

  // By hand: full re-run of the whole sequence each step, last row's argmax.
  std::vector<int32_t> seq(kPrompt, kPrompt + 3);
  std::vector<float> logits(V);
  for (int step = 0; step < N; ++step) {
    b.reset();
    b.forward(seq.data(), static_cast<int>(seq.size()), 0, logits.data(), false);
    const int32_t tok = llm::argmax(logits.data(), V);
    CHECK(tok == r.tokens[step]);
    CHECK(llm::top2_gap(logits.data(), V) == r.top2_gaps[step]);
    seq.push_back(tok);
  }
}

TEST(generate_greedy_stops_at_stop_token_and_includes_it) {
  Tiny t;
  llm::CpuModel m(t.w, 32);
  llm::GenerateOptions opt;
  opt.max_new_tokens = 10;
  const llm::GenerateResult free_run = llm::generate_greedy(m, kPrompt, 3, opt);
  opt.stop_ids = {free_run.tokens[3]};  // stop at the 4th token's value (first occurrence)
  const llm::GenerateResult r = llm::generate_greedy(m, kPrompt, 3, opt);
  CHECK(r.stopped);
  CHECK(!r.tokens.empty() && r.tokens.back() == free_run.tokens[3]);
  CHECK(r.tokens.size() <= 4);
  for (size_t i = 0; i < r.tokens.size(); ++i) CHECK(r.tokens[i] == free_run.tokens[i]);
}

TEST(generate_greedy_limits) {
  Tiny t;
  llm::CpuModel m(t.w, 8);
  llm::GenerateOptions opt;
  opt.max_new_tokens = 0;
  CHECK(llm::generate_greedy(m, kPrompt, 3, opt).tokens.empty());
  opt.max_new_tokens = 6;  // 3 + 6 - 1 = 8 positions: exactly fits
  CHECK(llm::generate_greedy(m, kPrompt, 3, opt).tokens.size() == 6);
  CHECK(m.cache().length() == 8);
  opt.max_new_tokens = 7;
  CHECK(throws<std::invalid_argument>([&] { llm::generate_greedy(m, kPrompt, 3, opt); }));
  opt.max_new_tokens = 1;
  CHECK(throws<std::invalid_argument>([&] { llm::generate_greedy(m, kPrompt, 0, opt); }));
  // A fresh call starts a new sequence even after a previous one filled the cache.
  CHECK(llm::generate_greedy(m, kPrompt, 3, opt).tokens.size() == 1);
}

namespace {

llm::SampleOptions sampling(float t, int k, double p, uint64_t seed, uint64_t stream = 0) {
  llm::SampleOptions s;
  s.params.temperature = t;
  s.params.top_k = k;
  s.params.top_p = p;
  s.seed = seed;
  s.stream = stream;
  return s;
}

}  // namespace

TEST(generate_sample_at_temperature_zero_equals_greedy) {
  Tiny t;
  llm::CpuModel m(t.w, 32);
  llm::GenerateOptions opt;
  opt.max_new_tokens = 12;
  const llm::GenerateResult g = llm::generate_greedy(m, kPrompt, 3, opt);
  const llm::GenerateResult s = llm::generate_sample(m, kPrompt, 3, opt, sampling(0.0f, 5, 0.5, 7));
  CHECK(s.tokens == g.tokens);
  CHECK(s.top2_gaps == g.top2_gaps);
  CHECK(s.probs == std::vector<double>(12, 1.0));
}

TEST(generate_sample_equals_manual_forward_sample_loop) {
  Tiny t;
  const int V = t.c.vocab_size, N = 10;
  llm::CpuModel a(t.w, 32), b(t.w, 32);
  llm::GenerateOptions opt;
  opt.max_new_tokens = N;
  const llm::SampleOptions so = sampling(1.3f, 12, 0.95, 2024, 5);
  std::vector<int32_t> streamed;
  const llm::GenerateResult r =
      llm::generate_sample(a, kPrompt, 3, opt, so, [&](int32_t id) { streamed.push_back(id); });
  CHECK(static_cast<int>(r.tokens.size()) == N && streamed == r.tokens);
  CHECK(r.probs.size() == r.tokens.size() && r.n_kept.size() == r.tokens.size());

  // By hand: re-run the whole sequence each step and draw with step = token index.
  std::vector<int32_t> seq(kPrompt, kPrompt + 3);
  std::vector<float> logits(V);
  for (int step = 0; step < N; ++step) {
    b.reset();
    b.forward(seq.data(), static_cast<int>(seq.size()), 0, logits.data(), false);
    const llm::Draw d = llm::sample_token(logits.data(), V, so.params, so.seed, so.stream, step);
    CHECK(d.token == r.tokens[step]);
    CHECK(d.prob == r.probs[step] && d.n_kept == r.n_kept[step]);
    seq.push_back(d.token);
  }
}

TEST(generate_sample_is_reproducible_and_depends_on_seed_and_stream) {
  Tiny t;
  llm::CpuModel m(t.w, 32);
  llm::GenerateOptions opt;
  opt.max_new_tokens = 16;
  const auto run = [&](uint64_t seed, uint64_t stream) {
    return llm::generate_sample(m, kPrompt, 3, opt, sampling(1.5f, 0, 1.0, seed, stream)).tokens;
  };
  const std::vector<int32_t> s1 = run(1, 0);
  CHECK(run(1, 0) == s1);       // same seed, same output
  const std::vector<int32_t> s1b = run(1, 1);
  CHECK(run(2, 0) != s1);       // seed changes the output
  CHECK(s1b != s1);             // so does the stream
  CHECK(run(1, 1) == s1b);      // and nothing carries over between calls
  CHECK(run(1, 0) == s1);
}

TEST(generate_sample_stops_at_stop_token) {
  Tiny t;
  llm::CpuModel m(t.w, 32);
  llm::GenerateOptions opt;
  opt.max_new_tokens = 10;
  const llm::SampleOptions so = sampling(1.5f, 0, 1.0, 9);
  const llm::GenerateResult free_run = llm::generate_sample(m, kPrompt, 3, opt, so);
  opt.stop_ids = {free_run.tokens[4]};
  const llm::GenerateResult r = llm::generate_sample(m, kPrompt, 3, opt, so);
  CHECK(r.stopped && r.tokens.back() == free_run.tokens[4] && r.tokens.size() <= 5);
  for (size_t i = 0; i < r.tokens.size(); ++i) CHECK(r.tokens[i] == free_run.tokens[i]);
  opt.max_new_tokens = 31;  // 3 + 31 - 1 = 33 positions > max_seq 32
  CHECK(throws<std::invalid_argument>([&] { llm::generate_sample(m, kPrompt, 3, opt, so); }));
}
