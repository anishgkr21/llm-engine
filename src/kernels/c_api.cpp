#include "kernels/c_api.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/cpu_ops.h"
#include "model/cpu_model.h"
#include "model/tokenizer.h"
#include "model/weights.h"
#include "runtime/generate.h"
#include "runtime/kv_cache.h"
#include "runtime/philox.h"
#include "runtime/sampler.h"

struct llm_kv_cache {
  llm::KVCache cache;
};

struct llm_model {
  llm::WeightFile file;  // owns the weights; model holds pointers into it
  llm::CpuModel model;
};

struct llm_tokenizer {
  llm::Tokenizer tok;
};

namespace {

// A plain char buffer, NOT std::string: a thread_local with a destructor in a
// DLL that statically links the MinGW runtime crashes the host process at exit
// (the destructor runs after the runtime it needs is gone). A char array has no
// destructor, so nothing runs at exit. Messages are truncated to fit.
thread_local char g_last_error[1024];

void set_error(const char* msg) {
  std::strncpy(g_last_error, msg, sizeof g_last_error - 1);
  g_last_error[sizeof g_last_error - 1] = '\0';
}

// Runs f, turning any C++ exception into an error code plus a stored message.
// Exceptions must never unwind into C or Python callers.
template <typename F>
int guarded(F&& f) {
  try {
    f();
    g_last_error[0] = '\0';
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return 1;
  } catch (...) {
    set_error("unknown C++ exception");
    return 2;
  }
}

llm::TraceFn make_trace(llm_trace_fn fn, void* user) {
  if (!fn) return nullptr;
  return [fn, user](const char* name, const float* data, int rows, int cols) {
    fn(user, name, data, rows, cols);
  };
}

llm::CpuModel& model_of(llm_model* m) {
  if (!m) throw std::invalid_argument("model: null handle");
  return m->model;
}

const llm::Tokenizer& tokenizer_of(const llm_tokenizer* t, const int32_t* ids, int n) {
  if (!t) throw std::invalid_argument("tokenizer: null handle");
  if (n < 0 || (n > 0 && !ids)) throw std::invalid_argument("tokenizer: need n >= 0 ids");
  return t->tok;
}

// Copies s into a caller buffer of cap bytes (nothing if buf is null).
void copy_out(const std::string& s, char* buf, int64_t cap) {
  if (!buf) return;
  if (cap < static_cast<int64_t>(s.size())) {
    throw std::invalid_argument("tokenizer: buffer of " + std::to_string(cap) + " bytes, need " +
                                std::to_string(s.size()));
  }
  std::memcpy(buf, s.data(), s.size());
}

}  // namespace

extern "C" {

int llm_abi_version(void) { return LLM_ABI_VERSION; }

const char* llm_last_error(void) { return g_last_error; }

int llm_embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out) {
  return guarded([&] { llm::cpu::embed(table, vocab, dim, tokens, T, out); });
}

int llm_rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out) {
  return guarded([&] { llm::cpu::rmsnorm(x, w, T, dim, eps, out); });
}

int llm_matmul(const float* x, const float* W, int T, int in, int out, float* y) {
  return guarded([&] { llm::cpu::matmul(x, W, T, in, out, y); });
}

int llm_silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  return guarded([&] { llm::cpu::silu_mul(gate, up, n, out); });
}

int llm_rope_inv_freq(int head_dim, float theta, int scaling_type, float factor,
                      float low_freq_factor, float high_freq_factor, int orig_max_pos,
                      float* inv_freq) {
  return guarded([&] {
    llm::cpu::rope_inv_freq(head_dim, theta, scaling_type, factor, low_freq_factor,
                            high_freq_factor, orig_max_pos, inv_freq);
  });
}

int llm_rope_cos_sin(const float* inv_freq, int head_dim, int start_pos, int T, float* cos,
                     float* sin) {
  return guarded([&] { llm::cpu::rope_cos_sin(inv_freq, head_dim, start_pos, T, cos, sin); });
}

int llm_rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin) {
  return guarded([&] { llm::cpu::rope_apply(x, T, n_heads, head_dim, cos, sin); });
}

int llm_attention(const float* q, const float* k, const float* v, int T, int start_pos,
                  int n_heads, int n_kv_heads, int head_dim, float* out) {
  return guarded([&] {
    llm::cpu::attention(q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, out);
  });
}

int llm_kv_cache_create(int n_layers, int max_seq, int n_kv_heads, int head_dim,
                        llm_kv_cache** out) {
  return guarded([&] {
    if (!out) throw std::invalid_argument("kv_cache: null output pointer");
    *out = nullptr;
    *out = new llm_kv_cache{llm::KVCache(n_layers, max_seq, n_kv_heads, head_dim)};
  });
}

void llm_kv_cache_destroy(llm_kv_cache* cache) { delete cache; }

int llm_kv_cache_write(llm_kv_cache* cache, int layer, int start_pos, int T, const float* k,
                       const float* v) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    cache->cache.write(layer, start_pos, T, k, v);
  });
}

int llm_kv_cache_advance(llm_kv_cache* cache, int T) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    cache->cache.advance(T);
  });
}

int llm_kv_cache_length(const llm_kv_cache* cache) { return cache ? cache->cache.length() : -1; }

int64_t llm_kv_cache_bytes(const llm_kv_cache* cache) {
  return cache ? static_cast<int64_t>(cache->cache.bytes()) : -1;
}

int llm_kv_cache_read(const llm_kv_cache* cache, int layer, int start_pos, int n, float* k_out,
                      float* v_out) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    const llm::KVCache& c = cache->cache;
    if (start_pos < 0 || n < 0 || start_pos + n > c.length()) {
      throw std::invalid_argument("kv_cache: read of positions " + std::to_string(start_pos) +
                                  ".." + std::to_string(start_pos + n - 1) + " past length " +
                                  std::to_string(c.length()));
    }
    if (n == 0) return;
    if (!k_out || !v_out) throw std::invalid_argument("kv_cache: null pointer");
    const size_t bytes = static_cast<size_t>(n) * c.kv_dim() * sizeof(float);
    std::memcpy(k_out, c.k(layer, start_pos), bytes);
    std::memcpy(v_out, c.v(layer, start_pos), bytes);
  });
}

int llm_model_load(const char* path, int max_seq, llm_model** out) {
  return guarded([&] {
    if (!out || !path) throw std::invalid_argument("model: null pointer");
    *out = nullptr;
    llm::WeightFile file = llm::WeightFile::load(path);
    const llm::ModelWeights w = file.weights();  // pointers stay valid when file moves
    *out = new llm_model{std::move(file), llm::CpuModel(w, max_seq)};
  });
}

void llm_model_destroy(llm_model* model) { delete model; }

int llm_model_forward(llm_model* model, const int32_t* tokens, int T, int start_pos,
                      int all_positions, float* logits, llm_trace_fn trace, void* user) {
  return guarded([&] {
    model_of(model).forward(tokens, T, start_pos, logits, all_positions != 0,
                            make_trace(trace, user));
  });
}

int llm_model_run_layer(llm_model* model, int layer, float* x, int T, int start_pos,
                        llm_trace_fn trace, void* user) {
  return guarded([&] { model_of(model).run_layer(layer, x, T, start_pos, make_trace(trace, user)); });
}

int llm_model_run_head(llm_model* model, const float* x, int T, float* logits, llm_trace_fn trace,
                       void* user) {
  return guarded([&] { model_of(model).run_head(x, T, logits, make_trace(trace, user)); });
}

int llm_model_reset(llm_model* model) {
  return guarded([&] { model_of(model).reset(); });
}

int llm_model_cache_length(const llm_model* model) {
  return model ? model->model.cache().length() : -1;
}

int llm_model_generate_greedy(llm_model* model, const int32_t* prompt, int n_prompt, int max_new,
                              const int32_t* stop_ids, int n_stop, int32_t* out_tokens,
                              float* out_gaps, int* n_out, int* stopped) {
  return guarded([&] {
    if (n_stop < 0 || (n_stop > 0 && !stop_ids)) throw std::invalid_argument("generate: bad stop_ids");
    if (!n_out || !stopped || (max_new > 0 && (!out_tokens || !out_gaps))) {
      throw std::invalid_argument("generate: null output pointer");
    }
    llm::GenerateOptions opt;
    opt.max_new_tokens = max_new;
    opt.stop_ids.assign(stop_ids, stop_ids + n_stop);
    const llm::GenerateResult r = llm::generate_greedy(model_of(model), prompt, n_prompt, opt);
    std::copy(r.tokens.begin(), r.tokens.end(), out_tokens);
    std::copy(r.top2_gaps.begin(), r.top2_gaps.end(), out_gaps);
    *n_out = static_cast<int>(r.tokens.size());
    *stopped = r.stopped ? 1 : 0;
  });
}

int llm_model_generate_sample(llm_model* model, const int32_t* prompt, int n_prompt, int max_new,
                              const int32_t* stop_ids, int n_stop, float temperature, int top_k,
                              double top_p, uint64_t seed, uint64_t stream, int32_t* out_tokens,
                              double* out_probs, int32_t* out_kept, int* n_out, int* stopped) {
  return guarded([&] {
    if (n_stop < 0 || (n_stop > 0 && !stop_ids)) throw std::invalid_argument("generate: bad stop_ids");
    if (!n_out || !stopped || (max_new > 0 && (!out_tokens || !out_probs || !out_kept))) {
      throw std::invalid_argument("generate: null output pointer");
    }
    llm::GenerateOptions opt;
    opt.max_new_tokens = max_new;
    opt.stop_ids.assign(stop_ids, stop_ids + n_stop);
    llm::SampleOptions so;
    so.params.temperature = temperature;
    so.params.top_k = top_k;
    so.params.top_p = top_p;
    so.seed = seed;
    so.stream = stream;
    const llm::GenerateResult r = llm::generate_sample(model_of(model), prompt, n_prompt, opt, so);
    std::copy(r.tokens.begin(), r.tokens.end(), out_tokens);
    std::copy(r.probs.begin(), r.probs.end(), out_probs);
    std::copy(r.n_kept.begin(), r.n_kept.end(), out_kept);
    *n_out = static_cast<int>(r.tokens.size());
    *stopped = r.stopped ? 1 : 0;
  });
}

int llm_tokenizer_load(const char* path, llm_tokenizer** out) {
  return guarded([&] {
    if (!out || !path) throw std::invalid_argument("tokenizer: null pointer");
    *out = nullptr;
    *out = new llm_tokenizer{llm::Tokenizer::load(path)};
  });
}

void llm_tokenizer_destroy(llm_tokenizer* tok) { delete tok; }

int llm_tokenizer_n_tokens(const llm_tokenizer* tok) { return tok ? tok->tok.n_tokens() : -1; }

int llm_tokenizer_decode(const llm_tokenizer* tok, const int32_t* ids, int n, int skip_special,
                         char* buf, int64_t cap, int64_t* len) {
  return guarded([&] {
    const std::string s = tokenizer_of(tok, ids, n).decode(ids, n, skip_special != 0);
    if (len) *len = static_cast<int64_t>(s.size());
    copy_out(s, buf, cap);
  });
}

int llm_tokenizer_stream_decode(const llm_tokenizer* tok, const int32_t* ids, int n,
                                int skip_special, char* buf, int64_t cap, int64_t* chunk_lens) {
  return guarded([&] {
    llm::StreamDecoder stream(tokenizer_of(tok, ids, n), skip_special != 0);
    if (!chunk_lens) throw std::invalid_argument("tokenizer: null chunk_lens");
    std::string all;
    for (int i = 0; i <= n; ++i) {
      const std::string chunk = (i < n) ? stream.push(ids[i]) : stream.flush();
      chunk_lens[i] = static_cast<int64_t>(chunk.size());
      all += chunk;
    }
    copy_out(all, buf, cap);
  });
}

int llm_set_num_threads(int n) {
  return guarded([&] { llm::cpu::set_num_threads(n); });
}

int llm_get_max_threads(void) { return llm::cpu::max_threads(); }

int llm_philox4x64(const uint64_t* counter, const uint64_t* key, uint64_t* out) {
  return guarded([&] {
    if (!counter || !key || !out) throw std::invalid_argument("philox: null pointer");
    const auto block = llm::philox4x64({counter[0], counter[1], counter[2], counter[3]},
                                       {key[0], key[1]});
    std::copy(block.begin(), block.end(), out);
  });
}

int llm_philox_uniform(uint64_t seed, uint64_t stream, uint64_t step0, int64_t n, double* out) {
  return guarded([&] {
    if (n < 0 || (n > 0 && !out)) throw std::invalid_argument("philox: need n >= 0 outputs");
    for (int64_t i = 0; i < n; ++i)
      out[i] = llm::philox_uniform(seed, stream, step0 + static_cast<uint64_t>(i));
  });
}

int llm_apply_temperature(const float* logits, int n, float temperature, float* out) {
  return guarded([&] { llm::apply_temperature(logits, n, temperature, out); });
}

int llm_filter_logits(const float* logits, int n, float temperature, int top_k, double top_p,
                      int32_t* out_ids, double* out_probs, int* n_kept) {
  return guarded([&] {
    if (!out_ids || !out_probs || !n_kept) throw std::invalid_argument("sampler: null output pointer");
    llm::SamplingParams p;
    p.temperature = temperature;
    p.top_k = top_k;
    p.top_p = top_p;
    llm::FilteredLogits f;
    llm::filter_logits(logits, n, p, &f);
    std::copy(f.ids.begin(), f.ids.end(), out_ids);
    std::copy(f.probs.begin(), f.probs.end(), out_probs);
    *n_kept = static_cast<int>(f.ids.size());
  });
}

int llm_sample(const float* logits, int n, float temperature, int top_k, double top_p, uint64_t seed,
               uint64_t stream, uint64_t step0, int64_t count, int32_t* out) {
  return guarded([&] {
    if (count < 0 || (count > 0 && !out)) throw std::invalid_argument("sampler: need count >= 0 outputs");
    if (temperature == 0.0f) {
      const int32_t tok = llm::argmax(logits, n);
      std::fill(out, out + count, tok);
      return;
    }
    llm::SamplingParams p;
    p.temperature = temperature;
    p.top_k = top_k;
    p.top_p = top_p;
    llm::FilteredLogits f;
    llm::filter_logits(logits, n, p, &f);
    for (int64_t i = 0; i < count; ++i)
      out[i] = llm::sample_filtered(f, llm::philox_uniform(seed, stream, step0 + static_cast<uint64_t>(i)));
  });
}

}  // extern "C"
