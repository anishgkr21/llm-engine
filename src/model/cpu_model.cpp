#include "model/cpu_model.h"

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "kernels/cpu_ops.h"

namespace llm {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument("model: " + msg);
}

void emit(const TraceFn& trace, const char* name, const float* data, int rows, int cols) {
  if (trace) trace(name, data, rows, cols);
}

// x[i] += y[i] in fp32, as HF's `residual + hidden_states`.
void add_inplace(float* x, const float* y, size_t n) {
  for (size_t i = 0; i < n; ++i) x[i] += y[i];
}

}  // namespace

CpuModel::CpuModel(const ModelWeights& weights, int max_seq)
    : w_(weights),
      cache_(weights.config.n_layers, max_seq, weights.config.n_kv_heads, weights.config.head_dim) {
  const ModelConfig& c = w_.config;
  require(w_.embed && w_.final_norm && w_.lm_head &&
              static_cast<int>(w_.layers.size()) == c.n_layers,
          "incomplete weights");
  inv_freq_.resize(c.head_dim / 2);
  cpu::rope_inv_freq(c.head_dim, c.rope_theta, static_cast<int>(c.rope_scaling), c.rope_factor,
                     c.rope_low_freq_factor, c.rope_high_freq_factor, c.rope_orig_max_pos,
                     inv_freq_.data());
}

void CpuModel::ensure_scratch(int T) {
  if (T <= scratch_T_) return;
  const ModelConfig& c = w_.config;
  const size_t t = static_cast<size_t>(T);
  x_.resize(t * c.dim);
  h_.resize(t * c.dim);
  q_.resize(t * c.q_dim());
  att_.resize(t * c.q_dim());
  k_.resize(t * c.kv_dim());
  v_.resize(t * c.kv_dim());
  gate_.resize(t * c.hidden_dim);
  up_.resize(t * c.hidden_dim);
  cos_.resize(t * c.head_dim);
  sin_.resize(t * c.head_dim);
  scratch_T_ = T;
}

void CpuModel::restore_cache(const KVCache& saved) {
  require(saved.n_layers() == cache_.n_layers() && saved.max_seq() == cache_.max_seq() &&
              saved.n_kv_heads() == cache_.n_kv_heads() && saved.head_dim() == cache_.head_dim(),
          "restore_cache: the saved cache has different dimensions");
  cache_ = saved;
}

void CpuModel::forward(const int32_t* tokens, int T, int start_pos, float* logits,
                       bool all_positions, const TraceFn& trace) {
  const ModelConfig& c = w_.config;
  require(T >= 1 && tokens, "forward needs T >= 1 tokens");
  require(start_pos == cache_.length(),
          "forward at start_pos " + std::to_string(start_pos) + " but the cache holds " +
              std::to_string(cache_.length()) + " positions");
  require(start_pos + T <= cache_.max_seq(),
          "positions " + std::to_string(start_pos) + ".." + std::to_string(start_pos + T - 1) +
              " exceed max_seq " + std::to_string(cache_.max_seq()));
  ensure_scratch(T);

  float* x = x_.data();
  cpu::embed(w_.embed, c.vocab_size, c.dim, tokens, T, x);
  emit(trace, "embed", x, T, c.dim);

  cpu::rope_cos_sin(inv_freq_.data(), c.head_dim, start_pos, T, cos_.data(), sin_.data());
  emit(trace, "inv_freq", inv_freq_.data(), 1, c.head_dim / 2);
  emit(trace, "rope_cos", cos_.data(), T, c.head_dim);
  emit(trace, "rope_sin", sin_.data(), T, c.head_dim);

  for (int i = 0; i < c.n_layers; ++i) layer(i, x, T, start_pos, cos_.data(), sin_.data(), trace);
  cache_.advance(T);

  if (!logits) return;
  if (all_positions) {
    run_head(x, T, logits, trace);
  } else {
    run_head(x + static_cast<size_t>(T - 1) * c.dim, 1, logits, trace);
  }
}

void CpuModel::run_layer(int layer_index, float* x, int T, int start_pos, const TraceFn& trace) {
  const ModelConfig& c = w_.config;
  require(layer_index >= 0 && layer_index < c.n_layers,
          "layer " + std::to_string(layer_index) + " out of range");
  require(T >= 1 && x, "run_layer needs T >= 1 rows");
  ensure_scratch(T);
  // x may be the caller's buffer; scratch x_ is unused here, so no aliasing.
  cpu::rope_cos_sin(inv_freq_.data(), c.head_dim, start_pos, T, cos_.data(), sin_.data());
  layer(layer_index, x, T, start_pos, cos_.data(), sin_.data(), trace);
}

void CpuModel::run_head(const float* x, int T, float* logits, const TraceFn& trace) {
  const ModelConfig& c = w_.config;
  require(T >= 1 && x && logits, "run_head needs T >= 1 rows and an output");
  ensure_scratch(T);
  float* h = h_.data();
  cpu::rmsnorm(x, w_.final_norm, T, c.dim, c.norm_eps, h);
  emit(trace, "final_norm", h, T, c.dim);
  cpu::matmul(h, w_.lm_head, T, c.dim, c.vocab_size, logits);
  emit(trace, "logits", logits, T, c.vocab_size);
}

// One LlamaDecoderLayer (DESIGN.md D10). Shapes for Llama 3.2 1B in comments.
void CpuModel::layer(int i, float* x, int T, int start_pos, const float* cos, const float* sin,
                     const TraceFn& trace) {
  const ModelConfig& c = w_.config;
  const LayerWeights& L = w_.layers[i];
  const size_t n_x = static_cast<size_t>(T) * c.dim;
  float *h = h_.data(), *q = q_.data(), *att = att_.data(), *k = k_.data(), *v = v_.data();
  float *gate = gate_.data(), *up = up_.data();

  char name[32];
  auto E = [&](const char* what, const float* data, int rows, int cols) {
    if (!trace) return;
    std::snprintf(name, sizeof name, "layer%02d.%s", i, what);
    trace(name, data, rows, cols);
  };

  E("in", x, T, c.dim);

  // Attention block.
  cpu::rmsnorm(x, L.attn_norm, T, c.dim, c.norm_eps, h);  // [T, 2048]
  E("attn_norm", h, T, c.dim);
  cpu::matmul(h, L.wq, T, c.dim, c.q_dim(), q);            // [T, 32*64]
  cpu::matmul(h, L.wk, T, c.dim, c.kv_dim(), k);           // [T, 8*64]
  cpu::matmul(h, L.wv, T, c.dim, c.kv_dim(), v);           // [T, 8*64]
  E("q", q, T, c.q_dim());
  E("k", k, T, c.kv_dim());
  E("v", v, T, c.kv_dim());
  cpu::rope_apply(q, T, c.n_heads, c.head_dim, cos, sin);
  cpu::rope_apply(k, T, c.n_kv_heads, c.head_dim, cos, sin);
  E("q_rope", q, T, c.q_dim());
  E("k_rope", k, T, c.kv_dim());

  cache_.write(i, start_pos, T, k, v);  // K after RoPE (D14)
  const float* k_all = cache_.k(i, 0);  // positions 0 .. start_pos+T-1 of this layer
  const float* v_all = cache_.v(i, 0);
  E("k_cache", k_all, start_pos + T, c.kv_dim());
  E("v_cache", v_all, start_pos + T, c.kv_dim());

  cpu::attention(q, k_all, v_all, T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim, att);
  E("attn_out", att, T, c.q_dim());
  cpu::matmul(att, L.wo, T, c.q_dim(), c.dim, h);  // [T, 2048]
  E("o_proj", h, T, c.dim);
  add_inplace(x, h, n_x);
  E("resid_mid", x, T, c.dim);

  // MLP block (SwiGLU).
  cpu::rmsnorm(x, L.ffn_norm, T, c.dim, c.norm_eps, h);
  E("ffn_norm", h, T, c.dim);
  cpu::matmul(h, L.w_gate, T, c.dim, c.hidden_dim, gate);  // [T, 8192]
  cpu::matmul(h, L.w_up, T, c.dim, c.hidden_dim, up);      // [T, 8192]
  E("gate", gate, T, c.hidden_dim);
  E("up", up, T, c.hidden_dim);
  cpu::silu_mul(gate, up, static_cast<int64_t>(T) * c.hidden_dim, gate);
  E("mlp_act", gate, T, c.hidden_dim);
  cpu::matmul(gate, L.w_down, T, c.hidden_dim, c.dim, h);  // [T, 2048]
  E("down", h, T, c.dim);
  add_inplace(x, h, n_x);
  E("out", x, T, c.dim);
}

}  // namespace llm
