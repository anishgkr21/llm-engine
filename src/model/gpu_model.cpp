// The forward pass on the GPU (DESIGN.md D26 16c).
#include "model/gpu_model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "kernels/cpu_ops.h"
#include "kernels/cuda_ops.h"
#include "runtime/cuda_check.h"

namespace llm {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument("model: " + msg);
}

size_t floats(int rows, int cols) { return static_cast<size_t>(rows) * cols * sizeof(float); }

int checked_max_seq(int max_seq) {
  require(max_seq >= 1 && max_seq <= GpuModel::kMaxSeq,
          "GPU max_seq must be in [1, " + std::to_string(GpuModel::kMaxSeq) + "], got " +
              std::to_string(max_seq));
  return max_seq;
}

}  // namespace

GpuModel::GpuModel(const WeightFile& file, int max_seq)
    : config_(file.weights().config),
      weights_(file),
      cache_(config_.n_layers, checked_max_seq(max_seq), config_.n_kv_heads, config_.head_dim) {
  const ModelConfig& c = config_;
  const int R = max_seq;
  x_ = DeviceBuffer(floats(R, c.dim));
  h_ = DeviceBuffer(floats(R, c.dim));
  q_ = DeviceBuffer(floats(R, c.q_dim()));
  att_ = DeviceBuffer(floats(R, c.q_dim()));
  k_ = DeviceBuffer(floats(R, c.kv_dim()));
  v_ = DeviceBuffer(floats(R, c.kv_dim()));
  gate_ = DeviceBuffer(floats(R, c.hidden_dim));
  up_ = DeviceBuffer(floats(R, c.hidden_dim));
  tokens_ = DeviceBuffer(static_cast<size_t>(R) * sizeof(int32_t));
  logits_ = DeviceBuffer(floats(kMaxLogitRows, c.vocab_size));

  // The RoPE table for positions 0 .. R-1, computed once on the host. Row p depends only
  // on p (one fp32 multiply, then cos and sin in double), so it is bit-identical to the
  // row the CPU computes for each call (D26).
  inv_freq_.resize(c.head_dim / 2);
  cpu::rope_inv_freq(c.head_dim, c.rope_theta, static_cast<int>(c.rope_scaling), c.rope_factor,
                     c.rope_low_freq_factor, c.rope_high_freq_factor, c.rope_orig_max_pos,
                     inv_freq_.data());
  std::vector<float> cos(static_cast<size_t>(R) * c.head_dim), sin(cos.size());
  cpu::rope_cos_sin(inv_freq_.data(), c.head_dim, 0, R, cos.data(), sin.data());
  cos_ = DeviceBuffer(floats(R, c.head_dim));
  sin_ = DeviceBuffer(floats(R, c.head_dim));
  CUDA_CHECK(cudaMemcpy(cos_.get(), cos.data(), cos_.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(sin_.get(), sin.data(), sin_.size(), cudaMemcpyHostToDevice));
}

void GpuModel::emit(const TraceFn& trace, const char* name, const float* device, int rows, int cols) {
  if (!trace) return;
  host_.resize(static_cast<size_t>(rows) * cols);
  // Synchronous: waits for the kernels before it on the default stream.
  CUDA_CHECK(cudaMemcpy(host_.data(), device, floats(rows, cols), cudaMemcpyDeviceToHost));
  trace(name, host_.data(), rows, cols);
}

void GpuModel::forward(const int32_t* tokens, int T, int start_pos, float* logits, bool all_positions,
                       const TraceFn& trace) {
  const ModelConfig& c = config_;
  // CpuModel::forward's checks and messages, then the token ids, all before any copy.
  require(T >= 1 && tokens, "forward needs T >= 1 tokens");
  require(start_pos == cache_.length(),
          "forward at start_pos " + std::to_string(start_pos) + " but the cache holds " +
              std::to_string(cache_.length()) + " positions");
  require(start_pos + T <= cache_.max_seq(),
          "positions " + std::to_string(start_pos) + ".." + std::to_string(start_pos + T - 1) +
              " exceed max_seq " + std::to_string(cache_.max_seq()));
  require(!(logits && all_positions) || T <= kMaxLogitRows,
          "all-positions logits on the GPU need T <= " + std::to_string(kMaxLogitRows) + ", got " +
              std::to_string(T));
  cpu::check_embed_tokens(tokens, T, c.vocab_size);  // the kernel trusts the ids (D22)

  recording_ = rec_ != nullptr;
  if (recording_) rec_->begin();
  CUDA_CHECK(cudaMemcpy(tokens_.get(), tokens, static_cast<size_t>(T) * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
  mark("tokens_h2d", -1);
  float* x = x_.as<float>();
  cuda::embed(w().embed, c.vocab_size, c.dim, tokens_.as<const int32_t>(), T, x);
  mark("embed", -1);
  emit(trace, "embed", x, T, c.dim);
  if (trace) {
    trace("inv_freq", inv_freq_.data(), 1, c.head_dim / 2);
    const size_t row0 = static_cast<size_t>(start_pos) * c.head_dim;
    emit(trace, "rope_cos", cos_.as<const float>() + row0, T, c.head_dim);
    emit(trace, "rope_sin", sin_.as<const float>() + row0, T, c.head_dim);
  }

  for (int i = 0; i < c.n_layers; ++i) layer(i, x, T, start_pos, trace);
  cache_.advance(T);

  if (!logits) {
    recording_ = false;
    CUDA_CHECK(cudaDeviceSynchronize());  // report errors from the kernels here, not later
    return;
  }
  if (all_positions) {
    head(x, T, logits, trace);
  } else {
    head(x + static_cast<size_t>(T - 1) * c.dim, 1, logits, trace);
  }
  recording_ = false;
}

void GpuModel::run_layer(int layer_index, float* x, int T, int start_pos, const TraceFn& trace) {
  const ModelConfig& c = config_;
  require(layer_index >= 0 && layer_index < c.n_layers, "layer " + std::to_string(layer_index) + " out of range");
  require(T >= 1 && x, "run_layer needs T >= 1 rows");
  recording_ = false;
  require(start_pos >= 0 && start_pos + T <= cache_.max_seq(),
          "positions " + std::to_string(start_pos) + ".." + std::to_string(start_pos + T - 1) +
              " exceed max_seq " + std::to_string(cache_.max_seq()));
  CUDA_CHECK(cudaMemcpy(x_.get(), x, floats(T, c.dim), cudaMemcpyHostToDevice));
  layer(layer_index, x_.as<float>(), T, start_pos, trace);
  CUDA_CHECK(cudaMemcpy(x, x_.get(), floats(T, c.dim), cudaMemcpyDeviceToHost));
}

void GpuModel::run_head(const float* x, int T, float* logits, const TraceFn& trace) {
  const ModelConfig& c = config_;
  require(T >= 1 && x && logits, "run_head needs T >= 1 rows and an output");
  require(T <= kMaxLogitRows, "run_head on the GPU needs T <= " + std::to_string(kMaxLogitRows));
  recording_ = false;
  CUDA_CHECK(cudaMemcpy(x_.get(), x, floats(T, c.dim), cudaMemcpyHostToDevice));
  head(x_.as<const float>(), T, logits, trace);
}

void GpuModel::head(const float* x, int T, float* logits, const TraceFn& trace) {
  const ModelConfig& c = config_;
  float* h = h_.as<float>();
  float* out = logits_.as<float>();
  cuda::rmsnorm(x, w().final_norm, T, c.dim, c.norm_eps, h);
  mark("final_norm", -1);
  emit(trace, "final_norm", h, T, c.dim);
  cuda::matmul(h, w().lm_head, T, c.dim, c.vocab_size, out);
  mark("lm_head", -1);
  emit(trace, "logits", out, T, c.vocab_size);
  CUDA_CHECK(cudaMemcpy(logits, out, floats(T, c.vocab_size), cudaMemcpyDeviceToHost));
  mark("logits_d2h", -1);
}

// One LlamaDecoderLayer, CpuModel::layer op for op (D10). x: [T, dim] on the device.
void GpuModel::layer(int i, float* x, int T, int start_pos, const TraceFn& trace) {
  const ModelConfig& c = config_;
  const LayerWeights& L = w().layers[i];
  const int64_t n_x = static_cast<int64_t>(T) * c.dim;
  float *h = h_.as<float>(), *q = q_.as<float>(), *att = att_.as<float>();
  float *k = k_.as<float>(), *v = v_.as<float>(), *gate = gate_.as<float>(), *up = up_.as<float>();
  const float* cos = cos_.as<const float>() + static_cast<size_t>(start_pos) * c.head_dim;
  const float* sin = sin_.as<const float>() + static_cast<size_t>(start_pos) * c.head_dim;

  char name[32];
  auto E = [&](const char* what, const float* data, int rows, int cols) {
    if (!trace) return;
    std::snprintf(name, sizeof name, "layer%02d.%s", i, what);
    emit(trace, name, data, rows, cols);
  };

  E("in", x, T, c.dim);

  // Attention block.
  cuda::rmsnorm(x, L.attn_norm, T, c.dim, c.norm_eps, h);
  mark("attn_norm", i);
  E("attn_norm", h, T, c.dim);
  cuda::matmul(h, L.wq, T, c.dim, c.q_dim(), q);
  mark("q", i);
  cuda::matmul(h, L.wk, T, c.dim, c.kv_dim(), k);
  mark("k", i);
  cuda::matmul(h, L.wv, T, c.dim, c.kv_dim(), v);
  mark("v", i);
  E("q", q, T, c.q_dim());
  E("k", k, T, c.kv_dim());
  E("v", v, T, c.kv_dim());
  cuda::rope_apply(q, T, c.n_heads, c.head_dim, cos, sin);
  mark("rope_q", i);
  cuda::rope_apply(k, T, c.n_kv_heads, c.head_dim, cos, sin);
  mark("rope_k", i);
  E("q_rope", q, T, c.q_dim());
  E("k_rope", k, T, c.kv_dim());

  cache_.write(i, start_pos, T, k, v);  // K after RoPE (D14); device-to-device, in stream order
  mark("kv_write", i);
  const float* k_all = cache_.k(i, 0);
  const float* v_all = cache_.v(i, 0);
  E("k_cache", k_all, start_pos + T, c.kv_dim());
  E("v_cache", v_all, start_pos + T, c.kv_dim());

  cuda::attention(q, k_all, v_all, T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim, att);
  mark("attention", i);
  E("attn_out", att, T, c.q_dim());
  cuda::matmul(att, L.wo, T, c.q_dim(), c.dim, h);
  mark("o_proj", i);
  E("o_proj", h, T, c.dim);
  cuda::add_inplace(x, h, n_x);
  mark("add_attn", i);
  E("resid_mid", x, T, c.dim);

  // MLP block (SwiGLU).
  cuda::rmsnorm(x, L.ffn_norm, T, c.dim, c.norm_eps, h);
  mark("ffn_norm", i);
  E("ffn_norm", h, T, c.dim);
  cuda::matmul(h, L.w_gate, T, c.dim, c.hidden_dim, gate);
  mark("gate", i);
  cuda::matmul(h, L.w_up, T, c.dim, c.hidden_dim, up);
  mark("up", i);
  E("gate", gate, T, c.hidden_dim);
  E("up", up, T, c.hidden_dim);
  cuda::silu_mul(gate, up, static_cast<int64_t>(T) * c.hidden_dim, gate);
  mark("silu_mul", i);
  E("mlp_act", gate, T, c.hidden_dim);
  cuda::matmul(gate, L.w_down, T, c.hidden_dim, c.dim, h);
  mark("down", i);
  E("down", h, T, c.dim);
  cuda::add_inplace(x, h, n_x);
  mark("add_mlp", i);
  E("out", x, T, c.dim);
}

}  // namespace llm
