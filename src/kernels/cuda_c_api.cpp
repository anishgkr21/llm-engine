#include "kernels/cuda_c_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>

#include "kernels/cpu_ops.h"
#include "kernels/cuda_ops.h"
#include "runtime/cuda_check.h"
#include "runtime/device_buffer.h"
#include "runtime/device_kv_cache.h"
#include "model/gpu_model.h"
#include "model/weights.h"
#include "runtime/generate.h"

namespace {

// A plain char buffer with no destructor, as in c_api.cpp (D13): no thread_local or
// global objects with non-trivial destructors in these libraries.
thread_local char g_last_error[1024];

void set_error(const char* msg) {
  std::strncpy(g_last_error, msg, sizeof g_last_error - 1);
  g_last_error[sizeof g_last_error - 1] = '\0';
}

// Runs f, turning any C++ exception into an error code plus a stored message.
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

// Host array -> new device buffer.
llm::DeviceBuffer to_device(const void* host, std::size_t bytes) {
  llm::DeviceBuffer buf(bytes);
  if (bytes > 0) CUDA_CHECK(cudaMemcpy(buf.get(), host, bytes, cudaMemcpyHostToDevice));
  return buf;
}

}  // namespace

struct llm_cuda_kv_cache {
  llm::DeviceKVCache cache;
};

struct llm_cuda_model {
  llm::GpuModel model;
};

namespace {

llm::GpuModel& gpu_model_of(llm_cuda_model* m) {
  if (!m) throw std::invalid_argument("model: null handle");
  return m->model;
}

llm::TraceFn make_trace(llm_cuda_trace_fn fn, void* user) {
  if (!fn) return nullptr;
  return [fn, user](const char* name, const float* data, int rows, int cols) { fn(user, name, data, rows, cols); };
}

}  // namespace

extern "C" {

int llm_cuda_abi_version(void) { return LLM_CUDA_ABI_VERSION; }

const char* llm_cuda_last_error(void) { return g_last_error; }

int llm_cuda_embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out) {
  return guarded([&] {
    if (!(vocab > 0 && dim > 0 && T >= 0)) throw std::invalid_argument("embed: need vocab > 0, dim > 0, T >= 0");
    if (!(table && out && (tokens || T == 0))) throw std::invalid_argument("embed: null pointer");
    llm::cpu::check_embed_tokens(tokens, T, vocab);  // on the host: the kernel trusts the ids (D22)
    if (T == 0) return;
    const std::size_t table_bytes = static_cast<std::size_t>(vocab) * dim * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(T) * dim * sizeof(float);
    const llm::DeviceBuffer d_table = to_device(table, table_bytes);
    const llm::DeviceBuffer d_tokens = to_device(tokens, static_cast<std::size_t>(T) * sizeof(int32_t));
    llm::DeviceBuffer d_out(out_bytes);
    llm::cuda::embed(d_table.as<const float>(), vocab, dim, d_tokens.as<const int32_t>(), T, d_out.as<float>());
    CUDA_CHECK(cudaDeviceSynchronize());  // errors while the kernel ran
    CUDA_CHECK(cudaMemcpy(out, d_out.get(), out_bytes, cudaMemcpyDeviceToHost));
  });
}

int llm_cuda_rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out) {
  return guarded([&] {
    if (!(dim > 0 && T >= 0)) throw std::invalid_argument("rmsnorm: need dim > 0, T >= 0");
    if (!(eps >= 0.0f)) throw std::invalid_argument("rmsnorm: eps must be >= 0");
    if (!(x && w && out)) throw std::invalid_argument("rmsnorm: null pointer");
    if (T == 0) return;
    const std::size_t bytes = static_cast<std::size_t>(T) * dim * sizeof(float);
    llm::DeviceBuffer d_x = to_device(x, bytes);
    const llm::DeviceBuffer d_w = to_device(w, static_cast<std::size_t>(dim) * sizeof(float));
    llm::DeviceBuffer d_out;
    float* dst = d_x.as<float>();  // out == x on the host: run in place on the device too
    if (out != x) {
      d_out = llm::DeviceBuffer(bytes);
      dst = d_out.as<float>();
    }
    llm::cuda::rmsnorm(d_x.as<const float>(), d_w.as<const float>(), T, dim, eps, dst);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, dst, bytes, cudaMemcpyDeviceToHost));
  });
}

int llm_cuda_silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  return guarded([&] {
    if (!(n >= 0)) throw std::invalid_argument("silu_mul: need n >= 0");
    if (!((gate && up && out) || n == 0)) throw std::invalid_argument("silu_mul: null pointer");
    if (n == 0) return;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    llm::DeviceBuffer d_gate = to_device(gate, bytes);
    llm::DeviceBuffer d_up = to_device(up, bytes);
    llm::DeviceBuffer d_out;
    float* dst;  // out == gate or out == up on the host: write into that buffer on the device
    if (out == gate) {
      dst = d_gate.as<float>();
    } else if (out == up) {
      dst = d_up.as<float>();
    } else {
      d_out = llm::DeviceBuffer(bytes);
      dst = d_out.as<float>();
    }
    llm::cuda::silu_mul(d_gate.as<const float>(), d_up.as<const float>(), n, dst);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, dst, bytes, cudaMemcpyDeviceToHost));
  });
}

int llm_cuda_add_inplace(float* x, const float* y, int64_t n) {
  return guarded([&] {
    if (!(n >= 0)) throw std::invalid_argument("add_inplace: need n >= 0");
    if (!((x && y) || n == 0)) throw std::invalid_argument("add_inplace: null pointer");
    if (n == 0) return;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    llm::DeviceBuffer d_x = to_device(x, bytes);
    const llm::DeviceBuffer d_y = to_device(y, bytes);
    llm::cuda::add_inplace(d_x.as<float>(), d_y.as<const float>(), n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(x, d_x.get(), bytes, cudaMemcpyDeviceToHost));
  });
}

int llm_cuda_matmul(const float* x, const float* W, int T, int in, int out, float* y) {
  return guarded([&] {
    llm::cpu::check_matmul(x, W, T, in, out, y);  // host pointers: the CPU op's checks and messages
    if (T == 0) return;
    const std::size_t x_bytes = static_cast<std::size_t>(T) * in * sizeof(float);
    const std::size_t w_bytes = static_cast<std::size_t>(out) * in * sizeof(float);
    const std::size_t y_bytes = static_cast<std::size_t>(T) * out * sizeof(float);
    const llm::DeviceBuffer d_x = to_device(x, x_bytes);
    const llm::DeviceBuffer d_w = to_device(W, w_bytes);
    llm::DeviceBuffer d_y(y_bytes);
    llm::cuda::matmul(d_x.as<const float>(), d_w.as<const float>(), T, in, out, d_y.as<float>());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y, d_y.as<float>(), y_bytes, cudaMemcpyDeviceToHost));
  });
}

int llm_cuda_rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos, const float* sin) {
  return guarded([&] {
    llm::cpu::check_rope(x, T, n_heads, head_dim, cos, sin);
    if (T == 0) return;
    const std::size_t x_bytes = static_cast<std::size_t>(T) * n_heads * head_dim * sizeof(float);
    const std::size_t cs_bytes = static_cast<std::size_t>(T) * head_dim * sizeof(float);
    llm::DeviceBuffer d_x = to_device(x, x_bytes);
    const llm::DeviceBuffer d_cos = to_device(cos, cs_bytes);
    const llm::DeviceBuffer d_sin = to_device(sin, cs_bytes);
    llm::cuda::rope_apply(d_x.as<float>(), T, n_heads, head_dim, d_cos.as<const float>(), d_sin.as<const float>());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(x, d_x.get(), x_bytes, cudaMemcpyDeviceToHost));
  });
}

namespace {

// Runs llm::cuda::attention on host q with k, v already on the device; out may equal q.
void attention_on_device(const float* q, const float* d_k, const float* d_v, int T, int start_pos, int n_heads,
                         int n_kv_heads, int head_dim, float* out) {
  const std::size_t bytes = static_cast<std::size_t>(T) * n_heads * head_dim * sizeof(float);
  llm::DeviceBuffer d_q = to_device(q, bytes);
  llm::DeviceBuffer d_out;
  float* dst = d_q.as<float>();  // out == q on the host: in place on the device too
  if (out != q) {
    d_out = llm::DeviceBuffer(bytes);
    dst = d_out.as<float>();
  }
  llm::cuda::attention(d_q.as<const float>(), d_k, d_v, T, start_pos, n_heads, n_kv_heads, head_dim, dst);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out, dst, bytes, cudaMemcpyDeviceToHost));
}

}  // namespace

int llm_cuda_attention(const float* q, const float* k, const float* v, int T, int start_pos, int n_heads,
                       int n_kv_heads, int head_dim, float* out) {
  return guarded([&] {
    llm::cpu::check_attention(q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, out);
    if (static_cast<int64_t>(start_pos) + T > 2048) {
      throw std::invalid_argument("attention: start_pos + T must be at most 2048 on the GPU (scores are kept in shared memory)");
    }
    if (T == 0) return;
    const std::size_t kv_bytes = static_cast<std::size_t>(start_pos + T) * n_kv_heads * head_dim * sizeof(float);
    const llm::DeviceBuffer d_k = to_device(k, kv_bytes), d_v = to_device(v, kv_bytes);
    attention_on_device(q, d_k.as<const float>(), d_v.as<const float>(), T, start_pos, n_heads, n_kv_heads, head_dim,
                        out);
  });
}

int llm_cuda_exp(const float* x, int64_t n, float* y) {
  return guarded([&] {
    if (!(n >= 0)) throw std::invalid_argument("exp_rn: need n >= 0");
    if (!((x && y) || n == 0)) throw std::invalid_argument("exp_rn: null pointer");
    if (n == 0) return;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    const llm::DeviceBuffer d_x = to_device(x, bytes);
    llm::DeviceBuffer d_y(bytes);
    llm::cuda::exp_rn(d_x.as<const float>(), n, d_y.as<float>());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y, d_y.get(), bytes, cudaMemcpyDeviceToHost));
  });
}

int llm_cuda_exp_sweep(uint32_t first_bits, uint32_t last_bits, int64_t* count, double* max_ulp,
                       uint32_t* worst_bits, int64_t* not_correctly_rounded) {
  return guarded([&] {
    if (!(count && max_ulp && worst_bits && not_correctly_rounded)) throw std::invalid_argument("exp_rn_sweep: null pointer");
    const llm::cuda::ExpSweep s = llm::cuda::exp_rn_sweep(first_bits, last_bits);
    *count = s.count;
    *max_ulp = s.max_ulp;
    *worst_bits = s.worst_bits;
    *not_correctly_rounded = s.not_correctly_rounded;
  });
}

int llm_cuda_kv_cache_create(int n_layers, int max_seq, int n_kv_heads, int head_dim, llm_cuda_kv_cache** out) {
  return guarded([&] {
    if (!out) throw std::invalid_argument("kv_cache: null output pointer");
    *out = nullptr;
    *out = new llm_cuda_kv_cache{llm::DeviceKVCache(n_layers, max_seq, n_kv_heads, head_dim)};
  });
}

void llm_cuda_kv_cache_destroy(llm_cuda_kv_cache* cache) { delete cache; }

int llm_cuda_kv_cache_write(llm_cuda_kv_cache* cache, int layer, int start_pos, int T, const float* k,
                            const float* v) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    llm::DeviceKVCache& c = cache->cache;
    // Checked on the host pointers first, so a bad call copies nothing.
    if (!c.layout().check_write(layer, start_pos, T, k, v)) return;
    const std::size_t bytes = static_cast<std::size_t>(T) * c.kv_dim() * sizeof(float);
    const llm::DeviceBuffer d_k = to_device(k, bytes), d_v = to_device(v, bytes);
    c.write(layer, start_pos, T, d_k.as<const float>(), d_v.as<const float>());
    CUDA_CHECK(cudaDeviceSynchronize());
  });
}

int llm_cuda_kv_cache_advance(llm_cuda_kv_cache* cache, int T) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    cache->cache.advance(T);
  });
}

int llm_cuda_kv_cache_length(const llm_cuda_kv_cache* cache) { return cache ? cache->cache.length() : -1; }

int64_t llm_cuda_kv_cache_bytes(const llm_cuda_kv_cache* cache) {
  return cache ? static_cast<int64_t>(cache->cache.bytes()) : -1;
}

int llm_cuda_kv_cache_attention(const llm_cuda_kv_cache* cache, int layer, const float* q, int T, int start_pos,
                                int n_heads, float* out) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    const llm::DeviceKVCache& c = cache->cache;
    if (static_cast<int64_t>(start_pos) + T > c.length()) {
      throw std::invalid_argument("attention: keys up to position " + std::to_string(start_pos + T - 1) +
                                  " are not in the cache (length " + std::to_string(c.length()) + ")");
    }
    const float* d_k = c.k(layer, 0);  // checks the layer
    const float* d_v = c.v(layer, 0);
    llm::cpu::check_attention(q, d_k, d_v, T, start_pos, n_heads, c.n_kv_heads(), c.head_dim(), out);
    if (T == 0) return;
    attention_on_device(q, d_k, d_v, T, start_pos, n_heads, c.n_kv_heads(), c.head_dim(), out);
  });
}

int llm_cuda_kv_cache_read(const llm_cuda_kv_cache* cache, int layer, int start_pos, int n, float* k_out,
                           float* v_out) {
  return guarded([&] {
    if (!cache) throw std::invalid_argument("kv_cache: null handle");
    cache->cache.read(layer, start_pos, n, k_out, v_out);
  });
}

int llm_cuda_model_load(const char* path, int max_seq, llm_cuda_model** out) {
  return guarded([&] {
    if (!out || !path) throw std::invalid_argument("model: null pointer");
    *out = nullptr;
    const llm::WeightFile file = llm::WeightFile::load(path);  // freed after the upload
    *out = new llm_cuda_model{llm::GpuModel(file, max_seq)};
  });
}

void llm_cuda_model_destroy(llm_cuda_model* model) { delete model; }

int llm_cuda_model_forward(llm_cuda_model* model, const int32_t* tokens, int T, int start_pos, int all_positions,
                           float* logits, llm_cuda_trace_fn trace, void* user) {
  return guarded([&] {
    gpu_model_of(model).forward(tokens, T, start_pos, logits, all_positions != 0, make_trace(trace, user));
  });
}

int llm_cuda_model_run_layer(llm_cuda_model* model, int layer, float* x, int T, int start_pos,
                             llm_cuda_trace_fn trace, void* user) {
  return guarded([&] { gpu_model_of(model).run_layer(layer, x, T, start_pos, make_trace(trace, user)); });
}

int llm_cuda_model_run_head(llm_cuda_model* model, const float* x, int T, float* logits, llm_cuda_trace_fn trace,
                            void* user) {
  return guarded([&] { gpu_model_of(model).run_head(x, T, logits, make_trace(trace, user)); });
}

int llm_cuda_model_reset(llm_cuda_model* model) {
  return guarded([&] { gpu_model_of(model).reset(); });
}

int llm_cuda_model_cache_length(const llm_cuda_model* model) { return model ? model->model.cache().length() : -1; }

int llm_cuda_model_generate_greedy(llm_cuda_model* model, const int32_t* prompt, int n_prompt, int max_new,
                                   const int32_t* stop_ids, int n_stop, int32_t* out_tokens, float* out_gaps,
                                   int* n_out, int* stopped) {
  return guarded([&] {
    // llm_model_generate_greedy's checks and messages (c_api.cpp).
    if (n_stop < 0 || (n_stop > 0 && !stop_ids)) throw std::invalid_argument("generate: bad stop_ids");
    if (!n_out || !stopped || (max_new > 0 && (!out_tokens || !out_gaps))) {
      throw std::invalid_argument("generate: null output pointer");
    }
    llm::GenerateOptions opt;
    opt.max_new_tokens = max_new;
    opt.stop_ids.assign(stop_ids, stop_ids + n_stop);
    const llm::GenerateResult r = llm::generate_greedy(gpu_model_of(model), prompt, n_prompt, opt);
    std::copy(r.tokens.begin(), r.tokens.end(), out_tokens);
    std::copy(r.top2_gaps.begin(), r.top2_gaps.end(), out_gaps);
    *n_out = static_cast<int>(r.tokens.size());
    *stopped = r.stopped ? 1 : 0;
  });
}

}  // extern "C"
