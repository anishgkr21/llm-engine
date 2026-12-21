#include "runtime/device_kv_cache.h"

#include <cuda_runtime.h>

#include "runtime/cuda_check.h"

namespace llm {

DeviceKVCache::DeviceKVCache(int n_layers, int max_seq, int n_kv_heads, int head_dim)
    : layout_(n_layers, max_seq, n_kv_heads, head_dim),
      k_(layout_.elements() * sizeof(float)),
      v_(layout_.elements() * sizeof(float)) {
  // Zeroed like the CPU cache, so unwritten positions read the same on both.
  CUDA_CHECK(cudaMemset(k_.get(), 0, k_.size()));
  CUDA_CHECK(cudaMemset(v_.get(), 0, v_.size()));
}

void DeviceKVCache::write(int layer, int start_pos, int T, const float* k_rows, const float* v_rows) {
  if (!layout_.check_write(layer, start_pos, T, k_rows, v_rows)) return;
  const size_t n = static_cast<size_t>(T) * kv_dim() * sizeof(float);
  CUDA_CHECK(cudaMemcpy(k(layer, start_pos), k_rows, n, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(v(layer, start_pos), v_rows, n, cudaMemcpyDeviceToDevice));
}

void DeviceKVCache::read(int layer, int start_pos, int n, float* k_out, float* v_out) const {
  if (!layout_.check_read(layer, start_pos, n, k_out, v_out)) return;
  const size_t bytes = static_cast<size_t>(n) * kv_dim() * sizeof(float);
  CUDA_CHECK(cudaMemcpy(k_out, k(layer, start_pos), bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(v_out, v(layer, start_pos), bytes, cudaMemcpyDeviceToHost));
}

}  // namespace llm
