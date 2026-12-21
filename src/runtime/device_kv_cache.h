// Contiguous fp32 KV cache in GPU memory (DESIGN.md D25, 14b).
//
// The CPU cache's layout, rules and messages (runtime/kv_cache.h, D14), with the storage
// on the device: k and v are each [n_layers][max_seq][n_kv_heads][head_dim] floats, zeroed
// at construction. k(layer, pos) and v(layer, pos) are device pointers; one layer's base,
// k(layer, 0), is what attention reads.
//
// write() copies rows that are already on the device (the K and V projections' outputs)
// with a device-to-device cudaMemcpy on the default stream, so it is ordered with the
// kernels around it. read() copies to the host and is for tests.
// Invalid use throws std::invalid_argument before anything is copied.
#pragma once

#include <cstddef>

#include "runtime/device_buffer.h"
#include "runtime/kv_cache.h"

namespace llm {

class DeviceKVCache {
 public:
  DeviceKVCache(int n_layers, int max_seq, int n_kv_heads, int head_dim);

  const KVLayout& layout() const { return layout_; }
  int n_layers() const { return layout_.n_layers(); }
  int max_seq() const { return layout_.max_seq(); }
  int n_kv_heads() const { return layout_.n_kv_heads(); }
  int head_dim() const { return layout_.head_dim(); }
  int kv_dim() const { return layout_.kv_dim(); }
  int length() const { return layout_.length(); }
  size_t bytes() const { return k_.size() + v_.size(); }

  // Device pointers to position pos of one layer.
  float* k(int layer, int pos) { return k_.as<float>() + layout_.offset(layer, pos); }
  float* v(int layer, int pos) { return v_.as<float>() + layout_.offset(layer, pos); }
  const float* k(int layer, int pos) const { return k_.as<const float>() + layout_.offset(layer, pos); }
  const float* v(int layer, int pos) const { return v_.as<const float>() + layout_.offset(layer, pos); }

  // k_rows, v_rows: DEVICE arrays [T, kv_dim]. Same rules as KVCache::write.
  void write(int layer, int start_pos, int T, const float* k_rows, const float* v_rows);
  // Copies n filled positions of one layer to HOST arrays [n, kv_dim]; waits for the copy.
  void read(int layer, int start_pos, int n, float* k_out, float* v_out) const;
  void advance(int T) { layout_.advance(T); }
  void clear() { layout_.clear(); }

 private:
  KVLayout layout_;
  DeviceBuffer k_, v_;
};

}  // namespace llm
