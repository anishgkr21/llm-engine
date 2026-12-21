// Contiguous fp32 KV cache for the CPU engine (DESIGN.md D14), and the shape and checks
// it shares with the GPU cache (runtime/device_kv_cache.h, D25).
//
// Layout of each of k and v: [n_layers][max_seq][n_kv_heads][head_dim].
// One position of one layer is kv_dim = n_kv_heads * head_dim contiguous floats:
// exactly one row of the K (after RoPE) or V projection output.
//
// Positions are filled strictly in order. A forward call over T tokens writes
// positions length() .. length()+T-1 in every layer, then calls advance(T) once.
// Invalid use throws std::invalid_argument.
#pragma once

#include <cstddef>
#include <vector>

namespace llm {

// Dimensions, fill length and every argument check of a KV cache, without the storage.
// The CPU and GPU caches both hold one, so they accept and reject exactly the same calls
// with exactly the same messages.
class KVLayout {
 public:
  KVLayout(int n_layers, int max_seq, int n_kv_heads, int head_dim);

  int n_layers() const { return n_layers_; }
  int max_seq() const { return max_seq_; }
  int n_kv_heads() const { return n_kv_heads_; }
  int head_dim() const { return head_dim_; }
  int kv_dim() const { return n_kv_heads_ * head_dim_; }
  int length() const { return length_; }
  // Floats in each of k and v.
  size_t elements() const { return static_cast<size_t>(n_layers_) * max_seq_ * kv_dim(); }

  // Offset in floats of (layer, pos); throws if either is out of range.
  size_t offset(int layer, int pos) const;
  // write(): returns false when T == 0 (nothing to copy), throws on invalid arguments.
  bool check_write(int layer, int start_pos, int T, const void* k_rows, const void* v_rows) const;
  // A read of n filled positions from start_pos: same contract as check_write.
  bool check_read(int layer, int start_pos, int n, const void* k_out, const void* v_out) const;
  void advance(int T);
  void clear() { length_ = 0; }

 private:
  int n_layers_, max_seq_, n_kv_heads_, head_dim_;
  int length_ = 0;
};

class KVCache {
 public:
  KVCache(int n_layers, int max_seq, int n_kv_heads, int head_dim);

  const KVLayout& layout() const { return layout_; }
  int n_layers() const { return layout_.n_layers(); }
  int max_seq() const { return layout_.max_seq(); }
  int n_kv_heads() const { return layout_.n_kv_heads(); }
  int head_dim() const { return layout_.head_dim(); }
  int kv_dim() const { return layout_.kv_dim(); }
  int length() const { return layout_.length(); }  // positions filled in every layer
  size_t bytes() const { return (k_.size() + v_.size()) * sizeof(float); }

  // Start of position pos in one layer; layer base is k(layer, 0).
  float* k(int layer, int pos) { return k_.data() + layout_.offset(layer, pos); }
  float* v(int layer, int pos) { return v_.data() + layout_.offset(layer, pos); }
  const float* k(int layer, int pos) const { return k_.data() + layout_.offset(layer, pos); }
  const float* v(int layer, int pos) const { return v_.data() + layout_.offset(layer, pos); }

  // Copy T rows of [T, kv_dim] into positions start_pos .. start_pos+T-1 of one layer.
  // Requires start_pos == length() and start_pos + T <= max_seq().
  void write(int layer, int start_pos, int T, const float* k_rows, const float* v_rows);
  // Mark T more positions as filled (after every layer has written them).
  void advance(int T) { layout_.advance(T); }
  void clear() { layout_.clear(); }

 private:
  KVLayout layout_;
  std::vector<float> k_, v_;
};

}  // namespace llm
