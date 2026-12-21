#include "runtime/kv_cache.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace llm {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument("kv_cache: " + msg);
}

}  // namespace

KVLayout::KVLayout(int n_layers, int max_seq, int n_kv_heads, int head_dim)
    : n_layers_(n_layers), max_seq_(max_seq), n_kv_heads_(n_kv_heads), head_dim_(head_dim) {
  require(n_layers > 0 && max_seq > 0 && n_kv_heads > 0 && head_dim > 0,
          "all dimensions must be positive");
}

size_t KVLayout::offset(int layer, int pos) const {
  require(layer >= 0 && layer < n_layers_, "layer " + std::to_string(layer) + " out of range");
  require(pos >= 0 && pos < max_seq_, "position " + std::to_string(pos) + " out of range [0, " +
                                          std::to_string(max_seq_) + ")");
  return (static_cast<size_t>(layer) * max_seq_ + pos) * static_cast<size_t>(kv_dim());
}

bool KVLayout::check_write(int layer, int start_pos, int T, const void* k_rows, const void* v_rows) const {
  require(T >= 0, "T must be >= 0");
  require(start_pos == length_, "write at start_pos " + std::to_string(start_pos) +
                                    " but cache length is " + std::to_string(length_) +
                                    " (positions must be filled in order)");
  require(start_pos + T <= max_seq_, "positions " + std::to_string(start_pos) + ".." +
                                         std::to_string(start_pos + T - 1) + " exceed max_seq " +
                                         std::to_string(max_seq_));
  if (T == 0) return false;
  require(k_rows && v_rows, "null pointer");
  offset(layer, start_pos);  // the layer (start_pos is already known to be in range)
  return true;
}

bool KVLayout::check_read(int layer, int start_pos, int n, const void* k_out, const void* v_out) const {
  require(start_pos >= 0 && n >= 0 && start_pos + n <= length_,
          "read of positions " + std::to_string(start_pos) + ".." + std::to_string(start_pos + n - 1) +
              " past length " + std::to_string(length_));
  if (n == 0) return false;
  require(k_out && v_out, "null pointer");
  offset(layer, start_pos);
  return true;
}

void KVLayout::advance(int T) {
  require(T >= 0 && length_ + T <= max_seq_, "advance by " + std::to_string(T) + " from length " +
                                                 std::to_string(length_) + " exceeds max_seq " +
                                                 std::to_string(max_seq_));
  length_ += T;
}

KVCache::KVCache(int n_layers, int max_seq, int n_kv_heads, int head_dim)
    : layout_(n_layers, max_seq, n_kv_heads, head_dim) {
  k_.assign(layout_.elements(), 0.0f);
  v_.assign(layout_.elements(), 0.0f);
}

void KVCache::write(int layer, int start_pos, int T, const float* k_rows, const float* v_rows) {
  if (!layout_.check_write(layer, start_pos, T, k_rows, v_rows)) return;
  const size_t n = static_cast<size_t>(T) * kv_dim() * sizeof(float);
  std::memcpy(k(layer, start_pos), k_rows, n);
  std::memcpy(v(layer, start_pos), v_rows, n);
}

}  // namespace llm
