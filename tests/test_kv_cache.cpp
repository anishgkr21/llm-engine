// Unit tests for llm::KVCache (DESIGN.md D14).
#include <cstring>
#include <stdexcept>
#include <vector>

#include "runtime/kv_cache.h"
#include "test_framework.h"

namespace {

template <typename F>
bool throws_invalid_argument(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

TEST(kv_cache_size_for_llama32_1b) {
  // 16 layers x 2048 positions x 8 heads x 64 dims x 4 bytes = 64 MiB each for K and V.
  llm::KVCache c(16, 2048, 8, 64);
  CHECK(c.kv_dim() == 512);
  CHECK(c.bytes() == 2ull * 16 * 2048 * 8 * 64 * 4);
  CHECK(c.bytes() == 128ull << 20);
  CHECK(c.length() == 0);
}

TEST(kv_cache_layout_is_layer_pos_head_dim) {
  llm::KVCache c(3, 10, 2, 4);  // kv_dim 8
  CHECK(c.k(0, 1) - c.k(0, 0) == 8);        // next position: one kv_dim row
  CHECK(c.k(1, 0) - c.k(0, 0) == 10 * 8);   // next layer: max_seq rows
  CHECK(c.v(2, 9) - c.v(0, 0) == (2 * 10 + 9) * 8);
}

TEST(kv_cache_prefill_then_decode_writes_in_order) {
  llm::KVCache c(2, 8, 1, 2);  // kv_dim 2
  // Prefill 3 positions in both layers, then advance once.
  const float k3[6] = {1, 2, 3, 4, 5, 6}, v3[6] = {-1, -2, -3, -4, -5, -6};
  c.write(0, 0, 3, k3, v3);
  c.write(1, 0, 3, v3, k3);
  c.advance(3);
  // One decode step at position 3.
  const float k1[2] = {7, 8}, v1[2] = {-7, -8};
  c.write(0, 3, 1, k1, v1);
  c.write(1, 3, 1, v1, k1);
  c.advance(1);
  CHECK(c.length() == 4);
  CHECK(std::memcmp(c.k(0, 0), k3, sizeof k3) == 0 && std::memcmp(c.k(0, 3), k1, sizeof k1) == 0);
  CHECK(std::memcmp(c.v(1, 0), k3, sizeof k3) == 0 && std::memcmp(c.v(1, 3), k1, sizeof k1) == 0);
}

TEST(kv_cache_rejects_gaps_and_overflow) {
  llm::KVCache c(1, 4, 1, 2);
  const float r[8] = {};
  CHECK(throws_invalid_argument([&] { c.write(0, 1, 1, r, r); }));  // gap: length is 0
  c.write(0, 0, 3, r, r);
  c.advance(3);
  CHECK(throws_invalid_argument([&] { c.write(0, 2, 1, r, r); }));  // rewriting the past
  CHECK(throws_invalid_argument([&] { c.write(0, 3, 2, r, r); }));  // 3 + 2 > max_seq 4
  CHECK(throws_invalid_argument([&] { c.advance(2); }));
  CHECK(throws_invalid_argument([&] { c.write(1, 3, 1, r, r); }));  // no layer 1
  c.clear();
  CHECK(c.length() == 0);
}
