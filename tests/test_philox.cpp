// Unit tests for the Philox4x64-10 generator (DESIGN.md D18). The comparison with
// numpy.random.Philox and the uniformity test are tests/python/test_philox.py.
#include <array>
#include <cstdint>
#include <random>
#include <set>

#include "runtime/philox.h"
#include "test_framework.h"

namespace {

constexpr uint64_t kAllOnes = ~0ULL;

bool block_equals(const std::array<uint64_t, 4>& got, const std::array<uint64_t, 4>& want) {
  return got == want;
}

}  // namespace

// Known-answer vectors for philox4x64 with 10 rounds, as published in Random123's
// kat_vectors file. Each was also checked against numpy.random.Philox before being
// copied here.
TEST(philox_random123_known_answers) {
  CHECK(block_equals(llm::philox4x64({0, 0, 0, 0}, {0, 0}),
                     {0x16554d9eca36314cULL, 0xdb20fe9d672d0fdcULL, 0xd7e772cee186176bULL,
                      0x7e68b68aec7ba23bULL}));
  CHECK(block_equals(llm::philox4x64({kAllOnes, kAllOnes, kAllOnes, kAllOnes}, {kAllOnes, kAllOnes}),
                     {0x87b092c3013fe90bULL, 0x438c3c67be8d0224ULL, 0x9cc7d7c69cd777b6ULL,
                      0xa09caebf594f0ba0ULL}));
  // Digits of pi.
  CHECK(block_equals(llm::philox4x64({0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL,
                                      0xa4093822299f31d0ULL, 0x082efa98ec4e6c89ULL},
                                     {0x452821e638d01377ULL, 0xbe5466cf34e90c6cULL}),
                     {0xa528f45403e61d95ULL, 0x38c72dbd566e9788ULL, 0xa5a1610e72fd18b5ULL,
                      0x57bd43b5e52b7fe6ULL}));
}

TEST(philox_portable_multiply_matches_native) {
  uint64_t hi, lo;
  llm::philox_detail::mulhilo64_portable(kAllOnes, kAllOnes, &hi, &lo);
  CHECK(hi == kAllOnes - 1 && lo == 1);  // (2^64 - 1)^2 = 2^128 - 2^65 + 1
  llm::philox_detail::mulhilo64_portable(0, kAllOnes, &hi, &lo);
  CHECK(hi == 0 && lo == 0);
  llm::philox_detail::mulhilo64_portable(1ULL << 32, 1ULL << 32, &hi, &lo);
  CHECK(hi == 1 && lo == 0);
#if defined(__SIZEOF_INT128__)
  std::mt19937_64 gen(1);
  int mismatches = 0;
  for (int i = 0; i < 100000; ++i) {
    const uint64_t a = gen(), b = gen();
    uint64_t h1, l1, h2, l2;
    llm::philox_detail::mulhilo64_portable(a, b, &h1, &l1);
    llm::philox_detail::mulhilo64(a, b, &h2, &l2);
    mismatches += (h1 != h2 || l1 != l2);
  }
  CHECK(mismatches == 0);
#endif
}

TEST(philox_unit_double_range_and_resolution) {
  CHECK(llm::unit_double(0) == 0.0);
  CHECK(llm::unit_double(kAllOnes) == 1.0 - 1.0 / 9007199254740992.0);  // largest value < 1
  CHECK(llm::unit_double(kAllOnes) < 1.0);
  CHECK(llm::unit_double(1ULL << 11) == 1.0 / 9007199254740992.0);    // one step of 2^-53
  CHECK(llm::unit_double((1ULL << 11) - 1) == 0.0);                    // low 11 bits ignored
  CHECK(llm::unit_double(1ULL << 63) == 0.5);
}

TEST(philox_uniform_is_a_pure_function_of_its_inputs) {
  // Same inputs, same value, in any order.
  const double a = llm::philox_uniform(42, 7, 3);
  for (uint64_t s = 0; s < 10; ++s) llm::philox_uniform(42, 7, s);
  CHECK(llm::philox_uniform(42, 7, 3) == a);
  // It is word 0 of the documented block.
  CHECK(a == llm::unit_double(llm::philox4x64({3, 7, 0, 0}, {42, 0})[0]));
  // Changing any input changes the value (no collisions in a small grid).
  std::set<double> seen;
  for (uint64_t seed = 0; seed < 4; ++seed)
    for (uint64_t stream = 0; stream < 4; ++stream)
      for (uint64_t step = 0; step < 64; ++step) seen.insert(llm::philox_uniform(seed, stream, step));
  CHECK(seen.size() == 4u * 4u * 64u);
}
