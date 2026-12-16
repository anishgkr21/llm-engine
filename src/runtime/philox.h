// Philox4x64-10 counter-based random number generator (DESIGN.md D18).
//
// Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3" (SC'11),
// the Random123 library. A block of 4 random 64-bit words is a pure function of a
// 256-bit counter and a 128-bit key: no state is carried between calls. That is why it
// was chosen: sample i of request r depends only on (seed, r, i), not on what else ran
// before it or in the same batch.
//
// Checked bit for bit against Random123's known-answer vectors (tests/test_philox.cpp)
// and against numpy.random.Philox, an independent implementation of the same algorithm
// (tests/python/test_philox.py).
//
// Header-only so a later CUDA sampler can share the exact code.
#pragma once

#include <array>
#include <cstdint>

namespace llm {

using PhiloxCounter = std::array<uint64_t, 4>;
using PhiloxKey = std::array<uint64_t, 2>;

namespace philox_detail {

// Round multipliers and key-schedule constants from Random123 (philox.h).
// W0 is the golden ratio and W1 is sqrt(3) - 1, as 64-bit fractions.
constexpr uint64_t kM0 = 0xD2E7470EE14C6C93ULL;
constexpr uint64_t kM1 = 0xCA5A826395121157ULL;
constexpr uint64_t kW0 = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kW1 = 0xBB67AE8584CAA73BULL;
constexpr int kRounds = 10;

// Full 128-bit product a * b split into high and low 64-bit halves, from 32-bit
// pieces. Used where the compiler has no 128-bit integer (MSVC); tested against the
// __int128 path on every build that has both.
inline void mulhilo64_portable(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo) {
  const uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
  const uint64_t b_lo = b & 0xFFFFFFFFULL, b_hi = b >> 32;
  const uint64_t ll = a_lo * b_lo;
  const uint64_t lh = a_lo * b_hi;
  const uint64_t hl = a_hi * b_lo;
  const uint64_t hh = a_hi * b_hi;
  // Middle column: carries from the low half plus the low 32 bits of both cross terms.
  // Each term is < 2^32, so the sum is < 3 * 2^32 and cannot overflow.
  const uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFULL) + (hl & 0xFFFFFFFFULL);
  *lo = (mid << 32) | (ll & 0xFFFFFFFFULL);
  *hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
}

inline void mulhilo64(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo) {
#if defined(__SIZEOF_INT128__)
  __extension__ typedef unsigned __int128 u128;  // __extension__: no -Wpedantic warning
  const u128 p = static_cast<u128>(a) * b;
  *hi = static_cast<uint64_t>(p >> 64);
  *lo = static_cast<uint64_t>(p);
#else
  mulhilo64_portable(a, b, hi, lo);
#endif
}

}  // namespace philox_detail

// One Philox4x64-10 block: 4 random words for (counter, key).
inline std::array<uint64_t, 4> philox4x64(PhiloxCounter c, PhiloxKey k) {
  using namespace philox_detail;
  for (int r = 0; r < kRounds; ++r) {
    if (r > 0) {  // key schedule: bump the key before every round but the first
      k[0] += kW0;
      k[1] += kW1;
    }
    uint64_t hi0, lo0, hi1, lo1;
    mulhilo64(kM0, c[0], &hi0, &lo0);
    mulhilo64(kM1, c[2], &hi1, &lo1);
    c = {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
  }
  return c;
}

// A uniform double in [0, 1) from the top 53 bits of x: every multiple of 2^-53 in
// [0, 1) is equally likely. The same conversion numpy uses for random().
inline double unit_double(uint64_t x) {
  return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);  // 2^-53
}

// The uniform draw used by the sampler: draw number `step` of stream `stream` under
// `seed`. Key = {seed, 0}, counter = {step, stream, 0, 0}; only word 0 of the block
// is used. Different (stream, step) pairs give different counters, so draws never
// overlap, whatever order they are made in.
inline double philox_uniform(uint64_t seed, uint64_t stream, uint64_t step) {
  return unit_double(philox4x64({step, stream, 0, 0}, {seed, 0})[0]);
}

}  // namespace llm
