// Checks the platform assumptions the weight format depends on (DESIGN.md D6).
// If these fail, model.bin cannot be read by copying raw bytes.
#include <cstdint>
#include <cstring>
#include <limits>

#include "test_framework.h"

// Compile-time: floats must be 32-bit IEEE-754, or raw f32 bytes are meaningless.
static_assert(sizeof(float) == 4, "float must be 32 bits");
static_assert(std::numeric_limits<float>::is_iec559, "float must be IEEE-754");

TEST(host_is_little_endian) {
  const std::uint32_t one = 1;
  unsigned char first_byte = 0;
  std::memcpy(&first_byte, &one, 1);
  CHECK(first_byte == 1);  // little-endian stores the low byte first
}

TEST(float_bit_pattern_matches_ieee754) {
  // 1.0f in IEEE-754 single precision is 0x3F800000.
  const float x = 1.0f;
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof bits);
  CHECK(bits == 0x3F800000u);
}
