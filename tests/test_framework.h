// Minimal unit-test harness (DESIGN.md D8).
//
// Usage:
//   TEST(my_test) { CHECK(1 + 1 == 2); }
//
// Each TEST registers itself in a global list at static-initialization time;
// test_main.cpp runs them all. CHECK records a failure and keeps going, so one
// run reports every broken check in a test, not just the first.
#pragma once

#include <cstdio>
#include <vector>

namespace test {

struct Case {
  const char* name;
  void (*fn)();
};

// Function-local statics: safe to use from other translation units' static
// initializers (avoids the "static initialization order fiasco").
inline std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}

inline int& failure_count() {
  static int count = 0;
  return count;
}

struct Registrar {
  Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

}  // namespace test

#define TEST(name)                                          \
  static void name();                                       \
  static test::Registrar name##_registrar(#name, name);     \
  static void name()

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "    CHECK failed: %s  (%s:%d)\n", #cond,       \
                   __FILE__, __LINE__);                                    \
      ++test::failure_count();                                             \
    }                                                                      \
  } while (0)
