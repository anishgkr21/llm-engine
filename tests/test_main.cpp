// Runs every registered TEST. Optional argument: only run tests whose name
// contains that substring, e.g. `run_tests loader`.
// Exit code is 0 only if every test that ran passed.
#include <cstdio>
#include <cstring>

#include "test_framework.h"

int main(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : nullptr;
  int ran = 0;
  int failed = 0;

  for (const test::Case& c : test::registry()) {
    if (filter && std::strstr(c.name, filter) == nullptr) continue;
    const int failures_before = test::failure_count();
    c.fn();
    const bool ok = test::failure_count() == failures_before;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", c.name);
    ++ran;
    if (!ok) ++failed;
  }

  std::printf("%d test(s) run, %d failed\n", ran, failed);
  if (ran == 0) {
    std::printf("no tests matched\n");
    return 1;
  }
  return failed == 0 ? 0 : 1;
}
