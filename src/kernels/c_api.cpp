#include "kernels/c_api.h"

#include <cstring>
#include <exception>

#include "kernels/cpu_ops.h"

namespace {

// A plain char buffer, NOT std::string: a thread_local with a destructor in a
// DLL that statically links the MinGW runtime crashes the host process at exit
// (the destructor runs after the runtime it needs is gone). A char array has no
// destructor, so nothing runs at exit. Messages are truncated to fit.
thread_local char g_last_error[1024];

void set_error(const char* msg) {
  std::strncpy(g_last_error, msg, sizeof g_last_error - 1);
  g_last_error[sizeof g_last_error - 1] = '\0';
}

// Runs f, turning any C++ exception into an error code plus a stored message.
// Exceptions must never unwind into C or Python callers.
template <typename F>
int guarded(F&& f) {
  try {
    f();
    g_last_error[0] = '\0';
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return 1;
  } catch (...) {
    set_error("unknown C++ exception");
    return 2;
  }
}

}  // namespace

extern "C" {

int llm_abi_version(void) { return LLM_ABI_VERSION; }

const char* llm_last_error(void) { return g_last_error; }

int llm_embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out) {
  return guarded([&] { llm::cpu::embed(table, vocab, dim, tokens, T, out); });
}

int llm_rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out) {
  return guarded([&] { llm::cpu::rmsnorm(x, w, T, dim, eps, out); });
}

}  // extern "C"
