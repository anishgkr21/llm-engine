/* Plain C interface to the CPU ops (DESIGN.md D13), built as the shared library
 * llm_ops. Python tests call it through ctypes; the CUDA kernels will expose the
 * same functions so they can be checked against these.
 *
 * Conventions:
 *   - fp32 arrays are row-major and contiguous; shapes are documented per function.
 *   - Every op returns 0 on success and nonzero on error. Then llm_last_error()
 *     returns a message, valid until the next call on the same thread.
 *   - No C++ exception ever crosses this boundary.
 */
#ifndef LLM_C_API_H
#define LLM_C_API_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(LLM_OPS_BUILD)
#    define LLM_API __declspec(dllexport)
#  else
#    define LLM_API __declspec(dllimport)
#  endif
#else
#  define LLM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped whenever a signature or behaviour here changes. */
#define LLM_ABI_VERSION 1
LLM_API int llm_abi_version(void);

LLM_API const char* llm_last_error(void);

/* table: [vocab, dim], tokens: [T], out: [T, dim]. */
LLM_API int llm_embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out);

/* x, out: [T, dim] (out may equal x), w: [dim]. */
LLM_API int llm_rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out);

#ifdef __cplusplus
}
#endif

#endif /* LLM_C_API_H */
