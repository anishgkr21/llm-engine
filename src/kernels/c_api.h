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
#define LLM_ABI_VERSION 2
LLM_API int llm_abi_version(void);

LLM_API const char* llm_last_error(void);

/* table: [vocab, dim], tokens: [T], out: [T, dim]. */
LLM_API int llm_embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out);

/* x, out: [T, dim] (out may equal x), w: [dim]. */
LLM_API int llm_rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out);

/* x: [T, in], W: [out, in], y: [T, out]; y must not overlap x. */
LLM_API int llm_matmul(const float* x, const float* W, int T, int in, int out, float* y);

/* out[i] = silu(gate[i]) * up[i], n elements; out may equal gate or up. */
LLM_API int llm_silu_mul(const float* gate, const float* up, int64_t n, float* out);

/* OpenMP threads used by parallel ops. max_threads is 1 without OpenMP. */
LLM_API int llm_set_num_threads(int n);
LLM_API int llm_get_max_threads(void);

#ifdef __cplusplus
}
#endif

#endif /* LLM_C_API_H */
