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
#define LLM_ABI_VERSION 4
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

/* RoPE. scaling_type: 0 = none, 1 = llama3 (the factor/low/high/orig_max_pos
 * arguments are ignored for 0). inv_freq: [head_dim/2]. cos, sin: [T, head_dim].
 * x: [T, n_heads, head_dim], rotated in place. */
LLM_API int llm_rope_inv_freq(int head_dim, float theta, int scaling_type, float factor,
                              float low_freq_factor, float high_freq_factor, int orig_max_pos,
                              float* inv_freq);
LLM_API int llm_rope_cos_sin(const float* inv_freq, int head_dim, int start_pos, int T, float* cos,
                             float* sin);
LLM_API int llm_rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos,
                           const float* sin);

/* Causal grouped-query attention. q, out: [T, n_heads, head_dim] (out may equal q);
 * k, v: [>= start_pos+T, n_kv_heads, head_dim], row i = position i. */
LLM_API int llm_attention(const float* q, const float* k, const float* v, int T, int start_pos,
                          int n_heads, int n_kv_heads, int head_dim, float* out);

/* KV cache (opaque handle around llm::KVCache). k/v rows: [T, n_kv_heads*head_dim].
 * write requires start_pos == length; advance(T) after every layer has written.
 * read copies positions start_pos..start_pos+n-1 of one layer (must be < length). */
typedef struct llm_kv_cache llm_kv_cache;
LLM_API int llm_kv_cache_create(int n_layers, int max_seq, int n_kv_heads, int head_dim,
                                llm_kv_cache** out);
LLM_API void llm_kv_cache_destroy(llm_kv_cache* cache);
LLM_API int llm_kv_cache_write(llm_kv_cache* cache, int layer, int start_pos, int T, const float* k,
                               const float* v);
LLM_API int llm_kv_cache_advance(llm_kv_cache* cache, int T);
LLM_API int llm_kv_cache_length(const llm_kv_cache* cache);
LLM_API int64_t llm_kv_cache_bytes(const llm_kv_cache* cache);
LLM_API int llm_kv_cache_read(const llm_kv_cache* cache, int layer, int start_pos, int n,
                              float* k_out, float* v_out);

/* OpenMP threads used by parallel ops. max_threads is 1 without OpenMP. */
LLM_API int llm_set_num_threads(int n);
LLM_API int llm_get_max_threads(void);

#ifdef __cplusplus
}
#endif

#endif /* LLM_C_API_H */
