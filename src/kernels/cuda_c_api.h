/* Plain C interface to the CUDA ops (DESIGN.md D22), built as the shared library
 * llm_cuda_ops only with -DLLM_CUDA=ON. Python tests call it through ctypes and
 * compare each op with the CPU op of the same name in llm_ops (c_api.h).
 *
 * Conventions, as in c_api.h, plus:
 *   - Arguments are HOST arrays. Each call copies its inputs to the current device,
 *     runs the kernel, waits, and copies the output back. That is for testing; the
 *     engine calls the llm::cuda ops with device pointers directly.
 *   - Separate library and ABI version from llm_ops, so the CPU library is unchanged.
 */
#ifndef LLM_CUDA_C_API_H
#define LLM_CUDA_C_API_H

#include <stdint.h>

#define LLM_CUDA_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped whenever a signature or behaviour here changes. */
#define LLM_CUDA_ABI_VERSION 12
LLM_CUDA_API int llm_cuda_abi_version(void);

LLM_CUDA_API const char* llm_cuda_last_error(void);

/* table: [vocab, dim], tokens: [T], out: [T, dim]. Token ids are checked on the host,
 * with the CPU op's message, before anything is copied. */
LLM_CUDA_API int llm_cuda_embed(const float* table, int vocab, int dim, const int32_t* tokens, int T,
                                float* out);

/* x, out: [T, dim], w: [dim]. out may equal x: then the kernel runs in place on the
 * device too. */
LLM_CUDA_API int llm_cuda_rmsnorm(const float* x, const float* w, int T, int dim, float eps, float* out);

/* out[i] = silu(gate[i]) * up[i], n elements. out may equal gate or up: then the kernel
 * writes into that input's device buffer too. */
/* (ABI 9: exp_rn instead of expf, D26 16a.) */
LLM_CUDA_API int llm_cuda_silu_mul(const float* gate, const float* up, int64_t n, float* out);

/* Residual add in place (D26 16b): x[i] += y[i] in fp32, n elements. x is updated on the host.
 * (ABI 10.) */
LLM_CUDA_API int llm_cuda_add_inplace(float* x, const float* y, int64_t n);

/* y = x * W^T: x [T, in], W [out, in], y [T, out]. The CPU op's argument checks and
 * messages (y must not overlap x), run on the host pointers before anything is copied. */
LLM_CUDA_API int llm_cuda_matmul(const float* x, const float* W, int T, int in, int out, float* y);

/* RoPE in place: x [T, n_heads, head_dim] is rotated with cos, sin [T, head_dim]. The CPU
 * op's checks and messages, on the host pointers. cos and sin are copied to the device
 * with x, so the kernel reads exactly the host's bits. */
LLM_CUDA_API int llm_cuda_rope_apply(float* x, int T, int n_heads, int head_dim, const float* cos,
                                     const float* sin);

/* KV cache in GPU memory (opaque handle around llm::DeviceKVCache, D25), with the same
 * functions, rules and messages as llm_kv_cache in c_api.h. write takes HOST rows
 * [T, n_kv_heads*head_dim]: they are checked, copied to a device buffer, then written with
 * the engine's device-to-device copy. read copies filled positions back to the host. */
/* Attention (D25 15): q, out [T, n_heads*head_dim]; k, v [>= start_pos+T, n_kv_heads*head_dim]
 * (only the first start_pos+T rows are copied and read). The CPU op's checks and messages.
 * out may equal q: then the kernel runs in place on the device too. */
LLM_CUDA_API int llm_cuda_attention(const float* q, const float* k, const float* v, int T, int start_pos,
                                    int n_heads, int n_kv_heads, int head_dim, float* out);

/* exp_rn (D25), the softmax's exp: y[i] = exp_rn(x[i]), n elements. */
LLM_CUDA_API int llm_cuda_exp(const float* x, int64_t n, float* y);

/* The exhaustive check of exp_rn over every float with bits in [first_bits, last_bits]
 * (llm::cuda::exp_rn_sweep). Outputs: floats checked, worst error in ULPs of e^x, the bits
 * of the x where it occurred, and the number of results not correctly rounded. */
LLM_CUDA_API int llm_cuda_exp_sweep(uint32_t first_bits, uint32_t last_bits, int64_t* count, double* max_ulp,
                                    uint32_t* worst_bits, int64_t* not_correctly_rounded);

typedef struct llm_cuda_kv_cache llm_cuda_kv_cache;
LLM_CUDA_API int llm_cuda_kv_cache_create(int n_layers, int max_seq, int n_kv_heads, int head_dim,
                                          llm_cuda_kv_cache** out);
LLM_CUDA_API void llm_cuda_kv_cache_destroy(llm_cuda_kv_cache* cache);
LLM_CUDA_API int llm_cuda_kv_cache_write(llm_cuda_kv_cache* cache, int layer, int start_pos, int T,
                                         const float* k, const float* v);
LLM_CUDA_API int llm_cuda_kv_cache_advance(llm_cuda_kv_cache* cache, int T);
LLM_CUDA_API int llm_cuda_kv_cache_length(const llm_cuda_kv_cache* cache); /* -1 for NULL */
LLM_CUDA_API int64_t llm_cuda_kv_cache_bytes(const llm_cuda_kv_cache* cache); /* -1 for NULL */
LLM_CUDA_API int llm_cuda_kv_cache_read(const llm_cuda_kv_cache* cache, int layer, int start_pos, int n,
                                        float* k_out, float* v_out);
/* Attention over one layer of the GPU cache, as the engine will run it: k and v are the
 * cache's own device memory. Needs start_pos + T <= the cache's length. */
LLM_CUDA_API int llm_cuda_kv_cache_attention(const llm_cuda_kv_cache* cache, int layer, const float* q, int T,
                                             int start_pos, int n_heads, float* out);

/* The GPU forward pass (llm::GpuModel, D26 16c), with llm_model's functions and messages
 * (c_api.h). tokens, x and logits are HOST arrays. load reads the model.bin into host
 * memory, uploads it, and frees the host copy. The trace callback has c_api.h's
 * llm_trace_fn signature and is called with host copies of each named value. (ABI 11.) */
typedef void (*llm_cuda_trace_fn)(void* user, const char* name, const float* data, int rows, int cols);
typedef struct llm_cuda_model llm_cuda_model;
LLM_CUDA_API int llm_cuda_model_load(const char* path, int max_seq, llm_cuda_model** out);
LLM_CUDA_API void llm_cuda_model_destroy(llm_cuda_model* model);
LLM_CUDA_API int llm_cuda_model_forward(llm_cuda_model* model, const int32_t* tokens, int T, int start_pos,
                                        int all_positions, float* logits, llm_cuda_trace_fn trace, void* user);
LLM_CUDA_API int llm_cuda_model_run_layer(llm_cuda_model* model, int layer, float* x, int T, int start_pos,
                                          llm_cuda_trace_fn trace, void* user);
LLM_CUDA_API int llm_cuda_model_run_head(llm_cuda_model* model, const float* x, int T, float* logits,
                                         llm_cuda_trace_fn trace, void* user);
LLM_CUDA_API int llm_cuda_model_reset(llm_cuda_model* model);
LLM_CUDA_API int llm_cuda_model_cache_length(const llm_cuda_model* model); /* -1 for NULL */
/* Greedy generation on the GPU model (llm::generate_greedy, the same loop as the CPU's;
 * argmax on the host, D26 16d), with llm_model_generate_greedy's arguments and rules.
 * (ABI 12.) */
LLM_CUDA_API int llm_cuda_model_generate_greedy(llm_cuda_model* model, const int32_t* prompt, int n_prompt,
                                                int max_new, const int32_t* stop_ids, int n_stop,
                                                int32_t* out_tokens, float* out_gaps, int* n_out, int* stopped);

#ifdef __cplusplus
}
#endif

#endif /* LLM_CUDA_C_API_H */
