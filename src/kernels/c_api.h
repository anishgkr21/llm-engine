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
#define LLM_ABI_VERSION 10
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

/* CPU reference model (llm::CpuModel over a loaded model.bin, DESIGN.md D10).
 * forward: tokens [T] at positions start_pos..start_pos+T-1 (start_pos must equal
 *   the cache length); logits [T, vocab] if all_positions else [1, vocab]; logits may
 *   be NULL. trace, if not NULL, is called with every intermediate value (names as in
 *   tests/python/hf_reference.py); data is [rows, cols] and valid only during the call.
 * run_layer: one decoder layer in place on x [T, dim]; writes that layer's K/V but does
 *   not advance the cache. run_head: final norm + lm_head, x [T, dim] -> logits [T, vocab].
 *   Both exist for the isolated-mode tests. */
typedef struct llm_model llm_model;
typedef void (*llm_trace_fn)(void* user, const char* name, const float* data, int rows, int cols);
LLM_API int llm_model_load(const char* path, int max_seq, llm_model** out);
LLM_API void llm_model_destroy(llm_model* model);
LLM_API int llm_model_forward(llm_model* model, const int32_t* tokens, int T, int start_pos,
                              int all_positions, float* logits, llm_trace_fn trace, void* user);
LLM_API int llm_model_run_layer(llm_model* model, int layer, float* x, int T, int start_pos,
                                llm_trace_fn trace, void* user);
LLM_API int llm_model_run_head(llm_model* model, const float* x, int T, float* logits,
                               llm_trace_fn trace, void* user);
LLM_API int llm_model_reset(llm_model* model);
LLM_API int llm_model_cache_length(const llm_model* model); /* -1 for NULL */
/* Greedy generation (llm::generate_greedy): starts a new sequence from prompt [n_prompt],
 * generates up to max_new tokens, stopping after any of stop_ids [n_stop]. Writes the
 * generated tokens and each step's top-2 logit gap (out_tokens, out_gaps: room for
 * max_new each), their count to *n_out, and 1/0 to *stopped. */
LLM_API int llm_model_generate_greedy(llm_model* model, const int32_t* prompt, int n_prompt,
                                      int max_new, const int32_t* stop_ids, int n_stop,
                                      int32_t* out_tokens, float* out_gaps, int* n_out,
                                      int* stopped);
/* Sampled generation (llm::generate_sample): as generate_greedy, with the sampling
 * settings, seed and stream. Writes each step's token, its filtered probability and the
 * number of kept tokens (out_tokens, out_probs, out_kept: room for max_new each). */
LLM_API int llm_model_generate_sample(llm_model* model, const int32_t* prompt, int n_prompt,
                                      int max_new, const int32_t* stop_ids, int n_stop,
                                      float temperature, int top_k, double top_p, uint64_t seed,
                                      uint64_t stream, int32_t* out_tokens, double* out_probs,
                                      int32_t* out_kept, int* n_out, int* stopped);

/* Tokenizer (llm::Tokenizer over tokenizer.bin, DESIGN.md D16). Decoding only.
 * decode: writes the concatenated bytes of ids[0..n) to buf (no terminating NUL) and
 *   sets *len to their count. With buf NULL, only *len is set. It is an error if buf is
 *   not NULL and cap < *len.
 * stream_decode: runs llm::StreamDecoder over ids: chunk i (0 <= i < n) is what
 *   push(ids[i]) returned, chunk n is flush(). Chunks are written back to back into buf
 *   (cap as for decode) and chunk_lens[0..n] gets their lengths. */
typedef struct llm_tokenizer llm_tokenizer;
LLM_API int llm_tokenizer_load(const char* path, llm_tokenizer** out);
LLM_API void llm_tokenizer_destroy(llm_tokenizer* tok);
LLM_API int llm_tokenizer_n_tokens(const llm_tokenizer* tok); /* -1 for NULL */
LLM_API int llm_tokenizer_decode(const llm_tokenizer* tok, const int32_t* ids, int n,
                                 int skip_special, char* buf, int64_t cap, int64_t* len);
LLM_API int llm_tokenizer_stream_decode(const llm_tokenizer* tok, const int32_t* ids, int n,
                                        int skip_special, char* buf, int64_t cap,
                                        int64_t* chunk_lens);

/* OpenMP threads used by parallel ops. max_threads is 1 without OpenMP. */
LLM_API int llm_set_num_threads(int n);
LLM_API int llm_get_max_threads(void);

/* Philox4x64-10 random numbers (src/runtime/philox.h, DESIGN.md D18).
 * philox4x64: out[0..4) = one block for counter[0..4) and key[0..2).
 * philox_uniform: out[i] = llm::philox_uniform(seed, stream, step0 + i) for i in [0, n). */
LLM_API int llm_philox4x64(const uint64_t* counter, const uint64_t* key, uint64_t* out);
LLM_API int llm_philox_uniform(uint64_t seed, uint64_t stream, uint64_t step0, int64_t n,
                               double* out);

/* Sampling filters (llm::apply_temperature, llm::filter_logits, DESIGN.md D18).
 * apply_temperature: out[i] = logits[i] / temperature in fp32 (out may equal logits).
 * filter_logits: temperature, then top-k (top_k <= 0: off), then top-p (top_p == 1: off)
 *   over logits [n]. Writes the kept tokens, most likely first, to out_ids and their
 *   probabilities (over the kept set, in double) to out_probs, and their count to
 *   *n_kept. out_ids and out_probs need room for n. */
LLM_API int llm_apply_temperature(const float* logits, int n, float temperature, float* out);
LLM_API int llm_filter_logits(const float* logits, int n, float temperature, int top_k, double top_p,
                              int32_t* out_ids, double* out_probs, int* n_kept);

/* Sampler (llm::sample_token, DESIGN.md D18). Filters logits [n] once, then writes
 * out[i] = the token drawn with Philox draw (seed, stream, step0 + i) for i in [0, count):
 * exactly what count separate sample_token calls would return. temperature 0: argmax. */
LLM_API int llm_sample(const float* logits, int n, float temperature, int top_k, double top_p,
                       uint64_t seed, uint64_t stream, uint64_t step0, int64_t count, int32_t* out);

#ifdef __cplusplus
}
#endif

#endif /* LLM_C_API_H */
