# DESIGN.md

A running log of major decisions and the tradeoff behind each one. Newest decisions are added at the end of each section; superseded decisions are marked, not deleted.

## Phase 1 decisions

### D1. Target model: Llama 3.2 1B (base)
- **Choice:** `meta-llama/Llama-3.2-1B` (base, not Instruct). Fallback: TinyLlama 1.1B.
- **Why:** The base model is the standard choice for the Phase 5 perplexity eval, and logit tests are simpler without a chat template.
- **Tradeoff:** Its free-form output is less polished than Instruct's for demos. The weight format handles both models, so we could switch later.
- **Status (2026-12-14):** Llama 3.2 access granted. Converted and tested at revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`. The checkpoint is bf16 and stores no `lm_head` (tied). TinyLlama stays in the test suite as a second, untied model.
- **Status (2026-12-13):** Llama 3.2 access is pending. Until it arrives we build and test on `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`). It differs from Llama 3.2 in ways the format already covers: 22 layers, 4 KV heads, MLP width 5632, 32k vocab, untied `lm_head`, rope_theta 10000, and no RoPE scaling.

### D2. Precision: fp32 first, fp16 before benchmarking
- **Choice:** Phase 1 stores weights in fp32 and computes in fp32. A separate later commit adds fp16 weights with fp32 accumulation, before the Phase 2 benchmarks.
- **Why:** Comparing an fp32 implementation with HF in fp32 allows a tight tolerance (around 1e-4), so any mismatch is a real bug rather than rounding noise. Converting bf16 to fp32 is exact: a bf16 value is the top 16 bits of an fp32 value.
- **Tradeoff:** fp32 doubles memory (4.94 GB of weights vs 2.47 GB) and the bytes read per token, so fp32 speed numbers mean nothing.
- **Amended 2026-12-22 (D27):** the first Phase 2 benchmarks run in **fp32**, as the baseline every later change is measured against. fp16 weights become a later step with their own accuracy check and their own benchmark. fp32 speed numbers are not meaningless as a baseline: they fix bytes per token at 4.94 GB, so the bandwidth analysis and the quantization comparison (Phase 5) start from a known point. The T4 has no native bf16 math, so fp16 is the realistic low-precision format there. bf16 to fp16 can lose precision on very small weights; we will measure the effect, not assume it.

### D3. Tokenizer: decoding in C++, encoding in Python for Phase 1
- **Choice:** The converter also writes a `tokenizer.bin` (spec to be written when it is implemented). Phase 1 C++ only *decodes* token ids to text. Prompts are *encoded* in Python with the HF tokenizer inside tests. A C++ encoder, tested against HF's tokenizer, must land before Phase 4 (the server).
- **Why:** Decoding is a table lookup. Encoding Llama 3's byte-level BPE (128k vocab, regex pre-splitting) is a project of its own and is not needed to prove the forward pass correct.
- **Tradeoff:** Until Phase 4 the engine cannot take raw text on its own.

### D4. CPU reference implementation before CUDA
- **Choice:** Write the forward pass in plain C++ on the CPU first. CUDA kernels come after it and are tested against both the CPU implementation and HF.
- **Why:** Getting the model math right (RoPE convention, GQA head mapping, llama3 RoPE scaling, tied embeddings) is separate from getting GPU kernels right. The CPU version is simple enough to check line by line. Later it gives each CUDA kernel a per-kernel reference that runs without PyTorch.
- **Tradeoff:** It is extra code. A CPU decode step will be slow, so CPU tests use short prompts.

### D5. Offline weight conversion instead of reading safetensors directly
- **Choice:** `tools/convert.py` turns HF safetensors and `config.json` into our own `model.bin` (format below).
- **Why:** The C++ side needs no JSON parser. Dtype conversion is done once, in numpy, where it is easy to check. Phase 5 needs packed INT4 weights plus scales, which safetensors has no standard way to describe in our layout.
- **Tradeoff:** It adds a conversion step and one more file to maintain, and the converter needs its own test.

### D6. Weight file format, version 1

All integers and floats are **little-endian**. Floats are IEEE-754.

The file has three parts:
```
[ fixed header: 92 bytes ][ tensor table: variable ][ zero padding to 4096 ][ data section ]
                                                                            ^ data_offset
```

**Fixed header**

| Offset | Size | Type | Field | Llama 3.2 1B |
|---|---|---|---|---|
| 0 | 8 | char[8] | magic | `"LLMENG\0\0"` |
| 8 | 4 | u32 | version | 1 |
| 12 | 4 | u32 | reserved | 0 |
| 16 | 8 | u64 | data_offset (from file start; multiple of 4096) | 12288 |
| 24 | 4 | i32 | dim | 2048 |
| 28 | 4 | i32 | n_layers | 16 |
| 32 | 4 | i32 | n_heads | 32 |
| 36 | 4 | i32 | n_kv_heads | 8 |
| 40 | 4 | i32 | head_dim | 64 |
| 44 | 4 | i32 | hidden_dim | 8192 |
| 48 | 4 | i32 | vocab_size | 128256 |
| 52 | 4 | i32 | max_seq_len (HF value; the runtime chooses its own limit) | 131072 |
| 56 | 4 | f32 | norm_eps | 1e-5 |
| 60 | 4 | f32 | rope_theta | 500000.0 |
| 64 | 4 | i32 | rope_scaling_type (0 = none, 1 = llama3) | 1 |
| 68 | 4 | f32 | rope_factor | 32.0 |
| 72 | 4 | f32 | rope_low_freq_factor | 1.0 |
| 76 | 4 | f32 | rope_high_freq_factor | 4.0 |
| 80 | 4 | i32 | rope_orig_max_pos | 8192 |
| 84 | 4 | i32 | tied_embeddings (1 = no lm_head tensor; reuse embed_tokens) | 1 |
| 88 | 4 | u32 | n_tensors | 146 |

When `rope_scaling_type` is 0, the four fields after it (`rope_factor` through `rope_orig_max_pos`) are written as 0 and readers ignore them. Float fields hold the f32-rounded value: `norm_eps` = 1e-5 is stored as 9.99999975e-06. This matches HF, which adds eps to an fp32 tensor and so effectively uses it as f32 too.

Readers read each field from its fixed offset with `memcpy`. They never cast the raw bytes to a struct, so compiler struct padding cannot change the layout.

**Tensor table.** It starts at byte 92 and holds `n_tensors` variable-length entries back to back:
```
u16  name_len
char name[name_len]    UTF-8, no terminator. HF names unchanged, e.g. model.layers.0.self_attn.q_proj.weight
u32  dtype             0 = f32, 1 = f16, 2 = bf16 (3+ reserved for quantized types)
u32  ndim
u64  shape[ndim]       outermost dimension first
u64  offset            bytes from data_offset (NOT from file start); multiple of 256
u64  nbytes            == product(shape) * sizeof(dtype)
```

**Data section.** It holds raw tensor bytes in table order: `embed_tokens`, then layers 0..n_layers-1 (input_layernorm, q, k, v, o, post_attention_layernorm, gate, up, down), then `model.norm`, then `lm_head.weight` only if `tied_embeddings == 0`. Each tensor starts at a multiple of 256 bytes, and gaps are zero-filled. Tensors are row-major: element `[r][c]` of a `[rows, cols]` tensor is at `offset + (r*cols + c) * sizeof(dtype)`. Linear weights keep HF's `[out_features, in_features]` layout. Q/K are **not** permuted: RoPE uses HF's rotate_half convention (dimension d pairs with dimension d + head_dim/2 within each head).

**Llama 3.2 1B in fp32:** 146 tensors, 1,235,814,400 parameters, data section 4,943,257,600 bytes, data_offset 12,288, file 4,943,269,888 bytes (confirmed by `tools/convert.py`; the header's RoPE-scaling and tied fields are checked at their raw byte offsets in `test_roundtrip_real_model`).
**TinyLlama 1.1B in fp32:** 201 tensors, 1,100,048,384 parameters, data_offset 16,384, file 4,400,209,920 bytes (confirmed by `tools/convert.py` and `tools/llmbin.py`).

| Tensor | Shape | Bytes (fp32) |
|---|---|---|
| model.embed_tokens.weight | [128256, 2048] | 1,050,673,152 |
| per layer: input_layernorm / post_attention_layernorm | [2048] | 8,192 each |
| per layer: q_proj, o_proj | [2048, 2048] | 16,777,216 each |
| per layer: k_proj, v_proj | [512, 2048] | 4,194,304 each |
| per layer: gate_proj, up_proj | [8192, 2048] | 67,108,864 each |
| per layer: down_proj | [2048, 8192] | 67,108,864 |
| model.norm.weight | [2048] | 8,192 |

**Why these choices**
- *u64 offsets and sizes:* the fp32 data section is 4.94 GB, which is more than a u32 can address (4.29 GB).
- *Offsets relative to data_offset:* if the data section is loaded at any base address, host or device, a tensor's pointer is `base + offset`. No fix-ups are needed.
- *256-byte tensor alignment:* any vectorized load (CPU SIMD or GPU 128-bit) is aligned. Llama's tensor sizes are already multiples of 256, so the padding is currently zero. The rule exists for the quantized formats.
- *data_offset a multiple of 4096:* if the file is memory-mapped, the data section starts on a page boundary. That keeps the 256-byte alignment true in memory.
- *Fixed config struct instead of JSON:* simple to read in C++. Any layout change bumps `version`, and readers reject versions they don't know.

**Validation the loader must do before using any data:** magic and version match; `nbytes == product(shape) * dtype_size`; `offset % 256 == 0`; `offset + nbytes <= file_size - data_offset`; no two tensors overlap; every expected tensor is present with the shape implied by the config; no unexpected tensors; `lm_head.weight` is present if and only if `tied_embeddings == 0`. Any failure stops with an error naming the tensor and the expected vs actual value.

### D7. Loader: host memory first, GPU upload added later
- **Choice:** The loader reads the data section into **one host buffer** with 4096-byte alignment and exposes CPU pointers (`host_base + offset`). It uses plain file reads; memory-mapping is deferred. GPU upload is a separate step, added when the CUDA work starts: one `cudaMalloc` the size of the data section, filled by streaming 64 MB chunks through a reusable pinned host buffer. Device pointers are `device_base + offset`, the same offsets.
- **Why:** The CPU reference (D4) needs host pointers. Plain reads use one code path on Windows and Linux, which makes them easy to debug.
- **Tradeoff:** Reading copies 4.94 GB into RAM and takes seconds. mmap would avoid the copy and load pages lazily, but needs two platform backends (POSIX `mmap`, Win32 `MapViewOfFile`). Every pointer is `base + offset`, so switching to mmap later only changes how `base` is obtained. Chunked upload avoids pinning 5 GB of host RAM, which can fail or degrade a Kaggle VM.
- **Implementation (`src/model/weights.{h,cpp}`):** `WeightFile::load` runs every D6 check before reading any tensor data. It then reads the data section in 64 MB chunks into a buffer over-allocated by 4096 bytes and aligned inside it. The buffer is left uninitialized, so the CPU never zeroes 5 GB first. `weights()` returns `ModelWeights`, a struct of `const float*` with one `LayerWeights` per layer, and refuses anything but f32 (D2). When tied, `lm_head` is the same pointer as `embed`. The forward pass never looks up tensors by string.
- **Superseded in part by D22 (2026-12-19):** the GPU upload is a plain `cudaMemcpy` from this host buffer in 64 MB chunks, not a copy through a pinned staging buffer. The single device allocation and the `device_base + offset` pointers stand as planned.
- **Verification:** `tests/dump_weights.cpp` prints, for every field of `ModelWeights`, a position-weighted checksum (sum of `u32_bits[i] * (i+1)` mod 2^64, so it changes if any value changes or moves) and the first values. `tests/python/test_loader.py` recomputes them with numpy straight from the file, on synthetic files and both real models. Every corruption case runs against both readers (`llmbin.py` and C++), so they cannot drift apart. Loading the 4.94 GB Llama file needs about 5 GB of free RAM.

### D8. Build and tests
- **Choice:** CMake, C++17, with warnings enabled. CUDA is **not** enabled in the build until the first CUDA code lands (D4). C++ unit tests use a tiny in-house harness (`tests/test_framework.h`) registered with CTest. Python tests run with pytest from a project `.venv` with pinned packages (`requirements.txt`).
- **Why:** The build should only contain code paths we can build and test. The harness avoids a third-party dependency for a few dozen tests.
- **Tradeoff:** The harness has no fixtures or parametrized tests. If we end up needing them, we switch to GoogleTest.
- **Status (2026-12-18):** CMake 4.5.1 and Ninja 1.13.2 are pinned in `requirements.txt` and installed into `.venv`. Until now the build used copies in a temporary folder, which would have disappeared when temp was cleaned. `build/` was deleted and configured from scratch with them: no warnings; 69 C++ tests, 0 failed; fast Python suite 137 passed, 71 deselected. On Windows, `C:\mingw64\bin` must come first on PATH when running `run_tests.exe` or `dump_weights.exe`. Otherwise they load another `libstdc++-6.dll` and crash with 0xC0000005, and the tests that run `dump_weights` fail. `llm_ops.dll` and `llm_generate.exe` link the runtime statically and are not affected.
- **Superseded in part by D21 (2026-12-19):** CUDA is now in the build, but only when configured with `-DLLM_CUDA=ON`. The default build is unchanged.

### D9. Converter implementation
- **Choice:** `tools/llmbin.py` is the one Python definition of the format: constants, `expected_tensors(config)`, a reader that runs every D6 validation check, and an inspector (`python tools/llmbin.py file.bin`). `tools/convert.py` writes the format. It parses safetensors headers itself and converts one tensor at a time.
- **Why parse safetensors ourselves:** numpy has no bf16 dtype, so the safetensors numpy loader cannot read Llama weights. The format is simple: a u64 length, a JSON header, then raw bytes. Parsing it ourselves also lets us stream one tensor at a time (peak RAM is about one tensor). Tests compare our output against the official `safetensors` library with torch, so our parser is never only checked against itself.
- **Strict about input:** it rejects any model_type other than llama, activations other than SiLU, biases, unknown RoPE scaling, a missing `rope_theta` (no silent default), and missing, extra or wrong-shaped tensors. A tied checkpoint that still stores an `lm_head` is accepted only if it is byte-identical to the embedding.
- **Safe output:** it writes to `<out>.tmp`, renames at the end, then re-reads and validates the result.
- **Tradeoff:** We maintain a small safetensors parser. In exchange the converter's only runtime dependency is numpy (plus huggingface_hub for downloading).

## CPU reference forward pass (Phase 1)

Approved 2026-12-14. The reference is `transformers` 5.27.1, running the model in fp32 with `attn_implementation="eager"`.

### D10. One forward function for prefill and decode
- **Choice:** `CpuModel::forward(tokens, T, start_pos, logits, all_positions, trace)` runs `T` tokens at positions `start_pos .. start_pos+T-1` and appends their K/V to the cache. Prefill is one call with T = prompt length. Decode is T = 1. Logits are computed only for the rows asked for: all 2048 rows would be 1 GB.
- **Why:** One code path, so tests that cover prefill also cover most of decode. The prefill-vs-decode test (D13) covers the rest.
- **Layer order (matches `LlamaDecoderLayer`):** `h = RMSNorm(x)·w_attn` → q `[T,32,64]`, k/v `[T,8,64]` → RoPE on q,k → append k,v to cache → GQA attention (query head h uses KV head h / (n_heads/n_kv_heads)), scale 1/sqrt(head_dim), causal, softmax with the max subtracted → `o_proj` → `x += o` → `h2 = RMSNorm(x)·w_ffn` → `silu(gate)·up` `[T,8192]` → `down` → `x += d`. Then the final RMSNorm and `logits = x · embedᵀ` (tied).
- **Implementation (commit 6):** `llm::CpuModel` in `src/model/cpu_model.{h,cpp}`. It holds the `ModelWeights` pointers (the `WeightFile` must outlive it), the KV cache, `inv_freq` (computed once), and scratch buffers that grow to the largest T seen. `forward` checks `start_pos == cache length` and `start_pos + T ≤ max_seq` before touching anything. A failed call leaves the cache length unchanged; positions past the length may hold partial writes, but they are overwritten before they're ever read. Residual adds are plain fp32 adds, as in HF. The RoPE tables are computed once per call and shared by all layers.
  - **Trace hook:** an optional callback receives every intermediate value under the dumper's checkpoint names (D13). Tracing only reads, so traced and untraced logits are bit-identical (unit-tested).
  - **Isolated-mode entry points:** `run_layer(i, x, T, start_pos)` (one layer in place; writes its K/V but doesn't advance the cache) and `run_head(x, T)` (final norm + lm_head). Chained by hand, they give `forward`'s exact bits (unit-tested).
  - **C bridge (ABI 5):** `llm_model_load/destroy/forward/run_layer/run_head/reset/cache_length`, with the trace as a C function pointer plus a user pointer.

### D11. CPU reference arithmetic: fp32 values, double accumulators, OpenMP over rows
- **Choice:** Activations and weights are fp32. Sums inside the reference (dot products, RMSNorm mean of squares, softmax denominator, attention weighted sums) accumulate in double and round to fp32 once. Matmuls split output rows across threads with OpenMP. Each row is computed by one thread in a fixed order.
- **Why:** The CPU reference is the oracle for the CUDA kernels later, so it should be more accurate than what it checks. Fixed per-row order makes results identical from run to run regardless of thread count.
- **Tradeoff:** Slower than fp32 accumulation, and it does not round the same way HF does, so we compare with tolerances (D13), not bit equality. OpenMP adds a build dependency (libgomp with g++); without it the build is single-threaded and gives the same results.

### D12. RoPE: repeat HF's fp32 arithmetic exactly
- **Choice:** Frequencies and angles are computed exactly the way HF does, in fp32 and in the same operation order, not in double and then rounded. This is the approved change to the original plan. The base frequencies are `inv_freq[i] = 1.0f / powf(theta, float(2i) / float(head_dim))`, which repeats `1.0 / (base ** (arange(0, dim, 2).float() / dim))`. Llama 3 scaling then repeats `_compute_llama3_parameters` operation by operation in fp32 (`wavelen = 2π / inv_freq`, the `> low_freq_wavelen` divide, `smooth = (old_ctx / wavelen − low) / (high − low)`, `(1 − smooth) · inv / factor + smooth · inv`), with Python scalars rounded to fp32 just as torch does. The angle is `float(pos) * inv_freq[i]` in fp32, followed by cos/sin.
- **Why:** At position ~2000 the angle is ~2000 rad, where one fp32 step is ~1e-4 rad. Any difference in how inv_freq or the angle is computed shows up as a ~1e-4 disagreement with HF. That isn't a bug, but it would hide real bugs behind a loose tolerance. Repeating HF's fp32 steps removes that noise.
- **Target:** the inv_freq test shows **0 ULP** difference from HF's `rotary_emb.inv_freq` buffer, for Llama 3.2 (scaled) and TinyLlama (unscaled). The test also asserts the band counts for Llama 3.2, with bands taken from the *original* (unscaled) wavelengths: 15 frequencies unchanged (i = 0–14), 3 smoothed (i = 15–17), 14 divided by 32 (i = 18–31). After smoothing, i = 16 and 17 have wavelengths above 8192, so the bands can't be read off the scaled frequencies. `test_inv_freq_bands_llama32` already checks this against HF's buffer.
- **Known risk:** identical fp32 formulas give identical bits only if `powf`/`cosf`/`sinf` round the same way in both libraries. MinGW's libm and torch's vectorized math may differ by 1 ULP on some inputs. If the test shows a nonzero ULP difference, we stop and decide together. Options include computing `powf` in double and rounding, which matches whenever torch's result is correctly rounded. We do not loosen the target without recording why.
- **Scaling is static:** the Llama 3 frequencies are rescaled once and apply at every position, including short prompts.
- **What "repeat HF's arithmetic" required (commit 4, checked against torch 2.15 / transformers 5.27.1):**
  - In torch, `scalar / tensor` is `tensor.reciprocal() * scalar` (`Tensor.__rdiv__`): two roundings. So `2π / inv_freq` and `old_ctx / wavelen` are written `(1/x) * c` in C++.
  - `tensor / scalar` is a true division: writing `smooth / 3` as `smooth * (1/3)` gives 1 mismatch for Llama 3.2.
  - Python-level scalars (`2 * math.pi`, `8192 / 1.0`, `4.0 - 1.0`) are computed in double and rounded to fp32 when they meet a tensor.
  - On these inputs torch's fp32 `pow` is correctly rounded, and MinGW's `powf` agrees.
  - The build uses ISO C++ (no GNU extensions), so GCC doesn't fuse `a*b + c` into an FMA.
- **Rotation in fp32 (an extension of this decision):** `rope_apply` computes `x·cos + rotate_half(x)·sin` in fp32 in HF's order, not in double as D11 would suggest. It's a two-term sum, and mirroring HF makes it bit-identical to HF given the same cos/sin, which gives the test an exact check.
- **Measured, commit 4:**
  - `inv_freq`: **0 ULP** for Llama 3.2 1B, TinyLlama, and four synthetic configs (Llama 3.1-8B-like, Llama 3.2-3B-like, unscaled head_dim 128, and head_dim 96 with factor 16 / low 2 / high 8 / original 4096 / theta 1e6).
  - cos/sin over positions 0–2047: max 1 ULP (5.96e-8), 3–6% of entries differ. The angles are identical; ours are cos/sin in double rounded once, torch uses vectorized fp32 cos/sin with up to 1 ULP error.
  - Rotation on every layer's q and k from HF (Llama 3.2 T = 92, TinyLlama T = 101): bit-identical with HF's cos/sin (76/76). With our cos/sin, worst error/max|ref| = 1.2e-7.

### D13. Testing the forward pass
- **Per-op tests (C bridge):** CPU ops live in `src/kernels/cpu_ops` behind a plain `extern "C"` interface, built as a shared library. Python calls them through `ctypes` on numpy arrays and compares each op with HF/torch: `LlamaRMSNorm`, `apply_rotary_pos_emb`, eager attention with `repeat_kv`, `F.silu`. No model file is needed. The CUDA kernels will expose the same interface and be tested against these CPU ops.
- **HF reference dumper (`tests/python/hf_reference.py`):** runs HF in fp32 eager mode **in a separate process** and saves every checkpoint as `.npy` (names below). The separate process is because of RAM: HF's fp32 model takes 4.94 GB and so does ours, and the dev PC has ~5 GB free. HF runs first, exits, and only then does the C++ side load.
- **Checkpoints per layer** (`layerNN.` prefix): `in`, `attn_norm`, `q`, `k`, `v` (before RoPE), `q_rope`, `k_rope`, `k_cache`, `v_cache` (from HF's returned cache, laid out `[T, n_kv, head_dim]` like ours), `attn_out` (o_proj input), `o_proj`, `resid_mid` (post_attention_layernorm input), `ffn_norm`, `gate`, `up`, `mlp_act` (down_proj input), `down`, `out`. Global: `embed`, `rope_cos`, `rope_sin`, `inv_freq`, `final_norm`, `logits`.
- **Comparison:** C++ `trace_forward` saves the same checkpoints. The test prints and saves a table (checkpoint, shape, max abs error, max |ref|, error/|ref|, tolerance) to `build/reports/` and stops at the first failing checkpoint, naming its layer and op. It runs in two modes. *End-to-end* shows the real drift through all layers. *Isolated* feeds each C++ layer HF's input for that layer, so a bug shows as a jump at one op instead of being hidden in accumulated drift. A separate prefill-then-decode test checks each decode step's logits against HF's full-sequence logits.
- **C bridge implementation (commit 2):** the ops are `llm::cpu::*` in `src/kernels/cpu_ops.{h,cpp}`, part of `llm_core`. `src/kernels/c_api.{h,cpp}` wraps them as `extern "C"` functions in the shared library `llm_ops`. Each returns 0 or an error code, `llm_last_error()` returns the message, and `llm_abi_version()` lets Python refuse a stale build. No C++ exception crosses the boundary. Python bindings are in `tests/python/cops.py`. On MinGW the DLL links the C++ runtime statically (`-static`), because Python's DLL loader ignores PATH and would not find `libstdc++-6.dll`. The DLL depends only on `KERNEL32.dll` and `msvcrt.dll`.
- **Pitfall found:** the error message was first kept in a `thread_local std::string`. In a DLL that statically links the MinGW runtime, that object's destructor runs at process exit after the runtime it needs is gone, so the host process crashed with 0xC0000005, but only once an error had been stored. Every test still passed; only pytest's exit code showed it. Fix: a fixed `thread_local char[1024]`, which has no destructor. `test_process_exits_cleanly_after_an_error` guards it. Rule for this DLL: no `thread_local` or global objects with non-trivial destructors.
- **Measured, commit 2 (RMSNorm, embedding):** embedding lookup is bit-identical to HF on both real models. RMSNorm vs HF `LlamaRMSNorm`: random inputs (including tiny, large, outlier and zero rows) max error/max|ref| = 1.5e-7, max 3 ULP. Real activations, every RMSNorm in the model, `paragraph` prompt: Llama 3.2 1B (T = 92) ≤ 1.9e-7, TinyLlama (T = 101) ≤ 1.9e-7. Against a float64 computation rounded to f32, ours is 0 ULP on every random case and HF is up to 3 ULP. That is the double accumulation of D11 paying off: the reference is more accurate than what it is compared to.
- **OpenMP build (commit 3):** MinGW g++ 7.3 supports OpenMP 4.5; this dev PC runs 8 threads. CMake's `OpenMP::OpenMP_CXX` target names the import library `libgomp.dll.a` by full path, which `-static` cannot override, so `llm_ops.dll` would have needed `libgomp-1.dll` at runtime (Python wouldn't find it). On MinGW we pass `-fopenmp` to the compiler driver instead: `-static` links (the DLL) get `libgomp.a`, and ordinary executables use the DLL through PATH. `test_process_exits_cleanly[after_parallel_matmul]` checks that the statically linked OpenMP worker threads don't break process exit.
- **Measured, commit 3 (matmul, SwiGLU):**
  - Matmul vs `F.linear`, random inputs at Llama shapes: error/max|ref| ≤ 5.2e-7.
  - Every matmul in both real models, each fed HF's own captured input (q, k, v, o_proj, gate, up, down, logits): worst 8.2e-7 (Llama 3.2 1B, T = 92) and 5.5e-7 (TinyLlama, T = 101).
  - Matmul is within 1 ULP of the float64 result on well-conditioned outputs (|y| ≥ 1e-3 · Σ|x·W|). It is bit-identical for 1, 2, 3 and 8 threads.
  - SwiGLU: ≤ 1.2e-7 on real activations and 0 ULP from exact on random inputs. HF is ≤ 2 ULP for |gate| ≤ 20. At gate = −100, HF's fp32 `exp(100)` overflows and it returns 0 where the exact value is a subnormal 2.2e-42: "1572 ULP", but only 2e-42 in absolute terms. Harmless; recorded so the number isn't mistaken for a bug later.
- **Measured, commit 6 (full forward pass, `tests/python/test_forward.py`):** reports are in `build/reports/forward_*.txt`. Prompts are D13's `short`, `paragraph` and `unicode`; T is the token count with BOS.
  - *End-to-end, every checkpoint* (tolerance 1e-4). Worst error/max|ref| over all checkpoints of a run (294 for Llama, 402 for TinyLlama):
    - Llama 3.2 1B: 2.5e-6 (paragraph T = 92, `layer15.down`), 2.0e-6 (short T = 6), 2.5e-6 (unicode T = 32).
    - TinyLlama: 5.4e-6 (paragraph T = 101, `final_norm`), 1.5e-6 (short), 2.7e-6 (unicode T = 41).
    - Logits: ≤ 1.0e-6 relative for every model and prompt. The worst absolute logit error is 2.9e-5 (Llama, paragraph; max |logit| 28).
    - Relative error grows only slowly through the layers, and no op jumps. At each layer's output (paragraph): Llama 4.0e-7 at layer 0, 8.6e-7 at layer 15; TinyLlama 2.3e-7 at layer 0, 1.3e-6 at layer 21.
  - *Top-1 agreement:* our argmax equals HF's at every position of every prompt (92 + 6 + 32 for Llama, 101 + 6 + 41 for TinyLlama). The smallest HF top-2 gap among them is 3.8e-3 (TinyLlama, unicode), over 100× our largest absolute logit error (2.9e-5).
  - *Isolated* (tolerance 1e-5): worst 1.7e-6 (Llama, `layer04.attn_out`) and 1.3e-6 (TinyLlama, `layer21.out`). The head, from HF's last hidden state: logits 2.7e-7 and 2.6e-7.
  - *Prefill then decode* (paragraph; prefix T − 4, then 4 single-token steps): every step's logits are **bit-identical** to the same row of the full-prompt run, and within 5.8e-7 of HF. This holds because every op computes each output row (or (row, head) pair) the same way whatever T and start_pos are.
  - *Tiny synthetic checkpoints* (2 layers, no download, run everywhere): untied/unscaled and tied/Llama 3-scaled both pass every checkpoint (worst 1.1e-6), and token-by-token decode from position 0 is bit-identical to the full run.
  - Memory: the test loads the 4.94 GB model into the pytest process, only after the HF reference subprocesses for that model have finished, and one model at a time (a module-scoped fixture).
- **Tolerances:** we start at error/max|ref| ≤ 1e-5 in isolated mode and ≤ 1e-4 end-to-end. We report absolute and relative error because Llama's residual stream has a few very large values. Measured errors are recorded here. Loosening a tolerance requires writing down why first.

### D14. KV cache (CPU)
- **Choice:** contiguous fp32 `k` and `v` arrays, each `[n_layers][max_seq][n_kv_heads][head_dim]`, with max_seq capped at 2048. They store K after RoPE. `forward` requires `start_pos == length` and `start_pos + T ≤ max_seq`.
- **Size:** for Llama 3.2 1B, 16 × 2048 × 8 × 64 × 4 bytes = 64 MB each, 128 MB total.
- **Why this layout:** appending a token is one contiguous 512-float write of exactly what the K projection produced. Attention reads each head with a stride of 512 floats, which is fine on a CPU. The GPU layout gets revisited with the paged cache (Phase 4).
- **Implementation (commit 5):** `llm::KVCache` in `src/runtime/kv_cache.{h,cpp}` owns two zero-initialized `std::vector<float>`. `write(layer, start_pos, T, k, v)` requires `start_pos == length()` and `start_pos + T ≤ max_seq`; `advance(T)` moves `length` once all layers are written for those positions. The forward pass writes every layer, then advances. Every access goes through a bounds-checked offset. The C bridge exposes it as an opaque `llm_kv_cache*` handle (create/destroy/write/advance/length/bytes/read; ABI version 4).
- **Grouped-query attention (commit 5):** `llm::cpu::attention(q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, out)`. Query row t sits at position `start_pos + t` and sees keys `0..start_pos + t` (the causal mask is the loop bound, so future rows are never read). Query head h uses KV head `h / (n_heads / n_kv_heads)`, which is HF's `repeat_kv` (each KV head repeated for a block of consecutive query heads, not interleaved). Scores `q·k / sqrt(head_dim)`, softmax with the max subtracted, and the weighted sum of V all in double (D11), rounded to fp32 once. OpenMP over (row, head) pairs with per-thread scratch allocated before the parallel region. Each pair is computed by one thread in a fixed order, so results are identical for any thread count. With GQA the cache holds 8 KV heads instead of 32: 128 MB instead of 512 MB at 2048 tokens.
- **Measured, commit 5:**
  - Random inputs vs HF `eager_attention_forward` (prefill, single-token decode at position 50, a 5-token chunk at 20, MHA, MQA, TinyLlama's 32/4, 48 rows at position 2000, scores scaled ×16): error/max|ref| ≤ 2.4e-6. Against an exact float64 computation, ours ≤ 4.9e-8 (only the final rounding) and HF ≤ 2.4e-6. The largest HF error is the case with peaky scores, so the differences are HF's fp32 softmax and matmuls, not ours.
  - Every layer's real activations, with HF's `q_rope` and HF's own cache contents in: worst 1.1e-6 (Llama 3.2 1B, T = 92) and 8.5e-7 (TinyLlama, T = 101) against HF's attention output (the `o_proj` input).
  - Decode equivalence: the last 3 rows computed with `start_pos = T − 3` are bit-identical to the same rows of a full prefill, on every layer of both models.
  - Cache contents: HF's post-RoPE K and V written through the C API (prefill T − 3, then 3 single-token steps, all layers) read back bit-identical to HF's own `DynamicCache`. Attention over what we read back reproduces HF's output within tolerance.
  - Causality: NaN in rows beyond the visible positions leaves the output unchanged bit for bit. Bit-identical across 1, 2, 3 and 8 threads.

### D15. Tokenization and the first milestone
- **Tokenization:** prompts are encoded in Python with the HF tokenizer (BOS included) and the IDs go to both HF and C++ (D3). C++ decodes using `tokenizer.bin`, written by `tools/convert_tokenizer.py`: for each ID, its raw bytes (GPT-2 byte mapping already undone) plus a special-token flag. A token can hold part of a multi-byte UTF-8 character, so streaming decode (Phase 4) must hold back incomplete bytes. This covers Llama 3 only; TinyLlama tests pass token IDs and need no C++ tokenizer.
- **Milestone:** greedy decoding of `"The capital of France is"` (with BOS) for 32 new tokens produces exactly the same token IDs as HF `generate(do_sample=False, max_new_tokens=32)` in fp32 eager mode. `do_sample=False` has to be explicit because the base model's generation_config samples by default. Argmax ties go to the lowest index, like `torch.argmax`. The test reports the gap between the top two logits at each step. A mismatch is investigated, not avoided by changing the prompt.

### D16. tokenizer.bin and the C++ decoder
- **Choice:** `tools/convert_tokenizer.py` writes `tokenizer.bin` (version 1, little-endian). The header is magic `LLMTOK\0\0`, u32 version, u32 n_tokens, i32 bos_id (−1 if none), u32 n_eos, then i32 eos_ids. After it comes one entry per id, in id order: u8 flags (bit 0 = special), u16 length, the raw bytes. Every id from 0 to n−1 must have a token. BOS and EOS come from `generation_config.json`, falling back to `config.json`. The file is 1.2 MB for Llama 3 (128,256 tokens, 256 of them special).
- **Byte-level BPE only:** vocabulary entries are written in GPT-2's 256-character byte alphabet ("Ġ" is a space), so the converter maps each character back to its byte. Added tokens are literal UTF-8. Anything other than a `BPE` model with a `ByteLevel` decoder is rejected with a clear message. That includes TinyLlama: its SentencePiece-style decoder (▁ for spaces, `<0xNN>` byte fallback) would need different rules. TinyLlama stays an IDs-only test model (D15).
- **Decoding:** `llm::Tokenizer::decode` concatenates bytes, writing special tokens as their text unless `skip_special`. It returns bytes, not validated text, because a sequence of tokens need not be valid UTF-8. `llm::StreamDecoder` (for generation and the Phase 4 streaming server) holds back a trailing *incomplete* UTF-8 sequence until the bytes that complete it arrive. Bytes that can never become valid (a stray continuation byte, an interrupted sequence) are passed through rather than held forever. The concatenation of every chunk plus the final `flush()` always equals `decode()`.
- **Why a custom file instead of parsing tokenizer.json in C++:** decoding needs only id → bytes. A flat binary file needs no JSON parser and no byte-alphabet logic in C++. The C++ encoder (before Phase 4) will need the merges, and will extend this format with a version bump.
- **Measured, commit 7 (`tests/python/test_tokenizer.py`):**
  - All 128,256 Llama 3 ids were checked against HF's `decode([id])`. 126,904 tokens are complete UTF-8 and match HF's text exactly. The other 1,352 are partial characters, which HF shows as U+FFFD.
  - The three test prompts round-trip exactly, both with and without special tokens, and match HF `decode(..., clean_up_tokenization_spaces=False)`.
  - Streaming the unicode prompt holds back at least one partial token and never emits a broken character.
  - 200 random id sequences, biased towards partial tokens: the stream output always equals `decode()`.
  - C++ unit tests cover every 4-token sequence over a hand-made vocabulary (14,641 sequences) and 7 kinds of corrupt file.
- **Tests now have a `slow` marker:** it is applied automatically (in `conftest.py`) to any test using a real-model fixture (`converted_model`, `hf_reference`, `engine`, `generation`). `pytest -m "not slow"` runs everything else, including tiny-model HF comparisons and the real tokenizer tests. Measured on this PC (commit 7): 117 tests in 54 s, against 10.7 minutes for all 176. Plain `pytest` runs the full suite.

### D17. Greedy generation and the Phase 1 milestone
- **Implementation (commit 8):** `llm::argmax` (ties to the lowest index, like `torch.argmax`; a NaN logit throws) and `llm::top2_gap` are in `src/runtime/sampler`. `llm::generate_greedy` in `src/runtime/generate` resets the cache and prefills the prompt in one forward call. It then repeats: argmax of the last logits, report the token, stop if it is a stop id (included in the output, like HF), otherwise feed it back as a one-token forward call. The last generated token is never fed back, so a run uses `prompt + max_new − 1` positions; that is what the `max_seq` check counts. C bridge ABI 7: `llm_model_generate_greedy`.
- **CLI:** `llm_generate --model M.bin --tokenizer T.bin --tokens ID,... [--max-new N]` streams text through `StreamDecoder` to stdout and writes the generated ids to stderr. It takes token ids because encoding is still in Python (D3). It lives in `src/cli/`, a folder not in the CLAUDE.md layout: it is a thin program over the library, and the Phase 4 server will replace it as the main entry point.
- **Reference:** `tests/python/hf_generate.py` runs `model.generate(do_sample=False, max_new_tokens=32)` in fp32 eager mode, in a subprocess, with `temperature/top_p/top_k=None` to override the base model's sampling defaults. It records the generated ids and each step's top-2 gap from the raw logits (`output_logits=True`).
- **Measured, commit 8 (`tests/python/test_generate.py`):** reports are in `build/reports/generate_*.txt`. 32 new tokens per case, BOS included in the prompt:

  | Model | Prompt | Tokens equal to HF | Smallest top-2 gap (ours / HF) |
  |---|---|---|---|
  | Llama 3.2 1B | short, "The capital of France is" (the milestone) | 32/32 | 0.0185 / 0.0185 |
  | Llama 3.2 1B | paragraph (92 tokens) | 32/32 | 0.0090 / 0.0090 |
  | Llama 3.2 1B | unicode (32 tokens) | 32/32 | 0.1315 / 0.1315 |
  | TinyLlama 1.1B | short | 32/32 | 0.0187 / 0.0186 |

  - Our top-2 gaps agree with HF's to within 1e-4 at every step. The closest call, a gap of 0.009 on the paragraph, is about 300× the largest logit error measured in D13.
  - The text decoded by the C++ `StreamDecoder` equals HF's `decode(skip_special_tokens=True, clean_up_tokenization_spaces=False)` on every Llama case.
  - The `llm_generate` CLI prints the same ids and text on the milestone prompt.
  - Milestone output: "The capital of France is Paris. It is the most populous city in France and the country’s capital and largest city. Paris is the most populous urban area in the European Union and the"
  - None of the runs hit EOS within 32 tokens.
- **Test suite at `a6e3ae6`** (clean rebuild, 2026-12-16):
  - C++: 50 unit tests run, 0 failed (CTest passed).
  - Fast Python suite (`pytest -m "not slow"`): 117 passed, 69 deselected, in 29.33 s.
  - Full Python suite (`pytest`): 183 passed, 3 skipped, in 1883.87 s (31 min 23 s). The 3 skips are expected: TinyLlama has no `paragraph`/`unicode` generation cases and no C++ tokenizer for the CLI test.
  - About 17 minutes of that full run was one test, Llama's prefill-then-decode check (its report was written at 16:59:22, after the preceding isolated test's at 16:42:35). At commit 7 the entire full suite took 10.7 minutes, and this test's code has not changed since commit 6. Per-test timings were not recorded in either run. Suspected cause: memory pressure paging the 4.94 GB of weights out of RAM. That is unconfirmed, since memory was not recorded during the run.
- **Not yet:** top-p sampling (next), a C++ encoder (before Phase 4), and any speed measurement. Timing belongs in `bench/` (Phase 2), not in these tests.

### D18. Sampling: temperature, top-k, top-p and the random number generator
Built in three commits: 9a the generator, 9b the filter, 9c the sampler and generation loop. Decisions approved 2026-12-16:
- **Match HF's real default chain.** For Llama 3.2, `generate(do_sample=True)` runs Temperature(0.6) → TopK(50) → TopP(0.9). `generation_config.json` sets temperature and top-p, and `generate()` fills top-k = 50 from `_get_default_generation_params()`. So top-k is included, applied in that order.
- **Exact where possible.** Temperature (`logits / float32(T)`) and top-k (keep every logit ≥ the k-th largest, so ties at the cutoff are all kept) can be, and will be, bit-identical to HF. Top-p uses HF's rule exactly: remove sorted-ascending tokens whose cumulative probability is ≤ `float32(1 − top_p)`, with `1 − top_p` computed in double; always keep the most likely token. So `top_p` is a double in our API.
- **Probabilities in double, not torch's fp32 softmax.** torch's fp32 softmax over 128,256 logits is up to 220 ULP from the exact value (checked against an exact computation, 2026-12-16). Copying that error would mean copying torch's summation order. We compute in double (as D11) and apply HF's rule to the more accurate values. Every kept-set disagreement with HF must then be explained, by row and reason, in a test report.
- **Ties: the lower token id counts as more likely.** `torch.sort(stable=False)` on CPU does not keep tied values in index order (checked), so HF's choice among tied tokens at the top-p cutoff is not defined by any rule. Ours is deterministic. In all 278 real logit rows from our test prompts, every row has exact ties somewhere, but none had a tie straddling the cutoff at T 0.6 / k 50 / p 0.9.
- **Temperature 0 means greedy** (as in llama.cpp and the OpenAI API). HF rejects it.
- **RNG: Philox4x64-10** (`src/runtime/philox.h`, header-only, commit 9a):
  - **Why counter-based:** a block of four 64-bit words is a pure function of a 256-bit counter and a 128-bit key, with no state. Draw `step` of request `stream` under `seed` uses key = {seed, 0} and counter = {step, stream, 0, 0}, word 0 only, converted to [0, 1) as `(x >> 11) · 2⁻⁵³` (53 random bits, numpy's conversion). A request's samples therefore don't depend on what ran before it or in the same batch, which Phase 4's continuous batching needs for reproducible output. A stateful generator (mt19937, xoshiro) would need per-request state threaded through the scheduler.
  - **Why Philox in particular:** it is the generator family used by cuRAND's default and by PyTorch's CUDA generator (both the 4x32 variant), so the design carries over if sampling moves to the GPU. numpy ships an independent Philox4x64-10 to test against.
  - **Rejected: `std::mt19937` + `std::discrete_distribution`.** The engine is fully specified, but the distributions are implementation-defined: libstdc++ and MSVC give different samples for the same seed, which breaks reproducibility across machines. **Rejected: matching torch's random numbers.** Not attempted; the tests compare filtered sets and distributions, not individual draws.
  - **Portability:** the 64×64 → 128-bit multiply uses `unsigned __int128` where the compiler has it, and a 32-bit-pieces version otherwise (MSVC). The two are checked equal on 100,000 random pairs.
  - C bridge ABI 8: `llm_philox4x64`, `llm_philox_uniform`.
  - **Test dependency:** scipy 1.18.1 is pinned in `requirements.txt` for the statistical tests, so p-values come from a well-tested library rather than our own statistics code.
- **Measured, commit 9a:**
  - `tests/test_philox.cpp`: Random123's three published known-answer vectors for philox4x64-10 (all zeros, all ones, digits of pi) match. Each was checked against numpy before being copied in.
  - `tests/python/test_philox.py`:
    - 556 blocks match `numpy.random.Philox` bit for bit: every edge value (0, 1, 2, 2³²−1, 2³², 2⁶³, 2⁶⁴−2, 2⁶⁴−1) in every counter and key word, plus 500 random (counter, key) pairs.
    - Consecutive counters match across carries out of word 0, through three words, and across the 256-bit wrap to 0.
    - `philox_uniform` equals numpy's `Generator.random()` on the same blocks for 10,000 steps in each of 3 (seed, stream, step) cases, including all inputs at 2⁶⁴−1.
  - KS uniformity test (report `build/reports/philox_uniformity_ks.txt`). The pass threshold p ≥ 0.001 was fixed before running:

    | Draws | n | KS D | p |
    |---|---|---|---|
    | step axis, seed 0, stream 0 | 1,000,000 | 7.300e-04 | 0.6607 |
    | step axis, seed 12345, stream 1 | 1,000,000 | 1.158e-03 | 0.1365 |
    | step axis, seed 2⁶⁴−1, stream 2⁶⁴−1 | 1,000,000 | 8.119e-04 | 0.5247 |
    | stream axis, seed 99, step 5 | 20,000 | 6.456e-03 | 0.3734 |
    | negative control: the previous 1M draws raised to the power 1.05 (must fail) | 1,000,000 | 1.836e-02 | 0.0000 |

    The control shows that at n = 1M, the test rejects a CDF shifted by at most about 0.018.
  - Test suite: 54 C++ tests, 0 failed; fast Python suite 125 passed, 69 deselected, in 30.26 s.
- **Filter, commit 9b (`64c45ff`):**
  - `llm::apply_temperature` and `llm::filter_logits` in `src/runtime/sampler`. The filter returns the kept tokens, most likely first, with their probabilities renormalized over the kept set, in double. Top-k finds the k-th largest value with `nth_element` and sorts only the survivors (a full sort of 128,256 logits happens only when top-k is off).
  - A token whose scaled logit is −inf has probability 0 and is never kept. A NaN or +inf scaled logit throws (+inf can come from overflow at a tiny temperature: 3e38 / 0.5).
  - `top_k <= 0` and `top_p == 1` switch the filter off, as in HF, which then leaves the warper out of the chain. HF also leaves out temperature 1.0, and dividing by 1 changes nothing anyway.
  - Two facts the "bit-identical" claims depend on, checked against torch 2.15 on the CPU before writing the code: `scores / T` is a true fp32 division, not a multiply by `1/T`, which rounds differently (5 temperatures over 128,256 values). `cum <= 1 - top_p` rounds the Python float to fp32 before comparing: `float32(0.1) <= 0.09999999999999998` is true in torch but false in double.
  - C bridge ABI 9: `llm_apply_temperature`, `llm_filter_logits`.
- **How the filter is tested (`tests/python/test_filter.py`):** every row is filtered three ways.
  - Ours, through the C bridge.
  - HF: the warper list built by HF's own `_get_logits_processor` for `GenerationConfig(do_sample=True, temperature, top_k, top_p)`, on a weightless meta-device model. So the chain and its order come from HF, not from our reading of it. A separate test builds the chain from Llama 3.2's real `generation_config.json` and checks that it is exactly Temperature(0.6), TopK(50), TopP(0.9).
  - Exact: an independent Python statement of the rule, with float64 probabilities and the deciding cumulative sums near the cutoff recomputed with `math.fsum`.
  - Ours must equal exact on every row. Temperature must be bit-identical to HF's, and with top-p off the kept set must equal HF's.
  - Every row where the kept sets differ from HF's goes into a report with its reason. **tie:** a group of equal logits straddles the cutoff, both keep the same number of the group, and ours keeps the lowest ids. **rounding:** HF's fp32 cumulative sum for the token is on the other side of the threshold from the exact sum, and ours is on the exact side. Any other difference fails the test.
  - Parameter grid: (T, k, p) = (0.6, 50, 0.9) Llama's default, (1, 0, 0.9), (1, 0, 0.95), (0.8, 0, 0.5), (1.2, 0, 0.99), (1, 0, 0.999), (0.7, 40, 1).
- **Measured, commit 9b (`64c45ff`)** (reports `build/reports/filter_vs_hf_*.txt`):
  - Real logits: the engine's own logits at every position of the three test prompts, 130 rows for Llama 3.2 1B and 148 for TinyLlama. **All 278 rows × 7 settings = 1,946 kept sets equal HF's**, and ours equal the exact rule on every one. The closest an exact deciding cumulative sum came to its threshold was 2.00e-10 (at p = 0.999). At Llama's default settings it was 6.46e-05.
  - Synthetic rows (16 rows: normal, Gumbel, 30% −inf, and one rounded to multiples of 1/8 so it is full of exact ties): 106 of 112 row × setting pairs equal HF. The other 6 are all on the rounded row, all **tie** (e.g. at p = 0.9: 593 tokens share the logit 4.875 and both filters keep 178 of them; 125 differ on each side). The rule "both keep the same number, ours the lowest ids" held every time. With top-p off (k = 40), all 16 rows equal HF.
  - Constructed tie: logits 5 / 4 / 4 / 0…, with top_p set so the cutoff halves the tied pair. Ours keeps token 20 and HF keeps token 30. For this small input torch's sort puts the tie in index order, so HF treats the lower id as *less* likely.
  - Constructed rounding case: top_p set so the fp32 threshold equals HF's cumulative sum for one untied token. HF removes the token; the exact sum is 2.43e-09 above the threshold, so ours keeps it. The report gives the reason as **rounding**. This proves the classifier can produce that reason. In the real rows it never had to.
  - Test suite: 62 C++ tests, 0 failed; fast Python suite 130 passed, 70 deselected, in 39.85 s. `test_filter_vs_hf_real_logits` alone: 1 passed in 259.98 s (it converts and loads both models).
- **Sampler and sampled generation, commit 9c (`bd069c2`):**
  - **Drawing a token:** `llm::sample_filtered` is an inverse CDF over the kept list in its order (most likely first): the first token whose cumulative probability exceeds u. If rounding leaves u at or above the final sum (u is at most 1 − 2⁻⁵³), it picks the last token with nonzero probability, so a token of probability 0 can never be drawn.
  - **`llm::sample_token`:** temperature 0 means argmax of the raw logits. Otherwise it runs `filter_logits`, then `sample_filtered` with u = `philox_uniform(seed, stream, step)`. It also returns the chosen token's probability and the kept-set size.
  - **`llm::generate_sample`:** shares the loop with `generate_greedy`; the loop was refactored into one template with a pick function. Generated token i uses draw `step = i` of `stream`, so a request is reproduced by its (seed, stream) alone. `GenerateResult` gains `probs` and `n_kept`, filled only by sampling.
  - **CLI:** `--temperature` (default 0, greedy, so existing commands behave as before), `--top-k`, `--top-p`, `--seed`. Llama 3.2's own defaults (0.6 / 50 / 0.9) are not applied automatically. The settings are printed to stderr. A signed or malformed `--seed` is rejected: `stoull` would otherwise wrap "-1".
  - C bridge ABI 10: `llm_sample`, which filters once and then makes `count` draws at consecutive steps, and `llm_model_generate_sample`.
- **How sampling is tested (`tests/python/test_sample.py`).** Our random numbers are not torch's, so individual draws cannot be compared with HF's. Instead:
  - **Statistics:** chi-square of our draw frequencies against the distribution HF samples from, `softmax(HF warper chain(logits))`, in fp32. Expected counts below 5 are pooled. As in 9a, a test fails only if p < 0.001, fixed before running. Each test has a negative control that must fail; it would fail even if our draws were exactly right.
  - **End to end:** the first two generated tokens from a tiny random checkpoint (vocab 24, `lm_head` scaled by 0.2 so the distribution is not one-hot), over 20,000 seeds. They are compared with HF's exact joint distribution P(t1)·P(t2 | t1), each factor from HF's model and HF's warpers. This covers prefill, filter, draw, feeding the token back, decode and the second draw. The control assumes the second token ignores the first.
  - **Reproducibility:** the same (seed, stream) gives the same tokens across calls, at 1 and 8 threads, and through the C API and the CLI. Different seeds and streams give different outputs.
  - **Real model:** Llama 3.2 1B on the milestone prompt at its default settings, for seeds 1, 2, 3 on stream 0 and seed 1 on stream 1. Each step's logits are recomputed teacher-forced, in one full forward pass (bit-identical to decode, D13). On those logits, the sampled token must be in both our and HF's kept set, and the reported probability and kept count must equal our filter's. Each kept set is compared with HF's using 9b's rules.
- **Measured, commit 9c (`bd069c2`)** (reports `build/reports/sample_*.txt`):
  - Draws vs HF's distribution, 200,000 per case along the step axis:

    | Row | T / k / p | Support | Bins | χ² | p | Control p |
    |---|---|---|---|---|---|---|
    | 10 logits | 1.0 / 0 / 1.0 | 10 | 10 | 6.3 | 0.7055 | 1.09e-219 |
    | 10 logits | 0.7 / 3 / 1.0 | 3 | 3 | 3.2 | 0.1977 | 1.80e-53 |
    | 10 logits | 1.0 / 0 / 0.8 | 4 | 4 | 1.6 | 0.6622 | 1.37e-52 |
    | 10 logits | 0.6 / 50 / 0.9 | 4 | 4 | 2.9 | 0.4100 | 1.38e-105 |
    | normal, n = 128,256, σ = 2 | 0.6 / 50 / 0.9 | 20 | 20 | 12.2 | 0.8771 | 0.00e+00 (underflow) |
    | normal, n = 128,256, σ = 2 | 1.0 / 0 / 0.9 | 30,102 | 8,115 | 8114.9 | 0.4952 | 0.00e+00 (underflow) |

    No draw fell outside HF's support. Control: the same draws against HF's distribution at 1.1 × T.
  - Stream axis: 20,000 streams with one draw each (seed 3, step 7), 10 logits at 1.0 / 0 / 0.8: χ² 5.75, p 0.1242.
  - Tiny checkpoint, first two tokens over 20,000 seeds at 0.9 / 8 / 0.8: 26 joint cells, χ² 23.26, p 0.5622, none outside the support. Control p 0.00e+00 (underflow).
  - Llama 3.2 1B, "The capital of France is", 0.6 / 50 / 0.9, 32 tokens per run (`sample_Llama-3.2-1B_short.txt`):
    - All 128 sampled tokens are in both kept sets, and the kept sets equal HF's at **128/128** steps.
    - Reported probabilities and kept counts equal the filter's.
    - Rerunning seed 1 gives the same tokens. Temperature 0 equals greedy. All 4 runs are distinct.
    - The CLI with `--seed 1` prints the same ids, and its text equals the prompt plus HF's decode.
    - Seed 1: " Paris. Paris is a city that is known for its grand architecture and rich history. Paris is also the most visited city in the world. Paris is home to"
    - Seed 3: " Paris, the largest city in the country. It is the most visited city in the world. The city has a population of about 2 million people. It"
    - Seed 1, stream 1 falls into a loop: " The capital of France is Paris." repeated. From step 10 on, every kept set has one token, so the draw no longer matters. This is the base model at T 0.6 with top-p 0.9, not a sampler fault: the probabilities equal the filter's and the kept sets equal HF's at every step.
  - Kept-set sizes along these runs were 1 to 14 tokens: with Llama's defaults, most steps choose among very few tokens.
  - Test suite: 69 C++ tests, 0 failed; fast Python suite 137 passed, 71 deselected, in 108.77 s. Slow run of `test_generate.py` plus `test_llama_sampling`: 8 passed, 3 skipped (the expected TinyLlama skips, as in D17), in 379.52 s; `test_llama_sampling` alone took 113.42 s. Greedy generation still matches HF token for token on all 4 cases after the loop refactor.

### D19. Order of work after the CPU engine
- **Choice (approved 2026-12-16):** finish sampling (D18), then the rest of Phase 1 (the naive CUDA kernels, each checked against the CPU reference, plus GPU weight upload), then Phase 2.
- **Why:** CLAUDE.md's Phase 1 still lists the CUDA kernels, and every Phase 2 measurement (GPU memory, Nsight, bandwidth vs peak, baselines on the same GPU) needs the GPU forward pass. Benchmarking the CPU reference would mean nothing: it accumulates in double on purpose (D11), and D2 says fp32 speed numbers mean nothing anyway.
- **Constraint:** the dev PC has no NVIDIA GPU (Intel Iris Xe; no `nvidia-smi`, `nvcc`, `nsys` or `ncu`). All CUDA work runs on Kaggle's T4, which needs a Linux build path first.

### D20. Linux build path and the Kaggle workflow
Approved 2026-12-18, together with the order of work: 10a (Linux CPU build on Kaggle, no CUDA), then 10b (CUDA as an opt-in build with only a device query). Each kernel's design comes up for approval before it is written.
- **The Linux build needs no new build code.** CMake already has non-MinGW branches for OpenMP and static linking, `c_api.h` already exports symbols on Linux, and the tests already look for Linux file names. 10a proves it on Kaggle rather than writing it.
- **Notebook as a thin driver.** The notebook clones the public GitHub repo at an exact commit and runs `tools/kaggle/run.sh [fast|full]`, so everything that matters is version-controlled. The script:
  - creates a venv with the pinned `requirements.txt`, including CPU torch;
  - writes `build/reports/environment.txt` (`tools/kaggle/env_report.py`);
  - builds with the venv's CMake and Ninja and runs CTest;
  - downloads the pinned checkpoints (`tools/kaggle/download_models.py`; in `full` mode every one must download);
  - runs pytest, and copies the log and reports to `/kaggle/working/llm-engine-out`.
- **Pinned venv, not Kaggle's preinstalled packages.** The CUDA kernels will be checked against our CPU reference, not against torch on the GPU, and every HF reference number was measured with these exact versions. Phase 2's HF GPU baseline will need a separate pinned setup with a CUDA build of torch. **Tradeoff:** each session spends a few minutes installing packages.
- **Pinned checkpoint revisions in the tests (commit `3a7a4ee`).** The tests used to load whatever `main` pointed to in the local cache. That matched D1's revisions here only because those were the ones downloaded; a fresh Kaggle cache would get today's `main`. `REAL_MODELS` now records each revision, and every lookup passes it.
- **Environment report.** Every value is read from the machine at run time, and a missing tool is reported as "not found". It covers: commit, OS, Kaggle run type, CPU, RAM, free disk, compiler, CMake, Ninja, nvcc, GPU (name, driver, memory, compute capability) and package versions. Kaggle's limits (quota, RAM, disk, Python version, whether nvcc exists in CPU sessions) are taken from this report, not assumed.
- **Large files in `/tmp`.** The venv, the Hugging Face cache, the converted checkpoints and pytest's temporary directory go under `LLM_WORK=/tmp/llm-work`. Only the log and reports are kept as notebook output. Downloaded outputs go in `kaggle_runs/` locally (git-ignored). As before, RESULTS.md quotes report values with the date, commit and machine.
- **Run 10a in a CPU session.** It contains no CUDA code, so it does not need to spend GPU quota.
- **Rejected:** WSL2 on the dev PC for local Linux builds (not installed; Kaggle's CPU sessions cover it). The Kaggle CLI for launching runs from the PC: possible later, but it needs an API token on this machine and is not needed yet.
- **Venv without ensurepip (fix after the first Kaggle run, 2026-12-18).** On Kaggle, `python -m venv` failed: that Python has no working `ensurepip`. `run.sh` now builds the venv from `LLM_PYTHON`, which the notebook sets to the kernel's own interpreter. If plain `venv` fails, the script creates the venv with `--without-pip` and installs pip 26.3.1 into it with the interpreter's own pip (`pip --python`, pip ≥ 22.3). That avoids downloading a bootstrap script or adding virtualenv or uv. A venv that exists but has no working pip, as a failed attempt leaves behind, is rebuilt instead of reused. **Checked locally:** the `pip --python` bootstrap with pip 26.3.1 into a `--without-pip` venv, and the script's control flow, against a stub interpreter that behaves like Kaggle's: fresh setup, reuse, and a leftover broken venv.
- **Direct includes (fix after the second Kaggle run, 2026-12-18).** Kaggle's GCC 13 rejected `src/cli/generate.cpp`: it used `std::invalid_argument` and `std::runtime_error` without `<stdexcept>`, which MinGW 7.3 had pulled in through other headers. **Rule from now on: every file directly includes the headers for what it uses.** The exception is a `.cpp` and its own header, which count as one unit. The fix covered 34 includes in 17 files: `<stdexcept>`, `<cstddef>` for `size_t`, `<utility>`, `<ios>`, `<exception>`, `<array>`, `<cstdint>`, `<vector>`, and the project's `model/config.h` and `model/weights.h` where their types were used through another header. **How the files were checked:** no other compiler is available on the dev PC, so the check combined two things:
  - **A script** mapping standard and project names to their declaring headers, run over every file with comments and strings removed. Four findings were reviewed and are false positives: `c_api.h` uses C's `<stdint.h>`, `std::remove` is `<cstdio>`'s, and `embed` is a struct member.
  - **Every header compiled alone**, twice, with `-Wall -Wextra -Wpedantic`, and `c_api.h` also as C99.
  
  The script is a heuristic, so GCC 13 on Kaggle remains the real check.
- **Status: 10a ran on Kaggle at `94ef485` (2026-12-18).** The build was clean on GCC 13.3 and CTest passed. The full Python suite gave 206 passed, 3 failed, and the 3 expected skips. Every engine test passed: forward pass, decode, generation and sampling (RESULTS section 10). The 3 failures were tests that assumed torch gives identical bits on every CPU:
  - **`test_f16_to_f32_is_exact`:** all values printed equal, so the differing bits were the NaN's. The test compared our numpy conversion with torch's, and on Linux the two disagreed on that NaN. **Fix:** the converter now converts F16 with integer bit operations (like BF16), keeping NaN payloads. The test checks all 65,536 f16 bit patterns against an independent reference: `math.ldexp` of the decoded fields, packed with `struct`, with inf and NaN built from the bits. It also checks that numpy agrees on every non-NaN pattern. This is stricter than before (65,536 patterns instead of 7) and uses no torch.
  - **`test_filter_vs_hf_tie_at_cutoff`:** torch's sort is not stable, so which of two tied tokens HF keeps is platform-dependent. On Linux it kept the other one. **Fix:** the test now asserts that ours keeps the lower id, as always, and accepts either tied token from HF. It still requires the report to give "tie" as the reason. A new test, `test_explain_difference_tie`, checks the explanation logic without torch, including an unexplained case that must be flagged.
  - **`test_filter_vs_hf_rounding_at_cutoff`:** the test looked for a token whose HF fp32 cumulative sum is *below* the exact one, and on Linux found none among all ~30k untied tokens. **Measured cause (dev PC):** for untied tokens, torch's sums are within about 2.5 fp32 ulps of the exact ones, shifted as a whole per row. The shift is plausibly from softmax's fp32 normalizer. It differs by row: seed 7 has 10,409 tokens below and 20,086 above, while seeds 8, 7 (sigma 1) and 7 (sigma 3) have every token below. So the row that had sums below on Windows had none on Linux. **Fix:** the case is built in either direction. In "HF below", the threshold is HF's sum: HF removes the token, the exact rule keeps it. In "HF above", the threshold is the fp32 value just below HF's sum, if the exact sum is at or under it: HF keeps the token, the exact rule removes it. The test tries five fixed rows in order. If none has a case, it fails with each row's gap distribution in ulps. **No row can be guaranteed to show a difference:** if torch's result were the exact sum rounded up to the next fp32 value, no fp32 threshold could separate the two. The pure-logic test `test_explain_difference_rounding` covers both directions and the unexplained case without torch.
- **Kaggle's sitecustomize noise.** Clearing PYTHONPATH did not silence it: the `wrapt` error still appeared 10 times in the `94ef485` log. The file is found on the base interpreter's own path, which a venv still searches. `run.sh` now logs the file's location and puts a directory with an empty `sitecustomize.py` first on PYTHONPATH. Checked locally: a shadow directory placed first wins over a failing `sitecustomize.py` later on the path. It has not been checked on Kaggle yet.

- **Sitecustomize shadow checked on Kaggle (T4 run at `2408645`, 2026-12-19, fast mode):** the `wrapt` error appeared **once**, down from 10 in the `94ef485` full run. It is printed between "creating it without pip" and the shadow being set up, so it comes from a Python started while the venv was being made, before the shadow existed. The log does not show which call. Every Python start after the shadow was quiet. The log also confirms the file's location, `/usr/lib/python3.13/sitecustomize.py`, with `PYTHONPATH` `/kaggle/lib/kagglegym:/kaggle/lib`. The remaining message is harmless and is left as it is.
- **`fd700ee` checked on Kaggle (same run):** the three rewritten tests and the new pure-logic tests passed on Linux, as did every other test in the fast suite except D21's parser bug (RESULTS section 11).
- **Correction (recorded 2026-12-19):** the first Kaggle check of `fd700ee` was the CPU session at `0c5b1ac` on 2026-12-18, not the T4 run above. Those runs were not recorded at the time. Fast: 143 passed. **Full: 211 passed, 3 skipped, 0 failed**: the first full Linux run with no failures. Every report shared with the `94ef485` run is byte-identical (RESULTS section 12). Both of its runs reused the session's venv and printed no `wrapt` message, so they do not test the venv-creation path. The T4 runs at `2408645` and `fe52e5b`, which built their venv, each printed one.

### D21. CUDA as an opt-in build: device query and launch check (10b)
Approved 2026-12-19, with the launch check. This step proves the CUDA toolchain on Kaggle's T4 before any engine kernel exists. Nothing in the engine changes.
- **Opt-in CMake option `LLM_CUDA`, default OFF.** The default build has no CUDA code and needs no toolkit, so Windows (Intel GPU, MinGW) builds exactly as before. Two cases are errors, never a silent CPU-only build: `-DLLM_CUDA=ON` without nvcc, and nvcc older than 12 (CLAUDE.md: CUDA 12 or newer). With MinGW it also fails at configure time, since nvcc on Windows only works with MSVC. `run.sh` takes `LLM_CUDA=0|1` and rejects other values, so a typo like `ON` cannot quietly mean a CPU run. With `LLM_CUDA=1` it looks for nvcc in `CUDACXX`, then on PATH, then at `/usr/local/cuda/bin/nvcc`. It fails before the slow venv setup if none is found. It logs which nvcc it used and puts that nvcc's directory on PATH, so the environment report sees it as well.
- **`CMAKE_CUDA_ARCHITECTURES` defaults to 75** (Turing, the T4), and can be overridden on the command line for the final rented GPU. It must be set before `enable_language(CUDA)`, which otherwise picks the compiler's own default. "75" builds both sm_75 machine code and compute_75 PTX.
- **Shared cudart.** `CMAKE_CUDA_RUNTIME_LIBRARY Shared` plus `CUDA::cudart`, so the program links one copy of the runtime. With CMake's default static runtime, a library with `.cu` files could mix it with the shared one from `CUDA::cudart`.
- **Warning flags per language.** `-Wall -Wextra -Wpedantic` now apply only to C++ sources, through a generator expression, because nvcc rejects them. CUDA sources get `-Xcompiler=-Wall,-Wextra` (the flags go to the host compiler). The C++ compile lines are unchanged, as `compile_commands.json` shows.
- **`CUDA_CHECK(call)`** (`src/runtime/cuda_check.h`): every CUDA runtime call goes through it. On failure it throws `std::runtime_error` with the file, the line, the call as written, the error's name and its description. A kernel launch returns nothing, so after a launch the code checks `cudaGetLastError()` (launch errors, such as a bad configuration or no kernel image for this GPU) and `cudaDeviceSynchronize()` (errors while the kernel ran).
- **Device query** (`src/runtime/device.{h,cu}`). It reports: name, PCI bus id, compute capability, SM count, warp size, max threads per block, total memory, `cudaMemGetInfo` free and total, L2 size, shared memory (per block, opt-in max per block, per SM), memory clock and bus width, and driver and runtime versions. Integer properties come from `cudaDeviceGetAttribute`, since some `cudaDeviceProp` fields (such as the memory clock) are deprecated in recent CUDA. The header includes no CUDA headers, so host-only code can use it.
- **Peak bandwidth is computed, not measured:** 2 × memory clock × bus width / 8 (double data rate: two transfers per clock). For the T4's 5001 MHz and 256 bits this gives 320.06 GB/s, against 320 GB/s on NVIDIA's datasheet. Phase 2 will report measured bandwidth as a fraction of this figure, and the report labels it "computed ... not measured".
- **Launch check (`launch_check(n)`):** a kernel where each of n threads writes its global index into an array that starts filled with −1. The host copies the array back and checks for 0..n−1. **Why:** a device query never runs GPU code, so a wrong architecture setting would only show up at the first real kernel, as "no kernel image is available". The check uses blocks of 256 and sizes that leave the last block partly used (257, 100000), so it also exercises the bounds guard every later kernel needs.
- **Tests.**
  - `run_cuda_tests` (CTest `cuda_tests`, built only with `LLM_CUDA=ON`) checks: sane device values; the peak formula on the T4's numbers; `CUDA_CHECK` naming the call and the error for an invalid device; `query_device` throwing on an invalid index; the launch check for n = 1, 256, 257 and 100000; and `launch_check` rejecting n ≤ 0.
  - `tests/python/test_cuda_device.py` compares `llm_device_info` with `nvidia-smi`, an independent source. Devices are matched by PCI bus id, because CUDA numbers them fastest first and nvidia-smi in PCI order. Name and compute capability must be equal. Memory is only bounded, CUDA's ≤ nvidia-smi's: nvidia-smi gives the board's full memory, while CUDA excludes what the driver reserves. Both values, and the memory clock from each source, go into `build/reports/cuda_device_vs_nvidia_smi.txt`.
  - Without the CUDA build the Python test skips. With `LLM_CUDA=1` (as `run.sh` exports it) a missing binary or nvidia-smi is a failure, so a GPU run cannot pass by skipping. The skip adds one to the expected skips of CPU runs: 4 in a full run, 1 in a fast one.
  - `test_kaggle_tools.py` checks that `run.sh` rejects `LLM_CUDA=ON`, and that `LLM_CUDA=1` with a nonexistent `CUDACXX` fails before any venv is created.
- **`llm_device_info`** (`src/cli/device_info.cpp`) prints the report and writes it with `--out`, even when a check fails. `run.sh` writes it to `reports/cuda_device.txt`, which comes back with the notebook output. It exits 1 if anything failed, including no GPU.
- **Checked on the dev PC (no NVIDIA GPU):** the default build configured from scratch builds with no warnings and passes CTest. The fast Python suite gives 146 passed and 1 skipped (the CUDA test), with 71 deselected. With `LLM_CUDA=1`, that skip becomes a failure as intended. `-DLLM_CUDA=ON` stops at configure time with the MinGW message. **Not checked: none of the CUDA code has been compiled.** The first T4 run is its first compile.
- **Open questions the first T4 run answers:** whether nvcc is on PATH in a GPU session and which CUDA 12.x it is; whether that nvcc accepts GCC 13.3 as host compiler (only CUDA 12.4 and later do; if not, point `CMAKE_CUDA_HOST_COMPILER` at an older gcc rather than using `-allow-unsupported-compiler`); and whether the driver's CUDA version is at least the runtime's. The same run (`fast` mode) also checks `fd700ee` (the 3 platform-independent tests) and `0c5b1ac` (the sitecustomize shadow) on Kaggle.
- **Status: first T4 run at `2408645` (2026-12-19, fast mode; RESULTS section 11).** The CUDA code compiled with no warnings. `cuda_tests` passed, `llm_device_info` reported both GPUs, and the launch check passed on each. The fast Python suite gave 146 passed and 1 failed. The session's report files were lost, so the record comes from the log. Answers to the open questions:
  - **The toolkit is CUDA 13.0 (nvcc 13.0.88), not 12.x.** It was on PATH at `/usr/local/cuda/bin/nvcc`. The ">= 12" check let it through. CLAUDE.md said "CUDA 12", so this was a deviation from the plan. Nothing in 10b depends on 12 specifically. **Closed (2026-12-19):** CLAUDE.md now says "CUDA 12 or newer", which matches the CMake check, so CUDA 13.0 is within the plan.
  - **nvcc 13.0 accepted GCC 13.3** as host compiler, with no extra flags.
  - **Driver 580.178.04 supports CUDA 13.0, and the runtime is 13.0**, so `runtime_version <= driver_version` holds.
  - **The session has two T4s.** The engine will use device 0.
  - **One assumption from the tests held on real hardware:** `cudaMemGetInfo`'s total equals `totalGlobalMem` (15636037632 bytes).
- **Fix after the T4 run (`be3c456`).** `test_device_info_matches_nvidia_smi` failed with a `KeyError`. The peak-bandwidth label was "peak dram bandwidth (computed: 2 x clock x bus width; not measured)", and the parser splits each line at its first `": "`, so the key was cut off at "computed". **Fix:**
  - The label is now "(computed as 2 x clock x bus width, not measured)".
  - The parser asserts that every device line holds exactly one `": "`, so a label like that fails with the line quoted rather than as a missing key later.
  - `test_parse_device_info_and_bus_key` parses this run's real output (two lines updated to the new format), with no GPU needed.
  - Shared-memory sizes are now printed in KiB: they showed as "0.0 MiB" and "0.1 MiB".

  For device 0, the comparison checks passed on the T4 before the `KeyError`, which came at the report line: bus id found in nvidia-smi, name, compute capability, the memory bound and the launch check. Device 1 was never reached, and no comparison report was written. The next GPU run covers both.

## GPU path (Phase 1)

### D22. GPU weight upload (11a) and the first kernel, embedding lookup (11b)
Approved 2026-12-19, with all four recommendations: embedding as the first kernel, a plain chunked `cudaMemcpy` (D7 superseded in part), `compute-sanitizer` in `run.sh`, and `-m "not slow or cuda"` for GPU runs.
- **Why embedding first.** It is a pure copy, so the GPU result must be bit-identical to the CPU's, with no tolerance to argue about. Any difference is a bug in the new setup: device pointers, offsets, copies, the test bridge. It also reads the uploaded weights. The table is the first tensor and the largest (1.05 GB for Llama), and with tied embeddings it is also `lm_head`. So a correct lookup is end-to-end evidence that the upload is right. Matmul follows separately, because "correct" there needs a tolerance discussion: fp32 accumulation on the GPU against the CPU's double (D11).
- **Upload (`src/model/gpu_weights.{h,cpp}`).** `DeviceWeights(file)` makes one `cudaMalloc` the size of the data section and copies the host buffer into it with plain `cudaMemcpy`, 64 MiB per call. A final `cudaDeviceSynchronize` follows: a copy from pageable memory may return before its DMA finishes, so this makes the timing cover the whole copy. Device pointers come from `WeightFile::weights_at(device_base)`, the same function that gives the host pointers (`weights()` is `weights_at(host_base)`). So the two cannot disagree. No per-tensor copies, no pointer fix-ups. Alignment: `cudaMalloc` returns at least 256-byte-aligned memory and every offset is a multiple of 256 (D6), so every device tensor is aligned. The upload uses the current device (`cudaSetDevice`); Kaggle's T4 sessions have two, and the engine uses device 0.
- **Why not D7's pinned staging buffer.** With **one** staging buffer it gains nothing: for pageable memory the driver already copies through its own pinned buffer. The speedup needs two buffers with overlapping copies, which is more code for a cost paid once per model load. That cost is not part of tokens/sec or time to first token. The upload time and GB/s are measured and recorded (`gpu_weights_<model>.txt`). If loading ever matters, double-buffered pinned staging comes then.
- **Memory budget (worked out from recorded numbers, not measured):** CUDA reported 15,526,068,224 bytes free on the T4 (RESULTS section 11). Llama's fp32 weights take 4,943,257,600, leaving about 10.6 GB (9.9 GiB). A 2048-token KV cache is about 134 MB (D14). TinyLlama's weights are 4.40 GB.
- **Separate types for device pointers.** `GpuWeights { ModelWeights device; }`: passing device pointers to a CPU op taking `ModelWeights` would compile and then crash, and the wrapper type prevents it. The host and device copies have separate lifetimes. The tests keep the `WeightFile` for the CPU reference; a GPU-only program can free it after the upload.
- **`DeviceBuffer` (`src/runtime/device_buffer.h`).** One `cudaMalloc`, freed by the destructor, move-only, so every allocation has one owner and is freed once, even when an exception unwinds. A zero-byte buffer holds no allocation. Out of memory throws a message naming the requested bytes and the device's free and total memory. `launch_check` (D21) now uses it in place of its local helper.
- **`CUDA_CHECK` now clears the last error before throwing.** `cudaGetLastError()` returns the most recent error from *any* runtime call, not just launches. A handled error, such as the deliberate out-of-memory in a test, would otherwise be returned again by the next launch's check and blamed on that kernel. Sticky errors (an illegal address inside a kernel) are not cleared by it: every later call keeps failing. The test `cuda_device_buffer_out_of_memory_names_sizes` checks the size message and that a launch right after the failed `cudaMalloc` succeeds.
- **Checking the upload without any kernel (`tests/gpu_weights_check.cpp`):**
  - The device base is 256-byte aligned.
  - Every `GpuWeights` pointer has the same offset from the device base as the matching `ModelWeights` pointer from the host base.
  - All of the device copy, read back in 64 MiB chunks, equals the host buffer byte for byte.
  - `--corrupt-byte N` flips byte N on the device after the upload. The readback must then report exactly that byte, with host and device values that are complements. This proves the comparison can fail.

  `tests/python/test_gpu_weights.py` runs it on two synthetic checkpoints in the fast suite (untied/unscaled, tied/Llama 3-scaled), the corruption at the first, a middle and the last byte, and both real models (slow). It compares the data size with an independent computation: file size minus the header's `data_offset`, read by `llmbin.py`.
- **`compute-sanitizer` memcheck.** It catches out-of-bounds and misaligned device accesses, which can pass a test silently, and leaks of `cudaMalloc` memory. `run.sh` looks for it on PATH, then next to nvcc, and logs the path or "not found". When found, `run_cuda_tests` runs under it after CTest, and `test_upload_under_compute_sanitizer` runs `gpu_weights_check` under it. Flags: `--tool memcheck --leak-check full --report-api-errors no --error-exitcode 1`. API errors are left out because `CUDA_CHECK` already turns them into exceptions and some tests cause them on purpose (invalid device, out of memory).
- **Test selection on GPU runs.** A new pytest marker `cuda` covers the CUDA test modules. In `fast` mode with `LLM_CUDA=1`, `run.sh` selects `not slow or cuda`: the fast suite plus the slow real-model GPU tests, without the 53-minute full run. With `LLM_CUDA=1`, every real checkpoint must download, as in full mode, so those tests cannot skip. The skip-or-fail rule is now shared: `cops.cuda_unavailable` and `cops.cuda_exe`.
- **Checked on the dev PC (no NVIDIA GPU), 11a:**
  - The default build has no warnings and passes CTest.
  - The fast suite gives 146 passed and 6 skipped (the CUDA tests).
  - `-m "not slow or cuda"` collects 154 tests, which include the two real-model upload tests.
  - The host code that calls CUDA (`gpu_weights.cpp`, `gpu_weights_check.cpp`, `test_cuda.cpp`) compiles with `-Wall -Wextra -Wpedantic` against a stub `cuda_runtime.h` that only declares the functions used: a syntax and type check, nothing more.
  - **Not compiled with nvcc or run;** the T4 run is the first.
- **Embedding kernel (11b, `src/kernels/cuda_ops.{h,cu}`).** `llm::cuda::embed` has the CPU op's arguments, but they are device pointers. The design:
  - One block per token, 256 threads. Thread `i` copies elements `i`, `i+256`, and so on.
  - Neighbouring threads touch neighbouring addresses, so each warp's 32 reads and writes combine into a few wide transactions (coalescing). Every thread of a block reads the same `tokens[t]`, which the hardware serves as one broadcast.
  - Row starts are computed in 64 bits. `vocab × dim` is 262,668,288 for Llama, inside int32, but a larger model would not be.
  - The op launches on the default stream and returns without waiting. Launch errors throw; errors inside the kernel appear at the next synchronizing call. `T = 0` launches nothing, since a zero-block launch is an error. Wider `float4` loads are Phase 3 work.
- **Token ids are checked on the host.** A kernel cannot throw, and a bad id would read outside the table: garbage, or an illegal-address error that poisons the CUDA context. `llm::cpu::check_embed_tokens` is the check that `llm::cpu::embed` now runs before copying anything (so a failed call no longer leaves rows partly written). Whoever copies ids to the device runs it on the host first: the C bridge now, the forward pass later. Sharing it keeps the CPU and GPU messages identical. The kernel's header states that it trusts the ids.
- **C bridge (`src/kernels/cuda_c_api.{h,cpp}` → `libllm_cuda_ops.so`).** It is a separate library with its own ABI version (1) and `llm_cuda_last_error`, so `llm_ops` stays exactly as it was, on Windows too. The functions take **host** arrays: copy in, run, synchronize, copy back. That keeps the ctypes tests shaped like the CPU ones. The engine itself will call `llm::cuda::*` with device pointers. It follows the same rules as `c_api.cpp`: no exception crosses the boundary, and the error buffer is a `thread_local char[]` with no destructor. Python: `cops.CudaOps` and the `cuda_ops` fixture.
- **Embedding tests: bit-identical, not a tolerance**, because a lookup is a copy. Bits are compared (`view(uint32)`), so signed zeros and NaN payloads count.
  - `test_cuda_embed.py` compares with the CPU op and numpy `table[tokens]` for dims 1, 7, 255, 256, 257 and 2048 × T 1, 5 and 300. Every way the 256-thread loop can end is covered: fewer elements than threads, exactly one pass, one element into a second pass. Ids include 0, vocab−1 and repeats.
  - Also tested: special bit patterns copied exactly (±0, subnormals, ±inf, NaN payloads); T = 0; ids −1 and `vocab` rejected with exactly the CPU's message, with the bridge still usable afterwards.
  - C++ (`run_cuda_tests`): `cuda_embed_matches_cpu_bitwise` (dim 257) and argument errors.
  - Real models: `gpu_weights_check` looks up ids {0, 1, 2, vocab/2, vocab−2, vocab−1, 0} in the **uploaded** table. It requires the CPU lookup's exact bits from the host table, for the synthetic checkpoints and both real models.
- **Checked on the dev PC, 11b:**
  - The default build passes CTest.
  - The fast suite gives 146 passed and 28 skipped (the CUDA tests), including the CPU embed tests after the `check_embed_tokens` change.
  - `cuda_c_api.cpp`, `gpu_weights_check.cpp` and `test_cuda.cpp` compile against the stub header.
  - `cuda_ops.cu` (the kernel itself) cannot be compiled here even that way. **Nothing in 11a or 11b has been compiled with nvcc or run;** the T4 run is the first.
- **Status: T4 run at `fe52e5b` (2026-12-19, fast with `LLM_CUDA=1`; RESULTS section 13).**
  - **Build and tests:** the first nvcc build of 11a and 11b had no warnings. `compute-sanitizer` was found next to nvcc. `run_cuda_tests` under memcheck: 10 tests, 0 errors, 0 bytes leaked. pytest (`not slow or cuda`): **176 passed, 0 failed, 0 skipped**, with every CUDA test running, including `gpu_weights_check` under `compute-sanitizer` and both real models.
  - **Upload, measured:** Llama 3.2 1B, 4,943,257,600 bytes in **1.075 s (4.60 GB/s)**; TinyLlama, 4,400,193,536 bytes in **1.010 s (4.35 GB/s)**. Every pointer was at the right offset, the readback was identical, and the embedding lookup from the uploaded table was bit-identical to the CPU's.
  - **What that says about the D7 change:** the plain pageable copy costs about one second per model load, once. This run does not show how much pinned double-buffering would save, because that path was not measured. At this cost it stays deferred.
  - **The colon-parser fix (`be3c456`) is verified on GPU:** `test_device_info_matches_nvidia_smi` passed for both T4s and wrote its comparison report.

### D23. The first fp32 kernels: RMSNorm (12a) and SiLU-multiply (12b), and the GPU tolerance rule
Approved 2026-12-19, with the bound below, before anything was measured.
- **Tolerance rule for fp32 CUDA kernels.** These kernels cannot be bit-identical to the CPU ops: the CPU sums in double (D11), the GPU in fp32 and in another order. Every such kernel is compared with its **CPU op**, the more accurate reference, on every element: **at most 4 ULP and err/ref ≤ 1e-6** (`GPU_MAX_ULP`, `GPU_MAX_REL` in `tests/python/helpers.py`).
  - **Basis:** HF's own fp32 RMSNorm is up to 3 ULP from exact (RESULTS section 2), so a GPU kernel should be no worse than HF's.
  - **Why two measures:** err/ref alone hides large relative errors on small outputs; ULP alone says nothing about where the errors sit in a row.
  - **Also reported:** ULPs against an exact float64 computation, and the error against HF on real activations.
  - **If a measurement exceeds the bound,** we write down why before changing anything (D13).
  - **Superseded for RMSNorm (2026-12-21):** RMSNorm missed 4 ULP on the T4. It now must equal its fp32 model bit for bit and stay within `worst_case_ulp(dim)` of the CPU op (the decision at the end of this entry). The 4-ULP bound then applied only to SiLU-multiply, until D26 16a (2026-12-22) moved SiLU to exp_rn with its own fp32 model and derived bound; `GPU_MAX_ULP` is gone.
- **Compiler settings.** No `--use_fast_math`. nvcc's defaults give correctly rounded `sqrtf` and division, and `expf` within 2 ULP. Contraction of `a*b + c` into one fused multiply-add stays on: it rounds once instead of twice, which only makes results more accurate. It does mean the GPU's sum of squares is not the same expression as a naive fp32 loop.
- **RMSNorm kernel (12a, `llm::cuda::rmsnorm`).** One block per row, 256 threads.
  - Each thread sums the squares of elements `i`, `i+256`, … in fp32.
  - The 256 partial sums are added in a **tree reduction** in shared memory: 128 threads add pairs, then 64, …, then 1, with `__syncthreads()` after each step so no thread reads a partial sum before it is written.
  - Every thread then reads the total and computes the same `inv_rms = 1 / sqrtf(sum / dim + eps)`. That needs no extra broadcast step, and it is the same value in every thread.
  - Each thread scales its own elements as `w[i] * (x[i] * inv_rms)`, HF's order of operations.
- **RMSNorm properties.**
  - The reduction order is fixed, so the same input always gives the same bits.
  - Each row is one block and does not depend on T, so a row computed alone (decode) gives the same bits as in a batch (prefill), as on the CPU (D13).
  - **In place** (`out == x`) is safe: every read for the sum happens before the first barrier, and afterwards each element is read and written by the same thread. So `x` and `out` are not `__restrict__`.
  - Warp shuffles (`__shfl_down_sync`) instead of shared memory, and vectorized loads, are Phase 3 work.
- **RMSNorm tests (`tests/python/test_cuda_rmsnorm.py`).**
  - The CPU test's nine cases (normal, tiny, large, outlier, zero rows; dims 1 to 8192), plus dims 7, 255, 256 and 257 at T = 1 and T = 92, against the bound. Report: `cuda_rmsnorm_random_vs_cpu.txt`.
  - Bit-identical when repeated; rows 0, 45 and 91 of a batch of 92 bit-identical when computed alone; in place bit-identical to out of place.
  - T = 0, and `eps < 0` rejected with the CPU's message.
  - **Real activations (slow + cuda):** every RMSNorm of both models on HF's captured inputs, against the CPU op (the bound) and HF (reported). Reports: `cuda_rmsnorm_real_*`.
  - C++: `cuda_rmsnorm_matches_cpu_within_bound`, out of place and in place, so `compute-sanitizer` checks the kernel's accesses. Also argument errors.
- **Bridge:** `llm_cuda_rmsnorm` takes host arrays like the CPU op. If `out == x` on the host, the kernel also runs in place on the device. ABI version 2.
- **SiLU-multiply kernel (12b, `llm::cuda::silu_mul`).** One thread per element, with a 64-bit index (n is T × hidden_dim). Consecutive threads read consecutive elements, so accesses are coalesced. It computes the CPU op's expression in fp32: `g / (1.0f + expf(-g)) * up`. `out` may be `gate` or `up`: each element is read and then written by the same thread. The grid is checked against the 2^31 − 1 block limit. The bridge's `llm_cuda_silu_mul` writes into the matching device buffer when `out` is `gate` or `up` on the host. ABI version 3.
- **Where SiLU's ULP bound applies.** err/ref ≤ 1e-6 holds on every element. The 4-ULP bound holds in the **ULP domain: |gate| ≤ 20, and gate is 0 or a normal fp32 number.**
  - **|gate| ≤ 20** was in the approved plan. It is the range where HF's fp32 result was measured within 2 ULP of exact (D13). Below gate ≈ −88, `expf(-g)` overflows and the result is −0 where the exact value is a subnormal: HF's "1572 ULP" case, under 1e-37 in absolute terms.
  - **"0 or normal" was added on 2026-12-19, before any GPU measurement.** The special-value test was checked on the dev PC with numpy's float32 evaluation of the same expression standing in for the GPU. That check found that for a **subnormal gate**, the fp32 intermediate `g / 2` underflows: half of the smallest subnormal rounds to 0. So the result is ±0, or NaN when `up` is ±inf. The CPU's double intermediate keeps the value (e.g. 2.4e-7 for gate 1e-45, up 3.4e38). HF's fp32 `silu` underflows the same way, so this is a property of fp32 arithmetic, not of the kernel.
  - **Outside the domain** the tests are stricter: for the special values, whose fp32 results are exactly determined (±0, ±inf, NaN, ±1e-45, ±3.4e38), the GPU must equal the fp32 expression bit for bit, with NaN in the same places.
  - **What the stand-in showed:** on 200,000 uniform gates in [−20, 20], numpy float32 was at most 3 ULP from the CPU op. That shows the fp32 expression itself fits the bound. It is not a GPU measurement, since CUDA's `expf` is a different implementation.
- **SiLU-multiply tests (`tests/python/test_cuda_silu_mul.py`).**
  - **Random inputs against the bound:** the CPU test's gates (normal × 4 plus 0, ±1e-30, ±20, ±88, ±100, −1000), uniform [−20, 20], and n = 1, 257 and 92 × 8192. The report `cuda_silu_mul_random_vs_cpu.txt` gives the max ULP inside and outside the domain, err/ref, and ULP against exact.
  - **Special values and aliasing:** all 81 pairs of special values, with the checks above. Writing into `gate` or `up` gives the same bits as a separate output. n = 0 works.
  - **Real activations (slow + cuda):** every layer's `gate`/`up` → `mlp_act` for both models, against the CPU op (the bound) and HF (reported), with the largest |gate| seen. Reports: `cuda_silu_mul_real_*`.
  - **C++:** `cuda_silu_mul_matches_cpu_within_bound` (n = 1000, gates −20…20, out of place and into gate) and argument errors, under `compute-sanitizer`.
- **Checked on the dev PC, 12a and 12b:**
  - The default build passes CTest, and the fast suite passes with the CUDA tests skipping.
  - The C++ host files compile against the stub header.
  - The SiLU test logic was checked against the numpy float32 stand-in, as above.
  - **The kernels have not been compiled with nvcc or run;** the next T4 run is their first.
- **Status: T4 run at `f1e7a38` (2026-12-19, fast with `LLM_CUDA=1`; RESULTS section 14). RMSNorm missed its bound once.**
  - **Build and tests:** fresh configure, no warnings. `run_cuda_tests` under memcheck: 14 tests, 0 errors, 0 bytes leaked. pytest: **184 passed, 1 failed**.
  - **SiLU-multiply passed everywhere:** at most 3 ULP from the CPU op inside the ULP domain, on random inputs and on every real `mlp_act`. Worst err/ref 1.341e-07.
  - **RMSNorm:** the random cases, and all 33 Llama norms, were at most 3 ULP. Of the 45 TinyLlama norms, 43 were at 3 ULP, `layer05.ffn_norm` was at exactly 4, and **`layer06.attn_norm` was at 5 ULP against the approved 4**. Its err/ref was 1.397e-07, well inside 1e-6.
  - **The bound has not been changed** (the D13 rule). The test fails at `f1e7a38`.
- **Why it missed (analysis, 2026-12-21).**
  - **What could not be checked.**
    - The run saved reports, not tensors.
    - HF's captured activations differ between this PC and Kaggle's Linux machines. The CPU-op-vs-HF RMSNorm reports differ in 7 of the first 16 TinyLlama norms (dev PC `build/reports` vs `0c5b1ac`).
    - So the failing row cannot be rebuilt here. For that element, the error split and HF's ULP on the same row are **not known**.
    - Everything below uses `tools/rmsnorm_fp32_model.py` (report `rmsnorm_fp32_model.txt`) on this PC's HF activations: a numpy model of the kernel's arithmetic that is exact to the bit.
  - **The model against the T4.** It reproduces all 17 rows of the T4's random-case report exactly: max ULP, err/ref, ULP vs exact, CPU vs exact. It does so with and without FMA contraction, so those rows cannot tell which one nvcc used. This is consistent with the GPU executing the model's arithmetic; it is not a bitwise check.
  - **How the error splits.** Let y be the exact result, u = 2⁻²⁴ (fp32's unit roundoff) and m ∈ [1, 2) the mantissa of |y|. Then, in ULPs of y:

    GPU − CPU = **shared** + **elem** − **cpu**

    - **shared** = (inv_rms relative error) × y / ulp(y) = (inv_rms error / u) × m/2. It is one relative error per row, and counts the most for elements near the top of their binade.
    - **elem**: the two per-element fp32 roundings. `x·inv` is at most 1 ULP of y; the final `w·()` is at most 0.5. So elem ≤ 1.5 ULP.
    - **cpu**: the CPU op's own rounding, at most 0.5 ULP.

    So **a 5-ULP element needs shared ≥ 3 ULP: an inv_rms relative error above 3u, at m close to 2.** The T4's failing row must have had one, whatever its other details.
  - **Measured with the model:**
    - *Unperturbed real activations* (7,581 rows): at most 3 ULP from the CPU op, including `layer06.attn_norm` and `layer05.ffn_norm`.
    - *Activation-like rows* (each real row perturbed by a relative 1e-3 Gaussian, to sample fresh roundings): over 485,184 rows from every norm, at most 4 ULP (427 elements), with inv_rms error at most 2.95u.
    - *`layer05.ffn_norm` ×1000* (101,000 rows): **5 ULP on 3 elements in 2 rows**. One splits as shared −3.23, elem −1.30, cpu +0.47 ULP (sum error −3.94u, inv_rms error +3.32u, m = 1.94).
    - *`layer06.attn_norm` ×1000*: at most 4 ULP (inv_rms error up to 3.21u).
    - In each of the 12 elements the report splits (the largest three of each sample), the shared part is 2.86–3.45 ULP and m ≥ 1.85.
  - **HF against the same CPU op** on this PC's activations reaches **4 ULP** (5 elements: 2 TinyLlama, 3 Llama). On `layer06.attn_norm` it reaches 3. D23 based "4 ULP" on HF's 3 ULP from random inputs; on real activations HF's own fp32 RMSNorm reaches the bound itself.
- **Worst case from an fp32 error analysis** (dim 2048, 256 threads, first order in u):
  - **The sum of squares.** Each thread adds 8 squares by FMA, and the first FMA rounds the square, so a term passes through up to 8 roundings there. The tree adds log₂ 256 = 8 more. Every term is ≥ 0, so the sum's relative error is ≤ 16u, with no cancellation to amplify it.
  - **inv_rms.** `/ 2048` is exact. `+ eps` adds u, giving ≤ 17u. `sqrtf` halves that and rounds: ≤ 9.5u. The division rounds again: **≤ 10.5u**.
  - **Per element.** `x·inv` adds u, and the final `w·()` adds at most 0.5 ULP.
  - **In ULPs.** A relative error r is at most r/u ULPs, reached when m → 2. So GPU vs exact is < 11.5 + 0.5 = 12 ULP. The CPU op adds ≤ 0.5, so **|GPU − CPU| ≤ 12 ULP** for dim 2048.
  - **Other dims.** In general the bound is ⌊(⌈dim/256⌉ + 8 + [dim not a power of 2] + 1)/2 + 4⌋: 24 at dim 8192, 9 for dim ≤ 256 (loose there, since adding a zero in the tree is exact). It is `worst_case_ulp()` in the script.
- **Conclusion.**
  - **5 ULP is within what this fp32 algorithm permits** (worst case 12), and the model produces it on activation-like rows. The approved 4 came from HF's random-input measurement, not from an analysis of this kernel, and it was too tight for it.
  - **One question is open.** Under the model, 5-ULP rows are rare: 2 in about 687,000 sampled rows. At that rate, a 5 in the T4's 7,581 rows has about a 2% chance. So either the T4 met an unlucky row, or the GPU's inv_rms is less accurate than the model's. Only a bitwise comparison of the GPU with the model on real activations, run on the T4, can tell the two apart. **Closed 2026-12-21 (status at `498fedf`, below):** the GPU equals the model bit for bit, and the row is the BOS row, whose few massive activations make large sum errors far more likely than the ~2% estimate assumed.
  - The next step (a new bound or a kernel change) is proposed separately and waits for approval.
- **Decision (approved 2026-12-21): a bitwise model check plus the analytic bound.** This replaces the 4-ULP bound for RMSNorm. SiLU keeps 4 ULP.
  - **The kernel's arithmetic is written out.** Every fp32 operation is an explicit round-to-nearest intrinsic: `__fmaf_rn` for the sum of squares, `__fadd_rn` in the tree, `__fdiv_rn` and `__fsqrt_rn` for inv_rms, `__fmul_rn` for both scalings. The result then depends only on the source, not on nvcc's contraction or precision flags. These are the operations nvcc should already have emitted, so the accuracy is not expected to change.
  - **Rule 1: bit for bit equal to the fp32 model** (`model_rmsnorm` in `tools/rmsnorm_fp32_model.py`), on every random case and every real norm of both models. This is the correctness check. Any wrong index, missing barrier or change of order shows up at once, with no tolerance to argue about. **If it fails on the T4, we stop:** the analysis would not describe what the GPU executes, and the next step is reading the compiled code (SASS).
  - **Rule 2: against the CPU op, at most `worst_case_ulp(dim)` ULP** (12 at dim 2048) **and err/ref ≤ 1e-6.** This is the accuracy check. It is the derived worst case above, not a measured margin. err/ref stays at 1e-6: the analysis bounds the relative error by about 13u ≈ 7.7e-7.
  - **Why this rather than fp64 accumulation.** fp64 would make about 3 ULP provable, but 5 ULP is not a defect of fp32: HF's own RMSNorm reaches 4 on real activations. Phase 3 rewrites this kernel anyway, and a bitwise model plus a derived bound carries over to the rewrite. fp64's cost on the T4 (1/32 rate) was not measured.
  - **The reports now give, for the worst element of each real norm,** the shared/elem/cpu split, the row's sum and inv_rms errors, the mantissa, and HF's ULP against the CPU op at that element and over its row. Those were the values the `f1e7a38` run could not supply.
  - **Tests.**
    - `test_cuda_rmsnorm.py`: both rules on the random cases and on every real norm. The report gains `bits_off_model` and `bound` columns.
    - `test_rmsnorm_model.py` (fast, no GPU), which checks the model itself, since it is now an oracle:
      - its fma equals exact rational arithmetic rounded once, on 4,000 pairs spread over exponents;
      - its rounding breaks ties to even;
      - it stays within `worst_case_ulp(dim)` of the CPU op on the CUDA test's cases;
      - `worst_case_ulp` gives D23's values.
    - C++ `cuda_rmsnorm_matches_model_bitwise_and_cpu_within_bound`: a host copy of the arithmetic (`std::fma` and ISO C++ float operations, each rounded once; the build has no `-march` or contraction). The device must equal it bit for bit, and be within 10 ULP (`worst_case_ulp(257)`) of the CPU op, under `compute-sanitizer`.
  - **Checked on the dev PC (no GPU):**
    - The default build passes CTest. The fast suite gives 150 passed and 33 skipped (the CUDA tests).
    - `test_cuda.cpp` compiles against a stub `cuda_runtime.h` with `-Wall -Wextra -Wpedantic`.
    - Every new test path was driven with a stand-in GPU that returns the model's output: all pass on the random cases and on both models' real norms. A single flipped bit fails with the "stop" message.
    - **The kernel with intrinsics has not been compiled by nvcc;** the next T4 run is its first.
- **Status: T4 runs at `498fedf` (2026-12-21, two fast runs with `LLM_CUDA=1`; RESULTS section 15). RMSNorm is done.**
  - **Both runs passed:** fresh configure, no warnings, memcheck 14 tests with 0 errors and 0 bytes leaked, **189 passed, 0 failed, 0 skipped**.
  - **Bit for bit equal to the fp32 model** in all 17 random cases and all 78 real norms, and in the C++ host-model test under memcheck. So the GPU executes exactly the arithmetic the analysis describes: the stop condition did not trigger.
  - **Within `worst_case_ulp(dim)` everywhere.** The worst is still TinyLlama `layer06.attn_norm` at 5 ULP (bound 12).
  - **The intrinsics changed no result.** Max ULP, err/ref vs the CPU op and err/ref vs HF are identical to `f1e7a38` on every random case and every real norm, so nvcc's code there already performed these round-to-nearest operations.
- **The open question, closed: the failing row is the BOS row.** With the GPU known to equal the model, the reports split the T4's own worst elements (every norm's, in RESULTS section 15):
  - **`layer06.attn_norm`, row 0, col 101: 5 ULP = shared +3.49 + elem +1.13 − cpu −0.38.**
    - The sum of squares is −5.01u off and inv_rms is +3.61u off, at m = 1.93: exactly the profile D23 required (shared ≥ 3 ULP, inv_rms error > 3u, m near 2).
    - **HF is 1 ULP from the CPU op at that element, and 2 at most on that row.**
  - **`layer05.ffn_norm`, row 0, col 459: 4 ULP** = shared +2.38 + elem +1.18 − cpu −0.44 (sum −2.65u, inv_rms +2.43u). **HF is also 4 ULP from the CPU op at this very element.**
  - **The other 76 norms' worst elements:** 3 ULP each, shared 1.19–2.09, elem 0.66–1.37, m ≥ 1.71. 13 of all 78 worst elements are in row 0.
- **Why row 0** (`tools/rmsnorm_fp32_model.py --bos-only`, report `rmsnorm_fp32_model_bos.txt`, on this PC's TinyLlama activations):
  - **A few terms dominate.** In the BOS row the largest x² holds 63.8% of the sum of squares and the largest three hold 99.2%. In the other rows the largest holds 4.65% at the median and 25% at most (`layer06.in`; `layer05.resid_mid` is similar).
  - **So the errors do not average out.** Every rounding on the dominant terms' path through the thread loop and the tree is about u times nearly the whole sum. Over 5,000 perturbed copies, row 0's sum error averages 1.29u (max 4.82u) against 0.60u (max 2.50u) for row 50. 13 copies of row 0 had an inv_rms error above 3u; none of row 50 did.
  - **What that means for the ~2% estimate.** It weighted every row equally, so it underrated the BOS rows. Every norm has a BOS row; TinyLlama has 45 norms; and a 5-ULP element needs inv_rms error > 3u. So a 5 somewhere in one run is no longer surprising.
  - **What the model was missing locally.** The T4's own row 0 of `layer06.attn_norm` (Kaggle's HF input) has a sum error of −5.01u, larger than the 4.82u seen in this PC's samples. It is a sample from the same tail.
- **What carries over to the next kernels.**
  - The rule "bitwise against an fp32 model, plus a bound derived for the algorithm" is the template for matmul (D24).
  - **Real activations have structure** (massive activations in the BOS row) that random inputs and per-row averages do not show. Bounds must come from the analysis, not from measured margins.

### D24. Naive CUDA matmul (13): one warp per output, checked bit for bit against its fp32 model
Approved 2026-12-21, before anything was measured: warp per output with the shuffle reduction; bit for bit against the fp32 model; the bound γ_n·Σ|x·w| + ulp(y_cpu) on every element; no err/ref gate (reported only).
- **What it computes.** `llm::cuda::matmul(x, W, T, in, out, y)`: y[t, o] = Σ_k x[t, k]·W[o, k], with W in HF's `[out, in]` layout and all pointers on the device. It is one function for every projection and for the tied `lm_head`.
- **Argument checks are shared.** `llm::cpu::check_matmul` is the CPU op's checks pulled into one function (shapes, null pointers, y not overlapping x). The CUDA op and the bridge both call it, so the messages are identical, as with `check_embed_tokens` (D22). It only compares pointers, so device pointers can be checked too. The CUDA op also requires T ≤ 65,535, the grid's y limit.
- **Kernel: one warp (32 threads) per output.**
  - **Grid.** Blocks of 256 threads hold 8 warps, so 8 outputs per block. The grid is (⌈out/8⌉, T).
  - **Lane sums.** Lane j accumulates k = j, j+32, … in ascending order with `__fmaf_rn`. At each step the warp reads 32 consecutive floats of W's row and of x's row: one 128-byte transaction each (coalesced).
  - **Shuffle tree.** The 32 partial sums are added in 5 steps of `__shfl_down_sync` with `__fadd_rn`, at offsets 16, 8, 4, 2, 1, and lane 0 writes y. Lanes exchange registers directly: no shared memory and no barrier.
  - **Partly used last block.** A warp whose output is past the end returns before the shuffles. Its output index is the same for all 32 lanes, so a warp leaves whole, and the full-mask shuffle never waits on a lane that has left.
  - **Every operation is round-to-nearest,** so the result depends only on the source (as RMSNorm, D23).
- **Why one warp per output, not one thread per output.**
  - **Memory.** One thread per output has neighbouring threads reading W rows `in` floats apart, so nothing coalesces.
  - **Accuracy.** A term then passes through up to `in` roundings, against ⌈in/32⌉ + 5 here: 8192 vs 261 at in = 8192, a 31× tighter worst-case bound.
  - **Cost.** One new idea, the shuffle reduction.
  - **What waits for Phase 3:** shared-memory tiling, reusing a W row across tokens in prefill, wider loads, and the comparison with cuBLAS. No speed is measured here; that is Phase 2 (`bench/`).
- **Rule 1: bit for bit equal to the fp32 model** (`model_matmul` in `tools/matmul_fp32_model.py`, built on `fma32` in `tools/rmsnorm_fp32_model.py`). This is the correctness check.
  - Every element of the random shapes.
  - For each real matmul, every row and a fixed set of 256 output columns (`sample_cols`): the first and last 8, both sides of the first block boundaries, and the rest drawn with a fixed seed.
  - **If it fails on the T4, we stop,** as for RMSNorm.
- **Rule 2: the error bound, on every element.** |y_gpu − y_cpu| ≤ γ_n·Σ_k|x_k·w_k| + ulp(y_cpu), with n = ⌈in/32⌉ + 5 and γ_n = n·u/(1 − n·u), u = 2⁻²⁴. That gives n = 69 at in = 2048, 181 at 5632 and 261 at 8192.
  - **Where it comes from.** It is the standard worst case for a sum in which each term passes through at most n roundings: the lane's fmas (the first rounds the product), then the 5 tree levels. The CPU op adds at most half an ULP, plus a double-precision error far below it; one full ULP covers both.
  - **Why Σ|x·w| and not |y|.** A dot product can cancel: a small y can still carry the rounding error of large terms. So a ULP bound, or err/ref, is the wrong tool for matmul. The random test includes a case built to cancel (x = [a, −a], W rows = [w, w]): every exact y is 0, while the terms are large.
  - **No err/ref gate.** The bound divided by max|y| can legitimately exceed 1e-6, and HF's own fp32 matmul reached 8.2e-7 (D13). err/ref is reported against the CPU op and against HF.
- **Also reported: k_eff** = max |y_gpu − y_exact| / (u·Σ|x·w|), the effective number of roundings, next to its bound n and to √n, the typical size of a random walk. It shows how far real data sits from the worst case, without turning a measured margin into a gate (the D23 lesson). Since batch 14 the reports also give, for the element where k_eff peaks, its row and column (`k_eff_at(t,o)`) and `top3%`, the share of that element's Σ|x·w| held by its 3 largest terms. A high top3% means a few huge inputs dominate, so the roundings cannot average out.
- **The model itself is tested** (`tests/python/test_matmul_model.py`, fast, no GPU):
  - `fma32` equals exact rational arithmetic rounded once, on 4,000 triples including near-total cancellation and fp32-subnormal results;
  - `model_matmul` equals a separately written scalar implementation in exact rationals, lane by lane and step by step through the tree;
  - selecting rows and columns gives the same bits as the full model;
  - the model stays within rule 2 of the CPU op, including the cancelling case;
  - `roundings()` and `sample_cols()` give the values stated here.
- **The model's fma, made fast enough for real matmuls.** a·b is exact in double, so s = a·b + c rounds at most once there. Rounding s to fp32 is then correct unless that add rounded **and** s lies exactly on an fp32 midpoint, or in the fp32 subnormal range, where the grid differs.
  - **Finding the candidates.** A double whose low 29 mantissa bits are 1000…0 is an fp32 midpoint, so one integer test finds them.
  - **Redoing only what needs it.** Only the candidates get the TwoSum test of whether the add rounded, and only those that did are redone in exact rationals.
  - **Why that matters on real data.** Weights from bf16 have 8 significant bits, so exact midpoints (true ties, which round-half-even already handles) are common there. Sending every midpoint to the exact path made one Llama `q_proj` check (92 rows × 256 columns) take 8.5 s on the dev PC. With the TwoSum filter it takes 1.0 s, and a `down_proj` 3.8 s instead of 20.6 s.
  - This replaced the D23 version, which computed TwoSum on every element. The model tests, RMSNorm's included, pass on the new one.
  - **Cost on GPU runs.** The real-activation matmul tests run the model on about 2.7 million outputs for Llama (16 layers × 7 matmuls × 256 columns × 92 rows, plus the logits) and 4.0 million for TinyLlama, so they add a few minutes to a `fast` T4 run.
- **CUDA tests** (`tests/python/test_cuda_matmul.py`):
  - **Random shapes:** the CPU test's Llama shapes plus shapes that end the 32-lane loop and the 8-output blocks in every way (in = 1, 5, 31, 33, 100; out = 1, 7, 9, 257), and the cancelling case. Report: `cuda_matmul_random_vs_cpu.txt`.
  - **Special values:** ±0, ±inf, NaN, ±3e38 (overflow), 1e-45. NaN must appear in the same places, and every other element must have the model's bits; the NaN payload is not modelled.
  - **Repeatability and row independence:** repeated runs give the same bits; rows 0, 45 and 91 computed alone equal the same rows of a batch of 92 (decode == prefill).
  - **Arguments:** T = 0 works, and overlap and bad shapes are rejected with exactly the CPU op's messages.
  - **Real activations (slow + cuda):** every q, k, v, o_proj, gate, up, down and the logits of both models, each fed HF's captured input, under both rules. Report: `cuda_matmul_real_*`.
  - **C++** `cuda_matmul_matches_model_bitwise_and_cpu_within_bound` (T = 3, in = 100, out = 19: a partly used last pass and a partly used last block) and `cuda_matmul_rejects_bad_arguments`, both under `compute-sanitizer`.
- **Bridge:** `llm_cuda_matmul` takes host arrays. It runs `check_matmul` on the host pointers before copying anything, then copies x and W in and y out. ABI version 4.
- **Checked on the dev PC (no GPU):**
  - The default build passes CTest. The fast suite gives 156 passed and 37 skipped (the CUDA tests). A GPU run's selection, `-m "not slow or cuda"`, collects 201 tests.
  - `test_cuda.cpp` and `cuda_c_api.cpp` compile against a stub `cuda_runtime.h` with `-Wall -Wextra -Wpedantic`.
  - **Every CUDA test path was driven with a stand-in GPU** that returns the model's output (on real matmuls: the model on the sampled columns, the CPU op elsewhere). Every test passes, including both models' real matmuls. A flipped bit fails each random case with the "stop" message.
  - The stand-in's numbers are not measurements and are not recorded.
  - **The kernel has not been compiled by nvcc;** the next T4 run is its first.
- **Status: T4 run at `1b711f1` (2026-12-21), passed.** This was the first nvcc build of the kernel. Clean build; `run_cuda_tests` under memcheck ran 16 tests, 0 failed, with 0 errors and 0 bytes leaked; pytest gave **201 passed**, 0 failed (RESULTS section 16).
  - **Rule 1 held everywhere:** `bits_off_model` is 0 in all 12 random cases, in every real matmul (113 for Llama, 155 for TinyLlama, 256 sampled columns × every row), and in the C++ test.
  - **Rule 2 held with a wide margin:** at most 0.223 of the bound on the small random cases and 0.123 on real data (TinyLlama `layer00.k`).
  - **k_eff vs n vs √n.**
    - On random data k_eff is at most 1.04, far below √n (8.31 at in = 2048).
    - On real data the per-projection medians are 0.96 to 3.85. gate, up and TinyLlama's q are the highest (3.3 to 3.9); v and o_proj are the lowest (0.96 to 1.21).
    - One matmul exceeds √n: Llama `layer01.down` at 25.78, against √n = 16.16 and n = 261, so 0.098 of the bound.
    - Likely cause (unconfirmed): the same as RMSNorm's BOS row (D23). A few huge inputs dominate Σ|x·w|, so the roundings don't average. Layer-1 down_proj is where Llama's massive activations arise. The report doesn't give the worst element's row or terms, so this is not checked. Batch 14 adds both to the reports (`k_eff_at(t,o)`, `top3%`), so the next T4 run can confirm or refute it. **Confirmed at `5a37dfb`** (RESULTS section 17): `layer01.down` peaks at row 0 (BOS), column 904, where 3 of the 8192 terms hold 91.2% of Σ|x·w|. The other down_proj layers above k_eff 4 also peak in row 0 (top3% 47–94%), while those with top3% ≤ 17% stay at k_eff ≤ 1.9.
    - This is the case the D23 lesson warned about: a gate set at a "typical" √n-based margin would have failed here, on correct code.
  - **err/ref (reported, not gated).**
    - Against the CPU op it is at most 6.3e-07 on real data. Against HF it is at most 1.27e-06, both on Llama `layer01.down`.
    - The cancelling random case reaches 8.7e+07, as designed. That is why err/ref is not a gate for matmul.
  - **Time:** the two real-activation tests took 481.5 s of the 581.44 s pytest run, nearly all of it the host-side model. If GPU runs become too slow, the first lever is fewer sampled columns, not a weaker rule.
  - **Every other report** is byte-identical to `498fedf`'s, apart from the environment and the weight-upload rate.

### D25. CUDA attention and the pieces it needs (14: RoPE, KV cache, exp; 15: attention)
Plan approved 2026-12-21:
- **Order:**
  - Batch 14: RoPE, the GPU KV cache and our own exp, one commit each, checked in one T4 run.
  - Batch 15: the naive attention kernel alone.
- **Attention's derived bound** is written here before batch 15's T4 run.

**14a. RoPE kernel.**
- **Design:**
  - One thread per rotated pair (t, h, i), i < head_dim/2. The thread reads x[i] and x[i+half] and writes both, so in place is safe.
  - Consecutive threads take consecutive i, so reads are coalesced.
  - cos/sin are the CPU's table (`rope_cos_sin`, computed on the host as in D12). They are not computed with the device's `cosf`/`sinf`, which are not correctly rounded: at position ~2000 one ULP of the angle is ~1e-4 (D12).
  - The engine will upload the table for all 2048 positions once (1 MB for head_dim 64) when the GPU forward pass is built. The bridge copies the rows each call needs.
- **Arithmetic:**
  - It is the CPU op's, which is HF's: `__fadd_rn(__fmul_rn(a, c), __fmul_rn(-b, s))`.
  - The intrinsics matter here. By default nvcc contracts `a*c + (-b)*s` into `fma(a, c, -b*s)`, which skips one rounding and gives different bits. The `_rn` intrinsics are never contracted.
- **Checks:** `llm::cpu::check_rope` holds the argument checks, shared with the GPU op so both give the same messages.
- **Rule (approved, set before measuring): bit-identical to the CPU op given the same cos/sin, on every element; no tolerance.**
  - The CPU op is already an exact fp32 description of the kernel: two rounded products and one rounded sum per output, with no order to choose. So no separate model and no bound are needed.
  - Any difference is a bug, and we stop.
  - Also checked: with HF's cos/sin the GPU is bit-identical to HF (the CPU op is, D12).
  - Reported, not gated: err/ref against HF with our own cos/sin.
- **Tests** (`tests/python/test_cuda_rope.py`):
  - **Random cases:** Llama's q and k head counts, decode steps, positions up to 2047, and head_dim 2, 96 and 128. Some shapes leave the last 256-thread block partly used.
  - **Special values** (NaN matches NaN; the payload is not modelled).
  - **Decode rows** equal prefill rows.
  - **HF's cos/sin** against `apply_rotary_pos_emb`.
  - **Bad arguments** give the CPU's return codes and messages.
  - **Real activations:** every layer's q and k of both models. Reports: `cuda_rope_random_vs_cpu.txt`, `cuda_rope_real_*`.
  - **C++:** `cuda_rope_matches_cpu_bitwise` (positions 2000–2002, Llama 3 scaling, specials, head_dim 64 and 2) and `cuda_rope_rejects_bad_arguments`, under compute-sanitizer.
- **Bridge:** `llm_cuda_rope_apply`, ABI version 5.
- **Checked on the dev PC:** every test path ran with a stand-in GPU (the CPU op) and passed. A flipped bit stops the random test. The stand-in's numbers are not measurements. nvcc has not compiled the kernel yet.

**14b. KV cache in GPU memory.**
- **Design:** `llm::DeviceKVCache` (`src/runtime/device_kv_cache.{h,cpp}`) has the CPU cache's layout: k and v each `[n_layers][max_seq][n_kv_heads][head_dim]` in fp32, zeroed at construction. That is 128 MB for Llama 3.2 1B and 88 MB for TinyLlama at 2048 positions.
  - `k(layer, pos)` and `v(layer, pos)` are device pointers. Attention will read one layer through `k(layer, 0)`.
  - `write` copies rows already on the device (the K and V projection outputs) with a device-to-device `cudaMemcpy` on the default stream. That keeps the copy ordered with the kernels before and after it, with no extra synchronization.
  - `read` copies to the host and exists for tests.
- **One set of rules for both caches.** The dimensions, fill length and every argument check moved into `llm::KVLayout`, which `KVCache` and `DeviceKVCache` both hold. The two caches therefore accept and reject exactly the same calls with the same messages.
  - The CPU cache's behaviour and messages are unchanged; its tests pass as before.
  - The CPU bridge's read check moved into `KVLayout::check_read`, with the same message.
- **Bridge:** `llm_cuda_kv_cache_*`, the same functions as `llm_kv_cache_*`. `write` checks the host pointers first, so a bad call copies nothing. It then uploads the rows and goes through the engine's device-to-device `write`. ABI version 6.
- **Rule (approved, set before measuring):** every read is bit-identical to the CPU cache after the same calls, and every call the CPU cache rejects is rejected with the same code and message. A cache only copies, so any difference is a bug.
- **Tests** (`tests/python/test_cuda_kv_cache.py`):
  - **Size:** both models' sizes equal the CPU cache's.
  - **The same writes on both caches:** prefill, decode steps, an empty write and a NaN. Every layer reads back bit-identical, including a read from the middle, and a never-written position reads zeros.
  - **Bad calls:** 8 of them, plus bad dimensions, give identical codes and messages, and nothing changes.
  - **Layers are independent.**
  - **Real data:** HF's post-RoPE K and V, prefill T − 3 then 3 single steps in every layer, read back bit-identical to HF's own cache.
  - **C++:** `cuda_kv_cache_matches_cpu_cache`, under compute-sanitizer.
- **Checked on the dev PC:** every Python test path ran with a stand-in (the CPU cache behind the GPU names) and passed. The C++ code compiles against the stub `cuda_runtime.h`.

**14c. exp_rn, our own exp for the softmax.**
- **Why not CUDA's `expf`:** it is accurate to 2 ULP, but its algorithm isn't published, so no model can predict its bits. Attention's rule 1 (bitwise against an fp32 model) needs every operation in the kernel to be one whose result is fixed. `exp_rn` (`src/kernels/exp_rn.cuh`) is built only from correctly rounded fp32 operations.
- **Algorithm:**
  - **Range reduction:** k = rint(x·log2 e), so x = k·ln2 + r with |r| ≤ ln2/2. r = fma(−k, LN2_HI, x), then fma(−k, LN2_LO, r), with ln2 split in two floats (Cody–Waite).
  - **Polynomial:** a Taylor polynomial of degree 7 in Horner form, one fma per step, with coefficients 1/i! rounded to fp32.
  - **Scaling:** the result is p·2^k, built from the exponent bits. It is exact for normal results; for subnormal results it rounds once. For k < −126 it first scales by 2^−100, which is exact; k = 128 becomes 2·2^127.
  - **Special cases:** NaN → NaN, x < −104 → 0, x > 88.8 → inf.
- **Model:** `tools/exp_fp32_model.py` repeats it bit for bit (`model_exp`), using the fma32 of D23–D24.
- **Derived bound (set before any GPU measurement):** `derived_ulp_bound()` gives **E = 1.4873 ULP** of the exact e^x. It is under the approved ceiling of 2.
  1. **Reduction:** the first fma is exact.
     - x and k·LN2_HI are multiples of 2^−24 when |x| ≥ 1/2. When |x| < 1/2, k is 0 (r1 = x) or ±1 (both are multiples of 2^−25).
     - |r1| < 1/2 then fits in 24 bits on that grid.
     - The second fma rounds once: 0.347u at |r| = ln2/2. The two-float ln2 is off by ~1e-16 per unit of k, which is negligible.
  2. **Polynomial:** the Taylor remainder r⁸/8!·e^max(r,0) contributes 0.123u. The rounding of the coefficients contributes 0.005u.
  3. **Horner:** e_i ≤ |r|·e_{i+1} + u(|q_i| + |r|·e_{i+1}), bounded on 20,000 sub-intervals of r. This contributes 0.500u entering the last fma. All of steps 1–3 are divided by the smallest e^r on each sub-interval.
     - Their total is D = 0.9745 (relative error before the last rounding, in units of u). The worst case is at r = −ln2/2.
  4. **Last rounding, normal results:** the last fma rounds (≤ ½ ULP) and the scaling is exact. Because D < 1, the computed value can't cross a power of two by a whole ULP, so E = ½ + D = 1.4745.
  5. **Last rounding, subnormal results:** the last fma's rounding is under ½ ULP of the subnormal spacing, and the scaling rounds once more (≤ ½). D counts at most half, so E = 1 + D/2 = 1.4873.
- **Rule (approved, set before measuring):**
  1. **Bit for bit equal to the model** on:
     - special values;
     - 4 million random floats in [−104, 0];
     - 1 million inputs with subnormal results;
     - 1 million in (0, 88.8];
     - 1 million random bit patterns.

     Any difference: stop.
  2. **Exhaustively, every float in [−104, 0]** (1,120,927,745 values) is within E against double exp computed on the GPU. Double exp's own error, ~1e-16 relative, is far below these.
     - The same check runs on every float in [0, 88.72283], where e^x is finite (1,118,925,336 values).
     - Reported, not gated: the worst x and the count of results that are not correctly rounded.
- **Tests:**
  - `tests/python/test_exp_model.py` (fast, no GPU):
    - the model equals a separately written scalar version that rounds every step from exact rationals (2,010 values, including subnormal results and the overflow edge);
    - the model is within E on 1 million random floats;
    - the bound and its parts are the values above;
    - special values.
  - `tests/python/test_cuda_exp.py`:
    - rule 1;
    - rule 2, through the sweep `llm::cuda::exp_rn_sweep`: each GPU thread keeps its worst error, and the host combines them;
    - exp(±0) is exactly 1, which is the softmax's largest term;
    - bad arguments.

    Reports: `cuda_exp_vs_model.txt`, `cuda_exp_exhaustive.txt`.
  - **C++:** `cuda_exp_matches_host_model_bitwise` (a host copy with `std::fma` on 20,019 values, and an 8.4-million-float sweep over [−1, −½] within E) and `cuda_exp_rejects_bad_arguments`, under compute-sanitizer.
- **Bridge:** `llm_cuda_exp`, `llm_cuda_exp_sweep`. ABI version 7.
- **Checked on the dev PC:**
  - The model tests pass.
  - The C++ host copy, built with MinGW g++, equals the Python model bit for bit on 1.2 million values.
  - Every CUDA test path passed with a stand-in GPU (the model, with a random sample standing in for the sweep). A flipped bit stops rule 1.
  - The stand-in's numbers are not measurements.

**Status: T4 run at `5a37dfb` (2026-12-21), batch 14 passed.** This was the first nvcc build of all three pieces. Clean build. `run_cuda_tests` under memcheck ran 21 tests, 0 failed, with 0 errors and 0 bytes leaked. pytest gave **223 passed**, 0 failed (RESULTS section 17).
- **RoPE:** bit-identical to the CPU op in all 10 random cases and in every real q and k (32 Llama, 44 TinyLlama). With HF's cos/sin it is bit-identical to HF. err/ref against HF with our cos/sin is at most 1.68e-07.
- **KV cache:** every read is bit-identical to the CPU cache and to HF's cache, and every rejection matches.
- **exp_rn:**
  - **Rule 1:** `bits_off_model` is 0 on all 7,000,020 values tried.
  - **Rule 2, exhaustive:** max **0.9371 ULP** over the 1,120,927,745 floats in [−104, 0] (worst at x = −5.89112), and 0.9386 over [0, 88.72283]. The derived bound was 1.4873, so the measured worst case is 63% of it.
  - **Where the analysis was loose:** the bound adds every source at its own worst r, and the Horner term assumes every rounding is a full ½ ULP in the same direction. No input has all of them at once.
  - 0.45% of results are not correctly rounded (reported, not gated).
- **Matmul:** the massive-activation explanation of Llama `layer01.down`'s k_eff is confirmed (see D24).

**15. Naive attention kernel: design and derived bound (written 2026-12-21, before any attention code or measurement).**
- **Kernel:** one warp per (query row t, head h), 4 warps per block.
  - Query head h reads KV head g = h / (n_heads / n_kv_heads), as on the CPU.
  - Row t sees keys 0 .. n_t − 1, with n_t = start_pos + t + 1. The causal mask is the loop bound, so later keys are never read.
  - Each warp keeps its n_t scores in shared memory (4 · (start_pos + T) floats per block). This requires start_pos + T ≤ 2048, the cache's limit: 32 KB per block.
- **The kernel's steps,** each a round-to-nearest fp32 operation:
  1. **Score:** s_j = fl(dot_j · c), where c = fl(1/√head_dim) is computed on the host (exactly 0.125 for head_dim 64). dot_j is q·k_j summed as in matmul: lane l does `__fmaf_rn` over d = l, l+32, … in order, then the 5-level `__shfl_down_sync` tree.
  2. **Max:** m = max_j s_j. Each lane takes the `fmaxf` of its strided j, then a 5-level `__shfl_xor_sync` max. This step is exact.
  3. **Weights:** e_j = exp_rn(fl(s_j − m)), with exp_rn from 14c.
  4. **Sum:** S is the sum of the e_j. Lane l adds e_l, e_{l+32}, … in order, starting from 0 (so the first add is exact), then the shuffle tree.
  5. **Weighted sum of V:** lane l, for each d = l, l+32, …, computes A_d with `__fmaf_rn(e_j, v_jd, A_d)` for j = 0 .. n_t − 1 in order, starting from 0.
  6. **Output:** out_d = fl(A_d / S) (`__fdiv_rn`).
- **Rule 1:** bit for bit equal to an fp32 model of steps 1–6 (`tools/attention_fp32_model.py`).
- **Rule 2:** every element is within a derived bound of the CPU op (which sums in double; D14).

**The bound.** Let u = 2^−24 and γ_n = nu/(1 − nu). Write s_j* for the exact scores of the fp32 inputs, s_j* = (q·k_j)/√head_dim, with D_j = Σ_d |q_d k_jd| and m* = max_j s_j*. The exact weights are w_j = exp(s_j* − m*), with W = Σ_j w_j ≥ 1. The softmax weights are P_j = w_j/W and the exact output is y_d = Σ_j P_j v_jd. All error terms are first order, with second-order terms absorbed by using γ.
1. **Scores.** The dot product has n1 = ⌈head_dim/32⌉ + 5 roundings (D24). The multiply by c adds one, and c is within (1 + u)(1 + 2^−53) of 1/√head_dim, which counts as one more.
   - So |ŝ_j − s_j*| ≤ δ_j := γ_{n1+2} · D_j/√head_dim.
   - Let Δ := max_j δ_j. Then the computed max satisfies |m̂ − m*| ≤ Δ.
2. **Exponent arguments.** x̂_j = fl(ŝ_j − m̂) = (s_j* − m*) + (ŝ_j − s_j*) − (m̂ − m*) + (rounding).
   - The term (m̂ − m*) is the same for every j. It multiplies every e_j by the same factor, which cancels between A and S, so it is left out.
   - What remains: |error_j| ≤ a_j := δ_j + u(1 + u)(|s_j* − m*| + δ_j + Δ).
3. **exp.** exp_rn is within E = 1.4873 ULP (14c), which for a normal result is a relative error of at most 2Eu, since ulp(y)/y ≤ 2^−23. Together with step 2, ê_j = κ·w_j(1 + ρ_j) + τ_j, where:
   - κ is the common factor from step 2;
   - |ρ_j| ≤ r_j := (1 + 2Eu)·expm1(a_j) + 2Eu;
   - τ_j covers subnormal results, with |τ_j| ≤ E·2^−149.
4. **Sum.** All terms are positive, and each passes through at most n2 = ⌈n_t/32⌉ + 5 roundings. So Ŝ = κW(1 + σ), with |σ| ≤ σ_max := (1 + Σ_j P_j r_j)(1 + γ_{n2}) − 1 + n_t·E·2^−149·e^Δ.
5. **Weighted sum of V.** It is sequential over j: term j passes through at most n_t roundings. So |Â_d − Σ_j ê_j v_jd| ≤ γ_{n_t} Σ_j ê_j |v_jd|. Dividing by κW:
   - Â_d/(κW) = y_d + ν_d;
   - |ν_d| ≤ ν_max,d := Σ_j P_j |v_jd| (r_j + γ_{n_t}(1 + r_j)) + (1 + γ_{n_t})·E·2^−149·e^Δ · Σ_j |v_jd|.
6. **Division.** out_d = (y_d + ν_d)/(1 + σ) · (1 + ε) with |ε| ≤ u, so

       |out_d − y_d| ≤ (ν_max,d (1 + u) + |y_d| (u + σ_max)) / (1 − σ_max).

   The test compares with the CPU op rather than the exact y_d. The CPU op is within ½ ULP of y_d plus a double-precision error far below that, so, as in D24, the test allows that bound + ulp(y_cpu). The test computes every quantity above in float64 from the fp32 inputs.
- **What dominates in practice.** Score errors enter the exponent: a_j ≈ γ_9·D_j/8 at head_dim 64. With real q and k this can reach about 1e-5, far above the output's own ULP. That is why the bound is not a ULP count and why HF's fp32 attention is 2.4e-6 from exact on peaky scores (D14). The weighted-V term γ_{n_t} grows with the context: 1.2e-4 at 2048 keys in the worst case.
- **Reported, not gated:**
  - err/ref against the CPU op and against HF (outputs can cancel, as in matmul);
  - max error / allowed per layer.

**15. Implementation (after the derivation above was committed in `9bc1608`).**
- **Kernel:** `attention_kernel` in `src/kernels/cuda_ops.cu`, exactly the six steps above.
  - 128 threads per block; dynamic shared memory of 4·(start_pos + T) floats.
  - The 1/√head_dim scale is computed on the host as `float(1.0 / sqrt(double(head_dim)))`.
  - The max uses `fmaxf` with a butterfly (`__shfl_xor_sync`), so every lane has it. The sum's total is broadcast from lane 0 with `__shfl_sync`.
  - `__syncwarp()` follows lane 0's score stores and the lanes' weight stores, before other lanes read them.
- **Checks:** `llm::cpu::check_attention` holds the CPU op's argument checks, shared as with matmul and RoPE. The GPU adds start_pos + T ≤ 2048.
- **Reading the KV cache:** the kernel takes one layer's device pointers, `DeviceKVCache::k(layer, 0)` and `v(layer, 0)`.
- **Bridge:**
  - `llm_cuda_attention` takes host arrays. It runs the checks first, then copies only the start_pos + T rows the kernel reads.
  - `llm_cuda_kv_cache_attention` runs over one layer of a GPU cache and requires start_pos + T ≤ the cache's length.
  - ABI version 8.
- **Model** (`tools/attention_fp32_model.py`):
  - `model_attention` vectorizes over rows (in chunks) and heads. Each row stops at its own key count, which the model masks rather than relying on zeros, so NaN in later keys can't leak in.
  - `allowed_error` computes the bound above in float64.
  - **Model tests** (`tests/python/test_attention_model.py`, fast):
    - the model equals a separately written scalar version, every fma rounded from exact rationals (head_dim 40, 8 and 70; GQA; start_pos 0, 2 and 33);
    - row and head selection give the same bits;
    - a poisoned last key changes only the last row;
    - the model is within the bound of the CPU op on the CPU attention test's cases, and the bound is under 1e-3 of the output scale, so it is not vacuous.
  - **Cost:** on the dev PC the model and the bound together take 14 s for all 16 Llama layers (every row and head) and 21 s for TinyLlama's 22. So the real test checks every element and samples nothing. On Kaggle the whole real test took 18.96 s and 21.91 s (`c680dda`).
- **CUDA tests** (`tests/python/test_cuda_attention.py`):
  - **Random:** the CPU test's 8 cases, plus head_dim 40, a single key, a decode at position 2047 (2048 keys) and a 64-row prefill. Both rules on every element. Report: `cuda_attention_random_vs_cpu.txt`.
  - **Causality:** NaN rows past start_pos + T are never copied or read. A poisoned last key changes only the last row. Every row computed alone at its position (decode) equals that row of the prefill.
  - **In place** (out == q) and repeatability.
  - **The GPU cache:** attention read from a GPU cache layer equals the plain call, and keys past the cache's length are rejected.
  - **Bad arguments:** the CPU's codes and messages, plus the 2048 limit.
  - **Real activations (slow + cuda):** every layer of both models, the engine's way. HF's post-RoPE K and V go into the GPU cache, then HF's q_rope runs through cache attention. Both rules on every element. err/ref against the CPU op and against HF's attention output. Report: `cuda_attention_real_*`.
  - **C++:**
    - `cuda_attention_matches_host_model_bitwise`: a host copy with `std::fma` and `exp_rn_host`, head_dim 40, GQA 4/2, start_pos 2. Also in place, from a `DeviceKVCache` layer, and a loose sanity check against the CPU op.
    - `cuda_attention_rejects_bad_arguments`.

    Both run under compute-sanitizer.
- **Checked on the dev PC:**
  - The C++ host copy equals the Python model bit for bit (480 outputs).
  - The CPU attention tests pass unchanged after the `check_attention` refactor.
  - Every CUDA test path passed with a stand-in GPU (the model), and a flipped bit stops rule 1.
  - The stand-in's numbers are the model's, not the GPU's, and are not recorded.
  - The kernel type-checks against a CUDA shim with g++. **nvcc has not compiled it yet.**

**Status: T4 run at `c680dda` (2026-12-21), batch 15 passed.** This was the first nvcc build of the attention kernel. Clean build. `run_cuda_tests` under memcheck ran 23 tests, 0 failed, with 0 errors and 0 bytes leaked. pytest gave **233 passed**, 0 failed (RESULTS section 18).
- **Rule 1 held everywhere:** `bits_off_model` is 0 on every element of the 12 random cases and of all 38 real layers (16 Llama, 22 TinyLlama; every row and head), and in the C++ test.
- **Rule 2 held with a wide margin:**
  - Real layers are between 0.065 and 0.151 of the bound (Llama median 0.089, worst `layer10`; TinyLlama median 0.104, worst `layer00` at 0.142).
  - Random cases are at most 0.078.
  - Long contexts are far lower (0.0034 at position 2000, 0.0018 at 2047). The γ_n of the weighted-V sum is a worst case that grows with the key count; the measured error does not grow with it.
- **err/ref (reported, not gated):**
  - Against the CPU op: at most 6.3e-07 (Llama) and 4.1e-07 (TinyLlama).
  - Against HF's attention output: at most 1.14e-06 and 8.9e-07, about where the CPU op itself sits against HF (1.1e-6 and 8.5e-7, D14).
- **What this closes:** every naive Phase 1 kernel now has a GPU version that is bit-identical to an fp32 model (or, for embedding, RoPE and the cache, to the CPU op) and within a bound set before measuring:
  - embedding, RMSNorm, matmul, RoPE, SiLU-multiply, exp and attention;
  - plus the GPU KV cache.

  The GPU forward pass that chains them is not built yet, and no GPU speed has been measured.

### D26. The GPU forward pass (16a SiLU on exp_rn, 16b residual add, 16c GpuModel, 16d GPU generation)
Approved 2026-12-22. Written before any batch-16 code or measurement.

**What gets built.**
- **16a. SiLU-multiply on exp_rn.** The kernel becomes `out = __fmul_rn(__fdiv_rn(g, __fadd_rn(1, exp_rn(-g))), up)`. It drops `expf`, which nvcc does not document bit for bit. Every operation is now round-to-nearest, so an fp32 model (`tools/silu_fp32_model.py`) repeats it exactly. This retires the 4-ULP rule of D23, the last kernel still under it.
- **16b. Residual add.** `x[i] = __fadd_rn(x[i], y[i])`, in place. This is one correctly rounded fp32 add, the same operation as the CPU's `add_inplace`. So it must equal the CPU (and numpy's float32 add) bit for bit, with no tolerance.
- **16c. `llm::GpuModel`.** The CPU forward pass (D10) with every op replaced by its verified GPU op. The order of operations is the same, and so are the trace names.
- **16d. Generation on either model.** A shared interface, `llm::LanguageModel`, provides `config`, `max_seq`, `reset` and `forward`. `CpuModel` and `GpuModel` both implement it, and `generate_greedy` and `generate_sample` take it, so there is one loop for both models. The GPU returns logits to the host, where the CPU sampler picks the token (argmax for greedy). `llm_generate --gpu` selects the GPU model.

**16a. The SiLU bound (derived before measuring).** Let u = 2^−24 and E = 1.4873, exp_rn's ULP bound (D25 14c). The exact result is y = g·up / (1 + e^−g).
1. **exp.** ê = exp_rn(−g). For a normal result, |ê − e^−g| ≤ E·ulp(e^−g) ≤ 2Eu·e^−g. When e^−g is subnormal or flushed to 0 (g > 87.3), the error is at most E·2^−149 in absolute terms.
2. **Add.** d = fl(1 + ê). Relative to 1 + e^−g, this is (1 + η)(1 + δ1), with |δ1| ≤ u and |η| ≤ 2Eu·e^−g/(1 + e^−g) + 2^−148 ≤ 2Eu + 2^−148, because 1 + e^−g ≥ 1.
3. **Divide, then multiply.** Each rounds once: δ2 and δ3, each at most u in magnitude.
4. **Total.** out / y = (1 + δ2)(1 + δ3) / ((1 + η)(1 + δ1)), so |out − y| ≤ R·|y| with R = (1 + u)² / ((1 − 2Eu − 2^−148)(1 − u)) − 1 = **5.9745 u = 3.561e-7**.
5. **Against the CPU op,** which rounds a double result once (≤ u|y|, plus about 2^−50 from the double arithmetic), the test allows |gpu − cpu| ≤ A·|cpu| with A = (R + u + 2^−50)/(1 − u − 2^−50) = **6.9745 u = 4.157e-7**. The max ULP distance is reported next to it.
- **Domain.** The relative argument needs every intermediate to be normal. It holds when:
  - g is finite, with g ≥ −80 and either g = 0 or |g| ≥ 2^−124. That keeps ê normal and |s| = |g|/(1 + e^−g) ≥ 2^−125;
  - up is finite;
  - y is 0, or 2^−126 ≤ |y| ≤ 2^127. A result just above 2^−126 that rounds into the subnormals is still off by at most 2^−150 ≤ u|y|.

  Outside the domain, for example g < −88.7, where ê = inf and the result is −0, only rule 1 applies.
- **Rule 1:** the GPU equals `model_silu_mul` (`model_exp`, then numpy float32 add, divide and multiply) bit for bit, everywhere including special values. NaN must appear in the same places; its payload is not compared.
- **Rule 2:** in the domain, every element is within A·|cpu| of the CPU op.
- **Reported:** err/ref against the CPU op and against HF's `mlp_act`, and max ULP against the CPU op.

**16c. Buffers and memory (fixed at construction, no allocation during forward).** Scratch is allocated for R = max_seq rows. max_seq must be between 1 and 2048, the attention kernel's shared-memory limit (D25 15), so R ≤ 2048. Sizes for Llama 3.2 1B (dim 2048, q_dim 2048, kv_dim 512, hidden 8192, vocab 128256) at R = 2048:

| buffer | shape | MiB |
|---|---|---|
| x (residual stream), h (norm / projection output) | 2 × [R, dim] | 32 |
| q (RoPE in place), att | 2 × [R, q_dim] | 32 |
| k, v (this call's rows before the cache write) | 2 × [R, kv_dim] | 8 |
| gate (SiLU in place), up | 2 × [R, hidden] | 128 |
| RoPE cos, sin for positions 0 .. R−1 | 2 × [R, head_dim] | 1 |
| token ids | [R] int32 | 0.01 |
| logits | [256, vocab] | 125.25 |
| KV cache (`DeviceKVCache`, D25 14b) | 2 × [layers, R, kv_dim] | 128 |

- **Totals.** About 455 MiB on top of the weights: 4.6 GiB for Llama (tied lm_head), 4.1 GiB for TinyLlama. That fits easily in the T4's 15 GiB.
- **Logits are capped at 256 rows.** all_positions needs T ≤ 256. Generation asks only for the last row, which needs one row.
- **The RoPE table** is computed once on the host with `cpu::rope_cos_sin(inv_freq, hd, 0, R, …)` and uploaded. Each row depends only on its position (one fp32 multiply, then cos and sin in double), so row p is bit-identical to what the CPU computes per call. A forward at start_pos uses rows start_pos .. start_pos + T − 1.
- **Host checks first.** These are checked on the host, with the CPU's messages, before anything is copied:
  - token ids (`check_embed_tokens`, since the kernel trusts them, D22);
  - start_pos == the cache length;
  - start_pos + T ≤ max_seq;
  - T ≥ 1, and T ≤ 256 when all_positions logits are requested.
- **One stream, no synchronization inside forward.** The default stream orders every kernel and the cache's device-to-device copies. The only synchronizing call is the final copy of the logits to the host (or a trace download).
- **Tracing** downloads each named buffer after its op. That synchronizes, but it does not change the computation (D10). The names are the CPU's, so `test_forward.compare` works unchanged.

**The accuracy rule for the whole forward pass (set before measuring).** There is no whole-network error bound: an fp32 model of the full network would take hours on Kaggle's CPU, and a bound compounded over 16–22 layers would be vacuous. Instead there are four parts, and all must hold.
1. **Wiring check, bitwise.** On the paragraph prompt, for both models, every traced op must equal the standalone GPU op run through the bridge on the same traced inputs. Each standalone op is already verified (D22–D25 and 16a/b), so by transitivity the forward pass equals its fp32 model.
   - The checks: embed (table from model.bin); `layerNN.in` equals the previous layer's out (layer 0: embed); attn_norm; q, k, v; q_rope and k_rope (with the traced cos and sin, which must equal the CPU's `rope_cos_sin` bit for bit); k_cache and v_cache equal k_rope and v; attn_out; o_proj; resid_mid; ffn_norm; gate, up; mlp_act; down; out; final_norm; logits.
   - Any differing bit fails.
2. **D13 tolerances against HF, unchanged.**
   - End to end, every checkpoint of short, paragraph and unicode: err/ref ≤ 1e-4.
   - Isolated layers (HF's input to each layer, and to the head) on paragraph: ≤ 1e-5.
3. **Top-1 at every position.** On short, paragraph and unicode for both models, the GPU's argmax equals HF's at every position. This is stricter than the CPU test, which forgives positions where HF's top-2 gap is under 1e-3. Any disagreement fails; the report lists HF's gap there.
4. **Strict greedy match.** On the D17 cases (Llama: short, paragraph and unicode; TinyLlama: short), 32 tokens of GPU greedy generation must equal HF `generate` token for token, including where it stops. The same holds for `llm_generate --gpu` on Llama short. **Any divergence fails, and we stop to analyze before changing anything.**

**Decode = prefill, bitwise.** On paragraph, prefill T − 4 tokens and then run 4 single-token steps. Each step's logits must equal the same row of the full-prompt run bit for bit, as on the CPU (D13). This should hold by construction:
- every kernel computes a row without reference to the other rows (matmul: one warp per output; RMSNorm: one block per row; attention: one warp per (row, head), with the key count set by the position; elementwise ops);
- the RoPE table row depends only on the position.

**GPU against CPU (reported, not gated).** The e2e test saves the GPU's all-positions logits and token ids to `build/reports/gpu_logits/<model>_<prompt>.npz`. On the dev PC, `tools/gpu_cpu_drift.py` runs the CPU model on the same ids and reports max abs error, err/ref and top-1 agreement. There is no CPU forward pass on Kaggle: it would load another 5 GB and take minutes per prompt.

**Tests and run time.**
- `tests/python/test_gpu_forward.py` (cuda; slow because it uses the real checkpoints).
  - One module-scoped fixture per model: one model on the GPU at a time.
  - Every HF run (references and `generate`) and the CLI subprocess happen before the fixture uploads the model.
  - It reuses the session's `hf_reference` and `converted_model` caches.
- **Estimated cost on Kaggle** (not measured):
  - 4 extra HF reference runs and 4 HF `generate` runs, a few minutes;
  - two uploads of about 5 s each;
  - the wiring check's bridge copies, about a minute;
  - 32-token greedy runs, seconds.

  The target is a whole `fast` run under about 20 minutes.
- **C++ tests** (under memcheck):
  - the SiLU kernel equals a host copy of the model;
  - add is bitwise;
  - a tiny synthetic model's GPU forward equals its own standalone ops, and decode = prefill.
- **Fast tests:** the SiLU model equals a scalar version with exact rationals, and the bound holds against the CPU op on the CPU test's inputs.
- **`tools/kaggle/run.sh`,** with LLM_CUDA=1 after pytest, converts Llama 3.2 1B and its tokenizer and runs `llm_generate --gpu` on "The capital of France is", so the generated text appears in the log.

**Not in batch 16:** speed. No timing is recorded until Phase 2's harness exists; the naive kernels are expected to be slow.

**Implementation (batch 16, after the design above was committed in `3edb528`).** These are separate commits: 16a `c32483f`, 16b `6d0d804`, 16c `d1874a4`, 16d `757fd73`. The CUDA ABI goes from 8 to 12, one step per change.
- **16a.**
  - `tools/silu_fp32_model.py`: `model_silu_mul`, `bounds()` (R = 5.9745 u, A = 6.9745 u, exact rationals from E), `in_domain`.
  - `tests/python/test_silu_model.py` (fast): the model equals a scalar version built on test_exp_model's exact-rational exp_rn; it is within R of exact and within A of the CPU op on 250,000 inputs; the bound values are checked.
  - `test_cuda_silu_mul.py` now applies rule 1 everywhere and rule 2 in the domain, with a wide case `uniform [-110, 110]`.
  - The C++ test compares with a host copy (`silu_mul_host`). That copy equals the Python model on 100,000 inputs on the dev PC.
  - `GPU_MAX_ULP` is removed.
- **16b.** `llm::cuda::add_inplace` (rejects y == x) and `llm_cuda_add_inplace`. Tested bitwise against the float32 add, every pair of special values included, in both Python and C++.
- **16c.**
  - `src/model/gpu_model.{h,cpp}` as designed.
  - The bridge is `llm_cuda_model_*`. `cops.Model` takes a symbol prefix, so one Python class drives both models (`CudaOps.model`).
  - `tests/python/test_gpu_forward.py` holds rules 1–3 and decode = prefill. It also runs on the two tiny synthetic checkpoints in the fast suite: wiring, HF end to end, and decode from position 0.
  - **Change from the plan:** the "C++ test" of a tiny GPU forward pass is the helper program `gpu_forward_check` instead. The C++ tests have no model.bin writer, so `test_gpu_forward.py` runs the helper on `convert.py`'s tiny checkpoints, under compute-sanitizer when run.sh finds it. This is the pattern of `gpu_weights_check` (D22).
  - `tools/gpu_cpu_drift.py` is the dev-PC replay.
- **16d.**
  - `src/model/language_model.h` (`LanguageModel`, and `TraceFn`, which moved there from cpu_model.h).
  - `generate_greedy` and `generate_sample` take a `LanguageModel&`.
  - `llm_cuda_model_generate_greedy`.
  - `llm_generate --gpu`: it prints `device: GPU` or `device: CPU` to stderr, and in a build without CUDA it fails with a clear message.
  - Rule 4 is in `tests/python/test_gpu_generate.py`, with its own module fixture. That is a second upload per model, but still one model on the GPU at a time. A fast test on a tiny checkpoint checks that GPU greedy is exactly the forward-then-argmax loop, and that a stop id ends it.
  - `tools/kaggle/gpu_generate_demo.py` is run by run.sh with LLM_CUDA=1. It decides the exit status only if pytest passed.
- **Checked on the dev PC (no GPU):**
  - the build, ctest and the fast suite pass;
  - every new .cu and .cpp type-checks against the CUDA shim;
  - the new tests' code passed against a stand-in GPU forward pass built from the fp32 models (tiny checkpoints), and a skipped residual add was caught by the wiring check at `resid_mid`;
  - the CPU `llm_generate` still prints "The capital of France is Paris. It is the most populous city in France and the";
  - the demo script's flow runs (it stops at the no-CUDA message);
  - the drift tool reports zero difference when given the CPU's own logits.

  The stand-in's numbers are the models', not the GPU's, and are not recorded. **nvcc has not compiled any of batch 16 yet.**

**Status: T4 run at `97e0fe6` (2026-12-22), batch 16 passed** (RESULTS section 19). This was the first nvcc build of batch 16. Clean build, 42/42 targets. `run_cuda_tests` under memcheck: 24 tests, 0 errors, 0 bytes leaked. pytest: 262 passed, 3 skipped (see the first fix below), 0 failed.
- **Rule 1 (wiring) held:** 294/294 and 402/402 checkpoints equal the standalone GPU ops, 0 bits off.
- **Rule 2 held:** 0 failing checkpoints. End to end, the worst was 6.73e-06 (TinyLlama paragraph `final_norm`; the CPU's worst there was 5.38e-06); isolated, 2.51e-06.
- **Rule 3 held:** top-1 equal to HF at every position of all six runs.
- **Rule 4 held:** all four greedy cases and `llm_generate --gpu` match HF `generate`.
- **Decode = prefill** was bit-identical on both models.
- **16a:** SiLU equals its model on every element; the worst error was 0.573 of A.
- **GPU against CPU** (dev-PC replay of the saved logits): at most 6.2e-07 of the largest logit, the same top-1 everywhere, and 5.6–12.9% of the logits bit-identical. The GPU sums in fp32 and the CPU in double (D11), so equal bits are the exception and are not expected.

**Fixes after this run (2026-12-22):**
1. **`test_gpu_generate.py` no longer skips on GPU runs.** The one CLI skip was TinyLlama, which has no byte-level tokenizer.bin (D16). The tests are now parametrized indirectly with module scope, only over cases that exist: generation on the four D17 cases, the CLI on Llama only, the error test on both. For Llama, a tokenizer conversion error is a test error, and a missing `llm_generate` fails through `cuda_unavailable` on LLM_CUDA=1. The two "not a generation case" skips are gone too.
2. **Venv step:** 24 min against about 1 min before. run.sh's venv commands, the pins and the printed output were the same as at `c680dda`, so it is not our change. The log cannot say which command was slow, because pip runs with `-q` and only the step start was timestamped. run.sh now logs the wall time of venv creation and of each `pip install`.
3. **`llm_generate`** flushes stdout after the generated text's final newline, before writing "generated N tokens" to stderr. stdout is buffered when it is piped and stderr is not, so in a shared log the newline used to land after the stderr line.


## Phase 2: benchmarks

### D27. The benchmark harness and method (17a: our GPU numbers; 17b: baselines and plots)
Approved 2026-12-22, before any benchmark code. Llama 3.2 1B in fp32 on one Kaggle T4. This is the baseline (D2 amended).

**Bytes per decode token, the denominator of "achieved bandwidth".** These are compulsory bytes: each byte a decode step must read at least once.
- **Weights:** the q, k, v, o, gate, up and down matrices of every layer (60.8 M parameters, 243 MB per layer, 3.89 GB for 16 layers), the lm_head (the tied embedding table, 1.05 GB), the norm weights, and one embedding row: **4.943 GB** in all.
- **KV cache:** a step at position p reads (p + 1) × n_layers × 2 × kv_dim × 4 bytes. That is 65,536 bytes per position for Llama: 8.4 MB at p = 127, 134 MB at p = 2047.
- **Activations** are under 1 MB per step and are left out.
- **Peak-bandwidth floor (arithmetic, not measured):** 15.4 ms per token at short context, 15.9 ms at p = 2047, so at most about 65 tokens/s on the T4's 320.1 GB/s. llm_bench computes the bytes from the model's config and logs the model.bin data size next to them as a cross-check.
- **Measured traffic can only be higher.** For example, under grouped-query attention, 4 query warps read each KV head. ncu's DRAM byte counter shows the real traffic.

**What 17a measures** (`llm_bench`, one JSON record per configuration with every raw timing):
- **Decode** at L ∈ {128, 512, 1024, 2016}.
  - Each repetition prefills L tokens (not timed), then times 32 greedy steps at positions L … L+31. Each step is a forward pass, the copy of the logits to the host, and the host argmax; the chosen token is fed back.
  - 2016 + 32 = 2048, the cache's capacity.
- **TTFT** at T ∈ {16, 128, 512, 1024, 2048}: the time from calling the prefill forward pass (last-row logits) until the first token has been chosen.
- **Bandwidth ceiling** over 1 GiB:
  - a read-only kernel: float4 coalesced loads, a sum per thread, one write per block, so the reads dominate;
  - a device-to-device `cudaMemcpy`, counted as read + write bytes.
- **Per-op breakdown** of decode steps at L = 128 and L = 2016.
- **Device memory:** `cudaMemGetInfo` before and after the model loads. GpuModel allocates nothing after construction (D26), so that difference is its footprint.

**Method.**
- **Two times per step.**
  - **GPU time:** CUDA events recorded on the default stream immediately before and after `forward()`. It covers every kernel plus the synchronous logits copy.
  - **Wall time:** `steady_clock` around the whole step, including the host argmax.

  Both are kept. The difference is host-side time the GPU does not hide.
- **Warmup:** per configuration, one prefill plus 5 decode steps (or one extra prefill, for TTFT), discarded. Then **R = 5** repetitions, each starting with `reset()`.
- **Statistics:** the per-repetition median over the 32 steps, then across repetitions the median of medians, min–max and the coefficient of variation. Tokens/s is 1 / (median time per token). Achieved bandwidth is compulsory bytes ÷ median GPU time per step.
- **Token ids** are deterministic pseudo-random ids in [0, vocab): (7919·t + 17) mod vocab for the prompt; decode feeds back its own argmax. There is no C++ encoder (D3), and no kernel branches on values, so the ids cannot change the timing.
- **Clocks.** The orchestrator samples `nvidia-smi` every 200 ms during each `llm_bench` call: SM and memory clocks, temperature, power, GPU utilization, throttle reasons. The SM clock over busy samples (utilization ≥ 50%) is summarized as median and min. A call is **flagged** when the min is below 0.9 × the median. The clocks are not locked.

**The per-op breakdown (primary source: our event recorder).**
- `GpuModel` accepts an optional `EventRecorder*`. With one attached, `forward()` records one CUDA event at the start and one after each op, labelled (op, layer).
- Each op's time is the gap between consecutive events. The gaps sum to the step's GPU time, and include any idle time while the GPU waits for the next launch. That idle time is the launch overhead the breakdown is meant to expose.
- **Op names:** `tokens_h2d`, `embed`, then per layer `attn_norm, q, k, v, rope_q, rope_k, kv_write, attention, o_proj, add_attn, ffn_norm, gate, up, silu_mul, down, add_mlp`, then `final_norm, lm_head, logits_d2h`. They are summed by name over layers.
- **With no recorder,** nothing is recorded, so the normal path is unchanged. A test requires the logits to be bit-identical with and without a recorder. The step time is reported both ways, so the recorder's own overhead is visible.
- **Cross-checks, when the tools exist:**
  - `nsys profile --capture-range=cudaProfilerApi` around one decode step at L = 128, with `nsys stats` kernel and memcpy summaries saved as text;
  - `ncu --profile-from-start off --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum` on the same step, giving the real DRAM bytes per kernel.

  `llm_bench` brackets that one step with `cudaProfilerStart/Stop`. A missing tool, or ncu refused by GPU counter permissions (`ERR_NVGPUCTRPERM`), is logged, and the run continues.

**Files.**
- **`src/cli/bench.cpp` (`llm_bench`):** modes `decode`, `prefill`, `bandwidth`, `breakdown`; JSON lines out. **`src/runtime/event_recorder.{h,cpp}`:** the recorder. **`src/kernels/bench_kernels.cu`:** the read-only kernel.
- **`bench/run_bench.py`:**
  - converts the model;
  - runs `llm_bench` under the clock sampler;
  - runs nsys and ncu if present;
  - computes the summaries;
  - writes `bench/results/<date>_<commit>/summary.json` and `summary.md` (the tables as RESULTS.md quotes them).

  Raw JSON, nvidia-smi samples and the profiler reports go to the run's output (kept in `kaggle_runs/`). The summary files are committed, and the plots join them in 17b.
- **`run.sh bench`:** a third mode. It does the same setup and build as the test modes, then CTest and the CUDA tests (quick), downloads Llama, runs `bench/run_bench.py`, and collects the outputs. It does not run pytest. The README quotes only benchmarks from commits whose test run passed, and RESULTS records both commits.
- **Tests:**
  - fast, no GPU: the summary arithmetic (median of medians, CV, bandwidth, the clock flag) on synthetic records, and compulsory bytes against a hand count for a tiny config;
  - cuda: `llm_bench` in every mode on a tiny checkpoint produces well-formed records; the breakdown's gaps sum to the step time; logits with a recorder equal logits without, bit for bit.

**17a implementation notes** (where the code adds to or tightens the plan above):
- `llm_bench` has a fifth mode, `profile`: one decode step at `--context` between `cudaProfilerStart/Stop`, the target that nsys and ncu attach to.
- `run_bench.py` repeats decode at the first context after everything else (`decode_again`), so the summary shows whether the session drifted. It deletes its JSONL first, so one raw directory always holds one run. It deletes a model it converted, and never a `--model-bin` it was given.
- Compulsory bytes for a decode measurement are the mean over its steps: steps at positions L … L+S−1 read L + (S+1)/2 cached positions on average.
- A throttle-reasons mask of 0 is not listed as a reason.
- The breakdown test's bound: the recorder's gaps run from its first event to its last, both inside the step's own event pair. So their sum is at most the step time, and must be at least half of it on the tiny checkpoint, where the host gaps before the first event and after the last weigh most.
- `run.sh bench` refuses to start without `LLM_CUDA=1` (exit 2, before any setup). With a sanitizer present, it also runs the CUDA tests under memcheck, as the test modes do.

**17b (later):**
- the baselines on the same T4: our CPU engine (decode at L = 128 and 512, TTFT at T = 16 and 128), HF in fp32 with `sdpa` in a second pinned venv with CUDA torch (falling back to Kaggle's preinstalled torch, version recorded, if the install is too slow), and llama.cpp with an F32 GGUF;
- the plots;
- the RESULTS write-up.

**How Phase 2 feeds the research question.** Time per token ≈ (bytes ÷ achieved bandwidth) + time that doesn't scale with bytes. The breakdown gives f, the fraction of a step spent streaming weights; the bandwidth numbers give how close that streaming is to the ceiling. A change that removes a fraction r of the weight bytes then has a predicted speedup of at most 1 / (1 − f·r).
- **Unstructured sparsity** stored densely (masks) removes no bytes, so r = 0.
- **Sparse storage in CSR** costs a 4-byte index per nonzero. In fp32 that reads as many bytes as dense at 50% sparsity, and the gathers lower the achieved bandwidth.
- **Quantization** removes bytes directly.

Phase 5 tests these predictions against measurements.

### D28. Steady-state method, the baselines (CPU engine, HF on CUDA torch, llama.cpp F32) and the plots (17b)

**Why the method changes.** The first benchmark (RESULTS section 20, `22e71f0`) ran with the GPU at its 70 W power cap: throttle reason `0x4` in 98% of busy samples, and the SM clock settled near 1180 MHz after about a minute, against a 1590 MHz maximum. The memory clock stayed at 5000 MHz. Two effects followed:
- The L = 128 decode row ran partly in the higher-clock first minute: 21.60 ms, against 21.93 ms when repeated at the end.
- The recorder's apparent overhead mixed two clock states: 2.9% apparent, 1.3% at equal clocks.

D27's clock flag (min < 0.9 × median over a whole call) fires on every brief power-cap dip, so it flagged every long call without separating real problems. Clocks cannot be locked on Kaggle (`nvidia-smi -lgc` needs root). And power-capped operation is how a 70 W T4 behaves under sustained load. So the measurement condition is defined as **"T4 at 70 W, steady state"**, and every system is measured in it.

**Method (replaces D27's clock rule; everything else in D27 stands).**
1. **Pre-heat.** Before each system's first timed measurement, `run_bench.py` runs a GPU load (`llm_bench heat`: decode steps in a loop) while sampling clocks. It stops once both conditions hold:
   - at least 90 s have passed;
   - the median SM clock of the last 10 s is within 15 MHz (one T4 clock step) of the median of the 10 s before.

   The cap is 300 s; reaching it is logged, not fatal. HF's load takes longest (Python imports, the CUDA context, 5 GB of weights), so `hf_bench.py` loads the model first and then runs the pre-heat command itself. That leaves no idle gap. For `llm_bench` and llama-bench the gap is their model load from the page cache. Each also has its own warmup.
2. **Clocks per row.** Every record carries the wall-clock (epoch) start and end of each timed window:
   - a decode repetition's 32 steps;
   - one prefill;
   - the whole timed bandwidth loop;
   - for llama-bench, the whole process (one invocation per row).

   `run_bench.py` matches nvidia-smi samples to the windows, widened by 100 ms on each side so short windows catch one sample. For each row it reports the median SM clock, median power and maximum temperature of the busy samples (utilization ≥ 50%) in its windows.
3. **The flag.** The session's steady-state SM clock is the median over every busy sample in every timed window of the session. A row is flagged when its own median is more than 10% from that value. Brief dips no longer flag anything; a row measured in a different clock state does.
4. **Order, all GPU systems in one session.**
   1. pre-heat;
   2. bandwidth;
   3. our GPU engine (decode, prefill, breakdown);
   4. pre-heat, HF;
   5. pre-heat, llama.cpp;
   6. pre-heat, our GPU engine's decode again at all four contexts (the control);
   7. bandwidth again;
   8. the CPU engine;
   9. nsys/ncu last (no timing is taken from them).

   The control row shows whether the session drifted, which would affect every system.
5. **One GPU.**
   - The machine has two T4s, and llama.cpp splits layers across every visible GPU by default. Everything runs with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, so CUDA's device 0 is nvidia-smi's index 0. llama-bench also gets `-sm none -mg 0`.
   - The sampler reads both GPUs, and the summary reports GPU 1's busy-sample count. It must be 0.
6. **Compute-bound phases.** HF's and llama.cpp's fp32 prefill run cuBLAS/ggml GEMMs, which are limited by the SM clock (Turing has no TF32). They also draw more power, so their clocks settle lower. That is the hardware at this power limit, not unfairness. Each row reports its clock and power, and the write-up limits TTFT conclusions to "T4 at 70 W".
7. **Bandwidth ceiling in steady state.** It is measured after the first pre-heat and again at the end. Each measurement uses 300 repetitions, about 4 s, so the sampler covers it; D27 used 20 repetitions in about 0.3 s.
8. **Energy.** Joules per token = (mean power of the row's busy samples) × (median wall seconds per token); for TTFT, joules per prompt. nvidia-smi's `power.draw` may be averaged over about 1 s on this driver, so windows shorter than that are smeared. The column is labelled as an estimate from sampled power, not a meter reading.

**Our CPU engine** (decode at L = 128 and 512, TTFT at T = 16 and 128).
- **Threads.** `matmul` (output rows) and `attention` ((row, head) pairs) use OpenMP; the other ops are serial (D11). Results are identical for any thread count. The run sets `OMP_NUM_THREADS=$(nproc)`. The record carries `omp_get_max_threads()`, `hardware_concurrency()` and the environment variable. It is labelled as our reference engine: double accumulation, no SIMD work. It is not an optimized CPU baseline.
- **`llm_bench --backend cpu`.**
  - `bench.cpp` now builds without CUDA too. The CPU build has the `decode` and `prefill` modes only, timed with `steady_clock`; records have `wall_ms` and no `gpu_ms`.
  - The CUDA build has both backends.
  - Building on the dev PC lets the fast suite test the CPU path.
- **Prefill once, restore before each repetition.** `CpuModel` gains `KVCache save_cache() const` and `void restore_cache(const KVCache&)`, with the same dimensions required. Per context:
  1. one prefill;
  2. save the cache and the first token;
  3. warmup steps, then restore;
  4. each repetition: restore, then 32 timed steps.

  Restoring is equivalent to prefilling again, because the forward pass is deterministic. A test checks it bit for bit.
- **Time budget.** `--budget-s` (2700 s for the run). Before each repetition, if the budget is spent, the record keeps the repetitions done and sets `budget_hit`. Configurations not started are written as `{"skipped": "time budget"}`. The summary prints both as such.
- The CPU model's cache is sized to the largest context plus steps (544 positions), not 2048.

**HF on CUDA torch** (`bench/hf_bench.py`, run in its own venv).
- **Venv** `$LLM_WORK/venv-hf`:
  - `torch==2.15.0` from `https://download.pytorch.org/whl/cu132`. 2.15.0 is published for cu132 and cu134 only, and the Kaggle driver (580) is CUDA 13.0. CUDA 13 minor-version compatibility should let cu132 run there.
  - `transformers==5.27.1` and the pins it needs from `requirements.txt` (same versions as the main venv).
  - The install runs under `timeout 900`.
- **Startup check.** `torch.cuda.is_available()`, `sm_75` in `torch.cuda.get_arch_list()`, and a 64×64 matmul on `cuda:0` that matches the CPU.
- **Fallback.** If the install times out or the check fails, a venv with `--system-site-packages` on Kaggle's interpreter is used, with `transformers==5.27.1` installed if missing. The record carries `torch.__version__`, `torch.version.cuda`, transformers' version and which path ran.
- **Model:** the pinned snapshot, `torch_dtype=float32`, `attn_implementation="sdpa"`, `inference_mode`, `cuda:0`. `torch.backends.cuda.matmul.allow_tf32 = False` and the cuDNN equivalent are set explicitly and recorded.
- **Decode** uses the same protocol as `llm_bench decode`: the same prompt ids, untimed prefill, 5 warmup steps per context, 5 repetitions of prefill plus 32 timed steps.
  - Each step feeds the previous token with `past_key_values` (HF's default `DynamicCache`).
  - GPU time: CUDA events around the forward. Wall time: `perf_counter` around forward, argmax and `.item()`, after a `synchronize` before the step.
  - Static cache and `torch.compile` are out of scope.
- **TTFT:** a forward of T tokens with `logits_to_keep=1` (our prefill also computes only the last row's logits), then argmax and `.item()`. 1 warmup, 5 repetitions.
- **Memory:** `torch.cuda.max_memory_allocated()` and `memory_reserved()`.
- **Sanity check (reported, not gated).** `llm_bench decode` records the first repetition's generated ids, and so does HF. The summary reports the first step at which they differ at each context. The prompts are pseudo-random ids, so near-ties can make them differ legitimately.

**llama.cpp F32** (tag `b13665`, commit `868803eb50d0c014f8c68a6ab94a877e90920416`).
- **Build:** `cmake -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF`, target `llama-bench` only. The build time is logged.
- **GGUF:** `convert_hf_to_gguf.py --outtype f32`, from the same pinned snapshot. It runs in a third venv, `venv-gguf`, from the tag's own `requirements/requirements-convert_hf_to_gguf.txt`, because that file pins transformers 4.57.6 against our 5.27.1.
- **Runs**, one invocation per row so each row has its own clock window:
  - `llama-bench -o json -ngl 99 -sm none -mg 0 -ctk f32 -ctv f32 -fa 0 -r 5`;
  - TTFT: `-p T -n 0` for T in 16, 128, 512, 1024, 2048;
  - decode: `-p 0 -n 32 -d L` for L in 128, 512, 1024, 2016.
- **What llama-bench times.**
  - The depth prefill is untimed and cached between repetitions.
  - Generation feeds random ids and synchronizes after each token, with no host sampling.
  - It runs one warmup by default.
  - `samples_ns` gives one time per repetition. Per-token ms is samples_ns ÷ n_gen; TTFT is the prompt run's time.
- **KV cache.** llama.cpp's default is f16, which would halve its KV bytes; `-ctk f32 -ctv f32` matches ours.
- **Flash-attention row.** FA is off for the main row. A decode row with `-fa 1` is tried at the same depths. It is kept only if llama-bench exits 0, labelled with every log line mentioning flash attention or device assignment. Otherwise "not supported with an f32 KV cache" is recorded.
- **Failures.** A failing build, conversion or run is logged and its rows are marked failed. The rest of the session continues.

**Timing definitions compared.** Wall time per token is the primary decode figure for all systems:
- ours: forward, the logits copy and the host argmax;
- HF: forward, the device argmax and `.item()`;
- llama.cpp: decode plus synchronize, with no sampling.

The write-up states these differences. Achieved bandwidth uses the same compulsory bytes for every GPU system: 4.9433 GB + 65,536 B per cached position, all fp32. Extra traffic a system adds, such as `DynamicCache` copying the cache each step, shows up as lower achieved bandwidth.

**Plots** (`bench/plot.py`, matplotlib 3.11.2 pinned; drawn from `summary.json` only):
1. decode tokens/s against context, every system; the CPU in its own panel;
2. achieved GB/s against context, with the spec peak and the steady-state read ceiling as lines;
3. TTFT against prompt length, log-log;
4. our per-op breakdown at L = 128 and 2016 as stacked bars.

PNG files are written next to the summary and committed. The roofline is Phase 5.

**Files.**
- `src/cli/bench.cpp`: backends, `heat` mode, windows, ids, budget.
- `src/model/cpu_model.{h,cpp}`: save/restore.
- `bench/clocks.py`: sampler, pre-heat, window matching.
- `bench/run_bench.py`: the order, the new summary.
- `bench/hf_bench.py`, `bench/llamacpp.py` (build, convert, run, parse), `bench/plot.py`.
- `tools/kaggle/run.sh bench`: the two extra venvs and llama.cpp's build.
- Tests: fast tests on synthetic outputs (window matching, flag, energy, llama-bench JSON and HF record parsing, the CPU backend end to end on a tiny checkpoint, save/restore bit-identity); cuda tests (`heat` mode, windows, `hf_bench.py` on a tiny checkpoint when torch has CUDA).

**17b implementation notes** (where the code adds to or tightens the plan above):
- **Threads.** OpenMP is used by `matmul` and `attention` only (`src/kernels/cpu_ops.cpp`). The CPU record carries `omp_max_threads`, `logical_cpus` (sysconf; MinGW 7.3 has no `std::thread`) and `OMP_NUM_THREADS`. run_bench sets `OMP_NUM_THREADS` to `os.cpu_count()`.
- **One sampler for the session.** nvidia-smi writes every GPU to `bench_raw/smi.csv` for the whole session, rather than one file per call, so samples can be matched to any window afterwards. Its timestamps are local time, compared with the records' epoch seconds on the same machine.
- **`llm_bench` details.**
  - `--budget-s` takes fractions, so a test can reach the budget paths.
  - JSON strings are now escaped. Windows paths had broken the records; Linux paths never showed it.
  - The CPU cache is sized to the largest context plus steps.
- **HF ordering.** `hf_bench.py` runs one prefill and two steps before its pre-heat, so first-call costs (cuBLAS handles, allocator growth) stay out of both the pre-heat and the timed runs. `hf_bench.py --device cpu` exists only so the fast suite can run the whole path with the main venv's CPU torch. On the tiny checkpoint, its greedy ids equal our CPU engine's.
- **llama.cpp.** `run.sh` checks that the clone is at the pinned commit before building. It builds only the `llama-bench` target, keeps the configure, build and convert logs, and copies them to `bench_raw/`. The GGUF is deleted after the run.
- **Robustness.**
  - `timed()` in run.sh now keeps the command's exit status; before, it returned the `echo`'s.
  - The summary prints "–" for a time that read as 0 ms (MinGW's clock on the tiny model) instead of dividing by it.
  - The plots are drawn after the summary is written, and a plotting failure is logged, not fatal.
- **Plots.** The dataviz skill's reference categorical palette, in a fixed order per system: ours blue, HF orange, llama.cpp aqua, llama.cpp FA yellow, CPU magenta. It was validated with the skill's script for adjacent pairs on white: no failing check. Four slots are below 3:1 contrast, so every series also has a legend entry and an end label in text ink, and summary.md is the table view. The control run is drawn dashed in ours' color: it is the same system.
