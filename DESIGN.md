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
- **Tradeoff:** fp32 doubles memory (4.94 GB of weights vs 2.47 GB) and the bytes read per token, so fp32 speed numbers mean nothing. The T4 has no native bf16 math, so fp16 is the realistic low-precision format there. bf16 to fp16 can lose precision on very small weights; we will measure the effect, not assume it.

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
| 16 | 8 | u64 | data_offset (from file start; multiple of 4096) | ~16384 |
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
- **Verification:** `tests/dump_weights.cpp` prints, for every field of `ModelWeights`, a position-weighted checksum (sum of `u32_bits[i] * (i+1)` mod 2^64, so it changes if any value changes or moves) and the first values. `tests/python/test_loader.py` recomputes them with numpy straight from the file, on synthetic files and both real models. Every corruption case runs against both readers (`llmbin.py` and C++), so they cannot drift apart. Loading the 4.94 GB Llama file needs about 5 GB of free RAM.

### D8. Build and tests
- **Choice:** CMake, C++17, with warnings enabled. CUDA is **not** enabled in the build until the first CUDA code lands (D4). C++ unit tests use a tiny in-house harness (`tests/test_framework.h`) registered with CTest. Python tests run with pytest from a project `.venv` with pinned packages (`requirements.txt`).
- **Why:** The build should only contain code paths we can build and test. The harness avoids a third-party dependency for a few dozen tests.
- **Tradeoff:** The harness has no fixtures or parametrized tests. If we end up needing them, we switch to GoogleTest.

### D9. Converter implementation
- **Choice:** `tools/llmbin.py` is the one Python definition of the format: constants, `expected_tensors(config)`, a reader that runs every D6 validation check, and an inspector (`python tools/llmbin.py file.bin`). `tools/convert.py` writes the format. It parses safetensors headers itself and converts one tensor at a time.
- **Why parse safetensors ourselves:** numpy has no bf16 dtype, so the safetensors numpy loader cannot read Llama weights. The format is simple: a u64 length, a JSON header, then raw bytes. Parsing it ourselves also lets us stream one tensor at a time (peak RAM is about one tensor). Tests compare our output against the official `safetensors` library with torch, so our parser is never only checked against itself.
- **Strict about input:** it rejects any model_type other than llama, activations other than SiLU, biases, unknown RoPE scaling, a missing `rope_theta` (no silent default), and missing, extra or wrong-shaped tensors. A tied checkpoint that still stores an `lm_head` is accepted only if it is byte-identical to the embedding.
- **Safe output:** it writes to `<out>.tmp`, renames at the end, then re-reads and validates the result.
- **Tradeoff:** We maintain a small safetensors parser. In exchange the converter's only runtime dependency is numpy (plus huggingface_hub for downloading).
