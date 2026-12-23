# Results

A record of every result measured in this project so far. Every number below is copied from one of two sources:

- **A report:** `build/reports/<name>.txt`, written by the pytest suite. Reports are overwritten on every run. All report values here come from the full run of **2026-12-16, 16:37–17:08**, which verified the code committed right afterwards as **`a6e3ae6`** (the working tree was identical). `build/` is not in git; run `pytest` to regenerate the reports.
- **A DESIGN.md entry:** `Dn`. The date and commit are those of the commit that first recorded the number.

Where a report and a DESIGN.md entry give the same result, the report's value is quoted exactly as printed, and the DESIGN.md entry is listed as where it was first measured.

**Conventions**
- *err/ref* is the maximum absolute error divided by the maximum absolute reference value, over the whole tensor.
- *ULP* means units in the last place of an fp32 value.
- *Reference:* Hugging Face `transformers` 5.27.1 with torch 2.15, fp32, `attn_implementation="eager"` (D10, D12).
- *Machine:* the dev PC, Windows, MinGW g++ 7.3 with OpenMP 4.5, 8 threads (D13).
- *Prompts (D13), BOS included in the token counts:*
  - `short`: "The capital of France is". T = 6 for both models.
  - `paragraph`: T = 92 (Llama), 101 (TinyLlama).
  - `unicode`: T = 32 (Llama), 41 (TinyLlama).
- *Models:*
  - Llama 3.2 1B, revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`
  - TinyLlama 1.1B Chat, revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6` (D1)

## 1. Weight conversion

| Result | Llama 3.2 1B (fp32) | TinyLlama 1.1B (fp32) |
|---|---|---|
| Tensors in model.bin | 146 | 201 |
| Parameters | 1,235,814,400 | 1,100,048,384 |
| Data section | 4,943,257,600 bytes | not recorded |
| data_offset | 12,288 | 16,384 |
| File size | 4,943,269,888 bytes | 4,400,209,920 bytes |
| Source | D6 | D6 |
| Measured | 2026-12-14, `d787821` | 2026-12-13, `3bcb8ee` |

The Llama numbers were confirmed by `tools/convert.py`. The header's RoPE-scaling and tied-embedding fields were checked at their raw byte offsets by `test_roundtrip_real_model` (D6).

## 2. Per-op accuracy

The rows that cite reports were measured on 2026-12-16 at `a6e3ae6`. "First measured" names the commit where DESIGN.md first recorded the result.

### Embedding lookup

| Result | Model | Source | Measured |
|---|---|---|---|
| Bit-identical to HF | Llama 3.2 1B and TinyLlama | D13 | 2026-12-15, `efee151` |

### RMSNorm (vs HF `LlamaRMSNorm`). First measured 2026-12-15, `efee151` (D13).

| Result | Value | Model / input | Source |
|---|---|---|---|
| Random inputs, worst err/ref (9 cases: normal, tiny, large, outlier, zero rows) | 1.503e-07 (case `[5, 2048] large`) | synthetic | `rmsnorm_random_vs_hf.txt` |
| Random inputs, worst ULP vs HF | 3 | synthetic | `rmsnorm_random_vs_hf.txt` |
| ULP vs exact float64 (rounded to fp32): ours | 0 in all 9 cases | synthetic | `rmsnorm_ulp_vs_exact.txt` |
| ULP vs exact float64: HF | up to 3 | synthetic | `rmsnorm_ulp_vs_exact.txt` |
| Real activations, worst err/ref over all 33 RMSNorms | 1.831e-07 (`layer13.attn_norm`) | Llama 3.2 1B, paragraph | `rmsnorm_real_Llama-3.2-1B_paragraph_T92.txt` |
| Real activations, worst err/ref over all 45 RMSNorms | 1.908e-07 (`layer11.attn_norm`) | TinyLlama, paragraph | `rmsnorm_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |

### Matmul (vs `F.linear`). First measured 2026-12-15, `68ffb4d` (D13).

| Result | Value | Model / input | Source |
|---|---|---|---|
| Random inputs at Llama shapes, worst err/ref (7 shapes) | 5.174e-07 (`[5, 8192] x [2048, 8192]^T`) | synthetic | `matmul_random_vs_f_linear.txt` |
| Real activations, every matmul fed HF's input (q, k, v, o_proj, gate, up, down per layer, plus logits), worst err/ref | 8.240e-07 (`layer09.o_proj`) | Llama 3.2 1B, paragraph | `matmul_swiglu_real_Llama-3.2-1B_paragraph_T92.txt` |
| Same, worst err/ref | 5.522e-07 (`layer00.k`) | TinyLlama, paragraph | `matmul_swiglu_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |
| Logits matmul (lm_head), err/ref | 2.726e-07 (Llama), 2.993e-07 (TinyLlama) | paragraph | same two reports |
| Within 1 ULP of float64 on well-conditioned outputs (\|y\| ≥ 1e-3 · Σ\|x·W\|) | yes | synthetic | D13 (2026-12-15, `68ffb4d`) |
| Same bits for 1, 2, 3 and 8 threads | yes | synthetic | D13 (2026-12-15, `68ffb4d`) |

### SwiGLU, silu(gate) · up (vs HF `F.silu`). First measured 2026-12-15, `68ffb4d` (D13).

| Result | Value | Model / input | Source |
|---|---|---|---|
| Random inputs, err/ref | 1.593e-08 | synthetic | `silu_mul_random_vs_hf.txt` |
| Random inputs, ULP vs exact: ours | 0 | synthetic | `silu_mul_random_vs_hf.txt` |
| Random inputs, ULP vs exact: HF | 1572 (worst case) | synthetic | `silu_mul_random_vs_hf.txt` |
| HF's 1572 ULP explained: at gate = −100, HF's fp32 `exp(100)` overflows and it returns 0, where the exact value is a subnormal 2.2e-42 | | synthetic | D13 |
| HF ULP vs exact for \|gate\| ≤ 20 | ≤ 2 | synthetic | D13 |
| Real activations, worst err/ref over every `mlp_act` | 1.017e-07 (`layer11.mlp_act`) | Llama 3.2 1B, paragraph | `matmul_swiglu_real_Llama-3.2-1B_paragraph_T92.txt` |
| Same | 1.187e-07 (`layer18.mlp_act`) | TinyLlama, paragraph | `matmul_swiglu_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |

### RoPE (vs HF `LlamaRotaryEmbedding` / `apply_rotary_pos_emb`). First measured 2026-12-15, `43bfa41` (D12).

| Result | Value | Model / config | Source |
|---|---|---|---|
| `inv_freq` mismatches / max ULP vs HF's buffer | 0 / 0 for all six: Llama 3.2 1B (32 freqs), TinyLlama (32), llama3.1-8b-like (64), llama3.2-3b-like (64), unscaled head_dim 128 θ=1e4 (64), head_dim 96 with factor 16 / low 2 / high 8 / original 4096 / θ=1e6 (48) | real + synthetic configs | `rope_inv_freq_vs_hf.txt` |
| cos/sin, positions 0–2047: max abs error, max ULP | 5.960e-08, 1 ULP for every config and both tables | Llama 3.2 1B, TinyLlama, llama3.1-8b-like | `rope_cos_sin_vs_hf_pos0-2047.txt` |
| cos/sin, share of entries that differ (cos / sin) | 5.695% / 2.682% | Llama 3.2 1B | `rope_cos_sin_vs_hf_pos0-2047.txt` |
| same | 5.153% / 4.919% | TinyLlama | `rope_cos_sin_vs_hf_pos0-2047.txt` |
| same | 5.904% / 2.763% | llama3.1-8b-like (head_dim 128, factor 8) | `rope_cos_sin_vs_hf_pos0-2047.txt` |
| Rotation with HF's cos/sin, bit-identical to HF | 32/32 q and k tensors | Llama 3.2 1B, paragraph | `rope_real_Llama-3.2-1B_paragraph_T92.txt` |
| same | 44/44 | TinyLlama, paragraph | `rope_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |
| Rotation with our cos/sin, worst err/ref | 1.137e-07 (`layer07.k_rope`) | Llama 3.2 1B, paragraph | `rope_real_Llama-3.2-1B_paragraph_T92.txt` |
| same | 1.206e-07 (`layer05.k_rope`) | TinyLlama, paragraph | `rope_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |

### Attention: causal grouped-query attention (vs HF `eager_attention_forward` with `repeat_kv`). First measured 2026-12-15, `74545bb` (D14).

Random inputs (`attention_random_vs_hf.txt`, synthetic). Head counts are query heads / KV heads / head_dim:

| Case | err/ref vs HF | ours vs exact float64 | HF vs exact float64 |
|---|---|---|---|
| prefill T7 32/8/64 | 1.502e-07 | 3.697e-08 | 1.425e-07 |
| decode at position 50, 32/8/64 | 1.909e-07 | 4.464e-08 | 2.356e-07 |
| 5-token chunk at position 20, 32/8/64 | 3.862e-07 | 3.211e-08 | 4.034e-07 |
| MHA 8/8/32 | 1.118e-07 | 4.900e-08 | 1.246e-07 |
| MQA 8/1/32 | 2.327e-07 | 3.320e-08 | 2.315e-07 |
| TinyLlama shape 32/4/64 | 4.147e-07 | 2.972e-08 | 4.441e-07 |
| 48 rows at position 2000, 32/8/64 | 7.177e-07 | 3.331e-08 | 7.242e-07 |
| peaky scores (q, k ×4), 32/8/64 | 2.403e-06 | 3.039e-08 | 2.404e-06 |

| Result | Value | Model / prompt | Source |
|---|---|---|---|
| Real activations (HF's q_rope and HF's cache in), worst err/ref over 16 layers | 1.104e-06 (`layer13.attn_out`) | Llama 3.2 1B, paragraph | `attention_real_Llama-3.2-1B_paragraph_T92.txt` |
| same, over 22 layers | 8.469e-07 (`layer08.attn_out`) | TinyLlama, paragraph | `attention_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |
| Last 3 rows computed from start_pos = T−3, bit-identical to full prefill | 16/16 layers (Llama), 22/22 layers (TinyLlama) | paragraph | both reports above |
| KV cache filled through the C API (prefill T−3, then 3 single-token steps), read back bit-identical to HF's `DynamicCache` | yes, every layer | both models, paragraph | D14 (2026-12-15, `74545bb`) |
| NaN in rows past the visible positions leaves the output unchanged | yes, bit for bit | synthetic | D14 (2026-12-15, `74545bb`) |
| Same bits for 1, 2, 3 and 8 threads | yes | synthetic | D14 (2026-12-15, `74545bb`) |

## 3. Full forward pass

All values in this section were measured on 2026-12-16 at `a6e3ae6`. The forward-pass results were first measured at `344e3a6` (2026-12-15, D13).

### End-to-end: our full forward pass vs HF at every checkpoint (tolerance err/ref ≤ 1e-4)

Checkpoints per run: 294 for Llama (16 layers × 18 + 6 global), 402 for TinyLlama (22 × 18 + 6). Failing checkpoints: **0 in every run.**

| Model | Prompt (T) | Worst err/ref (checkpoint) | Logits err/ref | Logits max abs error | Max \|logit\| (HF) | Top-1 equal to HF | Smallest HF top-2 gap (position) | Source |
|---|---|---|---|---|---|---|---|---|
| Llama 3.2 1B | short (6) | 2.022e-06 (`layer03.attn_out`) | 4.509e-07 | 1.001e-05 | 2.221e+01 | 6/6 | 5.748e-01 (1) | `forward_e2e_Llama-3.2-1B_short_T6.txt` |
| Llama 3.2 1B | paragraph (92) | 2.459e-06 (`layer15.down`) | 1.022e-06 | 2.861e-05 | 2.798e+01 | 92/92 | 1.525e-02 (79) | `forward_e2e_Llama-3.2-1B_paragraph_T92.txt` |
| Llama 3.2 1B | unicode (32) | 2.454e-06 (`layer09.attn_out`) | 7.170e-07 | 1.907e-05 | 2.660e+01 | 32/32 | 4.107e-02 (3) | `forward_e2e_Llama-3.2-1B_unicode_T32.txt` |
| TinyLlama | short (6) | 1.545e-06 (`final_norm`) | 6.389e-07 | 1.287e-05 | 2.015e+01 | 6/6 | 7.513e-02 (1) | `forward_e2e_TinyLlama-1.1B-Chat-v1.0_short_T6.txt` |
| TinyLlama | paragraph (101) | 5.384e-06 (`final_norm`) | 9.728e-07 | 2.480e-05 | 2.549e+01 | 101/101 | 1.534e-02 (14) | `forward_e2e_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |
| TinyLlama | unicode (41) | 2.674e-06 (`final_norm`) | 8.505e-07 | 2.480e-05 | 2.915e+01 | 41/41 | 3.762e-03 (21) | `forward_e2e_TinyLlama-1.1B-Chat-v1.0_unicode_T41.txt` |

Error at each layer's output (err/ref, paragraph prompt), first layer vs last layer:
- Llama 3.2 1B: 3.991e-07 at `layer00.out`, 8.557e-07 at `layer15.out`.
- TinyLlama: 2.335e-07 at `layer00.out`, 1.305e-06 at `layer21.out`.

### Isolated: each layer fed HF's input for that layer (tolerance err/ref ≤ 1e-5)

| Model | Prompt | Checkpoints | Failing | Worst err/ref (checkpoint) | Head (final_norm + logits from HF's last hidden state): logits err/ref | Source |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | paragraph | 290 | 0 | 1.677e-06 (`layer04.attn_out`) | 2.726e-07 | `forward_isolated_Llama-3.2-1B_paragraph_T92.txt` |
| TinyLlama | paragraph | 398 | 0 | 1.305e-06 (`layer21.out`) | 2.619e-07 | `forward_isolated_TinyLlama-1.1B-Chat-v1.0_paragraph_T101.txt` |

### Prefill then decode (paragraph prompt: prefill T−4 tokens, then 4 single-token steps)

| Model | Position | Step | Logits bit-identical to the full-prompt run | err/ref vs HF | Source |
|---|---|---|---|---|---|
| Llama 3.2 1B | 87 | prefill (last row) | yes | 4.359e-07 | `forward_decode_Llama-3.2-1B_paragraph.txt` |
| Llama 3.2 1B | 88 | decode | yes | 4.573e-07 | same |
| Llama 3.2 1B | 89 | decode | yes | 4.502e-07 | same |
| Llama 3.2 1B | 90 | decode | yes | 3.677e-07 | same |
| Llama 3.2 1B | 91 | decode | yes | 3.721e-07 | same |
| TinyLlama | 96 | prefill (last row) | yes | 4.020e-07 | `forward_decode_TinyLlama-1.1B-Chat-v1.0_paragraph.txt` |
| TinyLlama | 97 | decode | yes | 3.921e-07 | same |
| TinyLlama | 98 | decode | yes | 4.079e-07 | same |
| TinyLlama | 99 | decode | yes | 5.048e-07 | same |
| TinyLlama | 100 | decode | yes | 5.776e-07 | same |

### Tiny synthetic checkpoints (2 layers, random weights, 12 tokens; no download needed)

| Variant | Checkpoints | Failing | Worst err/ref (checkpoint) | Logits err/ref | Source |
|---|---|---|---|---|---|
| untied, no RoPE scaling | 42 | 0 | 4.524e-07 (`layer01.mlp_act`) | 2.404e-07 | `forward_tiny_untied_unscaled.txt` |
| tied, Llama 3 RoPE scaling | 42 | 0 | 1.093e-06 (`layer01.attn_out`) | 5.445e-07 | `forward_tiny_tied_llama3.txt` |

Token-by-token decode from position 0 gives the same bits as the full run, for both variants (D13, first recorded 2026-12-15, `344e3a6`).

## 4. Generation (greedy, 32 new tokens)

Ours: `llm::generate_greedy`. Reference: HF `generate(do_sample=False, max_new_tokens=32)`, fp32 eager. Measured 2026-12-16 at `a6e3ae6`; first recorded in D17 in the same commit.

| Model | Prompt | Tokens equal to HF | Smallest top-2 gap, ours / HF (step) | Largest difference between our gap and HF's at any step (printed to 4 decimals) | Stopped at EOS | Source |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | short ("The capital of France is"), **the milestone** | **32/32** | 0.0185 / 0.0185 (12) | 0.0000 | no | `generate_Llama-3.2-1B_short.txt` |
| Llama 3.2 1B | paragraph | 32/32 | 0.0090 / 0.0090 (16) | 0.0001 | no | `generate_Llama-3.2-1B_paragraph.txt` |
| Llama 3.2 1B | unicode | 32/32 | 0.1315 / 0.1315 (0) | 0.0001 | no | `generate_Llama-3.2-1B_unicode.txt` |
| TinyLlama | short | 32/32 | 0.0187 / 0.0186 (8) | 0.0001 | no | `generate_TinyLlama-1.1B-Chat-v1.0_short.txt` |

Milestone token ids (ours = HF):
`12366 13 1102 374 279 1455 95551 3363 304 9822 323 279 3224 753 6864 323 7928 3363 13 12366 374 279 1455 95551 16036 3158 304 279 7665 9323 323 279`

Generated text, as decoded in each report. For the Llama cases, our C++ `StreamDecoder` output equals HF's `decode(skip_special_tokens=True, clean_up_tokenization_spaces=False)` exactly. TinyLlama has no C++ decoder (D16), so its text is HF's.
- Llama, short: " Paris. It is the most populous city in France and the country’s capital and largest city. Paris is the most populous urban area in the European Union and the"
- Llama, paragraph: " The printing press was a technological revolution, but it was also a cultural revolution. It was a revolution that changed the way people read, wrote, and thought.\n"
- Llama, unicode: ". 1. 2. 3. 4. 5. 6. 7. 8. 9. 10. "
- TinyLlama, short: "Paris.\n\n2. B. The capital of Germany is Berlin.\n\n3. C. The capital of the United States is Washington, D."

The `llm_generate` CLI printed the same ids and text for the milestone prompt (D17, `a6e3ae6`).

## 5. Tokenizer (Llama 3 only)

Measured 2026-12-16 at `27dbefc` (D16).

| Result | Value | Source |
|---|---|---|
| tokenizer.bin contents | 128,256 tokens, 256 of them special | D16 |
| tokenizer.bin size | 1.2 MB | D16 |
| Tokens whose bytes are complete UTF-8 and equal HF's `decode([id])` text exactly | 126,904 | D16 |
| Tokens that are partial UTF-8 characters (HF shows U+FFFD) | 1,352 | D16 |
| Test prompts that round-trip exactly, with and without special tokens, equal to HF's decode | 3/3 | D16 |
| Random id sequences (biased towards partial tokens) where the stream output equals `decode()` | 200/200 | D16 |
| C++ unit test: 4-token sequences over a hand-made vocabulary where streaming equals decode | all 14,641 | D16 |
| C++ unit test: kinds of corrupt file rejected | 7 | D16 |

## 6. Sampling: random number generator (Philox4x64-10)

Measured 2026-12-16 at `6a2e83f` (commit 9a in D18), the commit that added this section. The KS values are from `build/reports/philox_uniformity_ks.txt`, written by the run that verified that commit (not the `a6e3ae6` run above).

| Result | Value | Source |
|---|---|---|
| Random123 published known-answer vectors that match | 3/3 | D18 |
| Blocks equal to `numpy.random.Philox` bit for bit (edge values in every word, plus random) | 556/556 | D18 |
| Consecutive-counter runs equal to numpy across carries (word 0, three words, 256-bit wrap) | 3/3 | D18 |
| `philox_uniform` equal to numpy `Generator.random()` on the same blocks | 3 cases × 10,000 draws, all equal | D18 |
| Portable 64×64-bit multiply equal to the `__int128` one | 100,000/100,000 random pairs | D18 |

KS test against U[0, 1). Fails if p < 0.001, a threshold fixed before running:

| Draws | n | KS D | p |
|---|---|---|---|
| step axis, seed 0, stream 0 | 1,000,000 | 7.300e-04 | 0.6607 |
| step axis, seed 12345, stream 1 | 1,000,000 | 1.158e-03 | 0.1365 |
| step axis, seed 2⁶⁴−1, stream 2⁶⁴−1 | 1,000,000 | 8.119e-04 | 0.5247 |
| stream axis, seed 99, step 5 | 20,000 | 6.456e-03 | 0.3734 |
| negative control: previous 1M draws raised to the power 1.05 (must fail) | 1,000,000 | 1.836e-02 | 0.0000 |

## 7. Sampling: temperature, top-k and top-p filter

Ours: `llm::filter_logits`. Reference: the warper chain built by HF's own `_get_logits_processor` (D18). Both run on the same fp32 rows. Measured 2026-12-18 at `64c45ff` (commit 9b in D18), the commit that added this section.

Settings (T, k, p): (0.6, 50, 0.9) is Llama 3.2's `generate()` default; also (1, 0, 0.9), (1, 0, 0.95), (0.8, 0, 0.5), (1.2, 0, 0.99), (1, 0, 0.999), (0.7, 40, 1).

| Result | Value | Source |
|---|---|---|
| HF's chain for Llama 3.2 1B `generate(do_sample=True)` | Temperature(0.6) → TopK(50) → TopP(0.9), checked | D18 |
| Real logit rows (engine's logits at every prompt position) | 278: Llama 130, TinyLlama 148 | `filter_vs_hf_real.txt` |
| Real rows × settings with kept set equal to HF | **1,946 / 1,946** | `filter_vs_hf_real.txt` |
| Real rows × settings with kept set equal to the exact float64 rule | 1,946 / 1,946 | `filter_vs_hf_real.txt` |
| Closest exact deciding cumulative sum to its threshold, real rows | 2.00e-10 (p = 0.999); 6.46e-05 at Llama's defaults | `filter_vs_hf_real.txt` |
| Synthetic rows × settings equal to HF | 106 / 112; the 6 others are all ties on the row rounded to 1/8, each explained | `filter_vs_hf_synthetic.txt` |
| Constructed tie straddling the cutoff | ours keeps token 20 (lower id), HF keeps 30; reason "tie" | `filter_vs_hf_tie.txt` |
| Constructed fp32-rounding case | HF removes a token whose exact cumulative sum is 2.43e-09 above the threshold; reason "rounding" | `filter_vs_hf_rounding.txt` |
| Temperature output bit-identical to HF | every row and setting | all four reports (a mismatch fails the test) |

## 8. Sampling: sampler and sampled generation

Ours: `llm::sample_token`, `llm::generate_sample`. Our random numbers are not torch's, so the comparison is statistical. Draw frequencies are tested against the distribution HF samples from, by chi-square. A test fails if p < 0.001, a threshold fixed before running. Each test has a negative control that must fail. Measured 2026-12-18 at `bd069c2` (commit 9c in D18), the commit that added this section.

Draws vs HF's distribution, 200,000 per case along the step axis (`sample_vs_hf_distribution.txt`; control: the same draws against HF's distribution at 1.1 × T):

| Row | T / k / p | Support | Bins | χ² | p | Draws outside support | Control p |
|---|---|---|---|---|---|---|---|
| 10 logits | 1.0 / 0 / 1.0 | 10 | 10 | 6.3 | 0.7055 | 0 | 1.09e-219 |
| 10 logits | 0.7 / 3 / 1.0 | 3 | 3 | 3.2 | 0.1977 | 0 | 1.80e-53 |
| 10 logits | 1.0 / 0 / 0.8 | 4 | 4 | 1.6 | 0.6622 | 0 | 1.37e-52 |
| 10 logits | 0.6 / 50 / 0.9 | 4 | 4 | 2.9 | 0.4100 | 0 | 1.38e-105 |
| normal, n = 128,256, σ = 2 | 0.6 / 50 / 0.9 | 20 | 20 | 12.2 | 0.8771 | 0 | 0.00e+00 (underflow) |
| normal, n = 128,256, σ = 2 | 1.0 / 0 / 0.9 | 30,102 | 8,115 | 8114.9 | 0.4952 | 0 | 0.00e+00 (underflow) |

| Result | Value | Source |
|---|---|---|
| Stream axis: 20,000 streams, one draw each (seed 3, step 7), 10 logits, 1.0 / 0 / 0.8 | χ² 5.75, p 0.1242, 0 outside | `sample_streams_vs_hf_distribution.txt` |
| End to end, tiny checkpoint: first two generated tokens over 20,000 seeds vs HF's P(t1)·P(t2 \| t1), 0.9 / 8 / 0.8 | 26 cells, χ² 23.26, p 0.5622, 0 outside; control (t2 ignores t1) p 0.00e+00 | `sample_tiny_joint_vs_hf.txt` |
| Llama 3.2 1B, milestone prompt, 0.6 / 50 / 0.9, seeds 1–3 (stream 0) + seed 1 stream 1, 32 tokens each: sampled tokens in both our and HF's kept set (teacher-forced logits) | 128 / 128 | `sample_Llama-3.2-1B_short.txt` |
| Same runs: kept set equal to HF's | 128 / 128 steps | same |
| Same runs: kept-set size per step | 1 to 14 tokens | same |
| Same seed rerun gives the same tokens; temperature 0 equals greedy; all 4 runs distinct | yes; yes; yes | same |
| CLI `--temperature 0.6 --top-k 50 --top-p 0.9 --seed 1` prints the same ids as the C API, and the same text as HF's decode | yes | `test_llama_sampling` |
| Same tokens at 1 and 8 threads (tiny checkpoint, 50 seeds × 20 tokens) | yes | `test_generate_sample_reproducible` |

Sampled text, as decoded in the report:
- Seed 1: " Paris. Paris is a city that is known for its grand architecture and rich history. Paris is also the most visited city in the world. Paris is home to"
- Seed 2: " Paris. It is the most populous city in France. It is also the capital of the French Community of Belgium and the French Community of the Netherlands. It is"
- Seed 3: " Paris, the largest city in the country. It is the most visited city in the world. The city has a population of about 2 million people. It"
- Seed 1, stream 1: " Paris. The capital of France is Paris." and then that sentence repeated. From step 10 on, every kept set has a single token. This is the model at these settings, not the sampler (D18).

The seed 2 text is factually wrong ("French Community of Belgium and ... of the Netherlands"). That is the 1B base model's output, not an engine error: each token is in HF's kept set at that step.

## 9. Test counts

| Result | Value | Source | Measured |
|---|---|---|---|
| Fast Python suite (`pytest -m "not slow"`) | 117 tests in 54 s | D16 | 2026-12-16, `27dbefc` |
| Full Python suite (`pytest`) | 176 tests in 10.7 minutes | D16 | 2026-12-16, `27dbefc` |
| C++ unit tests | 50 run, 0 failed | D17 | 2026-12-16, `a6e3ae6` |
| Fast Python suite (`pytest -m "not slow"`) | 117 passed, 69 deselected, in 29.33 s | D17 | 2026-12-16, `a6e3ae6` |
| Full Python suite (`pytest`) | 183 passed, 3 skipped (expected TinyLlama skips), in 1883.87 s (31 min 23 s) | D17 | 2026-12-16, `a6e3ae6` |
| C++ unit tests | 54 run, 0 failed | D18 | 2026-12-16, `6a2e83f` |
| Fast Python suite (`pytest -m "not slow"`) | 125 passed, 69 deselected, in 30.26 s | D18 | 2026-12-16, `6a2e83f` |
| C++ unit tests | 62 run, 0 failed | D18 | 2026-12-18, `64c45ff` |
| Fast Python suite (`pytest -m "not slow"`) | 130 passed, 70 deselected, in 39.85 s | D18 | 2026-12-18, `64c45ff` |
| `test_filter_vs_hf_real_logits` (slow) | 1 passed in 259.98 s | D18 | 2026-12-18, `64c45ff` |
| C++ unit tests | 69 run, 0 failed | D18 | 2026-12-18, `bd069c2` |
| Fast Python suite (`pytest -m "not slow"`) | 137 passed, 71 deselected, in 108.77 s | D18 | 2026-12-18, `bd069c2` |
| `test_generate.py` + `test_llama_sampling` (slow) | 8 passed, 3 skipped (expected TinyLlama skips), in 379.52 s | D18 | 2026-12-18, `bd069c2` |
| Full Python suite on Linux (Kaggle CPU, section 10) | 206 passed, 3 failed, 3 skipped, in 3169.30 s (52 min 49 s) | D20 | 2026-12-18, `94ef485` |
| C++ unit tests | 69 run, 0 failed | D20 | 2026-12-18, the commit after `94ef485` |
| Fast Python suite (`pytest -m "not slow"`) | 143 passed, 71 deselected, in 49.16 s | D20 | 2026-12-18, the commit after `94ef485` |
| Fast Python suite (`pytest -m "not slow"`), Windows, no CUDA build | 146 passed, 1 skipped (CUDA test), 71 deselected, in 118.35 s | D21 | 2026-12-19, `2408645` |
| Fast Python suite on a Kaggle T4, `LLM_CUDA=1` (section 11) | 146 passed, 1 failed, 71 deselected, in 33.80 s | D21 | 2026-12-19, `2408645` |
| Fast Python suite on Linux (Kaggle CPU, section 12) | 143 passed, 71 deselected, in 48.89 s | D20 | 2026-12-18, `0c5b1ac` |
| Full Python suite on Linux (Kaggle CPU, section 12) | 211 passed, 3 skipped, 0 failed, in 3017.63 s (50 min 17 s) | D20 | 2026-12-18, `0c5b1ac` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 13) | 176 passed, 0 skipped, 71 deselected, in 94.72 s | D22 | 2026-12-19, `fe52e5b` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 13) | 10 run, 0 failed; 0 errors, 0 bytes leaked | D22 | 2026-12-19, `fe52e5b` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 14) | 184 passed, **1 failed** (RMSNorm bound, D23), 71 deselected, in 111.15 s | D23 | 2026-12-19, `f1e7a38` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 14) | 14 run, 0 failed; 0 errors, 0 bytes leaked | D23 | 2026-12-19, `f1e7a38` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 15), two runs | 189 passed, 0 failed, 0 skipped, 71 deselected, in 114.74 s and 108.16 s | D23 | 2026-12-21, `498fedf` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 15), two runs | 14 run, 0 failed; 0 errors, 0 bytes leaked | D23 | 2026-12-21, `498fedf` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 16) | 201 passed, 0 failed, 71 deselected, in 581.44 s | D24 | 2026-12-21, `1b711f1` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 16) | 16 run, 0 failed; 0 errors, 0 bytes leaked | D24 | 2026-12-21, `1b711f1` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 17) | 223 passed, 0 failed, 71 deselected, in 577.68 s | D25 | 2026-12-21, `5a37dfb` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 17) | 21 run, 0 failed; 0 errors, 0 bytes leaked | D25 | 2026-12-21, `5a37dfb` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 18) | 233 passed, 0 failed, 71 deselected, in 621.10 s | D25 | 2026-12-21, `c680dda` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 18) | 23 run, 0 failed; 0 errors, 0 bytes leaked | D25 | 2026-12-21, `c680dda` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 19) | 262 passed, 3 skipped, 0 failed, 71 deselected, in 781.42 s | D26 | 2026-12-22, `97e0fe6` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 19) | 24 run, 0 failed; 0 errors, 0 bytes leaked | D26 | 2026-12-22, `97e0fe6` |
| `-m "not slow or cuda"` on a Kaggle T4, `LLM_CUDA=1` (section 20) | 274 passed, 0 skipped, 0 failed, 71 deselected, in 774.65 s | D27 | 2026-12-22, `22e71f0` |
| `run_cuda_tests` under `compute-sanitizer` memcheck (section 20) | 24 run, 0 failed; 0 errors, 0 bytes leaked | D27 | 2026-12-22, `22e71f0` |

These timings describe the test suite, not the engine's speed. About 17 minutes of the `a6e3ae6` full run was one test, Llama's prefill-then-decode check. The cause is suspected to be memory pressure, but is unconfirmed (D17). Compare the full-run times with that in mind.

## 10. Linux: Kaggle CPU session (10a)

Full run of `tools/kaggle/run.sh full` at **`94ef485`**, 2026-12-18 16:08 UTC (D20). Values are from that run's log (`run_20261218T160826Z_full.log`) and reports, kept locally in `kaggle_runs/2026-12-18_94ef485/` (git-ignored).

*Machine (`environment.txt`):* Linux 6.18.55, glibc 2.39; Intel Xeon @ 2.20 GHz, 4 logical CPUs, `OMP_NUM_THREADS` not set; 31.3 GiB RAM; g++ 13.3.0, CMake 4.5.1, Ninja 1.13.2; Python 3.13.18 with the pinned packages (torch 2.15.0+cpu, transformers 5.27.1, numpy 2.5.5); no nvcc, no GPU.

| Result | Value |
|---|---|
| Build | 25/25 targets, no errors |
| C++ unit tests (CTest) | passed |
| Full Python suite | **206 passed, 3 failed, 3 skipped** (expected TinyLlama skips), 212 collected, in 3169.30 s (52 min 49 s) |
| Failures | 3 tests that assumed torch rounds identically on every CPU; fixed in the next commit (D20) |

All engine accuracy tests passed. Compared with the Windows reports (sections 3–4):

| Model | Prompt (T) | Checkpoints failing | Worst err/ref, Linux (checkpoint) | Logits err/ref, Linux | Logits err/ref, Windows | Top-1 equal to HF |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | short (6) | 0 / 294 | 2.609e-06 (`layer07.gate`) | 4.294e-07 | 4.509e-07 | 6/6 |
| Llama 3.2 1B | paragraph (92) | 0 / 294 | 2.252e-06 (`layer06.attn_out`) | 6.390e-07 | 1.022e-06 | 92/92 |
| Llama 3.2 1B | unicode (32) | 0 / 294 | 3.964e-06 (`layer09.attn_out`) | 6.364e-07 | 7.170e-07 | 32/32 |
| TinyLlama | short (6) | 0 / 402 | 2.841e-06 (`final_norm`) | 7.454e-07 | 6.389e-07 | 6/6 |
| TinyLlama | paragraph (101) | 0 / 402 | 4.943e-06 (`final_norm`) | 7.670e-07 | 9.728e-07 | 101/101 |
| TinyLlama | unicode (41) | 0 / 402 | 3.012e-06 (`layer15.attn_out`) | 6.706e-07 | 8.505e-07 | 41/41 |

- **Isolated layers:** 0 failing. Llama worst 1.462e-06 (`layer02.attn_out`), head logits 2.045e-07. TinyLlama worst 1.027e-06 (`layer00.q_rope`), head logits 4.490e-07.
- **Prefill then decode:** logits bit-identical to the full-prompt run at every position, for both models. err/ref vs HF: Llama 3.266e-07 to 4.359e-07, TinyLlama 4.079e-07 to 6.931e-07.
- **Greedy generation:** 32/32 tokens equal to HF in all four cases. The token ids are the same as on Windows; only HF's printed top-2 gaps differ, in the 4th decimal.
- **Sampling:** `sample_vs_hf_distribution`, `sample_streams_vs_hf_distribution`, `sample_tiny_joint_vs_hf`, `sample_Llama-3.2-1B_short`, `philox_uniformity_ks` and `filter_vs_hf_real` have exactly the same content as the Windows reports, apart from line endings.
- **Filter vs HF, synthetic:** every difference is explained. The tie counts differ from Windows (e.g. 425 vs 442 tokens for logit −0.375) because HF's unstable sort orders tied tokens differently on each platform.

Why the errors differ between platforms: the HF reference itself differs (torch's CPU kernels pick different code paths per CPU); this run does not show whether our own logits are bit-identical across platforms.

## 11. CUDA: Kaggle T4 session (10b)

Run of `tools/kaggle/run.sh fast` with `LLM_CUDA=1` at **`2408645`**, 2026-12-19 15:23–15:26 UTC (D21). **Source: the run's log only.** The session was stopped before its output was downloaded, so `cuda_device.txt` and `cuda_device_vs_nvidia_smi.txt` were lost. The log has `llm_device_info`'s full output, which is quoted below. The comparison report will come from the next GPU run.

*Machine (`environment.txt`, printed in the log):* Linux 6.18.55, glibc 2.39; Intel Xeon @ 2.00 GHz, 4 logical CPUs; 31.3 GiB RAM; g++ 13.3.0, CMake 4.5.1, Ninja 1.13.2; **nvcc 13.0.88** (`/usr/local/cuda/bin/nvcc`, found on PATH); NVIDIA driver 580.178.04 (CUDA 13.0); **two Tesla T4s**; Python 3.13.16 with the pinned packages (torch 2.15.0+cpu).

| Result | Value |
|---|---|
| CMake | CUDA compiler NVIDIA 13.0.88 with host compiler GNU 13.3.0; CUDAToolkit 13.0.88; architectures 75 |
| Build | 32/32 targets, no warnings or errors |
| C++ unit tests (CTest) | `unit_tests` passed (0.12 s); `cuda_tests` passed (0.74 s) |
| `llm_device_info` | `result: ok`; launch check (100000 threads, blocks of 256) passed on both devices |
| Fast Python suite | **146 passed, 1 failed**, 71 deselected (218 collected), in 33.80 s |
| Failure | `test_device_info_matches_nvidia_smi`: `KeyError` on the peak-bandwidth label, which held a second `": "` that the parser split at. A bug in the test's parsing. Device 0's checks against nvidia-smi (name, compute capability, memory bound, launch check) had passed by then; device 1 was not reached. Fixed in `be3c456` (D21) |

*Device report (`llm_device_info`).* Both devices gave identical values apart from the PCI bus id (`0000:00:04.0` and `0000:00:05.0`):

| Property | Value |
|---|---|
| Name, compute capability | Tesla T4, 7.5 |
| SMs, warp size, max threads per block | 40, 32, 1024 |
| Total global memory (`cudaDeviceProp`) | 15636037632 bytes (14911.7 MiB) |
| `cudaMemGetInfo` total / free | 15636037632 bytes (14911.7 MiB) / 15526068224 bytes (14806.8 MiB) |
| L2 cache | 4194304 bytes (4.0 MiB) |
| Shared memory: per block, opt-in max per block, per SM | 49152, 65536, 65536 bytes (48, 64, 64 KiB) |
| Memory clock, bus width | 5001000 kHz, 256 bits |
| Peak DRAM bandwidth, **computed** (2 × clock × bus width / 8; not measured) | 320.1 GB/s |
| CUDA driver supports / runtime | 13.0 / 13.0 |

- **Memory, three numbers:** nvidia-smi lists 15360 MiB per board. CUDA's total is 14911.7 MiB, 448.3 MiB less, which is what the driver reserves. `cudaMemGetInfo`'s total equals `totalGlobalMem` exactly. Free memory at query time was 104.9 MiB below the total. That is after this process created its CUDA context; the overhead was not separated from other uses.
- **Checked on Linux in this run:** every test of the fast suite other than the failing one passed. That includes the three fixed in `fd700ee` (`test_f16_to_f32_is_exact_for_every_bit_pattern`, `test_filter_vs_hf_tie_at_cutoff`, `test_filter_vs_hf_rounding_at_cutoff`) and the new pure-logic tests. The sitecustomize shadow from `0c5b1ac` is covered in D20.

## 12. Linux: Kaggle CPU session at `0c5b1ac` (full suite, no failures)

Two runs on 2026-12-18 in the same CPU session, recorded on 2026-12-19: `run.sh fast` at 17:22 UTC and `run.sh full` at 17:26–18:16 UTC, both at **`0c5b1ac`**. Values are from their logs and the full run's reports, in `kaggle_runs/2026-12-18_0c5b1ac/` (git-ignored). This is the commit after D20's three test fixes (`fd700ee`) and the sitecustomize shadow (`0c5b1ac`).

*Machine (`environment.txt`):* the same as section 10. Linux 6.18.55, Intel Xeon @ 2.20 GHz, 4 logical CPUs, 31.3 GiB RAM, g++ 13.3.0, Python 3.13.18, pinned packages; no nvcc, no GPU. Both runs reused the venv already in the session (`reusing /tmp/llm-work/venv`).

| Result | Value |
|---|---|
| Build | 25/25 targets; CTest passed |
| Fast suite | 143 passed, 71 deselected, in 48.89 s |
| **Full suite** | **211 passed, 3 skipped** (the expected TinyLlama skips), **0 failed**, in 3017.63 s (50 min 17 s). The first full Linux run with no failures |

- **Every report the full run shares with the `94ef485` run (section 10) is byte-identical:** all forward, decode, generation, per-op, RoPE, sampling and filter reports. So the engine's results and the HF references repeat exactly on this machine type.
- **The three tests rewritten in `fd700ee` pass on Linux,** and the two new reports show what they found:
  - `filter_vs_hf_tie.txt`: HF kept tokens [10, 20] of the tied pair on this machine, and the kept sets are equal.
  - `filter_vs_hf_rounding.txt`: the case was found in the "HF above" direction, on the seed 7 row, at token 1777. The exact cumulative sum is 1.0000327730e-01 and HF's fp32 sum is 1.0000330210e-01 (+2.48e-08), against a threshold of 1.0000329465e-01. HF keeps the token, the exact rule removes it, and the report explains it as "rounding".
- **Sitecustomize:** 0 `wrapt` messages in both logs. Because the venv was reused, no Python started before the shadow, so this does not test the venv-creation path (see section 13).

## 13. CUDA: Kaggle T4 session at `fe52e5b` (11a upload, 11b embedding)

Run of `run.sh fast` with `LLM_CUDA=1` at **`fe52e5b`**, 2026-12-19 15:57–16:00 UTC (D22). Values are from the log (`run_20261219T155705Z_fast.log`) and reports in `kaggle_runs/2026-12-19_fe52e5b/` (git-ignored). *Machine:* as in section 11 (two Tesla T4s, driver 580.178.04, nvcc 13.0.88, g++ 13.3.0, Xeon @ 2.00 GHz, Python 3.13.16). `cuda_device.txt` repeats section 11's device values, with shared memory now in KiB (48.0 / 64.0 / 64.0).

| Result | Value |
|---|---|
| Build (first nvcc build of 11a and 11b) | 38/38 targets, no warnings or errors |
| CTest | `unit_tests` passed (0.12 s); `cuda_tests` passed (0.72 s) |
| `compute-sanitizer` | found at `/usr/local/cuda/bin/compute-sanitizer` |
| `run_cuda_tests` under memcheck (`--leak-check full`) | 10 tests, 0 failed; **LEAK SUMMARY: 0 bytes leaked in 0 allocations; ERROR SUMMARY: 0 errors** |
| pytest, `-m "not slow or cuda"` | **176 passed, 0 failed, 0 skipped**, 71 deselected (247 collected), in 94.72 s |
| CUDA tests within it | `test_cuda_device.py` 2, `test_cuda_embed.py` 22, `test_gpu_weights.py` 7 (including the run under `compute-sanitizer` and both real models) |

*Weight upload (`gpu_weights_*.txt`).* Plain `cudaMemcpy` from pageable host memory in 64 MiB chunks to device 0. The time covers the copy loop and the final `cudaDeviceSynchronize`. GB = 1e9 bytes.

| Model | Data bytes | Upload time | Rate | Pointers at the right offset | Readback | Embed check (7 ids × 2048) |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | 4,943,257,600 | **1.075 s** | **4.60 GB/s** | 147 / 147 | identical | bit-identical to the CPU lookup |
| TinyLlama 1.1B | 4,400,193,536 | **1.010 s** | **4.35 GB/s** | 201 / 201 | identical | bit-identical to the CPU lookup |

- Each rate is one measurement from one run: a load-time figure, not a benchmark. Device bases were 256-byte aligned for both models. The pointer counts match the models: 1 + 16×9 + 2 for Llama, 1 + 22×9 + 2 for TinyLlama.
- **Device report vs nvidia-smi, first complete run** (`cuda_device_vs_nvidia_smi.txt`). This is the test that failed on the colon-parser bug at `2408645` (section 11), now passing on GPU with the fix from `be3c456`.
  - Both devices matched by bus id (`0000:00:04.0`, `0000:00:05.0`): name Tesla T4, compute capability 7.5 by both sources.
  - Memory: CUDA 14911.7 MiB vs nvidia-smi 15360 MiB.
  - Memory clock: CUDA 5001000 kHz vs nvidia-smi's maximum of 5001 MHz. The two sources agree on the clock that the computed 320.1 GB/s peak uses.
- **Sitecustomize:** 1 `wrapt` message, printed while the venv was being created, the same as section 11.

## 14. CUDA: Kaggle T4 session at `f1e7a38` (12a RMSNorm, 12b SiLU-multiply)

Run of `run.sh fast` with `LLM_CUDA=1` at **`f1e7a38`**, 2026-12-19 16:17–16:19 UTC (D23). Values are from the log (`run_20261219T161712Z_fast.log`) and reports in `kaggle_runs/2026-12-19_f1e7a38/` (git-ignored). That folder also holds a copy of the `fe52e5b` log, byte-identical to the one in section 13. *Machine:* as in section 13 (two Tesla T4s, driver 580.178.04, nvcc 13.0.88, g++ 13.3.0, Xeon @ 2.00 GHz, Python 3.13.16). The session's venv was reused, so no `wrapt` message was printed.

| Result | Value |
|---|---|
| Build (first nvcc build of 12a and 12b) | fresh configure; 38/38 targets, no warnings or errors |
| CTest | `unit_tests` passed (0.12 s); `cuda_tests` passed (0.72 s) |
| `run_cuda_tests` under memcheck (`--leak-check full`) | 14 tests, 0 failed; **LEAK SUMMARY: 0 bytes leaked in 0 allocations; ERROR SUMMARY: 0 errors** |
| pytest, `-m "not slow or cuda"` | **184 passed, 1 failed**, 71 deselected (256 collected), in 111.15 s |
| **Failure** | `test_rmsnorm_real_activations[TinyLlama-1.1B-Chat-v1.0]`: **`layer06.attn_norm` at 5 ULP from the CPU op, against the approved bound of 4** (err/ref 1.397e-07, within the 1e-6 bound). The bound was not changed; the analysis is in D23 |

*RMSNorm (`cuda_rmsnorm_*.txt`), GPU against the CPU op.* Bound (D23): ≤ 4 ULP and err/ref ≤ 1e-6 on every element.

| Input | Norms | Max ULP vs CPU | Worst err/ref vs CPU | Worst err/ref vs HF | Result |
|---|---|---|---|---|---|
| Random: the CPU test's 9 cases plus dims 7, 255, 256, 257 at T = 1 and 92 | 17 cases | 3 (`[5, 2048] outliers`, `[92, 255]`, `[92, 256]`, `[92, 257]`) | 1.454e-07 (`[92, 257]`) | n/a | pass; GPU ≤ 3 ULP from exact float64, CPU 0 ULP in every case |
| Llama 3.2 1B, paragraph T = 92, HF's captured inputs | 33 | 3 (every norm) | 1.713e-07 (`layer15.attn_norm`) | 2.470e-07 (`layer02.attn_norm`) | pass |
| TinyLlama, paragraph T = 101, HF's captured inputs | 45 | **5 (`layer06.attn_norm`)**; 4 (`layer05.ffn_norm`); 3 for the other 43 | 2.188e-07 (`layer02.attn_norm`) | 2.794e-07 (`layer06.attn_norm`) | **fail** (1 norm) |

The tests that RMSNorm is bit-identical on repeated runs, that a row computed alone (decode) equals the same row in a batch of 92 (prefill), that in place equals out of place, and that bad arguments are rejected all passed.

*SiLU-multiply (`cuda_silu_mul_*.txt`), GPU against the CPU op.* The ULP bound applies where |gate| ≤ 20 and gate is 0 or normal (D23); err/ref ≤ 1e-6 applies everywhere.

| Input | Max ULP, \|gate\| ≤ 20 | Max ULP outside that domain | Worst err/ref vs CPU | Result |
|---|---|---|---|---|
| Random: the CPU test's gates (20,011), uniform [−20, 20] (50,000), n = 1, 257, 92 × 8192 | 3 | 2645 (the CPU test's gates beyond ±88, where fp32 `expf` overflows; D13, D23) | 9.183e-08 | pass |
| Llama 3.2 1B, every layer's `mlp_act`, T = 92 | 3 | 1 (`layer15`) | 1.341e-07 (`layer02`) | pass; largest \|gate\| 26.967 |
| TinyLlama, every layer's `mlp_act`, T = 101 | 3 | 0 | 1.119e-07 (`layer04`) | pass; largest \|gate\| 20.419 |

- GPU vs exact float64 inside the ULP domain: at most 3 ULP in every SiLU case. Worst err/ref against HF's `mlp_act`: 1.341e-07 (Llama), 1.109e-07 (TinyLlama).
- The special-value test (all 81 pairs, bit-identical to the fp32 expression) and the aliasing tests passed.

## 15. CUDA: Kaggle T4 session at `498fedf` (RMSNorm bit for bit against its fp32 model)

Two runs of `run.sh fast` with `LLM_CUDA=1` at **`498fedf`** in one session on 2026-12-21: 15:45:59 UTC (which created the venv) and 15:49:56 UTC (which reused it). Values are from both logs (`run_20261221T154559Z_fast.log`, `run_20261221T154956Z_fast.log`) and from the reports, which come from the **second** run (each run overwrites them). Everything is in `kaggle_runs/2026-12-21_498fedf/` (git-ignored). *Machine:* as in section 13 (two Tesla T4s, driver 580.178.04, nvcc 13.0.88, g++ 13.3.0, Xeon @ 2.00 GHz, Python 3.13.16). This is the first nvcc build of the round-to-nearest intrinsics and of the new tests (D23, decision of 2026-12-21).

| Result | Run 1 (15:45) | Run 2 (15:49) |
|---|---|---|
| Build | fresh configure; 38/38 targets, no warnings | fresh configure; 38/38 targets, no warnings |
| CTest | `unit_tests`, `cuda_tests` passed | `unit_tests`, `cuda_tests` passed |
| `run_cuda_tests` under memcheck | 14 tests, 0 failed; 0 errors; 0 bytes leaked | 14 tests, 0 failed; 0 errors; 0 bytes leaked |
| pytest, `-m "not slow or cuda"` | **189 passed**, 0 failed, 0 skipped, 71 deselected, in 114.74 s | **189 passed**, 0 failed, 0 skipped, 71 deselected, in 108.16 s |
| `wrapt` messages | 1, while the venv was created | 0 |

- **RMSNorm equals its fp32 model bit for bit:** `bits_off_model` is 0 in all 17 random cases and all 78 real norms (33 Llama, 45 TinyLlama). The C++ test `cuda_rmsnorm_matches_model_bitwise_and_cpu_within_bound` passed under memcheck in both runs.
- **Against the CPU op, bound `worst_case_ulp(dim)`:** random cases at most 3 ULP (bound 9 to 24 by dim). Every Llama norm at 3 ULP. TinyLlama: 43 norms at 3, `layer05.ffn_norm` at 4, `layer06.attn_norm` at **5**, all under the bound of 12. Worst err/ref vs the CPU op 2.188e-07 (TinyLlama `layer02.attn_norm`).
- **The intrinsics changed no result.** Every random case and every real norm has the same max ULP, err/ref vs the CPU op and err/ref vs HF as at `f1e7a38` (section 14), including the same 5 ULP at TinyLlama `layer06.attn_norm`. nvcc's code at `f1e7a38` already computed exactly these round-to-nearest operations.
- **SiLU-multiply:** all three reports are byte-identical to section 14's.

*Worst element of each real norm* (report section "worst element of each norm"). The columns are D23's split, in ULPs of the exact y:

    GPU − CPU = shared + elem − cpu

- **shared:** from the row's one inv_rms.
- **elem:** the two per-element roundings.
- **cpu:** the CPU op's own rounding.
- **sum err**, **inv_rms err:** the row's relative errors, in u = 2⁻²⁴, taken from the model; the GPU's are the same, since it equals the model bit for bit.
- **m:** the mantissa of |y|.
- **HF vs CPU:** HF's own ULP distance from the CPU op at that element, and its maximum over that row.

*TinyLlama, T = 101* (`cuda_rmsnorm_real_TinyLlama-1.1B-Chat-v1.0_paragraph_T101`):

| Norm | Row, col | ULP | shared | elem | cpu | sum err | inv_rms err | m | HF vs CPU: here / row max |
|---|---|---|---|---|---|---|---|---|---|
| `layer00.attn_norm` | 8, 213 | 3 | +1.44 | +1.20 | -0.36 | -0.23u | -1.47u | 1.949 | 3 / 3 |
| `layer00.ffn_norm` | 4, 387 | 3 | +1.71 | +0.85 | -0.45 | -1.54u | +1.78u | 1.920 | 3 / 3 |
| `layer01.attn_norm` | 19, 20 | 3 | +1.64 | +0.94 | -0.43 | -0.38u | +1.66u | 1.969 | 3 / 3 |
| `layer01.ffn_norm` | 29, 1435 | 3 | +1.34 | +1.20 | -0.46 | -1.41u | +1.35u | 1.979 | 1 / 2 |
| `layer02.attn_norm` | 15, 964 | 3 | -1.45 | -1.10 | +0.44 | +0.46u | -1.51u | 1.932 | 0 / 2 |
| `layer02.ffn_norm` | 19, 895 | 3 | -1.40 | -1.12 | +0.48 | +0.98u | -1.42u | 1.978 | 0 / 1 |
| `layer03.attn_norm` | 6, 733 | 3 | +1.19 | +1.31 | -0.50 | +0.30u | -1.21u | 1.966 | 3 / 3 |
| `layer03.ffn_norm` | 1, 0 | 3 | +1.73 | +0.96 | -0.31 | +1.08u | -1.97u | 1.750 | 1 / 2 |
| `layer04.attn_norm` | 14, 1495 | 3 | +1.52 | +0.99 | -0.49 | -1.44u | +1.53u | 1.989 | 0 / 1 |
| `layer04.ffn_norm` | 15, 89 | 3 | +1.52 | +1.07 | -0.41 | -1.28u | +1.63u | 1.856 | 1 / 1 |
| `layer05.attn_norm` | 32, 86 | 3 | -1.83 | -0.90 | +0.27 | +1.48u | -1.83u | 1.994 | 3 / 3 |
| **`layer05.ffn_norm`** | 0, 459 | **4** | +2.38 | +1.18 | -0.44 | -2.65u | +2.43u | 1.962 | 4 / 4 |
| **`layer06.attn_norm`** | 0, 101 | **5** | +3.49 | +1.13 | -0.38 | -5.01u | +3.61u | 1.932 | 1 / 2 |
| `layer06.ffn_norm` | 10, 310 | 3 | -1.32 | -1.23 | +0.45 | +0.05u | -1.33u | 1.975 | 3 / 3 |
| `layer07.attn_norm` | 47, 1027 | 3 | +1.51 | +1.15 | -0.35 | +0.04u | -1.52u | 1.981 | 3 / 3 |
| `layer07.ffn_norm` | 1, 257 | 3 | -1.43 | -1.32 | +0.25 | -0.78u | +1.50u | 1.902 | 3 / 3 |
| `layer08.attn_norm` | 46, 117 | 3 | +1.25 | +1.33 | -0.42 | -0.93u | +1.32u | 1.898 | 3 / 3 |
| `layer08.ffn_norm` | 13, 1297 | 3 | +1.29 | +1.25 | -0.46 | +0.95u | -1.31u | 1.967 | 1 / 2 |
| `layer09.attn_norm` | 57, 749 | 3 | +1.28 | +1.22 | -0.50 | +0.24u | -1.37u | 1.869 | 1 / 2 |
| `layer09.ffn_norm` | 1, 97 | 3 | +1.60 | +0.96 | -0.44 | -1.68u | +1.87u | 1.712 | 0 / 1 |
| `layer10.attn_norm` | 48, 749 | 3 | -1.53 | -1.10 | +0.37 | -1.25u | +1.59u | 1.925 | 3 / 3 |
| `layer10.ffn_norm` | 4, 645 | 3 | +1.43 | +1.30 | -0.27 | -0.27u | +1.46u | 1.955 | 3 / 3 |
| `layer11.attn_norm` | 10, 134 | 3 | +1.33 | +1.28 | -0.38 | -1.31u | +1.34u | 1.995 | 3 / 3 |
| `layer11.ffn_norm` | 11, 90 | 3 | -1.81 | -0.80 | +0.40 | -1.28u | +1.94u | 1.866 | 3 / 3 |
| `layer12.attn_norm` | 23, 1473 | 3 | -1.54 | -1.02 | +0.44 | +0.12u | -1.55u | 1.996 | 0 / 2 |
| `layer12.ffn_norm` | 6, 417 | 3 | -1.68 | -0.86 | +0.46 | -1.62u | +1.69u | 1.994 | 3 / 3 |
| `layer13.attn_norm` | 0, 48 | 3 | +1.33 | +1.21 | -0.46 | -1.07u | +1.51u | 1.754 | 1 / 2 |
| `layer13.ffn_norm` | 4, 857 | 3 | -1.58 | -1.04 | +0.39 | -1.55u | +1.60u | 1.977 | 0 / 2 |
| `layer14.attn_norm` | 8, 127 | 3 | -1.40 | -1.17 | +0.43 | +0.51u | -1.46u | 1.928 | 3 / 3 |
| `layer14.ffn_norm` | 0, 11 | 3 | +1.92 | +0.86 | -0.22 | -2.20u | +1.97u | 1.953 | 0 / 1 |
| `layer15.attn_norm` | 18, 20 | 3 | -1.37 | -1.20 | +0.43 | -0.57u | +1.38u | 1.994 | 3 / 3 |
| `layer15.ffn_norm` | 46, 5 | 3 | +1.86 | +0.97 | -0.16 | -1.42u | +2.07u | 1.799 | 1 / 2 |
| `layer16.attn_norm` | 8, 593 | 3 | +1.39 | +1.29 | -0.32 | -1.83u | +1.42u | 1.964 | 1 / 1 |
| `layer16.ffn_norm` | 9, 1666 | 3 | +1.26 | +1.28 | -0.46 | -0.89u | +1.30u | 1.936 | 3 / 3 |
| `layer17.attn_norm` | 6, 90 | 3 | +1.35 | +1.24 | -0.41 | -1.82u | +1.41u | 1.916 | 1 / 2 |
| `layer17.ffn_norm` | 26, 1212 | 3 | -1.23 | -1.32 | +0.45 | -1.11u | +1.31u | 1.880 | 3 / 3 |
| `layer18.attn_norm` | 0, 52 | 3 | -1.48 | -1.26 | +0.26 | +1.73u | -1.56u | 1.899 | 1 / 2 |
| `layer18.ffn_norm` | 13, 23 | 3 | +1.60 | +1.18 | -0.22 | -1.82u | +1.63u | 1.963 | 1 / 3 |
| `layer19.attn_norm` | 1, 258 | 3 | +1.47 | +1.24 | -0.29 | -1.11u | +1.51u | 1.948 | 3 / 3 |
| `layer19.ffn_norm` | 3, 1114 | 3 | +1.29 | +1.35 | -0.36 | +1.39u | -1.31u | 1.960 | 1 / 2 |
| `layer20.attn_norm` | 2, 458 | 3 | +1.49 | +1.25 | -0.26 | -0.77u | +1.54u | 1.942 | 1 / 2 |
| `layer20.ffn_norm` | 0, 768 | 3 | +1.77 | +0.76 | -0.47 | -0.27u | +1.82u | 1.948 | 3 / 3 |
| `layer21.attn_norm` | 0, 7 | 3 | +2.04 | +0.93 | -0.03 | -1.86u | +2.17u | 1.875 | 1 / 2 |
| `layer21.ffn_norm` | 39, 160 | 3 | +1.67 | +0.84 | -0.49 | +1.02u | -1.78u | 1.872 | 0 / 1 |
| `final_norm` | 6, 403 | 3 | -1.77 | -0.89 | +0.34 | +1.70u | -1.80u | 1.959 | 3 / 3 |


*Llama 3.2 1B, T = 92* (`cuda_rmsnorm_real_Llama-3.2-1B_paragraph_T92`):

| Norm | Row, col | ULP | shared | elem | cpu | sum err | inv_rms err | m | HF vs CPU: here / row max |
|---|---|---|---|---|---|---|---|---|---|
| `layer00.attn_norm` | 5, 147 | 3 | +1.50 | +1.21 | -0.28 | +0.25u | -1.52u | 1.978 | 3 / 3 |
| `layer00.ffn_norm` | 2, 61 | 3 | -1.81 | -1.03 | +0.16 | +0.77u | -1.83u | 1.971 | 3 / 3 |
| `layer01.attn_norm` | 1, 1630 | 3 | +1.39 | +1.21 | -0.40 | -0.53u | +1.43u | 1.953 | 3 / 3 |
| `layer01.ffn_norm` | 0, 1324 | 3 | -1.41 | -1.14 | +0.45 | +1.34u | -1.51u | 1.871 | 1 / 1 |
| `layer02.attn_norm` | 18, 539 | 3 | +1.41 | +1.12 | -0.47 | -1.47u | +1.44u | 1.956 | 3 / 3 |
| `layer02.ffn_norm` | 0, 1391 | 3 | +1.55 | +0.96 | -0.49 | -2.27u | +1.57u | 1.975 | 1 / 1 |
| `layer03.attn_norm` | 11, 1190 | 3 | -1.34 | -1.18 | +0.48 | -0.89u | +1.39u | 1.927 | 3 / 3 |
| `layer03.ffn_norm` | 63, 1114 | 3 | +1.43 | +1.31 | -0.26 | +1.15u | -1.45u | 1.972 | 3 / 3 |
| `layer04.attn_norm` | 6, 106 | 3 | +2.09 | +0.66 | -0.24 | -1.21u | +2.13u | 1.959 | 1 / 2 |
| `layer04.ffn_norm` | 6, 167 | 3 | -1.73 | -0.79 | +0.48 | -1.72u | +1.76u | 1.961 | 3 / 3 |
| `layer05.attn_norm` | 2, 584 | 3 | +1.49 | +1.14 | -0.36 | -0.46u | +1.50u | 1.996 | 1 / 1 |
| `layer05.ffn_norm` | 1, 89 | 3 | +1.84 | +0.84 | -0.31 | -1.34u | +2.01u | 1.831 | 3 / 3 |
| `layer06.attn_norm` | 3, 298 | 3 | -1.31 | -1.21 | +0.48 | +0.05u | +1.33u | 1.962 | 3 / 3 |
| `layer06.ffn_norm` | 30, 240 | 3 | +1.54 | +1.01 | -0.44 | -0.06u | +1.57u | 1.962 | 3 / 3 |
| `layer07.attn_norm` | 3, 1712 | 3 | -1.33 | -1.29 | +0.38 | -0.59u | +1.34u | 1.989 | 3 / 3 |
| `layer07.ffn_norm` | 1, 264 | 3 | -1.36 | -1.17 | +0.46 | -0.77u | +1.37u | 1.994 | 1 / 2 |
| `layer08.attn_norm` | 2, 139 | 3 | -1.79 | -0.95 | +0.26 | +1.16u | -1.84u | 1.946 | 3 / 3 |
| `layer08.ffn_norm` | 16, 246 | 3 | -1.67 | -0.86 | +0.46 | +0.82u | -1.68u | 1.996 | 0 / 2 |
| `layer09.attn_norm` | 3, 801 | 3 | +1.50 | +1.11 | -0.40 | +0.13u | -1.51u | 1.984 | 1 / 2 |
| `layer09.ffn_norm` | 22, 1 | 3 | +1.73 | +0.94 | -0.33 | +1.60u | -1.84u | 1.886 | 3 / 3 |
| `layer10.attn_norm` | 44, 5 | 3 | -1.69 | -0.96 | +0.35 | -1.20u | +1.78u | 1.900 | 1 / 2 |
| `layer10.ffn_norm` | 11, 4 | 3 | +1.86 | +0.68 | -0.46 | +1.02u | -1.87u | 1.994 | 3 / 3 |
| `layer11.attn_norm` | 6, 750 | 3 | -1.49 | -1.15 | +0.36 | -0.34u | +1.53u | 1.953 | 3 / 3 |
| `layer11.ffn_norm` | 8, 115 | 3 | -1.65 | -0.97 | +0.38 | -0.32u | +1.66u | 1.991 | 3 / 3 |
| `layer12.attn_norm` | 0, 136 | 3 | +1.70 | +0.89 | -0.41 | -1.04u | +1.77u | 1.917 | 0 / 2 |
| `layer12.ffn_norm` | 28, 289 | 3 | -1.25 | -1.37 | +0.38 | +0.07u | +1.28u | 1.954 | 3 / 3 |
| `layer13.attn_norm` | 0, 53 | 3 | -1.55 | -1.06 | +0.40 | -0.68u | +1.58u | 1.963 | 3 / 3 |
| `layer13.ffn_norm` | 0, 132 | 3 | -1.81 | -1.06 | +0.13 | -1.59u | +1.86u | 1.949 | 1 / 2 |
| `layer14.attn_norm` | 56, 127 | 3 | -1.59 | -0.93 | +0.48 | -0.38u | +1.63u | 1.955 | 1 / 2 |
| `layer14.ffn_norm` | 32, 290 | 3 | -1.58 | -1.07 | +0.35 | +1.24u | -1.63u | 1.936 | 3 / 3 |
| `layer15.attn_norm` | 27, 1 | 3 | -1.47 | -1.11 | +0.42 | -0.43u | +1.56u | 1.885 | 1 / 1 |
| `layer15.ffn_norm` | 13, 24 | 3 | +1.80 | +0.74 | -0.47 | -1.16u | +1.87u | 1.923 | 1 / 1 |
| `final_norm` | 0, 791 | 3 | +1.65 | +1.09 | -0.25 | +1.03u | -1.68u | 1.968 | 0 / 1 |

- **Every worst element at 3 ULP** has a shared part of 1.19 to 2.09 ULP and an elem part of 0.66 to 1.37 ULP, at m ≥ 1.71: the profile D23's analysis predicts.
- **The two outliers are both in row 0, the BOS position.**
  - `layer06.attn_norm` (5 ULP): the sum of squares is 5.01u off, inv_rms 3.61u.
  - `layer05.ffn_norm` (4 ULP): HF is also 4 ULP from the CPU op at the same element.
  - 13 of the 78 worst elements are in row 0.
- **HF at the same elements:** 0 ULP at 11 of them, 1 at 26, 3 at 40 and 4 at 1. So HF lands within 1 ULP of the 5-ULP element (and 2 at worst on its row), while it is the one at 4 ULP on `layer05.ffn_norm`'s row 0.

## 16. CUDA: Kaggle T4 session at `1b711f1` (13 matmul)

One run of `run.sh fast` with `LLM_CUDA=1` at **`1b711f1`** on 2026-12-21, 17:11:40 UTC (`run_20261221T171140Z_fast.log`; it created the venv). Everything is in `kaggle_runs/2026-12-21_1b711f1/` (git-ignored). *Machine:* as in section 13. This is the first nvcc build of the matmul kernel (D24).

| Result | Value |
|---|---|
| Build | fresh configure; 38/38 targets, no warnings |
| CTest | `unit_tests`, `cuda_tests` passed; the launch check passed on both T4s |
| `run_cuda_tests` under memcheck | 16 tests, 0 failed; 0 errors; 0 bytes leaked |
| pytest, `-m "not slow or cuda"` | **201 passed**, 0 failed, 71 deselected, in 581.44 s |
| `wrapt` messages | 1, while the venv was created |

The two real-activation matmul tests account for 481.5 s of that: 255.59 s for TinyLlama and 225.91 s for Llama. Most of that time goes to the numpy fp32 model on the host (D24, "Cost on GPU runs"). That is test time, not kernel time.

**Matmul equals its fp32 model bit for bit:** `bits_off_model` is 0 in all 12 random cases and in every real matmul: 113 for Llama and 155 for TinyLlama, each on 256 sampled columns and every row. Every case is within rule 2, the bound γ_n·Σ|x·w| + ulp(y_cpu). The C++ test `cuda_matmul_matches_model_bitwise_and_cpu_within_bound` passed under memcheck.

**Columns.**
- **n** is the bound's number of roundings, ⌈in/32⌉ + 5.
- **k_eff** = max |y_gpu − y_exact| / (u·Σ|x·w|), the effective number of roundings, taken per element.
- **err/ref** is the max abs error divided by max |ref|.

*Random cases* (`cuda_matmul_random_vs_cpu.txt`):

| Case [T,in]x[out] | n | max err / allowed | k_eff | √n | err/ref vs CPU |
|---|---|---|---|---|---|
| [7,2048]x[2048] | 69 | 0.006 | 0.44 | 8.31 | 1.595e-07 |
| [7,2048]x[512] | 69 | 0.006 | 0.38 | 8.31 | 1.466e-07 |
| [5,2048]x[8192] | 69 | 0.006 | 0.44 | 8.31 | 1.637e-07 |
| [5,8192]x[2048] | 261 | 0.001 | 0.34 | 16.16 | 2.973e-07 |
| [1,2048]x[2048] | 69 | 0.006 | 0.39 | 8.31 | 2.030e-07 |
| [3,5]x[7] | 6 | 0.223 | 0.88 | 2.45 | 2.608e-08 |
| [1,1]x[1] | 6 | 0.000 | 0.69 | 2.45 | 0 |
| [2,31]x[9] | 6 | 0.133 | 0.77 | 2.45 | 9.271e-08 |
| [2,33]x[257] | 7 | 0.156 | 1.04 | 2.65 | 7.699e-08 |
| [92,100]x[7] | 9 | 0.066 | 0.76 | 3.00 | 7.612e-08 |
| [1,2048]x[1] | 69 | 0.000 | 0.01 | 8.31 | 0 |
| cancelling [4,2048]x[300] | 69 | 0.003 | 0.21 | 8.31 | 8.726e+07 |

- **The cancelling case's err/ref of 8.7e+07 is expected.** Its outputs cancel to nearly 0, so max |ref| is tiny. That is why err/ref is reported but not gated for matmul (D24). Rule 2 scales with Σ|x·w|, and there the error is 0.003 of the bound.
- **[1,1]x[1] has k_eff 0.69 with an error of 0.** One FMA into 0 is one rounding, and the CPU op rounds the same product in double. err/ref vs the CPU op is 0. The 0.69u is the gap to the exact value, which neither of them can represent.

*Real activations, per projection* (`cuda_matmul_real_*_paragraph_T*.txt`). Each matmul gets HF's captured input. "k_eff median / max" is over the layers; err/ref columns are the worst layer.

Llama 3.2 1B (92 tokens, 16 layers):

| Projection | Layers | bits off model | n | √n | Worst err / allowed | k_eff median | k_eff max (layer) | err/ref vs CPU | err/ref vs HF |
|---|---|---|---|---|---|---|---|---|---|
| q | 16 | 0 | 69 | 8.31 | 0.048 | 2.17 | 2.93 (01) | 1.648e-07 | 4.520e-07 |
| k | 16 | 0 | 69 | 8.31 | 0.046 | 1.92 | 2.59 (07) | 1.933e-07 | 4.148e-07 |
| v | 16 | 0 | 69 | 8.31 | 0.042 | 0.96 | 2.45 (10) | 2.050e-07 | 4.783e-07 |
| o_proj | 16 | 0 | 69 | 8.31 | 0.024 | 1.21 | 1.65 (11) | 2.621e-07 | 7.289e-07 |
| gate | 16 | 0 | 69 | 8.31 | 0.062 | 3.34 | 4.26 (14) | 1.770e-07 | 7.333e-07 |
| up | 16 | 0 | 69 | 8.31 | 0.064 | 3.38 | 4.66 (08) | 2.260e-07 | 4.083e-07 |
| down | 16 | 0 | 261 | 16.16 | 0.098 | 1.22 | **25.78 (01)** | 6.317e-07 | 1.269e-06 |
| logits | 1 | 0 | 69 | 8.31 | 0.015 | 0.97 | 0.97 | 1.363e-07 | 3.408e-07 |

TinyLlama 1.1B (101 tokens, 22 layers):

| Projection | Layers | bits off model | n | √n | Worst err / allowed | k_eff median | k_eff max (layer) | err/ref vs CPU | err/ref vs HF |
|---|---|---|---|---|---|---|---|---|---|
| q | 22 | 0 | 69 | 8.31 | 0.098 | 3.77 | 6.80 (00) | 3.696e-07 | 1.008e-06 |
| k | 22 | 0 | 69 | 8.31 | 0.123 | 1.91 | 8.38 (00) | 5.522e-07 | 1.104e-06 |
| v | 22 | 0 | 69 | 8.31 | 0.040 | 1.10 | 2.48 (00) | 1.640e-07 | 4.829e-07 |
| o_proj | 22 | 0 | 69 | 8.31 | 0.044 | 1.21 | 3.43 (21) | 2.425e-07 | 6.048e-07 |
| gate | 22 | 0 | 69 | 8.31 | 0.068 | 3.85 | 4.68 (20) | 1.932e-07 | 4.894e-07 |
| up | 22 | 0 | 69 | 8.31 | 0.074 | 3.63 | 5.36 (05) | 1.865e-07 | 6.342e-07 |
| down | 22 | 0 | 181 | 13.45 | 0.028 | 1.54 | 4.95 (07) | 2.991e-07 | 6.618e-07 |
| logits | 1 | 0 | 69 | 8.31 | 0.023 | 1.58 | 1.58 | 2.245e-07 | 4.116e-07 |

- **Every real matmul is at most 0.123 of its bound** (TinyLlama `layer00.k`). The bound is a worst case, so this margin is expected, and it is not a gate (D23's lesson).
- **Random data sits far below √n** (k_eff ≤ 1.04). Real data sits higher: per-projection medians of 0.96 to 3.85.
- **One matmul exceeds √n:** Llama `layer01.down` at k_eff 25.78, against √n = 16.16 and n = 261. That is still 0.098 of its bound. The other Llama down_proj layers have a median of 1.22 (next highest 10.98 at layer 15, 9.97 at layer 00).
  - A likely cause is the BOS-row effect of section 15: a few huge inputs dominate the sum, so the roundings don't average out. Layer-1 down_proj is where Llama's massive activations are known to arise.
  - That cause is **not confirmed**: this report does not give the worst element's row or its largest terms.
- **err/ref vs the CPU op** is at most 6.3e-07 (Llama `layer01.down` again). **err/ref vs HF** is at most 1.27e-06, for the same matmul.
- **The other reports** are byte-identical to `498fedf`'s (section 15): RMSNorm, SiLU-multiply, the embedding, the CPU-vs-HF checks. The exceptions are `environment.txt` (time, commit, free RAM and disk) and `gpu_weights_*` (the upload's load-time rate, e.g. Llama 1.139 s vs 1.086 s).

## 17. CUDA: Kaggle T4 session at `5a37dfb` (14 RoPE, KV cache, exp)

One run of `run.sh fast` with `LLM_CUDA=1` at **`5a37dfb`** on 2026-12-21, 17:54:39 UTC (`run_20261221T175439Z_fast.log`; it created the venv). Everything is in `kaggle_runs/2026-12-21_5a37dfb/` (git-ignored). *Machine:* as in section 13. This is the first nvcc build of the RoPE kernel, the GPU KV cache and `exp_rn` (D25).

| Result | Value |
|---|---|
| Build | fresh configure; 39/39 targets, no warnings |
| CTest | `unit_tests`, `cuda_tests` passed; the launch check passed on both T4s |
| `run_cuda_tests` under memcheck | 21 tests, 0 failed; 0 errors; 0 bytes leaked |
| pytest, `-m "not slow or cuda"` | **223 passed**, 0 failed, 71 deselected, in 577.68 s |
| `wrapt` messages | 1, while the venv was created |

**exp_rn (D25 14c).**
- *Rule 1, bitwise against the fp32 model* (`cuda_exp_vs_model.txt`): `bits_off_model` is 0 on all 20 special values, 4,000,000 random floats in [−104, 0], 1,000,000 inputs with subnormal results, 1,000,000 in (0, 88.8] and 1,000,000 random bit patterns.
- *Rule 2, exhaustive, against double exp* (`cuda_exp_exhaustive.txt`), bound E = 1.4873 ULP, derived before measuring:

| Range | Floats | Max ULP | Bound | Worst x | Not correctly rounded |
|---|---|---|---|---|---|
| [−104, 0] | 1,120,927,745 | **0.9371** | 1.4873 | −5.8911237716674805 | 5,067,623 (0.4521%) |
| [0, 88.72283] | 1,118,925,336 | **0.9386** | 1.4873 | 26.688920974731445 | 5,171,866 (0.4622%) |

- The measured worst case is 63% of the derived bound.
- 99.55% of results are correctly rounded; the rest are off by less than 1 ULP.
- The sweep test took 1.24 s for both ranges.

**RoPE (D25 14a):** bit-identical to the CPU op on every element.
- Random cases (`cuda_rope_random_vs_cpu.txt`): `bits_off_cpu` 0 in all 10 cases, 316,460 elements in total.
- Real activations (`cuda_rope_real_*`): every layer's q and k, 32 for Llama and 44 for TinyLlama.
  - With our cos/sin, `bits_off_cpu` is 0.
  - With HF's cos/sin, `bits_off_hf` is 0 against HF's `q_rope`/`k_rope`.
  - err/ref against HF with our cos/sin: at most 1.137e-07 (Llama) and 1.679e-07 (TinyLlama).

**KV cache in GPU memory (D25 14b):** all 7 Python tests and the C++ test passed. Every read is bit-identical to the CPU cache, including HF's post-RoPE K and V for both models (prefill T − 3, then 3 single steps), which read back bit-identical to HF's own cache. Every bad call gave the CPU cache's code and message.

**Matmul, where k_eff peaks** (new columns: `k_eff_at(t,o)` and `top3%`, the share of that element's Σ|x·w| held by its 3 largest terms). All other matmul columns are identical to section 16. Llama's down_proj:

| Layer | k_eff | Peak at (row, col) | top3% |
|---|---|---|---|
| `layer00.down` | 9.97 | 0, 2037 | 94.1 |
| **`layer01.down`** | **25.78** | **0, 904** | **91.2** |
| `layer15.down` | 10.98 | 0, 417 | 72.1 |
| `layer14.down` | 4.40 | 0, 2029 | 46.6 |
| the other 12 layers | 0.68–1.88 | various rows | 3.8–16.7 |

- **The massive-activation explanation is confirmed.**
  - `layer01.down` peaks in row 0, the BOS position, where 3 of the 8192 terms hold 91.2% of Σ|x·w|.
  - The three other down_proj layers with k_eff above 4 also peak in row 0 with a top3% of 47–94%.
  - Where no few terms dominate (top3% ≤ 17%), k_eff stays at 1.9 or below.
  - On random data top3% is 0.4–1.7% at in ≥ 2048.
  - When a few terms carry the sum, their rounding errors don't average out, so k_eff moves towards the worst case. This is the same mechanism as RMSNorm's BOS row (section 15).
- TinyLlama's highest k_eff values (`layer00.k` 8.38 and `layer00.q` 6.80) peak in rows 1 and 3 with a top3% of 64–68%.

**Other reports:** byte-identical to section 16's, except `environment.txt` and `gpu_weights_*` (load-time upload rate: Llama 1.073 s).

## 18. CUDA: Kaggle T4 session at `c680dda` (15 naive attention)

One run of `run.sh fast` with `LLM_CUDA=1` at **`c680dda`** on 2026-12-21, 18:44:41 UTC (`run_20261221T184441Z_fast.log`; it created the venv). Everything is in `kaggle_runs/2026-12-21_c680dda/` (git-ignored). *Machine:* as in section 13. This is the first nvcc build of the attention kernel (D25 15).

| Result | Value |
|---|---|
| Build | fresh configure; 39/39 targets, no warnings |
| CTest | `unit_tests`, `cuda_tests` passed; the launch check passed on both T4s |
| `run_cuda_tests` under memcheck | 23 tests, 0 failed; 0 errors; 0 bytes leaked |
| pytest, `-m "not slow or cuda"` | **233 passed**, 0 failed, 71 deselected, in 621.10 s |
| `wrapt` messages | 1, while the venv was created |

**Attention equals its fp32 model bit for bit:** `bits_off_model` is 0 on every element of all 12 random cases and of every real layer (16 Llama, 22 TinyLlama; every row and every head). Every element is within D25's derived bound of the CPU op, which was written before the kernel existed (`9bc1608`). The C++ tests `cuda_attention_matches_host_model_bitwise` and `cuda_attention_rejects_bad_arguments` passed under memcheck. Causality, decode = prefill, in place, reading from the GPU KV cache, and bad arguments all passed.

**Test time:**
- `test_attention_real_activations` took 18.96 s for Llama and 21.91 s for TinyLlama. That is the fp32 model and the bound on Kaggle's CPU, on every element.
- The random test took 10.68 s.

*Random cases* (`cuda_attention_random_vs_cpu.txt`):

| Case | bits off model | max err / allowed | err/ref vs CPU |
|---|---|---|---|
| prefill T7 32/8/64 | 0 | 0.0435 | 7.510e-08 |
| decode pos50 32/8/64 | 0 | 0.0349 | 2.387e-07 |
| chunk pos20 T5 32/8/64 | 0 | 0.0497 | 1.931e-07 |
| MHA 8/8/32 | 0 | 0.0519 | 1.118e-07 |
| MQA 8/1/32 | 0 | 0.0780 | 1.330e-07 |
| tinyllama 32/4/64 | 0 | 0.0507 | 2.370e-07 |
| long pos2000 T48 32/8/64 | 0 | 0.0034 | 1.569e-06 |
| peaky scores x4 32/8/64 | 0 | 0.0489 | 1.452e-06 |
| hd40 GQA 4/2 T3 pos2 | 0 | 0.0417 | 1.207e-07 |
| single key 1/1/64 | 0 | 0.0000 | 0.000e+00 |
| decode pos2047 32/8/64 | 0 | 0.0018 | 1.153e-06 |
| prefill T64 32/8/64 | 0 | 0.0513 | 1.600e-07 |

*Real activations, every layer* (`cuda_attention_real_*`). HF's post-RoPE K and V are written into the GPU KV cache, and HF's `q_rope` runs through attention read from the cache. err/ref vs HF is against HF's attention output (the o_proj input).

Llama 3.2 1B (T = 92):

| Layer | bits off model | max err / allowed | err/ref vs CPU | err/ref vs HF |
|---|---|---|---|---|
| `layer00.attn` | 0 | 0.0862 | 2.493e-07 | 6.232e-07 |
| `layer01.attn` | 0 | 0.0822 | 2.910e-07 | 9.457e-07 |
| `layer02.attn` | 0 | 0.0779 | 2.250e-07 | 7.873e-07 |
| `layer03.attn` | 0 | 0.0987 | 3.063e-07 | 9.627e-07 |
| `layer04.attn` | 0 | 0.1000 | 3.946e-07 | 1.139e-06 |
| `layer05.attn` | 0 | 0.1165 | 2.297e-07 | 4.947e-07 |
| `layer06.attn` | 0 | 0.0819 | 6.305e-07 | 7.657e-07 |
| `layer07.attn` | 0 | 0.0920 | 3.282e-07 | 6.564e-07 |
| `layer08.attn` | 0 | 0.1056 | 3.213e-07 | 7.115e-07 |
| `layer09.attn` | 0 | 0.0739 | 2.373e-07 | 6.329e-07 |
| `layer10.attn` | 0 | 0.1512 | 2.987e-07 | 5.792e-07 |
| `layer11.attn` | 0 | 0.0852 | 2.524e-07 | 6.361e-07 |
| `layer12.attn` | 0 | 0.0916 | 2.132e-07 | 7.216e-07 |
| `layer13.attn` | 0 | 0.0872 | 5.049e-07 | 1.104e-06 |
| `layer14.attn` | 0 | 0.0856 | 2.997e-07 | 5.643e-07 |
| `layer15.attn` | 0 | 0.0960 | 1.574e-07 | 5.245e-07 |

TinyLlama 1.1B (T = 101):

| Layer | bits off model | max err / allowed | err/ref vs CPU | err/ref vs HF |
|---|---|---|---|---|
| `layer00.attn` | 0 | 0.1423 | 1.885e-07 | 7.068e-07 |
| `layer01.attn` | 0 | 0.0731 | 2.769e-07 | 7.691e-07 |
| `layer02.attn` | 0 | 0.0647 | 1.940e-07 | 5.336e-07 |
| `layer03.attn` | 0 | 0.1087 | 1.583e-07 | 3.957e-07 |
| `layer04.attn` | 0 | 0.1053 | 1.482e-07 | 3.704e-07 |
| `layer05.attn` | 0 | 0.0966 | 1.524e-07 | 2.540e-07 |
| `layer06.attn` | 0 | 0.0842 | 3.048e-07 | 5.081e-07 |
| `layer07.attn` | 0 | 0.1135 | 4.053e-07 | 4.729e-07 |
| `layer08.attn` | 0 | 0.1020 | 2.695e-07 | 8.854e-07 |
| `layer09.attn` | 0 | 0.1096 | 2.455e-07 | 5.524e-07 |
| `layer10.attn` | 0 | 0.0922 | 2.568e-07 | 4.435e-07 |
| `layer11.attn` | 0 | 0.0957 | 2.096e-07 | 6.289e-07 |
| `layer12.attn` | 0 | 0.1007 | 2.569e-07 | 5.994e-07 |
| `layer13.attn` | 0 | 0.0945 | 2.697e-07 | 6.294e-07 |
| `layer14.attn` | 0 | 0.0980 | 2.216e-07 | 3.989e-07 |
| `layer15.attn` | 0 | 0.1155 | 2.087e-07 | 4.435e-07 |
| `layer16.attn` | 0 | 0.1167 | 3.355e-07 | 4.474e-07 |
| `layer17.attn` | 0 | 0.1209 | 2.056e-07 | 5.755e-07 |
| `layer18.attn` | 0 | 0.1317 | 2.589e-07 | 4.237e-07 |
| `layer19.attn` | 0 | 0.1062 | 3.338e-07 | 4.615e-07 |
| `layer20.attn` | 0 | 0.1278 | 1.983e-07 | 4.958e-07 |
| `layer21.attn` | 0 | 0.0908 | 2.037e-07 | 3.346e-07 |

- **Margin to the bound.** Every real layer is between 0.065 and 0.151 of its bound: median 0.089 for Llama and 0.104 for TinyLlama. The worst are Llama `layer10` at 0.1512 and TinyLlama `layer00` at 0.1423. The random cases are at most 0.078, and the long contexts are far lower (0.0034 at position 2000, 0.0018 at 2047): the weighted-V term γ_n grows with the key count, but the actual error does not.
- **Against the CPU op:** worst err/ref 6.305e-07 (Llama `layer06`) and 4.053e-07 (TinyLlama `layer07`).
- **Against HF:** worst err/ref 1.139e-06 (Llama `layer04`) and 8.854e-07 (TinyLlama `layer08`). The CPU op against HF on the same inputs was 1.1e-6 and 8.5e-7 (D14), so the GPU sits about as far from HF as the CPU op does.
- **Bit for bit, the random rows equal the model's dev-PC predictions.** The ratios and err/ref values in the random table are exactly those the fp32 model gave against the CPU op on the dev PC before this run. That follows from rule 1: when the GPU equals the model bit for bit, any comparison gives the model's numbers.
- **Other reports:** byte-identical to section 17's, except `environment.txt` and `gpu_weights_*` (load-time upload rate: Llama 1.125 s).

## 19. CUDA: Kaggle T4 session at `97e0fe6` (16: the GPU forward pass and GPU generation)

One run of `run.sh fast` with `LLM_CUDA=1` at **`97e0fe6`** on 2026-12-22, 17:12:04 UTC (`run_20261222T171204Z_fast.log`; it created the venv). Everything is in `kaggle_runs/2026-12-22_97e0fe6/` (git-ignored). *Machine:* as in section 13. This is the first nvcc build of batch 16 (D26): SiLU on `exp_rn`, the residual add, `GpuModel`, and generation on the GPU.

| Result | Value |
|---|---|
| Build | fresh configure; 42/42 targets, no warnings |
| CTest | `unit_tests`, `cuda_tests` passed |
| `run_cuda_tests` under memcheck | 24 tests, 0 failed; 0 errors; 0 bytes leaked |
| pytest, `-m "not slow or cuda"` | **262 passed**, 3 skipped, 0 failed, 71 deselected, in 781.42 s |
| The 3 skips | `test_gpu_generate.py`: TinyLlama paragraph and unicode (not generation cases) and the TinyLlama CLI test (no byte-level tokenizer.bin, D16). Removed after this run: the tests are now parametrized only over real cases, and the CLI test fails on a GPU run if its inputs are missing. |
| Venv step | 24 min 23 s (17:12:05 to 17:36:28), against about 1 min in sections 15–18. Same commands, same pins and the same printed output as section 18; the log has no per-command times, so the slow command cannot be identified from it. run.sh now logs each install command's wall time. |
| `wrapt` messages | 1, while the venv was created |

**The four-part rule of D26 held on every part:**
1. **Wiring, bitwise:** every checkpoint of the paragraph forward pass equals the standalone GPU op on the traced inputs: 294 of 294 (Llama, T = 92) and 402 of 402 (TinyLlama, T = 101), 0 bits off. So the forward pass equals its fp32 model. The tiny synthetic checkpoints also passed wiring, HF end to end, and decode from position 0 (`gpu_forward_tiny_*`).
2. **D13 tolerances against HF:** 0 failing checkpoints anywhere. End to end (≤ 1e-4):

| Model | Prompt (T) | Worst err/ref (checkpoint) | Logits err/ref | Logits max abs error | CPU logits err/ref (section 3) |
|---|---|---|---|---|---|
| Llama 3.2 1B | short (6) | 2.448e-06 (`layer07.gate`) | 4.831e-07 | 1.073e-05 | 4.509e-07 |
| Llama 3.2 1B | paragraph (92) | 3.738e-06 (`layer06.attn_out`) | 7.838e-07 | 2.193e-05 | 1.022e-06 |
| Llama 3.2 1B | unicode (32) | 2.681e-06 (`layer10.attn_out`) | 7.529e-07 | 2.003e-05 | 7.170e-07 |
| TinyLlama 1.1B | short (6) | 3.089e-06 (`final_norm`) | 8.992e-07 | 1.812e-05 | 6.389e-07 |
| TinyLlama 1.1B | paragraph (101) | 6.730e-06 (`final_norm`) | 1.001e-06 | 2.551e-05 | 9.728e-07 |
| TinyLlama 1.1B | unicode (41) | 3.342e-06 (`final_norm`) | 1.112e-06 | 3.242e-05 | 8.505e-07 |

   Isolated layers on paragraph (≤ 1e-5): worst 2.511e-06 (Llama `layer04.attn_out`) and 1.417e-06 (TinyLlama `layer09.o_proj`); head logits 3.408e-07 and 4.116e-07.
3. **Top-1, strict:** equal to HF at every position of all six runs (6/6, 92/92, 32/32, 6/6, 101/101, 41/41). The smallest HF top-2 gap was 3.756e-03 (TinyLlama unicode, position 21).
4. **Greedy generation:** all four D17 cases MATCH HF `generate` for 32 tokens (Llama short, paragraph, unicode; TinyLlama short). The smallest top-2 gap along a generated sequence was 0.0090 (Llama paragraph), the same as HF's to 4 decimals. `llm_generate --gpu` passed its test (Llama short) and, in the log's demo step, printed "The capital of France is Paris. It is the most populous city in France and the country’s capital and largest city. Paris is the most populous urban area in the European Union and the", the same 32 ids as HF (exit 0).

**Decode = prefill:** on paragraph, the prefill's last row and 4 single-token decode steps were bit-identical to the full run's rows on both models (`gpu_forward_decode_*`). `gpu_forward_check` passed under memcheck on both tiny checkpoints with 0 errors.

**16a SiLU on exp_rn:** `bits_off_model` 0 on every element of the 7 random cases (including `uniform [-110, 110]` and every pair of special values) and of every real layer. In the domain, the worst error was 0.573 of the derived bound A = 6.9745 u on real layers and 0.561 on random cases; max 3 ULP against the CPU op. Against HF's `mlp_act`: worst err/ref 1.064e-07 (Llama) and 9.468e-08 (TinyLlama). Largest |gate| seen: 26.967 and 20.419. **16b add:** bit-identical to the float32 add on every case.

**GPU against CPU (dev-PC replay, reported, not gated).** `tools/gpu_cpu_drift.py` ran the CPU model on the dev PC on the ids saved by the T4 run and compared the all-positions logits (`gpu_cpu_drift.txt`, kept in the run folder):

| Model | Prompt (T) | Max abs diff | Max \|logit\| (CPU) | err/ref | Logits bit-identical | Top-1 equal |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | short (6) | 1.335e-05 | 2.221e+01 | 6.012e-07 | 8.63% | 6/6 |
| Llama 3.2 1B | paragraph (92) | 1.335e-05 | 2.798e+01 | 4.771e-07 | 5.56% | 92/92 |
| Llama 3.2 1B | unicode (32) | 1.562e-05 | 2.660e+01 | 5.871e-07 | 5.93% | 32/32 |
| TinyLlama 1.1B | short (6) | 1.240e-05 | 2.015e+01 | 6.152e-07 | 11.72% | 6/6 |
| TinyLlama 1.1B | paragraph (101) | 1.240e-05 | 2.549e+01 | 4.864e-07 | 12.88% | 101/101 |
| TinyLlama 1.1B | unicode (41) | 1.240e-05 | 2.915e+01 | 4.253e-07 | 7.11% | 41/41 |

The GPU (fp32 sums) and the CPU (double sums, D11) differ by at most 6.2e-07 of the largest logit, below each one's distance from HF (up to 1.1e-06), and agree on the top token at every position.

**Other:** the weight upload at load time took 1.081 s for Llama (4.57 GB/s) and 0.943 s for TinyLlama, from pageable memory; this is not a bandwidth benchmark. No forward-pass or generation speed was measured.

## 20. CUDA: Kaggle T4 sessions at `22e71f0` (17a: the first GPU benchmark)

Two runs at **`22e71f0`** on 2026-12-22, in one Kaggle session: `run.sh fast` (18:28:19 UTC, `run_20261222T182819Z_fast.log`), then `run.sh bench` (18:47:51 UTC, `run_20261222T184751Z_bench.log`). Everything is in `kaggle_runs/2026-12-22_22e71f0_fast/` and `kaggle_runs/2026-12-22_22e71f0_bench/` (git-ignored). The benchmark's `summary.json` and `summary.md`, written by `bench/run_bench.py` from the `llm_bench` records, are committed in `bench/results/2026-12-22_22e71f0/`. *Machine:* as in section 13 (2× Tesla T4, driver 580.178.04, nvcc 13.0.88, power limit 70 W, max clocks 1590 MHz SM and 5001 MHz memory; only GPU 0 was used). The model is Llama 3.2 1B, fp32 (D2, D27).

**The test run (17a's first nvcc build).**

| Result | Value |
|---|---|
| Build | fresh configure; 46/46 targets, no warnings; OpenMP 4.5 found |
| CTest | `unit_tests`, `cuda_tests` passed |
| `run_cuda_tests` under memcheck | 24 tests, 0 failed; 0 errors; 0 bytes leaked (also 0 errors before the benchmark) |
| pytest, `-m "not slow or cuda"` | **274 passed**, 0 skipped, 0 failed, 71 deselected, in 774.65 s. It includes the event-recorder check (logits bit-identical with and without a recorder), `test_bench.py`'s cuda tests (`llm_bench` in every mode and `run_bench.py` end to end on a tiny checkpoint) and the three fixes after section 19: no skips remain. |
| `llm_generate --gpu` demo | exit 0 |
| Venv step (per-command times, new in this run) | create 6 s; pip 0 s; torch 28 s; `requirements.txt` 173 s. The 24-minute step of section 19 did not recur. |

**Measurement conditions (read these before the numbers).** `nvidia-smi` sampled GPU 0 every 200 ms during each `llm_bench` call (`bench_raw/smi_*.csv`).
- **The GPU ran at its power cap.** Throttle reason `0x4` (software power cap) was set in 1507 of 1536 busy decode samples, 1455 of 1456 prefill and 871 of 876 breakdown. Median power was 68 W against the 70 W limit in every call.
- **The SM clock settled below its maximum.** In the first tenth of the decode call its median was 1365 MHz. After that, every tenth of every call had a median between 1132 and 1305 MHz, and the median of each long call was 1170–1185 MHz. Brief dips reached 780–825 MHz.
- **The memory clock did not move:** 5000 MHz in every busy sample. Temperature peaked at 79–81 °C.
- **The D27 clock flag fired on decode, prefill and breakdown.** The rule (min < 0.9 × median over a whole call) catches the brief power-cap dips, so it flags every long call on this GPU. D28 replaces it.
- **The bandwidth call had no busy samples.** It lasted 1 s and ran first, while the GPU was still cool; its clocks are unknown.
- **The order of measurements affected two comparisons.**
  - Decode at L = 128 ran first, partly in the higher-clock opening. Repeated at the end of the session (`decode_again`), it took **21.93 ms** (21.90–21.95) against **21.60 ms** (21.59–21.60): 1.5% slower.
  - The recorder's overhead at L = 128 looks like 2.9% against the decode table (22.219 against 21.595 ms). Against `decode_again`, measured at the same settled clocks as the breakdown, it is 1.3% (22.219 against 21.93 ms). At L = 2016 it is 0.7% (49.720 against 49.361 ms).

  D28 changes the method so that every row is measured at the same steady state.

**Bandwidth ceiling** (1 GiB buffer, 20 repetitions, spec peak 320.1 GB/s from the memory clock and bus width):

| Measure | GB/s median (min–max) | % of spec peak |
|---|---|---|
| Read-only `float4` kernel | 268.4 (267.7–269.0) | 83.9 |
| Device-to-device `cudaMemcpy` (read + write) | 240.0 (232.2–241.1) | 75.0 |

**Decode** (one sequence, greedy; per context, 5 warmup steps, then 5 repetitions of an untimed prefill plus 32 timed steps; median of the per-repetition medians, min–max of those medians). Compulsory bytes per step: 4.9433 GB of weights + 65,536 B per cached position (D27).

| Context L | GPU ms/token | Wall ms/token | Tokens/s (wall) | Achieved GB/s | % of spec peak | % of read ceiling | CV (GPU) |
|---|---|---|---|---|---|---|---|
| 128 | 21.60 (21.59–21.60) | 22.08 (22.06–22.13) | 45.28 | 229.3 | 71.7 | 85.4 | 0.0002 |
| 512 | 27.43 (27.29–27.52) | 27.92 (27.77–28.00) | 35.81 | 181.5 | 56.7 | 67.6 | 0.0033 |
| 1024 | 35.01 (34.96–35.18) | 35.49 (35.42–35.66) | 28.17 | 143.1 | 44.7 | 53.3 | 0.0022 |
| 2016 | 49.36 (49.33–49.43) | 49.85 (49.81–49.90) | 20.06 | 102.8 | 32.1 | 38.3 | 0.0007 |

Wall time exceeds GPU time by 0.48–0.49 ms at every context (from the unrounded medians): the host side of a step (launches, the 128,256-logit copy and the host argmax).

**Time to first token** (prefill of T tokens plus argmax; 1 warmup, 5 repetitions):

| Prompt T | TTFT ms (wall), median (min–max) | GPU ms | Prompt tokens/s |
|---|---|---|---|
| 16 | 232.3 (232.3–232.4) | 231.9 | 68.9 |
| 128 | 1820.8 (1820.5–1820.8) | 1820.4 | 70.3 |
| 512 | 7309.8 (7308.5–7311.7) | 7309.4 | 70.0 |
| 1024 | 14857.0 (14852.7–14863.8) | 14856.8 | 68.9 |
| 2048 | 32013.6 (32007.5–32020.4) | 32013.8 | 64.0 |

Prefill costs 14.2–14.5 ms per prompt token up to T = 1024 and 15.6 ms at T = 2048, where attention's share grows. The naive matmul (D24) reads every weight row once for each prompt row, so a prefill of T tokens costs about T decode steps.

**Per-op breakdown** (event recorder, 8 steps × 5 repetitions; ms per step, summed over the 16 layers; the gaps between events include GPU idle time):

| Op | L = 128: ms | % of step | L = 2016: ms | % of step |
|---|---|---|---|---|
| `attention` | 2.311 | 10.4 | 29.995 | 60.3 |
| `down` | 4.112 | 18.5 | 4.096 | 8.2 |
| `up` | 4.071 | 18.3 | 4.059 | 8.2 |
| `gate` | 4.070 | 18.3 | 4.058 | 8.2 |
| `lm_head` | 3.907 | 17.6 | 3.904 | 7.9 |
| `q`, `o_proj` (each) | 1.082 | 4.9 | 1.071–1.074 | 2.2 |
| `k`, `v` (each) | 0.325–0.326 | 1.5 | 0.316–0.317 | 0.6 |
| everything else (12 ops) | 0.947 | 4.3 | 0.868 | 1.7 |
| **Step (with recorder)** | **22.219** | | **49.720** | |
| Matmuls together | 18.974 | 85.4 | 18.895 | 38.0 |

The matmuls take the same time at both contexts; only attention grows with L. At L = 128 the matmuls stream the 4.94 GB of weights in 18.97 ms, 260.5 GB/s, 97% of the 268.4 GB/s read ceiling.

**Cross-checks** (one decode step at L = 128, bracketed by `cudaProfilerStart/Stop`):
- **nsys: ok** (`nsys_stats_decode_L128.txt`).
  - **Kernel time:** 20.94 ms in 243 kernels; copies 0.085 ms. Against the 21.60 ms decode step, that leaves about 0.6 ms of GPU idle time between launches.
  - **Matmul:** 113 launches (7 per layer + `lm_head`), 18.63 ms, 88.9% of kernel time.
  - **Attention:** 16 launches, 1.94 ms. The recorder gives 2.31 ms, because its gaps include the idle time before each launch.
- **ncu: blocked** by GPU counter permissions (`ERR_NVGPUCTRPERM`), as D27 anticipated. No DRAM byte counts.

**Device memory:** the model and its 2048-position KV cache took 5172.0 MiB (`cudaMemGetInfo` before and after construction).

## Not yet measured

- **Speed:** our GPU engine is measured (section 20: decode, TTFT, breakdown, bandwidth ceiling), under conditions D28 tightens. Not yet measured: the CPU engine's speed, and any number under D28's steady-state method.
- **Memory:** peak host RAM of the engine process. GPU memory of the model and cache is in section 20. The sizes in DESIGN.md (weights, KV cache) are computed from tensor shapes, not measured.
- **Baselines:** HF PyTorch and llama.cpp speed on the same hardware and prompts (17b, D28).
- **Hardware efficiency:** achieved bandwidth and an nsys profile are in section 20; ncu's DRAM byte counts are blocked on Kaggle. The roofline is Phase 5.
- **CUDA kernels:** the launch check (D21), the embedding lookup (D22, bit-identical to the CPU; section 13), and the first fp32 kernels, RMSNorm and SiLU-multiply (D23, section 14). RMSNorm equals its fp32 model bit for bit and is within its derived bound on every case (section 15). So does the naive matmul (D24, section 16). RoPE and the GPU KV cache are bit-identical to the CPU ops, and `exp_rn` equals its model with a worst error of 0.94 ULP over every float in [−104, 88.72] (D25, section 17). The naive attention kernel equals its fp32 model bit for bit and is within its derived bound on every element, at most 0.151 of it on real layers (D25, section 18). Every naive Phase 1 kernel now has a GPU version, and the GPU forward pass that chains them equals its fp32 model (bitwise wiring check), meets D13's tolerances against HF, and generates the same greedy tokens as HF on the D17 cases (D26, section 19). No GPU speed results. The T4's peak bandwidth (sections 11, 13) is computed from its specs, not measured. The weight upload's load-time rate (section 13) is not a bandwidth benchmark.
- **Long context:** the longest full forward pass tested is T = 101 tokens; the longest generation is a 92-token prompt plus 32 generated tokens. Attention alone was tested at position 2000 on random inputs. The full model has not been tested near the 2048-token cap.
- **Sampling:** the generator, the filter and the sampler are tested (sections 6–8). Not measured: sampling quality over many prompts, and any comparison with HF's own sampled output, which uses different random numbers. The full Python suite has not been rerun on Windows since `a6e3ae6`; it ran in full on Linux at `94ef485` (section 10).
- **C++ encoder:** not implemented; prompts are still encoded in Python.
- **fp16 weights:** planned before benchmarking (D2); their accuracy effect is not measured.
- **Model quality:** perplexity, and the effect of quantization and sparsity (Phase 5).
