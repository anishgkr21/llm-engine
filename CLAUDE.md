# CLAUDE.md: From-Scratch LLM Inference Engine (C++/CUDA)

## Goal
Build an inference server for Llama 3.2 1B (fallback: TinyLlama 1.1B) in C++ and CUDA. No PyTorch or other ML framework at inference time. PyTorch/Hugging Face is used ONLY in tests and benchmarks as the reference.

Research question this project answers: why didn't unstructured pruning speed up my GPT-2 models, and what actually makes LLM decoding fast? Hypothesis: decoding is memory-bandwidth bound, so weight quantization helps and unstructured sparsity does not.

## How we work (read every session)
- I am learning this. Before writing any CUDA kernel or major component, explain the design in plain English and wait for me to approve.
- After writing a component, explain how it works and what I should be able to answer about it in an interview.
- Small commits with clear messages. One feature per commit. Never commit broken builds.
- Never fake, estimate, or hardcode benchmark numbers. Every number in the README must come from a script in `bench/` that I can rerun.
- Correctness before speed. A kernel is not done until it passes its test against the reference.
- Keep a running `DESIGN.md` with every major decision and the tradeoff behind it.

## Tech
- C++17, CUDA 12 or newer, CMake
- Python 3 only for: weight conversion, reference tests, benchmarks, plots
- Target GPUs: Kaggle T4 for dev; one rented GPU (record exact model) for final benchmarks
- Weights: safetensors from Hugging Face, converted to a simple binary format by `tools/convert.py`

## Repo layout
```
src/
  model/        # config, weight loading, forward pass
  kernels/      # matmul, attention, rmsnorm, rope, softmax, quant
  runtime/      # kv cache, scheduler, sampler
  server/       # HTTP streaming API
tools/convert.py
tests/          # C++ unit tests + Python reference comparisons
bench/          # benchmark scripts + plotting
DESIGN.md
README.md
```

## Phases (do in order; do not skip ahead)

### Phase 1: Correct single-request engine
- Weight conversion + loader (loader exposes host pointers; GPU upload added with the first CUDA code)
- CPU reference implementation of the full forward pass in plain C++, matching Hugging Face logits, before any CUDA. It is the per-kernel reference for the CUDA kernels.
- Naive CUDA kernels: matmul, RMSNorm, RoPE, softmax, SiLU, embedding lookup, each tested against the CPU reference
- Full forward pass + greedy and top-p sampling
- Simple contiguous KV cache
- Test: logits match Hugging Face reference within tolerance (report max abs error) for several prompts
- Done when: generates coherent text and passes reference tests

### Phase 2: Benchmark harness (before any optimization)
- `bench/` scripts measuring tokens/sec, time-to-first-token, per-token latency, GPU memory
- Baselines: Hugging Face PyTorch and llama.cpp on the same GPU and prompts
- Nsight Systems / Nsight Compute profiling; record achieved memory bandwidth vs GPU peak
- Done when: one command reproduces a results table + plots

### Phase 3: Fast kernels
- Tiled shared-memory matmul, then compare against cuBLAS as a ceiling
- Fused, tiled attention (FlashAttention-style) for prefill; optimized decode attention
- Kernel fusion where it reduces memory traffic (e.g., RMSNorm + matmul input)
- Re-benchmark after each kernel; log results in DESIGN.md

### Phase 4: Serving
- Paged KV cache (fixed-size blocks, block table per sequence)
- Continuous batching scheduler (admit/evict requests every step)
- HTTP server with token streaming
- Benchmark: throughput vs batch size, p50/p99 latency under concurrent load

### Phase 5: Quantization (answers the research question)
- INT8 and INT4 weight-only quantization with custom dequant-in-kernel matmul
- Unstructured sparsity experiment for comparison
- Roofline analysis: show decoding is memory-bound and quantify why INT4 helps and sparsity doesn't
- Report quality impact (perplexity on a small eval set) next to speed

## Final deliverables
- README with: architecture diagram, results table, throughput/latency plots, roofline plot, exact GPU, how to reproduce
- DESIGN.md with decisions and tradeoffs
- Test suite passing in CI-like script
