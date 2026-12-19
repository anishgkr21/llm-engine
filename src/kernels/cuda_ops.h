// CUDA ops for the forward pass (DESIGN.md D22). The GPU counterparts of cpu_ops.h,
// with the same arguments, checked against those CPU ops. Built only with LLM_CUDA.
//
// Conventions:
//   - Every array argument is a DEVICE pointer, fp32 row-major as in cpu_ops.h.
//   - Ops are launched on the default stream and return without waiting. Errors in
//     the launch itself throw (CUDA_CHECK); errors while the kernel runs show up at
//     the next synchronizing call (cudaDeviceSynchronize, cudaMemcpy).
//   - Invalid sizes or null pointers throw std::invalid_argument, as on the CPU.
//   - Plain C++ header: no CUDA headers, so host-only code can include it.
#pragma once

#include <cstdint>

namespace llm::cuda {

// Embedding lookup: out[t, :] = table[tokens[t], :].
//   table: [vocab, dim]   tokens: [T]   out: [T, dim]   (all on the device)
// The token ids are NOT checked: a kernel cannot throw, and an out-of-range id would
// read outside the table. Whoever copies the ids to the device checks them on the
// host first with llm::cpu::check_embed_tokens (D22). T == 0 launches nothing.
void embed(const float* table, int vocab, int dim, const int32_t* tokens, int T, float* out);

}  // namespace llm::cuda
