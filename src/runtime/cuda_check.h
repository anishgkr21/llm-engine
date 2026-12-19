// CUDA_CHECK: every CUDA runtime call goes through it (DESIGN.md D21).
//
//   CUDA_CHECK(cudaMalloc(&ptr, bytes));
//
// On failure it throws std::runtime_error naming the file, line, the call as written,
// and the error's name and description, e.g.
//   src/runtime/device.cu:42: cudaSetDevice(index) failed: cudaErrorInvalidDevice (invalid device ordinal)
// Kernel launches return nothing, so after a launch check cudaGetLastError() (launch
// errors such as a bad configuration or no kernel image for this GPU) and, when the
// result is needed, cudaDeviceSynchronize() (errors while the kernel ran).
//
// Before throwing it calls cudaGetLastError() once. That function returns the most
// recent error from ANY runtime call, not just from launches, so an error already
// reported here (say, a deliberate out-of-memory in a test) would otherwise be
// returned again by the next launch's check and blamed on that kernel (D22). Sticky
// errors, such as an illegal address in a kernel, are not cleared by this: every
// later call keeps failing, which is what we want.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace llm {

inline void cuda_check(cudaError_t err, const char* call, const char* file, int line) {
  if (err == cudaSuccess) return;
  (void)cudaGetLastError();  // reported by this exception; don't report it twice
  throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + call +
                           " failed: " + cudaGetErrorName(err) + " (" + cudaGetErrorString(err) + ")");
}

}  // namespace llm

#define CUDA_CHECK(call) ::llm::cuda_check((call), #call, __FILE__, __LINE__)
