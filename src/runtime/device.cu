// CUDA device query and launch check (DESIGN.md D21).
#include "runtime/device.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/cuda_check.h"

namespace llm {

namespace {

int attribute(cudaDeviceAttr attr, int device) {
  int value = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&value, attr, device));
  return value;
}

// Frees a device allocation on every exit path, including exceptions.
struct DeviceBuffer {
  void* ptr = nullptr;
  ~DeviceBuffer() {
    if (ptr) cudaFree(ptr);  // nothing useful to do with an error in a destructor
  }
};

__global__ void write_global_index(int* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i;  // the last block has threads past the end
}

}  // namespace

int device_count() {
  int n = 0;
  CUDA_CHECK(cudaGetDeviceCount(&n));
  return n;
}

DeviceInfo query_device(int index) {
  CUDA_CHECK(cudaSetDevice(index));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, index));

  DeviceInfo d;
  d.index = index;
  d.name = prop.name;
  char bus_id[32] = {};
  CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof bus_id), index));
  d.pci_bus_id = bus_id;
  d.cc_major = prop.major;
  d.cc_minor = prop.minor;
  d.total_global_mem = prop.totalGlobalMem;
  // Integer properties through cudaDeviceGetAttribute: some cudaDeviceProp fields (such
  // as the memory clock) are deprecated in recent CUDA, the attributes are not.
  d.sm_count = attribute(cudaDevAttrMultiProcessorCount, index);
  d.warp_size = attribute(cudaDevAttrWarpSize, index);
  d.max_threads_per_block = attribute(cudaDevAttrMaxThreadsPerBlock, index);
  d.l2_cache_bytes = attribute(cudaDevAttrL2CacheSize, index);
  d.shared_mem_per_block = static_cast<std::size_t>(attribute(cudaDevAttrMaxSharedMemoryPerBlock, index));
  d.shared_mem_per_block_optin =
      static_cast<std::size_t>(attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin, index));
  d.shared_mem_per_sm =
      static_cast<std::size_t>(attribute(cudaDevAttrMaxSharedMemoryPerMultiprocessor, index));
  d.memory_clock_khz = attribute(cudaDevAttrMemoryClockRate, index);
  d.memory_bus_width_bits = attribute(cudaDevAttrGlobalMemoryBusWidth, index);
  CUDA_CHECK(cudaMemGetInfo(&d.mem_info_free, &d.mem_info_total));
  CUDA_CHECK(cudaDriverGetVersion(&d.driver_version));
  CUDA_CHECK(cudaRuntimeGetVersion(&d.runtime_version));
  return d;
}

std::vector<int> launch_check(int n) {
  if (n <= 0) throw std::invalid_argument("launch_check: n must be positive, got " + std::to_string(n));
  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(int);
  DeviceBuffer buf;
  CUDA_CHECK(cudaMalloc(&buf.ptr, bytes));
  CUDA_CHECK(cudaMemset(buf.ptr, 0xFF, bytes));  // every int becomes -1: unwritten slots show

  // Clear any error left by an earlier failed call (cudaGetLastError reports the most
  // recent error from any runtime call), so the check below sees only this launch's.
  (void)cudaGetLastError();
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  write_global_index<<<blocks, threads>>>(static_cast<int*>(buf.ptr), n);
  CUDA_CHECK(cudaGetLastError());       // launch errors, e.g. no kernel image for this GPU
  CUDA_CHECK(cudaDeviceSynchronize());  // errors while the kernel ran

  std::vector<int> out(static_cast<std::size_t>(n));
  CUDA_CHECK(cudaMemcpy(out.data(), buf.ptr, bytes, cudaMemcpyDeviceToHost));
  return out;
}

const char* compiled_cuda_architectures() { return LLM_CUDA_ARCHS; }
const char* nvcc_version() { return LLM_NVCC_VERSION; }

}  // namespace llm
