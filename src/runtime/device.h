// CUDA device query and launch check (DESIGN.md D21).
//
// Plain C++ header: it includes no CUDA headers, so host code can use it without nvcc.
// Every function throws std::runtime_error (via CUDA_CHECK) if a CUDA call fails,
// including when there is no driver or no GPU.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace llm {

struct DeviceInfo {
  int index = 0;
  std::string name;
  std::string pci_bus_id;          // e.g. "0000:00:04.0"
  int cc_major = 0, cc_minor = 0;  // compute capability
  int sm_count = 0;
  int warp_size = 0;
  int max_threads_per_block = 0;
  std::size_t total_global_mem = 0;  // bytes, cudaDeviceProp::totalGlobalMem
  std::size_t mem_info_free = 0;     // bytes, cudaMemGetInfo, at query time
  std::size_t mem_info_total = 0;    // bytes, cudaMemGetInfo
  int l2_cache_bytes = 0;
  std::size_t shared_mem_per_block = 0;     // default per-block limit
  std::size_t shared_mem_per_block_optin = 0;  // with cudaFuncAttributeMaxDynamicSharedMemorySize
  std::size_t shared_mem_per_sm = 0;
  int memory_clock_khz = 0;
  int memory_bus_width_bits = 0;
  int driver_version = 0;   // CUDA version the driver supports, e.g. 12040 = 12.4
  int runtime_version = 0;  // CUDA runtime this program uses

  // Theoretical peak DRAM bandwidth in GB/s (1e9 bytes/s), computed from the specs:
  // 2 transfers per memory clock (double data rate) * clock * bus width in bytes.
  // Not a measurement: Phase 2 compares measured bandwidth against it.
  double peak_bandwidth_gbs() const {
    return 2.0 * memory_clock_khz * 1e3 * (memory_bus_width_bits / 8.0) / 1e9;
  }
};

// Number of CUDA devices visible to this process (honours CUDA_VISIBLE_DEVICES).
int device_count();

// Properties of one device. Makes it the current device (cudaMemGetInfo needs that).
DeviceInfo query_device(int index);

// Runs a trivial kernel on the current device: n threads in blocks of 256, each writing
// its global index into an array that starts filled with -1. Returns the array, so the
// result should be 0, 1, ..., n-1. Proves the build contains code this GPU can run: a
// device query never runs GPU code, so a wrong CMAKE_CUDA_ARCHITECTURES would only show
// up here ("no kernel image is available"). Throws std::invalid_argument if n <= 0.
std::vector<int> launch_check(int n);

// Build settings recorded in the device report.
const char* compiled_cuda_architectures();  // CMAKE_CUDA_ARCHITECTURES, comma-separated
const char* nvcc_version();                 // CMAKE_CUDA_COMPILER_VERSION

}  // namespace llm
