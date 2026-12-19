// DeviceBuffer: one cudaMalloc allocation, freed by its destructor (DESIGN.md D22).
//
//   llm::DeviceBuffer buf(bytes);           // throws on failure
//   float* p = buf.as<float>();             // device pointer
//
// Move-only, so an allocation has exactly one owner and is freed exactly once, also
// when an exception unwinds. A zero-byte buffer holds no allocation (nullptr).
// Out of memory throws std::runtime_error naming the requested size and how much
// the device had free.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "runtime/cuda_check.h"

namespace llm {

class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t bytes) {
    if (bytes == 0) return;
    const cudaError_t err = cudaMalloc(&ptr_, bytes);
    if (err == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();  // reported by the exception below
      std::size_t free_bytes = 0, total_bytes = 0;
      const bool have_info = cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess;
      ptr_ = nullptr;
      throw std::runtime_error("cudaMalloc of " + std::to_string(bytes) + " bytes failed: out of device memory" +
                               (have_info ? " (" + std::to_string(free_bytes) + " bytes free of " +
                                                std::to_string(total_bytes) + ")"
                                          : std::string()));
    }
    cuda_check(err, "cudaMalloc", __FILE__, __LINE__);
    size_ = bytes;
  }

  ~DeviceBuffer() { release(); }

  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = other.ptr_;
      size_ = other.size_;
      other.ptr_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* get() const { return ptr_; }
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr_);
  }
  std::size_t size() const { return size_; }

 private:
  void release() noexcept {
    if (ptr_) cudaFree(ptr_);  // nothing useful to do with an error here
    ptr_ = nullptr;
    size_ = 0;
  }

  void* ptr_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace llm
