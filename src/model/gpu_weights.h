// GPU copy of a model's weights (DESIGN.md D22).
//
//   llm::WeightFile file = llm::WeightFile::load("model.bin");   // host copy (D7)
//   llm::DeviceWeights gpu(file);                                 // upload to the current device
//   const float* d_wq0 = gpu.weights().device.layers[0].wq;       // device pointer
//
// The data section is copied as one block into one cudaMalloc allocation, so every
// device tensor pointer is device_base + the same offset the host uses (D6). No
// per-tensor copies, no pointer fix-ups. cudaMalloc returns memory aligned to at
// least 256 bytes and every offset is a multiple of 256, so every tensor is too.
//
// The upload is plain cudaMemcpy from the loader's ordinary (pageable) host buffer,
// in 64 MiB chunks; D7's pinned staging buffer is not used (D22). The two copies
// have separate lifetimes: the WeightFile may be destroyed after the upload.
// Uses the current CUDA device (cudaSetDevice). Throws std::runtime_error on failure,
// including out of memory and non-f32 weights.
#pragma once

#include <cstdint>

#include "model/weights.h"
#include "runtime/device_buffer.h"

namespace llm {

// Device pointers, in their own type so they cannot be passed by accident to a CPU op
// that takes a ModelWeights (that would compile and then crash).
struct GpuWeights {
  ModelWeights device;  // every pointer is in device memory
};

class DeviceWeights {
 public:
  static constexpr uint64_t kUploadChunk = uint64_t{64} << 20;  // bytes per cudaMemcpy

  explicit DeviceWeights(const WeightFile& file);

  const GpuWeights& weights() const { return weights_; }
  const uint8_t* data() const { return buffer_.as<const uint8_t>(); }  // device base
  uint64_t data_size() const { return buffer_.size(); }
  // Wall time of the copy loop plus the final cudaDeviceSynchronize.
  double upload_seconds() const { return upload_seconds_; }

 private:
  DeviceBuffer buffer_;
  GpuWeights weights_;
  double upload_seconds_ = 0.0;
};

}  // namespace llm
