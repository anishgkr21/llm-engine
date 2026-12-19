// GPU copy of a model's weights (DESIGN.md D22).
#include "model/gpu_weights.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>

#include "model/weights.h"
#include "runtime/cuda_check.h"
#include "runtime/device_buffer.h"

namespace llm {

DeviceWeights::DeviceWeights(const WeightFile& file) {
  // weights() runs the f32 check before anything is allocated or copied.
  (void)file.weights();

  const uint64_t size = file.data_size();
  buffer_ = DeviceBuffer(static_cast<std::size_t>(size));
  uint8_t* dst = buffer_.as<uint8_t>();
  const uint8_t* src = file.data();

  const auto start = std::chrono::steady_clock::now();
  for (uint64_t off = 0; off < size; off += kUploadChunk) {
    const uint64_t n = std::min(kUploadChunk, size - off);
    CUDA_CHECK(cudaMemcpy(dst + off, src + off, static_cast<std::size_t>(n), cudaMemcpyHostToDevice));
  }
  // From pageable memory, cudaMemcpy may return once the data is staged, before the
  // DMA to the device has finished; synchronize so the time covers the whole copy.
  CUDA_CHECK(cudaDeviceSynchronize());
  upload_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  weights_.device = file.weights_at(dst);
}

}  // namespace llm
