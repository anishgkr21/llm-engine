// CUDA toolchain checks (DESIGN.md D21). Built only with -DLLM_CUDA=ON, as run_cuda_tests.
// Needs a GPU: with no device or driver, every test fails, which is intended, since
// asking for the CUDA build means asking for these to run.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/cpu_ops.h"
#include "kernels/cuda_ops.h"
#include "runtime/cuda_check.h"
#include "runtime/device.h"
#include "runtime/device_buffer.h"
#include "test_framework.h"

namespace {

bool contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

}  // namespace

TEST(cuda_device_query_sane) {
  int n = 0;
  try {
    n = llm::device_count();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
  }
  CHECK(n >= 1);
  for (int i = 0; i < n; ++i) {
    llm::DeviceInfo d;
    try {
      d = llm::query_device(i);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "    device %d: %s\n", i, e.what());
      CHECK(false);
      continue;
    }
    CHECK(!d.name.empty());
    CHECK(!d.pci_bus_id.empty());
    CHECK(d.cc_major >= 7);  // Volta or newer; the T4 is 7.5
    CHECK(d.sm_count > 0);
    CHECK(d.warp_size == 32);
    CHECK(d.max_threads_per_block >= 256);  // the launch check uses blocks of 256
    CHECK(d.total_global_mem > 0);
    CHECK(d.mem_info_total > 0 && d.mem_info_total <= d.total_global_mem);
    CHECK(d.mem_info_free <= d.mem_info_total);
    CHECK(d.shared_mem_per_block > 0 && d.shared_mem_per_block <= d.shared_mem_per_block_optin);
    CHECK(d.memory_clock_khz > 0 && d.memory_bus_width_bits > 0);
    CHECK(d.peak_bandwidth_gbs() > 0);
    // The program cannot use a newer runtime than the driver supports.
    CHECK(d.runtime_version > 0 && d.runtime_version <= d.driver_version);
  }
}

TEST(cuda_peak_bandwidth_formula) {
  // T4 figures, for the arithmetic only: 5001 MHz (5,001,000 kHz) x 2 x 256 bits / 8
  // = 320.064 GB/s. NVIDIA's T4 datasheet gives 320 GB/s.
  llm::DeviceInfo d;
  d.memory_clock_khz = 5001000;
  d.memory_bus_width_bits = 256;
  const double gbs = d.peak_bandwidth_gbs();
  CHECK(gbs > 320.063 && gbs < 320.065);
}

TEST(cuda_check_throws_with_call_and_error_name) {
  std::string msg;
  try {
    CUDA_CHECK(cudaSetDevice(9999));
  } catch (const std::runtime_error& e) {
    msg = e.what();
  }
  CHECK(contains(msg, "cudaSetDevice(9999)"));
  CHECK(contains(msg, "cudaErrorInvalidDevice"));
  CHECK(contains(msg, "test_cuda.cpp"));
  (void)cudaGetLastError();  // reset, so later tests don't see this deliberate error
}

TEST(cuda_query_invalid_device_throws) {
  bool threw = false;
  try {
    llm::query_device(9999);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  (void)cudaGetLastError();
}

TEST(cuda_launch_check_writes_every_index) {
  // 1, one full block, and sizes with a partly used last block.
  for (int n : {1, 256, 257, 100000}) {
    std::vector<int> got;
    try {
      got = llm::launch_check(n);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "    n=%d: %s\n", n, e.what());
    }
    CHECK(got.size() == static_cast<std::size_t>(n));
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) bad += got[i] != static_cast<int>(i);
    CHECK(bad == 0);
  }
}

TEST(cuda_launch_check_rejects_non_positive) {
  for (int n : {0, -1}) {
    bool threw = false;
    try {
      llm::launch_check(n);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }
}

TEST(cuda_device_buffer_allocates_and_moves) {
  llm::DeviceBuffer empty;
  CHECK(empty.get() == nullptr && empty.size() == 0);
  llm::DeviceBuffer zero(0);
  CHECK(zero.get() == nullptr && zero.size() == 0);

  llm::DeviceBuffer a(1000);
  CHECK(a.get() != nullptr && a.size() == 1000);
  CHECK(reinterpret_cast<std::uintptr_t>(a.get()) % 256 == 0);  // D22 relies on this
  void* p = a.get();
  llm::DeviceBuffer b(std::move(a));
  CHECK(b.get() == p && b.size() == 1000);
  CHECK(a.get() == nullptr && a.size() == 0);  // moved-from owns nothing
  llm::DeviceBuffer c(10);
  c = std::move(b);  // frees c's old allocation, takes b's
  CHECK(c.get() == p && b.get() == nullptr);
}

TEST(cuda_device_buffer_out_of_memory_names_sizes) {
  const std::size_t huge = std::size_t{1} << 50;  // 1 PiB: more than any GPU has
  std::string msg;
  try {
    llm::DeviceBuffer buf(huge);
  } catch (const std::runtime_error& e) {
    msg = e.what();
  }
  CHECK(contains(msg, std::to_string(huge).c_str()));
  CHECK(contains(msg, "out of device memory"));
  CHECK(contains(msg, "bytes free of"));
  // The failed cudaMalloc must not be reported again by the next launch (D22).
  std::vector<int> got;
  try {
    got = llm::launch_check(10);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
  }
  CHECK(got.size() == 10);
}

// llm::cuda::embed against llm::cpu::embed: bit-identical (D22). The Python tests
// cover more shapes through llm_cuda_ops; this one needs no Python.
TEST(cuda_embed_matches_cpu_bitwise) {
  const int vocab = 50, dim = 257;  // 257: the last 256-thread pass is one element
  std::vector<float> table(static_cast<std::size_t>(vocab) * dim);
  for (std::size_t i = 0; i < table.size(); ++i) table[i] = static_cast<float>(i) * 0.37f - 1000.0f;
  const std::vector<int32_t> ids = {0, 49, 7, 7, 25};
  const int T = static_cast<int>(ids.size());
  std::vector<float> want(static_cast<std::size_t>(T) * dim), got(want.size(), -1.0f);
  llm::cpu::embed(table.data(), vocab, dim, ids.data(), T, want.data());
  try {
    llm::DeviceBuffer d_table(table.size() * sizeof(float)), d_ids(ids.size() * sizeof(int32_t)),
        d_out(got.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_table.get(), table.data(), d_table.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.get(), ids.data(), d_ids.size(), cudaMemcpyHostToDevice));
    llm::cuda::embed(d_table.as<const float>(), vocab, dim, d_ids.as<const int32_t>(), T, d_out.as<float>());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.get(), d_out.size(), cudaMemcpyDeviceToHost));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
  }
  CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
}

TEST(cuda_embed_rejects_bad_arguments) {
  int threw = 0;
  for (int which = 0; which < 3; ++which) {
    try {
      float dummy = 0;
      if (which == 0) llm::cuda::embed(&dummy, 0, 4, nullptr, 0, &dummy);   // vocab 0
      if (which == 1) llm::cuda::embed(&dummy, 4, 4, nullptr, -1, &dummy);  // T < 0
      if (which == 2) llm::cuda::embed(nullptr, 4, 4, nullptr, 0, &dummy);  // null table
    } catch (const std::invalid_argument&) {
      ++threw;
    }
  }
  CHECK(threw == 3);
  float dummy = 0;
  llm::cuda::embed(&dummy, 4, 4, nullptr, 0, &dummy);  // T == 0: nothing to do, no launch
}
