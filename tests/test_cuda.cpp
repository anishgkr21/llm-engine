// CUDA toolchain checks (DESIGN.md D21). Built only with -DLLM_CUDA=ON, as run_cuda_tests.
// Needs a GPU: with no device or driver, every test fails, which is intended, since
// asking for the CUDA build means asking for these to run.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/cpu_ops.h"
#include "kernels/cuda_ops.h"
#include "runtime/cuda_check.h"
#include "runtime/device.h"
#include "runtime/device_buffer.h"
#include "runtime/device_kv_cache.h"
#include "runtime/kv_cache.h"
#include "test_framework.h"

namespace {

bool contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// Distance between two floats in units in the last place (0 = same bits; +0 and -0 are
// both 0), as tests/python/helpers.py ulp_diff.
int64_t ulp_distance(float a, float b) {
  auto ordered = [](float f) {
    int32_t i;
    std::memcpy(&i, &f, sizeof i);
    return i < 0 ? -static_cast<int64_t>(i & 0x7FFFFFFF) : static_cast<int64_t>(i);
  };
  const int64_t d = ordered(a) - ordered(b);
  return d < 0 ? -d : d;
}

// Copies host data to a new device buffer.
template <typename T>
llm::DeviceBuffer upload(const std::vector<T>& v) {
  llm::DeviceBuffer buf(v.size() * sizeof(T));
  CUDA_CHECK(cudaMemcpy(buf.get(), v.data(), buf.size(), cudaMemcpyHostToDevice));
  return buf;
}

template <typename T>
std::vector<T> download(const llm::DeviceBuffer& buf) {
  std::vector<T> v(buf.size() / sizeof(T));
  CUDA_CHECK(cudaMemcpy(v.data(), buf.get(), buf.size(), cudaMemcpyDeviceToHost));
  return v;
}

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

// Host copy of the RMSNorm kernel's arithmetic (D23, tools/rmsnorm_fp32_model.py): the
// same fp32 operations in the same order. Each ISO C++ float operation on x86-64 rounds
// once to nearest (SSE; GCC does not contract a*b+c in ISO mode), and std::fma rounds
// once, so the kernel, written with round-to-nearest intrinsics, must equal it bit for bit.
std::vector<float> rmsnorm_model(const std::vector<float>& x, const std::vector<float>& w, int T, int dim,
                                 float eps) {
  constexpr int kThreads = 256;  // the kernel's block size (kNormThreads in cuda_ops.cu)
  std::vector<float> y(x.size());
  for (int t = 0; t < T; ++t) {
    const float* xr = x.data() + static_cast<std::size_t>(t) * dim;
    float partial[kThreads];
    for (int k = 0; k < kThreads; ++k) {
      float s = 0.0f;
      for (int i = k; i < dim; i += kThreads) s = std::fma(xr[i], xr[i], s);
      partial[k] = s;
    }
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
      for (int k = 0; k < stride; ++k) partial[k] = partial[k] + partial[k + stride];
    }
    const float inv_rms = 1.0f / std::sqrt(partial[0] / static_cast<float>(dim) + eps);
    for (int i = 0; i < dim; ++i) y[static_cast<std::size_t>(t) * dim + i] = w[i] * (xr[i] * inv_rms);
  }
  return y;
}

// llm::cuda::rmsnorm equals the host model bit for bit, and is within the D23 worst-case
// bound of llm::cpu::rmsnorm: worst_case_ulp(257) = 10 ULP. Out of place and in place on
// the device. Small, so it also runs under compute-sanitizer.
TEST(cuda_rmsnorm_matches_model_bitwise_and_cpu_within_bound) {
  const int T = 3, dim = 257;  // 257: one element into a second 256-thread pass
  std::vector<float> x(static_cast<std::size_t>(T) * dim), w(dim);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37f * static_cast<float>(i)) * 3.0f;
  for (int i = 0; i < dim; ++i) w[i] = 0.5f + 0.01f * static_cast<float>(i);
  std::vector<float> want(x.size());
  llm::cpu::rmsnorm(x.data(), w.data(), T, dim, 1e-5f, want.data());
  const std::vector<float> model = rmsnorm_model(x, w, T, dim, 1e-5f);
  try {
    llm::DeviceBuffer d_x = upload(x), d_w = upload(w), d_out(x.size() * sizeof(float));
    llm::cuda::rmsnorm(d_x.as<const float>(), d_w.as<const float>(), T, dim, 1e-5f, d_out.as<float>());
    const std::vector<float> got = download<float>(d_out);
    CHECK(std::memcmp(got.data(), model.data(), got.size() * sizeof(float)) == 0);
    int64_t worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) worst = std::max(worst, ulp_distance(got[i], want[i]));
    CHECK(worst <= 10);
    llm::cuda::rmsnorm(d_x.as<const float>(), d_w.as<const float>(), T, dim, 1e-5f, d_x.as<float>());  // in place
    const std::vector<float> in_place = download<float>(d_x);
    CHECK(std::memcmp(in_place.data(), got.data(), got.size() * sizeof(float)) == 0);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
}

TEST(cuda_rmsnorm_rejects_bad_arguments) {
  float dummy = 0;
  int threw = 0;
  try { llm::cuda::rmsnorm(&dummy, &dummy, 1, 0, 1e-5f, &dummy); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::rmsnorm(&dummy, &dummy, 1, 4, -1.0f, &dummy); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::rmsnorm(nullptr, &dummy, 1, 4, 1e-5f, &dummy); } catch (const std::invalid_argument&) { ++threw; }
  CHECK(threw == 3);
  llm::cuda::rmsnorm(&dummy, &dummy, 0, 4, 1e-5f, &dummy);  // T == 0: no launch
}

// Host copy of the matmul kernel's arithmetic (D24, tools/matmul_fp32_model.py): for each
// output, 32 lane sums built with std::fma over k = lane, lane+32, ..., then the 5-step
// tree s[i] += s[i+off]. Each ISO C++ float operation rounds once (as rmsnorm_model).
std::vector<float> matmul_model(const std::vector<float>& x, const std::vector<float>& W, int T, int in, int out) {
  constexpr int kLanes = 32;
  std::vector<float> y(static_cast<std::size_t>(T) * out);
  for (int t = 0; t < T; ++t) {
    for (int o = 0; o < out; ++o) {
      float s[kLanes];
      for (int j = 0; j < kLanes; ++j) {
        float acc = 0.0f;
        for (int k = j; k < in; k += kLanes) {
          acc = std::fma(x[static_cast<std::size_t>(t) * in + k], W[static_cast<std::size_t>(o) * in + k], acc);
        }
        s[j] = acc;
      }
      for (int off = kLanes / 2; off > 0; off /= 2) {
        for (int j = 0; j < off; ++j) s[j] = s[j] + s[j + off];
      }
      y[static_cast<std::size_t>(t) * out + o] = s[0];
    }
  }
  return y;
}

// llm::cuda::add_inplace is one fp32 add per element: bit-identical to the host's float add
// (the CPU forward pass's add_inplace), specials and signed zeros included; bad arguments
// throw. Also runs under compute-sanitizer.
TEST(cuda_add_inplace_bitwise_and_rejects_bad_arguments) {
  std::vector<float> x, y;
  for (int i = 0; i < 1000; ++i) {
    x.push_back(std::sin(0.37f * static_cast<float>(i)) * 1e3f);
    y.push_back(std::cos(0.21f * static_cast<float>(i)) * 1e-2f);
  }
  for (const float a : {0.0f, -0.0f, 1e-45f, 3e38f, INFINITY, NAN}) {
    for (const float b : {0.0f, -0.0f, -1e-45f, 3e38f, -INFINITY}) {
      x.push_back(a);
      y.push_back(b);
    }
  }
  const int64_t n = static_cast<int64_t>(x.size());
  try {
    llm::DeviceBuffer d_x = upload(x), d_y = upload(y);
    llm::cuda::add_inplace(d_x.as<float>(), d_y.as<const float>(), n);
    const std::vector<float> got = download<float>(d_x);
    bool same = true;
    for (int64_t i = 0; i < n; ++i) {
      const float want = x[i] + y[i];
      same = same && ((std::isnan(got[i]) && std::isnan(want)) || std::memcmp(&got[i], &want, sizeof(float)) == 0);
    }
    CHECK(same);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
  float dummy = 0;
  int threw = 0;
  try { llm::cuda::add_inplace(&dummy, &dummy, -1); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::add_inplace(nullptr, &dummy, 4); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::add_inplace(&dummy, &dummy, 1); } catch (const std::invalid_argument&) { ++threw; }
  CHECK(threw == 3);
  llm::cuda::add_inplace(nullptr, nullptr, 0);  // n == 0: nothing to do, no launch
}

// llm::cuda::matmul equals the host model bit for bit, and is within the D24 bound of
// llm::cpu::matmul on every element: gamma_n * sum|x*w| + ulp(y_cpu), n = ceil(in/32) + 5.
// in = 100 leaves the last 32-lane pass partly used; out = 19 leaves the last block (8
// outputs) partly used, so compute-sanitizer also checks the early-exit warps.
TEST(cuda_matmul_matches_model_bitwise_and_cpu_within_bound) {
  const int T = 3, in = 100, out = 19;
  std::vector<float> x(static_cast<std::size_t>(T) * in), W(static_cast<std::size_t>(out) * in);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.71f * static_cast<float>(i)) * 2.0f;
  for (std::size_t i = 0; i < W.size(); ++i) W[i] = std::cos(0.29f * static_cast<float>(i)) * 0.5f;
  std::vector<float> want(static_cast<std::size_t>(T) * out);
  llm::cpu::matmul(x.data(), W.data(), T, in, out, want.data());
  const std::vector<float> model = matmul_model(x, W, T, in, out);
  try {
    llm::DeviceBuffer d_x = upload(x), d_w = upload(W), d_y(want.size() * sizeof(float));
    llm::cuda::matmul(d_x.as<const float>(), d_w.as<const float>(), T, in, out, d_y.as<float>());
    const std::vector<float> got = download<float>(d_y);
    CHECK(std::memcmp(got.data(), model.data(), got.size() * sizeof(float)) == 0);
    const int n = (in + 31) / 32 + 5;
    const double u = std::ldexp(1.0, -24), gamma = n * u / (1 - n * u);
    bool within = true;
    for (int t = 0; t < T; ++t) {
      for (int o = 0; o < out; ++o) {
        double mag = 0.0;
        for (int k = 0; k < in; ++k) {
          mag += std::fabs(static_cast<double>(x[static_cast<std::size_t>(t) * in + k]) *
                           W[static_cast<std::size_t>(o) * in + k]);
        }
        const float c = want[static_cast<std::size_t>(t) * out + o];
        const double ulp = std::nextafter(std::fabs(c), INFINITY) - std::fabs(c);
        const double err = std::fabs(static_cast<double>(got[static_cast<std::size_t>(t) * out + o]) - c);
        within = within && err <= gamma * mag + ulp;
      }
    }
    CHECK(within);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
}

TEST(cuda_matmul_rejects_bad_arguments) {
  float buf[16] = {};
  int threw = 0;
  try { llm::cuda::matmul(buf, buf, 1, 0, 1, buf + 8); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::matmul(buf, nullptr, 1, 4, 1, buf + 8); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::matmul(buf, buf, 2, 4, 2, buf + 2); } catch (const std::invalid_argument&) { ++threw; }  // overlap
  // T above the grid limit: x and y must not overlap, or the overlap check fires first.
  // The buffer is only used for its addresses; nothing is launched or read.
  std::vector<float> big(140000);
  try {
    llm::cuda::matmul(big.data(), big.data(), 70000, 1, 1, big.data() + 70000);
  } catch (const std::invalid_argument& e) {
    threw += contains(e.what(), "T too large") ? 1 : 0;
  }
  CHECK(threw == 4);
  llm::cuda::matmul(buf, buf, 0, 4, 1, buf + 8);  // T == 0: no launch
}

// llm::cuda::rope_apply against llm::cpu::rope_apply: bit-identical, no tolerance (D25).
// Positions 2000..2002 with Llama 3 scaling (large angles), 5 heads of 64, plus a run
// with head_dim 2, the smallest pair. T * n_heads * 32 = 480 is not a multiple of 256,
// so the last block is partly used. Also runs under compute-sanitizer.
TEST(cuda_rope_matches_cpu_bitwise) {
  for (const int head_dim : {64, 2}) {
    const int T = 3, n_heads = 5, start = 2000;
    std::vector<float> inv(head_dim / 2), cos(static_cast<std::size_t>(T) * head_dim), sin(cos.size());
    llm::cpu::rope_inv_freq(head_dim, 500000.0f, llm::cpu::kRopeLlama3, 32.0f, 1.0f, 4.0f, 8192, inv.data());
    llm::cpu::rope_cos_sin(inv.data(), head_dim, start, T, cos.data(), sin.data());
    std::vector<float> x(static_cast<std::size_t>(T) * n_heads * head_dim);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37f * static_cast<float>(i)) * 3.0f;
    x[1] = INFINITY;  // special values go through the same arithmetic
    x[2] = NAN;
    x[3] = -0.0f;
    x[4] = 3e38f;
    std::vector<float> want = x;
    llm::cpu::rope_apply(want.data(), T, n_heads, head_dim, cos.data(), sin.data());
    try {
      llm::DeviceBuffer d_x = upload(x), d_cos = upload(cos), d_sin = upload(sin);
      llm::cuda::rope_apply(d_x.as<float>(), T, n_heads, head_dim, d_cos.as<const float>(), d_sin.as<const float>());
      const std::vector<float> got = download<float>(d_x);
      bool same = true;  // bits, except that any NaN matches any NaN (the payload is not modelled)
      for (std::size_t i = 0; i < got.size(); ++i) {
        same = same && ((std::isnan(got[i]) && std::isnan(want[i])) ||
                        std::memcmp(&got[i], &want[i], sizeof(float)) == 0);
      }
      CHECK(same);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "    %s\n", e.what());
      CHECK(false);
    }
  }
}

TEST(cuda_rope_rejects_bad_arguments) {
  float buf[8] = {};
  int threw = 0;
  try { llm::cuda::rope_apply(buf, 1, 1, 3, buf, buf); } catch (const std::invalid_argument& e) {
    threw += contains(e.what(), "head_dim must be positive and even") ? 1 : 0;
  }
  try { llm::cuda::rope_apply(buf, -1, 1, 2, buf, buf); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::rope_apply(buf, 1, 1, 2, nullptr, buf); } catch (const std::invalid_argument&) { ++threw; }
  CHECK(threw == 3);
  llm::cuda::rope_apply(nullptr, 0, 1, 2, nullptr, nullptr);  // T == 0: no launch
}

// Host copy of exp_rn (kernels/exp_rn.cuh): the same correctly rounded steps, with
// std::fma for __fmaf_rn and a plain float multiply for __fmul_rn (no contraction:
// ISO C++ mode, D12). Like tools/exp_fp32_model.py, so the GPU must equal it bit for bit.
static float exp_rn_host(float x) {
  if (std::isnan(x)) return x;
  if (x < -104.0f) return 0.0f;
  if (x > 88.8f) return INFINITY;
  const float k = std::rint(x * 0x1.715476p+0f);
  float r = std::fma(-k, 0x1.62e43p-1f, x);
  r = std::fma(-k, -0x1.05c61p-29f, r);
  float p = 0x1.a01a02p-13f;
  for (const float c : {0x1.6c16c2p-10f, 0x1.111112p-7f, 0x1.555556p-5f, 0x1.555556p-3f, 0.5f, 1.0f, 1.0f}) {
    p = std::fma(p, r, c);
  }
  int ki = static_cast<int>(k);
  if (ki < -126) {
    p = p * 0x1p-100f;
    ki += 100;
  }
  if (ki == 128) {
    p = p * 2.0f;
    ki = 127;
  }
  const uint32_t bits = static_cast<uint32_t>(ki + 127) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof scale);
  return p * scale;
}

// exp_rn on the GPU equals its host copy bit for bit on 20,001 points across [-104, 0], the
// subnormal results, and the special cases; exp(0) is exactly 1; a small sweep stays within
// the derived bound (1.4873 ULP, tools/exp_fp32_model.py). Also runs under compute-sanitizer.
TEST(cuda_exp_matches_host_model_bitwise) {
  std::vector<float> x;
  for (int i = 0; i <= 20000; ++i) x.push_back(-104.0f * static_cast<float>(i) / 20000.0f);
  for (const float v : {0.0f, -0.0f, -87.5f, -100.0f, -103.97f, -104.0f, -104.5f, -1e30f, -INFINITY, INFINITY,
                        NAN, 1.0f, 88.72283f, 88.75f, 88.8f, 89.0f, 1e-30f, -1e-30f}) {
    x.push_back(v);
  }
  try {
    llm::DeviceBuffer d_x = upload(x), d_y(x.size() * sizeof(float));
    llm::cuda::exp_rn(d_x.as<const float>(), static_cast<int64_t>(x.size()), d_y.as<float>());
    const std::vector<float> got = download<float>(d_y);
    bool same = true;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const float want = exp_rn_host(x[i]);
      same = same && ((std::isnan(got[i]) && std::isnan(want)) || std::memcmp(&got[i], &want, sizeof(float)) == 0);
    }
    CHECK(same);
    CHECK(got[0] == 1.0f);  // x = 0
    // -1 .. -0.5 as bits: 0xBF000000 .. 0xBF800000, about 8.4 million floats.
    const llm::cuda::ExpSweep s = llm::cuda::exp_rn_sweep(0xBF000000u, 0xBF800000u);
    CHECK(s.count == 0x800001);
    CHECK(s.max_ulp <= 1.4873);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
}

TEST(cuda_exp_rejects_bad_arguments) {
  float dummy = 0;
  int threw = 0;
  try { llm::cuda::exp_rn(&dummy, -1, &dummy + 1); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::exp_rn(nullptr, 4, &dummy); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::exp_rn_sweep(2, 1); } catch (const std::invalid_argument&) { ++threw; }
  CHECK(threw == 3);
  llm::cuda::exp_rn(nullptr, 0, nullptr);  // n == 0: no launch
}

// Host copy of the attention kernel's arithmetic (D25 15), as tools/attention_fp32_model.py:
// scores through 32 lanes and the shuffle tree, max, exp_rn_host, the lane sum and tree,
// a sequential fma over the keys, one division.
static std::vector<float> attention_host(const std::vector<float>& q, const std::vector<float>& k,
                                         const std::vector<float>& v, int T, int start_pos, int n_heads,
                                         int n_kv, int hd) {
  auto tree = [](std::vector<float> lanes) {
    for (int off = 16; off > 0; off /= 2) {
      for (int i = 0; i < off; ++i) lanes[i] = lanes[i] + lanes[i + off];
    }
    return lanes[0];
  };
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
  const int group = n_heads / n_kv;
  std::vector<float> out(static_cast<std::size_t>(T) * n_heads * hd);
  for (int t = 0; t < T; ++t) {
    const int n = start_pos + t + 1;
    for (int h = 0; h < n_heads; ++h) {
      const float* qv = &q[(static_cast<std::size_t>(t) * n_heads + h) * hd];
      const std::size_t g = static_cast<std::size_t>(h / group) * hd;
      std::vector<float> e(n);
      float m = -INFINITY;
      for (int j = 0; j < n; ++j) {
        std::vector<float> lanes(32, 0.0f);
        for (int d = 0; d < hd; ++d) lanes[d % 32] = std::fma(qv[d], k[static_cast<std::size_t>(j) * n_kv * hd + g + d], lanes[d % 32]);
        e[j] = tree(lanes) * scale;
        m = std::fmax(m, e[j]);
      }
      std::vector<float> lanes(32, 0.0f);
      for (int j = 0; j < n; ++j) {
        e[j] = exp_rn_host(e[j] - m);
        lanes[j % 32] = lanes[j % 32] + e[j];
      }
      const float sum = tree(lanes);
      for (int d = 0; d < hd; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) acc = std::fma(e[j], v[static_cast<std::size_t>(j) * n_kv * hd + g + d], acc);
        out[(static_cast<std::size_t>(t) * n_heads + h) * hd + d] = acc / sum;
      }
    }
  }
  return out;
}

// llm::cuda::attention equals its host copy bit for bit: head_dim 40 (lanes 8..31 have one
// element, the rest two), GQA 4/2, a prefill chunk at start_pos 2 (6 warps: the second
// block is partly used); in place; and reading k, v from a DeviceKVCache layer. A loose
// sanity check against the CPU op too. Also runs under compute-sanitizer.
TEST(cuda_attention_matches_host_model_bitwise) {
  const int T = 3, start = 2, nh = 4, nkv = 2, hd = 40, n_ctx = start + T;
  std::vector<float> q(static_cast<std::size_t>(T) * nh * hd), k(static_cast<std::size_t>(n_ctx) * nkv * hd), v(k.size());
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.71f * static_cast<float>(i)) * 2.0f;
  for (std::size_t i = 0; i < k.size(); ++i) {
    k[i] = std::cos(0.43f * static_cast<float>(i)) * 2.0f;
    v[i] = std::sin(0.29f * static_cast<float>(i) + 1.0f);
  }
  const std::vector<float> want = attention_host(q, k, v, T, start, nh, nkv, hd);
  std::vector<float> cpu(q.size());
  llm::cpu::attention(q.data(), k.data(), v.data(), T, start, nh, nkv, hd, cpu.data());
  try {
    llm::DeviceBuffer d_q = upload(q), d_k = upload(k), d_v = upload(v), d_out(q.size() * sizeof(float));
    llm::cuda::attention(d_q.as<const float>(), d_k.as<const float>(), d_v.as<const float>(), T, start, nh, nkv, hd,
                         d_out.as<float>());
    const std::vector<float> got = download<float>(d_out);
    CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
    float worst = 0.0f, scale = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(got[i] - cpu[i]));
      scale = std::max(scale, std::fabs(cpu[i]));
    }
    CHECK(worst <= 1e-5f * scale);
    // In place: out == q.
    llm::cuda::attention(d_q.as<const float>(), d_k.as<const float>(), d_v.as<const float>(), T, start, nh, nkv, hd,
                         d_q.as<float>());
    const std::vector<float> in_place = download<float>(d_q);
    CHECK(std::memcmp(in_place.data(), want.data(), want.size() * sizeof(float)) == 0);
    // From the GPU cache: layer 1 of a 2-layer cache holds k and v.
    llm::DeviceKVCache cache(2, 16, nkv, hd);
    cache.write(0, 0, n_ctx, d_v.as<const float>(), d_k.as<const float>());
    cache.write(1, 0, n_ctx, d_k.as<const float>(), d_v.as<const float>());
    cache.advance(n_ctx);
    llm::DeviceBuffer d_q2 = upload(q);
    llm::cuda::attention(d_q2.as<const float>(), cache.k(1, 0), cache.v(1, 0), T, start, nh, nkv, hd, d_out.as<float>());
    const std::vector<float> cached = download<float>(d_out);
    CHECK(std::memcmp(cached.data(), want.data(), want.size() * sizeof(float)) == 0);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
}

TEST(cuda_attention_rejects_bad_arguments) {
  float buf[8] = {};
  int threw = 0;
  try { llm::cuda::attention(buf, buf, buf, -1, 0, 1, 1, 2, buf); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::attention(buf, buf, buf, 1, 0, 3, 2, 2, buf); } catch (const std::invalid_argument& e) {
    threw += contains(e.what(), "not a multiple") ? 1 : 0;
  }
  try { llm::cuda::attention(buf, nullptr, buf, 1, 0, 1, 1, 2, buf); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::attention(buf, buf, buf, 2, 2047, 1, 1, 2, buf); } catch (const std::invalid_argument& e) {
    threw += contains(e.what(), "at most 2048") ? 1 : 0;  // nothing is launched or read
  }
  CHECK(threw == 4);
  llm::cuda::attention(nullptr, nullptr, nullptr, 0, 5, 1, 1, 2, nullptr);  // T == 0: no launch
}

// llm::DeviceKVCache against llm::KVCache (D25 14b): the same writes from device rows read
// back bit-identical, and the same bad calls throw the same messages. Also under memcheck.
TEST(cuda_kv_cache_matches_cpu_cache) {
  const int n_layers = 2, max_seq = 9, n_kv = 2, hd = 4, kv_dim = n_kv * hd;
  try {
    llm::DeviceKVCache g(n_layers, max_seq, n_kv, hd);
    llm::KVCache c(n_layers, max_seq, n_kv, hd);
    CHECK(g.bytes() == c.bytes());
    std::vector<float> rows(static_cast<std::size_t>(5) * kv_dim);
    int pos = 0;
    for (const int T : {5, 1, 1, 0}) {  // prefill, two decode steps, an empty write
      for (int layer = 0; layer < n_layers; ++layer) {
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>(i) * 0.5f - layer - pos;
        llm::DeviceBuffer d_k = upload(rows);
        std::vector<float> neg(rows);
        for (float& f : neg) f = -f;
        llm::DeviceBuffer d_v = upload(neg);
        g.write(layer, pos, T, d_k.as<const float>(), d_v.as<const float>());
        c.write(layer, pos, T, rows.data(), neg.data());
      }
      g.advance(T);
      c.advance(T);
      pos += T;
    }
    CHECK(g.length() == 7 && c.length() == 7);
    for (int layer = 0; layer < n_layers; ++layer) {
      std::vector<float> k(static_cast<std::size_t>(7) * kv_dim), v(k.size());
      g.read(layer, 0, 7, k.data(), v.data());
      CHECK(std::memcmp(k.data(), c.k(layer, 0), k.size() * sizeof(float)) == 0);
      CHECK(std::memcmp(v.data(), c.v(layer, 0), v.size() * sizeof(float)) == 0);
    }
    // Bad calls: the same exception message from both caches, and nothing written.
    auto message = [](auto&& f) -> std::string {
      try { f(); } catch (const std::invalid_argument& e) { return e.what(); }
      return "no exception";
    };
    float host[8] = {};
    const float* dev = g.k(0, 0);  // any device address: nothing is copied before the checks
    CHECK(message([&] { g.write(0, 3, 1, dev, dev); }) == message([&] { c.write(0, 3, 1, host, host); }));
    CHECK(message([&] { g.write(0, 7, 3, dev, dev); }) == message([&] { c.write(0, 7, 3, host, host); }));
    CHECK(message([&] { g.write(2, 7, 1, dev, dev); }) == message([&] { c.write(2, 7, 1, host, host); }));
    CHECK(message([&] { g.advance(3); }) == message([&] { c.advance(3); }));
    CHECK(message([&] { g.read(0, 5, 3, host, host); }) == message([&] { c.layout().check_read(0, 5, 3, host, host); }));
    CHECK(message([&] { llm::DeviceKVCache bad(1, 0, 1, 1); }) == message([&] { llm::KVCache bad(1, 0, 1, 1); }));
    CHECK(message([&] { g.advance(0); }) == "no exception");
    CHECK(g.length() == 7);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
}

// The kernel's arithmetic on the host (D26 16a): exp_rn_host, then fp32 add, divide, multiply.
static float silu_mul_host(float g, float up) {
  const float d = 1.0f + exp_rn_host(-g);
  const float s = g / d;
  return s * up;
}

// llm::cuda::silu_mul equals its host copy bit for bit (gates across [-20, 20] plus the
// specials), out of place and into gate's buffer, and stays within the derived bound
// A = 6.9745 u of the CPU op on the ordinary inputs. Also runs under compute-sanitizer.
TEST(cuda_silu_mul_matches_host_model_bitwise) {
  std::vector<float> gate, up;
  for (int i = 0; i < 1000; ++i) {  // not a multiple of 256: the last block is partly used
    gate.push_back(-20.0f + 40.0f * static_cast<float>(i) / 999.0f);
    up.push_back(std::cos(0.11f * static_cast<float>(i)) * 2.0f);
  }
  const int n_ordinary = static_cast<int>(gate.size());
  for (const float g : {0.0f, -0.0f, 1e-30f, -80.0f, -88.0f, -90.0f, -105.0f, 90.0f, 105.0f, INFINITY, -INFINITY, NAN}) {
    gate.push_back(g);
    up.push_back(1.5f);
  }
  const int64_t n = static_cast<int64_t>(gate.size());
  std::vector<float> cpu(n);
  llm::cpu::silu_mul(gate.data(), up.data(), n, cpu.data());
  try {
    llm::DeviceBuffer d_gate = upload(gate), d_up = upload(up), d_out(n * sizeof(float));
    llm::cuda::silu_mul(d_gate.as<const float>(), d_up.as<const float>(), n, d_out.as<float>());
    const std::vector<float> got = download<float>(d_out);
    bool same = true;
    double worst = 0;
    for (int64_t i = 0; i < n; ++i) {
      const float want = silu_mul_host(gate[i], up[i]);
      same = same && ((std::isnan(got[i]) && std::isnan(want)) || std::memcmp(&got[i], &want, sizeof(float)) == 0);
      if (i < n_ordinary && cpu[i] != 0.0f) {
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - cpu[i]) / std::fabs(static_cast<double>(cpu[i])));
      }
    }
    CHECK(same);
    CHECK(worst <= 6.9745 * 0x1p-24);
    llm::cuda::silu_mul(d_gate.as<const float>(), d_up.as<const float>(), n, d_gate.as<float>());  // into gate
    const std::vector<float> in_place = download<float>(d_gate);
    CHECK(std::memcmp(in_place.data(), got.data(), got.size() * sizeof(float)) == 0);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "    %s\n", e.what());
    CHECK(false);
  }
}

TEST(cuda_silu_mul_rejects_bad_arguments) {
  float dummy = 0;
  int threw = 0;
  try { llm::cuda::silu_mul(&dummy, &dummy, -1, &dummy); } catch (const std::invalid_argument&) { ++threw; }
  try { llm::cuda::silu_mul(nullptr, &dummy, 4, &dummy); } catch (const std::invalid_argument&) { ++threw; }
  CHECK(threw == 2);
  llm::cuda::silu_mul(nullptr, nullptr, 0, nullptr);  // n == 0: nothing to do, no launch
}
