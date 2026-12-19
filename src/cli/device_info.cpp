// llm_device_info: report every visible CUDA device and run the launch check (DESIGN.md D21).
//
//   llm_device_info [--out build/reports/cuda_device.txt]
//
// Prints the report and, with --out, also writes it to that file, even when a check
// fails. Exit status: 0 if every device was queried and passed the launch check, 1 if
// anything failed (including no GPU or no driver), 2 for bad arguments.
// tests/python/test_cuda_device.py parses this output: keep the "key: value" lines stable.
// A device line holds exactly one ": ", so keys and values must not contain one.
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "runtime/device.h"

namespace {

std::string version_str(int v) {  // 12040 -> "12.4"
  return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

std::string bytes_str(std::size_t b) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%zu bytes (%.1f MiB)", b, b / (1024.0 * 1024.0));
  return buf;
}

std::string kib_str(std::size_t b) {  // for sizes well under 1 MiB, e.g. shared memory
  char buf[64];
  std::snprintf(buf, sizeof buf, "%zu bytes (%.1f KiB)", b, b / 1024.0);
  return buf;
}

// The launch check: n threads, so the last of the 256-thread blocks is only partly used.
constexpr int kLaunchThreads = 100000;

bool report_device(int index, std::vector<std::string>& out) {
  const llm::DeviceInfo d = llm::query_device(index);
  char peak[64];
  std::snprintf(peak, sizeof peak, "%.1f GB/s", d.peak_bandwidth_gbs());
  out.push_back("device " + std::to_string(index) + ":");
  out.push_back("  name: " + d.name);
  out.push_back("  pci bus id: " + d.pci_bus_id);
  out.push_back("  compute capability: " + std::to_string(d.cc_major) + "." + std::to_string(d.cc_minor));
  out.push_back("  sm count: " + std::to_string(d.sm_count));
  out.push_back("  warp size: " + std::to_string(d.warp_size));
  out.push_back("  max threads per block: " + std::to_string(d.max_threads_per_block));
  out.push_back("  total global memory: " + bytes_str(d.total_global_mem));
  out.push_back("  cudaMemGetInfo free: " + bytes_str(d.mem_info_free));
  out.push_back("  cudaMemGetInfo total: " + bytes_str(d.mem_info_total));
  out.push_back("  l2 cache: " + bytes_str(static_cast<std::size_t>(d.l2_cache_bytes)));
  out.push_back("  shared memory per block: " + kib_str(d.shared_mem_per_block));
  out.push_back("  shared memory per block (opt-in max): " + kib_str(d.shared_mem_per_block_optin));
  out.push_back("  shared memory per sm: " + kib_str(d.shared_mem_per_sm));
  out.push_back("  memory clock: " + std::to_string(d.memory_clock_khz) + " kHz");
  out.push_back("  memory bus width: " + std::to_string(d.memory_bus_width_bits) + " bits");
  out.push_back(std::string("  peak dram bandwidth (computed as 2 x clock x bus width, not measured): ") + peak);
  out.push_back("  cuda driver supports: " + version_str(d.driver_version));
  out.push_back("  cuda runtime: " + version_str(d.runtime_version));

  const std::vector<int> got = llm::launch_check(kLaunchThreads);
  std::size_t bad = 0;
  std::string first;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != static_cast<int>(i)) {
      if (bad == 0) first = "index " + std::to_string(i) + " holds " + std::to_string(got[i]);
      ++bad;
    }
  }
  const std::string what = "  launch check (" + std::to_string(kLaunchThreads) + " threads, blocks of 256): ";
  if (bad == 0) {
    out.push_back(what + "passed");
    return true;
  }
  out.push_back(what + "FAILED, " + std::to_string(bad) + " wrong values, first at " + first);
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else {
      std::fprintf(stderr, "usage: llm_device_info [--out FILE]\n");
      return 2;
    }
  }

  std::vector<std::string> lines;
  lines.push_back(std::string("build: nvcc ") + llm::nvcc_version() + ", CMAKE_CUDA_ARCHITECTURES " +
                  llm::compiled_cuda_architectures());
  bool ok = true;
  try {
    const int n = llm::device_count();
    lines.push_back("devices: " + std::to_string(n));
    if (n == 0) ok = false;
    for (int i = 0; i < n; ++i) ok = report_device(i, lines) && ok;
  } catch (const std::exception& e) {
    lines.push_back(std::string("error: ") + e.what());
    ok = false;
  }
  lines.push_back(std::string("result: ") + (ok ? "ok" : "FAILED"));

  for (const std::string& l : lines) std::printf("%s\n", l.c_str());
  if (!out_path.empty()) {
    std::ofstream f(out_path);
    for (const std::string& l : lines) f << l << "\n";
    if (!f) {
      std::fprintf(stderr, "error: could not write %s\n", out_path.c_str());
      return 1;
    }
  }
  return ok ? 0 : 1;
}
