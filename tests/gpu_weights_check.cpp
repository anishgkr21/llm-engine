// Test helper: upload a model.bin to the GPU and check the copy (DESIGN.md D22).
// Driven by tests/python/test_gpu_weights.py. Built only with -DLLM_CUDA=ON.
//
//   gpu_weights_check model.bin [--device I] [--corrupt-byte N]
//
// Checks; the first three run no kernel of ours:
//   - the device base is 256-byte aligned;
//   - every pointer in GpuWeights sits at the same offset from the device base as
//     the matching ModelWeights pointer from the host base;
//   - readback: the whole device copy, read back in 64 MiB chunks, equals the host
//     buffer byte for byte;
//   - embed check: llm::cuda::embed on the uploaded table returns exactly the rows
//     llm::cpu::embed returns from the host table, for fixed ids at both ends of the
//     vocabulary and in the middle (run before any --corrupt-byte).
// --corrupt-byte N flips byte N of the device copy after the upload, so the readback
// must then report exactly that byte: a check that the comparison can fail.
// Prints "key: value" lines ending with "result: ok" or "result: FAILED".
// Exit status: 0 ok, 1 a check failed or an error, 2 bad arguments.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "kernels/cpu_ops.h"
#include "kernels/cuda_ops.h"
#include "model/gpu_weights.h"
#include "model/weights.h"
#include "runtime/cuda_check.h"
#include "runtime/device_buffer.h"

namespace {

[[noreturn]] void usage(const char* msg) {
  std::fprintf(stderr, "error: %s\nusage: gpu_weights_check model.bin [--device I] [--corrupt-byte N]\n", msg);
  std::exit(2);
}

// Every pointer field of ModelWeights, with a name for messages.
std::vector<std::pair<std::string, const float*>> pointer_fields(const llm::ModelWeights& w) {
  std::vector<std::pair<std::string, const float*>> out = {{"embed", w.embed}};
  for (size_t i = 0; i < w.layers.size(); ++i) {
    const llm::LayerWeights& l = w.layers[i];
    const std::string p = "layers[" + std::to_string(i) + "].";
    out.insert(out.end(), {{p + "attn_norm", l.attn_norm}, {p + "wq", l.wq}, {p + "wk", l.wk},
                           {p + "wv", l.wv}, {p + "wo", l.wo}, {p + "ffn_norm", l.ffn_norm},
                           {p + "w_gate", l.w_gate}, {p + "w_up", l.w_up}, {p + "w_down", l.w_down}});
  }
  out.insert(out.end(), {{"final_norm", w.final_norm}, {"lm_head", w.lm_head}});
  return out;
}

std::string hex_byte(uint8_t b) {
  char buf[8];
  std::snprintf(buf, sizeof buf, "0x%02x", b);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) usage("missing model.bin");
  const std::string path = argv[1];
  int device = 0;
  long long corrupt = -1;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (a == "--corrupt-byte" && i + 1 < argc) {
      corrupt = std::atoll(argv[++i]);
      if (corrupt < 0) usage("--corrupt-byte must be >= 0");
    } else {
      usage(("unknown argument " + a).c_str());
    }
  }

  bool ok = true;
  try {
    CUDA_CHECK(cudaSetDevice(device));
    const llm::WeightFile file = llm::WeightFile::load(path);
    const uint64_t size = file.data_size();
    if (corrupt >= 0 && static_cast<uint64_t>(corrupt) >= size) usage("--corrupt-byte is past the data section");
    std::printf("file: %s\n", path.c_str());
    std::printf("device: %d\n", device);
    std::printf("tensors: %zu\n", file.tensors().size());
    std::printf("data bytes: %llu\n", static_cast<unsigned long long>(size));

    const llm::DeviceWeights gpu(file);
    const double secs = gpu.upload_seconds();
    std::printf("upload: %llu bytes in %.3f s (%.2f GB/s), cudaMemcpy from pageable memory in %llu-byte chunks\n",
                static_cast<unsigned long long>(size), secs, secs > 0 ? size / secs / 1e9 : 0.0,
                static_cast<unsigned long long>(llm::DeviceWeights::kUploadChunk));

    const uint8_t* dbase = gpu.data();
    const bool aligned = reinterpret_cast<std::uintptr_t>(dbase) % 256 == 0;
    std::printf("device base aligned to 256 bytes: %s\n", aligned ? "yes" : "NO");
    ok = ok && aligned;

    // Offsets: device pointer - device base must equal host pointer - host base.
    const auto host = pointer_fields(file.weights());
    const auto dev = pointer_fields(gpu.weights().device);
    std::string bad_field;
    for (size_t i = 0; i < host.size(); ++i) {
      const auto h = reinterpret_cast<const uint8_t*>(host[i].second) - file.data();
      const auto d = reinterpret_cast<const uint8_t*>(dev[i].second) - dbase;
      if (h != d && bad_field.empty()) bad_field = host[i].first;
    }
    if (bad_field.empty()) {
      std::printf("pointer offsets: ok (%zu pointers)\n", host.size());
    } else {
      std::printf("pointer offsets: FAILED, first at %s\n", bad_field.c_str());
      ok = false;
    }

    // Embedding lookup from the uploaded table vs the CPU op on the host table.
    {
      const int vocab = file.config().vocab_size, dim = file.config().dim;
      const std::vector<int32_t> ids = {0, 1, 2, vocab / 2, vocab - 2, vocab - 1, 0};  // 0 twice
      const int T = static_cast<int>(ids.size());
      const size_t out_floats = static_cast<size_t>(T) * dim;
      std::vector<float> want(out_floats), got(out_floats);
      llm::cpu::embed(file.weights().embed, vocab, dim, ids.data(), T, want.data());
      llm::cpu::check_embed_tokens(ids.data(), T, vocab);
      llm::DeviceBuffer d_ids(ids.size() * sizeof(int32_t));
      llm::DeviceBuffer d_out(out_floats * sizeof(float));
      CUDA_CHECK(cudaMemcpy(d_ids.get(), ids.data(), d_ids.size(), cudaMemcpyHostToDevice));
      llm::cuda::embed(gpu.weights().device.embed, vocab, dim, d_ids.as<const int32_t>(), T, d_out.as<float>());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(got.data(), d_out.get(), d_out.size(), cudaMemcpyDeviceToHost));
      size_t bad = 0;
      for (size_t i = 0; i < out_floats; ++i) bad += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
      if (bad == 0) {
        std::printf("embed check: %d tokens x %d floats, bit-identical to the CPU lookup\n", T, dim);
      } else {
        std::printf("embed check: FAILED, %zu of %zu floats differ from the CPU lookup\n", bad, out_floats);
        ok = false;
      }
    }

    if (corrupt >= 0) {
      const uint8_t was = file.data()[corrupt];
      const uint8_t now = static_cast<uint8_t>(~was);
      CUDA_CHECK(cudaMemcpy(const_cast<uint8_t*>(dbase) + corrupt, &now, 1, cudaMemcpyHostToDevice));
      std::printf("corrupted byte: %lld (host %s, device now %s)\n", corrupt, hex_byte(was).c_str(),
                  hex_byte(now).c_str());
    }

    // Readback, chunk by chunk, compared with the host buffer.
    std::vector<uint8_t> chunk(static_cast<size_t>(std::min<uint64_t>(llm::DeviceWeights::kUploadChunk, size)));
    uint64_t differ = 0, first = 0;
    uint8_t first_host = 0, first_dev = 0;
    for (uint64_t off = 0; off < size; off += llm::DeviceWeights::kUploadChunk) {
      const size_t n = static_cast<size_t>(std::min(llm::DeviceWeights::kUploadChunk, size - off));
      CUDA_CHECK(cudaMemcpy(chunk.data(), dbase + off, n, cudaMemcpyDeviceToHost));
      const uint8_t* h = file.data() + off;
      if (std::memcmp(chunk.data(), h, n) == 0) continue;
      for (size_t i = 0; i < n; ++i) {
        if (chunk[i] == h[i]) continue;
        if (differ == 0) {
          first = off + i;
          first_host = h[i];
          first_dev = chunk[i];
        }
        ++differ;
      }
    }
    if (differ == 0) {
      std::printf("readback: identical (%llu bytes)\n", static_cast<unsigned long long>(size));
    } else {
      std::printf("readback: %llu byte(s) differ, first at byte %llu (host %s, device %s)\n",
                  static_cast<unsigned long long>(differ), static_cast<unsigned long long>(first),
                  hex_byte(first_host).c_str(), hex_byte(first_dev).c_str());
      ok = false;
    }
  } catch (const std::exception& e) {
    std::printf("error: %s\n", e.what());
    ok = false;
  }
  std::printf("result: %s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
