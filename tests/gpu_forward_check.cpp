// Test helper for tests/python/test_gpu_forward.py (DESIGN.md D26 16c): runs llm::GpuModel
// on a model.bin and checks decode = prefill bit for bit. Run under compute-sanitizer by
// the Python test, so every kernel is also checked for out-of-bounds accesses in the
// context of a whole forward pass.
//
//   gpu_forward_check MODEL.bin [T]
//
// With ids t*7 + 1 mod vocab for t < T (default 12):
//   1. one forward over all T tokens, all-positions logits ("full");
//   2. prefill T-4 tokens, then 4 single-token steps: each step's logits equal full's row;
//   3. from an empty cache, every token alone in turn: each equals full's row;
//   4. the full run again with an EventRecorder attached (D27): the same bits, and one
//      timing entry per op (2 + 16 per layer + 3), every gap >= 0.
// Prints a line per check and "result: ok", or "result: FAIL" and exits 1.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/gpu_model.h"
#include "model/weights.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: gpu_forward_check MODEL.bin [T]\n");
    return 2;
  }
  try {
    const int T = argc > 2 ? std::atoi(argv[2]) : 12;
    if (T < 5) throw std::invalid_argument("T must be at least 5");
    std::vector<float> full;
    int vocab = 0;
    bool ok = true;
    {
      const llm::WeightFile file = llm::WeightFile::load(argv[1]);
      vocab = file.config().vocab_size;
      llm::GpuModel model(file, 64);
      std::vector<int32_t> ids(T);
      for (int t = 0; t < T; ++t) ids[t] = static_cast<int32_t>((7 * t + 1) % vocab);
      full.resize(static_cast<size_t>(T) * vocab);
      model.forward(ids.data(), T, 0, full.data(), true);
      auto same_row = [&](const std::vector<float>& row, int pos) {
        return std::memcmp(row.data(), full.data() + static_cast<size_t>(pos) * vocab, vocab * sizeof(float)) == 0;
      };
      std::vector<float> row(vocab);

      model.reset();
      const int k = 4;
      model.forward(ids.data(), T - k, 0, row.data(), false);
      bool prefill_ok = same_row(row, T - k - 1);
      for (int pos = T - k; pos < T; ++pos) {
        model.forward(&ids[pos], 1, pos, row.data(), false);
        prefill_ok = prefill_ok && same_row(row, pos);
      }
      std::printf("prefill %d + %d decode steps: %s\n", T - k, k, prefill_ok ? "bit-identical to the full run" : "DIFFERENT");

      model.reset();
      bool single_ok = true;
      for (int pos = 0; pos < T; ++pos) {
        model.forward(&ids[pos], 1, pos, row.data(), false);
        single_ok = single_ok && same_row(row, pos);
      }
      std::printf("%d single-token steps from position 0: %s\n", T, single_ok ? "bit-identical to the full run" : "DIFFERENT");
      std::printf("cache length: %d\n", model.cache().length());
      const int length = model.cache().length();

      llm::EventRecorder rec;
      model.reset();
      model.set_recorder(&rec);
      std::vector<float> timed(full.size());
      model.forward(ids.data(), T, 0, timed.data(), true);
      model.set_recorder(nullptr);
      const std::vector<llm::EventRecorder::Entry> entries = rec.read();
      bool gaps_ok = true;
      for (const auto& e : entries) gaps_ok = gaps_ok && e.ms >= 0.0f;
      const size_t want_entries = 2 + 16 * static_cast<size_t>(file.config().n_layers) + 3;
      const bool rec_ok = std::memcmp(timed.data(), full.data(), full.size() * sizeof(float)) == 0 &&
                          entries.size() == want_entries && gaps_ok && entries.front().op == "tokens_h2d" &&
                          entries.back().op == "logits_d2h";
      std::printf("with an event recorder: %s, %zu timing entries (want %zu)\n",
                  rec_ok ? "bit-identical to the full run" : "DIFFERENT", entries.size(), want_entries);
      ok = prefill_ok && single_ok && length == T && rec_ok;
    }
    std::printf("result: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    std::printf("result: FAIL\n");
    return 1;
  }
}
