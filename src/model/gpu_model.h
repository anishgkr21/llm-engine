// The forward pass on the GPU (DESIGN.md D26 16c).
//
//   llm::WeightFile file = llm::WeightFile::load("weights/model.bin");
//   llm::GpuModel model(file, 2048);           // uploads the weights; file may go away after
//   std::vector<float> logits(vocab);
//   model.forward(prompt, T, 0, logits.data(), false);   // prefill, last row's logits
//   model.forward(&next, 1, T, logits.data(), false);    // one decode step
//
// CpuModel's forward pass (D10) with every op replaced by its verified CUDA op, in the
// same order, with the same trace names. Tokens and logits are HOST arrays; everything
// else lives on the device. All buffers are allocated at construction for max_seq rows
// (D26's table), so forward() allocates nothing. Kernels run on the default stream; the
// only synchronizing calls are the logits download and, when tracing, each trace
// download. Invalid use throws std::invalid_argument before anything is copied, with
// CpuModel's messages; CUDA failures throw std::runtime_error.
#pragma once

#include <cstdint>
#include <vector>

#include "model/config.h"
#include "model/gpu_weights.h"
#include "model/language_model.h"
#include "model/weights.h"
#include "runtime/device_buffer.h"
#include "runtime/device_kv_cache.h"
#include "runtime/event_recorder.h"

namespace llm {

class GpuModel : public LanguageModel {
 public:
  static constexpr int kMaxSeq = 2048;       // the attention kernel's shared-memory limit (D25 15)
  static constexpr int kMaxLogitRows = 256;  // all-positions logits buffer (D26)

  // Uploads file's weights to the current device. 1 <= max_seq <= kMaxSeq.
  GpuModel(const WeightFile& file, int max_seq);

  const ModelConfig& config() const override { return config_; }
  const DeviceKVCache& cache() const { return cache_; }
  int max_seq() const override { return cache_.max_seq(); }
  void reset() override { cache_.clear(); }  // start a new sequence

  // As CpuModel::forward. tokens and logits are host arrays. With all_positions and
  // logits, T must be at most kMaxLogitRows.
  void forward(const int32_t* tokens, int T, int start_pos, float* logits, bool all_positions,
               const TraceFn& trace = nullptr) override;

  // Per-op timing for the benchmarks (D27): with a recorder attached, forward() records
  // a start event and one event after each op (run_layer and run_head record nothing).
  // nullptr detaches. The computation is the same with or without one.
  void set_recorder(EventRecorder* recorder) { rec_ = recorder; }

  // ---- Pieces of forward(), for the isolated-mode tests (D13). Host arrays in and out.

  // One decoder layer, in place on host x: [T, dim]. Writes this layer's K/V into the
  // cache but does not advance it. Requires start_pos == cache().length().
  void run_layer(int layer, float* x, int T, int start_pos, const TraceFn& trace = nullptr);

  // Final RMSNorm and lm_head for host rows x: [T, dim] -> host logits: [T, vocab].
  // T <= kMaxLogitRows.
  void run_head(const float* x, int T, float* logits, const TraceFn& trace = nullptr);

 private:
  void layer(int i, float* x, int T, int start_pos, const TraceFn& trace);  // x on the device
  void head(const float* x, int T, float* logits, const TraceFn& trace);    // x on the device
  void emit(const TraceFn& trace, const char* name, const float* device, int rows, int cols);
  void mark(const char* op, int layer) {
    if (recording_) rec_->mark(op, layer);
  }

  ModelConfig config_;
  DeviceWeights weights_;
  const ModelWeights& w() const { return weights_.weights().device; }
  DeviceKVCache cache_;
  std::vector<float> inv_freq_;  // [head_dim / 2], host
  // Device scratch for max_seq rows: x and h [R, dim], q and att [R, q_dim], k and v
  // [R, kv_dim], gate and up [R, hidden_dim], the RoPE table cos and sin [R, head_dim],
  // token ids [R], logits [kMaxLogitRows, vocab].
  DeviceBuffer x_, h_, q_, att_, k_, v_, gate_, up_, cos_, sin_, tokens_, logits_;
  std::vector<float> host_;  // trace downloads
  EventRecorder* rec_ = nullptr;
  bool recording_ = false;  // inside forward() with a recorder attached
};

}  // namespace llm
