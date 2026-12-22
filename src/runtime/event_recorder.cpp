// Per-op GPU timing for the benchmark breakdown (DESIGN.md D27).
#include "runtime/event_recorder.h"

#include "runtime/cuda_check.h"

namespace llm {

EventRecorder::~EventRecorder() {
  for (cudaEvent_t e : pool_) cudaEventDestroy(e);  // no throw from a destructor
}

cudaEvent_t EventRecorder::next() {
  if (used_ == pool_.size()) {
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreate(&e));
    pool_.push_back(e);
  }
  return pool_[used_++];
}

void EventRecorder::begin() {
  used_ = 0;
  labels_.clear();
  CUDA_CHECK(cudaEventRecord(next(), 0));
}

void EventRecorder::mark(const char* op, int layer) {
  if (!active()) return;
  CUDA_CHECK(cudaEventRecord(next(), 0));
  labels_.emplace_back(op, layer);
}

std::vector<EventRecorder::Entry> EventRecorder::read() const {
  std::vector<Entry> out;
  if (used_ < 2) return out;
  CUDA_CHECK(cudaEventSynchronize(pool_[used_ - 1]));
  for (size_t i = 1; i < used_; ++i) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, pool_[i - 1], pool_[i]));
    out.push_back({labels_[i - 1].first, labels_[i - 1].second, ms});
  }
  return out;
}

}  // namespace llm
