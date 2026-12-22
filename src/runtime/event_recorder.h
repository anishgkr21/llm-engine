// Per-op GPU timing for the benchmark breakdown (DESIGN.md D27).
//
//   llm::EventRecorder rec;
//   model.set_recorder(&rec);
//   model.forward(...);                       // records one event at the start, one after each op
//   for (const auto& e : rec.read()) ...      // e.op, e.layer, e.ms (gap since the previous event)
//
// The gaps sum to the time from the first event to the last. A gap includes any time the
// GPU sat idle waiting for the next launch, which is the launch overhead the breakdown is
// meant to show. Events are created on first use and reused, so after a warmup step a
// timed step creates none. Uses the default stream. Not thread-safe.
#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace llm {

class EventRecorder {
 public:
  struct Entry {
    std::string op;
    int layer;  // -1 outside the decoder layers
    float ms;   // since the previous event
  };

  EventRecorder() = default;
  ~EventRecorder();
  EventRecorder(const EventRecorder&) = delete;
  EventRecorder& operator=(const EventRecorder&) = delete;

  void begin();                          // forget earlier marks; record the start event
  void mark(const char* op, int layer);  // record an event after the op just launched
  bool active() const { return used_ > 0; }
  // Waits for the last event; returns one entry per mark, in order.
  std::vector<Entry> read() const;

 private:
  cudaEvent_t next();
  std::vector<cudaEvent_t> pool_;
  size_t used_ = 0;
  std::vector<std::pair<std::string, int>> labels_;
};

}  // namespace llm
