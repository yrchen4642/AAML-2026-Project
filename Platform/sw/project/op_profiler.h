// Per-operator cycle profiler for one Invoke() (from Lab 2's Lab2CycleProfiler).
#ifndef PLATFORM_SW_PROJECT_OP_PROFILER_H_
#define PLATFORM_SW_PROJECT_OP_PROFILER_H_

#ifdef TFLM_MODEL_ENABLED
#include <stdint.h>

#include "tensorflow/lite/micro/micro_profiler_interface.h"

// Records the mcycle cost of every operator of one Invoke().
// Keep it on the stack: a static object needs __dso_handle.
class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;
  void Reset() {
    count_ = 0;
    dropped_ = 0;
  }
  // Per-operator table, totals per operator type, and a coverage line.
  void Print(uint64_t invoke_cycles) const;

 private:
  static constexpr int kMaxEvents = 512;  // BERT-Medium runs 358 operators
  const char* tags_[kMaxEvents];
  uint64_t start_[kMaxEvents];
  uint64_t cycles_[kMaxEvents];
  int count_ = 0;
  int dropped_ = 0;  // events that did not fit
};
#endif  // TFLM_MODEL_ENABLED

#endif  // PLATFORM_SW_PROJECT_OP_PROFILER_H_
