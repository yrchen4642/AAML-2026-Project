// Per-operator cycle profiler (from Lab 2's Lab2CycleProfiler).
//
// Output format (parsed by project_tests/board/run_board.py):
//   [PROFILE] per operator (cycles, share of Invoke)
//     #12  FULLY_CONNECTED  123456789   2.3%
//   [PROFILE] per operator type (calls, cycles, share of Invoke)
//     FULLY_CONNECTED   50  2700000000  42.2%
//   [PROFILE] 358 operators, sum ... of Invoke ... = 999 permille
//
// All divisions are done in uint64: a BERT Invoke is ~5e10 cycles, which
// overflows 32 bits (Lab 2's version truncated it to 32 bits first).
#include "op_profiler.h"

#include <stdio.h>
#include <string.h>

#include "perf.h"

#ifdef TFLM_MODEL_ENABLED
namespace {

// Prints " <cycles>  <share>%" with one decimal, then a newline.
void print_share(uint64_t cycles, uint64_t total) {
  const uint64_t permille = total ? cycles * 1000 / total : 0;
  putchar(' ');
  perf_print_cycles(cycles);
  printf("  %u.%u%%\n", (unsigned)(permille / 10), (unsigned)(permille % 10));
}

}  // namespace

uint32_t OpProfiler::BeginEvent(const char* tag) {
  if (count_ >= kMaxEvents) {
    ++dropped_;
    return kMaxEvents;
  }
  tags_[count_] = tag;
  cycles_[count_] = 0;
  start_[count_] = perf_get_mcycle64();
  return (uint32_t)count_++;
}

void OpProfiler::EndEvent(uint32_t event_handle) {
  const uint64_t now = perf_get_mcycle64();
  if (event_handle < (uint32_t)kMaxEvents)
    cycles_[event_handle] = now - start_[event_handle];
}

void OpProfiler::Print(uint64_t invoke_cycles) const {
  printf("\n[PROFILE] per operator (cycles, share of Invoke)\n");
  uint64_t sum = 0;
  for (int i = 0; i < count_; ++i) {
    printf("  #%-3d %-22s", i, tags_[i]);
    print_share(cycles_[i], invoke_cycles);
    sum += cycles_[i];
  }

  // Totals per operator type, in order of first appearance.
  static constexpr int kMaxTypes = 32;
  const char* names[kMaxTypes];
  uint64_t sums[kMaxTypes];
  int calls[kMaxTypes];
  int types = 0;
  for (int i = 0; i < count_; ++i) {
    int t = 0;
    while (t < types && strcmp(names[t], tags_[i]) != 0) ++t;
    if (t == types) {
      if (types == kMaxTypes) continue;  // more types than slots: skip
      names[types] = tags_[i];
      sums[types] = 0;
      calls[types] = 0;
      ++types;
    }
    sums[t] += cycles_[i];
    ++calls[t];
  }
  printf("[PROFILE] per operator type (calls, cycles, share of Invoke)\n");
  for (int t = 0; t < types; ++t) {
    printf("  %-22s %4d", names[t], calls[t]);
    print_share(sums[t], invoke_cycles);
  }

  // Coverage: the operators should account for almost all of Invoke.
  printf("[PROFILE] %d operators", count_);
  if (dropped_) printf(" (%d dropped, raise kMaxEvents)", dropped_);
  printf(", sum ");
  perf_print_cycles(sum);
  printf(" of Invoke ");
  perf_print_cycles(invoke_cycles);
  printf(" = %u permille\n",
         (unsigned)(invoke_cycles ? sum * 1000 / invoke_cycles : 0));
}
#endif  // TFLM_MODEL_ENABLED
