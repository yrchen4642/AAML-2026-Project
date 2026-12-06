#include "proj_menu.h"

#include "platform_test.h"
#include "menu.h"
#include "lab2_npu.h"

#ifdef TFLM_MODEL_ENABLED
#include <stdint.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "op_profiler.h"
#include "perf.h"
#include "runtime.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

// Branches with the NPU driver also report its own counters.
#if __has_include("npu_api.h")
#include "npu_api.h"
#define PROFILE_HAVE_NPU_STATS 1
#endif

extern void reset_profile_state();  // models/<profile>_profile.cc
#endif

namespace {

#ifdef TFLM_MODEL_ENABLED
// A separate arena so the 't' runner's interpreter is left untouched.
alignas(16) uint8_t profile_arena[TENSOR_ARENA_SIZE];

// Runs one sample with a per-operator profiler attached and prints the table.
void profile_one_sample(void) {
  const unsigned count = (unsigned)model_io_sample_count();
  printf("Sample 0-%u\nsample> ", count - 1);
  fflush(stdout);
  char c;
  do {
    c = uart_getc();
  } while (c == '\n' || c == '\r');
  putchar(c);
  putchar('\n');
  const unsigned sample = (unsigned)(c - '0');
  if (c < '0' || sample >= count) {
    printf("No such sample.\n");
    return;
  }

  // Declared first so it is destroyed last: the interpreter keeps a pointer.
  OpProfiler profiler;
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(tflite::GetModel(g_model), resolver,
                                       profile_arena, sizeof(profile_arena),
                                       nullptr, &profiler);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }

  // The BERT profile fills inputs by call parity (mask first), so reset it.
  reset_profile_state();
  printf("\n========== Running Test Case %u ==========\n", sample);
  model_io_prepare_input(interpreter.input(0), sample);
  model_io_prepare_input(interpreter.input(1), sample);

  profiler.Reset();
#ifdef PROFILE_HAVE_NPU_STATS
  npu_reset_stats();
#endif
  const uint64_t start = perf_get_mcycle64();
  const TfLiteStatus status = interpreter.Invoke();
  const uint64_t cycles = perf_get_mcycle64() - start;
  if (status != kTfLiteOk) {
    printf("Invoke failed.\n");
    return;
  }

  model_io_verify_output(interpreter.output(0), sample);
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
#ifdef PROFILE_HAVE_NPU_STATS
  npu_print_stats();
#endif
  profiler.Print(cycles);
}
#endif  // TFLM_MODEL_ENABLED

const MenuItem kLabItems[] = {
    MENU_ITEM('a', "Basic platform tests", platform_test),
    MENU_ITEM('b', "Lab 2 baseline micro-benchmark", lab2_bench),
    MENU_ITEM('r', "Toggle Lab 2 mode (RUN_AB / LOAD_A+MAC)", lab2_toggle_mode),
#ifdef TFLM_MODEL_ENABLED
    MENU_ITEM('p', "Profile one sample (per-op cycles)", profile_one_sample),
#endif
    MENU_END,
};

const Menu kLabMenu = {
    "Lab 0: Basic Platform Tests",
    "lab0",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }
