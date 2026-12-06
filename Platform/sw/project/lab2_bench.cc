// Micro-benchmark of the Lab 2 baseline at BERT's dot-product lengths (3a).
//
// For each K it checks the NPU dot product against the CPU, then reports the
// cycles per output of:
//   api     hw_simd_mac as Lab 2 wrote it: clean x + clean w + CFG + RUN_AB
//   run_ab  RUN_AB only (CFG and cleans hoisted out of the loop)
//   mac     LOAD_A once per row, MAC per output (A-slot reuse)
//   fc0/fc1 npu_fc_int8 end to end (bias + requant on the CPU), mode 0 / 1
//   sw      the reference C loop, one output at a time
// BERT: K=512 (Q/K/V/O, FFN1), K=2048 (FFN2), K=64 (QK^T), K=125 (P.V).
#include <stdio.h>
#include <string.h>

#include "cbo.h"
#include "cfu.h"
#include "lab2_npu.h"
#include "npu_api.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {

constexpr int kMaxK = 2048;
constexpr int kRows = 64;  // weight rows = outputs per input row
constexpr int kVecs = 4;   // input rows

alignas(16) int8_t g_x[kVecs * kMaxK + 64];
alignas(16) int8_t g_w[kRows * kMaxK + 64];
alignas(16) int32_t g_bias[kRows];
alignas(16) int8_t g_out[kVecs * kRows];
volatile int32_t g_sink;

uint32_t g_rng = 12345;
int8_t rnd8() {
  g_rng = g_rng * 1103515245u + 12345u;
  return (int8_t)(g_rng >> 16);
}

int32_t cpu_dot(const int8_t* x, const int8_t* w, int32_t off, int K) {
  int32_t s = 0;
  for (int k = 0; k < K; ++k) s += (x[k] + off) * w[k];
  return s;
}

// Correctness: offsets at the ends of the int8 zero-point range, odd
// alignment, every K. Returns the number of mismatches.
int check(int K) {
  static const int32_t kOffs[] = {128, -127, 0, 37};
  int bad = 0;
  for (int t = 0; t < 4; ++t) {
    for (int mis = 0; mis < 2; ++mis) {
      const int8_t* x = g_x + mis * 1;
      const int8_t* w = g_w + mis * 3 + t * kMaxK;
      lab2_clean_range(g_x, sizeof(g_x));
      const int32_t hw = lab2_dot(x, w, kOffs[t], K);
      const int32_t sw = cpu_dot(x, w, kOffs[t], K);
      if (hw != sw) {
        if (bad < 4)
          printf("  MISMATCH K=%d off=%ld mis=%d hw=%ld sw=%ld\n", K,
                 (long)kOffs[t], mis, (long)hw, (long)sw);
        ++bad;
      }
    }
  }
  return bad;
}

uint32_t per_output(uint64_t cycles, int outputs) {
  return (uint32_t)(cycles / (uint64_t)outputs);
}

void bench_k(int K) {
  const int bad = check(K);
  const int32_t off = 5;
  const int outputs = kVecs * kRows;
  uint64_t t0;

  // api: Lab 2's hw_simd_mac, one call per output (cleans both operands).
  t0 = perf_get_mcycle64();
  for (int v = 0; v < kVecs; ++v)
    for (int m = 0; m < kRows; ++m) {
      const int8_t* x = g_x + v * K;
      const int8_t* w = g_w + m * K;
      lab2_clean_range(x, K);
      lab2_clean_range(w, K);
      g_sink = lab2_dot(x, w, off, K);
    }
  const uint32_t api = per_output(perf_get_mcycle64() - t0, outputs);

  // run_ab: the same NPU work without the per-call cleans.
  lab2_clean_range(g_x, sizeof(g_x));
  t0 = perf_get_mcycle64();
  for (int v = 0; v < kVecs; ++v)
    for (int m = 0; m < kRows; ++m)
      g_sink = lab2_dot(g_x + v * K, g_w + m * K, off, K);
  const uint32_t run_ab = per_output(perf_get_mcycle64() - t0, outputs);

  // fc0 / fc1: the driver used by the FC kernel, with bias and requant.
  NpuQuant q = {0, off, -3, 1300000000, -8, -128, 127};
  uint32_t fc[2];
  for (int mode = 0; mode < 2; ++mode) {
    lab2_mode = mode;
    t0 = perf_get_mcycle64();
    npu_fc_int8(g_x, g_w, g_bias, g_out, kVecs, K, kRows, q);
    fc[mode] = per_output(perf_get_mcycle64() - t0, outputs);
  }
  lab2_mode = 0;

  // Check fc output against the reference math for one row.
  int fc_bad = 0;
  for (int m = 0; m < kRows; ++m) {
    int32_t acc = cpu_dot(g_x + (kVecs - 1) * K, g_w + m * K, off, K) + g_bias[m];
    acc = tflite::MultiplyByQuantizedMultiplier(acc, q.output_multiplier,
                                                q.output_shift) + q.output_offset;
    acc = acc < -128 ? -128 : (acc > 127 ? 127 : acc);
    if (g_out[(kVecs - 1) * kRows + m] != (int8_t)acc) ++fc_bad;
  }

  // sw: the reference loop for 8 outputs.
  t0 = perf_get_mcycle64();
  for (int m = 0; m < 8; ++m) g_sink = cpu_dot(g_x, g_w + m * K, off, K);
  const uint32_t sw = per_output(perf_get_mcycle64() - t0, 8);

  // mac per output = fc1 minus requant; report the raw MAC path too.
  lab2_mode = 1;
  t0 = perf_get_mcycle64();
  npu_fc_int8(g_x, g_w, nullptr, g_out, kVecs, K, kRows, q);
  const uint32_t mac = per_output(perf_get_mcycle64() - t0, outputs);
  lab2_mode = 0;

  printf("  K=%-5d api %6lu  run_ab %6lu  fc0 %6lu  fc1 %6lu  mac+rq %6lu  sw %7lu"
         "  check %s/%s\n",
         K, (unsigned long)api, (unsigned long)run_ab, (unsigned long)fc[0],
         (unsigned long)fc[1], (unsigned long)mac, (unsigned long)sw,
         bad ? "FAIL" : "ok", fc_bad ? "FAIL" : "ok");
}

}  // namespace

void lab2_bench(void) {
  for (size_t i = 0; i < sizeof(g_x); ++i) g_x[i] = rnd8();
  for (size_t i = 0; i < sizeof(g_w); ++i) g_w[i] = rnd8();
  for (int i = 0; i < kRows; ++i) g_bias[i] = (int32_t)(rnd8()) * 100;
  // Weights are read-only in the model; write them back once here.
  lab2_clean_range(g_w, sizeof(g_w));

  printf("\n[BENCH] Lab 2 baseline, cycles per output (%d rows x %d outputs)\n",
         kVecs, kRows);
  static const int kKs[] = {64, 125, 512, 1024, 2048};
  for (int K : kKs) bench_k(K);
  npu_print_stats();
  printf("[BENCH] done\n");
}
