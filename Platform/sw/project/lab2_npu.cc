// =============================================================================
// lab2_npu.cc: the Lab 2 baseline (SIMD MAC + AXI burst) behind npu_api.h
// =============================================================================
// Runs on the Lab 2 bitstream (lab2/Platform/build/out.bit, 50 MHz), whose
// platform matches this template except for the NPU. Only Lab 2's Part 1
// commands are used: CFG, LOAD_A, MAC, RUN_AB, STATUS (no W buffer, no
// hardware requant). Requant, bias and offsets stay on the CPU.
//
// Lab 2 NPU.v computes sum_k (A_slot[k] + off) * B[k], with the offset on the
// operand that is loaded first (ptr1 -> A slot). So the vector row goes first
// with b_offset, and the matrix-side offset is added on the CPU:
//   sum (a + ao)(x + bo) = sum a(x + bo) + ao * sum (x + bo)
// =============================================================================
#include "lab2_npu.h"

#include <stdio.h>

#include "cbo.h"
#include "cfu.h"
#include "npu_api.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

// Lab 2 NPU.v CUSTOM-0 commands (funct3 / funct7 must be literal tokens).
#define LAB2_CFG 0
#define LAB2_LOAD_A 1
#define LAB2_MAC 2
#define LAB2_RUN_AB 3
#define LAB2_STATUS 4

int lab2_mode = 0;
NpuStats npu_stats;

namespace {

constexpr int kMaxChunk = 1024;  // NPU operand buffer: 1024 bytes
constexpr int kSlots = 4;        // A slots
constexpr uintptr_t kLine = 32;  // D-cache line (dcache_pro.v)

// The NPU keeps N / offset / acc-keep from the last CFG, so an unchanged CFG
// is skipped. CFG also clears the sticky error; after an error it is forced.
struct CfgState {
  bool valid;
  uint32_t n;
  int32_t off;
  bool keep;
} g_cfg = {false, 0, 0, false};

inline void cfg(uint32_t n, int32_t off, bool keep) {
  if (g_cfg.valid && g_cfg.n == n && g_cfg.off == off && g_cfg.keep == keep)
    return;
  if (keep)
    cfu_raw_op(LAB2_CFG, 1, n, off);
  else
    cfu_raw_op(LAB2_CFG, 0, n, off);
  g_cfg.valid = true;
  g_cfg.n = n;
  g_cfg.off = off;
  g_cfg.keep = keep;
}

inline int chunk_len(int K, int c) {
  const int rest = K - c * kMaxChunk;
  return rest > kMaxChunk ? kMaxChunk : rest;
}

// Mode 1: x stays in A slots 0..nchunks-1; each output reads only w.
inline int32_t dot_from_slots(const int8_t* w, int32_t off, int K) {
  const int nchunks = (K + kMaxChunk - 1) / kMaxChunk;
  int32_t acc = 0;
  for (int c = 0; c < nchunks; ++c) {
    cfg(chunk_len(K, c), off, c > 0);
    acc = (int32_t)cfu_raw_op(LAB2_MAC, 0, w + c * kMaxChunk, c);
  }
  npu_stats.dots++;
  return acc;
}

void load_slots(const int8_t* x, int32_t off, int K) {
  const int nchunks = (K + kMaxChunk - 1) / kMaxChunk;
  for (int c = 0; c < nchunks; ++c) {
    cfg(chunk_len(K, c), off, c > 0);  // LOAD_A reads N bytes
    cfu_raw_op(LAB2_LOAD_A, 0, x + c * kMaxChunk, c);
  }
}

inline int8_t requantize(int32_t acc, const NpuQuant& q) {
  int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, q.output_multiplier,
                                                    q.output_shift);
  v += q.output_offset;
  if (v < q.act_min) v = q.act_min;
  if (v > q.act_max) v = q.act_max;
  return (int8_t)v;
}

// out[v * M + m] = requant(sum_k (A[m][k] + ao) * (B[v][k] + bo) + bias[m])
bool matrix_times_vectors(const int8_t* A, bool clean_A, const int32_t* bias,
                          int M, int K, const int8_t* B, int nvec, int8_t* out,
                          const NpuQuant& q) {
  if (K <= 0 || K > kSlots * kMaxChunk) return false;
  if (q.b_offset < -256 || q.b_offset > 255) return false;  // 9-bit offset
  // B (activations) was just written by the CPU. A is the read-only FC
  // filter (never in the D-cache as dirty) or, for BMM, an activation.
  lab2_clean_range(B, (uint32_t)(nvec * K));
  if (clean_A) lab2_clean_range(A, (uint32_t)(M * K));

  const int32_t bo = q.b_offset;
  const int32_t ao = q.a_offset;
  for (int v = 0; v < nvec; ++v) {
    const int8_t* x = B + v * K;
    int32_t vterm = 0;
    if (ao != 0) {
      int32_t s = 0;
      for (int k = 0; k < K; ++k) s += x[k];
      vterm = ao * (s + K * bo);
    }
    int8_t* o = out + v * M;
    if (lab2_mode == 1) {
      load_slots(x, bo, K);
      for (int m = 0; m < M; ++m) {
        int32_t acc = dot_from_slots(A + m * K, bo, K) + vterm;
        if (bias) acc += bias[m];
        o[m] = requantize(acc, q);
      }
    } else {
      for (int m = 0; m < M; ++m) {
        int32_t acc = lab2_dot(x, A + m * K, bo, K) + vterm;
        if (bias) acc += bias[m];
        o[m] = requantize(acc, q);
      }
    }
  }
  if (cfu_raw_op(LAB2_STATUS, 0, 0, 0) != 0) {
    npu_stats.errors++;
    g_cfg.valid = false;  // the next CFG clears the sticky error
    return false;         // the caller reruns the reference loops
  }
  return true;
}

void print_u64(uint64_t v) {
  const uint32_t hi = (uint32_t)(v / 1000000000ULL);
  const uint32_t lo = (uint32_t)(v % 1000000000ULL);
  if (hi)
    printf("%lu%09lu", (unsigned long)hi, (unsigned long)lo);
  else
    printf("%lu", (unsigned long)lo);
}

}  // namespace

void lab2_clean_range(const void* p, uint32_t bytes) {
  // A load before and after: earlier stores have left the CPU, and the last
  // write-back has reached DDR before the NPU starts reading (as in Lab 2).
  uintptr_t line = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
  (void)*(volatile const int8_t*)p;
  for (; line < end; line += kLine) cbo_clean((const void*)line);
  (void)*(volatile const int8_t*)p;
}

int32_t lab2_dot(const int8_t* x, const int8_t* w, int32_t x_offset, int K) {
  const int nchunks = (K + kMaxChunk - 1) / kMaxChunk;
  int32_t acc = 0;
  for (int c = 0; c < nchunks; ++c) {
    cfg(chunk_len(K, c), x_offset, c > 0);
    acc = (int32_t)cfu_raw_op(LAB2_RUN_AB, 0, x + c * kMaxChunk,
                              w + c * kMaxChunk);
  }
  npu_stats.dots++;
  return acc;
}

void npu_reset_stats(void) { npu_stats = NpuStats(); }

void npu_print_stats(void) {
  printf("[NPU] lab2 mode=%d (%s)\n", lab2_mode,
         lab2_mode ? "LOAD_A + MAC per output" : "RUN_AB per output");
  printf("[NPU] fc  calls=%lu fallbacks=%lu cycles=",
         (unsigned long)npu_stats.fc_calls, (unsigned long)npu_stats.fc_fallbacks);
  print_u64(npu_stats.fc_cycles);
  printf("\n[NPU] bmm calls=%lu fallbacks=%lu cycles=",
         (unsigned long)npu_stats.bmm_calls, (unsigned long)npu_stats.bmm_fallbacks);
  print_u64(npu_stats.bmm_cycles);
  printf("\n[NPU] dots=%lu errors=%lu\n", (unsigned long)npu_stats.dots,
         (unsigned long)npu_stats.errors);
}

bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q) {
  const uint64_t t0 = perf_get_mcycle64();
  npu_stats.fc_calls++;
  const bool ok = matrix_times_vectors(filter, false, bias, M, K, input,
                                       batches, output, q);
  if (!ok) npu_stats.fc_fallbacks++;
  npu_stats.fc_cycles += perf_get_mcycle64() - t0;
  return ok;
}

bool npu_bmm_int8(const int8_t* lhs, const int8_t* rhs, int8_t* out,
                  int lhs_rows, int rhs_cols, int K, const NpuQuant& q) {
  const uint64_t t0 = perf_get_mcycle64();
  npu_stats.bmm_calls++;
  const bool ok = matrix_times_vectors(lhs, true, nullptr, lhs_rows, K, rhs,
                                       rhs_cols, out, q);
  if (!ok) npu_stats.bmm_fallbacks++;
  npu_stats.bmm_cycles += perf_get_mcycle64() - t0;
  return ok;
}

void lab2_toggle_mode(void) {
  lab2_mode = !lab2_mode;
  printf("lab2 mode = %d (%s)\n", lab2_mode,
         lab2_mode ? "LOAD_A once per row + MAC per output"
                   : "RUN_AB per output");
}
