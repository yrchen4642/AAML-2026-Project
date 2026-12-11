// =============================================================================
// npu_emu.cc  —  bit-exact C model of NPU interface v2
// =============================================================================
// Built only with -DNPU_SW_EMU (empty otherwise): the SW runs the whole flow
// without hardware, and every RUN is checked against the HW limits. The RTL
// testbench uses the same rules as golden.
//
// Semantics (NPU_README.md section 5):
//   K4 = round_up(K, 4)
//   for n < N, m < M:
//     C[n*ldc + m] = sum_{k<K} (A[m*K4 + k] + a_off) * (B[n*K4 + k] + b_off)
//   Bytes A[m*K4 + k] / B[n*K4 + k] with K <= k < K4 are never used.
//
// RUN_Q8 (Opt 3, funct7 = 1, NPU_README.md section 12): same acc, then
//   x = acc + bias[m] (0 without bias), int32 wrap
//   y = MultiplyByQuantizedMultiplier(x, mult, shift) + output_offset, int32 wrap
//   C8[n*ldc + m] = clamp(y, act_min, act_max)     (int8, ldc in bytes)
// MultiplyByQuantizedMultiplier is TFLM's double rounding version, written
// here from its definition (no TFLM code); npu_model_test.cc checks it against
// TFLM itself.
//
// READ_CNT: the C model has no clock, so every OK RUN adds the ideal cycle
// counts of the RTL: one 32-bit AXI beat per cycle for A, B and C, and one
// step of the P-lane dot product per cycle. The RTL adds AXI latency and a
// few cycles per vector on top. Real numbers come from the board.
// NPU_EMU_P (npu_cmd.h) = number of lanes P of the hardware being modeled.
//
// MUT_* macros inject deliberate bugs; project_tests/run_host_test.sh builds each one to
// make sure the host test catches it. Never define them in a real build.
// =============================================================================
#include "npu_cmd.h"

#ifdef NPU_SW_EMU
#include <stdint.h>
#include <stdio.h>

static uintptr_t emu_a, emu_b, emu_c;
static uint32_t  emu_m, emu_k, emu_n, emu_ldc;
static int32_t   emu_ao, emu_bo;
static uint32_t  emu_cnt[NPU_NUM_CNT];
static uintptr_t emu_bias;
static uint32_t  emu_qm_mult, emu_qm_shift, emu_qo_ofs, emu_qo_act;   // raw rs1/rs2

void npu_emu_set_a(const void* p) { emu_a = (uintptr_t)p; }
void npu_emu_set_b(const void* p) { emu_b = (uintptr_t)p; }
void npu_emu_set_c(void* p)       { emu_c = (uintptr_t)p; }
void npu_emu_set_mk(uint32_t M, uint32_t K)   { emu_m = M; emu_k = K; }
void npu_emu_set_nl(uint32_t N, uint32_t ldc) { emu_n = N; emu_ldc = ldc; }
void npu_emu_set_ofs(int32_t ao, int32_t bo)  { emu_ao = ao; emu_bo = bo; }
void npu_emu_set_bias(const void* p)            { emu_bias = (uintptr_t)p; }
void npu_emu_set_qm(uint32_t mult, uint32_t sh) { emu_qm_mult = mult; emu_qm_shift = sh; }
void npu_emu_set_qo(uint32_t ofs, uint32_t act) { emu_qo_ofs = ofs; emu_qo_act = act; }

uint32_t npu_emu_read_cnt(uint32_t idx) {
#ifdef MUT_CNT_IDX_WRAP
  idx &= 3u;                      // bug: only the low 2 bits are decoded
#endif
  return idx < NPU_NUM_CNT ? emu_cnt[idx] : 0u;
}

// Ideal cycles of one RUN, wrapping like the 32-bit hardware counters.
static void count_run(void) {
  const uint32_t M = emu_m, N = emu_n;
  const uint32_t words = ((emu_k + 3u) & ~3u) / 4u;            // K4 / 4
  const uint32_t E     = (emu_k + NPU_EMU_P - 1u) / NPU_EMU_P;  // ceil(K / P)
  emu_cnt[NPU_CNT_LOAD_A]  += M * words;
  emu_cnt[NPU_CNT_LOAD_B]  += N * words;
  emu_cnt[NPU_CNT_COMPUTE] += N * M * E;
  emu_cnt[NPU_CNT_WRITE_C] += N * M;
}

// RUN_Q8: bias words are read with A; every token writes the words its row
// touches (the row starts at C + n*ldc, any byte).
static void count_run_q8(void) {
  const uint32_t M = emu_m, N = emu_n;
  const uint32_t words = ((emu_k + 3u) & ~3u) / 4u;
  const uint32_t E     = (emu_k + NPU_EMU_P - 1u) / NPU_EMU_P;
  emu_cnt[NPU_CNT_LOAD_A]  += M * words + (emu_bias ? M : 0u);
  emu_cnt[NPU_CNT_LOAD_B]  += N * words;
  emu_cnt[NPU_CNT_COMPUTE] += N * M * E;
  for (uint32_t n = 0; n < N; ++n) {
    const uint32_t lo = (uint32_t)((emu_c + (uintptr_t)n * emu_ldc) & 3u);
    emu_cnt[NPU_CNT_WRITE_C] += (lo + M + 3u) / 4u;
  }
}

#ifdef MUT_LIMIT_M
#define EMU_MAX_M (NPU_MAX_M + 1)
#else
#define EMU_MAX_M NPU_MAX_M
#endif

// Checks shared by RUN and RUN_Q8 (everything except the C alignment).
static bool params_ok_common(void) {
  const uint32_t M = emu_m, K = emu_k, N = emu_n, ldc = emu_ldc;
  if (M < 1 || M > EMU_MAX_M) return false;
  if (K < 1 || K > NPU_MAX_K) return false;
  const uint64_t a_bytes = (uint64_t)M * (uint64_t)((K + 3u) & ~3u);
  if (a_bytes > NPU_A_BUF_BYTES) return false;
  if (N < 1 || N > NPU_MAX_N) return false;
  if (ldc < M || ldc > NPU_MAX_LDC) return false;
#ifndef MUT_NO_OFS_CHECK
  if (emu_ao < NPU_OFS_MIN || emu_ao > NPU_OFS_MAX) return false;
  if (emu_bo < NPU_OFS_MIN || emu_bo > NPU_OFS_MAX) return false;
#endif
  if ((emu_a | emu_b) & 3u) return false;
  return true;
}

static bool params_ok(void) { return params_ok_common() && (emu_c & 3u) == 0; }

static int32_t q_act_min(void) { return (int16_t)(emu_qo_act & 0xFFFFu); }
static int32_t q_act_max(void) { return (int16_t)(emu_qo_act >> 16); }

static bool params_ok_q8(void) {
  if (!params_ok_common()) return false;
  if (emu_bias & 3u) return false;
  if (emu_qm_mult >> 31) return false;                       // multiplier >= 0
  const int32_t sh = (int32_t)emu_qm_shift;
#ifdef MUT_Q8_SHIFT_POS
  if (sh < NPU_Q8_SHIFT_MIN || sh > 1) return false;         // bug: shift = 1 accepted
#else
  if (sh < NPU_Q8_SHIFT_MIN || sh > NPU_Q8_SHIFT_MAX) return false;
#endif
  const int32_t ofs = (int32_t)emu_qo_ofs, lo = q_act_min(), hi = q_act_max();
  if (ofs < NPU_Q8_OUT_MIN || ofs > NPU_Q8_OUT_MAX) return false;
  if (lo < NPU_Q8_OUT_MIN || hi > NPU_Q8_OUT_MAX || lo > hi) return false;
  // act_min/act_max are 16-bit fields: the upper bits of each must be the sign
  // extension, which the range check above already implies.
  return true;
}

uint32_t npu_emu_run(void) {
#ifdef MUT_CNT_ON_ERR
  count_run();                    // bug: a rejected RUN also counts
#endif
  if (!params_ok()) {
    printf("[NPU EMU] limit violated M=%lu K=%lu N=%lu ldc=%lu ao=%ld bo=%ld\n",
           (unsigned long)emu_m, (unsigned long)emu_k, (unsigned long)emu_n,
           (unsigned long)emu_ldc, (long)emu_ao, (long)emu_bo);
    return NPU_STATUS_PARAM_ERR;  // no memory access, C untouched, counters unchanged
  }
#ifndef MUT_CNT_ON_ERR
  count_run();
#endif
  const int M = (int)emu_m, K = (int)emu_k, N = (int)emu_n;
  const int K4 = npu_k4(K);
#ifdef MUT_NO_MASK
  const int Kuse = K4;            // bug: pad bytes are summed
#else
  const int Kuse = K;
#endif
#ifdef MUT_LDC_IGNORED
  const int ldc = M;              // bug: C rows packed with stride M
#else
  const int ldc = (int)emu_ldc;
#endif
#ifdef MUT_SWAP_OFS
  const int32_t ao = emu_bo, bo = emu_ao;
#else
  const int32_t ao = emu_ao, bo = emu_bo;
#endif
  const int8_t* A = (const int8_t*)emu_a;
  const int8_t* B = (const int8_t*)emu_b;
  int32_t*      C = (int32_t*)emu_c;

  for (int n = 0; n < N; ++n) {
    const int8_t* b = B + (size_t)n * K4;
    for (int m = 0; m < M; ++m) {
      const int8_t* a = A + (size_t)m * K4;
      // |(a+ao)(b+bo)| <= 256*256 and K <= 2048 -> |acc| <= 2^27, no overflow
      int32_t acc = 0;
      for (int k = 0; k < Kuse; ++k)
        acc += ((int32_t)a[k] + ao) * ((int32_t)b[k] + bo);
      C[(size_t)n * ldc + m] = acc;
    }
  }
  return NPU_STATUS_OK;
}

// TFLM MultiplyByQuantizedMultiplier for 0 <= mult < 2^31, -31 <= shift <= 0:
//   SaturatingRoundingDoublingHighMul = floor((x*mult + 2^30) / 2^31)
//   (it can only saturate when x = mult = INT32_MIN), then
//   RoundingDivideByPOT(p, -shift): round half away from zero.
static int32_t emu_mbqm(int32_t x, int32_t mult, int shift) {
  const int64_t prod = (int64_t)x * mult;
#ifdef MUT_Q8_SINGLE_ROUND
  const int     e    = -shift;                                  // bug: one rounding only
  return (int32_t)((prod + ((int64_t)1 << (30 + e))) >> (31 + e));
#else
  const int32_t p    = (int32_t)((prod + ((int64_t)1 << 30)) >> 31);
  const int     e    = -shift;
  const int32_t mask = (int32_t)(((int64_t)1 << e) - 1);
  const int32_t rem  = p & mask;
  const int32_t th   = (mask >> 1) + (p < 0 ? 1 : 0);
  return (p >> e) + (rem > th ? 1 : 0);
#endif
}

uint32_t npu_emu_run_q8(void) {
  if (!params_ok_q8()) {
    printf("[NPU EMU] RUN_Q8 limit violated M=%lu K=%lu N=%lu ldc=%lu mult=0x%lx shift=%ld"
           " ofs=%ld act=0x%lx bias=%p\n",
           (unsigned long)emu_m, (unsigned long)emu_k, (unsigned long)emu_n,
           (unsigned long)emu_ldc, (unsigned long)emu_qm_mult, (long)(int32_t)emu_qm_shift,
           (long)(int32_t)emu_qo_ofs, (unsigned long)emu_qo_act, (void*)emu_bias);
    return NPU_STATUS_PARAM_ERR;  // no memory access, C untouched, counters unchanged
  }
  count_run_q8();
  const int M = (int)emu_m, K = (int)emu_k, N = (int)emu_n;
  const int K4 = npu_k4(K);
#ifdef MUT_Q8_LDC_WORDS
  const size_t ldc = (size_t)emu_ldc * 4;   // bug: ldc in words like RUN
#else
  const size_t ldc = emu_ldc;
#endif
  const int8_t*  A    = (const int8_t*)emu_a;
  const int8_t*  B    = (const int8_t*)emu_b;
  const int32_t* bias = (const int32_t*)emu_bias;
  int8_t*        C    = (int8_t*)emu_c;
  const int32_t  mult = (int32_t)emu_qm_mult, ofs = (int32_t)emu_qo_ofs;
  const int      sh   = (int32_t)emu_qm_shift;
  const int32_t  lo = q_act_min(), hi = q_act_max();

  for (int n = 0; n < N; ++n) {
    const int8_t* b = B + (size_t)n * K4;
    for (int m = 0; m < M; ++m) {
      const int8_t* a = A + (size_t)m * K4;
      int32_t acc = 0;
      for (int k = 0; k < K; ++k)
        acc += ((int32_t)a[k] + emu_ao) * ((int32_t)b[k] + emu_bo);
#ifdef MUT_Q8_NO_BIAS
      const int32_t bm = 0;                 // bug: bias ignored
      (void)bias;
#else
      const int32_t bm = bias ? bias[m] : 0;
#endif
      const int32_t x = (int32_t)((uint32_t)acc + (uint32_t)bm);
      int32_t y = (int32_t)((uint32_t)emu_mbqm(x, mult, sh) + (uint32_t)ofs);
#ifndef MUT_Q8_NO_CLAMP
      y = y < lo ? lo : y;
      y = y > hi ? hi : y;
#else
      (void)lo; (void)hi;
#endif
      C[(size_t)n * ldc + m] = (int8_t)y;   // MUT_Q8_NO_CLAMP: wraps like a plain cast
    }
  }
  return NPU_STATUS_OK;
}
#endif  // NPU_SW_EMU
