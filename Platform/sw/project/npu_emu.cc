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

void npu_emu_set_a(const void* p) { emu_a = (uintptr_t)p; }
void npu_emu_set_b(const void* p) { emu_b = (uintptr_t)p; }
void npu_emu_set_c(void* p)       { emu_c = (uintptr_t)p; }
void npu_emu_set_mk(uint32_t M, uint32_t K)   { emu_m = M; emu_k = K; }
void npu_emu_set_nl(uint32_t N, uint32_t ldc) { emu_n = N; emu_ldc = ldc; }
void npu_emu_set_ofs(int32_t ao, int32_t bo)  { emu_ao = ao; emu_bo = bo; }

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

#ifdef MUT_LIMIT_M
#define EMU_MAX_M (NPU_MAX_M + 1)
#else
#define EMU_MAX_M NPU_MAX_M
#endif

static bool params_ok(void) {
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
  if ((emu_a | emu_b | emu_c) & 3u) return false;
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
#endif  // NPU_SW_EMU
