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
//   (v3 Opt F: bias[n] when SET_BIAS rs2 = NPU_BIAS_VEC)
//   y = MultiplyByQuantizedMultiplier(x, mult, shift) + output_offset, int32 wrap
//   C8[n*ldc + m] = clamp(y, act_min, act_max)     (int8, ldc in bytes)
// MultiplyByQuantizedMultiplier is TFLM's double rounding version, written
// here from its definition (no TFLM code); npu_model_test.cc checks it against
// TFLM itself.
//
// Opt 5 LayerNorm (funct7 = 2, NPU_README.md section 14): an internal X
// buffer (R*C int8), row sums S, and the MEAN / RS rows written by the CPU.
//   pass 1: X[e] = flags & 1 ? ADD(in1[e], in2[e]) : in1[e]; S[r] = sum of row r of X
//   pass 2: S[r] = sum over c of SQD(X[r*C + c], MEAN[r]); X unchanged
//   pass 3: m12 = MUL_A(RS[r], gamma[c]); m13 = MUL_B(X[e], m12);
//           m14 = MUL_C(MEAN[r], m12); s15 = SUB(beta[c], m14);
//           X[e] = out[e] = ADD_E(m13, s15)
// Each op is TFLM's int8 kernel (ADD / SUB left_shift 20, SQUARED_DIFFERENCE
// left_shift 7, activation [-128, 127]), written from the definitions.
// LN_RUN does not change the READ_CNT counters.
// v3 Opt I (section 25): FLAGS bit 1 / bit 2 add the row quantizer
// (npu_emu_ln_mq) at the end of pass 1 / pass 2; LN_RD_Q reads its result.
//
// v3 Opt G A prefetch (funct7 = 8, NPU_README.md section 23): an OK RUN with
// SET_PF rs1 != 0 copies that tile (rs2 rows of K4 bytes) into the other bank
// (emu_bank), and the next OK RUN whose A address, M and K match reads A from
// that copy instead of memory, so a tile changed in between gives the old
// values, as on the hardware. A hit adds nothing to LOAD_A; the prefetch reads
// are not counted (the RTL overlaps them with LOAD_B and COMPUTE).
//
// v3 Opt K sparse FC (funct7 = 8, NPU_README.md section 27): a RUN_Q8 after
// SP_CAP copies x + 128 of its outputs into emu_sp_x; RUN_SP multiplies them
// with the transposed weights. Zero terms are skipped, which cannot change the
// sum. Its counts: LOAD_A = bias words + 32 beats per column k that has a
// nonzero in some token, COMPUTE = nonzeros (one per cycle), LOAD_B = 0.
//
// v3 Opt E softmax (funct7 = 4, NPU_README.md section 21): SM_LOAD copies the
// LUT and EXP0 tables in, SM_RUN computes rows (sm_row below). Neither changes
// the READ_CNT counters.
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
#include <string.h>

static uintptr_t emu_a, emu_b, emu_c;
static uint32_t  emu_m, emu_k, emu_n, emu_ldc;
static int32_t   emu_ao, emu_bo;
static uint32_t  emu_cnt[NPU_NUM_CNT];
static uintptr_t emu_bias;
static uint32_t  emu_bias_mode;                                        // raw rs2 of SET_BIAS
static uint32_t  emu_qm_mult, emu_qm_shift, emu_qo_ofs, emu_qo_act;   // raw rs1/rs2
// v3 Opt G: SET_PF (cleared by every RUN) and the tile in the other A bank
static uintptr_t emu_pf_addr;
static uint32_t  emu_pf_m;
static int8_t    emu_bank[2][NPU_A_BUF_BYTES];
static int       emu_bank_sel;                                         // bank being computed
static bool      emu_have;
static uintptr_t emu_have_addr;
static uint32_t  emu_have_m, emu_have_k;
static bool      emu_hit;                                              // this RUN uses the copy

// v3 Opt K: SP_CAP (cleared by every RUN) and the recorded outputs
static uint32_t  emu_cap;                                              // raw rs1
static uint8_t   emu_sp_x[NPU_SP_MAX_N][NPU_MAX_K];                    // output + 128
static bool      emu_sp_ok;
static uint32_t  emu_sp_tiles, emu_sp_n, emu_sp_nz;

void npu_emu_sp_cap(uint32_t tile_p1) { emu_cap = tile_p1; }

// At an accepted RUN / RUN_Q8: does it record? Drops the list when it cannot.
static bool cap_start(bool q8) {
  const uint32_t t1 = emu_cap;
  emu_cap = 0;
  if (t1 == 0) return false;
  const bool args = q8 && t1 <= NPU_MAX_K / NPU_SP_TILE && emu_m == NPU_SP_TILE && emu_n <= NPU_SP_MAX_N;
#ifdef MUT_SP_NO_ORDER
  const bool seq = t1 == 1 || emu_sp_ok;               // bug: tiles may be skipped, N may change
#else
  const bool seq = t1 == 1 || (emu_sp_ok && emu_sp_tiles == t1 - 1 && emu_sp_n == emu_n);
#endif
  if (!args || !seq) {
    emu_sp_ok = false;
    return false;
  }
  if (t1 == 1) {
    emu_sp_nz = 0;
    emu_sp_n  = emu_n;
  }
  emu_sp_ok    = true;
  emu_sp_tiles = t1 - 1;                                // +1 when the RUN is done (cap_end)
  return true;
}

static void cap_end(void) {
  ++emu_sp_tiles;
#ifndef MUT_SP_NO_OVERFLOW
  if (emu_sp_nz > NPU_SP_MAX_NZ) emu_sp_ok = false;
#endif
}

// A RUN that fails its checks uses SP_CAP up and drops the list.
static void cap_reject(void) {
  if (emu_cap) emu_sp_ok = false;
  emu_cap = 0;
}

void npu_emu_set_a(const void* p) { emu_a = (uintptr_t)p; }
void npu_emu_set_b(const void* p) { emu_b = (uintptr_t)p; }
void npu_emu_set_c(void* p)       { emu_c = (uintptr_t)p; }
void npu_emu_set_mk(uint32_t M, uint32_t K)   { emu_m = M; emu_k = K; }
void npu_emu_set_nl(uint32_t N, uint32_t ldc) { emu_n = N; emu_ldc = ldc; }
void npu_emu_set_ofs(int32_t ao, int32_t bo)  { emu_ao = ao; emu_bo = bo; }
void npu_emu_set_bias(const void* p, uint32_t mode) { emu_bias = (uintptr_t)p; emu_bias_mode = mode; }
void npu_emu_set_pf(const void* p, uint32_t m) { emu_pf_addr = (uintptr_t)p; emu_pf_m = m; }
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
  emu_cnt[NPU_CNT_LOAD_A]  += emu_hit ? 0u : M * words;
  emu_cnt[NPU_CNT_LOAD_B]  += N * words;
  emu_cnt[NPU_CNT_COMPUTE] += N * M * E;
  emu_cnt[NPU_CNT_WRITE_C] += N * M;
}

// RUN_Q8: bias words (M, or N with NPU_BIAS_VEC) are read with A; every token
// writes the words its row touches (the row starts at C + n*ldc, any byte).
static void count_run_q8(void) {
  const uint32_t M = emu_m, N = emu_n;
  const uint32_t words = ((emu_k + 3u) & ~3u) / 4u;
  const uint32_t E     = (emu_k + NPU_EMU_P - 1u) / NPU_EMU_P;
  emu_cnt[NPU_CNT_LOAD_A]  += (emu_hit ? 0u : M * words) + (emu_bias ? (emu_bias_mode ? N : M) : 0u);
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
  if (M * ((K + 127u) / 128u) > NPU_A_BUF_CHUNKS) return false;   // A buffer: 1024 chunks of 128 bytes
  if (N < 1 || N > NPU_MAX_N) return false;
  if (ldc < M || ldc > NPU_MAX_LDC) return false;
#ifndef MUT_NO_OFS_CHECK
  if (emu_ao < NPU_OFS_MIN || emu_ao > NPU_OFS_MAX) return false;
  if (emu_bo < NPU_OFS_MIN || emu_bo > NPU_OFS_MAX) return false;
#endif
  if ((emu_a | emu_b) & 3u) return false;
  if (emu_pf_addr) {                                          // v3 Opt G: the prefetched tile
    if (emu_pf_addr & 3u) return false;
    if (emu_pf_m < 1 || emu_pf_m > NPU_MAX_M) return false;
#ifndef MUT_PF_NO_LIMIT
    if (emu_pf_m * ((K + 127u) / 128u) > NPU_A_BUF_CHUNKS) return false;
#endif
  }
  return true;
}

// v3 Opt G, at the start of a RUN that passed its checks: decide hit or miss,
// drop the old copy, and copy the new prefetch tile into the other bank.
// Returns where A is read from. pf_take() at the end keeps the new copy.
static const int8_t* pf_start(uint32_t K4) {
#ifdef MUT_PF_NO_K_CHECK
  emu_hit = emu_have && emu_have_addr == emu_a && emu_have_m == emu_m;          // bug: K ignored
#else
  emu_hit = emu_have && emu_have_addr == emu_a && emu_have_m == emu_m && emu_have_k == emu_k;
#endif
#ifdef MUT_PF_STALE
  if (emu_hit) emu_have = false;                     // bug: a miss keeps the old copy
#else
  emu_have = false;
#endif
  if (emu_hit) emu_bank_sel ^= 1;
  if (emu_pf_addr) {
    size_t bytes = (size_t)emu_pf_m * K4;
    if (bytes > NPU_A_BUF_BYTES) bytes = NPU_A_BUF_BYTES;      // only with MUT_PF_NO_LIMIT
    memcpy(emu_bank[emu_bank_sel ^ 1], (const void*)emu_pf_addr, bytes);
  }
  return emu_hit ? emu_bank[emu_bank_sel] : (const int8_t*)emu_a;
}

static void pf_take(void) {
  if (emu_pf_addr) {
    emu_have      = true;
    emu_have_addr = emu_pf_addr;
    emu_have_m    = emu_pf_m;
    emu_have_k    = emu_k;
  }
  emu_pf_addr = 0;
}

static bool params_ok(void) { return params_ok_common() && (emu_c & 3u) == 0; }

static int32_t q_act_min(void) { return (int16_t)(emu_qo_act & 0xFFFFu); }
static int32_t q_act_max(void) { return (int16_t)(emu_qo_act >> 16); }

// The bias and requantization part, shared with RUN_SP.
static bool params_ok_rq(void) {
  if (emu_bias & 3u) return false;
#ifndef MUT_BIAS_VEC_NO_N_CHECK
  if (emu_bias_mode > NPU_BIAS_VEC) return false;
  if (emu_bias_mode == NPU_BIAS_VEC && emu_n > NPU_BIAS_VEC_MAX_N) return false;
#else
  if (emu_bias_mode > NPU_BIAS_VEC) return false;              // bug: N > 512 accepted
#endif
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

static bool params_ok_q8(void) { return params_ok_common() && params_ok_rq(); }

uint32_t npu_emu_run(void) {
#ifdef MUT_CNT_ON_ERR
  count_run();                    // bug: a rejected RUN also counts
#endif
  if (!params_ok()) {
    printf("[NPU EMU] limit violated M=%lu K=%lu N=%lu ldc=%lu ao=%ld bo=%ld pf=%p,%lu\n",
           (unsigned long)emu_m, (unsigned long)emu_k, (unsigned long)emu_n,
           (unsigned long)emu_ldc, (long)emu_ao, (long)emu_bo, (void*)emu_pf_addr,
           (unsigned long)emu_pf_m);
    emu_pf_addr = 0;              // SET_PF used up; the copy in the other bank stays
    cap_reject();
    return NPU_STATUS_PARAM_ERR;  // no memory access, C untouched, counters unchanged
  }
  const int M = (int)emu_m, K = (int)emu_k, N = (int)emu_n;
  const int K4 = npu_k4(K);
  const int8_t* A = pf_start((uint32_t)K4);
  cap_start(false);
#ifndef MUT_CNT_ON_ERR
  count_run();
#endif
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
  pf_take();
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
           " ofs=%ld act=0x%lx bias=%p,%lu\n",
           (unsigned long)emu_m, (unsigned long)emu_k, (unsigned long)emu_n,
           (unsigned long)emu_ldc, (unsigned long)emu_qm_mult, (long)(int32_t)emu_qm_shift,
           (long)(int32_t)emu_qo_ofs, (unsigned long)emu_qo_act, (void*)emu_bias,
           (unsigned long)emu_bias_mode);
    emu_pf_addr = 0;              // SET_PF used up; the copy in the other bank stays
    cap_reject();
    return NPU_STATUS_PARAM_ERR;  // no memory access, C untouched, counters unchanged
  }
  const int M = (int)emu_m, K = (int)emu_k, N = (int)emu_n;
  const int K4 = npu_k4(K);
  const int8_t* A = pf_start((uint32_t)K4);
  const bool cap = cap_start(true);
  count_run_q8();
#ifdef MUT_Q8_LDC_WORDS
  const size_t ldc = (size_t)emu_ldc * 4;   // bug: ldc in words like RUN
#else
  const size_t ldc = emu_ldc;
#endif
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
#ifdef MUT_BIAS_VEC_AS_ROW
      const int32_t bm = bias ? bias[m] : 0;            // bug: rs2 ignored
#else
      const int32_t bm = bias ? bias[emu_bias_mode ? n : m] : 0;
#endif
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
      if (cap) {
        const uint8_t x1 = (uint8_t)((int8_t)y + 128);
        emu_sp_x[n][emu_sp_tiles * NPU_SP_TILE + m] = x1;
        emu_sp_nz += x1 != 0;
      }
    }
  }
  if (cap) cap_end();
  pf_take();
  return NPU_STATUS_OK;
}

// ---------------------------------------------------------------------------
// v3 Opt K: RUN_SP
// ---------------------------------------------------------------------------
static bool params_ok_sp(void) {
  if (!emu_sp_ok || emu_sp_tiles < 1) return false;
  if (emu_m < 1 || emu_m > NPU_SP_ROW) return false;
#ifndef MUT_SP_NO_K_CHECK
  if (emu_k != emu_sp_tiles * NPU_SP_TILE) return false;
#endif
  if (emu_n != emu_sp_n) return false;
  if (emu_ldc < emu_m || emu_ldc > NPU_MAX_LDC) return false;
  if (emu_ao != 0 || emu_bo != 128) return false;
  if (emu_a & (NPU_SP_ROW - 1u)) return false;
  if (emu_bias_mode != NPU_BIAS_ROW) return false;
  return params_ok_rq();
}

uint32_t npu_emu_run_sp(void) {
  if (!params_ok_sp()) {
    printf("[NPU EMU] RUN_SP limit violated M=%lu K=%lu N=%lu ldc=%lu list=%d,%lu,%lu\n",
           (unsigned long)emu_m, (unsigned long)emu_k, (unsigned long)emu_n,
           (unsigned long)emu_ldc, (int)emu_sp_ok, (unsigned long)emu_sp_tiles,
           (unsigned long)emu_sp_n);
    emu_pf_addr = 0;
    cap_reject();
    return NPU_STATUS_PARAM_ERR;
  }
  emu_pf_addr = 0;                // not used, and both A banks are overwritten
  emu_cap = 0;
  emu_have = false;
  const int M = (int)emu_m, K = (int)emu_k, N = (int)emu_n;
  const int8_t*  WT   = (const int8_t*)emu_a;
  const int32_t* bias = (const int32_t*)emu_bias;
  int8_t*        C    = (int8_t*)emu_c;
  const int32_t  lo = q_act_min(), hi = q_act_max();
  uint32_t live = 0, nz = 0;
  for (int k = 0; k < K; ++k) {
    bool any = false;
    for (int n = 0; n < N; ++n) any |= emu_sp_x[n][k] != 0;
    live += any;
  }
  for (int n = 0; n < N; ++n) {
    int32_t acc[NPU_SP_ROW] = {0};
    for (int k = 0; k < K; ++k) {
      const int32_t x = emu_sp_x[n][k];
      if (x == 0) continue;
      ++nz;
      for (int m = 0; m < M; ++m) acc[m] += WT[(size_t)k * NPU_SP_ROW + m] * x;
    }
    for (int m = 0; m < M; ++m) {
      const int32_t x = (int32_t)((uint32_t)acc[m] + (uint32_t)(bias ? bias[m] : 0));
      int32_t y = (int32_t)((uint32_t)emu_mbqm(x, (int32_t)emu_qm_mult, (int32_t)emu_qm_shift) +
                            emu_qo_ofs);
      y = y < lo ? lo : y;
      y = y > hi ? hi : y;
      C[(size_t)n * emu_ldc + m] = (int8_t)y;
    }
    emu_cnt[NPU_CNT_WRITE_C] +=
        ((uint32_t)((emu_c + (uintptr_t)n * emu_ldc) & 3u) + emu_m + 3u) / 4u;
  }
  emu_cnt[NPU_CNT_LOAD_A]  += live * (NPU_SP_ROW / 4u) + (bias ? emu_m : 0u);
  emu_cnt[NPU_CNT_COMPUTE] += nz;
  return NPU_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Opt 5: LayerNorm
// ---------------------------------------------------------------------------
static uintptr_t emu_ln_addr[5];                 // NPU_LN_IN1 .. NPU_LN_BETA
static uint32_t  emu_ln_rows, emu_ln_cols, emu_ln_flags;
static int32_t   emu_ln_q[NPU_LN_NUM_OPS][NPU_LN_NUM_FIELDS];
static bool      emu_ln_bad[NPU_LN_NUM_OPS][NPU_LN_NUM_FIELDS];
static int8_t    emu_ln_x[NPU_LN_MAX_ROWS * NPU_LN_MAX_COLS];
static int32_t   emu_ln_s[NPU_LN_MAX_ROWS];
static int8_t    emu_ln_mean[NPU_LN_MAX_ROWS], emu_ln_rs[NPU_LN_MAX_ROWS];
// v3 Opt I: k, b words of the two row quantizers (0 MEAN, 1 VAR) and Q / OK
static uint32_t  emu_ln_mq_w[2][4];               // K_LO, K_HI, B_LO, B_HI
static uint32_t  emu_ln_qok[NPU_LN_MAX_ROWS];     // OK << 8 | (uint8_t)Q

static bool ln_field_ok(uint32_t field, int32_t v) {
  switch (field) {
    case NPU_LN_F_IN1_OFS:
    case NPU_LN_F_IN2_OFS: return v >= NPU_LN_OFS_MIN && v <= NPU_LN_OFS_MAX;
    case NPU_LN_F_OUT_OFS: return v >= -128 && v <= 127;
    case NPU_LN_F_IN1_MULT:
    case NPU_LN_F_IN2_MULT:
    case NPU_LN_F_OUT_MULT: return v >= 0;
    default: return v >= -31 && v <= 0;          // shifts
  }
}

static void ln_store(uint32_t idx, uintptr_t addr, uint32_t val) {
  if (idx <= 4) {
    emu_ln_addr[idx] = addr;
  } else if (idx == NPU_LN_ROWS) {
    emu_ln_rows = val;
  } else if (idx == NPU_LN_COLS) {
    emu_ln_cols = val;
  } else if (idx == NPU_LN_FLAGS) {
    emu_ln_flags = val;
  } else if (idx >= NPU_LN_MQ_K_LO(0) && idx <= NPU_LN_MQ_B_HI(1)) {
    emu_ln_mq_w[(idx - 8) / 4][(idx - 8) % 4] = val;
  } else if (idx < 128 && (idx >> 4) >= 1 && (idx & 15u) < NPU_LN_NUM_FIELDS) {
    const uint32_t op = (idx >> 4) - 1, field = idx & 15u;
    emu_ln_q[op][field] = (int32_t)val;
#ifdef MUT_LN_NO_PARAM_CHECK
    emu_ln_bad[op][field] = !ln_field_ok(field, (int32_t)val) && false;   // bug: never rejected
#else
    emu_ln_bad[op][field] = !ln_field_ok(field, (int32_t)val);
#endif
  }
  // other indices: ignored
}

void npu_emu_ln_set(uint32_t idx, uint32_t val) { ln_store(idx, (uintptr_t)val, val); }
void npu_emu_ln_set_ptr(uint32_t idx, const void* p) {
  ln_store(idx, (uintptr_t)p, (uint32_t)(uintptr_t)p);
}

uint32_t npu_emu_ln_rd_sum(uint32_t row) {
  return row < NPU_LN_MAX_ROWS ? (uint32_t)emu_ln_s[row] : 0u;
}
void npu_emu_ln_set_mean(uint32_t row, uint32_t val) {
  if (row < NPU_LN_MAX_ROWS) emu_ln_mean[row] = (int8_t)val;
}
void npu_emu_ln_set_rs(uint32_t row, uint32_t val) {
  if (row < NPU_LN_MAX_ROWS) emu_ln_rs[row] = (int8_t)val;
}
uint32_t npu_emu_ln_rd_q(uint32_t row) { return row < NPU_LN_MAX_ROWS ? emu_ln_qok[row] : 0u; }

// v3 Opt I (NPU_README.md section 25): the Q32 test of fast_ops.cc
// mean_quant, with a tighter margin. Units of 2^-32; r = sum * scale / n +
// bias exactly (scale, bias the floats TFLM uses), p = sum * k.
//   v = p + b is r * 2^32 off by at most |sum| * (1/2 + 2^-11) + 1/2 < 2^15 + 2
//     (k, b rounded from doubles, |sum| <= 2^16).
//   The float code z = fl(fl(fl(sum / n) * scale) + bias) is off from r by at
//     most (3 |x| + |bias|) * 2^-24 * (1 + 2^-22), x = sum * scale / n, which
//     is below (3 |p| + |b|) * 2^-24 * 1.0001 + 0.01 in these units.
//   margin = ((3 |p| + |b|) >> 23) + 2^16 is larger than the two together.
// When t = v + 2^31 is farther than margin from a multiple of 2^32, r + 1/2
// and z + 1/2 lie strictly inside the same integer interval: z is no tie and
// TfLiteRound(z) = floor(z + 1/2) = floor(t / 2^32). With |fl| < 2^16 the
// + zero point and the clamp are exact in float.
uint32_t npu_emu_ln_mq(int32_t sum, int64_t k, int64_t b, int32_t zp) {
  const int64_t p = (int64_t)sum * k;
  const int64_t t = p + b + ((int64_t)1 << 31);
  const int64_t fl = t >> 32;                                     // floor
  const uint32_t frac = (uint32_t)(uint64_t)t;
  const uint64_t ap = p < 0 ? (uint64_t)-p : (uint64_t)p;
  const uint64_t ab = b < 0 ? (uint64_t)-b : (uint64_t)b;
  const uint64_t margin = ((3 * ap + ab) >> 23) + ((uint64_t)1 << 16);
  const uint32_t dist = frac < 0x80000000u ? frac : (uint32_t)(0u - frac);
#ifdef MUT_LN_MQ_NO_MARGIN
  const bool ok = fl > -(1 << 16) && fl < (1 << 16);   // bug: no margin test
  (void)margin;
  (void)dist;
#else
  const bool ok = dist > margin && fl > -(1 << 16) && fl < (1 << 16);
#endif
  if (!ok) return 0u;
  const int32_t r = (int32_t)fl + zp;
  return 0x100u | (uint8_t)(int8_t)(r < -128 ? -128 : (r > 127 ? 127 : r));
}

static int64_t ln_mq_k(int i) {   // sign-extended {K_HI[10:0], K_LO}
  const uint64_t v = (uint64_t)(emu_ln_mq_w[i][1] & 0x7FFu) << 32 | emu_ln_mq_w[i][0];
  return (int64_t)(v << 21) >> 21;
}
static int64_t ln_mq_b(int i) {   // sign-extended {B_HI[20:0], B_LO}
  const uint64_t v = (uint64_t)(emu_ln_mq_w[i][3] & 0x1FFFFFu) << 32 | emu_ln_mq_w[i][2];
  return (int64_t)(v << 11) >> 11;
}

static bool ln_params_ok(void) {
  if (emu_ln_rows < 1 || emu_ln_rows > NPU_LN_MAX_ROWS) return false;
  if (emu_ln_cols < 4 || emu_ln_cols > NPU_LN_MAX_COLS || (emu_ln_cols & 3u)) return false;
  uintptr_t a = emu_ln_addr[NPU_LN_IN1] | emu_ln_addr[NPU_LN_OUT] | emu_ln_addr[NPU_LN_GAMMA] |
                emu_ln_addr[NPU_LN_BETA];
  if (emu_ln_flags & 1u) a |= emu_ln_addr[NPU_LN_IN2];
  if (a & 3u) return false;
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f)
      if (emu_ln_bad[op][f]) return false;
  return true;
}

static int32_t ln_clamp8(int32_t v) { return v < -128 ? -128 : (v > 127 ? 127 : v); }

// TFLM int8 MUL: clamp(MBQM((a + in1_off) * (b + in2_off)) + out_off)
static int32_t ln_mul(int op, int32_t a, int32_t b) {
  const int32_t* q = emu_ln_q[op];
  const int32_t prod = (a + q[NPU_LN_F_IN1_OFS]) * (b + q[NPU_LN_F_IN2_OFS]);
  return ln_clamp8((int32_t)((uint32_t)emu_mbqm(prod, q[NPU_LN_F_OUT_MULT], q[NPU_LN_F_OUT_SHIFT]) +
                             (uint32_t)q[NPU_LN_F_OUT_OFS]));
}

// The scaled inputs of ADD / SUB / SQUARED_DIFFERENCE.
static int32_t ln_scaled(int op, int which, int32_t v, int left_shift) {
  const int32_t* q = emu_ln_q[op];
  const int32_t ofs = which == 1 ? q[NPU_LN_F_IN1_OFS] : q[NPU_LN_F_IN2_OFS];
  const int32_t mult = which == 1 ? q[NPU_LN_F_IN1_MULT] : q[NPU_LN_F_IN2_MULT];
  const int32_t sh = which == 1 ? q[NPU_LN_F_IN1_SHIFT] : q[NPU_LN_F_IN2_SHIFT];
  return emu_mbqm((v + ofs) * (1 << left_shift), mult, sh);
}

static int32_t ln_out(int op, int32_t raw) {
  const int32_t* q = emu_ln_q[op];
  return ln_clamp8((int32_t)((uint32_t)emu_mbqm(raw, q[NPU_LN_F_OUT_MULT], q[NPU_LN_F_OUT_SHIFT]) +
                             (uint32_t)q[NPU_LN_F_OUT_OFS]));
}

static int32_t ln_add(int op, int32_t a, int32_t b) {
  return ln_out(op, ln_scaled(op, 1, a, 20) + ln_scaled(op, 2, b, 20));
}

static int32_t ln_sub(int op, int32_t a, int32_t b) {
#ifdef MUT_LN_SUB_SWAP
  return ln_out(op, ln_scaled(op, 2, b, 20) - ln_scaled(op, 1, a, 20));   // bug: b - a
#else
  return ln_out(op, ln_scaled(op, 1, a, 20) - ln_scaled(op, 2, b, 20));
#endif
}

static int32_t ln_sqd(int op, int32_t a, int32_t b) {
  const int32_t d = ln_scaled(op, 1, a, 7) - ln_scaled(op, 2, b, 7);
  return ln_out(op, (int32_t)((uint32_t)d * (uint32_t)d));                 // int32 wrap
}

uint32_t npu_emu_ln_run(uint32_t pass) {
  if (pass < 1 || pass > 3 || !ln_params_ok()) {
    printf("[NPU EMU] LN_RUN rejected pass=%lu R=%lu C=%lu flags=0x%lx\n", (unsigned long)pass,
           (unsigned long)emu_ln_rows, (unsigned long)emu_ln_cols, (unsigned long)emu_ln_flags);
    return NPU_STATUS_PARAM_ERR;  // no memory access, X / S unchanged
  }
#ifndef MUT_SP_LN_KEEPS
  emu_sp_ok = false;              // v3 Opt K: the recorded values live in the X buffer
#endif
  const int R = (int)emu_ln_rows, C = (int)emu_ln_cols;
  if (pass == 1) {
    const int8_t* in1 = (const int8_t*)emu_ln_addr[NPU_LN_IN1];
    const int8_t* in2 = (const int8_t*)emu_ln_addr[NPU_LN_IN2];
    for (int r = 0; r < R; ++r) {
      int32_t sum = 0;
      for (int c = 0; c < C; ++c) {
        const int e = r * C + c;
        const int32_t y = (emu_ln_flags & 1u) ? ln_add(NPU_LN_OP_ADD, in1[e], in2[e]) : in1[e];
        emu_ln_x[e] = (int8_t)y;
        sum += y;
      }
      emu_ln_s[r] = sum;
    }
    if (emu_ln_flags & NPU_LN_FLAG_MQ_MEAN) {
      for (int r = 0; r < R; ++r) {
        emu_ln_qok[r] = npu_emu_ln_mq(emu_ln_s[r], ln_mq_k(0), ln_mq_b(0), (int8_t)(emu_ln_flags >> 8));
        if (emu_ln_qok[r] & 0x100u) emu_ln_mean[r] = (int8_t)emu_ln_qok[r];
      }
    }
  } else if (pass == 2) {
    for (int r = 0; r < R; ++r) {
      int32_t sum = 0;
      for (int c = 0; c < C; ++c)
        sum += ln_sqd(NPU_LN_OP_SQD, emu_ln_x[r * C + c], emu_ln_mean[r]);
#ifdef MUT_LN_SUM_ROW_SHIFT
      emu_ln_s[r + 1 < R ? r + 1 : r] = sum;                                // bug: wrong row
#else
      emu_ln_s[r] = sum;
#endif
    }
    if (emu_ln_flags & NPU_LN_FLAG_MQ_VAR)
      for (int r = 0; r < R; ++r)
        emu_ln_qok[r] = npu_emu_ln_mq(emu_ln_s[r], ln_mq_k(1), ln_mq_b(1), (int8_t)(emu_ln_flags >> 16));
  } else {
    const int8_t* gamma = (const int8_t*)emu_ln_addr[NPU_LN_GAMMA];
    const int8_t* beta = (const int8_t*)emu_ln_addr[NPU_LN_BETA];
    int8_t* out = (int8_t*)emu_ln_addr[NPU_LN_OUT];
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        const int e = r * C + c;
        const int32_t m12 = ln_mul(NPU_LN_OP_MUL_A, emu_ln_rs[r], gamma[c]);
        const int32_t m13 = ln_mul(NPU_LN_OP_MUL_B, emu_ln_x[e], m12);
        const int32_t m14 = ln_mul(NPU_LN_OP_MUL_C, emu_ln_mean[r], m12);
        const int32_t s15 = ln_sub(NPU_LN_OP_SUB, beta[c], m14);
        emu_ln_x[e] = (int8_t)ln_add(NPU_LN_OP_ADD_E, m13, s15);
      }
    }
    for (int e = 0; e < R * C; ++e) out[e] = emu_ln_x[e];
  }
  return NPU_STATUS_OK;
}
// ---------------------------------------------------------------------------
// v3 Opt E: softmax
// ---------------------------------------------------------------------------
static uintptr_t emu_sm_src, emu_sm_dst;
static uint32_t  emu_sm_stride, emu_sm_cols, emu_sm_rows, emu_sm_mode;
static uint8_t   emu_sm_lut[256];
static int32_t   emu_sm_exp0[256];

static void sm_store(uint32_t idx, uintptr_t addr, uint32_t val) {
  switch (idx) {
    case NPU_SM_SRC:    emu_sm_src = addr; break;
    case NPU_SM_DST:    emu_sm_dst = addr; break;
    case NPU_SM_STRIDE: emu_sm_stride = val; break;
    case NPU_SM_COLS:   emu_sm_cols = val; break;
    case NPU_SM_ROWS:   emu_sm_rows = val; break;
    case NPU_SM_MODE:   emu_sm_mode = val; break;
    default: break;     // other indices: ignored
  }
}

void npu_emu_sm_set(uint32_t idx, uint32_t val) { sm_store(idx, (uintptr_t)val, val); }
void npu_emu_sm_set_ptr(uint32_t idx, const void* p) {
  sm_store(idx, (uintptr_t)p, (uint32_t)(uintptr_t)p);
}

uint32_t npu_emu_sm_load(const void* tab) {
  if ((uintptr_t)tab & 3u) {
    printf("[NPU EMU] SM_LOAD rejected: table not word aligned\n");
    return NPU_STATUS_PARAM_ERR;
  }
  const uint8_t* t = (const uint8_t*)tab;
  for (int i = 0; i < 256; ++i) emu_sm_lut[i] = t[i];
  for (int i = 0; i < 256; ++i) {
    const uint8_t* b = t + 256 + 4 * i;
    emu_sm_exp0[i] = (int32_t)((uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 |
                               (uint32_t)b[3] << 24);
  }
  return NPU_STATUS_OK;
}

static int32_t sm_srdhm(int32_t a, int32_t b) {   // floor((a*b + 2^30) / 2^31), low 32 bits
  return (int32_t)(uint32_t)(((int64_t)a * b + (1ll << 30)) >> 31);
}
static int32_t sm_add(int32_t a, int32_t b) { return (int32_t)((uint32_t)a + (uint32_t)b); }
static int32_t sm_sat_shl(int32_t x, int k) {   // gemmlowp SaturatingRoundingMultiplyByPOT<k>, k > 0
  const int32_t thr = (int32_t)((1u << (31 - k)) - 1u);
  if (x > thr) return INT32_MAX;
  if (x < -thr) return INT32_MIN;
  return (int32_t)((uint32_t)x << k);
}
static int32_t sm_rdbpot(int32_t x, int e) {   // gemmlowp RoundingDivideByPOT, 0 <= e <= 31
  const int32_t mask = (int32_t)((1ll << e) - 1), thr = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> e) + ((x & mask) > thr ? 1 : 0);
}

// One row, the way the RTL computes it:
//   v[c] = LUT[x[c] + 128], m = max v, d = m - v[c] (0..255)
//   sum  = sum over c of acc(EXP0[d]), acc(e) = e < 0 ? 0 : (e + 2^11) >> 12   (Rescale<12>)
//   h = clz(sum) (31 when sum = 0), hd = (sum << h) >> 1 as uint32
//   y = 48/17 + srdhm(hd, -32/17); three times: y += sat_shl2(srdhm(y, 2^29 - srdhm(hd, y)))
//   ss = sat_shl1(y), e = 35 - h
//   out = EXP0[d] < 0 ? -128 : clamp(rdbpot(srdhm(ss, EXP0[d]), e) - 128)
// int32 adds wrap. With sum > 0 this is TFLM's GetReciprocal(sum, 12) and
// e = num_bits_over_unit + 31 - 8 step by step (hd is gemmlowp's
// RoundingHalfSum(sum << h - 2^31, One)); sum > 0 whenever EXP0[0] >= 2048,
// which softmax_table always gives (EXP0[0] = 2^31 - 1).
static void sm_row(const int8_t* x, int C, int8_t* out) {
  int32_t v[NPU_SM_MAX_COLS];
  int32_t m = -128;
  for (int c = 0; c < C; ++c) {
    v[c] = (int8_t)emu_sm_lut[(uint8_t)x[c] ^ 0x80u];
    if (v[c] > m) m = v[c];
  }
  uint32_t sum = 0;
  for (int c = 0; c < C; ++c) {
    const int32_t e = emu_sm_exp0[m - v[c]];
    if (e >= 0) sum += ((uint32_t)e + 2048u) >> 12;
  }
  int h = 31;
  for (int b = 31; b >= 0; --b)
    if (sum >> b & 1u) { h = 31 - b; break; }
  const int32_t hd = (int32_t)((sum << h) >> 1);
  int32_t y = sm_add(1515870810, sm_srdhm(hd, -1010580540));
  for (int i = 0; i < 3; ++i) {
    const int32_t om = sm_add(1 << 29, -sm_srdhm(hd, y));
    y = sm_add(y, sm_sat_shl(sm_srdhm(y, om), 2));
  }
  const int32_t ss = sm_sat_shl(y, 1);
  const int e = 35 - h;
  for (int c = 0; c < C; ++c) {
    const int32_t ex = emu_sm_exp0[m - v[c]];
    int32_t o = -128;
    if (ex >= 0) {
      o = sm_add(sm_rdbpot(sm_srdhm(ss, ex), e), -128);
      o = o < -128 ? -128 : (o > 127 ? 127 : o);
    }
    out[c] = (int8_t)o;
  }
}

static bool sm_params_ok(void) {
  if (emu_sm_cols < 1 || emu_sm_cols > NPU_SM_MAX_COLS) return false;
  if (emu_sm_rows < 1 || emu_sm_rows > NPU_SM_MAX_ROWS) return false;
  if ((emu_sm_stride & 3u) || emu_sm_stride >= 65536u) return false;
  return ((emu_sm_src | emu_sm_dst) & 3u) == 0;
}

uint32_t npu_emu_sm_run(void) {
  if (!sm_params_ok()) {
    printf("[NPU EMU] SM_RUN rejected rows=%lu cols=%lu stride=%lu\n", (unsigned long)emu_sm_rows,
           (unsigned long)emu_sm_cols, (unsigned long)emu_sm_stride);
    return NPU_STATUS_PARAM_ERR;  // no memory access
  }
  const int C = (int)emu_sm_cols, R = (int)emu_sm_rows;
  const int8_t* src = (const int8_t*)emu_sm_src;
  int8_t* dst = (int8_t*)emu_sm_dst;
  int8_t row[NPU_SM_MAX_COLS];
  for (int r = 0; r < R; ++r) {
    if (r == 0 || !(emu_sm_mode & 1u)) sm_row(src + (size_t)r * C, C, row);
    for (int c = 0; c < C; ++c) dst[(size_t)r * emu_sm_stride + c] = row[c];
  }
  return NPU_STATUS_OK;
}
#endif  // NPU_SW_EMU
