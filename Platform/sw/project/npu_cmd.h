// =============================================================================
// npu_cmd.h  —  AAML 2026 Final Project: HW/SW interface of the NPU (v2)
// =============================================================================
// Commands, limits and SW wrappers only. The full specification (data formats,
// RUN semantics, quantization split, coherence, SW flow) is in NPU_README.md.
// Any interface change: update NPU_README.md + this file, bump NPU_IF_VERSION.
//
// One RUN = one A tile (M rows x K) against N vectors (tokens):
//   C[n*ldc + m] = sum_{k<K} (A[m][k] + a_off) * (B[n][k] + b_off)   (int32)
// A and B are plain row-major int8 with row stride K4 = round_up(K, 4) bytes.
// READ_CNT reads 4 free-running phase cycle counters (LOAD_A, LOAD_B,
// COMPUTE, WRITE_C) for profiling.
// Opt 3 (funct7 = 1): RUN_Q8 also adds bias, requantizes like TFLM's
// MultiplyByQuantizedMultiplier and writes int8 C (NPU_README.md section 12).
// =============================================================================
#ifndef NPU_CMD_H
#define NPU_CMD_H

#include <stdint.h>

#define NPU_IF_VERSION 3   // 2 + the funct7 = 1 commands of Opt 3

// ---- Commands: cfu_raw_op(funct3, funct7 = 0, rs1, rs2) -> rd ---------------
#define NPU_F3_SET_A   0   // rs1 = byte address of A tile row 0         rd = 0
#define NPU_F3_SET_B   1   // rs1 = byte address of B row 0              rd = 0
#define NPU_F3_SET_C   2   // rs1 = byte address of C[0][0] (int32)      rd = 0
#define NPU_F3_SET_MK  3   // rs1 = M (rows), rs2 = K (depth)            rd = 0
#define NPU_F3_RUN     4   // see above; BLOCKING                        rd = status
#define NPU_F3_SET_NL  5   // rs1 = N (vectors), rs2 = ldc (C row stride, words)
#define NPU_F3_SET_OFS 6   // rs1 = a_off, rs2 = b_off (signed 32-bit)   rd = 0
#define NPU_F3_READ_CNT 7  // rs1 = counter index (below)                rd = counter

// ---- Opt 3 commands: cfu_raw_op(funct3, funct7 = 1, rs1, rs2) ----------------
// The NPU decodes only bit 0 of funct7. With funct7 = 1, funct3 0/1/2/4 below
// replace SET_A/B/C/RUN; funct3 3/5/6/7 are the same as with funct7 = 0, so
// SET_A/B/C/MK/NL/OFS are shared between RUN and RUN_Q8.
#define NPU_F7_Q8        1
#define NPU_F3_SET_BIAS  0  // rs1 = byte address of bias[0] (int32), 0 = no bias
#define NPU_F3_SET_QM    1  // rs1 = output_multiplier, rs2 = output_shift
#define NPU_F3_SET_QO    2  // rs1 = output_offset, rs2 = act_min[15:0] | act_max[31:16]
#define NPU_F3_RUN_Q8    4  // int8 C, ldc in bytes; BLOCKING        rd = status

// ---- Phase cycle counters (rs1 of NPU_F3_READ_CNT) ----------------------------
// 32-bit, free running, cleared only by the board reset. Each one counts the
// clock cycles the NPU spends in its phase, summed over every RUN. Read before
// and after a region and subtract as uint32_t (wraps after 2^32 cycles, 66 s at
// 65 MHz); accumulate the deltas in 64 bits. Any other rs1 value reads 0.
#define NPU_CNT_LOAD_A   0   // reading the A tile into the NPU
#define NPU_CNT_LOAD_B   1   // reading one B vector, N times per RUN
#define NPU_CNT_COMPUTE  2   // dot products of one B vector with the M rows
#define NPU_CNT_WRITE_C  3   // writing the M results of one vector back
#define NPU_NUM_CNT      4

// ---- RUN status (rd of NPU_F3_RUN) -------------------------------------------
#define NPU_STATUS_OK         0u
#define NPU_STATUS_AXI_ERR    1u   // AXI error response or burst mismatch
#define NPU_STATUS_PARAM_ERR  2u   // a limit below is violated; no AXI access, C untouched

// ---- Limits of one RUN (every value is checked on its full 32 bits) ---------
#define NPU_MAX_M         256
#define NPU_MAX_K         2048
#define NPU_A_BUF_BYTES   65536    // M * K4 <= 65536
#define NPU_MAX_N         4096
#define NPU_MAX_LDC       4096     // M <= ldc <= 4096
#define NPU_OFS_MIN       (-128)   // a_off, b_off in [-128, 128]
#define NPU_OFS_MAX       128
#define NPU_CACHE_LINE    32       // D-cache line in bytes (cbo granularity)

// RUN_Q8 only: ldc is in bytes (M <= ldc <= NPU_MAX_LDC), C may be any byte
// address, bias must be word aligned (or 0), and
#define NPU_Q8_SHIFT_MIN  (-31)    // output_shift in [-31, 0]: right shift only
#define NPU_Q8_SHIFT_MAX  0
#define NPU_Q8_OUT_MIN    (-128)   // output_offset, act_min, act_max in [-128, 127]
#define NPU_Q8_OUT_MAX    127      // and act_min <= act_max
                                   // output_multiplier in [0, 2^31 - 1]

static inline uint32_t npu_qo_rs2(int32_t act_min, int32_t act_max) {
  return ((uint32_t)(uint16_t)act_max << 16) | (uint16_t)act_min;
}

static inline int npu_k4(int K) { return (K + 3) & ~3; }

// ---- SW wrappers --------------------------------------------------------------
// NPU_SW_EMU: run on the bit-exact C model (npu_emu.cc) instead of hardware.
// USE_SOFTWARE_CFU=1 cannot execute NPU commands, so it forces the C model.
#if defined(CFU_SOFTWARE_DEFINED) && !defined(NPU_SW_EMU)
#define NPU_SW_EMU
#endif

#ifdef NPU_SW_EMU

// Lanes P of the modeled hardware; only changes the C model's ideal COMPUTE
// count (one P-lane step per cycle). Override with -DNPU_EMU_P=4 etc.
#ifndef NPU_EMU_P
#define NPU_EMU_P 32
#endif

void     npu_emu_set_a(const void* p);
void     npu_emu_set_b(const void* p);
void     npu_emu_set_c(void* p);
void     npu_emu_set_mk(uint32_t M, uint32_t K);
void     npu_emu_set_nl(uint32_t N, uint32_t ldc);
void     npu_emu_set_ofs(int32_t a_off, int32_t b_off);
uint32_t npu_emu_run(void);
uint32_t npu_emu_read_cnt(uint32_t idx);
void     npu_emu_set_bias(const void* p);
void     npu_emu_set_qm(uint32_t mult, uint32_t shift);   // raw 32-bit rs1, rs2
void     npu_emu_set_qo(uint32_t ofs, uint32_t act);      // raw 32-bit rs1, rs2
uint32_t npu_emu_run_q8(void);

static inline void     npu_set_a(const void* p)              { npu_emu_set_a(p); }
static inline void     npu_set_b(const void* p)              { npu_emu_set_b(p); }
static inline void     npu_set_c(void* p)                    { npu_emu_set_c(p); }
static inline void     npu_set_mk(int M, int K)              { npu_emu_set_mk((uint32_t)M, (uint32_t)K); }
static inline void     npu_set_nl(int N, int ldc)            { npu_emu_set_nl((uint32_t)N, (uint32_t)ldc); }
static inline void     npu_set_ofs(int32_t ao, int32_t bo)   { npu_emu_set_ofs(ao, bo); }
static inline uint32_t npu_run(void)                         { return npu_emu_run(); }
static inline uint32_t npu_read_cnt(uint32_t idx)            { return npu_emu_read_cnt(idx); }
static inline void     npu_set_bias(const int32_t* p)        { npu_emu_set_bias(p); }
static inline void     npu_set_qm(int32_t mult, int32_t shift) {
  npu_emu_set_qm((uint32_t)mult, (uint32_t)shift);
}
static inline void npu_set_qo(int32_t ofs, int32_t act_min, int32_t act_max) {
  npu_emu_set_qo((uint32_t)ofs, npu_qo_rs2(act_min, act_max));
}
static inline uint32_t npu_run_q8(void)                      { return npu_emu_run_q8(); }

#else  // real hardware

#include "cfu.h"

static inline void npu_set_a(const void* p) {
  cfu_raw_op(NPU_F3_SET_A, 0, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_b(const void* p) {
  cfu_raw_op(NPU_F3_SET_B, 0, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_c(void* p) {
  cfu_raw_op(NPU_F3_SET_C, 0, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_mk(int M, int K) {
  cfu_raw_op(NPU_F3_SET_MK, 0, (uint32_t)M, (uint32_t)K);
}
static inline void npu_set_nl(int N, int ldc) {
  cfu_raw_op(NPU_F3_SET_NL, 0, (uint32_t)N, (uint32_t)ldc);
}
static inline void npu_set_ofs(int32_t ao, int32_t bo) {
  cfu_raw_op(NPU_F3_SET_OFS, 0, (uint32_t)ao, (uint32_t)bo);
}
static inline uint32_t npu_run(void) {
  return cfu_raw_op(NPU_F3_RUN, 0, 0, 0);
}
static inline uint32_t npu_read_cnt(uint32_t idx) {
  return cfu_raw_op(NPU_F3_READ_CNT, 0, idx, 0);
}
static inline void npu_set_bias(const int32_t* p) {
  cfu_raw_op(NPU_F3_SET_BIAS, NPU_F7_Q8, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_qm(int32_t mult, int32_t shift) {
  cfu_raw_op(NPU_F3_SET_QM, NPU_F7_Q8, (uint32_t)mult, (uint32_t)shift);
}
static inline void npu_set_qo(int32_t ofs, int32_t act_min, int32_t act_max) {
  cfu_raw_op(NPU_F3_SET_QO, NPU_F7_Q8, (uint32_t)ofs, npu_qo_rs2(act_min, act_max));
}
static inline uint32_t npu_run_q8(void) {
  return cfu_raw_op(NPU_F3_RUN_Q8, NPU_F7_Q8, 0, 0);
}

#endif  // NPU_SW_EMU

// Snapshot of all 4 counters, e.g. around one FC call:
//   npu_cnt_t t0, t1; npu_read_cnts(&t0); ...; npu_read_cnts(&t1);
//   for (i...) total[i] += (uint32_t)(t1.c[i] - t0.c[i]);   // total is uint64_t
typedef struct {
  uint32_t c[NPU_NUM_CNT];
} npu_cnt_t;

static inline void npu_read_cnts(npu_cnt_t* t) {
  for (uint32_t i = 0; i < NPU_NUM_CNT; ++i) t->c[i] = npu_read_cnt(i);
}

#endif  // NPU_CMD_H
