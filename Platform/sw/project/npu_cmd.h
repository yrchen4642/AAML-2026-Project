// =============================================================================
// npu_cmd.h  —  AAML 2026 Final Project: HW/SW interface of the NPU
// =============================================================================
// Commands, limits and SW wrappers only. The full specification (data formats,
// RUN semantics, quantization split, coherence, SW flow) is in NPU_README.md.
// Any interface change: update NPU_README.md + this file, bump NPU_IF_VERSION.
// =============================================================================
#ifndef NPU_CMD_H
#define NPU_CMD_H

#include <stdint.h>

#define NPU_IF_VERSION 1

// ---- Commands: cfu_raw_op(funct3, funct7 = 0, rs1, rs2) -> rd ---------------
#define NPU_F3_SET_A   0   // rs1 = byte address of packed A           rd = 0
#define NPU_F3_SET_B   1   // rs1 = byte address of packed B           rd = 0
#define NPU_F3_SET_C   2   // rs1 = byte address of C (int32[M])       rd = 0
#define NPU_F3_SET_MK  3   // rs1 = M (rows), rs2 = K (depth)          rd = 0
#define NPU_F3_RUN     4   // C[m] = sum_k A[m][k]*B[k]; BLOCKING      rd = status
// funct3 5..7: reserved (unknown funct3 -> rd = 0, no effect)

// ---- RUN status (rd of NPU_F3_RUN) -------------------------------------------
#define NPU_STATUS_OK        0u
#define NPU_STATUS_AXI_ERR   1u   // AXI error response or burst mismatch

// ---- Limits of one RUN (SW tiling respects all of them) ---------------------
#define NPU_LANES         4      // rows per A word
#define NPU_A_BUF_WORDS   1024   // ceil(M/4) * K <= 1024
#define NPU_B_BUF_WORDS   256    // K <= 256
#define NPU_C_BUF_WORDS   256    // M <= 256
#define NPU_MAX_M         252    // SW never sends more rows
#define NPU_MAX_K         254    // SW never sends a deeper K
#define NPU_MIN_K         1
#define NPU_CACHE_LINE    32     // D-cache line in bytes (cbo granularity)

// ---- SW wrappers --------------------------------------------------------------
// NPU_SW_EMU: run on the bit-exact C model in npu_api.cc instead of hardware.
// USE_SOFTWARE_CFU=1 cannot execute NPU commands, so it forces the C model.
#if defined(CFU_SOFTWARE_DEFINED) && !defined(NPU_SW_EMU)
#define NPU_SW_EMU
#endif

#ifdef NPU_SW_EMU

void     npu_emu_set_a(const void* p);
void     npu_emu_set_b(const void* p);
void     npu_emu_set_c(void* p);
void     npu_emu_set_mk(int M, int K);
uint32_t npu_emu_run(void);

static inline void     npu_set_a(const void* p) { npu_emu_set_a(p); }
static inline void     npu_set_b(const void* p) { npu_emu_set_b(p); }
static inline void     npu_set_c(void* p)       { npu_emu_set_c(p); }
static inline void     npu_set_mk(int M, int K) { npu_emu_set_mk(M, K); }
static inline uint32_t npu_run(void)            { return npu_emu_run(); }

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
static inline uint32_t npu_run(void) {
  return cfu_raw_op(NPU_F3_RUN, 0, 0, 0);
}

#endif  // NPU_SW_EMU

#endif  // NPU_CMD_H
