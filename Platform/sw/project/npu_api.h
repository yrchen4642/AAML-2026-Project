// =============================================================================
// npu_api.h  —  AAML 2026 Final Project: SW side of the NPU (interface v2)
// =============================================================================
// Both ops are written as "matrix A x N vectors B" on the NPU:
//
//   npu_fc_int8  : fully_connected int8 (reference_integer_ops::FullyConnected)
//                  A = filter [M][K], one vector per batch row of the input
//   npu_bmm_int8 : one 2-D slice of reference_ops::BatchMatMul<int8_t,int32_t>
//                  A = lhs [lhs_rows][K], one vector per rhs row
//
// In both TFLM kernels the math is
//     acc = sum_k (A[m][k] + a_offset) * (B[k] + b_offset)
// with a_offset = params.weights_offset and b_offset = params.input_offset.
// (Note: micro batch_matmul.cc passes RHS first, so inside the reference the
//  "lhs" gets weights_offset — we follow the reference exactly.)
// The NPU computes acc for a whole A tile x N vectors per RUN; the CPU adds
// the bias and requantizes (NPU_README.md section 5).
//
// Both return false when the shape or the offsets do not fit, or the NPU
// reported an error; the caller then runs the original reference loops.
// =============================================================================
#ifndef NPU_API_H
#define NPU_API_H

#include <stdint.h>
#include "npu_cmd.h"

struct NpuQuant {
  int32_t a_offset;            // added to the matrix operand (weights_offset)
  int32_t b_offset;            // added to the vector operand (input_offset)
  int32_t output_offset;
  int32_t output_multiplier;
  int     output_shift;
  int32_t act_min;
  int32_t act_max;
};

// fully_connected:  input [batches][K], filter [M][K], bias [M] (nullable),
//                   output [batches][M]
bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q);

// batch_matmul slice: lhs [lhs_rows][K], rhs [rhs_cols][K],
//                     out[j * lhs_rows + i]
bool npu_bmm_int8(const int8_t* lhs, const int8_t* rhs, int8_t* out,
                  int lhs_rows, int rhs_cols, int K, const NpuQuant& q);

// out[n*M + m] = clamp(MultiplyByQuantizedMultiplier(C[n*M + m] + bias[m])
//                      + output_offset), n < rows; bias may be nullptr.
// Bit-exact with TFLM; used by both ops above, exposed for the host test.
void npu_requantize(const int32_t* C, const int32_t* bias, int rows, int M, int8_t* out,
                    const NpuQuant& q);

// Statistics for the report / debugging, one set per op type.
// cycles is mcycle over the whole call; run_cycles and requant_cycles are the
// parts spent blocked in RUN and in bias + requantize (the rest is checks,
// padded copies and cbo). clean_lines / inval_lines count cbo.clean /
// cbo.inval (constant filters are cleaned only on first use). cnt[] sums the
// NPU phase counters (READ_CNT deltas, NPU_CNT_* order) over all calls. On the host the C model fills cnt[] with
// ideal cycles and mcycle reads 0.
struct NpuOpStats {
  uint32_t calls, fallbacks;
  uint32_t runs, run_errors;
  uint32_t a_copies, b_copies;     // calls that copied A / B to a K4-stride buffer
  uint64_t cycles, run_cycles, requant_cycles;
  uint64_t clean_lines, inval_lines;
  uint64_t cnt[NPU_NUM_CNT];
};
struct NpuStats {
  NpuOpStats fc, bmm;
};
extern NpuStats npu_stats;
void npu_reset_stats(void);
void npu_print_stats(void);

#endif  // NPU_API_H
