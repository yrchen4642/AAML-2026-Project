// =============================================================================
// npu_api.h (baseline-lab2 branch)
// =============================================================================
// The same entry points as the team's NPU driver (integration-basic-v1), so
// its FC/BMM kernel hooks in tflm_patches compile unchanged. Here they are
// implemented in lab2_npu.cc with Lab 2's SIMD MAC + AXI burst commands, on
// the Lab 2 bitstream. This is the BASIC reference point, not a submission.
//
//   acc = sum_k (A[m][k] + a_offset) * (B[v][k] + b_offset)
// with A the matrix (FC filter / BMM lhs) and B one vector per output row.
// =============================================================================
#ifndef NPU_API_H
#define NPU_API_H

#include <stdint.h>

struct NpuQuant {
  int32_t a_offset;  // added to the matrix operand (weights_offset)
  int32_t b_offset;  // added to the vector operand (input_offset)
  int32_t output_offset;
  int32_t output_multiplier;
  int output_shift;
  int32_t act_min;
  int32_t act_max;
};

// fully_connected: input [batches][K], filter [M][K], bias [M] (nullable),
//                  output [batches][M]
bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q);

// batch_matmul slice: lhs [lhs_rows][K], rhs [rhs_cols][K],
//                     out[j * lhs_rows + i]
bool npu_bmm_int8(const int8_t* lhs, const int8_t* rhs, int8_t* out,
                  int lhs_rows, int rhs_cols, int K, const NpuQuant& q);

struct NpuStats {
  uint32_t fc_calls, fc_fallbacks;
  uint32_t bmm_calls, bmm_fallbacks;
  uint32_t dots, errors;            // NPU dot products, sticky AXI errors
  uint64_t fc_cycles, bmm_cycles;   // mcycle spent inside the NPU paths
};
extern NpuStats npu_stats;
void npu_reset_stats(void);
void npu_print_stats(void);

#endif  // NPU_API_H
