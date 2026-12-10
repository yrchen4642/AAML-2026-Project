// =============================================================================
// fast_ops.h  —  AAML 2026 Final Project: fast int8 CPU kernels for BERT
// =============================================================================
// Bit-exact replacements for the TFLM reference int8 kernels that dominate
// the CPU time once FC and BATCH_MATMUL run on the NPU:
//   ADD, SUB, SQUARED_DIFFERENCE  (per-input lookup tables + one requantize)
//   MUL                           (branch-free requantize, 4-D broadcast loops)
//   SOFTMAX                       (exp() table over the 256 possible x - max)
//   MEAN over the last axis       (contiguous row sums, TFLM's float tail)
// Each is called from the matching micro kernel in tflm_patches/ with exactly
// the arguments of the reference function it replaces. Every function returns
// false when it does not cover the case (shape rank > 4, parameters outside
// the proven range, ...); the kernel then runs the original reference code.
// Build with -DAAML_NO_FAST_OPS (project define) to disable all of them.
// Tests: project_tests/fast_ops_test.cc against the unmodified TFLM functions.
// =============================================================================
#ifndef PROJECT_FAST_OPS_H_
#define PROJECT_FAST_OPS_H_

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

// reference_integer_ops::Add / BroadcastAdd4DSlow (int8)
bool fast_add_int8(const tflite::ArithmeticParams& params,
                   const tflite::RuntimeShape& input1_shape, const int8_t* input1_data,
                   const tflite::RuntimeShape& input2_shape, const int8_t* input2_data,
                   const tflite::RuntimeShape& output_shape, int8_t* output_data);

// reference_ops::Sub / BroadcastQuantSubSlow (int8)
bool fast_sub_int8(const tflite::ArithmeticParams& params,
                   const tflite::RuntimeShape& input1_shape, const int8_t* input1_data,
                   const tflite::RuntimeShape& input2_shape, const int8_t* input2_data,
                   const tflite::RuntimeShape& output_shape, int8_t* output_data);

// micro squared_difference.cc, int8 (ElementWise / BroadcastBinaryFunction4DSlow
// with its SquaredDifference function)
bool fast_squared_difference_int8(const tflite::ArithmeticParams& params,
                                  const tflite::RuntimeShape& input1_shape,
                                  const int8_t* input1_data,
                                  const tflite::RuntimeShape& input2_shape,
                                  const int8_t* input2_data,
                                  const tflite::RuntimeShape& output_shape,
                                  int8_t* output_data);

// reference_integer_ops::Mul / BroadcastMul4DSlow (int8)
bool fast_mul_int8(const tflite::ArithmeticParams& params,
                   const tflite::RuntimeShape& input1_shape, const int8_t* input1_data,
                   const tflite::RuntimeShape& input2_shape, const int8_t* input2_data,
                   const tflite::RuntimeShape& output_shape, int8_t* output_data);

// reference_ops::Softmax<int8_t, int8_t>
bool fast_softmax_int8(const tflite::SoftmaxParams& params,
                       const tflite::RuntimeShape& input_shape, const int8_t* input_data,
                       const tflite::RuntimeShape& output_shape, int8_t* output_data);

// reference_ops::QuantizedMeanOrSum<int8_t, int32_t> with compute_sum = false
// (MEAN), when the only reduced axis is the last one.
bool fast_mean_int8(const int8_t* input_data, int32_t input_zero_point, float input_scale,
                    const int* input_dims, int input_num_dims, int8_t* output_data,
                    int32_t output_zero_point, float output_scale, const int* output_dims,
                    int output_num_dims, const int* axis, int num_axis);

// Other element types: never handled here (lets the kernels call it from templates).
template <typename T>
inline bool fast_mean_int8(const T*, int32_t, float, const int*, int, T*, int32_t, float,
                           const int*, int, const int*, int) {
  return false;
}

#endif  // PROJECT_FAST_OPS_H_
