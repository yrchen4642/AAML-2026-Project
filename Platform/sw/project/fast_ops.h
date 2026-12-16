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

#include <stddef.h>
#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

// How many ADD / SUB / SQD calls ran entirely on the 2-D table (equal-size
// inputs, one side with few values; see fast_ops.cc). For tests and stats.
unsigned fast_pair_lut_uses();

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
// The same on outer_size rows of depth values (used by fusion.cc). Input and
// output must not overlap.
bool fast_softmax_rows(const tflite::SoftmaxParams& params, const int8_t* input_data,
                       int8_t* output_data, int outer_size, int depth);
// fast_softmax_rows on lut[x + 128] for every input x (one int8 -> int8
// table in front of the softmax, e.g. ATTN's MUL / ADD / ADD), rows in_stride
// / out_stride bytes apart; depth <= kSoftmaxMappedMaxDepth. Bit-identical to
// mapping each row and calling fast_softmax_rows; output must not overlap input.
const int kSoftmaxMappedMaxDepth = 1024;
const int kSoftmaxFewD = 16;   // up to this many d with an output above -128: per-row table
// flat_rows != nullptr: a row whose outputs are all one value (every input in
// one plateau of lut) is not written: flat_rows[i] = 1 and *flat_value is that
// value (the same for every such row); other rows are written, flat_rows[i] = 0.
bool fast_softmax_rows_mapped(const tflite::SoftmaxParams& params, const int8_t* lut,
                              const int8_t* input_data, int in_stride, int8_t* output_data,
                              int out_stride, int outer_size, int depth,
                              uint8_t* flat_rows = nullptr, int8_t* flat_value = nullptr);

// reference_ops::Transpose for int8 when the last dimensions keep their
// place (perm[i] == i at the end) and span at least 8 bytes: whole blocks
// are copied instead of single elements. Input and output must not overlap.
bool fast_transpose_int8(const tflite::TransposeParams& params,
                         const tflite::RuntimeShape& input_shape, const int8_t* input_data,
                         const tflite::RuntimeShape& output_shape, int8_t* output_data);

// One MEAN output from its int32 sum: QuantizedMeanOrSum's per-output float code.
int8_t fast_mean_quantize(int32_t sum, size_t num_elements_in_axis, int32_t input_zero_point,
                          float input_scale, int32_t output_zero_point, float output_scale);

// fast_mean_quantize for one MEAN, set up once, bit-identical to the float
// code without running it (rv32im has no FPU: the float code costs thousands
// of cycles per output). When n is a power of two the float code's two
// roundings are reproduced exactly in integers. Otherwise integer (Q32) math
// is used, and only when the exact value lies so close to a rounding boundary
// (x.5) that the float code's rounding error could decide the result, or
// outside the checked ranges, the float code runs itself.
struct MeanQuant {
  int32_t in_zp, out_zp;
  float in_scale, out_scale;
  size_t n;
  bool fast;
  int64_t k;   // scale / n, Q32
  int64_t b;   // bias, Q32
  // n a power of two: sum / n is exact in float, so the float code has two
  // roundings only (* scale, + bias), done here exactly in integers.
  bool exact;
  int lg;              // n = 2^lg
  int32_t sm, bm;      // scale = sm * 2^se, bias = bm * 2^be (signed mantissas)
  int se, be;
};
void mean_quant_init(MeanQuant& m, size_t num_elements_in_axis, int32_t input_zero_point,
                     float input_scale, int32_t output_zero_point, float output_scale);
int8_t mean_quant(const MeanQuant& m, int32_t sum);
unsigned mean_quant_slow_count();   // outputs that took the float code

// mean_quant is monotone in sum (every step of the float code is), so all
// sums between two sums with the same output have that output too. MeanCache
// keeps, per output value, the smallest and largest sum seen with it; a sum
// inside one of those ranges needs no rounding work. An estimate (Q16 of the
// Q32 constants) only picks which ranges to look at, so the result stays
// mean_quant's whatever the estimate. Set it up again for another MeanQuant.
struct MeanCache {
  bool on;
  int32_t k16, zp;
  int64_t b16;
  int32_t lo[256], hi[256];   // index out + 128; lo > hi: none seen yet
};
void mean_cache_init(MeanCache& c, const MeanQuant& m);
int8_t mean_cached(const MeanQuant& m, MeanCache& c, int32_t sum);
void mean_cache_counts(unsigned* hits, unsigned* misses);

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
