/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/transpose.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "fusion.h"   // AAML final project: BMM_OUT (Platform/sw/project)
#include "npu_api.h"  // AAML final project: NPU path (Platform/sw/project)

namespace tflite {
namespace {

constexpr int kInputLhsTensor = 0;
constexpr int kInputRhsTensor = 1;
constexpr int kOutputTensor = 0;

struct QuantizationOpData {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;  // exponent

  // The range of the fused activation layer. For example for kNone and
  // int8_t these would be -128 and 127.
  int32_t output_activation_min;
  int32_t output_activation_max;

  int32_t lhs_zero_point;
  int32_t rhs_zero_point;
  int32_t output_zero_point;
};

struct OpData {
  QuantizationOpData* quantization;

  // Transpose tensors and state
  TfLiteEvalTensor* lhs_transposed_tensor;
  TfLiteEvalTensor* rhs_transposed_tensor;
  bool rhs_is_transposed;
  bool lhs_is_constant_tensor;
  bool rhs_is_constant_tensor;
};

struct OpContext {
  OpContext(TfLiteContext* context, TfLiteNode* node)
      : params(static_cast<TfLiteBatchMatMulParams*>(node->builtin_data)),
        op_data(static_cast<OpData*>(node->user_data)) {}

  TfLiteBatchMatMulParams* params;
  OpData* op_data;
};

struct PrepareOpContext : OpContext {
  PrepareOpContext(TfLiteContext* context, TfLiteNode* node)
      : OpContext(context, node),
        micro_context_(GetMicroContext(context)),
        lhs(micro_context_->AllocateTempInputTensor(node, kInputLhsTensor)),
        rhs(micro_context_->AllocateTempInputTensor(node, kInputRhsTensor)),
        output(micro_context_->AllocateTempOutputTensor(node, kOutputTensor)) {}

  ~PrepareOpContext() {
    if (lhs != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(lhs);
    }
    if (rhs != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(rhs);
    }
    if (output != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(output);
    }
  }

 private:
  MicroContext* micro_context_;

 public:
  TfLiteTensor* lhs;
  TfLiteTensor* rhs;
  TfLiteTensor* output;
};

struct EvalOpContext : OpContext {
  EvalOpContext(TfLiteContext* context, TfLiteNode* node)
      : OpContext(context, node),
        lhs(tflite::micro::GetEvalInput(context, node, kInputLhsTensor)),
        rhs(tflite::micro::GetEvalInput(context, node, kInputRhsTensor)),
        output(tflite::micro::GetEvalOutput(context, node, kOutputTensor)) {}

  const TfLiteEvalTensor* lhs;
  const TfLiteEvalTensor* rhs;
  TfLiteEvalTensor* output;
};

TfLiteStatus ReshapeOutputTensor(TfLiteContext* context, TfLiteNode* node,
                                 const RuntimeShape& extended_lhs_shape,
                                 const RuntimeShape& extended_rhs_shape,
                                 bool adj_x, bool adj_y, int output_rank,
                                 TfLiteTensor* output) {
  int64_t orig_size = NumElements(output);

  // make sure the new output dims rank does not exceed the original rank
  TF_LITE_ENSURE(context, output_rank <= NumDimensions(output));

  // make sure output tensor dims are not in the FlatBuffer
  TfLiteEvalTensor* output_eval =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  TF_LITE_ENSURE_OK(context, tflite::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));

  // Fill in any broadcast dimensions.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    int broadcast_dim = lhs_dim;
    if ((lhs_dim != rhs_dim) && (lhs_dim == 1)) {
      broadcast_dim = rhs_dim;
    }
    output->dims->data[i] = broadcast_dim;
  }
  // Fill in the matmul dimensions.
  int lhs_rows_index = adj_x ? output_rank - 1 : output_rank - 2;
  int rhs_cols_index = adj_y ? output_rank - 2 : output_rank - 1;

  output->dims->data[output_rank - 2] = extended_lhs_shape.Dims(lhs_rows_index);
  output->dims->data[output_rank - 1] = extended_rhs_shape.Dims(rhs_cols_index);
  output->dims->size = output_rank;

  // Check that output tensor has not been resized
  // since TFLM doesn't support tensor resizing.
  TF_LITE_ENSURE_EQ(context, orig_size, NumElements(output));

  return kTfLiteOk;
}

TfLiteEvalTensor* AllocInitTransposeTensorFromTfLiteTensor(
    TfLiteContext* context, const TfLiteTensor& tensor) {
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteEvalTensor* eval_tensor = static_cast<TfLiteEvalTensor*>(
      micro_context->AllocatePersistentBuffer(sizeof(TfLiteEvalTensor)));
  if (eval_tensor == nullptr) {
    return nullptr;
  }

  eval_tensor->type = tensor.type;

  const int tensor_rank = NumDimensions(&tensor);
  const size_t eval_dims_size = TfLiteIntArrayGetSizeInBytes(tensor_rank);
  eval_tensor->dims = static_cast<TfLiteIntArray*>(
      micro_context->AllocatePersistentBuffer(eval_dims_size));
  if (eval_tensor->dims == nullptr) {
    return nullptr;
  }
  eval_tensor->dims->size = tensor_rank;
  for (int i = 0; i < tensor_rank - 2; ++i) {
    eval_tensor->dims->data[i] = tensor.dims->data[i];
  }
  // Swap last two dimensions.
  eval_tensor->dims->data[tensor_rank - 2] = tensor.dims->data[tensor_rank - 1];
  eval_tensor->dims->data[tensor_rank - 1] = tensor.dims->data[tensor_rank - 2];

  const size_t eval_data_size = static_cast<size_t>(NumElements(&tensor)) *
                                TfLiteTypeGetSize(tensor.type);
  eval_tensor->data.data =
      micro_context->AllocatePersistentBuffer(eval_data_size);
  if (eval_tensor->data.data == nullptr) {
    return nullptr;
  }

  return eval_tensor;
}

// Initializes tensors to store transposed operands.
// Allocate storage for hybrid quantization if needed.
// Allocate normal quantization data if needed.
TfLiteStatus InitializeTemporaries(TfLiteContext* context, TfLiteNode* node,
                                   const PrepareOpContext& op_context) {
  OpData* op_data = op_context.op_data;
  const TfLiteTensor* lhs = op_context.lhs;
  const TfLiteTensor* rhs = op_context.rhs;
  MicroContext* micro_context = GetMicroContext(context);

  op_data->quantization = nullptr;
  op_data->lhs_transposed_tensor = nullptr;
  op_data->rhs_transposed_tensor = nullptr;

  if (lhs->type == kTfLiteInt8 || lhs->type == kTfLiteInt16) {
    op_data->quantization = static_cast<decltype(op_data->quantization)>(
        micro_context->AllocatePersistentBuffer(
            sizeof(*op_data->quantization)));
    TF_LITE_ENSURE(context, op_data->quantization != nullptr);
  }

  // tensor for Transposed LHS;
  if (op_context.params->adj_x) {
    op_data->lhs_transposed_tensor =
        AllocInitTransposeTensorFromTfLiteTensor(context, *lhs);
    TF_LITE_ENSURE(context, op_data->lhs_transposed_tensor != nullptr);
  }

  // We need a buffer for the RHS if we need to transpose the RHS. We
  // transpose by default, so that the two inputs (LHS and RHS) are in a proper
  // layout for our fast matrix multiplication routines. If the transpose flag
  // is set by the caller, the data is already in the desired layout.
  if (!op_context.params->adj_y) {
    op_data->rhs_transposed_tensor =
        AllocInitTransposeTensorFromTfLiteTensor(context, *rhs);
    TF_LITE_ENSURE(context, op_data->rhs_transposed_tensor != nullptr);
  }

  return kTfLiteOk;
}

template <typename Scalar>
void TransposeRowsColumnsImpl(const TfLiteEvalTensor& tensor_in,
                              TfLiteEvalTensor* tensor_out) {
  const Scalar* input = tflite::micro::GetTensorData<Scalar>(&tensor_in);
  Scalar* output = tflite::micro::GetTensorData<Scalar>(tensor_out);
  RuntimeShape transposed_shape(tflite::micro::GetTensorShape(&tensor_in));
  RuntimeShape shape(transposed_shape);
  TransposeParams params;
  const int rank = shape.DimensionsCount();
  params.perm_count = rank;
  for (int i = 0; i < rank - 2; ++i) {
    params.perm[i] = i;
  }
  // Transpose the last two dimensions.
  params.perm[rank - 2] = rank - 1;
  params.perm[rank - 1] = rank - 2;
  transposed_shape.SetDim(rank - 1, shape.Dims(rank - 2));
  transposed_shape.SetDim(rank - 2, shape.Dims(rank - 1));
  reference_ops::Transpose(params, shape, input, transposed_shape, output);
}

TfLiteStatus TransposeRowsColumns(const TfLiteEvalTensor& tensor_in,
                                  TfLiteEvalTensor* tensor_out) {
  if (tensor_in.type == kTfLiteFloat32) {
    TransposeRowsColumnsImpl<float>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else if (tensor_in.type == kTfLiteInt8) {
    TransposeRowsColumnsImpl<int8_t>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else if (tensor_in.type == kTfLiteInt16) {
    TransposeRowsColumnsImpl<int16_t>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else {
    MicroPrintf(
        "BATCH_MATMUL can only transpose tensors with FLOAT32, INT8, INT16 "
        "type.");
  }
  return kTfLiteError;
}

RuntimeShape SwapRowColumnDims(const RuntimeShape& shape) {
  RuntimeShape swapped_shape(shape);
  const int32_t dims = shape.DimensionsCount();
  swapped_shape.SetDim(dims - 2, shape.Dims(dims - 1));
  swapped_shape.SetDim(dims - 1, shape.Dims(dims - 2));
  return swapped_shape;
}

void* BatchMatMulInit(TfLiteContext* context, const char* buffer,
                      size_t length) {
  // This is a builtin op, so we don't use the contents in 'buffer', if any.
  // Instead, we allocate a new object to carry information from Prepare() to
  // Eval().
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  MicroContext* micro_context = GetMicroContext(context);
  return micro_context->AllocatePersistentBuffer(sizeof(OpData));
}

TfLiteStatus BatchMatMulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  PrepareOpContext op_context(context, node);
  const TfLiteTensor* lhs_data = op_context.lhs;
  TF_LITE_ENSURE(context, lhs_data != nullptr);
  const TfLiteTensor* rhs_data = op_context.rhs;
  TF_LITE_ENSURE(context, rhs_data != nullptr);
  TfLiteTensor* output = op_context.output;
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE(context, lhs_data->type == kTfLiteFloat32 ||
                              lhs_data->type == kTfLiteInt8 ||
                              lhs_data->type == kTfLiteInt16);
  TF_LITE_ENSURE(context, rhs_data->type == kTfLiteFloat32 ||
                              rhs_data->type == kTfLiteInt8 ||
                              rhs_data->type == kTfLiteInt16);
  // Both inputs should be of the same type.
  // Hybrid input (FLOAT32 LHS, INT8 RHS) is not supported.
  TF_LITE_ENSURE(context, lhs_data->type == rhs_data->type);
  // LHS input must match output type.  INT32 output not supported.
  TF_LITE_ENSURE(context, lhs_data->type == output->type);

  const int lhs_rank = NumDimensions(lhs_data);
  const int rhs_rank = NumDimensions(rhs_data);
  // Support dimensions between 2 and 5, inclusive.
  TF_LITE_ENSURE(context, lhs_rank >= 2);
  TF_LITE_ENSURE(context, lhs_rank <= 5);
  TF_LITE_ENSURE(context, rhs_rank >= 2);
  TF_LITE_ENSURE(context, rhs_rank <= 5);

  TF_LITE_ENSURE_OK(context, InitializeTemporaries(context, node, op_context));

  OpData* op_data = op_context.op_data;
  // If the RHS is constant, we only transpose once.
  op_data->rhs_is_transposed = false;
  op_data->lhs_is_constant_tensor = IsConstantTensor(lhs_data);
  op_data->rhs_is_constant_tensor = IsConstantTensor(rhs_data);

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (lhs_data->type == kTfLiteInt8 || lhs_data->type == kTfLiteInt16) {
    TF_LITE_ENSURE(context, op_data->quantization != nullptr);
    double real_multiplier = 0.0;
    TF_LITE_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
        context, lhs_data, rhs_data, output, &real_multiplier));
    QuantizeMultiplier(real_multiplier,
                       &op_data->quantization->output_multiplier,
                       &op_data->quantization->output_shift);
    // BatchMatMul has no fused activation functions. Therefore, set
    // output activation min and max to min and max of int8_t or int16_t type.
    if (lhs_data->type == kTfLiteInt8) {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int8_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int8_t>::max();
    } else {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int16_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int16_t>::max();

      TF_LITE_ENSURE_EQ(context, lhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, rhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, output->params.zero_point, 0);
    }

    op_data->quantization->lhs_zero_point = lhs_data->params.zero_point;
    op_data->quantization->rhs_zero_point = rhs_data->params.zero_point;
    op_data->quantization->output_zero_point = output->params.zero_point;
  }

  const int output_rank = std::max(lhs_rank, rhs_rank);
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(lhs_data));
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(rhs_data));

  // Ensure any batch dimensions obey broacasting rules.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    if (lhs_dim != rhs_dim) {
      if (lhs_dim != 1) {
        TF_LITE_ENSURE_EQ(context, rhs_dim, 1);
      }
    }
  }
  bool adj_x = op_context.params->adj_x;
  bool adj_y = op_context.params->adj_y;
  // Ensure other dimensions work for matrix multiplication.
  int accum_dim_lhs = adj_x ? extended_lhs_shape.Dims(output_rank - 2)
                            : extended_lhs_shape.Dims(output_rank - 1);
  int accum_dim_rhs = adj_y ? extended_rhs_shape.Dims(output_rank - 1)
                            : extended_rhs_shape.Dims(output_rank - 2);

  TF_LITE_ENSURE_EQ(context, accum_dim_lhs, accum_dim_rhs);
  TfLiteStatus status =
      ReshapeOutputTensor(context, node, extended_lhs_shape, extended_rhs_shape,
                          adj_x, adj_y, output_rank, output);
  return status;
}

TfLiteStatus EvalInt8(TfLiteContext* context, const OpData& data,
                      const RuntimeShape& lhs_shape,
                      const TfLiteEvalTensor& lhs,
                      const RuntimeShape& rhs_shape,
                      const TfLiteEvalTensor& rhs,
                      const RuntimeShape& output_shape,
                      TfLiteEvalTensor* output) {
  TF_LITE_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int8_t, int32_t>(
      op_params, rhs_shape, tflite::micro::GetTensorData<int8_t>(&rhs),
      lhs_shape, tflite::micro::GetTensorData<int8_t>(&lhs), output_shape,
      tflite::micro::GetTensorData<int8_t>(output));

  return kTfLiteOk;
}

TfLiteStatus EvalInt16(TfLiteContext* context, const OpData& data,
                       const RuntimeShape& lhs_shape,
                       const TfLiteEvalTensor& lhs,
                       const RuntimeShape& rhs_shape,
                       const TfLiteEvalTensor& rhs,
                       const RuntimeShape& output_shape,
                       TfLiteEvalTensor* output) {
  TF_LITE_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int16_t, int64_t>(
      op_params, rhs_shape, tflite::micro::GetTensorData<int16_t>(&rhs),
      lhs_shape, tflite::micro::GetTensorData<int16_t>(&lhs), output_shape,
      tflite::micro::GetTensorData<int16_t>(output));

  return kTfLiteOk;
}

// AAML final project: LHS rows all equal to one row whose K values are all p
// (ATTN with a constant softmax input). Then for every batch b and column c
//   acc = sum_k (p + b_off) * (y_b[k][c] + a_off) = (p + b_off) * (S_bc + K * a_off),
// S_bc the column sum of y_b, the same integers as the NPU / TFLM add up, and
// the output is TFLM's requantize of acc, the same in every row. Computed on
// the CPU from the column sums; row 0 only when the FC after BMM_OUT takes
// row 0 alone (aaml_fusion_bmm_row0_only), else every row. false: nothing
// written (the row is not all p, or too wide).
bool AamlBmmUniform(TfLiteContext* context, TfLiteNode* node, const int8_t* staged,
                    const int8_t* x, const int8_t* y, int8_t* dst, int batches, int R, int C,
                    int K, const NpuQuant& q, size_t bstride, bool to_merged) {
  (void)x;
  static int8_t row0[4096];
  if ((size_t)batches * C > sizeof(row0)) return false;
  const int8_t p = staged[0];
  for (int k = 1; k < K; ++k)
    if (staged[k] != p) return false;
  // Every column sum before any write: dst may share bytes with y (BMM_OUT).
  const int32_t lhs = p + q.b_offset;
  // SWAR: 32 columns at a time as 8 words; bytes + 128 (unsigned) added in
  // 16-bit lanes, even and odd bytes apart (K <= 257: K * 255 < 2^16).
  const bool swar = (C % 32) == 0 && ((uintptr_t)y & 3u) == 0 && K <= 257;
  for (int b = 0; b < batches; ++b) {
    const int8_t* yb = y + (size_t)b * K * C;
    int32_t sum[256];
    for (int c0 = 0; c0 < C; c0 += 256) {
      const int cn = C - c0 < 256 ? C - c0 : 256;
      if (swar) {
        typedef uint32_t __attribute__((may_alias)) u32a;
        for (int j0 = 0; j0 < cn; j0 += 32) {
          uint32_t ev[8] = {0, 0, 0, 0, 0, 0, 0, 0}, od[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int k = 0; k < K; ++k) {
            const u32a* w = (const u32a*)(yb + (size_t)k * C + c0 + j0);
            for (int j = 0; j < 8; ++j) {
              const uint32_t u = w[j] ^ 0x80808080u;
              ev[j] += u & 0x00ff00ffu;
              od[j] += (u >> 8) & 0x00ff00ffu;
            }
          }
          for (int j = 0; j < 8; ++j) {   // little endian: byte i of word j = column 4j + i
            sum[j0 + 4 * j + 0] = (int32_t)(ev[j] & 0xffffu) - 128 * K;
            sum[j0 + 4 * j + 1] = (int32_t)(od[j] & 0xffffu) - 128 * K;
            sum[j0 + 4 * j + 2] = (int32_t)(ev[j] >> 16) - 128 * K;
            sum[j0 + 4 * j + 3] = (int32_t)(od[j] >> 16) - 128 * K;
          }
        }
      } else {
        for (int c = 0; c < cn; ++c) sum[c] = 0;
        for (int k = 0; k < K; ++k) {
          const int8_t* yr = yb + (size_t)k * C + c0;
          for (int c = 0; c < cn; ++c) sum[c] += yr[c];
        }
      }
      for (int c = 0; c < cn; ++c) {
        const int32_t acc = lhs * (sum[c] + K * q.a_offset);
        int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, q.output_multiplier,
                                                          q.output_shift) + q.output_offset;
        v = v < q.act_min ? q.act_min : v;
        v = v > q.act_max ? q.act_max : v;
        row0[(size_t)b * C + c0 + c] = (int8_t)v;
      }
    }
  }
  aaml_fusion_stats.bmm_colsum++;
  if (to_merged) {   // [R][batches * C]: one row of batches * C bytes
    const size_t w = (size_t)batches * C;
    memcpy(dst, row0, w);
    if (aaml_fusion_bmm_row0_only(context, node, R, (int)w)) return true;
    for (int r = 1; r < R; ++r) memcpy(dst + (size_t)r * w, row0, w);
    return true;
  }
  for (int b = 0; b < batches; ++b)
    for (int r = 0; r < R; ++r) memcpy(dst + (size_t)b * bstride + (size_t)r * C, row0 + (size_t)b * C, (size_t)C);
  return true;
}

// AAML final project: int8, adj_x = adj_y = false, no broadcasting. Each
// slice goes to the NPU with RHS as it is ([K][C]); npu_bmm_int8_kn builds
// the transposed operand itself, so TransposeRowsColumns (a full generic
// transpose of RHS every call) is skipped. false: nothing usable was written,
// the caller runs the original path (which rewrites the whole output).
// Outputs of the compact hand-off's distinct rows (BERT: at most 8 * 125 * 64).
int8_t g_bmm_comp[1 << 17] __attribute__((aligned(64)));

bool AamlBmmInt8KN(TfLiteContext* context, TfLiteNode* node, const OpData& data,
                   const RuntimeShape& lhs_shape,
                   const TfLiteEvalTensor& lhs, const RuntimeShape& rhs_shape,
                   const TfLiteEvalTensor& rhs, TfLiteEvalTensor* output,
                   const int8_t* staged, int staged_stride, int staged_rows,
                   int staged_uniform) {
  if (data.quantization == nullptr) return false;
  const int n = lhs_shape.DimensionsCount();
  if (n < 2 || rhs_shape.DimensionsCount() != n) return false;
  int batches = 1;
  for (int i = 0; i < n - 2; ++i) {
    if (lhs_shape.Dims(i) != rhs_shape.Dims(i)) return false;
    batches *= lhs_shape.Dims(i);
  }
  const int R = lhs_shape.Dims(n - 2), K = lhs_shape.Dims(n - 1);
  const int C = rhs_shape.Dims(n - 1);
  if (rhs_shape.Dims(n - 2) != K ||
      tflite::micro::GetTensorShape(output).FlatSize() != batches * R * C)
    return false;
  // TFLM's int8 path: the transposed RHS gets weights_offset (-rhs_zp), the
  // LHS gets input_offset (-lhs_zp).
  const NpuQuant q = {-data.quantization->rhs_zero_point, -data.quantization->lhs_zero_point,
                      data.quantization->output_zero_point,
                      data.quantization->output_multiplier, data.quantization->output_shift,
                      data.quantization->output_activation_min,
                      data.quantization->output_activation_max};
  const int8_t* x = tflite::micro::GetTensorData<int8_t>(&lhs);
  const int8_t* y = tflite::micro::GetTensorData<int8_t>(&rhs);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
  // BMM_OUT (fusion.cc): write [R][batches * C] (the TRANSPOSE [0, 2, 1, 3] +
  // RESHAPE after this op) instead of [batches][R][C]. That buffer may share
  // bytes with x or y, so every operand is staged before the first write.
  int8_t* merged = nullptr;
  int heads = 0;
  const bool to_merged = aaml_fusion_bmm_target(context, node, &merged, &heads) &&
                         heads == batches;
  // ATTN hand-off (fusion.cc): LHS already padded to the NPU's stride.
  if (staged && (staged_stride != ((K + 3) & ~3) || staged_rows != batches * R)) return false;
  int8_t* dst = to_merged ? merged : out;
  const size_t bstride = to_merged ? (size_t)C : (size_t)R * C;
  const int ldo = to_merged ? batches * C : 0;
  // Compact hand-off: each batch's distinct LHS rows only (run_attn). The
  // NPU computes them into g_bmm_comp, the CPU copies each output row to
  // every row that has that LHS row. Must not fall through to the paths
  // below (they read staged as full rows): false = released unused.
  int cb = 0, cr = 0;
  const uint16_t *cn = nullptr, *cbase = nullptr, *cslot = nullptr;
  if (staged && aaml_fusion_staged_compact(node, &cb, &cr, &cn, &cbase, &cslot)) {
    if (cb != batches || cr != R) return false;
    const int K4 = (K + 3) & ~3;
    const int total = cbase[batches - 1] + cn[batches - 1];
    if ((size_t)total * C > sizeof(g_bmm_comp)) return false;
    for (int b = 0; b < batches; ++b)
      if (!npu_bmm_int8_kn_batch(x, y + (size_t)b * K * C, g_bmm_comp + (size_t)cbase[b] * C, 1,
                                 cn[b], C, K, q, 0, 0, false, staged + (size_t)cbase[b] * K4))
        return false;   // dst not written yet
    const size_t row_stride = to_merged ? (size_t)batches * C : (size_t)C;
    for (int b = 0; b < batches; ++b) {
      int8_t* base = dst + (size_t)b * bstride;
      const int8_t* src = g_bmm_comp + (size_t)cbase[b] * C;
      for (int r = 0; r < R; ++r)
        memcpy(base + (size_t)r * row_stride, src + (size_t)cslot[b * R + r] * C, (size_t)C);
    }
    aaml_fusion_stats.bmm_compact++;
    if (to_merged) aaml_fusion_bmm_done(node);
    return true;
  }
  if (staged && staged_uniform >= 1 && AamlBmmUniform(context, node, staged, x, y, dst, batches,
                                                        R, C, K, q, bstride, to_merged)) {
    aaml_fusion_stats.bmm_uniform++;
  } else if (staged && staged_uniform >= batches) {
    // Every LHS row is the same row (staged rows 0..batches-1 hold it, K4
    // apart = one row per batch): each batch's output is one row repeated R
    // times, so the NPU computes row 0 of every batch and the CPU copies it.
    if (!npu_bmm_int8_kn_batch(x, y, dst, batches, 1, C, K, q, bstride, ldo, to_merged,
                               staged))
      return false;
    const size_t row_stride = to_merged ? (size_t)batches * C : (size_t)C;
    const size_t row_bytes = to_merged ? (size_t)batches * C : (size_t)C;
    const int groups = to_merged ? 1 : batches;   // merged: row 0 spans all batches
    for (int b = 0; b < groups; ++b) {
      int8_t* base = dst + (size_t)b * bstride;
      for (int r = 1; r < R; ++r) memcpy(base + (size_t)r * row_stride, base, row_bytes);
    }
    aaml_fusion_stats.bmm_uniform++;
  } else if (staged && staged_uniform > 0) {
    return false;   // too few staged rows: the original path (release writes LHS)
  } else if (!npu_bmm_int8_kn_batch(x, y, dst, batches, R, C, K, q, bstride, ldo, to_merged,
                                    staged)) {
    return false;
  }
  if (to_merged) aaml_fusion_bmm_done(node);
  return true;
}

// Perform a batch matrix multiply on
// LHS <..., A, B>  X  RHS<..., B, C>
// where the leading dimensions of LHS and RHS obey broadcasting rules
// (this Op will apply broadcasting rules).
// We assume that LHS and RHS are both row oriented (adjacent values in memory
// are in the same row) and will output in the same memory layout. However,
// our fast GEMM libraries assume RCC layout (LHS row oriented,
// RHS column oriented, output column oriented). Therefore, we perform
// RHS <..., C, B> X LHS <..., B, A>
// where output is a C X A column-oriented, which is equivalent to
// A X C row-oriented.
TfLiteStatus BatchMatMulEval(TfLiteContext* context, TfLiteNode* node) {
  // AAML final project: Q*K^T of an attention whose softmax input is one
  // constant: the scores are never read (fusion.cc, dead_skip).
  if (aaml_fusion_skip_dead(context, node)) return kTfLiteOk;
  EvalOpContext op_context(context, node);
  OpData* op_data = op_context.op_data;
  const TfLiteEvalTensor* lhs = op_context.lhs;
  const TfLiteEvalTensor* rhs = op_context.rhs;
  TfLiteEvalTensor* output = op_context.output;
  RuntimeShape orig_lhs_shape = tflite::micro::GetTensorShape(lhs);
  RuntimeShape orig_rhs_shape = tflite::micro::GetTensorShape(rhs);

  bool adj_y = op_context.params->adj_y;
  bool adj_x = op_context.params->adj_x;

  // Compress BatchMatMul when third from last RHS dimension is one.
  int32_t rhs_dims_count = orig_rhs_shape.DimensionsCount();
  int32_t lhs_dims_count = orig_lhs_shape.DimensionsCount();
  // Compress ops where rhs shape is [..., 1, X, Y] and lhs shape is
  // [..., Q, R, S] which is equivalent to rhs: [..., X, Y] and
  // lhs: [..., Q * R, S].
  if (rhs_dims_count > 2 && lhs_dims_count > 2) {
    int rhs_one = orig_rhs_shape.DimsData()[rhs_dims_count - 3];
    if (rhs_one == 1) {
      int32_t* lhs_dims = orig_lhs_shape.DimsData();
      int32_t* rhs_dims = orig_rhs_shape.DimsData();
      RuntimeShape tmp_l(lhs_dims_count - 1, lhs_dims);
      tmp_l.SetDim(lhs_dims_count - 3,
                   lhs_dims[lhs_dims_count - 3] * lhs_dims[lhs_dims_count - 2]);
      tmp_l.SetDim(lhs_dims_count - 2, lhs_dims[lhs_dims_count - 1]);
      orig_lhs_shape.ReplaceWith(tmp_l.DimensionsCount(), tmp_l.DimsData());
      RuntimeShape tmp_r(rhs_dims_count - 1, orig_rhs_shape.DimsData());
      tmp_r.SetDim(rhs_dims_count - 3, rhs_dims[rhs_dims_count - 2]);
      tmp_r.SetDim(rhs_dims_count - 2, rhs_dims[rhs_dims_count - 1]);
      orig_rhs_shape.ReplaceWith(tmp_r.DimensionsCount(), tmp_r.DimsData());
      rhs_dims_count = orig_rhs_shape.DimensionsCount();
      lhs_dims_count = orig_lhs_shape.DimensionsCount();
    }
  }

  // AAML final project: an ATTN chain may have left LHS in its own padded
  // buffer instead of the tensor (fusion.cc hand-off); release it either way.
  int staged_stride = 0, staged_rows = 0, staged_uniform = 0;
  const int8_t* staged =
      lhs->type == kTfLiteInt8
          ? aaml_fusion_staged_input(context, node, &staged_stride, &staged_rows,
                                     &staged_uniform)
          : nullptr;
  if (lhs->type == kTfLiteInt8 && rhs->type == kTfLiteInt8 &&
      output->type == kTfLiteInt8 && !adj_x && !adj_y &&
      AamlBmmInt8KN(context, node, *op_data, orig_lhs_shape, *lhs, orig_rhs_shape, *rhs,
                    output, staged, staged_stride, staged_rows, staged_uniform)) {
    if (staged) aaml_fusion_staged_release(context, node, true);
    return kTfLiteOk;
  }
  if (staged) aaml_fusion_staged_release(context, node, false);   // writes LHS

  TfLiteEvalTensor* rhs_tensor = adj_y ? const_cast<TfLiteEvalTensor*>(rhs)
                                       : op_data->rhs_transposed_tensor;
  TfLiteEvalTensor* lhs_tensor = adj_x ? op_data->lhs_transposed_tensor
                                       : const_cast<TfLiteEvalTensor*>(lhs);
  TF_LITE_ENSURE(context, rhs_tensor != nullptr);
  TF_LITE_ENSURE(context, lhs_tensor != nullptr);
  if (!adj_y) {
    // TODO(b/154760341): Constant tensors should already be transposed, but
    // we transpose once if necessary for now.
    if (!(op_data->rhs_is_constant_tensor && op_data->rhs_is_transposed)) {
      TransposeRowsColumns(*rhs, rhs_tensor);
      op_data->rhs_is_transposed = true;
    }
  }
  if (adj_x) {
    TransposeRowsColumns(*lhs, lhs_tensor);
  }
  RuntimeShape rhs_shape =
      adj_y ? orig_rhs_shape : SwapRowColumnDims(orig_rhs_shape);
  RuntimeShape lhs_shape =
      adj_x ? orig_lhs_shape : SwapRowColumnDims(orig_lhs_shape);

  switch (lhs->type) {
    case kTfLiteFloat32:
      // Note we pass RHS args first, LHS args second. See note above.
      reference_ops::BatchMatMul(
          rhs_shape, tflite::micro::GetTensorData<float>(rhs_tensor), lhs_shape,
          tflite::micro::GetTensorData<float>(lhs_tensor),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8:
      return EvalInt8(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                      *rhs_tensor, tflite::micro::GetTensorShape(output),
                      output);
    case kTfLiteInt16:
      return EvalInt16(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                       *rhs_tensor, tflite::micro::GetTensorShape(output),
                       output);
    default:
      MicroPrintf("BATCH_MATMUL doesn't support input type %s",
                  TfLiteTypeGetName(lhs->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_BATCH_MATMUL() {
  return tflite::micro::RegisterOp(BatchMatMulInit, BatchMatMulPrepare,
                                   BatchMatMulEval);
}

}  // namespace tflite
