// =============================================================================
// fusion.h  —  AAML 2026 Final Project: bit-exact fusion of BERT int8 op chains
// =============================================================================
// Chains of consecutive int8 ops are computed in one pass by the first
// op of the chain; the other ops of the chain then return without doing
// anything (NPU_README.md section 13):
//
//   LN_TAIL   MUL(rs[R,1], gamma[C]) -> MUL(x, .) , MUL(mean[R,1], .)
//             -> SUB(beta[C], .) -> ADD           (second half of LayerNorm)
//   SQD_MEAN  SQUARED_DIFFERENCE(x, mean[R,1]) -> MEAN(last axis)
//   ATTN      MUL(scores, scalar) -> ADD(., mask[C]) -> ADD(., scalar) -> SOFTMAX
//   FC_HEADS  FULLY_CONNECTED -> RESHAPE [1, N, Hn, H] -> TRANSPOSE [0, 2, 1, 3]:
//             the NPU writes the TRANSPOSE output directly (aaml_fusion_fc)
//   BMM_OUT   BATCH_MATMUL -> TRANSPOSE [0, 2, 1, 3] -> RESHAPE: the NPU writes
//             the RESHAPE output directly (aaml_fusion_bmm_target)
//   FC_SP     FULLY_CONNECTED (ReLU) -> FULLY_CONNECTED: not fused, both outputs
//             are written; the second skips the zeros the first one recorded
//             in the NPU (v3 Opt K, NPU_README.md section 27)
//
// Every intermediate value is rounded to int8 exactly as the TFLM reference
// kernel does it, with the parameters the kernels computed in their own
// Prepare (registered through the aaml_fusion_register_* calls below), so the
// result is byte-identical to running the ops one by one. A chain is fused
// only when the model graph proves it safe: the ops are consecutive, every
// intermediate tensor is used only inside the chain, the shapes and types fit
// and the parameters are inside what fast_math.h handles. Anything else runs
// unfused.
//
// -DAAML_NO_FUSION disables it at build time; aaml_fusion_enabled at run time.
// =============================================================================
#ifndef AAML_FUSION_H
#define AAML_FUSION_H

#include <stdint.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

enum AamlOpKind {
  kAamlNone = 0,
  kAamlMul,
  kAamlAdd,
  kAamlSub,
  kAamlSqDiff,
  kAamlSoftmax,
  kAamlMean,
  kAamlRsqrt,
};

// Called at the end of each patched kernel's Prepare, with the parameters its
// Eval will use (the same ArithmeticParams / SoftmaxParams / MEAN data).
void aaml_fusion_register_arith(const TfLiteNode* node, AamlOpKind kind,
                                const tflite::ArithmeticParams& params);
void aaml_fusion_register_softmax(const TfLiteNode* node, const tflite::SoftmaxParams& params);
void aaml_fusion_register_mean(const TfLiteNode* node, int32_t input_zp, float input_scale,
                               int32_t output_zp, float output_scale, int num_axis);
// RSQRT int8 (elementwise.cc): OpDataAbsRsqrt's offsets, multiplier, shift.
void aaml_fusion_register_rsqrt(const TfLiteNode* node, int32_t input_offset,
                                int32_t output_offset, int32_t multiplier, int shift);

// FULLY_CONNECTED int8 with a constant filter [M][K] (fully_connected.cc): packs
// the filter for FC_SP when the input can be a ReLU output (input_offset 128).
void aaml_fusion_register_fc(const int8_t* filter, int M, int K, int32_t filter_offset,
                             int32_t input_offset);

// Called first thing in each patched kernel's int8 Eval. true: the op is done
// (it computed its whole chain, or an earlier op of its chain already did);
// the kernel returns kTfLiteOk. false: run the op as usual.
bool aaml_fusion_eval(TfLiteContext* context, const TfLiteNode* node);

// FC_HEADS (FULLY_CONNECTED -> RESHAPE [1, N, Hn, H] -> TRANSPOSE [0, 2, 1, 3]):
// called by the FC kernel's int8 Eval with the params it would use. true: the
// NPU wrote the TRANSPOSE output directly (RESHAPE and TRANSPOSE then skip
// through aaml_fusion_eval); false: run the FC as usual.
bool aaml_fusion_fc(TfLiteContext* context, const TfLiteNode* node,
                    const tflite::FullyConnectedParams& params);

// BMM_OUT (BATCH_MATMUL [1, Hn, N, H] -> TRANSPOSE [0, 2, 1, 3] -> RESHAPE
// [..., N, Hn * H]): the BMM kernel asks where to write. true: *out is the
// RESHAPE output, head b goes to out + b * H with rows Hn * H apart, and
// *heads = Hn; after writing all of it the kernel calls aaml_fusion_bmm_done
// (TRANSPOSE and RESHAPE then skip). false: write the BMM output as usual.
bool aaml_fusion_bmm_target(TfLiteContext* context, const TfLiteNode* node, int8_t** out,
                            int* heads);
// row0_only: only row 0 of that output was written (ATTN handed over one row
// per head); the FC that reads it fills or replaces the rest (aaml_fusion_fc).
void aaml_fusion_bmm_done(const TfLiteNode* node, bool row0_only = false);

// ATTN -> BATCH_MATMUL hand-off: when an ATTN chain's output is read only by
// a BATCH_MATMUL (first input), ATTN writes it to an internal buffer with rows
// padded to the NPU's K4 stride instead of to the tensor. The BMM kernel asks
// for it (non-null: *rows rows, *row_stride bytes apart) and then must call
// aaml_fusion_staged_release(used): used = false writes the tensor first.
// *npu_written (if given): true when the NPU wrote all of it (no dirty
// cache line, the BMM need not clean it).
// *rows = heads instead of heads * N: every row of a head is the same and only
// one per head is there (plan_row0); the BMM computes row 0 alone.
const int8_t* aaml_fusion_staged_input(TfLiteContext* context, const TfLiteNode* node,
                                       int* row_stride, int* rows, bool* npu_written = nullptr);
void aaml_fusion_staged_release(TfLiteContext* context, const TfLiteNode* node, bool used);

// v3 Opt F, FC_HEADS -> BATCH_MATMUL (second input) hand-off: the FC ran with
// npu_fc_int8_vt and left its output transposed in the driver's buffer
// ([heads * H][N], rows *ld bytes apart) instead of writing the tensor. The
// BMM kernel asks for it and then must call aaml_fusion_vt_release(used):
// used = false writes the tensor first.
const int8_t* aaml_fusion_vt_input(TfLiteContext* context, const TfLiteNode* node, int* ld);
void aaml_fusion_vt_release(TfLiteContext* context, const TfLiteNode* node, bool used);

// Run-time switch (default true) and counters for the report.
extern bool aaml_fusion_enabled;
struct AamlFusionStats {
  uint32_t ln_tail, sqd_mean, attn, fc_heads, bmm_out;   // chains found in the model
  uint32_t ln_npu;                    // residual ADD + LayerNorm on the NPU (Opt 5)
  uint32_t ln_overlap;                // LN_NPU calls whose out overlaps an input, since reset
  uint32_t ln_lost;                   // of those, pass 3 failed: result invalid, since reset
  uint32_t fused_calls, skipped_ops;  // since the last reset
  uint32_t const_attn;   // 2c: ATTN chains with constant scores (Q, K, QK^T not run)
  uint32_t row0;         // of those, P x V and the output FC compute one row (plan_row0)
  uint32_t fc_sp;        // v3 Opt K: FC -> FC pairs whose second FC skips zeros
  uint32_t vt;           // v3 Opt F: FC_HEADS whose output only feeds a BMM's second input
};
extern AamlFusionStats aaml_fusion_stats;

#endif  // AAML_FUSION_H
