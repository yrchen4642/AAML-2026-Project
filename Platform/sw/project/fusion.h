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
void aaml_fusion_bmm_done(const TfLiteNode* node);
// BMM_OUT with every output row equal: true = the only reader of the RESHAPE
// output is an FC that takes row 0 alone, so the BMM writes only row 0 of the
// `rows` rows of `row_bytes` (the FC, or its fallback, fills the rest).
bool aaml_fusion_bmm_row0_only(TfLiteContext* context, const TfLiteNode* node, int rows,
                               int row_bytes);

// ATTN -> BATCH_MATMUL hand-off: when an ATTN chain's output is read only by
// a BATCH_MATMUL (first input), ATTN writes it to an internal buffer with rows
// padded to the NPU's K4 stride instead of to the tensor. The BMM kernel asks
// for it (non-null: *rows rows, *row_stride bytes apart) and then must call
// aaml_fusion_staged_release(used): used = false writes the tensor first.
// *uniform_rows > 0: every one of the *rows rows is the same (ATTN's softmax
// input was one constant), and only the first *uniform_rows rows of the
// buffer hold it.
const int8_t* aaml_fusion_staged_input(TfLiteContext* context, const TfLiteNode* node,
                                       int* row_stride, int* rows, int* uniform_rows);
void aaml_fusion_staged_release(TfLiteContext* context, const TfLiteNode* node, bool used);
// Compact hand-off: the staged rows are, per batch b (batches of rows rows),
// n[b] distinct rows starting at staged row base[b]; tensor row r is row
// slot[r] of its batch (r / rows). A BMM that gets true must use exactly this
// layout or release the input unused (which writes the full tensor).
bool aaml_fusion_staged_compact(const TfLiteNode* node, int* batches, int* rows,
                                const uint16_t** n, const uint16_t** base,
                                const uint16_t** slot);

// An op whose result is not needed this invocation (it only feeds an ATTN
// chain whose softmax input is one constant): true = skip it. Used by
// BATCH_MATMUL; aaml_fusion_eval and aaml_fusion_fc check it themselves.
bool aaml_fusion_skip_dead(TfLiteContext* context, const TfLiteNode* node);

// Called by MicroGraph::InvokeSubgraph (tflm_patches) before op op_index
// runs: keeps npu_api's known-clean ranges true (section 14.15).
void aaml_op_begin(TfLiteContext* ctx, const TfLiteNode* node, int op_index);

// Run-time switch (default true) and counters for the report.
extern bool aaml_fusion_enabled;
struct AamlFusionStats {
  uint32_t ln_tail, sqd_mean, attn, fc_heads, bmm_out;   // chains found in the model
  uint32_t ln_npu;                    // residual ADD + LayerNorm on the NPU (Opt 5)
  uint32_t ln_overlap;                // LN_NPU calls whose out overlaps an input, since reset
  uint32_t ln_lost;                   // of those, pass 3 failed: result invalid, since reset
  uint32_t attn_uniform;              // ATTN calls with a constant softmax input, since reset
  uint32_t bmm_uniform;               // BMMs that ran one row of a uniform LHS, since reset
  uint32_t attn_compact_rows;          // distinct rows ATTN handed to a BMM compacted, since reset
  uint32_t bmm_compact;                // BMMs that used them
  uint32_t dead_skipped;              // ops skipped as unused (aaml_fusion_skip_dead), since reset
  uint32_t bmm_colsum;                // uniform BMMs done from column sums on the CPU, since reset
  uint32_t fc_uniform;                // FCs that ran one row of a uniform input, since reset
  uint32_t fused_calls, skipped_ops;  // since the last reset
};
extern AamlFusionStats aaml_fusion_stats;

#endif  // AAML_FUSION_H
