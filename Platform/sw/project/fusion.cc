// =============================================================================
// fusion.cc  —  AAML 2026 Final Project: bit-exact fusion of BERT int8 op chains
// =============================================================================
// See fusion.h and NPU_README.md section 13.
//
// Why it is safe:
//   * The graph comes from g_model, the same flatbuffer the interpreter runs,
//     and TFLM runs the ops in model order. A chain is fused only if its ops
//     are consecutive, so no other op runs between its first and last op.
//   * Every intermediate tensor of a chain must be used by ops of the chain
//     only (and not be a graph output), so skipping its write is invisible.
//   * The first op writes the chain's final output early. The memory planner
//     may only have overlapped that buffer with tensors whose life ends inside
//     the chain, i.e. the chain's own inputs and intermediates. Intermediates
//     are never written; per-row inputs are copied to the stack first; the
//     full-size input is read a row at a time into a local buffer before the
//     output row is written, walking rows forward or backward like memmove.
//   * Each int8 rounding step is the reference kernel's: per-input scaled
//     values come from tables built with TFLM's own functions, and the
//     MultiplyByQuantizedMultiplier steps use fast_math.h (bit-exact, see its
//     header), only with parameters fast_mbqm_init accepts.
// =============================================================================
#include "fusion.h"

#include <stdio.h>
#include <string.h>

#include "fast_math.h"
#include "fast_ops.h"
#include "npu_api.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/schema/schema_generated.h"

bool aaml_fusion_enabled = true;
AamlFusionStats aaml_fusion_stats;

namespace {
// Forget the known-clean ranges (npu_api.h) that tensor t's bytes overlap:
// the CPU may write it. Unknown size: forget them all.
void forget_tensor(TfLiteContext* ctx, int t) {
  if (t < 0) return;
  const TfLiteEvalTensor* e = ctx->GetEvalTensor(ctx, t);
  if (e == nullptr || e->data.raw == nullptr) return;   // no bytes in the arena
  size_t el = 0;
  switch (e->type) {
    case kTfLiteInt8: case kTfLiteUInt8: case kTfLiteBool: el = 1; break;
    case kTfLiteInt16: case kTfLiteUInt16: case kTfLiteFloat16: el = 2; break;
    case kTfLiteInt32: case kTfLiteUInt32: case kTfLiteFloat32: el = 4; break;
    case kTfLiteInt64: case kTfLiteUInt64: case kTfLiteFloat64: el = 8; break;
    default: break;
  }
  size_t n = 1;
  bool known = el != 0 && e->dims != nullptr;
  for (int i = 0; known && i < e->dims->size; ++i) {
    if (e->dims->data[i] < 0) known = false;
    else n *= (size_t)e->dims->data[i];
  }
  if (!known) {
    npu_known_clean_reset();
    return;
  }
  npu_known_clean_forget(e->data.raw, n * el);
}

void forget_outputs(TfLiteContext* ctx, const TfLiteNode* node) {
  if (node == nullptr || node->outputs == nullptr) return;
  for (int i = 0; i < node->outputs->size; ++i) forget_tensor(ctx, node->outputs->data[i]);
}
}  // namespace

#if !defined(TFLM_MODEL_ENABLED) || !TFLM_MODEL_ENABLED
// Firmware without a model: no TFLM kernels call in, and there is no g_model.
void aaml_op_begin(TfLiteContext* ctx, const TfLiteNode* node, int op_index) {
  if (op_index == 0) npu_known_clean_reset();
  forget_outputs(ctx, node);
}
void aaml_fusion_register_arith(const TfLiteNode*, AamlOpKind, const tflite::ArithmeticParams&) {}
void aaml_fusion_register_softmax(const TfLiteNode*, const tflite::SoftmaxParams&) {}
void aaml_fusion_register_mean(const TfLiteNode*, int32_t, float, int32_t, float, int) {}
void aaml_fusion_register_rsqrt(const TfLiteNode*, int32_t, int32_t, int32_t, int) {}
bool aaml_fusion_eval(TfLiteContext*, const TfLiteNode*) { return false; }
bool aaml_fusion_fc(TfLiteContext*, const TfLiteNode*, const tflite::FullyConnectedParams&) {
  return false;
}
bool aaml_fusion_bmm_target(TfLiteContext*, const TfLiteNode*, int8_t**, int*) { return false; }
bool aaml_fusion_skip_dead(TfLiteContext*, const TfLiteNode*) { return false; }
void aaml_fusion_bmm_done(const TfLiteNode*) {}
bool aaml_fusion_bmm_row0_only(TfLiteContext*, const TfLiteNode*, int, int) { return false; }
const int8_t* aaml_fusion_staged_input(TfLiteContext*, const TfLiteNode*, int*, int*, int*) {
  return nullptr;
}
void aaml_fusion_staged_release(TfLiteContext*, const TfLiteNode*, bool) {}
bool aaml_fusion_staged_compact(const TfLiteNode*, int*, int*, const uint16_t**,
                                const uint16_t**, const uint16_t**) {
  return false;
}
#else

extern const uint8_t g_model[];   // generated model_data.c (board and host model)

namespace {

#if defined(AAML_NO_FUSION) || defined(AAML_NO_FAST_OPS)
const bool kFusionBuilt = false;
#else
const bool kFusionBuilt = true;
#endif

const int kMaxTensors = 2048;
const int kMaxOps = 1024;
const int kMaxRegs = 512;
const int kMaxGroups = 96;
const int kMaxRows = 1024;     // R of LN_TAIL / SQD_MEAN
const int kMaxDepth = 1024;    // C (last dimension)
static_assert(kMaxDepth <= kSoftmaxMappedMaxDepth, "ATTN rows go to fast_softmax_rows_mapped");
const int kMaxMaskValues = 16; // distinct mask values per ATTN call

// ---------------------------------------------------------------------------
// Parameters registered by the kernels' Prepare, keyed by output tensor.
// ---------------------------------------------------------------------------
struct Reg {
  uint8_t kind;
  // arithmetic (MUL / ADD / SUB / SQUARED_DIFFERENCE)
  int32_t in1_off, in2_off, out_off;
  int32_t in1_mult, in2_mult, out_mult;
  int in1_shift, in2_shift, out_shift, left_shift;
  int32_t act_min, act_max;
  // SOFTMAX
  int32_t sm_mult;
  int sm_left_shift, sm_diff_min;
  // MEAN
  int32_t mean_in_zp, mean_out_zp;
  float mean_in_scale, mean_out_scale;
  int mean_num_axis;
  // RSQRT (elementwise.cc OpDataAbsRsqrt)
  int32_t rsq_in_zp, rsq_out_zp, rsq_mult;
  int rsq_shift;
};

Reg g_regs[kMaxRegs];
int16_t g_reg_of_tensor[kMaxTensors];

// Small scalars live in one struct on purpose: a lone int or bool goes to
// .sbss, which crt0 does not zero on the board (runtime/linker.ld clears
// .bss/.bss.*/COMMON only); a struct this size goes to .bss.
struct State {
  int num_regs;
  int num_groups;
  bool regs_init;
  bool planned;
  // ATTN -> BATCH_MATMUL hand-off: tensor `staged_t` is held in g_staged
  // (rows of staged_c bytes, staged_k4 apart) instead of in the arena.
  bool staged;
  int staged_t, staged_rows, staged_c, staged_k4;
  int staged_uniform;   // > 0: all rows equal, only this many rows are in g_staged
  // BMM_OUT -> FC: tensor uni_rows_t holds only its row 0 (uni_rows rows of
  // uni_row_bytes, all equal to row 0); the FC that reads it must take it
  // (aaml_fusion_fc) or write the other rows first. -1: none.
  int uni_rows_t, uni_rows, uni_row_bytes;
  // staged_compact: g_staged holds, per batch (comp_batches of comp_rows
  // rows), only the rows that are not flat, then one flat row if the batch
  // has any (all flat rows are the same row: comp_flat everywhere). See
  // g_comp_* and run_attn.
  bool staged_compact;
  int comp_batches, comp_rows;
  int8_t comp_flat;
  int pad[2];
};
State g_st;

// ATTN output rows padded to the NPU's K4 stride, read by the next
// BATCH_MATMUL in place (no copy). 128 KB: BERT's [8 * 125][128].
const int kStagedBytes = 1 << 17;
const int kUniformRows = 64;   // rows of a uniform ATTN output put in g_staged
int8_t g_staged[kStagedBytes] __attribute__((aligned(64)));

// Compact hand-off (State::staged_compact): batch b's rows start at g_staged
// row g_comp_base[b] (K4 apart), g_comp_n[b] of them; row r of the tensor
// (batch r / comp_rows) is that batch's row g_comp_slot[r].
const int kCompMaxRows = 4096;
const int kCompMaxBatches = 64;
uint16_t g_comp_n[kCompMaxBatches], g_comp_base[kCompMaxBatches];
uint16_t g_comp_slot[kCompMaxRows];
uint8_t g_comp_flat_row[kCompMaxRows];   // fast_softmax_rows_mapped's flags

Reg* reg_for(const TfLiteNode* node, AamlOpKind kind) {
  if (!g_st.regs_init) {
    for (int i = 0; i < kMaxTensors; ++i) g_reg_of_tensor[i] = -1;
    g_st.regs_init = true;
  }
  if (node == nullptr || node->outputs == nullptr || node->outputs->size < 1) return nullptr;
  const int t = node->outputs->data[0];
  if (t < 0 || t >= kMaxTensors) return nullptr;
  int i = g_reg_of_tensor[t];
  if (i < 0) {
    if (g_st.num_regs >= kMaxRegs) return nullptr;
    i = g_st.num_regs++;
    g_reg_of_tensor[t] = (int16_t)i;
  }
  Reg* r = &g_regs[i];
  memset(r, 0, sizeof(*r));
  r->kind = (uint8_t)kind;
  return r;
}

const Reg* reg_of(int tensor, AamlOpKind kind) {
  if (!g_st.regs_init || tensor < 0 || tensor >= kMaxTensors) return nullptr;
  const int i = g_reg_of_tensor[tensor];
  if (i < 0 || g_regs[i].kind != kind) return nullptr;
  return &g_regs[i];
}

// ---------------------------------------------------------------------------
// Int8 steps of the reference kernels
// ---------------------------------------------------------------------------
inline int32_t mbqm_any(int32_t x, const FastMbqm& q) {
  return q.left ? fast_mbqm<true>(x, q) : fast_mbqm<false>(x, q);
}

// clamp(MBQM(raw) + offset), as MUL / ADD / SUB / SQD end.
struct OutQ {
  FastMbqm q;
  int32_t ofs, lo, hi;
  uint32_t range;
};

bool outq_init(OutQ* o, int32_t mult, int shift, int32_t ofs, int32_t lo, int32_t hi,
               bool smaller_than_one) {
  if (smaller_than_one && shift > 0) return false;   // ...SmallerThanOneExp == MBQM only here
  if (lo > hi || !fast_mbqm_init(&o->q, mult, shift)) return false;
  o->ofs = ofs;
  o->lo = lo;
  o->hi = hi;
  o->range = (uint32_t)(hi - lo);
  return true;
}

inline int32_t outq(int32_t raw, const OutQ& o) {
  return fast_clamp(wrap_add(mbqm_any(raw, o.q), o.ofs), o.lo, o.hi, o.range);
}

// TFLM's own scalar versions, for building tables (exact by construction).
int32_t ref_mul(const Reg& r, int32_t a, int32_t b) {   // a: input1, b: input2
  int32_t v = r.out_off + tflite::MultiplyByQuantizedMultiplier((r.in1_off + a) * (r.in2_off + b),
                                                                r.out_mult, r.out_shift);
  v = v < r.act_min ? r.act_min : v;
  return v > r.act_max ? r.act_max : v;
}

int32_t scaled_in(const Reg& r, int which, int32_t x) {   // s1 / s2 of ADD, SUB, SQD
  const int32_t off = which == 1 ? r.in1_off : r.in2_off;
  const int32_t mult = which == 1 ? r.in1_mult : r.in2_mult;
  const int shift = which == 1 ? r.in1_shift : r.in2_shift;
  return tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp((off + x) * (1 << r.left_shift),
                                                                mult, shift);
}

int32_t ref_addlike_out(const Reg& r, int32_t raw) {
  int32_t v = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(raw, r.out_mult, r.out_shift) +
              r.out_off;
  v = v < r.act_min ? r.act_min : v;
  return v > r.act_max ? r.act_max : v;
}

void build_scaled(int32_t* t, const Reg& r, int which) {
  for (int x = -128; x <= 127; ++x) t[x + 128] = scaled_in(r, which, x);
}

bool mul_outq(OutQ* o, const Reg& r) {
  return outq_init(o, r.out_mult, r.out_shift, r.out_off, r.act_min, r.act_max, false);
}
bool addlike_outq(OutQ* o, const Reg& r) {
  return outq_init(o, r.out_mult, r.out_shift, r.out_off, r.act_min, r.act_max, true);
}

// ---------------------------------------------------------------------------
// Graph and plan
// ---------------------------------------------------------------------------
enum GroupKind { kLnTail = 1, kSqdMean, kAttn, kFcHeads, kBmmOut, kLnNpu };

struct Group {
  uint8_t kind;
  int16_t first, last;      // op indices (consecutive)
  bool done;                // the head fused this invocation; members skip
  // tensors
  int32_t x, rs, gamma, mean, beta, out;   // LN_TAIL: x, rs, gamma, mean, beta, out
  int32_t m12, m13, m14, s15;              //          intermediates (by role)
  // operand positions (input 1 or 2 of the op) for LN_TAIL
  int8_t a_rs_pos, b_x_pos, c_mean_pos, e_m13_pos;
  // SQD_MEAN: x, mean, out; sqd_x_pos; ATTN: x = scores, k1, mask, k2, out
  int32_t k1, mask, k2;
  int8_t sqd_x_pos, mul_x_pos, add_a1_pos, add2_a2_pos;
  // FC_HEADS: x = FC input, out = TRANSPOSE output; rows, heads, head size
  int32_t fc_rows, fc_heads, fc_head;
  // ATTN: the output's only reader is a BATCH_MATMUL (as its first input)
  bool to_bmm;
  // LN_NPU: residual ADD in1 / in2 (x = its output), SQD output, variance,
  // variance + eps, the eps constant's value and var's position in that ADD
  int32_t in1, in2, sq, var, ve;
  int8_t eps_val, eps_var_pos;
  // ATTN: ops whose results only feed this ATTN's x (g_dead_of_op), the first
  // of them, and this invocation's decision: 0 not yet, 1 uniform (those ops
  // are skipped), 2 not uniform
  int16_t dead_first;
  int8_t uni;
  // BMM_OUT: the only reader of out is an int8 FULLY_CONNECTED (its input 0):
  // with a uniform LHS the BMM may leave every row but row 0 to that FC
  bool out_to_fc;
};

Group g_groups[kMaxGroups];

// LN_NPU's per-row memos (run_ln_npu). They depend only on the group's
// parameters, so a group keeps them from one Invoke to the next; build_plan
// drops them all.
struct LnMemo {
  MeanQuant q1, q2;         // the two MEANs, set up for C
  MeanCache c1, c2;         // their outputs per sum range
  int16_t rs_of_var[256];   // RSQRT(var + eps) memo, 1000 = not yet
};
const int kLnMemos = 24;    // BERT has 17 LayerNorms
LnMemo g_ln_memo[kLnMemos];
int g_ln_memos;              // in use
int8_t g_ln_memo_of_group[kMaxGroups];   // -1: none yet
int8_t g_role[kMaxOps];       // 0 none, 1 head, 2 member
int16_t g_group_of_op[kMaxOps];
int16_t g_op_of_out[kMaxTensors];
int16_t g_dead_of_op[kMaxOps];   // ATTN group whose uniform softmax makes this op's result unused

struct Graph {
  const tflite::SubGraph* sg;
  const tflite::Model* model;
  int nops, ntensors;
  uint8_t uses[kMaxTensors];  // times used as an op input (saturating)
  bool graph_output[kMaxTensors];
};
Graph g_graph;

tflite::BuiltinOperator opcode(int op) {
  // Same as tflite::GetBuiltinCode (schema_utils.cc): the larger of the two fields.
  const tflite::Operator* o = g_graph.sg->operators()->Get(op);
  const tflite::OperatorCode* oc = g_graph.model->operator_codes()->Get(o->opcode_index());
  const int dep = oc->deprecated_builtin_code(), code = oc->builtin_code();
  return (tflite::BuiltinOperator)(dep > code ? dep : code);
}
const tflite::Operator* op_at(int op) { return g_graph.sg->operators()->Get(op); }
int n_in(int op) { return op_at(op)->inputs() ? (int)op_at(op)->inputs()->size() : 0; }
int n_out(int op) { return op_at(op)->outputs() ? (int)op_at(op)->outputs()->size() : 0; }
int in_t(int op, int i) { return op_at(op)->inputs()->Get(i); }
int out_t(int op) { return op_at(op)->outputs()->Get(0); }

const tflite::Tensor* tensor(int t) { return g_graph.sg->tensors()->Get(t); }
bool is_int8(int t) { return t >= 0 && tensor(t)->type() == tflite::TensorType_INT8; }
bool is_const(int t) {
  const tflite::Buffer* b = g_graph.model->buffers()->Get(tensor(t)->buffer());
  return b != nullptr && b->data() != nullptr && b->data()->size() > 0;
}
int rank(int t) { return tensor(t)->shape() ? (int)tensor(t)->shape()->size() : 0; }
int dim(int t, int i) { return tensor(t)->shape()->Get(i); }
long flat(int t) {
  long n = 1;
  for (int i = 0; i < rank(t); ++i) n *= dim(t, i);
  return n;
}
int last_dim(int t) { return rank(t) ? dim(t, rank(t) - 1) : 1; }
bool same_shape(int a, int b) {
  if (rank(a) != rank(b)) return false;
  for (int i = 0; i < rank(a); ++i)
    if (dim(a, i) != dim(b, i)) return false;
  return true;
}
// [..., R, C] with C = last dim, R = flat / C: a "matrix" tensor.
// Per-row vector: flat == R and last dim 1. Per-column vector: rank 1, == C.
bool per_row(int t, long R) { return flat(t) == R && last_dim(t) == 1 && rank(t) >= 1; }
bool per_col(int t, int C) { return rank(t) == 1 && dim(t, 0) == C; }
// [1, ..., 1, C]: broadcast along every dimension but the last.
bool col_broadcast(int t, int C) {
  if (rank(t) < 1 || last_dim(t) != C) return false;
  for (int i = 0; i < rank(t) - 1; ++i)
    if (dim(t, i) != 1) return false;
  return true;
}
// t is used only by ops [first, last] (exactly `n` uses) and is not a graph output.
bool private_to(int t, int n) { return !g_graph.graph_output[t] && g_graph.uses[t] == n; }

bool is_op(int op, tflite::BuiltinOperator code, int nin) {
  return op < g_graph.nops && opcode(op) == code && n_in(op) == nin && n_out(op) == 1;
}

// The other input of a 2-input op, given one of them; pos = 1 or 2 of `t`.
int other_in(int op, int t, int8_t* pos) {
  if (in_t(op, 0) == t) { *pos = 1; return in_t(op, 1); }
  if (in_t(op, 1) == t) { *pos = 2; return in_t(op, 0); }
  return -1;
}

bool add_group(const Group& g) {
  if (g_st.num_groups >= kMaxGroups) return false;
  for (int op = g.first; op <= g.last; ++op)
    if (g_role[op] != 0) return false;
  g_groups[g_st.num_groups] = g;
  for (int op = g.first; op <= g.last; ++op) {
    g_role[op] = op == g.first ? 1 : 2;
    g_group_of_op[op] = (int16_t)g_st.num_groups;
  }
  ++g_st.num_groups;
  return true;
}

// LN_TAIL at op i: MUL, MUL, MUL, SUB, ADD. Fills g's LN_TAIL fields.
bool ln_tail_match(int i, Group& g) {
  using namespace tflite;
  if (!is_op(i, BuiltinOperator_MUL, 2) || !is_op(i + 1, BuiltinOperator_MUL, 2) ||
      !is_op(i + 2, BuiltinOperator_MUL, 2) || !is_op(i + 3, BuiltinOperator_SUB, 2) ||
      !is_op(i + 4, BuiltinOperator_ADD, 2))
    return false;
  g.kind = kLnTail;
  g.first = (int16_t)i;
  g.last = (int16_t)(i + 4);
  g.m12 = out_t(i);
  const int C = last_dim(g.m12);
  if (C < 1 || C > kMaxDepth) return false;
  const long R = flat(g.m12) / C;
  if (R < 1 || R > kMaxRows) return false;
  // A: MUL(rs, gamma)
  {
    const int a = in_t(i, 0), b = in_t(i, 1);
    if (per_row(a, R) && per_col(b, C) && is_const(b) && !is_const(a)) {
      g.rs = a; g.gamma = b; g.a_rs_pos = 1;
    } else if (per_row(b, R) && per_col(a, C) && is_const(a) && !is_const(b)) {
      g.rs = b; g.gamma = a; g.a_rs_pos = 2;
    } else {
      return false;
    }
  }
  // B: MUL(x, m12)
  int8_t pos;
  g.x = other_in(i + 1, g.m12, &pos);
  if (g.x < 0 || !same_shape(g.x, g.m12) || is_const(g.x)) return false;
  g.b_x_pos = pos == 1 ? 2 : 1;   // pos is m12's position
  g.m13 = out_t(i + 1);
  // C: MUL(mean, m12)
  g.mean = other_in(i + 2, g.m12, &pos);
  if (g.mean < 0 || !per_row(g.mean, R) || is_const(g.mean)) return false;
  g.c_mean_pos = pos == 1 ? 2 : 1;
  g.m14 = out_t(i + 2);
  // D: SUB(beta, m14)
  if (in_t(i + 3, 1) != g.m14) return false;
  g.beta = in_t(i + 3, 0);
  if (!per_col(g.beta, C) || !is_const(g.beta)) return false;
  g.s15 = out_t(i + 3);
  // E: ADD(m13, s15)
  if (in_t(i + 4, 0) == g.m13 && in_t(i + 4, 1) == g.s15) g.e_m13_pos = 1;
  else if (in_t(i + 4, 1) == g.m13 && in_t(i + 4, 0) == g.s15) g.e_m13_pos = 2;
  else return false;
  g.out = out_t(i + 4);
  if (!same_shape(g.out, g.m12) || !same_shape(g.m13, g.m12) || !same_shape(g.m14, g.m12) ||
      !same_shape(g.s15, g.m12))
    return false;
  const int ts[] = {g.x, g.rs, g.gamma, g.mean, g.beta, g.out, g.m12, g.m13, g.m14, g.s15};
  for (int t : ts)
    if (!is_int8(t)) return false;
  if (!private_to(g.m12, 2) || !private_to(g.m13, 1) || !private_to(g.m14, 1) ||
      !private_to(g.s15, 1))
    return false;
  // parameters from the kernels' Prepare
  const Reg* ra = reg_of(g.m12, kAamlMul);
  const Reg* rb = reg_of(g.m13, kAamlMul);
  const Reg* rc = reg_of(g.m14, kAamlMul);
  const Reg* rd = reg_of(g.s15, kAamlSub);
  const Reg* re = reg_of(g.out, kAamlAdd);
  OutQ o;
  if (!ra || !rb || !rc || !rd || !re || !mul_outq(&o, *ra) || !mul_outq(&o, *rb) ||
      !mul_outq(&o, *rc) || !addlike_outq(&o, *rd) || !addlike_outq(&o, *re))
    return false;
  return true;
}

bool try_ln_tail(int i) {
  Group g = {};
  return ln_tail_match(i, g) && add_group(g);
}

// MEAN op `op` reduces its input's last axis only: one constant int32 equal
// to the last dimension (or -1).
bool mean_last_axis(int op) {
  using namespace tflite;
  const int ax = in_t(op, 1);
  if (!is_const(ax) || flat(ax) != 1 || tensor(ax)->type() != TensorType_INT32) return false;
  const flatbuffers::Vector<uint8_t>* ab = g_graph.model->buffers()->Get(tensor(ax)->buffer())->data();
  if (ab == nullptr || ab->size() < 4) return false;
  int32_t axis;
  memcpy(&axis, ab->data(), 4);
  return axis == -1 || axis == rank(in_t(op, 0)) - 1;
}

// The MEAN's int8 path is QuantizedMeanOrSum (fast_mean_quantize) only when
// input and output quantization differ (EvalIntegerMean).
bool mean_quant_ok(const Reg* r) {
  return r && r->mean_num_axis == 1 &&
         !(r->mean_in_zp == r->mean_out_zp && r->mean_in_scale == r->mean_out_scale);
}

// SQD_MEAN at op i: SQUARED_DIFFERENCE(x, mean), MEAN(last axis).
bool try_sqd_mean(int i) {
  using namespace tflite;
  if (!is_op(i, BuiltinOperator_SQUARED_DIFFERENCE, 2) || !is_op(i + 1, BuiltinOperator_MEAN, 2))
    return false;
  Group g = {};
  g.kind = kSqdMean;
  g.first = (int16_t)i;
  g.last = (int16_t)(i + 1);
  const int sq = out_t(i);
  const int C = last_dim(sq);
  if (C < 1 || C > kMaxDepth) return false;
  const long R = flat(sq) / C;
  if (R < 1 || R > kMaxRows) return false;
  const int a = in_t(i, 0), b = in_t(i, 1);
  if (same_shape(a, sq) && per_row(b, R)) {
    g.x = a; g.mean = b; g.sqd_x_pos = 1;
  } else if (same_shape(b, sq) && per_row(a, R)) {
    g.x = b; g.mean = a; g.sqd_x_pos = 2;
  } else {
    return false;
  }
  if (in_t(i + 1, 0) != sq || !private_to(sq, 1)) return false;
  if (!mean_last_axis(i + 1)) return false;
  g.out = out_t(i + 1);
  if (flat(g.out) != R) return false;
  const int ts[] = {g.x, g.mean, sq, g.out};
  for (int t : ts)
    if (!is_int8(t)) return false;
  const Reg* rs = reg_of(sq, kAamlSqDiff);
  const Reg* rm = reg_of(g.out, kAamlMean);
  OutQ o;
  if (!rs || !rm || !addlike_outq(&o, *rs) || rm->mean_num_axis != 1) return false;
  // EvalIntegerMean takes QuantizedMeanOrSum only when the quantization differs.
  if (rm->mean_in_zp == rm->mean_out_zp && rm->mean_in_scale == rm->mean_out_scale) return false;
  return add_group(g);
}

// ATTN at op i: MUL(x, k1), ADD(., mask), ADD(., k2), SOFTMAX.
bool try_attn(int i) {
  using namespace tflite;
  if (!is_op(i, BuiltinOperator_MUL, 2) || !is_op(i + 1, BuiltinOperator_ADD, 2) ||
      !is_op(i + 2, BuiltinOperator_ADD, 2) || opcode(i + 3) != BuiltinOperator_SOFTMAX ||
      n_in(i + 3) != 1 || n_out(i + 3) != 1)
    return false;
  Group g = {};
  g.kind = kAttn;
  g.first = (int16_t)i;
  g.last = (int16_t)(i + 3);
  const int a1 = out_t(i);
  const int C = last_dim(a1);
  if (C < 1 || C > kMaxDepth) return false;
  {
    const int a = in_t(i, 0), b = in_t(i, 1);
    if (flat(b) == 1 && is_const(b) && same_shape(a, a1)) {
      g.x = a; g.k1 = b; g.mul_x_pos = 1;
    } else if (flat(a) == 1 && is_const(a) && same_shape(b, a1)) {
      g.x = b; g.k1 = a; g.mul_x_pos = 2;
    } else {
      return false;
    }
  }
  int8_t pos;
  g.mask = other_in(i + 1, a1, &pos);
  if (g.mask < 0 || !col_broadcast(g.mask, C)) return false;
  g.add_a1_pos = pos;
  const int a2 = out_t(i + 1);
  g.k2 = other_in(i + 2, a2, &pos);
  if (g.k2 < 0 || flat(g.k2) != 1 || !is_const(g.k2)) return false;
  g.add2_a2_pos = pos;
  const int a3 = out_t(i + 2);
  if (in_t(i + 3, 0) != a3) return false;
  g.out = out_t(i + 3);
  if (!same_shape(a2, a1) || !same_shape(a3, a1) || !same_shape(g.out, a1)) return false;
  const int ts[] = {g.x, g.k1, g.mask, g.k2, a1, a2, a3, g.out};
  for (int t : ts)
    if (!is_int8(t)) return false;
  if (!private_to(a1, 1) || !private_to(a2, 1) || !private_to(a3, 1)) return false;
  g.m12 = a1;   // keep the intermediates for reg lookups at run time
  g.m13 = a2;
  g.m14 = a3;
  if (!reg_of(a1, kAamlMul) || !reg_of(a2, kAamlAdd) || !reg_of(a3, kAamlAdd) ||
      !reg_of(g.out, kAamlSoftmax))
    return false;
  if (private_to(g.out, 1))
    for (int j = i + 4; j < g_graph.nops; ++j)
      if (n_in(j) >= 1 && in_t(j, 0) == g.out) {
        g.to_bmm = opcode(j) == BuiltinOperator_BATCH_MATMUL && n_in(j) == 2 &&
                   in_t(j, 1) != g.out;
        break;
      }
  return add_group(g);
}

// Little-endian int32 contents of a constant tensor (perm / shape operands).
bool const_i32(int t, int32_t* v, int n) {
  if (t < 0 || !is_const(t) || tensor(t)->type() != tflite::TensorType_INT32) return false;
  const flatbuffers::Vector<uint8_t>* d = g_graph.model->buffers()->Get(tensor(t)->buffer())->data();
  if ((int)d->size() != 4 * n) return false;
  for (int i = 0; i < n; ++i)
    v[i] = (int32_t)((uint32_t)d->Get(4 * i) | (uint32_t)d->Get(4 * i + 1) << 8 |
                     (uint32_t)d->Get(4 * i + 2) << 16 | (uint32_t)d->Get(4 * i + 3) << 24);
  return true;
}

// FC_HEADS at op i: FULLY_CONNECTED -> RESHAPE [1, N, Hn, H] -> TRANSPOSE [0, 2, 1, 3].
// The FC writes [Hn][N][H] straight into the TRANSPOSE output.
bool try_fc_heads(int i) {
  using namespace tflite;
  if (i + 2 >= g_graph.nops || opcode(i) != BuiltinOperator_FULLY_CONNECTED || n_out(i) != 1 ||
      n_in(i) < 2 || !is_op(i + 1, BuiltinOperator_RESHAPE, 2) ||
      !is_op(i + 2, BuiltinOperator_TRANSPOSE, 2))
    return false;
  const int fo = out_t(i), ro = out_t(i + 1), to = out_t(i + 2);
  if (in_t(i + 1, 0) != fo || in_t(i + 2, 0) != ro) return false;
  if (!is_int8(in_t(i, 0)) || !is_int8(in_t(i, 1)) || !is_int8(fo) || !is_int8(ro) ||
      !is_int8(to) || !private_to(fo, 1) || !private_to(ro, 1))
    return false;
  int32_t perm[4];
  if (!const_i32(in_t(i + 2, 1), perm, 4) || perm[0] != 0 || perm[1] != 2 || perm[2] != 1 ||
      perm[3] != 3)
    return false;
  if (rank(ro) != 4 || dim(ro, 0) != 1 || rank(to) != 4) return false;
  const int N = dim(ro, 1), Hn = dim(ro, 2), H = dim(ro, 3);
  const int M = last_dim(fo);
  if (N < 1 || Hn < 1 || H < 1 || (long)Hn * H != M || flat(fo) != (long)N * M ||
      dim(to, 0) != 1 || dim(to, 1) != Hn || dim(to, 2) != N || dim(to, 3) != H)
    return false;
  Group g = {};
  g.kind = kFcHeads;
  g.first = (int16_t)i;
  g.last = (int16_t)(i + 2);
  g.x = in_t(i, 0);
  g.out = to;
  g.fc_rows = N;
  g.fc_heads = Hn;
  g.fc_head = H;
  return add_group(g);
}

// ---------------------------------------------------------------------------
// LN_NPU (Opt 5, NPU_README.md section 14): residual ADD + LayerNorm, 11 ops
//   ADD(in1, in2) = x, MEAN(x) = mean, SQUARED_DIFFERENCE(x, mean) = sq,
//   MEAN(sq) = var, ADD(var, eps) = ve, RSQRT(ve) = rs, then LN_TAIL.
// The NPU does the ADD, the SQD row sums and LN_TAIL; the CPU does the two
// MEANs' last step, the eps ADD and the RSQRT per row (TFLM's own math).
// ---------------------------------------------------------------------------
bool full_act(const Reg* r) { return r && r->act_min == -128 && r->act_max == 127; }

// q[NPU op][field] in the NPU's operand order; swap: TFLM's input 1 is the
// NPU's input 2 (ADD, MUL and SQD give the same result either way).
void ln_put(int32_t* q, const Reg& r, bool swap, bool mul) {
  q[NPU_LN_F_IN1_OFS] = swap ? r.in2_off : r.in1_off;
  q[NPU_LN_F_IN2_OFS] = swap ? r.in1_off : r.in2_off;
  q[NPU_LN_F_OUT_OFS] = r.out_off;
  q[NPU_LN_F_IN1_MULT] = mul ? 0 : (swap ? r.in2_mult : r.in1_mult);
  q[NPU_LN_F_IN1_SHIFT] = mul ? 0 : (swap ? r.in2_shift : r.in1_shift);
  q[NPU_LN_F_IN2_MULT] = mul ? 0 : (swap ? r.in1_mult : r.in2_mult);
  q[NPU_LN_F_IN2_SHIFT] = mul ? 0 : (swap ? r.in1_shift : r.in2_shift);
  q[NPU_LN_F_OUT_MULT] = r.out_mult;
  q[NPU_LN_F_OUT_SHIFT] = r.out_shift;
}

// The NPU parameters of an LN_NPU group; false when the TFLM parameters are
// outside what the NPU does (section 14.2: offsets, multipliers >= 0, shifts
// in [-31, 0], activation -128..127, left_shift 20 / 7).
bool ln_npu_params(const Group& g, int32_t q[NPU_LN_NUM_OPS][NPU_LN_NUM_FIELDS]) {
  const Reg* radd = reg_of(g.x, kAamlAdd);
  const Reg* rsqd = reg_of(g.sq, kAamlSqDiff);
  const Reg* ra = reg_of(g.m12, kAamlMul);
  const Reg* rb = reg_of(g.m13, kAamlMul);
  const Reg* rc = reg_of(g.m14, kAamlMul);
  const Reg* rd = reg_of(g.s15, kAamlSub);
  const Reg* re = reg_of(g.out, kAamlAdd);
  if (!full_act(radd) || !full_act(rsqd) || !full_act(ra) || !full_act(rb) || !full_act(rc) ||
      !full_act(rd) || !full_act(re))
    return false;
  if (radd->left_shift != 20 || rsqd->left_shift != 7 || rd->left_shift != 20 ||
      re->left_shift != 20)
    return false;
  ln_put(q[NPU_LN_OP_ADD], *radd, false, false);
  ln_put(q[NPU_LN_OP_SQD], *rsqd, g.sqd_x_pos != 1, false);
  ln_put(q[NPU_LN_OP_MUL_A], *ra, g.a_rs_pos != 1, true);
  ln_put(q[NPU_LN_OP_MUL_B], *rb, g.b_x_pos != 1, true);
  ln_put(q[NPU_LN_OP_MUL_C], *rc, g.c_mean_pos != 1, true);
  ln_put(q[NPU_LN_OP_SUB], *rd, false, false);           // SUB(beta, m14): beta is input 1
  ln_put(q[NPU_LN_OP_ADD_E], *re, g.e_m13_pos != 1, false);
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op) {
    const int32_t* v = q[op];
    if (v[NPU_LN_F_IN1_OFS] < NPU_LN_OFS_MIN || v[NPU_LN_F_IN1_OFS] > NPU_LN_OFS_MAX ||
        v[NPU_LN_F_IN2_OFS] < NPU_LN_OFS_MIN || v[NPU_LN_F_IN2_OFS] > NPU_LN_OFS_MAX ||
        v[NPU_LN_F_OUT_OFS] < -128 || v[NPU_LN_F_OUT_OFS] > 127)
      return false;
    for (int f = NPU_LN_F_IN1_MULT; f <= NPU_LN_F_OUT_SHIFT; f += 2)
      if (v[f] < 0 || v[f + 1] < -31 || v[f + 1] > 0) return false;
  }
  return true;
}

bool try_ln_npu(int i) {
#ifdef AAML_NO_LN_NPU
  (void)i;
  return false;
#else
  using namespace tflite;
  if (i + 10 >= g_graph.nops) return false;
  if (!is_op(i, BuiltinOperator_ADD, 2) || !is_op(i + 1, BuiltinOperator_MEAN, 2) ||
      !is_op(i + 2, BuiltinOperator_SQUARED_DIFFERENCE, 2) ||
      !is_op(i + 3, BuiltinOperator_MEAN, 2) || !is_op(i + 4, BuiltinOperator_ADD, 2) ||
      !is_op(i + 5, BuiltinOperator_RSQRT, 1))
    return false;
  Group g = {};
  if (!ln_tail_match(i + 6, g)) return false;
  g.kind = kLnNpu;
  g.first = (int16_t)i;
  g.last = (int16_t)(i + 10);
  // residual ADD -> x
  if (out_t(i) != g.x) return false;
  g.in1 = in_t(i, 0);
  g.in2 = in_t(i, 1);
  const int C = last_dim(g.x);
  const long n = flat(g.x);
  if (C < 4 || C > NPU_LN_MAX_COLS || (C & 3) || n % C != 0) return false;
  const long R = n / C;
  if (R < 1 || R > NPU_LN_MAX_ROWS || flat(g.in1) != n || flat(g.in2) != n) return false;
  // MEAN(x) = mean
  if (in_t(i + 1, 0) != g.x || out_t(i + 1) != g.mean || !mean_last_axis(i + 1)) return false;
  // SQUARED_DIFFERENCE(x, mean) = sq
  if (in_t(i + 2, 0) == g.x && in_t(i + 2, 1) == g.mean) g.sqd_x_pos = 1;
  else if (in_t(i + 2, 1) == g.x && in_t(i + 2, 0) == g.mean) g.sqd_x_pos = 2;
  else return false;
  g.sq = out_t(i + 2);
  // MEAN(sq) = var
  if (in_t(i + 3, 0) != g.sq || !mean_last_axis(i + 3)) return false;
  g.var = out_t(i + 3);
  // ADD(var, eps) = ve, eps a constant int8 scalar
  int8_t pos;
  const int eps = other_in(i + 4, g.var, &pos);
  if (eps < 0 || !is_const(eps) || flat(eps) != 1 || !is_int8(eps)) return false;
  const flatbuffers::Vector<uint8_t>* eb = g_graph.model->buffers()->Get(tensor(eps)->buffer())->data();
  if (eb == nullptr || eb->size() < 1) return false;
  g.eps_val = (int8_t)eb->Get(0);
  g.eps_var_pos = pos;
  g.ve = out_t(i + 4);
  // RSQRT(ve) = rs
  if (in_t(i + 5, 0) != g.ve || out_t(i + 5) != g.rs) return false;
  if (flat(g.mean) != R || flat(g.var) != R || flat(g.ve) != R || flat(g.rs) != R) return false;
  const int ts[] = {g.in1, g.in2, g.sq, g.var, g.ve};
  for (int t : ts)
    if (!is_int8(t)) return false;
  // everything but in1, in2, gamma, beta and out stays inside the chain
  if (!private_to(g.x, 3) || !private_to(g.mean, 2) || !private_to(g.sq, 1) ||
      !private_to(g.var, 1) || !private_to(g.ve, 1) || !private_to(g.rs, 1))
    return false;
  if (!mean_quant_ok(reg_of(g.mean, kAamlMean)) || !mean_quant_ok(reg_of(g.var, kAamlMean)) ||
      !full_act(reg_of(g.ve, kAamlAdd)) || reg_of(g.rs, kAamlRsqrt) == nullptr)
    return false;
  int32_t q[NPU_LN_NUM_OPS][NPU_LN_NUM_FIELDS];
  if (!ln_npu_params(g, q)) return false;
  return add_group(g);
#endif
}

// BMM_OUT at op i: BATCH_MATMUL [1, Hn, N, H] -> TRANSPOSE [0, 2, 1, 3] ->
// RESHAPE [..., N, Hn * H]. The BMM writes each head's [N][H] slice straight
// into the RESHAPE output with row stride Hn * H.
bool try_bmm_out(int i) {
  using namespace tflite;
  if (!is_op(i, BuiltinOperator_BATCH_MATMUL, 2) || !is_op(i + 1, BuiltinOperator_TRANSPOSE, 2) ||
      !is_op(i + 2, BuiltinOperator_RESHAPE, 2))
    return false;
  const int bo = out_t(i), to = out_t(i + 1), ro = out_t(i + 2);
  if (in_t(i + 1, 0) != bo || in_t(i + 2, 0) != to) return false;
  if (!is_int8(bo) || !is_int8(to) || !is_int8(ro) || !private_to(bo, 1) || !private_to(to, 1))
    return false;
  int32_t perm[4];
  if (!const_i32(in_t(i + 1, 1), perm, 4) || perm[0] != 0 || perm[1] != 2 || perm[2] != 1 ||
      perm[3] != 3)
    return false;
  if (rank(bo) != 4 || dim(bo, 0) != 1) return false;
  const int Hn = dim(bo, 1), N = dim(bo, 2), H = dim(bo, 3);
  if (Hn < 1 || N < 1 || H < 1 || flat(ro) != (long)Hn * N * H || last_dim(ro) != Hn * H)
    return false;
  Group g = {};
  g.kind = kBmmOut;
  g.first = (int16_t)i;
  g.last = (int16_t)(i + 2);
  g.out = ro;
  g.fc_rows = N;
  g.fc_heads = Hn;
  g.fc_head = H;
  return add_group(g);
}

// ATTN group gi: the ops whose results are read only on the way to its x
// (scores): BMM Q*K^T and the Q / K FCs with their RESHAPE / TRANSPOSE. When
// the softmax input is one constant (attn_tables: uniform), x is never read,
// so these ops are skipped (dead_skip). The decision needs the mask, so its
// producer must run before the first of them.
void plan_attn_dead(int gi) {
  using namespace tflite;
  Group& g = g_groups[gi];
  g.dead_first = -1;
  if (!private_to(g.x, 1)) return;
  const int kMaxDead = 16;
  int ops[kMaxDead], nops = 0, todo[kMaxDead], nt = 0;
  todo[nt++] = g.x;
  while (nt > 0) {
    const int t = todo[--nt];
    const int p = g_op_of_out[t];
    if (p < 0 || n_out(p) != 1 || nops == kMaxDead) return;
    const BuiltinOperator c = opcode(p);
    if (c != BuiltinOperator_FULLY_CONNECTED && c != BuiltinOperator_RESHAPE &&
        c != BuiltinOperator_TRANSPOSE && c != BuiltinOperator_BATCH_MATMUL)
      return;   // only kernels that call aaml_fusion_eval / _fc / _skip_dead
    if (g_role[p] != 0 && g_groups[g_group_of_op[p]].kind != kFcHeads) return;
    ops[nops++] = p;
    for (int i = 0; i < n_in(p); ++i) {
      const int u = in_t(p, i);
      if (u < 0 || is_const(u) || !private_to(u, 1) || g_op_of_out[u] < 0) continue;   // live
      if (nt == kMaxDead) return;
      todo[nt++] = u;
    }
  }
  int first = ops[0];
  for (int k = 1; k < nops; ++k) first = ops[k] < first ? ops[k] : first;
  if (!is_const(g.mask) && !(g_op_of_out[g.mask] >= 0 && g_op_of_out[g.mask] < first)) return;
  for (int k = 0; k < nops; ++k)
    if (g_dead_of_op[ops[k]] >= 0) return;
  for (int k = 0; k < nops; ++k) g_dead_of_op[ops[k]] = (int16_t)gi;
  g.dead_first = (int16_t)first;
}

void build_plan() {
  g_st.planned = true;
  memset(g_role, 0, sizeof(g_role));
  g_st.num_groups = 0;
  g_ln_memos = 0;
  for (int i = 0; i < kMaxGroups; ++i) g_ln_memo_of_group[i] = -1;
  for (int t = 0; t < kMaxTensors; ++t) g_op_of_out[t] = -1;
  for (int op = 0; op < kMaxOps; ++op) g_dead_of_op[op] = -1;
  if (!kFusionBuilt) return;
  g_graph.model = tflite::GetModel(g_model);
  if (g_graph.model == nullptr || g_graph.model->subgraphs() == nullptr ||
      g_graph.model->subgraphs()->size() != 1)
    return;
  g_graph.sg = g_graph.model->subgraphs()->Get(0);
  if (g_graph.sg->operators() == nullptr || g_graph.sg->tensors() == nullptr) return;
  g_graph.nops = (int)g_graph.sg->operators()->size();
  g_graph.ntensors = (int)g_graph.sg->tensors()->size();
  if (g_graph.nops > kMaxOps || g_graph.ntensors > kMaxTensors) return;
  memset(g_graph.uses, 0, sizeof(g_graph.uses));
  memset(g_graph.graph_output, 0, sizeof(g_graph.graph_output));
  for (int op = 0; op < g_graph.nops; ++op) {
    for (int i = 0; i < n_in(op); ++i) {
      const int t = in_t(op, i);
      if (t >= 0 && g_graph.uses[t] < 255) g_graph.uses[t]++;
    }
    for (int i = 0; i < n_out(op); ++i) {
      const int t = op_at(op)->outputs()->Get(i);
      if (t >= 0) g_op_of_out[t] = (int16_t)op;
    }
  }
  if (g_graph.sg->outputs())
    for (int t : *g_graph.sg->outputs())
      if (t >= 0) g_graph.graph_output[t] = true;

  for (int op = 0; op < g_graph.nops; ++op) {
    if (g_role[op] != 0) continue;
    if (try_ln_npu(op)) { aaml_fusion_stats.ln_npu++; continue; }
    if (try_ln_tail(op)) { aaml_fusion_stats.ln_tail++; continue; }
    if (try_sqd_mean(op)) { aaml_fusion_stats.sqd_mean++; continue; }
    if (try_attn(op)) { aaml_fusion_stats.attn++; continue; }
    if (try_fc_heads(op)) { aaml_fusion_stats.fc_heads++; continue; }
    if (try_bmm_out(op)) { aaml_fusion_stats.bmm_out++; continue; }
  }
  g_st.uni_rows_t = -1;
  for (int i = 0; i < g_st.num_groups; ++i) {
    Group& g = g_groups[i];
    g.uni = 0;
    if (g.kind == kAttn) plan_attn_dead(i);
    if (g.kind == kBmmOut && private_to(g.out, 1))
      for (int op = g.last + 1; op < g_graph.nops; ++op)
        if (n_in(op) >= 2 && in_t(op, 0) == g.out) {
          g.out_to_fc = opcode(op) == tflite::BuiltinOperator_FULLY_CONNECTED &&
                        is_int8(in_t(op, 1)) && g_role[op] == 0 && g_dead_of_op[op] < 0;
          break;
        }
  }
}

// ---------------------------------------------------------------------------
// Fused kernels. Return false (nothing written) when the run-time tensors do
// not match the plan; the ops then run one by one.
// ---------------------------------------------------------------------------
TfLiteEvalTensor* T(TfLiteContext* ctx, int t) { return ctx->GetEvalTensor(ctx, t); }

long eval_flat(const TfLiteEvalTensor* e) {
  if (e == nullptr || e->dims == nullptr) return -1;
  long n = 1;
  for (int i = 0; i < e->dims->size; ++i) n *= e->dims->data[i];
  return n;
}
int eval_last(const TfLiteEvalTensor* e) {
  return e->dims->size ? e->dims->data[e->dims->size - 1] : 1;
}

// memmove-style row order: forward when the output starts at or before the
// input, backward otherwise (see the file header).
inline bool rows_backward(const void* out, const void* in) {
  return (uintptr_t)out > (uintptr_t)in;
}

// LN_TAIL passes. Each loop keeps only its own OutQ live, so nothing spills,
// and the shift direction is a template argument.
template <bool kL>
inline int32_t outq_t(int32_t raw, const OutQ& o) {
  return fast_clamp(wrap_add(fast_mbqm<kL>(raw, o.q), o.ofs), o.lo, o.hi, o.range);
}

// m12[c] = MUL(rs, gamma[c]); returns the min / max m12 of the row.
template <bool kL>
void ln_m12_row(int8_t* m12, const int32_t* gpos, int32_t rsv, int C, OutQ q, int* lo, int* hi) {
  int mn = 127, mx = -128;
  for (int c = 0; c < C; ++c) {
    const int32_t v = outq_t<kL>(rsv * gpos[c], q);
    m12[c] = (int8_t)v;
    mn = v < mn ? v : mn;
    mx = v > mx ? v : mx;
  }
  *lo = mn;
  *hi = mx;
}

// l14[v] = SUB's scaled m14 for m12 == v, v in [lo, hi].
template <bool kL>
void ln_l14(int32_t* l14, const int32_t* tm14, int32_t mv, int32_t c_m_off, int lo, int hi, OutQ q) {
  for (int v = lo; v <= hi; ++v) l14[v] = tm14[outq_t<kL>(mv * (c_m_off + v), q)];
}

// p[c] = ADD's scaled s15 = scaled(SUB(beta[c], m14[c])).
template <bool kL>
void ln_p_row(int32_t* p, const int8_t* m12, const int32_t* l14, const int32_t* sbeta,
              const int32_t* ts15, int C, OutQ q) {
  for (int c = 0; c < C; ++c) p[c] = ts15[outq_t<kL>(sbeta[c] - l14[m12[c]], q)];
}

// out[c] = ADD(scaled(MUL(x[c], m12[c])), p[c]).
template <bool kLb, bool kLe>
void ln_out_row(int8_t* o, const int8_t* xr, const int8_t* m12, const int32_t* p,
                const int32_t* tm13, int32_t b_x_off, int32_t b_m_off, int C, OutQ qb, OutQ qe) {
  for (int c = 0; c < C; ++c) {
    const int32_t m13 = outq_t<kLb>((b_x_off + xr[c]) * (b_m_off + m12[c]), qb);
    o[c] = (int8_t)outq_t<kLe>(tm13[m13] + p[c], qe);
  }
}

void ln_m12_any(int8_t* m12, const int32_t* gpos, int32_t rsv, int C, const OutQ& q, int* lo,
                int* hi, bool left) {
  if (left) ln_m12_row<true>(m12, gpos, rsv, C, q, lo, hi);
  else ln_m12_row<false>(m12, gpos, rsv, C, q, lo, hi);
}

bool run_ln_tail(TfLiteContext* ctx, const Group& g) {
  TfLiteEvalTensor *ex = T(ctx, g.x), *ers = T(ctx, g.rs), *eg = T(ctx, g.gamma),
                   *em = T(ctx, g.mean), *eb = T(ctx, g.beta), *eo = T(ctx, g.out);
  if (!ex || !ers || !eg || !em || !eb || !eo) return false;
  const int C = eval_last(ex);
  const long n = eval_flat(ex);
  if (C < 1 || C > kMaxDepth || n % C != 0) return false;
  const long R = n / C;
  if (R > kMaxRows || eval_flat(eo) != n || eval_flat(ers) != R || eval_flat(em) != R ||
      eval_flat(eg) != C || eval_flat(eb) != C)
    return false;
  const Reg& ra = *reg_of(g.m12, kAamlMul);
  const Reg& rb = *reg_of(g.m13, kAamlMul);
  const Reg& rc = *reg_of(g.m14, kAamlMul);
  const Reg& rd = *reg_of(g.s15, kAamlSub);
  const Reg& re = *reg_of(g.out, kAamlAdd);
  OutQ qa, qb, qc, qd, qe;
  if (!mul_outq(&qa, ra) || !mul_outq(&qb, rb) || !mul_outq(&qc, rc) || !addlike_outq(&qd, rd) ||
      !addlike_outq(&qe, re))
    return false;
  // SUB and ADD come from ...SmallerThanOneExp: never a left shift (outq_init).
  if (qd.q.left || qe.q.left) return false;

  // Offsets by operand role.
  const int32_t a_rs_off = g.a_rs_pos == 1 ? ra.in1_off : ra.in2_off;
  const int32_t a_g_off = g.a_rs_pos == 1 ? ra.in2_off : ra.in1_off;
  const int32_t b_x_off = g.b_x_pos == 1 ? rb.in1_off : rb.in2_off;
  const int32_t b_m_off = g.b_x_pos == 1 ? rb.in2_off : rb.in1_off;
  const int32_t c_mean_off = g.c_mean_pos == 1 ? rc.in1_off : rc.in2_off;
  const int32_t c_m_off = g.c_mean_pos == 1 ? rc.in2_off : rc.in1_off;

  static int32_t gpos[kMaxDepth], sbeta[kMaxDepth], prow[kMaxDepth];
  static int32_t t_m14[256], t_m13[256], t_s15[256], l14_buf[256];
  static int8_t rs_l[kMaxRows], mean_l[kMaxRows], row[kMaxDepth];
  // m12 depends on the row only through rs: one row per distinct rs value.
  static int8_t m12_rows[256][kMaxDepth];
  int16_t m12_slot[256];
  int8_t m12_lo[256], m12_hi[256];
  const int8_t* gamma = (const int8_t*)eg->data.raw;
  const int8_t* beta = (const int8_t*)eb->data.raw;
  int32_t t_beta[256];
  build_scaled(t_beta, rd, 1);         // SUB input 1 = beta
  build_scaled(t_m14, rd, 2);          // SUB input 2 = m14
  build_scaled(t_m13, re, g.e_m13_pos);
  build_scaled(t_s15, re, g.e_m13_pos == 1 ? 2 : 1);
  for (int c = 0; c < C; ++c) {
    gpos[c] = a_g_off + gamma[c];
    sbeta[c] = t_beta[beta[c] + 128];
  }
  memcpy(rs_l, ers->data.raw, (size_t)R);
  memcpy(mean_l, em->data.raw, (size_t)R);
  for (int i = 0; i < 256; ++i) m12_slot[i] = -1;
  int num_slots = 0;

  const int8_t* x = (const int8_t*)ex->data.raw;
  int8_t* out = (int8_t*)eo->data.raw;
  const int32_t* tm14 = t_m14 + 128;
  const int32_t* tm13 = t_m13 + 128;
  const int32_t* ts15 = t_s15 + 128;
  int32_t* l14 = l14_buf + 128;
  const bool back = rows_backward(out, x);
  int prev_slot = -1, prev_mean = 1000;   // p row cache: same (rs, mean) as the last row
  for (long k = 0; k < R; ++k) {
    const long r = back ? R - 1 - k : k;
    const int rsk = rs_l[r] + 128;
    int slot = m12_slot[rsk];
    if (slot < 0) {
      slot = m12_slot[rsk] = (int16_t)num_slots++;
      int lo, hi;
      ln_m12_any(m12_rows[slot], gpos, a_rs_off + rs_l[r], C, qa, &lo, &hi, qa.q.left);
      m12_lo[slot] = (int8_t)lo;
      m12_hi[slot] = (int8_t)hi;
    }
    const int8_t* m12 = m12_rows[slot];
    if (slot != prev_slot || mean_l[r] != prev_mean) {
      const int32_t mv = c_mean_off + mean_l[r];
      if (qc.q.left) ln_l14<true>(l14, tm14, mv, c_m_off, m12_lo[slot], m12_hi[slot], qc);
      else ln_l14<false>(l14, tm14, mv, c_m_off, m12_lo[slot], m12_hi[slot], qc);
      ln_p_row<false>(prow, m12, l14, sbeta, ts15, C, qd);
      prev_slot = slot;
      prev_mean = mean_l[r];
    }
    if (qb.q.left)
      ln_out_row<true, false>(row, x + r * C, m12, prow, tm13, b_x_off, b_m_off, C, qb, qe);
    else
      ln_out_row<false, false>(row, x + r * C, m12, prow, tm13, b_x_off, b_m_off, C, qb, qe);
    memcpy(out + r * C, row, (size_t)C);
  }
  return true;
}

bool run_sqd_mean(TfLiteContext* ctx, const Group& g) {
  TfLiteEvalTensor *ex = T(ctx, g.x), *em = T(ctx, g.mean), *eo = T(ctx, g.out);
  if (!ex || !em || !eo) return false;
  const int C = eval_last(ex);
  const long n = eval_flat(ex);
  if (C < 1 || C > kMaxDepth || n % C != 0) return false;
  const long R = n / C;
  if (R > kMaxRows || eval_flat(em) != R || eval_flat(eo) != R) return false;
  const int sq = out_t(g.first);
  const Reg& rs = *reg_of(sq, kAamlSqDiff);
  const Reg& rm = *reg_of(g.out, kAamlMean);
  OutQ q;
  if (!addlike_outq(&q, rs) || q.q.left) return false;
  int32_t t_x[256], t_m[256];
  build_scaled(t_x, rs, g.sqd_x_pos);
  build_scaled(t_m, rs, g.sqd_x_pos == 1 ? 2 : 1);
  const int8_t* x = (const int8_t*)ex->data.raw;
  const int8_t* mean = (const int8_t*)em->data.raw;
  static int8_t res[kMaxRows];
  static int16_t order[kMaxRows];
  // Rows grouped by mean value (counting sort): the table depends only on
  // the mean, so it is built once per distinct mean. Each row's result goes
  // to res[r], so the order rows are done in does not matter.
  int16_t start[257];
  for (int v = 0; v <= 256; ++v) start[v] = 0;
  for (long r = 0; r < R; ++r) ++start[mean[r] + 128 + 1];
  for (int v = 0; v < 256; ++v) start[v + 1] = (int16_t)(start[v + 1] + start[v]);
  for (long r = 0; r < R; ++r) order[start[mean[r] + 128]++] = (int16_t)r;
  int32_t lut[256];
  MeanQuant mq;
  mean_quant_init(mq, (size_t)C, rm.mean_in_zp, rm.mean_in_scale, rm.mean_out_zp,
                  rm.mean_out_scale);
  int cur = 1000;
  for (long k = 0; k < R; ++k) {
    const long r = order[k];
    if (mean[r] != cur) {
      // SQD output for every x value with this mean: (s1 - s2)^2 is the
      // same whichever input x is.
      cur = mean[r];
      const int32_t sm = t_m[cur + 128];
      for (int v = 0; v < 256; ++v) {
        const int32_t d = g.sqd_x_pos == 1 ? t_x[v] - sm : sm - t_x[v];
        lut[v] = outq_t<false>(d * d, q);
      }
    }
    const int8_t* xr = x + r * C;
    int32_t sum = 0;
    for (int c = 0; c < C; ++c) sum += lut[xr[c] + 128];
    res[r] = mean_quant(mq, sum);
  }
  memcpy(eo->data.raw, res, (size_t)R);
  return true;
}

// Per-row CPU steps between the LN_RUN passes, with TFLM's own functions;
// the memos they use are in LnMemo.

struct LnRowCtx {
  const Reg* re;    // eps ADD
  const Reg* rr;    // RSQRT
  int8_t eps, var_pos;
  LnMemo* m;
};

bool same_mean_quant(const MeanQuant& a, const MeanQuant& b) {
  return a.n == b.n && a.in_zp == b.in_zp && a.out_zp == b.out_zp &&
         a.in_scale == b.in_scale && a.out_scale == b.out_scale;
}

// The group's memo, set up for q1, q2 (kept when they are the ones it has).
LnMemo* ln_memo(int gi, const MeanQuant& q1, const MeanQuant& q2, LnMemo* spare) {
  int k = g_ln_memo_of_group[gi];
  if (k < 0 && g_ln_memos < kLnMemos) g_ln_memo_of_group[gi] = (int8_t)(k = g_ln_memos++);
  LnMemo* m = k < 0 ? spare : &g_ln_memo[k];
  if (k >= 0 && same_mean_quant(m->q1, q1) && same_mean_quant(m->q2, q2)) return m;
  m->q1 = q1;
  m->q2 = q2;
  mean_cache_init(m->c1, q1);
  mean_cache_init(m->c2, q2);
  for (int v = 0; v < 256; ++v) m->rs_of_var[v] = 1000;
  return m;
}

int8_t ln_mean_of_sum(void* p, int32_t sum) {
  LnMemo& m = *((LnRowCtx*)p)->m;
  return mean_cached(m.q1, m.c1, sum);
}

// elementwise.cc RsqrtEvalQuantized (int8), verbatim math.
int32_t ref_rsqrt(const Reg& r, int32_t i) {
  const int32_t value = i - r.rsq_in_zp;
  const int32_t kShift = 20;
  if (value == 0) return 127;
  int32_t inv_sqrt_multiplier;
  int inv_sqrt_shift;
  tflite::GetInvSqrtQuantizedMultiplierExp(value, tflite::kReverseShift, &inv_sqrt_multiplier,
                                           &inv_sqrt_shift);
  const int32_t data = tflite::MultiplyByQuantizedMultiplier(
      static_cast<int32_t>(1), inv_sqrt_multiplier, inv_sqrt_shift + kShift);
  const int32_t output =
      tflite::MultiplyByQuantizedMultiplier(data, r.rsq_mult, r.rsq_shift - kShift) + r.rsq_out_zp;
  return output < -128 ? -128 : output > 127 ? 127 : output;
}

bool ln_rs_of_sum(void* p, int32_t sum, int8_t* rs) {
  LnRowCtx& c = *(LnRowCtx*)p;
  const int8_t var = mean_cached(c.m->q2, c.m->c2, sum);
  int16_t& memo = c.m->rs_of_var[var + 128];
  if (memo == 1000) {
    const int32_t raw = c.var_pos == 1 ? scaled_in(*c.re, 1, var) + scaled_in(*c.re, 2, c.eps)
                                       : scaled_in(*c.re, 1, c.eps) + scaled_in(*c.re, 2, var);
    const int32_t ve = ref_addlike_out(*c.re, raw);
    // RSQRT's validate_input_func: TFLM fails the op below its zero point.
    memo = ve < c.rr->rsq_in_zp ? (int16_t)-1000 : (int16_t)ref_rsqrt(*c.rr, ve);
  }
  if (memo == -1000) return false;
  *rs = (int8_t)memo;
  return true;
}

// pass 3 writes out only after pass 1 has read in1 / in2, so the NPU reads
// inputs that overlap out in place (the memory planner puts out over an ADD
// input; 6 of BERT's 17). A failed pass 3 (an AXI error, never seen on the
// board) may have overwritten them: the inputs are not saved first (that
// copy cost ~2M cycles per inference), so then the result is lost and an
// error is printed. Without overlap the 11 ops still run on the CPU.
const long kLnMaxBytes = (long)NPU_LN_MAX_ROWS * NPU_LN_MAX_COLS;

bool run_ln_npu(TfLiteContext* ctx, const Group& g) {
  TfLiteEvalTensor *e1 = T(ctx, g.in1), *e2 = T(ctx, g.in2), *eg = T(ctx, g.gamma),
                   *eb = T(ctx, g.beta), *eo = T(ctx, g.out);
  if (!e1 || !e2 || !eg || !eb || !eo) return false;
  const int C = eval_last(eo);
  const long n = eval_flat(eo);
  if (C < 4 || C > NPU_LN_MAX_COLS || n % C != 0 || n > kLnMaxBytes) return false;
  const long R = n / C;
  if (eval_flat(e1) != n || eval_flat(e2) != n || eval_flat(eg) != C || eval_flat(eb) != C)
    return false;
  NpuLnJob j;
  if (!ln_npu_params(g, j.q)) return false;
  LnRowCtx c;
  const Reg* m1 = reg_of(g.mean, kAamlMean);   // first MEAN
  const Reg* m2 = reg_of(g.var, kAamlMean);    // second MEAN
  c.re = reg_of(g.ve, kAamlAdd);
  c.rr = reg_of(g.rs, kAamlRsqrt);
  if (!m1 || !m2 || !c.re || !c.rr) return false;
  c.eps = g.eps_val;
  c.var_pos = g.eps_var_pos;
  MeanQuant q1, q2;
  mean_quant_init(q1, (size_t)C, m1->mean_in_zp, m1->mean_in_scale, m1->mean_out_zp,
                  m1->mean_out_scale);
  mean_quant_init(q2, (size_t)C, m2->mean_in_zp, m2->mean_in_scale, m2->mean_out_zp,
                  m2->mean_out_scale);
  static LnMemo spare;   // when every LnMemo is taken: set up again each call
  c.m = ln_memo((int)(&g - g_groups), q1, q2, &spare);

  int8_t* out = (int8_t*)eo->data.raw;
  const int8_t* in[2] = {(const int8_t*)e1->data.raw, (const int8_t*)e2->data.raw};
  bool overlap = false;
  for (int k = 0; k < 2; ++k) {
    const uintptr_t a = (uintptr_t)in[k], o = (uintptr_t)out;
    if (a < o + (uintptr_t)n && o < a + (uintptr_t)n) overlap = true;
  }
  if (overlap) aaml_fusion_stats.ln_overlap++;
  j.in1 = in[0];
  j.in2 = in[1];
  j.out = out;
  j.gamma = (const int8_t*)eg->data.raw;
  j.beta = (const int8_t*)eb->data.raw;
  j.rows = (int)R;
  j.cols = C;
  j.add = true;
  j.mean_of_sum = ln_mean_of_sum;
  j.rs_of_sum = ln_rs_of_sum;
  j.ctx = &c;
  const int r = npu_layernorm(j);
  if (r == NPU_LN_OK) return true;
  if (r == NPU_LN_OUT_BAD && overlap) {
    // out may have overwritten the inputs: running the ops cannot fix it
    aaml_fusion_stats.ln_lost++;
    printf("[NPU] ln ERROR: pass 3 AXI error, out overlaps an input: tensor %d "
           "(LayerNorm output) is invalid\n", (int)g.out);
    return true;
  }
  return false;              // the 11 ops run one by one
}

// ATTN's per-call tables from the mask, k1, k2 and the registered
// parameters (x is not read). false: run_attn cannot run this call.
struct AttnTabs {
  int C, nvals;
  long rows;
  bool uniform;   // every table constant and all equal: softmax input is luts[0][0]
};
int8_t g_attn_luts[kMaxMaskValues][256];
uint8_t g_attn_lut_of_col[kMaxDepth];

bool attn_tables(TfLiteContext* ctx, const Group& g, AttnTabs& a) {
  TfLiteEvalTensor *ex = T(ctx, g.x), *ek1 = T(ctx, g.k1), *emk = T(ctx, g.mask),
                   *ek2 = T(ctx, g.k2), *eo = T(ctx, g.out);
  if (!ex || !ek1 || !emk || !ek2 || !eo) return false;
  const int C = eval_last(ex);
  const long n = eval_flat(ex);
  if (C < 1 || C > kMaxDepth || n % C != 0 || eval_flat(eo) != n || eval_flat(emk) != C ||
      eval_flat(ek1) != 1 || eval_flat(ek2) != 1)
    return false;
  const long rows = n / C;
  const Reg& r1 = *reg_of(g.m12, kAamlMul);
  const Reg& r2 = *reg_of(g.m13, kAamlAdd);
  const Reg& r3 = *reg_of(g.m14, kAamlAdd);

  // MUL by k1 and ADD of k2: int8 -> int8 tables (TFLM's functions).
  const int8_t k1 = *(const int8_t*)ek1->data.raw;
  const int8_t k2 = *(const int8_t*)ek2->data.raw;
  int8_t f1[256], f3[256];
  int32_t s_k2 = scaled_in(r3, g.add2_a2_pos == 1 ? 2 : 1, k2);
  for (int v = -128; v <= 127; ++v) {
    f1[v + 128] = (int8_t)(g.mul_x_pos == 1 ? ref_mul(r1, v, k1) : ref_mul(r1, k1, v));
    const int32_t sv = scaled_in(r3, g.add2_a2_pos, v);
    f3[v + 128] = (int8_t)ref_addlike_out(r3, g.add2_a2_pos == 1 ? sv + s_k2 : s_k2 + sv);
  }
  // ADD of the mask: one composite table per distinct mask value.
  static int8_t mask_l[kMaxDepth];
  uint8_t* lut_of_col = g_attn_lut_of_col;
  int8_t (*luts)[256] = g_attn_luts;
  int8_t vals[kMaxMaskValues];
  int nvals = 0;
  memcpy(mask_l, emk->data.raw, (size_t)C);
  int32_t t_a1[256];
  build_scaled(t_a1, r2, g.add_a1_pos);
  const int mask_pos = g.add_a1_pos == 1 ? 2 : 1;
  for (int c = 0; c < C; ++c) {
    int j = 0;
    while (j < nvals && vals[j] != mask_l[c]) ++j;
    if (j == nvals) {
      if (nvals == kMaxMaskValues) return false;   // nothing written yet
      vals[nvals++] = mask_l[c];
      const int32_t sm = scaled_in(r2, mask_pos, mask_l[c]);
      for (int v = 0; v < 256; ++v) {
        const int32_t a2 = ref_addlike_out(r2, t_a1[f1[v] + 128] + sm);   // a1 + mask, ADD's sum
        luts[j][v] = f3[a2 + 128];
      }
    }
    lut_of_col[c] = (uint8_t)j;
  }

  bool uniform = true;
  for (int j = 0; j < nvals && uniform; ++j)
    for (int i = 0; i < 256 && uniform; ++i) uniform = luts[j][i] == luts[0][0];
  a.C = C;
  a.rows = rows;
  a.nvals = nvals;
  a.uniform = uniform;
  return true;
}

bool run_attn(TfLiteContext* ctx, const Group& g) {
  AttnTabs a;
  if (!attn_tables(ctx, g, a)) return false;
  if (g.uni == 1 && !a.uniform) {   // cannot happen: the same tables decided dead_skip
    printf("[FUSION] ATTN %d: scores were skipped but the tables are not uniform\n", (int)g.out);
  }
  TfLiteEvalTensor *ex = T(ctx, g.x), *eo = T(ctx, g.out);
  const Reg& rsm = *reg_of(g.out, kAamlSoftmax);
  const int C = a.C;
  const long rows = a.rows;
  const uint8_t* lut_of_col = g_attn_lut_of_col;
  int8_t (*luts)[256] = g_attn_luts;
  tflite::SoftmaxParams sp = {};
  sp.input_multiplier = rsm.sm_mult;
  sp.input_left_shift = rsm.sm_left_shift;
  sp.diff_min = rsm.sm_diff_min;
  const int8_t* x = (const int8_t*)ex->data.raw;
  int8_t* out = (int8_t*)eo->data.raw;
  static int8_t v[kMaxDepth];

  // Every table constant and all equal (the scores saturate after MUL / ADD,
  // 6 of BERT's 8 layers): the softmax input is that constant whatever x is,
  // so every output row is the same row, computed once by the same code.
  const bool uniform = a.uniform;
  const int K4 = npu_k4(C);
  g_st.staged = false;
  g_st.staged_compact = false;
  if (uniform) {
    aaml_fusion_stats.attn_uniform++;
    for (int c = 0; c < C; ++c) v[c] = luts[0][0];
    static int8_t row[kMaxDepth];
    if (!fast_softmax_rows(sp, v, row, 1, C)) return false;   // cannot fail
    if (g.to_bmm && (long)K4 * kUniformRows <= kStagedBytes) {
      const long nr = rows < kUniformRows ? rows : kUniformRows;
      for (long r = 0; r < nr; ++r) memcpy(g_staged + r * K4, row, (size_t)C);
      g_st.staged = true;
      g_st.staged_t = g.out;
      g_st.staged_rows = (int)rows;
      g_st.staged_c = C;
      g_st.staged_k4 = K4;
      g_st.staged_uniform = (int)nr;
      return true;
    }
    for (long r = 0; r < rows; ++r) memcpy(out + r * C, row, (size_t)C);   // x is not read
    return true;
  }
  // Hand-off: the BATCH_MATMUL that reads this output takes it from
  // g_staged, already in the NPU's padded layout; the tensor itself is
  // written only if that BMM cannot use it (aaml_fusion_staged_release).
  if (g.to_bmm && (long)K4 * rows <= kStagedBytes) {
    // rows per batch (the BMM's R): the second to last dimension
    const int R = eo->dims->size >= 2 ? eo->dims->data[eo->dims->size - 2] : 0;
    if (a.nvals == 1 && R > 0 && rows % R == 0 && rows <= kCompMaxRows &&
        rows / R <= kCompMaxBatches) {
      // Compact: flat rows (one value everywhere, the same row for all) are
      // not written; per batch the other rows move up, and one flat row
      // follows them. The BMM computes each distinct row once.
      int8_t fv = 0;
      if (!fast_softmax_rows_mapped(sp, luts[0], x, C, g_staged, K4, (int)rows, C,
                                    g_comp_flat_row, &fv))
        return false;   // cannot fail (C <= kMaxDepth = kSoftmaxMappedMaxDepth)
      const int nb = (int)(rows / R);
      int next = 0;   // next free compact row; never past the row being moved
      for (int b = 0; b < nb; ++b) {
        g_comp_base[b] = (uint16_t)next;
        int nf = 0;
        bool any_flat = false;
        for (int r = 0; r < R; ++r) {
          const int gr = b * R + r;
          if (g_comp_flat_row[gr]) {
            any_flat = true;
            continue;
          }
          if (next + nf != gr)
            memmove(g_staged + (size_t)(next + nf) * K4, g_staged + (size_t)gr * K4, (size_t)C);
          g_comp_slot[gr] = (uint16_t)nf++;
        }
        if (any_flat) {   // at row next + nf <= b * R + R - 1: rows of batch b only
          memset(g_staged + (size_t)(next + nf) * K4, fv, (size_t)C);
          for (int r = 0; r < R; ++r)
            if (g_comp_flat_row[b * R + r]) g_comp_slot[b * R + r] = (uint16_t)nf;
        }
        g_comp_n[b] = (uint16_t)(nf + (any_flat ? 1 : 0));
        next += g_comp_n[b];
      }
      g_st.staged_compact = true;
      g_st.comp_batches = nb;
      g_st.comp_rows = R;
      g_st.comp_flat = fv;
      aaml_fusion_stats.attn_compact_rows += (uint32_t)next;
    } else if (a.nvals == 1) {   // one table for every column: map, max, sum, output fused
      if (!fast_softmax_rows_mapped(sp, luts[0], x, C, g_staged, K4, (int)rows, C))
        return false;   // cannot fail (C <= kMaxDepth = kSoftmaxMappedMaxDepth)
    } else {
      for (long r = 0; r < rows; ++r) {
        const int8_t* xr = x + r * C;
        for (int c = 0; c < C; ++c) v[c] = luts[lut_of_col[c]][xr[c] + 128];
        if (!fast_softmax_rows(sp, v, g_staged + r * K4, 1, C)) return false;   // cannot fail
      }
    }
    g_st.staged = true;
    g_st.staged_t = g.out;
    g_st.staged_rows = (int)rows;
    g_st.staged_c = C;
    g_st.staged_k4 = K4;
    g_st.staged_uniform = 0;
    return true;
  }
  const bool back = rows_backward(out, x);
  for (long k = 0; k < rows; ++k) {
    const long r = back ? rows - 1 - k : k;
    const int8_t* xr = x + r * C;
    for (int c = 0; c < C; ++c) v[c] = luts[lut_of_col[c]][xr[c] + 128];
    if (!fast_softmax_rows(sp, v, out + r * C, 1, C)) return false;   // cannot fail here
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Registration (from the kernels' Prepare)
// ---------------------------------------------------------------------------
void aaml_fusion_register_arith(const TfLiteNode* node, AamlOpKind kind,
                                const tflite::ArithmeticParams& p) {
  Reg* r = reg_for(node, kind);
  if (r == nullptr) return;
  r->in1_off = p.input1_offset;
  r->in2_off = p.input2_offset;
  r->out_off = p.output_offset;
  r->in1_mult = p.input1_multiplier;
  r->in2_mult = p.input2_multiplier;
  r->out_mult = p.output_multiplier;
  r->in1_shift = p.input1_shift;
  r->in2_shift = p.input2_shift;
  r->out_shift = p.output_shift;
  r->left_shift = p.left_shift;
  r->act_min = p.quantized_activation_min;
  r->act_max = p.quantized_activation_max;
}

void aaml_fusion_register_softmax(const TfLiteNode* node, const tflite::SoftmaxParams& p) {
  Reg* r = reg_for(node, kAamlSoftmax);
  if (r == nullptr) return;
  r->sm_mult = p.input_multiplier;
  r->sm_left_shift = p.input_left_shift;
  r->sm_diff_min = p.diff_min;
}

void aaml_fusion_register_mean(const TfLiteNode* node, int32_t input_zp, float input_scale,
                               int32_t output_zp, float output_scale, int num_axis) {
  Reg* r = reg_for(node, kAamlMean);
  if (r == nullptr) return;
  r->mean_in_zp = input_zp;
  r->mean_in_scale = input_scale;
  r->mean_out_zp = output_zp;
  r->mean_out_scale = output_scale;
  r->mean_num_axis = num_axis;
}

void aaml_fusion_register_rsqrt(const TfLiteNode* node, int32_t input_offset,
                                int32_t output_offset, int32_t multiplier, int shift) {
  Reg* r = reg_for(node, kAamlRsqrt);
  if (r == nullptr) return;
  r->rsq_in_zp = input_offset;
  r->rsq_out_zp = output_offset;
  r->rsq_mult = multiplier;
  r->rsq_shift = shift;
}

// ---------------------------------------------------------------------------
// Eval hook
// ---------------------------------------------------------------------------
namespace {
// op's result only feeds an ATTN whose softmax input is one constant this
// invocation: skip it. Decided at the first such op of that ATTN (the mask
// is ready by then, plan_attn_dead) and kept until the ATTN has run.
bool dead_skip(TfLiteContext* ctx, int op) {
  if (!aaml_fusion_enabled || op < 0 || op >= kMaxOps || g_dead_of_op[op] < 0) return false;
  Group& g = g_groups[g_dead_of_op[op]];
  if (op == g.dead_first || g.uni == 0) {
    AttnTabs a;
    g.uni = attn_tables(ctx, g, a) && a.uniform ? 1 : 2;
  }
  if (g.uni != 1) return false;
  aaml_fusion_stats.dead_skipped++;
  return true;
}

int op_of_node(const TfLiteNode* node) {
  if (node == nullptr || node->outputs == nullptr || node->outputs->size < 1) return -1;
  const int t = node->outputs->data[0];
  return t >= 0 && t < kMaxTensors ? g_op_of_out[t] : -1;
}
}  // namespace

// Before every op (MicroGraph::InvokeSubgraph, tflm_patches): the CPU may be
// about to write the op's outputs, and a fused head also the group's final
// output (LN_TAIL, SQD_MEAN, ATTN, BMM_OUT write it, or g_staged's tensor
// later, from the head). A member of a group that ran writes nothing. LN_NPU
// and FC_HEADS write their final output with the NPU only (on a fallback their
// ops run one by one and come here as usual).
void aaml_op_begin(TfLiteContext* ctx, const TfLiteNode* node, int op_index) {
  if (op_index == 0) npu_known_clean_reset();   // a new Invoke: inputs were written
  if (kFusionBuilt && !g_st.planned) build_plan();
  const int op = kFusionBuilt ? op_index : -1;
  if (op >= 0 && op < g_graph.nops && g_role[op] != 0) {
    const Group& g = g_groups[g_group_of_op[op]];
    if (g_role[op] == 2 && g.done) return;
    if (g_role[op] == 1 && g.kind != kLnNpu && g.kind != kFcHeads)
      for (int k = g.first; k <= g.last; ++k)
        for (int i = 0; i < n_out(k); ++i) forget_tensor(ctx, op_at(k)->outputs()->Get(i));
  }
  forget_outputs(ctx, node);
}

bool aaml_fusion_skip_dead(TfLiteContext* context, const TfLiteNode* node) {
  if (!kFusionBuilt) return false;
  if (!g_st.planned) build_plan();
  return dead_skip(context, op_of_node(node));
}

bool aaml_fusion_eval(TfLiteContext* context, const TfLiteNode* node) {
  if (!kFusionBuilt) return false;
  if (!g_st.planned) build_plan();
  if (node == nullptr || node->outputs == nullptr || node->outputs->size < 1) return false;
  const int t = node->outputs->data[0];
  if (t < 0 || t >= kMaxTensors) return false;
  const int op = g_op_of_out[t];
  if (dead_skip(context, op)) return true;
  if (op < 0 || g_role[op] == 0) return false;
  Group& g = g_groups[g_group_of_op[op]];
  if (g_role[op] == 2) {             // member: skip only if the head fused
    if (!g.done) return false;
    if (op == g.last) g.done = false;
    aaml_fusion_stats.skipped_ops++;
    return true;
  }
  g.done = false;
  // A hand-off from an earlier invocation must never be read: ATTN sets it
  // again below only when it writes g_staged this time.
  if (g.kind == kAttn) g_st.staged = false;
  // FC_HEADS / BMM_OUT: the FC / BMM kernel itself (aaml_fusion_fc, _bmm_target)
  if (!aaml_fusion_enabled || g.kind == kFcHeads || g.kind == kBmmOut) return false;
  bool ok = false;
  switch (g.kind) {
    case kLnNpu:   ok = run_ln_npu(context, g); break;
    case kLnTail:  ok = run_ln_tail(context, g); break;
    case kSqdMean: ok = run_sqd_mean(context, g); break;
    case kAttn:    ok = run_attn(context, g); break;
  }
  if (g.kind == kAttn) g.uni = 0;   // decided again next invocation
  if (!ok) return false;
  g.done = true;
  aaml_fusion_stats.fused_calls++;
  return true;
}

namespace {
// Write rows 1.. of the uni_rows_t tensor from its row 0 (the BMM left them).
void uni_rows_fill(TfLiteContext* ctx) {
  int8_t* d = (int8_t*)T(ctx, g_st.uni_rows_t)->data.raw;
  for (int r = 1; r < g_st.uni_rows; ++r)
    memcpy(d + (size_t)r * g_st.uni_row_bytes, d, (size_t)g_st.uni_row_bytes);
  g_st.uni_rows_t = -1;
}

int8_t g_uni_row[4096] __attribute__((aligned(64)));

// FC on an input whose rows are all row 0: the NPU computes output row 0 (from
// a copy of input row 0: the planner may overlap output and input) and the
// CPU copies it to every row. false: rows written, the FC runs as usual.
bool fc_uniform_rows(TfLiteContext* ctx, const TfLiteNode* node,
                     const tflite::FullyConnectedParams& p) {
  TfLiteEvalTensor* ein = T(ctx, node->inputs->data[0]);
  TfLiteEvalTensor* ew = T(ctx, node->inputs->data[1]);
  TfLiteEvalTensor* eb = node->inputs->size > 2 && node->inputs->data[2] >= 0
                             ? T(ctx, node->inputs->data[2]) : nullptr;
  TfLiteEvalTensor* eo = T(ctx, node->outputs->data[0]);
  const int R = g_st.uni_rows;
  if (!aaml_fusion_enabled || !ein || !ew || !eo || ew->dims == nullptr || ew->dims->size != 2) {
    uni_rows_fill(ctx);
    return false;
  }
  const int M = ew->dims->data[0], K = ew->dims->data[1];
  if (K != g_st.uni_row_bytes || K > (int)sizeof(g_uni_row) || eval_flat(ein) != (long)R * K ||
      eval_flat(eo) != (long)R * M || (eb && eval_flat(eb) != M)) {
    uni_rows_fill(ctx);
    return false;
  }
  memcpy(g_uni_row, ein->data.raw, (size_t)K);
  int8_t* out = (int8_t*)eo->data.raw;
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  if (!npu_fc_int8(g_uni_row, (const int8_t*)ew->data.raw,
                   eb ? (const int32_t*)eb->data.raw : nullptr, out, 1, K, M, q)) {
    // out row 0 may now overlap input row 0: put the input back from the copy
    memcpy(ein->data.raw, g_uni_row, (size_t)K);
    uni_rows_fill(ctx);
    return false;
  }
  for (int r = 1; r < R; ++r) memcpy(out + (size_t)r * M, out, (size_t)M);
  g_st.uni_rows_t = -1;
  aaml_fusion_stats.fc_uniform++;
  return true;
}
}  // namespace

// FC_HEADS: called by the FC kernel's int8 Eval instead of aaml_fusion_eval.
bool aaml_fusion_fc(TfLiteContext* context, const TfLiteNode* node,
                    const tflite::FullyConnectedParams& p) {
  if (!kFusionBuilt) return false;
  if (!g_st.planned) build_plan();
  if (node == nullptr || node->outputs == nullptr || node->outputs->size < 1 ||
      node->inputs == nullptr || node->inputs->size < 2)
    return false;
  const int t = node->outputs->data[0];
  if (t < 0 || t >= kMaxTensors) return false;
  const int op = g_op_of_out[t];
  if (dead_skip(context, op)) return true;
  if (g_st.uni_rows_t >= 0 && node->inputs->data[0] == g_st.uni_rows_t)
    return fc_uniform_rows(context, node, p);
  if (op < 0 || g_role[op] != 1) return false;
  Group& g = g_groups[g_group_of_op[op]];
  if (g.kind != kFcHeads) return false;
  g.done = false;
  if (!aaml_fusion_enabled) return false;

  TfLiteEvalTensor* ein = T(context, node->inputs->data[0]);
  TfLiteEvalTensor* ew = T(context, node->inputs->data[1]);
  TfLiteEvalTensor* eb = node->inputs->size > 2 && node->inputs->data[2] >= 0
                             ? T(context, node->inputs->data[2]) : nullptr;
  TfLiteEvalTensor* eo = T(context, g.out);
  if (!ein || !ew || !eo || ew->dims == nullptr || ew->dims->size != 2) return false;
  const int M = ew->dims->data[0], K = ew->dims->data[1];
  const long N = g.fc_rows;
  if (M != g.fc_heads * g.fc_head || eval_flat(ein) != N * K || eval_flat(eo) != N * M ||
      (eb && eval_flat(eb) != M))
    return false;
  const int8_t* in = (const int8_t*)ein->data.raw;
  int8_t* out = (int8_t*)eo->data.raw;
  // The NPU reads the input while it writes the output: they must not share
  // bytes (the memory planner may overlap them when this FC is the input's
  // last use).
  const uintptr_t ib = (uintptr_t)in, ie = ib + (size_t)N * K;
  const uintptr_t ob = (uintptr_t)out, oe = ob + (size_t)N * M;
  if (ib < oe && ob < ie) return false;
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  if (!npu_fc_int8_heads(in, (const int8_t*)ew->data.raw,
                         eb ? (const int32_t*)eb->data.raw : nullptr, out, (int)N, K, M,
                         g.fc_head, q))
    return false;   // the FC, RESHAPE and TRANSPOSE run as usual and rewrite it all
  g.done = true;
  aaml_fusion_stats.fused_calls++;
  return true;
}

namespace {
Group* bmm_group(const TfLiteNode* node) {
  if (!kFusionBuilt || node == nullptr || node->outputs == nullptr || node->outputs->size < 1)
    return nullptr;
  if (!g_st.planned) build_plan();
  const int t = node->outputs->data[0];
  if (t < 0 || t >= kMaxTensors) return nullptr;
  const int op = g_op_of_out[t];
  if (op < 0 || g_role[op] != 1) return nullptr;
  Group& g = g_groups[g_group_of_op[op]];
  return g.kind == kBmmOut ? &g : nullptr;
}
}  // namespace

// BMM_OUT: where the BMM may write its output directly (RESHAPE's output,
// rows heads * H apart). The memory planner may let it share bytes with the
// BMM's inputs (this BMM is their last use): the caller must read all of
// both inputs before writing (npu_bmm_int8_kn_batch with stage_all).
bool aaml_fusion_bmm_target(TfLiteContext* context, const TfLiteNode* node, int8_t** out,
                            int* heads) {
  Group* g = bmm_group(node);
  if (g == nullptr) return false;
  g->done = false;
  if (!aaml_fusion_enabled || node->inputs == nullptr || node->inputs->size != 2) return false;
  TfLiteEvalTensor* eo = T(context, g->out);
  TfLiteEvalTensor* eb = T(context, node->outputs->data[0]);   // the BMM's own output
  if (!eo || !eb || eb->dims == nullptr || eb->dims->size != 4) return false;
  const long n = (long)g->fc_rows * g->fc_heads * g->fc_head;
  if (eval_flat(eo) != n || eb->dims->data[0] != 1 || eb->dims->data[1] != g->fc_heads ||
      eb->dims->data[2] != g->fc_rows || eb->dims->data[3] != g->fc_head)
    return false;
  *out = (int8_t*)eo->data.raw;
  *heads = g->fc_heads;
  return true;
}

bool aaml_fusion_bmm_row0_only(TfLiteContext*, const TfLiteNode* node, int rows,
                               int row_bytes) {
  Group* g = bmm_group(node);
  if (g == nullptr || !aaml_fusion_enabled || !g->out_to_fc) return false;
  g_st.uni_rows_t = g->out;
  g_st.uni_rows = rows;
  g_st.uni_row_bytes = row_bytes;
  return true;
}

// The BMM wrote the whole RESHAPE output: TRANSPOSE and RESHAPE skip.
void aaml_fusion_bmm_done(const TfLiteNode* node) {
  Group* g = bmm_group(node);
  if (g == nullptr) return;
  g->done = true;
  aaml_fusion_stats.fused_calls++;
}

// ATTN -> BATCH_MATMUL hand-off. Non-null: this BMM's first input is held
// in the returned buffer, rows *row_stride bytes apart (the tensor was not
// written). The BMM must call aaml_fusion_staged_release either way.
const int8_t* aaml_fusion_staged_input(TfLiteContext*, const TfLiteNode* node, int* row_stride,
                                       int* rows, int* uniform_rows) {
  if (!g_st.staged || node == nullptr || node->inputs == nullptr || node->inputs->size < 1 ||
      node->inputs->data[0] != g_st.staged_t)
    return nullptr;
  *row_stride = g_st.staged_k4;
  *rows = g_st.staged_rows;
  *uniform_rows = g_st.staged_uniform;
  return g_staged;
}

// Compact hand-off (the BMM must use it this way, or release it unused):
// false when the staged rows are not compact.
bool aaml_fusion_staged_compact(const TfLiteNode* node, int* batches, int* rows,
                                const uint16_t** n, const uint16_t** base,
                                const uint16_t** slot) {
  if (!g_st.staged || !g_st.staged_compact || node == nullptr || node->inputs == nullptr ||
      node->inputs->size < 1 || node->inputs->data[0] != g_st.staged_t)
    return false;
  *batches = g_st.comp_batches;
  *rows = g_st.comp_rows;
  *n = g_comp_n;
  *base = g_comp_base;
  *slot = g_comp_slot;
  return true;
}

// used = false: the BMM goes another way, so write the tensor from the
// staged rows first.
void aaml_fusion_staged_release(TfLiteContext* context, const TfLiteNode* node, bool used) {
  if (!g_st.staged || node == nullptr || node->inputs == nullptr || node->inputs->size < 1 ||
      node->inputs->data[0] != g_st.staged_t)
    return;
  g_st.staged = false;
  const bool compact = g_st.staged_compact;
  g_st.staged_compact = false;
  if (used) return;
  TfLiteEvalTensor* e = T(context, g_st.staged_t);
  int8_t* dst = (int8_t*)e->data.raw;
  if (compact) {
    for (int r = 0; r < g_st.staged_rows; ++r) {
      const int b = r / g_st.comp_rows;
      memcpy(dst + (size_t)r * g_st.staged_c,
             g_staged + (size_t)(g_comp_base[b] + g_comp_slot[r]) * g_st.staged_k4,
             (size_t)g_st.staged_c);
    }
    return;
  }
  for (int r = 0; r < g_st.staged_rows; ++r) {
    const int sr = g_st.staged_uniform > 0 ? 0 : r;   // uniform: row 0 holds every row
    memcpy(dst + (size_t)r * g_st.staged_c, g_staged + (size_t)sr * g_st.staged_k4,
           (size_t)g_st.staged_c);
  }
}

#endif  // TFLM_MODEL_ENABLED

