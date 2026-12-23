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

#if !defined(TFLM_MODEL_ENABLED) || !TFLM_MODEL_ENABLED
// Firmware without a model: no TFLM kernels call in, and there is no g_model.
void aaml_fusion_register_arith(const TfLiteNode*, AamlOpKind, const tflite::ArithmeticParams&) {}
void aaml_fusion_register_softmax(const TfLiteNode*, const tflite::SoftmaxParams&) {}
void aaml_fusion_register_mean(const TfLiteNode*, int32_t, float, int32_t, float, int) {}
void aaml_fusion_register_rsqrt(const TfLiteNode*, int32_t, int32_t, int32_t, int) {}
void aaml_fusion_register_fc(const int8_t*, int, int, int32_t, int32_t) {}
bool aaml_fusion_eval(TfLiteContext*, const TfLiteNode*) { return false; }
bool aaml_fusion_fc(TfLiteContext*, const TfLiteNode*, const tflite::FullyConnectedParams&) {
  return false;
}
bool aaml_fusion_bmm_target(TfLiteContext*, const TfLiteNode*, int8_t**, int*) { return false; }
void aaml_fusion_bmm_done(const TfLiteNode*, bool) {}
const int8_t* aaml_fusion_staged_input(TfLiteContext*, const TfLiteNode*, int*, int*, bool*) {
  return nullptr;
}
void aaml_fusion_staged_release(TfLiteContext*, const TfLiteNode*, bool) {}
const int8_t* aaml_fusion_vt_input(TfLiteContext*, const TfLiteNode*, int*) { return nullptr; }
void aaml_fusion_vt_release(TfLiteContext*, const TfLiteNode*, bool) {}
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
// .bss/.bss.*/COMMON only; main() clears .sbss); a struct this size goes to .bss.
struct State {
  int num_regs;
  int num_groups;
  bool regs_init;
  bool planned;
  // ATTN -> BATCH_MATMUL hand-off: tensor `staged_t` is held in g_staged
  // (rows of staged_c bytes, staged_k4 apart) instead of in the arena.
  bool staged;
  bool staged_npu;   // the NPU wrote g_staged (v3 Opt E): no dirty line
  // v3 Opt F: no line of g_staged is in the D-cache (the CPU has not touched
  // it since the NPU last wrote it), so the softmax skips out_prepare. false
  // at boot (crt0 zeroed .bss through the cache).
  bool staged_no_lines;
  int staged_t, staged_rows, staged_c, staged_k4;
  // v3 Opt F, FC_HEADS -> BATCH_MATMUL hand-off: tensor `vt_t` is held
  // transposed at vt_p ([vt_heads * vt_head][vt_rows], rows vt_ld apart).
  bool vt;
  int vt_t, vt_ld, vt_rows, vt_heads, vt_head;
  const int8_t* vt_p;
  // plan_row0: g_staged holds one row per head of staged_total equal rows;
  // row0: only row 0 of tensor row0_t was written (the FC reading it is next).
  bool staged_row0, row0;
  int staged_total, row0_t;
  int pad[2];
};
State g_st;

// ATTN output rows padded to the NPU's K4 stride, read by the next
// BATCH_MATMUL in place (no copy). 128 KB: BERT's [8 * 125][128].
const int kStagedBytes = 1 << 17;
int8_t g_staged[kStagedBytes] __attribute__((aligned(64)));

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
  // 2c: dead = FC_HEADS whose output only feeds a skipped QK^T (not run);
  //     const_row = ATTN whose scores are constant (one row, then copies)
  bool dead, const_row;
  // ATTN (const_row) and the BMM_OUT that reads it: P x V and the FC after it
  // compute one row (plan_row0). ATTN: fc_heads, fc_rows = heads and N too.
  bool row0;
  // v3 Opt F: FC_HEADS whose output only a BATCH_MATMUL reads, as its second
  // input (attention's V): the FC hands it over transposed (npu_fc_int8_vt)
  bool vt;
};

Group g_groups[kMaxGroups];
int8_t g_role[kMaxOps];       // 0 none, 1 head, 2 member, 3 dead (2c)
constexpr int8_t kRoleDead = 3;
int16_t g_group_of_op[kMaxOps];
int16_t g_op_of_out[kMaxTensors];
int8_t g_fc_sp[kMaxOps];      // v3 Opt K: 1 = record the output, 2 = read that record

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

// 2c: when MUL(scores, k1) gives one value for every int8 score, the scores
// do not matter: QK^T and the FC_HEADS groups that make Q and K are not run,
// and run_attn computes one row and copies it (the mask is the same for
// every row and head).
void plan_const_attn() {
#ifndef AAML_NO_CONST_ATTN
  using namespace tflite;
  for (int gi = 0; gi < g_st.num_groups; ++gi) {
    Group& g = g_groups[gi];
    if (g.kind != kAttn) continue;
    // (1) the MUL gives one value for all 256 scores
    const Reg* r1 = reg_of(g.m12, kAamlMul);
    if (r1 == nullptr) continue;
    const int8_t k1 =
        (int8_t)g_graph.model->buffers()->Get(tensor(g.k1)->buffer())->data()->Get(0);
    int32_t c0 = 0;
    bool same = true;
    for (int v = -128; v <= 127 && same; ++v) {
      const int32_t y = g.mul_x_pos == 1 ? ref_mul(*r1, v, k1) : ref_mul(*r1, k1, v);
      if (v == -128) c0 = y;
      same = y == c0;
    }
    if (!same) continue;
    // (2) the scores come from a BATCH_MATMUL that only this MUL reads
    if (!private_to(g.x, 1)) continue;
    const int qk = g_op_of_out[g.x];
    if (qk < 0 || !is_op(qk, BuiltinOperator_BATCH_MATMUL, 2) || g_role[qk] != 0) continue;
    // (3) both of its inputs are FC_HEADS outputs that only it reads
    Group* src[2] = {nullptr, nullptr};
    for (int k = 0; k < 2; ++k) {
      const int t = in_t(qk, k);
      const int op = t < 0 ? -1 : g_op_of_out[t];
      if (op < 0 || g_role[op] == 0 || !private_to(t, 1)) break;
      Group& s = g_groups[g_group_of_op[op]];
      if (s.kind == kFcHeads && s.out == t) src[k] = &s;
    }
    if (src[0] == nullptr || src[1] == nullptr || src[0] == src[1]) continue;
    // mark: Q, K and QK^T are not run; the chain computes one row
    src[0]->dead = src[1]->dead = true;
    g_role[qk] = kRoleDead;
    g.const_row = true;
    aaml_fusion_stats.const_attn++;
  }
#endif
}

// const_row ATTN (2c) -> BMM_OUT -> FULLY_CONNECTED: all N rows of each head's
// probabilities are equal, so all N rows of P x V, and then of the FC's output,
// are equal for any input. ATTN hands over one row per head, the BMM writes
// row 0 of the RESHAPE output, and the FC computes it and repeats it. Only when
// that FC is the RESHAPE output's one reader, so nobody sees the other rows.
void plan_row0() {
#ifndef AAML_NO_ROW0
  using namespace tflite;
  for (int gi = 0; gi < g_st.num_groups; ++gi) {
    Group& g = g_groups[gi];
    if (g.kind != kAttn || !g.const_row || !g.to_bmm || rank(g.out) != 4 || dim(g.out, 0) != 1)
      continue;
    const int Hn = dim(g.out, 1), N = dim(g.out, 2);
    if (N < 2) continue;
    int bmm = -1, fc = -1;
    for (int j = g.last + 1; j < g_graph.nops && bmm < 0; ++j)
      if (is_op(j, BuiltinOperator_BATCH_MATMUL, 2) && in_t(j, 0) == g.out) bmm = j;
    if (bmm < 0 || in_t(bmm, 1) == g.out || g_role[bmm] != 1) continue;
    Group& b = g_groups[g_group_of_op[bmm]];
    if (b.kind != kBmmOut || b.fc_heads != Hn || b.fc_rows != N || !private_to(b.out, 1)) continue;
    for (int j = b.last + 1; j < g_graph.nops && fc < 0; ++j)
      if (opcode(j) == BuiltinOperator_FULLY_CONNECTED && n_in(j) >= 2 && in_t(j, 0) == b.out) fc = j;
    if (fc < 0 || g_role[fc] != 0 || n_out(fc) != 1 || in_t(fc, 1) == b.out) continue;
    const int w = in_t(fc, 1), o = out_t(fc);
    if (!is_int8(w) || !is_int8(o) || rank(w) != 2 || dim(w, 1) != Hn * b.fc_head ||
        flat(o) != (long)N * dim(w, 0))
      continue;
    g.row0 = b.row0 = true;
    g.fc_heads = Hn;
    g.fc_rows = N;
    aaml_fusion_stats.row0++;
  }
#endif
}

// v3 Opt F: an FC_HEADS output read only by a BATCH_MATMUL as its second
// input (y of probs x V, no adj_y) is handed over transposed: y^T is the A
// operand that BMM needs, so neither the FC nor the BMM writes or transposes
// the tensor. Checked again at run time (aaml_fusion_fc, the BMM kernel).
void plan_vt() {
  using namespace tflite;
  for (int gi = 0; gi < g_st.num_groups; ++gi) {
    Group& g = g_groups[gi];
    if (g.kind != kFcHeads || g.dead || !private_to(g.out, 1)) continue;
    for (int j = g.last + 1; j < g_graph.nops; ++j) {
      if (n_in(j) < 1) continue;
      bool reads = false;
      for (int k = 0; k < n_in(j); ++k) reads = reads || in_t(j, k) == g.out;
      if (!reads) continue;
      if (is_op(j, BuiltinOperator_BATCH_MATMUL, 2) && in_t(j, 1) == g.out &&
          in_t(j, 0) != g.out && g_role[j] != kRoleDead) {
        const BatchMatMulOptions* o = op_at(j)->builtin_options_as_BatchMatMulOptions();
        if (o == nullptr || (!o->adj_x() && !o->adj_y())) {
          g.vt = true;
          aaml_fusion_stats.vt++;
        }
      }
      break;
    }
  }
}

// v3 Opt K: FULLY_CONNECTED at op i, read by the FULLY_CONNECTED at op i + 1, so
// nothing can change the tensor or the NPU's record in between. Neither may
// belong to another group. Whether the values suit it (zero points, a packed
// filter) is checked at run time: a wrong guess only costs the SP_CAPs.
void plan_fc_sp() {
#ifndef AAML_NO_FC_SP
  using namespace tflite;
  for (int i = 0; i + 1 < g_graph.nops; ++i) {
    if (opcode(i) != BuiltinOperator_FULLY_CONNECTED ||
        opcode(i + 1) != BuiltinOperator_FULLY_CONNECTED || g_role[i] != 0 || g_role[i + 1] != 0 ||
        g_fc_sp[i] != 0 || n_out(i) != 1 || n_in(i + 1) < 2 || n_out(i + 1) != 1)
      continue;
    const int x = out_t(i), w = in_t(i + 1, 1);
    if (in_t(i + 1, 0) != x || !is_int8(x) || !is_int8(w) || !is_const(w) || rank(w) != 2) continue;
    if (dim(w, 1) % NPU_SP_TILE != 0 || dim(w, 1) > NPU_MAX_K) continue;
    g_fc_sp[i] = 1;
    g_fc_sp[i + 1] = 2;
    aaml_fusion_stats.fc_sp++;
  }
#endif
}

void build_plan() {
  g_st.planned = true;
  memset(g_fc_sp, 0, sizeof(g_fc_sp));
  memset(g_role, 0, sizeof(g_role));
  g_st.num_groups = 0;
  for (int t = 0; t < kMaxTensors; ++t) g_op_of_out[t] = -1;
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
  plan_const_attn();
  plan_row0();
  plan_vt();
  plan_fc_sp();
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

// Per-row CPU steps between the LN_RUN passes, with TFLM's own functions.
struct LnRowCtx {
  const Reg* m1;    // first MEAN
  const Reg* m2;    // second MEAN
  const Reg* re;    // eps ADD
  const Reg* rr;    // RSQRT
  int C;
  int8_t eps, var_pos;
  MeanQuant q1, q2;         // m1, m2 set up for C
  int16_t rs_of_var[256];   // memo, 1000 = not yet
};

int8_t ln_mean_of_sum(void* p, int32_t sum) {
  const LnRowCtx& c = *(const LnRowCtx*)p;
  return mean_quant(c.q1, sum);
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

// RS from the VAR (the second MEAN's int8 output); the NPU computes the VAR
// itself for most rows (v3 Opt I), ln_rs_of_sum below for the others.
bool ln_rs_of_var(void* p, int8_t var, int8_t* rs) {
  LnRowCtx& c = *(LnRowCtx*)p;
  int16_t& memo = c.rs_of_var[var + 128];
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

bool ln_rs_of_sum(void* p, int32_t sum, int8_t* rs) {
  return ln_rs_of_var(p, mean_quant(((LnRowCtx*)p)->q2, sum), rs);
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
  c.m1 = reg_of(g.mean, kAamlMean);
  c.m2 = reg_of(g.var, kAamlMean);
  c.re = reg_of(g.ve, kAamlAdd);
  c.rr = reg_of(g.rs, kAamlRsqrt);
  if (!c.m1 || !c.m2 || !c.re || !c.rr) return false;
  c.C = C;
  c.eps = g.eps_val;
  c.var_pos = g.eps_var_pos;
  mean_quant_init(c.q1, (size_t)C, c.m1->mean_in_zp, c.m1->mean_in_scale, c.m1->mean_out_zp,
                  c.m1->mean_out_scale);
  mean_quant_init(c.q2, (size_t)C, c.m2->mean_in_zp, c.m2->mean_in_scale, c.m2->mean_out_zp,
                  c.m2->mean_out_scale);
  for (int v = 0; v < 256; ++v) c.rs_of_var[v] = 1000;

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
  const MeanQuant* mq[2] = {&c.q1, &c.q2};
  for (int i = 0; i < 2; ++i) {
    j.mq_ok[i] = mq[i]->fast;
    j.mq_k[i] = mq[i]->k;
    j.mq_b[i] = mq[i]->b;
    j.mq_zp[i] = mq[i]->out_zp;
  }
  j.rs_of_var = ln_rs_of_var;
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

// AAML: run_attn's tables depend only on the group's quantization parameters
// (fixed after Prepare), the constants k1, k2 and the mask row. Each ATTN group
// keeps its last tables and rebuilds them only when k1, k2 or the mask changes,
// so the result is the same as rebuilding every time, for any input.
struct AttnCache {
  bool used;                         // this slot belongs to a group
  bool valid;                        // the tables below match k1, k2, c, mask
  int32_t out;                       // the group's output tensor
  int8_t k1, k2;
  int c;                             // length of the mask row
  int nvals;                         // distinct mask values = tables in luts
  int8_t mask[kMaxDepth];
  uint8_t lut_of_col[kMaxDepth];
  int8_t luts[kMaxMaskValues][256];
};
const int kMaxAttnCache = 8;                  // BERT-Medium has 8 ATTN groups
AttnCache g_attn_cache[kMaxAttnCache + 1];    // zero-filled; the last is scratch

AttnCache& attn_cache_for(int32_t out) {
  for (int i = 0; i < kMaxAttnCache; ++i) {
    AttnCache& e = g_attn_cache[i];
    if (e.used && e.out == out) return e;
    if (!e.used) {
      e.used = true;
      e.valid = false;
      e.out = out;
      return e;
    }
  }
  AttnCache& s = g_attn_cache[kMaxAttnCache];  // all slots taken: never reused
  s.valid = false;
  return s;
}

bool run_attn(TfLiteContext* ctx, const Group& g) {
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
  const Reg& rsm = *reg_of(g.out, kAamlSoftmax);

  const int8_t k1 = *(const int8_t*)ek1->data.raw;
  const int8_t k2 = *(const int8_t*)ek2->data.raw;
  // AAML: reuse this group's tables while k1, k2 and the mask row are unchanged.
  AttnCache& e = attn_cache_for(g.out);
  int8_t* mask_l = e.mask;
  uint8_t* lut_of_col = e.lut_of_col;
  int8_t (*luts)[256] = e.luts;
  int& nvals = e.nvals;
  const bool hit = e.valid && e.k1 == k1 && e.k2 == k2 && e.c == C &&
                   memcmp(mask_l, emk->data.raw, (size_t)C) == 0;
  if (!hit) {
    e.valid = false;
    // MUL by k1 and ADD of k2: int8 -> int8 tables (TFLM's functions).
    int8_t f1[256], f3[256];
    int32_t s_k2 = scaled_in(r3, g.add2_a2_pos == 1 ? 2 : 1, k2);
    for (int v = -128; v <= 127; ++v) {
      f1[v + 128] = (int8_t)(g.mul_x_pos == 1 ? ref_mul(r1, v, k1) : ref_mul(r1, k1, v));
      const int32_t sv = scaled_in(r3, g.add2_a2_pos, v);
      f3[v + 128] = (int8_t)ref_addlike_out(r3, g.add2_a2_pos == 1 ? sv + s_k2 : s_k2 + sv);
    }
    // ADD of the mask: one composite table per distinct mask value.
    int8_t vals[kMaxMaskValues];
    nvals = 0;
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
    e.k1 = k1;
    e.k2 = k2;
    e.c = C;
    e.valid = true;
  }  // !hit

  tflite::SoftmaxParams sp = {};
  sp.input_multiplier = rsm.sm_mult;
  sp.input_left_shift = rsm.sm_left_shift;
  sp.diff_min = rsm.sm_diff_min;
  const int8_t* x = (const int8_t*)ex->data.raw;
  int8_t* out = (int8_t*)eo->data.raw;
  static int8_t v[kMaxDepth];
  // Hand-off: the BATCH_MATMUL that reads this output takes it from
  // g_staged, already in the NPU's padded layout; the tensor itself is
  // written only if that BMM cannot use it (aaml_fusion_staged_release).
  const int K4 = npu_k4(C);
  g_st.staged = false;
  if (g.to_bmm && (long)K4 * rows <= kStagedBytes) {
    // v3 Opt E: when every column uses the same table the NPU runs the table
    // and the softmax on all rows (2c: row 0, written to every row). In BERT's
    // int8 model every mask value gives the same table (the host model's six
    // random mask shapes, padding included, all run here). Anything else, or
    // an NPU error, takes the CPU loop, which writes every row again.
    bool one_table = true;
    for (int j = 1; j < nvals && one_table; ++j) one_table = memcmp(luts[j], luts[0], 256) == 0;
    // v3 Opt F: drop every line of g_staged once (its contents do not
    // matter here); while only the NPU writes it, no line comes back and
    // the softmax skips out_prepare.
    if (one_table && !g_st.staged_no_lines) {
      npu_cache_drop(g_staged, kStagedBytes);
      g_st.staged_no_lines = true;
    }
    // plan_row0: one row per head is enough for the BMM
    const bool row0 = g.row0 && rows == (long)g.fc_heads * g.fc_rows;
    const long nr = row0 ? g.fc_heads : rows;
    const bool on_npu = one_table && npu_softmax_rows(x, g_staged, (int)nr, C, K4, g.const_row,
                                                      luts[0], fast_softmax_exp0(sp), true);
    if (!on_npu) g_st.staged_no_lines = false;   // the CPU loop below writes it
    for (long r = 0; r < nr && !on_npu; ++r) {
      if (g.const_row && r > 0) {    // 2c: every row equals row 0
        memcpy(g_staged + r * K4, g_staged, (size_t)C);
        continue;
      }
      const int8_t* xr = x + r * C;
      for (int c = 0; c < C; ++c) v[c] = luts[lut_of_col[c]][xr[c] + 128];
      if (!fast_softmax_rows(sp, v, g_staged + r * K4, 1, C)) return false;   // cannot fail
    }
    g_st.staged = true;
    g_st.staged_npu = on_npu;
    g_st.staged_t = g.out;
    g_st.staged_rows = (int)nr;
    g_st.staged_row0 = row0;
    g_st.staged_total = (int)rows;
    g_st.staged_c = C;
    g_st.staged_k4 = K4;
    return true;
  }
  if (g.const_row) {                 // 2c: every row is the same; x is not read
    for (int c = 0; c < C; ++c) v[c] = luts[lut_of_col[c]][0];
    if (!fast_softmax_rows(sp, v, out, 1, C)) return false;
    for (long r = 1; r < rows; ++r) memcpy(out + r * C, out, (size_t)C);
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
void aaml_fusion_register_fc(const int8_t* filter, int M, int K, int32_t filter_offset,
                             int32_t input_offset) {
#ifndef AAML_NO_FC_SP
  if (!kFusionBuilt || filter_offset != 0 || input_offset != 128) return;
  npu_sp_pack(filter, M, K);          // false: that FC runs dense
#else
  (void)filter; (void)M; (void)K; (void)filter_offset; (void)input_offset;
#endif
}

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
bool aaml_fusion_eval(TfLiteContext* context, const TfLiteNode* node) {
  if (!kFusionBuilt) return false;
  if (!g_st.planned) build_plan();
  if (node == nullptr || node->outputs == nullptr || node->outputs->size < 1) return false;
  const int t = node->outputs->data[0];
  if (t < 0 || t >= kMaxTensors) return false;
  const int op = g_op_of_out[t];
  if (op < 0 || g_role[op] == 0) return false;
  if (g_role[op] == kRoleDead) {     // 2c: QK^T is not needed
    if (!aaml_fusion_enabled) return false;
    aaml_fusion_stats.skipped_ops++;
    return true;
  }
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
  if (!ok) return false;
  g.done = true;
  aaml_fusion_stats.fused_calls++;
  return true;
}

namespace {
// plan_row0: the BMM wrote only row 0 of this FC's input. true: output done.
// false: the input is complete again, the FC runs as usual.
bool fc_row0(TfLiteContext* context, const TfLiteNode* node,
             const tflite::FullyConnectedParams& p) {
  g_st.row0 = false;
  TfLiteEvalTensor* ein = T(context, node->inputs->data[0]);
  TfLiteEvalTensor* ew = T(context, node->inputs->data[1]);
  TfLiteEvalTensor* eb = node->inputs->size > 2 && node->inputs->data[2] >= 0
                             ? T(context, node->inputs->data[2]) : nullptr;
  TfLiteEvalTensor* eo = T(context, node->outputs->data[0]);
  int8_t* in = (int8_t*)ein->data.raw;
  const int K = eval_last(ein);
  const long N = eval_flat(ein) / K;
  if (ew->dims->size == 2 && ew->dims->data[1] == K) {
    const int M = ew->dims->data[0];
    const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                        p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
    if (eval_flat(eo) == N * M && (!eb || eval_flat(eb) == M) &&
        npu_fc_int8_repeat(in, (const int8_t*)ew->data.raw,
                           eb ? (const int32_t*)eb->data.raw : nullptr, (int8_t*)eo->data.raw,
                           (int)N, K, M, q)) {
      aaml_fusion_stats.fused_calls++;
      return true;
    }
  }
  for (long r = 1; r < N; ++r) memcpy(in + r * K, in, (size_t)K);
  return false;
}
}  // namespace

namespace {
// FC_SP (v3 Opt K): the two FCs of a pair. false: run the FC as usual.
bool fc_sp(TfLiteContext* context, const TfLiteNode* node, const tflite::FullyConnectedParams& p,
           bool second) {
  TfLiteEvalTensor* ein = T(context, node->inputs->data[0]);
  TfLiteEvalTensor* ew = T(context, node->inputs->data[1]);
  TfLiteEvalTensor* eb = node->inputs->size > 2 && node->inputs->data[2] >= 0
                             ? T(context, node->inputs->data[2]) : nullptr;
  TfLiteEvalTensor* eo = T(context, node->outputs->data[0]);
  if (!ein || !ew || !eo || ew->dims == nullptr || ew->dims->size != 2) return false;
  const int M = ew->dims->data[0], K = ew->dims->data[1];
  if (M < 1 || K < 1) return false;
  const long N = eval_flat(ein) / K;
  if (N < 1 || eval_flat(ein) != N * K || eval_flat(eo) != N * M || (eb && eval_flat(eb) != M))
    return false;
  // the first FC only records zeros if its output zero point is -128
  if (!second && p.output_offset != -128) return false;
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  return (second ? npu_fc_int8_sp : npu_fc_int8_cap)(
      (const int8_t*)ein->data.raw, (const int8_t*)ew->data.raw,
      eb ? (const int32_t*)eb->data.raw : nullptr, (int8_t*)eo->data.raw, (int)N, K, M, q);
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
  if (g_st.row0 && node->inputs->data[0] == g_st.row0_t) return fc_row0(context, node, p);
  const int op = g_op_of_out[t];
  if (op >= 0 && g_fc_sp[op] != 0 && aaml_fusion_enabled)
    return fc_sp(context, node, p, g_fc_sp[op] == 2);
  if (op < 0 || g_role[op] != 1) return false;
  Group& g = g_groups[g_group_of_op[op]];
  if (g.kind != kFcHeads) return false;
  g.done = false;
  if (!aaml_fusion_enabled) return false;
  if (g.dead) {                      // 2c: only the skipped QK^T reads Q / K
    g.done = true;                   // RESHAPE and TRANSPOSE skip too
    aaml_fusion_stats.skipped_ops++;
    return true;
  }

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
  // v3 Opt F: V for probs x V, handed over transposed (the tensor is written
  // only if that BMM cannot use it, aaml_fusion_vt_release)
  if (g_st.vt && g_st.vt_t == g.out) g_st.vt = false;
  const int8_t* vt = nullptr;
  int vt_ld = 0;
  if (g.vt && npu_fc_int8_vt(in, (const int8_t*)ew->data.raw,
                             eb ? (const int32_t*)eb->data.raw : nullptr, (int)N, K, M, q,
                             &vt, &vt_ld)) {
    g_st.vt = true;
    g_st.vt_t = g.out;
    g_st.vt_p = vt;
    g_st.vt_ld = vt_ld;
    g_st.vt_rows = (int)N;
    g_st.vt_heads = g.fc_heads;
    g_st.vt_head = g.fc_head;
    g.done = true;
    aaml_fusion_stats.fused_calls++;
    return true;
  }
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
  g_st.row0 = false;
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

// The BMM wrote the whole RESHAPE output: TRANSPOSE and RESHAPE skip.
void aaml_fusion_bmm_done(const TfLiteNode* node, bool row0_only) {
  Group* g = bmm_group(node);
  if (g == nullptr) return;
  g->done = true;
  if (row0_only) {
    g_st.row0 = true;
    g_st.row0_t = g->out;
  }
  aaml_fusion_stats.fused_calls++;
}

// ATTN -> BATCH_MATMUL hand-off. Non-null: this BMM's first input is held
// in the returned buffer, rows *row_stride bytes apart (the tensor was not
// written). The BMM must call aaml_fusion_staged_release either way.
const int8_t* aaml_fusion_staged_input(TfLiteContext*, const TfLiteNode* node, int* row_stride,
                                       int* rows, bool* npu_written) {
  if (!g_st.staged || node == nullptr || node->inputs == nullptr || node->inputs->size < 1 ||
      node->inputs->data[0] != g_st.staged_t)
    return nullptr;
  *row_stride = g_st.staged_k4;
  *rows = g_st.staged_rows;
  if (npu_written) *npu_written = g_st.staged_npu;
  return g_staged;
}

// used = false: the BMM goes another way, so write the tensor from the
// staged rows first.
void aaml_fusion_staged_release(TfLiteContext* context, const TfLiteNode* node, bool used) {
  if (!g_st.staged || node == nullptr || node->inputs == nullptr || node->inputs->size < 1 ||
      node->inputs->data[0] != g_st.staged_t)
    return;
  g_st.staged = false;
  if (used) return;
  g_st.staged_no_lines = false;      // read below
  TfLiteEvalTensor* e = T(context, g_st.staged_t);
  int8_t* dst = (int8_t*)e->data.raw;
  for (int r = 0; r < g_st.staged_total; ++r)   // staged_row0: every row equals row 0
    memcpy(dst + (size_t)r * g_st.staged_c,
           g_staged + (g_st.staged_row0 ? 0 : (size_t)r * g_st.staged_k4),
           (size_t)g_st.staged_c);
}

// v3 Opt F hand-off. Non-null: this BMM's second input is held transposed
// at the returned address ([heads * H][N], rows *ld bytes apart; the tensor
// [1, heads, N, H] was not written). The BMM must call aaml_fusion_vt_release.
const int8_t* aaml_fusion_vt_input(TfLiteContext*, const TfLiteNode* node, int* ld) {
  if (!g_st.vt || node == nullptr || node->inputs == nullptr || node->inputs->size < 2 ||
      node->inputs->data[1] != g_st.vt_t)
    return nullptr;
  *ld = g_st.vt_ld;
  return g_st.vt_p;
}

// used = false: write the tensor y[h][n][d] = vt[(h * H + d) * ld + n] first
// (the NPU wrote vt and dropped its cache lines, so plain reads are fresh).
void aaml_fusion_vt_release(TfLiteContext* context, const TfLiteNode* node, bool used) {
  if (!g_st.vt || node == nullptr || node->inputs == nullptr || node->inputs->size < 2 ||
      node->inputs->data[1] != g_st.vt_t)
    return;
  g_st.vt = false;
  if (used) return;
  TfLiteEvalTensor* e = T(context, g_st.vt_t);
  npu_fc_vt_unpack((int8_t*)e->data.raw, g_st.vt_heads, g_st.vt_rows, g_st.vt_head);
}

#endif  // TFLM_MODEL_ENABLED

