// =============================================================================
// fast_ops.cc  —  AAML 2026 Final Project: fast int8 CPU kernels for BERT
// =============================================================================
// See fast_ops.h. Why each one is bit-exact with the TFLM reference:
//
// ADD / SUB / SQUARED_DIFFERENCE: the reference computes, per element,
//     s1 = MBQM_small((x + off1) << ls, m1, sh1)      depends on x only
//     s2 = MBQM_small((y + off2) << ls, m2, sh2)      depends on y only
//     raw = s1 + s2  |  s1 - s2  |  (s1 - s2)^2
//     out = clamp(MBQM_small(raw, mo, sho) + out_off)
//   s1 and s2 are taken from 256-entry tables built with TFLM's own function;
//   the last MBQM uses fast_math.h. With a scalar input the whole op is a
//   256-entry int8 table, built with TFLM's functions only. With equal-size
//   inputs where one side takes few values, a 2-D int8 table whose rows are
//   filled on first use; every entry is the per-element path's own result.
// MUL: out = clamp(out_off + MBQM((x + off1) * (y + off2), mo, sho)); the
//   MBQM is fast_math.h's, the loops walk the 4-D broadcast row by row instead
//   of computing two 4-D indices per element.
// SOFTMAX (int8 -> int8): every term depends only on d = max_in_row - x, which
//   is 0..255. exp_on_negative_values and its Rescale<12> come from a table
//   built with the same gemmlowp calls; the per-row reciprocal is TFLM's
//   GetReciprocal; (scale * exp) is SaturatingRoundingDoublingHighMul of two
//   non-negative numbers, done by fast_math.h.
// MEAN (last axis only): the int32 row sums are exact in any order; the
//   per-output float code is a verbatim copy of QuantizedMeanOrSum's.
// =============================================================================
#include "fast_ops.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "fast_math.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/types.h"

using tflite::ArithmeticParams;
using tflite::NdArrayDesc;
using tflite::RuntimeShape;

namespace {

#ifdef AAML_NO_FAST_OPS
const bool kFastOpsEnabled = false;
#else
const bool kFastOpsEnabled = true;
#endif

// ---------------------------------------------------------------------------
// Output stage: clamp(MBQM(raw) + offset)
// ---------------------------------------------------------------------------
struct OutStage {
  FastMbqm q;
  int32_t ofs, lo, hi;
  uint32_t range;
};

// smaller_than_one: the op uses MultiplyByQuantizedMultiplierSmallerThanOneExp,
// which is only the same function for shift <= 0.
bool out_init(OutStage* o, int32_t mult, int shift, int32_t ofs, int32_t lo, int32_t hi,
              bool smaller_than_one) {
  if (smaller_than_one && shift > 0) return false;
  if (lo > hi || !fast_mbqm_init(&o->q, mult, shift)) return false;
  o->ofs = ofs;
  o->lo = lo;
  o->hi = hi;
  o->range = (uint32_t)(hi - lo);
  return true;
}

template <bool kLeft>
inline int8_t out8(int32_t raw, const OutStage& o) {
  return (int8_t)fast_clamp(wrap_add(fast_mbqm<kLeft>(raw, o.q), o.ofs), o.lo, o.hi, o.range);
}

// ---------------------------------------------------------------------------
// Broadcast walk: body(a, sa, b, sb, out, n) for every run of n outputs along
// the last dimension; sa / sb are the input strides along it (0 or 1). Same
// element order and index math as the reference 4-D loops.
// ---------------------------------------------------------------------------
template <class Body>
bool walk(const RuntimeShape& s1, const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
          const RuntimeShape& so, int8_t* out, Body& body) {
  if (s1.DimensionsCount() > 4 || s2.DimensionsCount() > 4 || so.DimensionsCount() > 4)
    return false;
  if (s1 == s2) {
    const int n = so.FlatSize();
    if (s1.FlatSize() != n) return false;
    body(d1, 1, d2, 1, out, n);
    return true;
  }
  NdArrayDesc<4> a, b;
  tflite::NdArrayDescsForElementwiseBroadcast(s1, s2, &a, &b);
  const RuntimeShape eo = RuntimeShape::ExtendedShape(4, so);
  const int D0 = eo.Dims(0), D1 = eo.Dims(1), D2 = eo.Dims(2), D3 = eo.Dims(3);
  for (int i0 = 0; i0 < D0; ++i0)
    for (int i1 = 0; i1 < D1; ++i1)
      for (int i2 = 0; i2 < D2; ++i2) {
        const int ia = i0 * a.strides[0] + i1 * a.strides[1] + i2 * a.strides[2];
        const int ib = i0 * b.strides[0] + i1 * b.strides[1] + i2 * b.strides[2];
        body(d1 + ia, a.strides[3], d2 + ib, b.strides[3], out, D3);
        out += D3;
      }
  return true;
}

// One input is a single element and the other has the output's shape:
// out[i] = lut[other[i]]. Returns false when that is not the case.
bool scalar_lut_apply(const RuntimeShape& s1, const int8_t* d1, const RuntimeShape& s2,
                      const int8_t* d2, const RuntimeShape& so, int8_t* out,
                      const int8_t* lut /* indexed by x + 128 */) {
  const int n = so.FlatSize();
  const int8_t* x = s2.FlatSize() == 1 ? d1 : d2;
  for (int i = 0; i < n; ++i) out[i] = lut[x[i] + 128];
  (void)s1;
  return true;
}

// 0: input2 is the scalar, 1: input1 is, -1: neither (or shapes don't allow it).
int scalar_side(const RuntimeShape& s1, const RuntimeShape& s2, const RuntimeShape& so) {
  if (s1.DimensionsCount() > 4 || s2.DimensionsCount() > 4 || so.DimensionsCount() > 4)
    return -1;
  const int n = so.FlatSize();
  if (s2.FlatSize() == 1 && s1.FlatSize() == n) return 0;
  if (s1.FlatSize() == 1 && s2.FlatSize() == n) return 1;
  return -1;
}

// ---------------------------------------------------------------------------
// ADD / SUB / SQUARED_DIFFERENCE
// ---------------------------------------------------------------------------
enum AddKind { kAdd, kSub, kSqDiff };

// s1 / s2 of the reference, for every int8 value (index x + 128).
void build_scaled_table(int32_t* t, int32_t offset, int left_shift, int32_t mult, int shift) {
  for (int x = -128; x <= 127; ++x) {
    const int32_t val = offset + x;
    const int32_t shifted = val * (1 << left_shift);
    t[x + 128] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(shifted, mult, shift);
  }
}

template <int kKind>
inline int32_t combine(int32_t s1, int32_t s2) {
  if (kKind == kAdd) return s1 + s2;
  if (kKind == kSub) return s1 - s2;
  const int32_t d = s1 - s2;
  return d * d;
}

template <int kKind>
struct AddLikeBody {
  const int32_t* t1;  // indexed by x + 128
  const int32_t* t2;
  OutStage o;

  template <int SA, int SB>
  void run(const int8_t* a, const int8_t* b, int8_t* out, int n) const {
    const int32_t* t1c = t1 + 128;
    const int32_t* t2c = t2 + 128;
    if (SB == 0) {
      const int32_t s2 = t2c[b[0]];
      for (int i = 0; i < n; ++i) out[i] = out8<false>(combine<kKind>(t1c[a[SA * i]], s2), o);
    } else if (SA == 0) {
      const int32_t s1 = t1c[a[0]];
      for (int i = 0; i < n; ++i) out[i] = out8<false>(combine<kKind>(s1, t2c[b[SB * i]]), o);
    } else {
      for (int i = 0; i < n; ++i)
        out[i] = out8<false>(combine<kKind>(t1c[a[i]], t2c[b[i]]), o);
    }
  }
  void operator()(const int8_t* a, int sa, const int8_t* b, int sb, int8_t* out, int n) const {
    if (sa == 1 && sb == 1) run<1, 1>(a, b, out, n);
    else if (sa == 1)       run<1, 0>(a, b, out, n);
    else if (sb == 1)       run<0, 1>(a, b, out, n);
    else                    run<0, 0>(a, b, out, n);
  }
};

// Same-size inputs where one side takes few values (BERT's residual ADDs:
// the FC side spans 3..43 values, the LayerNorm side almost all 256). The op
// becomes a 256 x 256 int8 table, rows = values of the narrow side, filled on
// first use with the per-element path's own result (t1, t2, combine, out8),
// so the result is identical. One pass over the data: scanning the value
// ranges first would read both 64 KB inputs twice, and on this board a
// cache-line miss costs about as much as the arithmetic it saves.
const int kPairSample = 512;    // elements looked at to pick the row side
const int kPairMaxRows = 64;    // more distinct values than this: no table
struct PairLutState {
  int8_t lut[256 * 256];        // [row value + 128][column value + 128]
  uint8_t rowok[256];
  unsigned uses;
} g_pair;

int distinct_values(const int8_t* x, int n) {
  uint8_t seen[256];
  memset(seen, 0, sizeof seen);
  int k = 0;
  for (int i = 0; i < n; ++i) {
    const int v = x[i] + 128;
    k += !seen[v];
    seen[v] = 1;
  }
  return k;
}

// Returns how many leading elements were written (n when all were); the
// caller finishes the rest the per-element way.
template <int kKind>
int pair_lut_apply(const int32_t* t1, const int32_t* t2, const OutStage& o, const int8_t* a,
                   const int8_t* b, int8_t* out, int n) {
  if (n < 4 * kPairSample) return 0;
  const int da = distinct_values(a, kPairSample), db = distinct_values(b, kPairSample);
  if (da > kPairMaxRows && db > kPairMaxRows) return 0;
  const bool rows_a = da <= db;
  const int8_t* r = rows_a ? a : b;   // row side
  const int8_t* c = rows_a ? b : a;   // column side
  const int32_t* tr = (rows_a ? t1 : t2) + 128;
  const int32_t* tc = (rows_a ? t2 : t1) + 128;
  // Row budget: at most n / 4 table entries computed.
  const int max_rows = n / (4 * 256) < kPairMaxRows ? n / (4 * 256) : kPairMaxRows;
  int8_t* lut = g_pair.lut + 128 * 256 + 128;   // lut[rv * 256 + cv], rv, cv in -128..127
  uint8_t* rowok = g_pair.rowok + 128;
  memset(g_pair.rowok, 0, sizeof g_pair.rowok);
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    const int rv = r[i];
    if (!rowok[rv]) {
      if (rows == max_rows) return i;
      ++rows;
      rowok[rv] = 1;
      const int32_t sr = tr[rv];
      int8_t* row = lut + rv * 256;
      if (rows_a)
        for (int cv = -128; cv <= 127; ++cv) row[cv] = out8<false>(combine<kKind>(sr, tc[cv]), o);
      else
        for (int cv = -128; cv <= 127; ++cv) row[cv] = out8<false>(combine<kKind>(tc[cv], sr), o);
    }
    out[i] = lut[rv * 256 + c[i]];
  }
  ++g_pair.uses;
  return n;
}

template <int kKind>
bool add_like(const ArithmeticParams& p, const RuntimeShape& s1, const int8_t* d1,
              const RuntimeShape& s2, const int8_t* d2, const RuntimeShape& so, int8_t* out) {
  if (!kFastOpsEnabled) return false;
  AddLikeBody<kKind> body;
  if (!out_init(&body.o, p.output_multiplier, p.output_shift, p.output_offset,
                p.quantized_activation_min, p.quantized_activation_max, true))
    return false;
  int32_t t1[256], t2[256];
  build_scaled_table(t1, p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift);
  build_scaled_table(t2, p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift);
  body.t1 = t1;
  body.t2 = t2;

  const int side = scalar_side(s1, s2, so);
  if (side >= 0) {
    // Whole op = one int8 table over the non-scalar input, built with TFLM's
    // own MBQM so it is exact by construction.
    int8_t lut[256];
    const int8_t sc = side == 0 ? d2[0] : d1[0];
    for (int x = -128; x <= 127; ++x) {
      const int32_t raw = side == 0 ? combine<kKind>(t1[x + 128], t2[sc + 128])
                                    : combine<kKind>(t1[sc + 128], t2[x + 128]);
      int32_t v = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                      raw, p.output_multiplier, p.output_shift) + p.output_offset;
      v = v < p.quantized_activation_min ? p.quantized_activation_min : v;
      v = v > p.quantized_activation_max ? p.quantized_activation_max : v;
      lut[x + 128] = (int8_t)v;
    }
    return scalar_lut_apply(s1, d1, s2, d2, so, out, lut);
  }
  // Equal flat sizes of broadcast-compatible shapes: no dimension broadcasts,
  // so the op is element-wise in flat order (walk's s1 == s2 case).
  const int n = so.FlatSize();
  if (s1.DimensionsCount() <= 4 && s2.DimensionsCount() <= 4 && so.DimensionsCount() <= 4 &&
      s1.FlatSize() == n && s2.FlatSize() == n) {
    const int done = pair_lut_apply<kKind>(t1, t2, body.o, d1, d2, out, n);
    if (done > 0) {
      body(d1 + done, 1, d2 + done, 1, out + done, n - done);
      return true;
    }
  }
  return walk(s1, d1, s2, d2, so, out, body);
}

// ---------------------------------------------------------------------------
// MUL
// ---------------------------------------------------------------------------
template <bool kLeft>
struct MulBody {
  int32_t off1, off2;
  OutStage o;

  template <int SA, int SB>
  void run(const int8_t* a, const int8_t* b, int8_t* out, int n) const {
    if (SB == 0) {
      const int32_t v2 = off2 + b[0];
      for (int i = 0; i < n; ++i) out[i] = out8<kLeft>((off1 + a[SA * i]) * v2, o);
    } else if (SA == 0) {
      const int32_t v1 = off1 + a[0];
      for (int i = 0; i < n; ++i) out[i] = out8<kLeft>(v1 * (off2 + b[SB * i]), o);
    } else {
      for (int i = 0; i < n; ++i) out[i] = out8<kLeft>((off1 + a[i]) * (off2 + b[i]), o);
    }
  }
  void operator()(const int8_t* a, int sa, const int8_t* b, int sb, int8_t* out, int n) const {
    if (sa == 1 && sb == 1) run<1, 1>(a, b, out, n);
    else if (sa == 1)       run<1, 0>(a, b, out, n);
    else if (sb == 1)       run<0, 1>(a, b, out, n);
    else                    run<0, 0>(a, b, out, n);
  }
};

}  // namespace

unsigned fast_pair_lut_uses() { return g_pair.uses; }

bool fast_add_int8(const ArithmeticParams& params, const RuntimeShape& input1_shape,
                   const int8_t* input1_data, const RuntimeShape& input2_shape,
                   const int8_t* input2_data, const RuntimeShape& output_shape,
                   int8_t* output_data) {
  return add_like<kAdd>(params, input1_shape, input1_data, input2_shape, input2_data,
                        output_shape, output_data);
}

bool fast_sub_int8(const ArithmeticParams& params, const RuntimeShape& input1_shape,
                   const int8_t* input1_data, const RuntimeShape& input2_shape,
                   const int8_t* input2_data, const RuntimeShape& output_shape,
                   int8_t* output_data) {
  return add_like<kSub>(params, input1_shape, input1_data, input2_shape, input2_data,
                        output_shape, output_data);
}

bool fast_squared_difference_int8(const ArithmeticParams& params,
                                  const RuntimeShape& input1_shape, const int8_t* input1_data,
                                  const RuntimeShape& input2_shape, const int8_t* input2_data,
                                  const RuntimeShape& output_shape, int8_t* output_data) {
  return add_like<kSqDiff>(params, input1_shape, input1_data, input2_shape, input2_data,
                           output_shape, output_data);
}

bool fast_mul_int8(const ArithmeticParams& p, const RuntimeShape& s1, const int8_t* d1,
                   const RuntimeShape& s2, const int8_t* d2, const RuntimeShape& so,
                   int8_t* out) {
  if (!kFastOpsEnabled) return false;
  const int side = scalar_side(s1, s2, so);
  if (side >= 0) {
    // One int8 table, built with TFLM's own MultiplyByQuantizedMultiplier.
    int8_t lut[256];
    const int32_t vs = side == 0 ? p.input2_offset + d2[0] : p.input1_offset + d1[0];
    for (int x = -128; x <= 127; ++x) {
      const int32_t vx = (side == 0 ? p.input1_offset : p.input2_offset) + x;
      const int32_t prod = side == 0 ? vx * vs : vs * vx;
      int32_t v = p.output_offset +
                  tflite::MultiplyByQuantizedMultiplier(prod, p.output_multiplier, p.output_shift);
      v = v < p.quantized_activation_min ? p.quantized_activation_min : v;
      v = v > p.quantized_activation_max ? p.quantized_activation_max : v;
      lut[x + 128] = (int8_t)v;
    }
    return scalar_lut_apply(s1, d1, s2, d2, so, out, lut);
  }
  OutStage o;
  if (!out_init(&o, p.output_multiplier, p.output_shift, p.output_offset,
                p.quantized_activation_min, p.quantized_activation_max, false))
    return false;
  if (o.q.left) {
    MulBody<true> body = {p.input1_offset, p.input2_offset, o};
    return walk(s1, d1, s2, d2, so, out, body);
  }
  MulBody<false> body = {p.input1_offset, p.input2_offset, o};
  return walk(s1, d1, s2, d2, so, out, body);
}

// ---------------------------------------------------------------------------
// SOFTMAX int8 -> int8
// ---------------------------------------------------------------------------
namespace {

const int kScaledDiffIntegerBits = 5;
const int kAccumulationIntegerBits = 12;
typedef gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits> FixedPointScaledDiff;
typedef gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits> FixedPointAccum;
typedef gemmlowp::FixedPoint<int32_t, 0> FixedPoint0;

// Indexed by d = max_in_row - x (0..255). exp0 < 0 marks d below diff_min.
struct SoftmaxTable {
  bool built;
  int32_t mult;
  int left_shift, diff_min;
  int32_t exp0[256];  // exp_on_negative_values(...).raw()
  int32_t acc[256];   // Rescale<12>(exp).raw(), 0 when skipped
  int ncut;           // exp0[d] >= 0 exactly for d < ncut
};
SoftmaxTable g_sm;

const SoftmaxTable& softmax_table(int32_t mult, int left_shift, int diff_min) {
  if (g_sm.built && g_sm.mult == mult && g_sm.left_shift == left_shift &&
      g_sm.diff_min == diff_min)
    return g_sm;
  for (int d = 0; d < 256; ++d) {
    const int32_t input_diff = -d;
    if (input_diff >= diff_min) {
      const int32_t input_diff_rescaled =
          tflite::MultiplyByQuantizedMultiplierGreaterThanOne(input_diff, mult, left_shift);
      const FixedPointScaledDiff scaled_diff_f8 =
          FixedPointScaledDiff::FromRaw(input_diff_rescaled);
      const FixedPoint0 e = gemmlowp::exp_on_negative_values(scaled_diff_f8);
      g_sm.exp0[d] = e.raw();
      g_sm.acc[d] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
    } else {
      g_sm.exp0[d] = -1;
      g_sm.acc[d] = 0;
    }
  }
  g_sm.ncut = 0;
  while (g_sm.ncut < 256 && g_sm.exp0[g_sm.ncut] >= 0) ++g_sm.ncut;
  g_sm.mult = mult;
  g_sm.left_shift = left_shift;
  g_sm.diff_min = diff_min;
  g_sm.built = true;
  return g_sm;
}

}  // namespace

bool fast_softmax_int8(const tflite::SoftmaxParams& params, const RuntimeShape& input_shape,
                       const int8_t* input_data, const RuntimeShape& output_shape,
                       int8_t* output_data) {
  if (!kFastOpsEnabled) return false;
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  if (trailing_dim < 0) return false;
  const int outer_size =
      tflite::MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth = tflite::MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);
  return fast_softmax_rows(params, input_data, output_data, outer_size, depth);
}

// One softmax row's reciprocal of the exp sum, and the output for one diff
// d = max - in (reference_ops::Softmax's per-element steps).
struct SoftmaxRow {   // (file scope: used by the two row functions below)
  int32_t shifted_scale, mask, half;
  int e;
  bool fast_e;
};
static inline SoftmaxRow softmax_row(int32_t sum) {
  SoftmaxRow r;
  int num_bits_over_unit;
  r.shifted_scale = tflite::GetReciprocal(sum, kAccumulationIntegerBits, &num_bits_over_unit);
  r.e = num_bits_over_unit + 31 - 8;
  r.fast_e = r.e >= 0 && r.e <= 31;
  r.mask = r.fast_e ? (int32_t)((1ll << r.e) - 1) : 0;
  r.half = r.mask >> 1;
  return r;
}
static inline int8_t softmax_out(const SoftmaxTable& t, const SoftmaxRow& r, int d) {
  const int32_t ex = t.exp0[d];
  if (ex < 0) return -128;
  const int32_t unsat =
      r.fast_e ? fast_rdbpot(fast_srdhm(r.shifted_scale, ex), r.e, r.mask, r.half)
               : gemmlowp::RoundingDivideByPOT(
                     (FixedPoint0::FromRaw(r.shifted_scale) * FixedPoint0::FromRaw(ex)).raw(),
                     r.e);
  int32_t v = unsat - 128;
  v = v > 127 ? 127 : v;
  v = v < -128 ? -128 : v;
  return (int8_t)v;
}

bool fast_softmax_rows(const tflite::SoftmaxParams& params, const int8_t* input_data,
                       int8_t* output_data, int outer_size, int depth) {
  if (!kFastOpsEnabled) return false;
  // exp_on_negative_values(0) is 1.0 > 0, so exp0 >= 0 marks the used entries.
  const SoftmaxTable& t =
      softmax_table(params.input_multiplier, params.input_left_shift, params.diff_min);

  for (int i = 0; i < outer_size; ++i) {
    const int8_t* in = input_data + (size_t)i * depth;
    int8_t* out = output_data + (size_t)i * depth;
    int32_t max_in_row = -128, min_in_row = 127;
    for (int c = 0; c < depth; ++c) {
      max_in_row = in[c] > max_in_row ? in[c] : max_in_row;
      min_in_row = in[c] < min_in_row ? in[c] : min_in_row;
    }

    int32_t sum = 0;  // FixedPointAccum raw: gemmlowp's + is a plain add
    for (int c = 0; c < depth; ++c) sum += t.acc[max_in_row - in[c]];
    const SoftmaxRow rr = softmax_row(sum);
    // Output for diff d = max - in: one value per d, so with fewer distinct d
    // than columns compute each d once.
    const int range = max_in_row - min_in_row;
    const int nd = range < t.ncut ? range + 1 : t.ncut;   // d values needing a multiply
    if (nd < depth) {
      int8_t olut[256];
      for (int d = 0; d < nd; ++d) olut[d] = softmax_out(t, rr, d);
      for (int d = nd; d <= range; ++d) olut[d] = -128;
      for (int c = 0; c < depth; ++c) out[c] = olut[max_in_row - in[c]];
    } else {
      for (int c = 0; c < depth; ++c) out[c] = softmax_out(t, rr, max_in_row - in[c]);
    }
  }
  return true;
}

bool fast_softmax_rows_mapped(const tflite::SoftmaxParams& params, const int8_t* lut,
                              const int8_t* input_data, int in_stride, int8_t* output_data,
                              int out_stride, int outer_size, int depth, uint8_t* flat_rows,
                              int8_t* flat_value) {
  if (!kFastOpsEnabled || depth < 1 || depth > kSoftmaxMappedMaxDepth) return false;
  const SoftmaxTable& t =
      softmax_table(params.input_multiplier, params.input_left_shift, params.diff_min);
  uint8_t v[kSoftmaxMappedMaxDepth];   // 127 - lut[x]: the row max is the smallest
  uint8_t uu[256];                     // 127 - lut[x], by x + 128
  for (int i = 0; i < 256; ++i) uu[i] = (uint8_t)(127 - lut[i]);
  // Only d < ncut has an exp sum term and an output above -128 (exp0 < 0 for
  // every d >= ncut). With few such d, each row's outputs come from a table
  // olut[0..ncut) set up per row, and olut[d >= ncut] stays -128.
  const bool few = t.ncut <= kSoftmaxFewD;
  int8_t olut[256];
  uint16_t stamp[256];                 // !few: olut[d] valid when stamp[d] == row id
  for (int d = 0; d < 256; ++d) {
    olut[d] = -128;
    stamp[d] = 0;
  }
  uint16_t id = 0;
  // Plateaus of the table: every x in [plo[x], phi[x]] maps to lut[x]. A row
  // whose values all lie in in[0]'s plateau maps to one value everywhere:
  // every d is 0, the sum depth * acc[0], and every output the same whatever
  // that value is (TFLM's steps on such a row give exactly this).
  int8_t plo[256], phi[256];
  for (int i = 0; i < 256; ++i)
    plo[i] = (int8_t)(i > 0 && lut[i - 1] == lut[i] ? plo[i - 1] : i - 128);
  for (int i = 255; i >= 0; --i)
    phi[i] = (int8_t)(i < 255 && lut[i + 1] == lut[i] ? phi[i + 1] : i - 128);
  int8_t flat_out = 0;
  bool flat_ready = false;
  int32_t flat_sum = 0;
  // The loops below have no data-dependent branches and do several columns
  // per iteration: this core pays for every taken branch.
  for (int i = 0; i < outer_size; ++i) {
    const int8_t* in = input_data + (size_t)i * in_stride;
    int8_t* out = output_data + (size_t)i * out_stride;
    {
      const int lo = plo[in[0] + 128];
      const uint32_t w = (uint32_t)(phi[in[0] + 128] - lo);
      uint32_t bad = 0;   // x - lo > w (unsigned): x outside [lo, hi]
      int c = 0;
      for (; c + 8 <= depth && !bad; c += 8) {
        bad |= (uint32_t)(in[c] - lo) > w;
        bad |= (uint32_t)(in[c + 1] - lo) > w;
        bad |= (uint32_t)(in[c + 2] - lo) > w;
        bad |= (uint32_t)(in[c + 3] - lo) > w;
        bad |= (uint32_t)(in[c + 4] - lo) > w;
        bad |= (uint32_t)(in[c + 5] - lo) > w;
        bad |= (uint32_t)(in[c + 6] - lo) > w;
        bad |= (uint32_t)(in[c + 7] - lo) > w;
      }
      for (; c < depth && !bad; ++c) bad |= (uint32_t)(in[c] - lo) > w;
      if (!bad) {
        if (!flat_ready) {
          flat_sum = 0;
          for (int k = 0; k < depth; ++k) flat_sum += t.acc[0];   // the same adds as below
          flat_out = softmax_out(t, softmax_row(flat_sum), 0);
          flat_ready = true;
        }
        if (flat_rows) {
          flat_rows[i] = 1;
          *flat_value = flat_out;
        } else {
          memset(out, flat_out, (size_t)depth);
        }
        continue;
      }
    }
    if (flat_rows) flat_rows[i] = 0;
    // pass 1: map, keep the max (as the smallest 127 - value)
    uint32_t lo = 255;
    {
      int c = 0;
      for (; c + 4 <= depth; c += 4) {
        const uint32_t u0 = uu[in[c] + 128], u1 = uu[in[c + 1] + 128];
        const uint32_t u2 = uu[in[c + 2] + 128], u3 = uu[in[c + 3] + 128];
        v[c] = (uint8_t)u0;
        v[c + 1] = (uint8_t)u1;
        v[c + 2] = (uint8_t)u2;
        v[c + 3] = (uint8_t)u3;
        const uint32_t m01 = u0 < u1 ? u0 : u1, m23 = u2 < u3 ? u2 : u3;
        const uint32_t m = m01 < m23 ? m01 : m23;
        lo = m < lo ? m : lo;
      }
      for (; c < depth; ++c) {
        const uint32_t u = uu[in[c] + 128];
        v[c] = (uint8_t)u;
        lo = u < lo ? u : lo;
      }
    }
    // pass 2: d = max - value = v[c] - lo (the same adds in the same order)
    int32_t sum = 0;
    {
      int c = 0;
      for (; c + 4 <= depth; c += 4) {
        sum += t.acc[v[c] - lo];
        sum += t.acc[v[c + 1] - lo];
        sum += t.acc[v[c + 2] - lo];
        sum += t.acc[v[c + 3] - lo];
      }
      for (; c < depth; ++c) sum += t.acc[v[c] - lo];
    }
    const SoftmaxRow rr = softmax_row(sum);
    if (few) {
      // pass 3: every d < ncut first (at most kSoftmaxFewD), then a lookup
      for (int d = 0; d < t.ncut; ++d) olut[d] = softmax_out(t, rr, d);
      int c = 0;
      for (; c + 4 <= depth; c += 4) {
        out[c] = olut[v[c] - lo];
        out[c + 1] = olut[v[c + 1] - lo];
        out[c + 2] = olut[v[c + 2] - lo];
        out[c + 3] = olut[v[c + 3] - lo];
      }
      for (; c < depth; ++c) out[c] = olut[v[c] - lo];
      continue;
    }
    // pass 3: each distinct d computed once, on first use
    if (++id == 0) {
      for (int d = 0; d < 256; ++d) stamp[d] = 0;
      id = 1;
    }
    for (int c = 0; c < depth; ++c) {
      const int d = v[c] - lo;
      if (stamp[d] != id) {
        stamp[d] = id;
        olut[d] = softmax_out(t, rr, d);
      }
      out[c] = olut[d];
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// MEAN over the last axis, int8
// ---------------------------------------------------------------------------
bool fast_mean_int8(const int8_t* input_data, int32_t input_zero_point, float input_scale,
                    const int* input_dims, int input_num_dims, int8_t* output_data,
                    int32_t output_zero_point, float output_scale, const int* output_dims,
                    int output_num_dims, const int* axis, int num_axis) {
  if (!kFastOpsEnabled) return false;
  if (num_axis != 1 || input_num_dims < 1) return false;
  const int a = axis[0] < 0 ? axis[0] + input_num_dims : axis[0];
  if (a != input_num_dims - 1) return false;
  const int depth = input_dims[input_num_dims - 1];
  if (depth <= 0) return false;
  size_t rows = 1;
  for (int i = 0; i < input_num_dims - 1; ++i) {
    if (input_dims[i] <= 0) return false;
    rows *= (size_t)input_dims[i];
  }
  size_t num_outputs = 1;
  for (int i = 0; i < output_num_dims; ++i) num_outputs *= (size_t)output_dims[i];
  if (num_outputs != rows) return false;

  MeanQuant mq;
  mean_quant_init(mq, (size_t)depth, input_zero_point, input_scale, output_zero_point,
                  output_scale);
  for (size_t idx = 0; idx < num_outputs; ++idx) {
    const int8_t* in = input_data + idx * (size_t)depth;
    int32_t sum = 0;
    for (int k = 0; k < depth; ++k) sum += in[k];
    output_data[idx] = mean_quant(mq, sum);
  }
  return true;
}

int8_t fast_mean_quantize(int32_t sum, size_t num_elements_in_axis, int32_t input_zero_point,
                          float input_scale, int32_t output_zero_point, float output_scale) {
  // Verbatim from reference_ops::QuantizedMeanOrSum (compute_sum == false).
  const float scale = input_scale / output_scale;
  const float bias = -input_zero_point * scale;
  float float_mean = static_cast<float>(sum) / static_cast<float>(num_elements_in_axis);
  float result = tflite::TfLiteMin(
      tflite::TfLiteRound(float_mean * scale + bias) + output_zero_point,
      static_cast<float>(std::numeric_limits<int8_t>::max()));
  result = tflite::TfLiteMax(result, static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

static unsigned g_mean_quant_slow;
unsigned mean_quant_slow_count() { return g_mean_quant_slow; }

// f = *m * 2^*e with |*m| < 2^24, for zero and normal floats (false for
// subnormals, inf, NaN).
static bool float_parts(float f, int32_t* m, int* e) {
  uint32_t u;
  memcpy(&u, &f, 4);
  const int ex = (int)((u >> 23) & 0xff);
  if (ex == 0xff) return false;
  if (ex == 0) {
    if (u & 0x7fffffu) return false;
    *m = 0;
    *e = 0;
    return true;
  }
  const int32_t mag = (int32_t)((u & 0x7fffffu) | 0x800000u);
  *m = (u >> 31) ? -mag : mag;
  *e = ex - 150;
  return true;
}

static inline int bitlen64(uint64_t a) { return a ? 64 - __builtin_clzll(a) : 0; }

// v = m * 2^e rounded to 24 significant bits (round to nearest, ties to
// even, as an IEEE single operation does). false if the result is not a
// normal float (or zero): then the float code decides.
static inline bool round24(int64_t& m, int& e) {
  if (m == 0) {
    e = 0;
    return true;
  }
  const bool neg = m < 0;
  uint64_t a = neg ? 0 - (uint64_t)m : (uint64_t)m;
  int len = bitlen64(a);
  if (len > 24) {
    const int s = len - 24;
    const uint64_t half = (uint64_t)1 << (s - 1), rem = a & ((half << 1) - 1);
    a >>= s;
    if (rem > half || (rem == half && (a & 1))) ++a;   // may carry to 2^24: still exact
    e += s;
    len = bitlen64(a);
  }
  const int top = len - 1 + e;                         // floor(log2 |v|)
  if (top < -126 || top > 127) return false;
  m = neg ? -(int64_t)a : (int64_t)a;
  return true;
}

// fast_mean_quantize with n = 2^lg, |sum| <= 2^24: float_mean = sum * 2^-lg
// exactly; q2 = fl(float_mean * scale); q3 = fl(q2 + bias); TfLiteRound
// (half away from zero); + out_zp and the clamp are exact in float. false:
// a step left the checked ranges.
static bool mean_quant_exact(const MeanQuant& m, int32_t sum, int8_t* out) {
  int64_t q2 = (int64_t)sum * m.sm;                    // |.| < 2^48
  int e2 = m.se - m.lg;
  if (!round24(q2, e2)) return false;
  int64_t q3;
  int e3;
  if (q2 == 0) {
    q3 = m.bm;
    e3 = m.be;
  } else if (m.bm == 0) {
    q3 = q2;
    e3 = e2;
  } else {
    const int lo = e2 < m.be ? e2 : m.be;
    const int d2 = e2 - lo, db = m.be - lo;
    if (d2 > 37 || db > 37) return false;              // keep the shifted sum < 2^63
    q3 = q2 * ((int64_t)1 << d2) + (int64_t)m.bm * ((int64_t)1 << db);
    e3 = lo;
    if (!round24(q3, e3)) return false;
  }
  const bool neg = q3 < 0;
  const uint64_t a = neg ? 0 - (uint64_t)q3 : (uint64_t)q3;
  int64_t r;
  if (e3 >= 0) {
    if (bitlen64(a) + e3 > 40) return false;
    r = (int64_t)(a << e3);
  } else {
    const int sh = -e3;
    r = sh > 40 ? 0 : (int64_t)((a + ((uint64_t)1 << (sh - 1))) >> sh);
  }
  if (neg) r = -r;
  r += m.out_zp;
  *out = (int8_t)(r < -128 ? -128 : r > 127 ? 127 : r);
  return true;
}

void mean_quant_init(MeanQuant& m, size_t num_elements_in_axis, int32_t input_zero_point,
                     float input_scale, int32_t output_zero_point, float output_scale) {
  m.in_zp = input_zero_point;
  m.out_zp = output_zero_point;
  m.in_scale = input_scale;
  m.out_scale = output_scale;
  m.n = num_elements_in_axis;
  m.fast = false;
  m.k = m.b = 0;
  m.exact = false;
  m.lg = m.se = m.be = 0;
  m.sm = m.bm = 0;
  // The same float scale and bias as fast_mean_quantize computes.
  const float scale = input_scale / output_scale;
  const float bias = -input_zero_point * scale;
  if (m.n != 0 && m.n <= (1u << 23) && (m.n & (m.n - 1)) == 0 &&
      float_parts(scale, &m.sm, &m.se) && float_parts(bias, &m.bm, &m.be)) {
    while (((size_t)1 << m.lg) < m.n) ++m.lg;
    m.exact = true;
  }
  if (m.n == 0 || m.n >= (1u << 24)) return;                   // n is exact as a float
  if (!(scale == scale) || !(bias == bias)) return;            // NaN
  const double kq = (double)scale / (double)m.n * 4294967296.0;
  const double bq = (double)bias * 4294967296.0;
  const double kLim = 4398046511104.0;                         // 2^42
  const double bLim = 4503599627370496.0;                      // 2^52
  if (!(kq < kLim && kq > -kLim) || !(bq < bLim && bq > -bLim)) return;   // also inf
  m.k = (int64_t)(kq + (kq >= 0 ? 0.5 : -0.5));
  m.b = (int64_t)(bq + (bq >= 0 ? 0.5 : -0.5));
  m.fast = true;
}

// Exact value r = sum * scale / n + bias, scaled by 2^32: v = sum * k + b,
// off by at most |sum| / 2 + 1 (k, b rounded to integers; |sum| <= 2^20, so
// <= 2^19 + 1). The float code (n exact, IEEE single, round to nearest) is off
// from r by at most (3 |sum * scale / n| + |bias|) * 2^-24 before TfLiteRound.
// Both stay below the margin, so when r + 1/2 is farther than the margin from
// an integer, round half away from zero gives floor(r + 1/2) in both, and the
// rest (+ out_zp, clamp, cast) is exact in float.
int8_t mean_quant(const MeanQuant& m, int32_t sum) {
  int8_t res;
  if (m.exact && sum <= (1 << 24) && sum >= -(1 << 24) && mean_quant_exact(m, sum, &res))
    return res;
  if (m.fast && sum <= (1 << 20) && sum >= -(1 << 20)) {
    const int64_t p = (int64_t)sum * m.k;
    const int64_t t = p + m.b + ((int64_t)1 << 31);            // (r + 1/2) * 2^32
    const int64_t fl = t >> 32;                                 // floor
    const uint32_t frac = (uint32_t)(uint64_t)t;                // t - fl * 2^32
    const uint64_t ap = p < 0 ? (uint64_t)-p : (uint64_t)p;
    const uint64_t ab = m.b < 0 ? (uint64_t)-m.b : (uint64_t)m.b;
    const uint64_t margin = ((ap + ab) >> 20) + ((uint64_t)1 << 20);
    const uint32_t dist = frac < 0x80000000u ? frac : (uint32_t)(0u - frac);
    if (dist > margin && fl > -(1 << 16) && fl < (1 << 16)) {
      int32_t res = (int32_t)fl + m.out_zp;
      return (int8_t)(res < -128 ? -128 : res > 127 ? 127 : res);
    }
  }
  ++g_mean_quant_slow;
  return fast_mean_quantize(sum, m.n, m.in_zp, m.in_scale, m.out_zp, m.out_scale);
}

static unsigned g_mean_cache_hits, g_mean_cache_misses;

void mean_cache_counts(unsigned* hits, unsigned* misses) {
  *hits = g_mean_cache_hits;
  *misses = g_mean_cache_misses;
}

void mean_cache_init(MeanCache& c, const MeanQuant& m) {
  // the estimate needs the Q32 constants, small enough for 32-bit k16
  c.on = m.fast && m.k < ((int64_t)1 << 46) && m.k > -((int64_t)1 << 46);
  c.k16 = c.on ? (int32_t)(m.k >> 16) : 0;
  c.b16 = c.on ? (m.b + ((int64_t)1 << 31)) >> 16 : 0;   // + 1/2: rounds
  c.zp = m.out_zp;
  for (int v = 0; v < 256; ++v) {
    c.lo[v] = INT32_MAX;
    c.hi[v] = INT32_MIN;
  }
}

int8_t mean_cached(const MeanQuant& m, MeanCache& c, int32_t sum) {
  if (c.on) {
    int64_t e = (((int64_t)sum * c.k16 + c.b16) >> 16) + c.zp;
    e = e < -128 ? -128 : e > 127 ? 127 : e;
    const int i = (int)e + 128;
    if (c.lo[i] <= sum && sum <= c.hi[i]) {
      ++g_mean_cache_hits;
      return (int8_t)e;
    }
    if (i > 0 && c.lo[i - 1] <= sum && sum <= c.hi[i - 1]) {
      ++g_mean_cache_hits;
      return (int8_t)(e - 1);
    }
    if (i < 255 && c.lo[i + 1] <= sum && sum <= c.hi[i + 1]) {
      ++g_mean_cache_hits;
      return (int8_t)(e + 1);
    }
  }
  ++g_mean_cache_misses;
  const int8_t r = mean_quant(m, sum);
  if (c.on) {
    const int i = r + 128;
    if (sum < c.lo[i]) c.lo[i] = sum;
    if (sum > c.hi[i]) c.hi[i] = sum;
  }
  return r;
}

// ---------------------------------------------------------------------------
// TRANSPOSE, int8, trailing dimensions in place
// ---------------------------------------------------------------------------
bool fast_transpose_int8(const tflite::TransposeParams& p, const RuntimeShape& is,
                         const int8_t* in, const RuntimeShape& os, int8_t* out) {
  if (!kFastOpsEnabled) return false;
  const int n = p.perm_count;
  if (n < 1 || n > tflite::kTransposeMaxDimensions || is.DimensionsCount() != n ||
      os.DimensionsCount() != n)
    return false;
  for (int j = 0; j < n; ++j)
    if (p.perm[j] < 0 || p.perm[j] >= n || os.Dims(j) != is.Dims(p.perm[j])) return false;
  const size_t total = (size_t)is.FlatSize();
  if (total == 0) return true;
  if ((size_t)os.FlatSize() != total) return false;
  if (in < out + total && out < in + total) return false;   // overlap: reference

  int k = n;           // dims [k, n) keep their place
  size_t block = 1;
  while (k > 0 && p.perm[k - 1] == k - 1) {
    --k;
    block *= (size_t)is.Dims(k);
  }
  if (k == 0) {
    memcpy(out, in, total);
    return true;
  }
  if (block < 8) return false;

  size_t istride[tflite::kTransposeMaxDimensions];
  size_t s = 1;
  for (int d = n - 1; d >= 0; --d) {
    istride[d] = s;
    s *= (size_t)is.Dims(d);
  }
  int od[tflite::kTransposeMaxDimensions], idx[tflite::kTransposeMaxDimensions];
  size_t st[tflite::kTransposeMaxDimensions];
  for (int j = 0; j < k; ++j) {
    od[j] = os.Dims(j);
    st[j] = istride[p.perm[j]];
    idx[j] = 0;
  }
  // Output blocks in order; ioff follows the matching input block.
  size_t ioff = 0;
  const size_t blocks = total / block;
  for (size_t b = 0; b < blocks; ++b) {
    memcpy(out, in + ioff, block);
    out += block;
    for (int j = k - 1; j >= 0; --j) {
      if (++idx[j] < od[j]) {
        ioff += st[j];
        break;
      }
      ioff -= st[j] * (size_t)(od[j] - 1);
      idx[j] = 0;
    }
  }
  return true;
}
