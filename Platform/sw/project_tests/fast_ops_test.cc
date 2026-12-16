// =============================================================================
// fast_ops_test.cc  —  project/fast_ops.cc against the UNMODIFIED TFLM kernels
// =============================================================================
// Golden = the reference functions the micro kernels call (from the pristine
// tflite-micro tree, not tflm_patches), with parameters computed the way the
// kernels' Prepare does. Shapes and quantization of every BERT-Medium op type
// that fast_ops replaces, plus random shapes / broadcasts / scales.
// Every output byte must match. Build/run: project_tests/run_host_test.sh
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fast_ops.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/transpose.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"

using namespace tflite;

static std::mt19937 rng(2026);
static int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
static float rndlog(float lo, float hi) {  // log-uniform scale
  return std::exp(std::uniform_real_distribution<float>(std::log(lo), std::log(hi))(rng));
}

static int tests = 0, fails = 0;
static bool g_verbose = false;
static void report(bool ok, const char* msg) {
  ++tests;
  fails += !ok;
  if (!ok || g_verbose) printf("  %s: %s\n", ok ? "pass" : "FAIL", msg);
}

struct Q {
  float scale;
  int zp;
};

static std::vector<int8_t> rand_tensor(const RuntimeShape& s) {
  std::vector<int8_t> v(std::max(s.FlatSize(), 1));
  // mostly full range, sometimes a narrow band (like real activations)
  const int mode = rnd(0, 2);
  const int c = rnd(-100, 100);
  for (auto& x : v)
    x = (int8_t)(mode == 0 ? rnd(-128, 127) : std::max(-128, std::min(127, c + rnd(-20, 20))));
  return v;
}

static RuntimeShape shape(std::vector<int> d) {
  static const int32_t kNone = 0;  // rank 0: never null (RuntimeShape memcpy's it)
  return RuntimeShape((int)d.size(), d.empty() ? &kNone : d.data());
}

static std::string shape_str(const RuntimeShape& s) {
  std::string r = "[";
  for (int i = 0; i < s.DimensionsCount(); ++i) r += (i ? "," : "") + std::to_string(s.Dims(i));
  return r + "]";
}

// Output shape of a broadcast (numpy rules, ranks right-aligned).
static RuntimeShape bcast_shape(const RuntimeShape& a, const RuntimeShape& b) {
  const int n = std::max(a.DimensionsCount(), b.DimensionsCount());
  std::vector<int> d(n);
  for (int i = 0; i < n; ++i) {
    const int ia = i - (n - a.DimensionsCount()), ib = i - (n - b.DimensionsCount());
    const int da = ia >= 0 ? a.Dims(ia) : 1, db = ib >= 0 ? b.Dims(ib) : 1;
    d[i] = std::max(da, db);
  }
  return shape(d);
}

// ---------------------------------------------------------------------------
// Parameters as the micro kernels' Prepare computes them
// ---------------------------------------------------------------------------
static ArithmeticParams add_params(Q i1, Q i2, Q o, bool relu) {  // add_common.cc
  ArithmeticParams p = {};
  p.input1_offset = -i1.zp;
  p.input2_offset = -i2.zp;
  p.output_offset = o.zp;
  p.left_shift = 20;
  const double twice = 2 * static_cast<double>(std::max(i1.scale, i2.scale));
  QuantizeMultiplierSmallerThanOneExp(i1.scale / twice, &p.input1_multiplier, &p.input1_shift);
  QuantizeMultiplierSmallerThanOneExp(i2.scale / twice, &p.input2_multiplier, &p.input2_shift);
  QuantizeMultiplierSmallerThanOneExp(twice / ((1 << p.left_shift) * (double)o.scale),
                                      &p.output_multiplier, &p.output_shift);
  p.quantized_activation_min = relu ? std::max(-128, o.zp) : -128;
  p.quantized_activation_max = 127;
  return p;
}

static ArithmeticParams sub_params(Q i1, Q i2, Q o) {  // sub_common.cc (float twice)
  ArithmeticParams p = {};
  p.input1_offset = -i1.zp;
  p.input2_offset = -i2.zp;
  p.output_offset = o.zp;
  p.left_shift = 20;
  const float twice = 2 * std::max(i1.scale, i2.scale);
  QuantizeMultiplierSmallerThanOneExp(i1.scale / (double)twice, &p.input1_multiplier,
                                      &p.input1_shift);
  QuantizeMultiplierSmallerThanOneExp(i2.scale / (double)twice, &p.input2_multiplier,
                                      &p.input2_shift);
  QuantizeMultiplierSmallerThanOneExp((double)twice / ((1 << p.left_shift) * (double)o.scale),
                                      &p.output_multiplier, &p.output_shift);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  return p;
}

static ArithmeticParams sqd_params(Q i1, Q i2, Q o) {  // squared_difference.cc
  ArithmeticParams p = {};
  p.input1_offset = -i1.zp;
  p.input2_offset = -i2.zp;
  p.output_offset = o.zp;
  p.left_shift = 7;
  const double twice = 2.0 * static_cast<double>(std::max(i1.scale, i2.scale));
  QuantizeMultiplierSmallerThanOneExp(i1.scale / twice, &p.input1_multiplier, &p.input1_shift);
  QuantizeMultiplierSmallerThanOneExp(i2.scale / twice, &p.input2_multiplier, &p.input2_shift);
  QuantizeMultiplierSmallerThanOneExp(
      (twice * twice) / static_cast<double>((1 << p.left_shift * 2) * o.scale),
      &p.output_multiplier, &p.output_shift);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  return p;
}

static ArithmeticParams mul_params(Q i1, Q i2, Q o, bool relu) {  // mul_common.cc
  ArithmeticParams p = {};
  QuantizeMultiplier((double)i1.scale * (double)i2.scale / (double)o.scale,
                     &p.output_multiplier, &p.output_shift);
  p.input1_offset = -i1.zp;
  p.input2_offset = -i2.zp;
  p.output_offset = o.zp;
  p.quantized_activation_min = relu ? std::max(-128, o.zp) : -128;
  p.quantized_activation_max = 127;
  return p;
}

static SoftmaxParams softmax_params(float in_scale, float beta) {  // softmax_common.cc
  SoftmaxParams p = {};
  int left_shift;
  PreprocessSoftmaxScaling((double)beta, (double)in_scale, 5, &p.input_multiplier, &left_shift);
  p.input_left_shift = left_shift;
  p.diff_min = -1.0 * CalculateInputRadius(5, p.input_left_shift);
  return p;
}

// ---------------------------------------------------------------------------
// Binary ops
// ---------------------------------------------------------------------------
enum Op { kAdd, kSub, kMul, kSqd };
static const char* kOpName[] = {"ADD", "SUB", "MUL", "SQD"};

// verbatim from micro squared_difference.cc
inline int8_t SquaredDifferenceRef(int8_t x, int8_t y, const ArithmeticParams& params) {
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val = MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val = MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output = MultiplyByQuantizedMultiplierSmallerThanOneExp(
                                 squared_raw_diff, params.output_multiplier,
                                 params.output_shift) +
                             params.output_offset;
  const int32_t clamped_output = std::min(params.quantized_activation_max,
                                          std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

// Golden: the exact calls of the micro kernel (need_broadcast decides).
static void ref_binary(Op op, ArithmeticParams p, const RuntimeShape& s1, const int8_t* d1,
                       const RuntimeShape& s2, const int8_t* d2, const RuntimeShape& so,
                       int8_t* o) {
  const bool need_broadcast = reference_ops::ProcessBroadcastShapes(s1, s2, &p);
  switch (op) {
    case kAdd:
      if (need_broadcast) reference_integer_ops::BroadcastAdd4DSlow(p, s1, d1, s2, d2, so, o);
      else                reference_integer_ops::Add(p, s1, d1, s2, d2, so, o);
      break;
    case kSub:
      if (need_broadcast) reference_ops::BroadcastQuantSubSlow(p, s1, d1, s2, d2, so, o);
      else                reference_ops::Sub(p, s1, d1, s2, d2, so, o);
      break;
    case kMul:
      if (need_broadcast) reference_integer_ops::BroadcastMul4DSlow(p, s1, d1, s2, d2, so, o);
      else                reference_integer_ops::Mul(p, s1, d1, s2, d2, so, o);
      break;
    case kSqd:
      if (!(s1 == s2))  // squared_difference.cc: requires_broadcast = !HaveSameShapes
        reference_integer_ops::BroadcastBinaryFunction4DSlow(
            p, s1, d1, s2, d2, so, o, reference_integer_ops::CheckArithmeticParams,
            SquaredDifferenceRef);
      else
        reference_integer_ops::ElementWise(so.FlatSize(), p, d1, d2, o,
                                           reference_integer_ops::CheckArithmeticParams,
                                           SquaredDifferenceRef);
      break;
  }
}

static bool fast_binary(Op op, const ArithmeticParams& p, const RuntimeShape& s1,
                        const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
                        const RuntimeShape& so, int8_t* o) {
  switch (op) {
    case kAdd: return fast_add_int8(p, s1, d1, s2, d2, so, o);
    case kSub: return fast_sub_int8(p, s1, d1, s2, d2, so, o);
    case kMul: return fast_mul_int8(p, s1, d1, s2, d2, so, o);
    case kSqd: return fast_squared_difference_int8(p, s1, d1, s2, d2, so, o);
  }
  return false;
}

static ArithmeticParams params_for(Op op, Q a, Q b, Q o, bool relu) {
  switch (op) {
    case kAdd: return add_params(a, b, o, relu);
    case kSub: return sub_params(a, b, o);
    case kMul: return mul_params(a, b, o, relu);
    case kSqd: return sqd_params(a, b, o);
  }
  return ArithmeticParams();
}

static void test_binary(Op op, std::vector<int> d1, std::vector<int> d2, Q a, Q b, Q o,
                        bool relu = false, const char* tag = "") {
  const RuntimeShape s1 = shape(d1), s2 = shape(d2), so = bcast_shape(s1, s2);
  const ArithmeticParams p = params_for(op, a, b, o, relu);
  const std::vector<int8_t> x1 = rand_tensor(s1), x2 = rand_tensor(s2);
  std::vector<int8_t> r(so.FlatSize()), f(so.FlatSize(), 0x55);
  ref_binary(op, p, s1, x1.data(), s2, x2.data(), so, r.data());
  const bool used = fast_binary(op, p, s1, x1.data(), s2, x2.data(), so, f.data());
  int bad = 0;
  for (size_t i = 0; i < r.size(); ++i) bad += r[i] != f[i];
  char msg[200];
  snprintf(msg, sizeof msg, "%s %s %s x %s -> %s (%d mismatches)", kOpName[op], tag,
           shape_str(s1).c_str(), shape_str(s2).c_str(), shape_str(so).c_str(), bad);
  report(used && bad == 0, msg);
}

// Equal-size inputs with chosen value ranges: [lo1, hi1] and [lo2, hi2].
// expect_lut: 1 the 2-D table path must be used, 0 must not, -1 either.
// late_wide: the second half of input 1 spans all 256 values (the table runs
// out of rows part way and the rest goes the per-element way).
static void test_pair(Op op, std::vector<int> d1, std::vector<int> d2, Q a, Q b, Q o, bool relu,
                      int lo1, int hi1, int lo2, int hi2, int expect_lut, const char* tag,
                      bool late_wide = false) {
  const RuntimeShape s1 = shape(d1), s2 = shape(d2), so = bcast_shape(s1, s2);
  const ArithmeticParams p = params_for(op, a, b, o, relu);
  std::vector<int8_t> x1(s1.FlatSize()), x2(s2.FlatSize());
  for (auto& v : x1) v = (int8_t)rnd(lo1, hi1);
  for (auto& v : x2) v = (int8_t)rnd(lo2, hi2);
  x1[rnd(0, (int)x1.size() - 1)] = (int8_t)lo1;   // make sure both ends occur
  x1[rnd(0, (int)x1.size() - 1)] = (int8_t)hi1;
  x2[rnd(0, (int)x2.size() - 1)] = (int8_t)lo2;
  x2[rnd(0, (int)x2.size() - 1)] = (int8_t)hi2;
  if (late_wide)
    for (size_t i = x1.size() / 2; i < x1.size(); ++i) x1[i] = (int8_t)rnd(-128, 127);
  std::vector<int8_t> r(so.FlatSize()), f(so.FlatSize(), 0x55);
  ref_binary(op, p, s1, x1.data(), s2, x2.data(), so, r.data());
  const unsigned u0 = fast_pair_lut_uses();
  const bool used = fast_binary(op, p, s1, x1.data(), s2, x2.data(), so, f.data());
  const int lut = (int)(fast_pair_lut_uses() - u0);
  int bad = 0;
  for (size_t i = 0; i < r.size(); ++i) bad += r[i] != f[i];
  char msg[220];
  snprintf(msg, sizeof msg, "%s %s %s x %s a[%d,%d] b[%d,%d] lut=%d (%d mismatches)",
           kOpName[op], tag, shape_str(s1).c_str(), shape_str(s2).c_str(), lo1, hi1, lo2, hi2,
           lut, bad);
  report(used && bad == 0 && (expect_lut < 0 || expect_lut == lut), msg);
}

// ---------------------------------------------------------------------------
// Softmax and Mean
// ---------------------------------------------------------------------------
static void test_softmax(std::vector<int> d, float in_scale, const char* tag = "") {
  const RuntimeShape s = shape(d);
  const SoftmaxParams p = softmax_params(in_scale, 1.0f);
  const std::vector<int8_t> x = rand_tensor(s);
  std::vector<int8_t> r(s.FlatSize()), f(s.FlatSize(), 0x55);
  reference_ops::Softmax(p, s, x.data(), s, r.data());
  const bool used = fast_softmax_int8(p, s, x.data(), s, f.data());
  int bad = 0;
  for (size_t i = 0; i < r.size(); ++i) bad += r[i] != f[i];
  char msg[200];
  snprintf(msg, sizeof msg, "SOFTMAX %s %s scale=%g diff_min=%d (%d mismatches)", tag,
           shape_str(s).c_str(), in_scale, p.diff_min, bad);
  report(used && bad == 0, msg);
}

// fast_softmax_rows_mapped vs mapping each row with lut, then
// reference_ops::Softmax. lut_kind: 0 random, 1 identity, 2 narrow range,
// 3 constant, 4 saturating (most entries 127).
static void test_softmax_mapped(int rows, int depth, int in_stride, int out_stride,
                                float in_scale, int lut_kind, const char* tag) {
  const SoftmaxParams p = softmax_params(in_scale, 1.0f);
  int8_t lut[256];
  const int base = rnd(-128, 120), cv = rnd(-128, 127);
  for (int i = 0; i < 256; ++i) {
    switch (lut_kind) {
      case 0: lut[i] = (int8_t)rnd(-128, 127); break;
      case 1: lut[i] = (int8_t)(i - 128); break;
      case 2: lut[i] = (int8_t)(base + rnd(0, 7)); break;
      case 3: lut[i] = (int8_t)cv; break;
      case 4: lut[i] = (int8_t)(rnd(0, 9) ? 127 : rnd(-128, 127)); break;
      case 6: {    // steps: wide plateaus anywhere (a small MUL factor)
        const int step = rnd(8, 120);
        lut[i] = (int8_t)(((i + base + 128) / step) * 7 - 100);
        break;
      }
      default: {   // 5: monotone, saturating at the top (ATTN's MUL / ADD / ADD)
        const int v = (i - 128) * 3 + base;
        lut[i] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
      }
    }
  }
  std::vector<int8_t> x((size_t)rows * in_stride), f((size_t)rows * out_stride, 0x55);
  for (auto& e : x) e = (int8_t)rnd(-128, 127);
  if (lut_kind == 6) {   // most rows inside one plateau, often touching its edges
    for (int r = 0; r < rows; ++r) {
      int lo = rnd(-128, 127), hi = lo;
      while (lo > -128 && lut[lo - 1 + 128] == lut[lo + 128]) --lo;
      while (hi < 127 && lut[hi + 1 + 128] == lut[hi + 128]) ++hi;
      const bool flat = rnd(0, 9) != 0;
      for (int c = 0; c < in_stride; ++c) {
        int v = rnd(lo, hi);
        const int e = rnd(0, 5);
        if (e == 0) v = lo;
        if (e == 1) v = hi;
        if (!flat && rnd(0, 20) == 0) v = rnd(0, 1) ? (lo > -128 ? lo - 1 : lo) : (hi < 127 ? hi + 1 : hi);
        x[(size_t)r * in_stride + c] = (int8_t)v;
      }
    }
  }
  if (lut_kind == 5) {   // most rows in a saturated range (and its edge), some not
    int xs = 127, xl = -128;
    while (xs > -128 && lut[xs - 1 + 128] == lut[255]) --xs;
    while (xl < 127 && lut[xl + 1 + 128] == lut[0]) ++xl;
    for (int r = 0; r < rows; ++r) {
      const bool flat = rnd(0, 9) != 0, low = rnd(0, 1);   // saturated high or low
      const int a = low ? -128 : (xs - 1 > -128 ? xs - 1 : -128);
      const int b = low ? (xl + 1 < 127 ? xl + 1 : 127) : 127;
      for (int c = 0; c < in_stride; ++c) {
        int v = rnd(a, b);
        if (rnd(0, 3) == 0) v = low ? (b > a ? b - 1 : a) : (a < b ? a + 1 : b);   // inside
        if (!flat && rnd(0, 30) == 0) v = rnd(-128, 127);
        x[(size_t)r * in_stride + c] = (int8_t)v;
      }
    }
  }
  std::vector<int8_t> mapped(depth), ref(depth);
  const RuntimeShape s = shape({1, depth});
  const bool used = fast_softmax_rows_mapped(p, lut, x.data(), in_stride, f.data(), out_stride,
                                             rows, depth);
  // the same with flat rows left out (flags + one value)
  std::vector<int8_t> f2((size_t)rows * out_stride, 0x55);
  std::vector<uint8_t> flag((size_t)rows, 7);
  int8_t fv = 0x33;
  const bool used2 = fast_softmax_rows_mapped(p, lut, x.data(), in_stride, f2.data(), out_stride,
                                              rows, depth, flag.data(), &fv);
  int bad = 0, pad = 0, bad2 = 0, nflat = 0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < depth; ++c) mapped[c] = lut[x[(size_t)r * in_stride + c] + 128];
    reference_ops::Softmax(p, s, mapped.data(), s, ref.data());
    for (int c = 0; c < depth; ++c) bad += ref[c] != f[(size_t)r * out_stride + c];
    for (int c = depth; c < out_stride; ++c) pad += f[(size_t)r * out_stride + c] != 0x55;
    if (flag[r] > 1) {
      ++bad2;
      continue;
    }
    nflat += flag[r];
    for (int c = 0; c < depth; ++c) {
      const int8_t got = flag[r] ? fv : f2[(size_t)r * out_stride + c];
      bad2 += ref[c] != got;
      if (flag[r]) bad2 += f2[(size_t)r * out_stride + c] != 0x55;   // not written
    }
    for (int c = depth; c < out_stride; ++c) pad += f2[(size_t)r * out_stride + c] != 0x55;
  }
  char msg[220];
  snprintf(msg, sizeof msg, "SOFTMAX_MAPPED %s rows=%d depth=%d strides %d/%d lut %d scale=%g "
           "(%d mismatches, %d pad bytes touched; flat-rows mode %d flat, %d bad)", tag, rows,
           depth, in_stride, out_stride, lut_kind, in_scale, bad, pad, nflat, bad2);
  report(used && used2 && bad == 0 && pad == 0 && bad2 == 0, msg);
}

static void test_mean(std::vector<int> d, Q in, Q out, const char* tag = "") {
  const RuntimeShape s = shape(d);
  const int nd = (int)d.size();
  std::vector<int> od = d;
  od[nd - 1] = 1;  // keep_dims
  const std::vector<int8_t> x = rand_tensor(s);
  const int rows = s.FlatSize() / d[nd - 1];
  std::vector<int8_t> r(rows), f(rows, 0x55);
  std::vector<int> temp_index(nd), resolved(nd);
  std::vector<int32_t> temp_sum(rows);
  const int axis = rnd(0, 1) ? -1 : nd - 1;
  reference_ops::QuantizedMeanOrSum<int8_t, int32_t>(
      x.data(), in.zp, in.scale, d.data(), nd, r.data(), out.zp, out.scale, od.data(), nd, &axis,
      1, true, temp_index.data(), resolved.data(), temp_sum.data(), false);
  const bool used = fast_mean_int8(x.data(), in.zp, in.scale, d.data(), nd, f.data(), out.zp,
                                   out.scale, od.data(), nd, &axis, 1);
  int bad = 0;
  for (int i = 0; i < rows; ++i) bad += r[i] != f[i];
  char msg[200];
  snprintf(msg, sizeof msg, "MEAN %s %s axis=%d (%d mismatches)", tag, shape_str(s).c_str(),
           axis, bad);
  report(used && bad == 0, msg);
}

// expect_used: 1 must be handled, 0 must not, -1 either (then exact if handled).
// mean_quant vs fast_mean_quantize (the float code) for every sum in
// [lo, hi], plus a few far outside it.
static void test_mean_quant(size_t n, int32_t in_zp, float in_s, int32_t out_zp, float out_s,
                            int32_t lo, int32_t hi, const char* tag) {
  MeanQuant m;
  mean_quant_init(m, n, in_zp, in_s, out_zp, out_s);
  long bad = 0;
  int32_t first = 0;
  auto one = [&](int32_t sum) {
    if (mean_quant(m, sum) != fast_mean_quantize(sum, n, in_zp, in_s, out_zp, out_s)) {
      if (!bad) first = sum;
      ++bad;
    }
  };
  for (int32_t sum = lo; sum <= hi; ++sum) one(sum);
  const int32_t far[] = {INT32_MIN, INT32_MIN + 1, -(1 << 24), (1 << 20) + 1, 1 << 24,
                         INT32_MAX};
  for (int32_t sum : far) one(sum);
  char msg[200];
  snprintf(msg, sizeof msg, "MEANQ %s n=%zu zp %d/%d scale %g/%g fast=%d: %ld bad (first %d)",
           tag, n, (int)in_zp, (int)out_zp, in_s, out_s, (int)m.fast, bad, (int)first);
  report(bad == 0, msg);
}

// mean_cached against mean_quant: random sums first (ranges grow from points
// in any order), then every sum of [lo, hi] and the far ones, twice.
static void test_mean_cache(size_t n, int32_t in_zp, float in_s, int32_t out_zp, float out_s,
                            int32_t lo, int32_t hi, const char* tag) {
  MeanQuant m;
  mean_quant_init(m, n, in_zp, in_s, out_zp, out_s);
  static MeanCache c;
  mean_cache_init(c, m);
  unsigned h0, m0, h1, m1;
  mean_cache_counts(&h0, &m0);
  long bad = 0;
  int32_t first = 0;
  auto one = [&](int32_t sum) {
    if (mean_cached(m, c, sum) != mean_quant(m, sum)) {
      if (!bad) first = sum;
      ++bad;
    }
  };
  for (int i = 0; i < 3000; ++i) one(lo + (int32_t)(((uint32_t)rand() * 2654435761u) % ((uint32_t)(hi - lo) + 1)));
  for (int rep = 0; rep < 2; ++rep) {
    for (int32_t sum = lo; sum <= hi; ++sum) one(sum);
    const int32_t far[] = {INT32_MIN, INT32_MIN + 1, -(1 << 24), (1 << 20) + 1, 1 << 24,
                           INT32_MAX};
    for (int32_t sum : far) one(sum);
  }
  mean_cache_counts(&h1, &m1);
  char msg[200];
  snprintf(msg, sizeof msg, "MEANCACHE %s n=%zu scale %g/%g on=%d hits %u misses %u: %ld bad (first %d)",
           tag, n, in_s, out_s, (int)c.on, h1 - h0, m1 - m0, bad, (int)first);
  report(bad == 0 && (!c.on || h1 - h0 > m1 - m0), msg);
}

static void test_transpose(std::vector<int> d, std::vector<int> perm, int expect_used,
                           const char* tag = "") {
  const int n = (int)d.size();
  const RuntimeShape s = shape(d);
  std::vector<int> od(n);
  for (int i = 0; i < n; ++i) od[i] = d[perm[i]];
  const RuntimeShape os = shape(od);
  TransposeParams p;
  p.perm_count = (int8_t)n;
  for (int i = 0; i < n; ++i) p.perm[i] = perm[i];
  const std::vector<int8_t> x = rand_tensor(s);
  std::vector<int8_t> r(s.FlatSize()), f(s.FlatSize(), 0x55);
  reference_ops::Transpose(p, s, x.data(), os, r.data());
  const bool used = fast_transpose_int8(p, s, x.data(), os, f.data());
  int bad = 0;
  bool untouched = true;
  for (size_t i = 0; i < r.size(); ++i) {
    bad += r[i] != f[i];
    untouched = untouched && f[i] == 0x55;
  }
  char msg[200], ps[40] = "";
  for (int i = 0; i < n; ++i) snprintf(ps + strlen(ps), sizeof ps - strlen(ps), "%d", perm[i]);
  snprintf(msg, sizeof msg, "TRANSPOSE %s %s perm=%s used=%d (%d mismatches)", tag,
           shape_str(s).c_str(), ps, used, bad);
  const bool ok = used ? bad == 0 && expect_used != 0 : untouched && expect_used != 1;
  report(ok, msg);
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  g_verbose = argc > 1 && strcmp(argv[1], "-v") == 0;

  // ---- every BERT-Medium op instance type fast_ops replaces (shapes and
  //      quantization from bert_medium_int8.tflite; #n = operator index) ----
  printf("== BERT-Medium ops\n");
  for (int rep = 0; rep < 3; ++rep) {
    test_binary(kSub, {}, {1, 1, 1, 125}, {0.00392f, -128}, {0.00392f, -128}, {39.2f, 127}, false, "#3");
    test_binary(kMul, {1, 1, 1, 125}, {}, {39.2f, 127}, {39.2f, 127}, {39.2f, 127}, false, "#4");
    test_binary(kAdd, {1, 125, 512}, {1, 125, 512}, {0.00666f, -35}, {0.00337f, -24}, {0.00666f, -35}, false, "#6");
    test_binary(kSqd, {1, 125, 512}, {1, 125, 1}, {0.00666f, -35}, {5.53e-05f, 95}, {0.00455f, -128}, false, "#8");
    test_binary(kAdd, {1, 125, 1}, {}, {2.23e-05f, -128}, {3.92e-09f, 0}, {2.23e-05f, -128}, false, "#10");
    test_binary(kMul, {1, 125, 1}, {512}, {0.0921f, -128}, {0.00416f, -128}, {0.0976f, -128}, false, "#12");
    test_binary(kMul, {1, 125, 512}, {1, 125, 512}, {0.00666f, -35}, {0.0976f, -128}, {0.072f, -58}, false, "#13");
    test_binary(kMul, {1, 125, 1}, {1, 125, 512}, {5.53e-05f, 95}, {0.0976f, -128}, {0.00357f, 3}, false, "#14");
    test_binary(kSub, {512}, {1, 125, 512}, {0.00309f, 11}, {0.00357f, 3}, {0.00357f, 3}, false, "#15");
    test_binary(kAdd, {1, 125, 512}, {1, 125, 512}, {0.072f, -58}, {0.00357f, 3}, {0.0704f, -56}, false, "#16");
    test_binary(kMul, {1, 8, 125, 125}, {}, {0.661f, -37}, {0.00049f, -128}, {39.3f, 127}, false, "#24");
    test_binary(kAdd, {1, 8, 125, 125}, {1, 1, 1, 125}, {39.3f, 127}, {39.2f, 127}, {39.3f, 127}, false, "#25");
    test_binary(kAdd, {1, 8, 125, 125}, {}, {39.3f, 127}, {3.92e-09f, 0}, {39.3f, 127}, false, "#26");
    test_binary(kAdd, {125, 512}, {1, 125, 512}, {0.0842f, -54}, {0.0704f, -56}, {0.0842f, -54}, false, "#35");
    test_binary(kSqd, {1, 125, 512}, {1, 125, 1}, {0.0842f, -54}, {0.00031f, 11}, {0.915f, -128}, false, "#37");
    test_binary(kSqd, {1, 125, 512}, {1, 125, 1}, {0.23f, -65}, {0.00024f, -123}, {7.61f, -128}, false, "#50");
    test_softmax({1, 8, 125, 125}, 39.3f, "#27");
    test_mean({1, 125, 512}, {0.00666f, -35}, {5.53e-05f, 95}, "#7");
    test_mean({1, 125, 512}, {0.00455f, -128}, {2.23e-05f, -128}, "#9");
    test_mean({1, 125, 512}, {0.0842f, -54}, {0.00031f, 11}, "#36");
    test_mean({1, 125, 512}, {7.61f, -128}, {0.0258f, -128}, "#51");
  }
  printf("   %d / %d\n", tests - fails, tests);

  // ---- random shapes, broadcasts and quantization -----------------------------
  printf("== random binary ops (rank 0..4, broadcasts, scales 1e-5..50)\n");
  const int t0 = tests;
  for (int it = 0; it < 4000; ++it) {
    const Op op = (Op)rnd(0, 3);
    const int rank = rnd(0, 4);
    std::vector<int> dout(rank), d1, d2;
    for (int i = 0; i < rank; ++i) dout[i] = rnd(1, i == rank - 1 ? 40 : 5);
    // each input: a suffix of the output rank, each dim kept or set to 1
    const int r1 = rnd(0, rank), r2 = rnd(0, rank);
    for (int i = rank - r1; i < rank; ++i) d1.push_back(rnd(0, 2) ? dout[i] : 1);
    for (int i = rank - r2; i < rank; ++i) d2.push_back(rnd(0, 2) ? dout[i] : 1);
    // keep the broadcast well formed: a dim > 1 must match the output on both sides
    const Q a = {rndlog(1e-5f, 50.f), rnd(-128, 127)}, b = {rndlog(1e-5f, 50.f), rnd(-128, 127)};
    Q o = {rndlog(1e-5f, 50.f), rnd(-128, 127)};
    if (op == kSqd || op == kAdd || op == kSub) {
      // TFLM's Prepare needs the output multiplier < 1 (QuantizeMultiplier-
      // SmallerThanOneExp DCHECKs it): add/sub 2*max/(2^20*out) < 1,
      // squared difference (2*max)^2/(2^14*out) < 1.
      const double twice = 2.0 * std::max(a.scale, b.scale);
      const double lim = op == kSqd ? twice * twice / (1 << 14) : twice / (1 << 20);
      o.scale = std::max(o.scale, (float)(lim * 1.01));
    }
    test_binary(op, d1, d2, a, b, o, op != kSqd && rnd(0, 4) == 0, "rnd");
  }
  printf("   %d cases\n", tests - t0);

  // ---- 2-D table over the inputs' value ranges (residual ADDs) ----
  printf("== ADD / SUB / SQD 2-D value-range table\n");
  {
    const int t2 = tests;
    // BERT residual ADDs: FC side narrow, LN side full (sample 1: 3..43 x 170..256)
    test_pair(kAdd, {125, 512}, {1, 125, 512}, {0.0842f, -54}, {0.0704f, -56}, {0.0842f, -54},
              false, -75, -33, -125, 127, 1, "#35");
    test_pair(kAdd, {1, 125, 512}, {1, 125, 512}, {0.23f, -65}, {0.0842f, -54}, {0.2f, -60},
              false, -128, 127, -110, -108, 1, "#216-like");
    test_pair(kAdd, {1, 125, 512}, {1, 125, 512}, {0.00666f, -35}, {0.00337f, -24},
              {0.00666f, -35}, false, -128, 127, -128, 127, 0, "full x full");
    // n = 4096: at most n / 1024 = 4 rows; 5 row values run out part way
    test_pair(kAdd, {64, 64}, {64, 64}, {0.05f, 3}, {0.07f, -9}, {0.1f, 1}, false, 0, 3, -128,
              127, 1, "4 rows");
    test_pair(kAdd, {64, 64}, {64, 64}, {0.05f, 3}, {0.07f, -9}, {0.1f, 1}, false, -128, 127, 7,
              10, 1, "4 rows, side 2");
    test_pair(kAdd, {64, 64}, {64, 64}, {0.05f, 3}, {0.07f, -9}, {0.1f, 1}, false, 0, 4, -128,
              127, 0, "5 rows");
    test_pair(kAdd, {125, 512}, {125, 512}, {0.0842f, -54}, {0.0704f, -56}, {0.0842f, -54}, false,
              -75, -33, -128, 127, 0, "late wide", true);
    test_pair(kSub, {125, 512}, {125, 512}, {0.0842f, -54}, {0.0704f, -56}, {0.0842f, -54}, false,
              -128, 127, -20, 20, 1, "SUB side 2");
    test_pair(kAdd, {1000}, {1000}, {0.05f, 3}, {0.07f, -9}, {0.1f, 1}, false, 0, 0, 0, 0, 0,
              "n < 2048");
    test_pair(kAdd, {8, 512}, {8, 512}, {0.05f, 3}, {0.07f, -9}, {0.1f, 1}, false, 5, 5, -128, 127,
              1, "one value");
    for (int it = 0; it < 300; ++it) {
      const Op op = (Op)(rnd(0, 2) == 0 ? kAdd : rnd(0, 1) ? kSub : kSqd);
      const int rows = rnd(1, 140), cols = rnd(1, 600);
      const Q a = {rndlog(1e-4f, 5.f), rnd(-128, 127)}, b = {rndlog(1e-4f, 5.f), rnd(-128, 127)};
      Q o = {rndlog(1e-4f, 5.f), rnd(-128, 127)};
      const double twice = 2.0 * std::max(a.scale, b.scale);
      const double lim = op == kSqd ? twice * twice / (1 << 14) : twice / (1 << 20);
      o.scale = std::max(o.scale, (float)(lim * 1.01));
      const int w1 = rnd(0, 60), w2 = rnd(0, 255);
      const int lo1 = rnd(-128, 127 - w1), lo2 = rnd(-128, 127 - w2);
      const bool swap = rnd(0, 1);
      test_pair(op, {rows, cols}, {rows, cols}, a, b, o, op != kSqd && rnd(0, 4) == 0,
                swap ? lo2 : lo1, swap ? lo2 + w2 : lo1 + w1, swap ? lo1 : lo2,
                swap ? lo1 + w1 : lo2 + w2, -1, "rnd");
    }
    printf("   %d cases\n", tests - t2);
  }

  printf("== random softmax and mean\n");
  const int t1 = tests;
  for (int it = 0; it < 300; ++it) {
    std::vector<int> d;
    const int rank = rnd(1, 4);
    for (int i = 0; i < rank; ++i) d.push_back(rnd(1, i == rank - 1 ? 300 : 4));
    test_softmax(d, rndlog(1e-3f, 100.f), "rnd");
    test_mean(d, {rndlog(1e-4f, 10.f), rnd(-128, 127)}, {rndlog(1e-5f, 10.f), rnd(-128, 127)},
              "rnd");
  }
  printf("   %d cases\n", tests - t1);

  // ---- rank > 4: not handled, must return false and leave the output alone ----
  printf("== rank 5 -> not handled\n");
  {
    const RuntimeShape s = shape({1, 2, 2, 2, 3});
    std::vector<int8_t> x(24, 1), y(24, 2), out(24, 0x55);
    const ArithmeticParams p = add_params({0.1f, 0}, {0.1f, 0}, {0.2f, 0}, false);
    const bool used = fast_add_int8(p, s, x.data(), shape({1, 1, 2, 1, 3}), y.data(), s, out.data());
    bool untouched = true;
    for (int8_t v : out) untouched = untouched && v == 0x55;
    report(!used && untouched, "ADD rank 5 returns false, output untouched");
  }

  // ---- SOFTMAX with a table in front (ATTN) ----
  printf("== SOFTMAX mapped\n");
  for (int k = 0; k <= 6; ++k) test_softmax_mapped(1000, 125, 125, 128, 39.3f, k, "#27");
  for (int t = 0; t < 40; ++t)
    test_softmax_mapped(rnd(1, 200), rnd(1, 200), 200, 204, rndlog(1e-3f, 100.f), 6, "plateau");
  for (int t = 0; t < 30; ++t)
    test_softmax_mapped(rnd(1, 200), rnd(1, 200), 200, 204, rndlog(1e-3f, 100.f), 5, "flat");
  test_softmax_mapped(70000, 3, 3, 4, 39.3f, 0, "row id wrap");
  test_softmax_mapped(5, 1024, 1024, 1024, 0.5f, 0, "max depth");
  test_softmax_mapped(3, 1, 1, 1, 1.f, 0, "depth 1");
  for (int t = 0; t < 60; ++t) {
    const int depth = rnd(1, 300), rows = rnd(1, 40);
    test_softmax_mapped(rows, depth, depth + rnd(0, 5), depth + rnd(0, 5), rndlog(1e-3f, 100.f),
                        rnd(0, 6), "rnd");
  }
  {
    std::vector<int8_t> x(2000), o(2000);
    int8_t lut[256] = {};
    report(!fast_softmax_rows_mapped(softmax_params(1.f, 1.f), lut, x.data(), 1025, o.data(),
                                     1025, 1, 1025),
           "SOFTMAX_MAPPED depth > max returns false");
  }

  // ---- MEAN quantizer (integer path) ----
  printf("== MEAN quantizer\n");
  {
    const unsigned slow0 = mean_quant_slow_count();
    long sums = 0;
    test_mean_cache(512, 0, 0.05f, 0, 0.05f, -65536, 65536, "identity");
    test_mean_cache(2, 0, 1.0f, 0, 1.0f, -300, 300, "halves n=2");
    test_mean_cache(512, -35, 0.00666f, -20, 0.0031f, -65536, 65536, "LN mean");
    test_mean_cache(512, -128, 0.0005f, -128, 0.00002f, -65536, 65536, "LN var");
    test_mean_cache(768, 3, 0.01f, 5, 0.013f, -98304, 98304, "n=768");
    test_mean_cache(512, 0, 0.05f, 0, -0.05f, -65536, 65536, "negative scale");
    test_mean_cache(1 << 24, 0, 1.0f, 0, 1.0f, -1000, 1000, "off (n=2^24)");
    for (int t = 0; t < 12; ++t) {
      const size_t nn = (size_t)rnd(1, 1024);
      test_mean_cache(nn, rnd(-128, 127), rndlog(1e-4f, 1.f), rnd(-128, 127), rndlog(1e-4f, 1.f),
                      -128 * (int32_t)nn, 127 * (int32_t)nn, "random");
    }
    test_mean_quant(512, 0, 0.05f, 0, 0.05f, -65536, 65536, "identity");
    test_mean_quant(2, 0, 1.0f, 0, 1.0f, -300, 300, "halves n=2");
    test_mean_quant(2, 1, 1.0f, -3, 1.0f, -300, 300, "halves zp");
    test_mean_quant(4, -7, 0.5f, 5, 0.25f, -1000, 1000, "quarters");
    test_mean_quant(125, 3, 0.1f, -2, 0.3f, -16000, 16000, "n=125");
    test_mean_quant(1, -128, 1e-3f, 0, 1.0f, -128 - 300, 128 + 300, "tiny scale");
    test_mean_quant(512, 10, 300.f, 0, 1e-3f, -2000, 2000, "huge scale (slow)");
    sums += 131073 + 601 * 2 + 2001 + 32001 + 857 + 4001;
    for (int t = 0; t < 120; ++t) {
      const size_t n = (size_t)(rnd(0, 3) == 0 ? rnd(1, 9) : (rnd(0, 1) ? 512 : rnd(10, 2048)));
      const int32_t lim = (int32_t)(128 * n);
      const float in_s = rndlog(1e-4f, 1.f), out_s = in_s * rndlog(0.05f, 20.f);
      test_mean_quant(n, rnd(-128, 127), in_s, rnd(-128, 127), out_s,
                      -lim > -(1 << 18) ? -lim : -(1 << 18), lim < (1 << 18) ? lim : (1 << 18),
                      "rnd");
      sums += 2 * (lim < (1 << 18) ? lim : (1 << 18)) + 1;
    }
    // LayerNorm variance MEANs: scale ratio ~1e3, large bias (seen in the model)
    test_mean_quant(512, -35, 0.0066556856f, 95, 5.53403916e-05f, -65536, 65536, "var model");
    test_mean_quant(512, -95, 0.097715117f, -128, 6.52033195e-05f, -65536, 65536, "var model 2");
    test_mean_quant(512, -125, 1.40893912f, -128, 0.00257768761f, -65536, 65536, "var model 3");
    sums += 3 * 131073;
    for (int t = 0; t < 150; ++t) {
      const size_t n = (size_t)1 << rnd(0, 12);
      const int32_t lim = (int32_t)(128 * n) < (1 << 18) ? (int32_t)(128 * n) : (1 << 18);
      const float in_s = rndlog(1e-4f, 2.f), out_s = in_s / rndlog(0.05f, 1e5f);
      test_mean_quant(n, rnd(-128, 127), in_s, rnd(-128, 127), out_s, -lim, lim, "pow2");
      sums += 2 * lim + 1;
    }
    // heavy cancellation: q2 and bias large (ulp up to ~1), q3 small, so one
    // ulp of q2 or q3 (ties to even) moves the output
    for (int t = 0; t < 60; ++t) {
      const float in_s = rndlog(1e-3f, 1.f), out_s = in_s / rndlog(1e3f, 3e6f);
      test_mean_quant(512, rnd(-128, 127), in_s, rnd(-128, 127), out_s, -65536, 65536, "cancel");
      sums += 131073;
    }
    printf("   %ld sums, %u took the float code\n", sums, mean_quant_slow_count() - slow0);
  }

  // ---- TRANSPOSE ----
  printf("== TRANSPOSE\n");
  test_transpose({1, 125, 8, 64}, {0, 2, 1, 3}, 1, "#19");
  test_transpose({1, 8, 125, 64}, {0, 2, 1, 3}, 1, "#32");
  test_transpose({4, 5, 6}, {0, 1, 2}, 1, "identity");
  test_transpose({4, 5, 6}, {2, 1, 0}, 0, "last moves");
  test_transpose({3, 4, 2}, {1, 0, 2}, 0, "block < 8");
  test_transpose({2, 3, 4, 5, 8}, {3, 1, 0, 2, 4}, 1, "rank 5");
  for (int t = 0; t < 300; ++t) {
    const int n = rnd(1, 5);   // RuntimeShape holds at most 5 dims
    std::vector<int> d(n), perm(n);
    for (int i = 0; i < n; ++i) {
      d[i] = rnd(1, n > 4 ? 4 : 9);
      perm[i] = i;
    }
    std::shuffle(perm.begin(), perm.end(), rng);
    if (rnd(0, 1)) std::sort(perm.begin() + rnd(0, n), perm.end());   // keep a tail in place
    test_transpose(d, perm, -1, "rnd");
  }

  printf("\nfast ops test: %d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
