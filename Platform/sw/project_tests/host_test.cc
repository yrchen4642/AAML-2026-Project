// Host test of the PATCHED TFLM kernels (tflm_patches) running on the NPU C model
// (interface v2 + Opt 3 RUN_Q8), against verbatim copies of the original TFLM
// reference loops. Also checks the driver's tiling (RUN counts, RUN_Q8 vs RUN,
// padded copies, N chunks, fallbacks) through npu_stats, that nothing outside
// the output tensor is written, and prints RUNs and ideal NPU cycles per
// BERT-Medium inference with RUN_Q8 and with RUN.
// Build: see run_host_test.sh (g++ -std=c++11 -DNPU_SW_EMU, real TFLM headers).
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <climits>

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"            // patched
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"  // patched
#include "npu_api.h"
#include "fast_ops.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"

using namespace tflite;

static std::mt19937 rng(2026);
static int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
static void fill_i8(int8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = (int8_t)rnd(-128, 127); }

// Word-aligned int8 storage with slack, so a tensor can start at any byte offset.
struct Buf8 {
  std::vector<int32_t> w;
  int off;
  Buf8(size_t bytes, int byte_off = 0) : w((bytes + 3) / 4 + 2), off(byte_off) {}
  int8_t* p() { return (int8_t*)w.data() + off; }
};

// ---- verbatim original loops (upstream reference_integer_ops::FullyConnected) ----
static void orig_fc(const FullyConnectedParams& params, const RuntimeShape& filter_shape,
                    const RuntimeShape& output_shape, const int8_t* input_data,
                    const int8_t* filter_data, const int32_t* bias_data, int8_t* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b)
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      int32_t acc = 0;
      for (int d = 0; d < accum_depth; ++d)
        acc += (filter_data[out_c * accum_depth + d] + filter_offset) *
               (input_data[b * accum_depth + d] + input_offset);
      if (bias_data) acc += bias_data[out_c];
      acc = MultiplyByQuantizedMultiplier(acc, params.output_multiplier, params.output_shift);
      acc += params.output_offset;
      acc = std::max(acc, params.quantized_activation_min);
      acc = std::min(acc, params.quantized_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
    }
}

// ---- verbatim original loops (upstream reference_ops::BatchMatMul<T,AccumT>) ----
static void orig_bmm(const FullyConnectedParams& params, const RuntimeShape& lhs_shape,
                     const int8_t* lhs_data, const RuntimeShape& rhs_shape,
                     const int8_t* rhs_data, int8_t* output_data) {
  const RuntimeShape el = RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape er = RuntimeShape::ExtendedShape(5, rhs_shape);
  const int bd0 = reference_ops::batch_matmul::broadcast_dim(el.Dims(0), er.Dims(0));
  const int bd1 = reference_ops::batch_matmul::broadcast_dim(el.Dims(1), er.Dims(1));
  const int bd2 = reference_ops::batch_matmul::broadcast_dim(el.Dims(2), er.Dims(2));
  const int le0 = reference_ops::batch_matmul::extent(el, 0), le1 = reference_ops::batch_matmul::extent(el, 1),
            le2 = reference_ops::batch_matmul::extent(el, 2);
  const int re0 = reference_ops::batch_matmul::extent(er, 0), re1 = reference_ops::batch_matmul::extent(er, 1),
            re2 = reference_ops::batch_matmul::extent(er, 2);
  const int lhs_rows = el.Dims(3), rhs_cols = er.Dims(4), accum_depth = el.Dims(4);
  for (int b0 = 0; b0 < bd0; ++b0) for (int b1 = 0; b1 < bd1; ++b1) for (int b2 = 0; b2 < bd2; ++b2) {
    const int8_t* l = lhs_data + b0 * le0 + b1 * le1 + b2 * le2;
    const int8_t* r = rhs_data + b0 * re0 + b1 * re1 + b2 * re2;
    int8_t* o = output_data + ((b0 * bd1 * bd2) + b1 * bd2 + b2) * lhs_rows * rhs_cols;
    for (int j = 0; j < rhs_cols; ++j) for (int i = 0; i < lhs_rows; ++i) {
      int32_t total = 0;
      for (int k = 0; k < accum_depth; ++k)
        total += (l[accum_depth * i + k] + params.weights_offset) *
                 (r[accum_depth * j + k] + params.input_offset);
      int32_t v = MultiplyByQuantizedMultiplier(total, params.output_multiplier, params.output_shift);
      v += params.output_offset;
      v = std::max(v, params.quantized_activation_min);
      v = std::min(v, params.quantized_activation_max);
      o[lhs_rows * j + i] = (int8_t)v;
    }
  }
}

// Word-aligned int8 output at a byte offset, with guard bytes on both sides:
// RUN_Q8 writes the output tensor itself and must not touch anything else.
struct OutBuf {
  static const int kGuard = 12;
  std::vector<int32_t> w;
  int off;
  size_t n;
  OutBuf(size_t bytes, int byte_off) : w((bytes + 2 * kGuard) / 4 + 2), off(byte_off), n(bytes) {
    memset(w.data(), 0x5a, w.size() * 4);
  }
  int8_t* p() { return (int8_t*)w.data() + kGuard + off; }
  std::vector<int8_t> vec() { return std::vector<int8_t>(p(), p() + n); }
  bool guards_ok() {
    const uint8_t* b = (const uint8_t*)w.data();
    const size_t total = w.size() * 4, lo = kGuard + off, hi = lo + n;
    for (size_t i = 0; i < total; ++i)
      if ((i < lo || i >= hi) && b[i] != 0x5a) return false;
    return true;
  }
};

// BERT sections draw shifts in BERT's range (-14..-4), so they always fit
// RUN_Q8; elsewhere shift = +1 also shows up and must go to RUN.
static bool g_bert_quant = false;
// output byte offset from a word boundary, random unless >= 0. The BERT
// sections use 0: TFLM's arena aligns tensors, and README 12.7 assumes it.
static int g_out_off = -1;
static int out_offset() { return g_out_off >= 0 ? g_out_off : rnd(0, 3); }

static FullyConnectedParams rand_params(bool w_zero) {
  FullyConnectedParams p;
  p.input_offset = rnd(-127, 128);
  p.weights_offset = w_zero ? 0 : rnd(-127, 128);
  p.output_offset = rnd(-128, 127);
  p.output_multiplier = rnd(1 << 30, 0x7fffffff);
  p.output_shift = g_bert_quant ? rnd(-14, -4) : rnd(-14, 1);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  if (!g_bert_quant && rnd(0, 7) == 0) {   // fused ReLU-like ranges, sometimes empty-ish
    p.quantized_activation_min = rnd(-128, 0);
    p.quantized_activation_max = rnd(p.quantized_activation_min, 127);
  }
  return p;
}

static int tests = 0, fails = 0;
static bool g_verbose = false;  // print every case, not only failures and BERT shapes

static void report(bool ok, bool show, const char* msg) {
  ++tests;
  fails += !ok;
  if (!ok || show || g_verbose) printf("%s : %s\n", msg, ok ? "PASS" : "FAIL");
}

// What one FC / BMM test expects from the driver.
struct Expect {
  bool npu = true;   // false: must fall back (and still be correct)
  int runs = -1;     // -1: don't check
  int copies_a = -1, copies_b = -1;
};

static NpuOpStats op_delta(const NpuOpStats& a, const NpuOpStats& b) {
  NpuOpStats d;
  d.calls = b.calls - a.calls;
  d.fallbacks = b.fallbacks - a.fallbacks;
  d.runs = b.runs - a.runs;
  d.run_errors = b.run_errors - a.run_errors;
  d.q8_runs = b.q8_runs - a.q8_runs;
  d.a_copies = b.a_copies - a.a_copies;
  d.b_copies = b.b_copies - a.b_copies;
  d.cycles = d.run_cycles = d.requant_cycles = 0;
  d.clean_lines = d.inval_lines = 0;
  for (int i = 0; i < NPU_NUM_CNT; ++i) d.cnt[i] = b.cnt[i] - a.cnt[i];
  return d;
}

// q8: whether this call should have used RUN_Q8 (all RUNs) or RUN (none).
static bool expect_ok(const NpuOpStats& d, const Expect& e, bool q8) {
  bool ok = d.run_errors == 0;
  ok = ok && d.q8_runs == (q8 ? d.runs : 0u);
  ok = ok && (e.npu ? d.fallbacks == 0 && d.calls > 0 : d.fallbacks == d.calls && d.calls > 0);
  if (e.runs >= 0) ok = ok && (int)d.runs == e.runs;
  if (e.copies_a >= 0) ok = ok && (int)d.a_copies == e.copies_a;
  if (e.copies_b >= 0) ok = ok && (int)d.b_copies == e.copies_b;
  return ok;
}

// in_off / w_off: byte offset of the input / filter tensor from a word boundary.
static bool q8_expected(const FullyConnectedParams& p) {
  return npu_use_q8 && p.output_shift <= 0;   // the only TFLM parameter RUN_Q8 refuses
}

static NpuOpStats test_fc(int B, int K, int M, bool w_zero, bool with_bias, Expect e = Expect(),
                          int in_off = 0, int w_off = 0, bool show = false) {
  FullyConnectedParams p = rand_params(w_zero);
  const int out_off = out_offset();
  Buf8 in((size_t)B * K, in_off), w((size_t)M * K, w_off);
  fill_i8(in.p(), (size_t)B * K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M); for (auto& x : bias) x = rnd(-60000, 60000);
  const int di[2] = {B, K}, df[2] = {M, K}, db[1] = {M}, dout[2] = {B, M};
  RuntimeShape is(2, di), fs(2, df), bs(1, db), os(2, dout);
  std::vector<int8_t> o1((size_t)B * M);
  OutBuf o2((size_t)B * M, out_off);
  orig_fc(p, fs, os, in.p(), w.p(), with_bias ? bias.data() : nullptr, o1.data());
  const NpuOpStats s0 = npu_stats.fc;
  reference_integer_ops::FullyConnected(p, is, in.p(), fs, w.p(), bs,
                                        with_bias ? bias.data() : nullptr, os, o2.p());
  const NpuOpStats d = op_delta(s0, npu_stats.fc);
  const bool ok = o1 == o2.vec() && o2.guards_ok() && expect_ok(d, e, e.npu && q8_expected(p));
  char msg[200];
  snprintf(msg, sizeof msg,
           "FC  in[%d,%d]+%d W[%d,%d]+%d out+%d w0=%d bias=%d shift=%d  %s runs=%lu q8=%lu "
           "copies=%lu/%lu",
           B, K, in_off, M, K, w_off, out_off, w_zero, with_bias, p.output_shift,
           d.fallbacks ? "fallback" : "npu", (unsigned long)d.runs, (unsigned long)d.q8_runs,
           (unsigned long)d.a_copies, (unsigned long)d.b_copies);
  report(ok, show, msg);
  return d;
}

static NpuOpStats test_bmm(std::vector<int> ls, std::vector<int> rs, Expect e = Expect(),
                           bool show = false) {
  FullyConnectedParams p = rand_params(false);
  RuntimeShape lshape(ls.size(), ls.data()), rshape(rs.size(), rs.data());
  Buf8 l(lshape.FlatSize()), r(rshape.FlatSize());
  fill_i8(l.p(), lshape.FlatSize());
  fill_i8(r.p(), rshape.FlatSize());
  const RuntimeShape el = RuntimeShape::ExtendedShape(5, lshape), er = RuntimeShape::ExtendedShape(5, rshape);
  size_t out_n = (size_t)std::max(el.Dims(0), er.Dims(0)) * std::max(el.Dims(1), er.Dims(1)) *
                 std::max(el.Dims(2), er.Dims(2)) * el.Dims(3) * er.Dims(4);
  std::vector<int8_t> o1(out_n);
  OutBuf o2(out_n, out_offset());
  orig_bmm(p, lshape, l.p(), rshape, r.p(), o1.data());
  const NpuOpStats s0 = npu_stats.bmm;
  const int don[1] = {(int)out_n};
  RuntimeShape oshape(1, don);
  reference_ops::BatchMatMul<int8_t, int32_t>(p, lshape, l.p(), rshape, r.p(), oshape, o2.p());
  const NpuOpStats d = op_delta(s0, npu_stats.bmm);
  const bool ok = o1 == o2.vec() && o2.guards_ok() && expect_ok(d, e, e.npu && q8_expected(p));
  char msg[200];
  int n = snprintf(msg, sizeof msg, "BMM lhs[");
  for (size_t i = 0; i < ls.size(); ++i) n += snprintf(msg + n, sizeof msg - n, i ? ",%d" : "%d", ls[i]);
  n += snprintf(msg + n, sizeof msg - n, "] rhs[");
  for (size_t i = 0; i < rs.size(); ++i) n += snprintf(msg + n, sizeof msg - n, i ? ",%d" : "%d", rs[i]);
  snprintf(msg + n, sizeof msg - n, "] shift=%d  %s calls=%lu runs=%lu q8=%lu copies=%lu/%lu",
           p.output_shift, d.fallbacks ? "fallback" : "npu", (unsigned long)d.calls,
           (unsigned long)d.runs, (unsigned long)d.q8_runs, (unsigned long)d.a_copies,
           (unsigned long)d.b_copies);
  report(ok, show, msg);
  return d;
}

// Offsets outside [-128, 128] cannot come from TFLM; call the driver directly.
static void test_offset_fallback(int32_t ao, int32_t bo) {
  const int M = 3, K = 8, N = 2;
  Buf8 a(M * K), b(N * K);
  int8_t out[N * M];
  const NpuQuant q = {ao, bo, 0, 1 << 30, 0, -128, 127};
  const uint32_t runs0 = npu_stats.fc.runs;
  const bool used = npu_fc_int8(b.p(), a.p(), nullptr, out, N, K, M, q);
  char msg[96];
  snprintf(msg, sizeof msg, "FC  offsets ao=%d bo=%d -> fallback, no RUN", (int)ao, (int)bo);
  report(!used && npu_stats.fc.runs == runs0, false, msg);
}

// Quantization TFLM never produces, through the driver directly: inside
// section 12.3 -> RUN_Q8, outside -> RUN + CPU requantize; both bit-exact.
static void test_q8_limits(int32_t mult, int shift, int32_t ofs, int32_t lo, int32_t hi,
                           bool want_q8) {
  const int M = 37, K = 24, N = 5;
  Buf8 a(M * K), b(N * K);
  fill_i8(a.p(), M * K);
  fill_i8(b.p(), N * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-(1 << 20), 1 << 20);
  const NpuQuant q = {rnd(-128, 128), rnd(-128, 128), ofs, mult, shift, lo, hi};
  std::vector<int8_t> want(N * M);
  for (int n = 0; n < N; ++n)
    for (int m = 0; m < M; ++m) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k) acc += (a.p()[m * K + k] + q.a_offset) * (b.p()[n * K + k] + q.b_offset);
      int32_t v = MultiplyByQuantizedMultiplier(acc + bias[m], mult, shift) + ofs;
      v = std::min(std::max(v, lo), hi);
      want[n * M + m] = (int8_t)v;
    }
  OutBuf out(N * M, rnd(0, 3));
  const NpuOpStats s0 = npu_stats.fc;
  const bool used = npu_fc_int8(b.p(), a.p(), bias.data(), out.p(), N, K, M, q);
  const NpuOpStats d = op_delta(s0, npu_stats.fc);
  const bool ok = used && d.runs == 1 && d.q8_runs == (want_q8 ? 1u : 0u) && out.vec() == want &&
                  out.guards_ok();
  char msg[160];
  snprintf(msg, sizeof msg, "FC  mult=%ld shift=%d ofs=%ld act=[%ld,%ld] -> %s", (long)mult,
           shift, (long)ofs, (long)lo, (long)hi, want_q8 ? "RUN_Q8" : "RUN");
  report(ok, true, msg);
}

// npu_fc_int8_heads: the FC output in [M / H][N][H] (RESHAPE + TRANSPOSE
// [0, 2, 1, 3] of the plain [N][M]), against the original loops.
static void test_fc_heads(int N, int K, int M, int H, int in_off, int w_off, bool want_used) {
  FullyConnectedParams p = rand_params(rnd(0, 1));
  Buf8 in((size_t)N * K, in_off), w((size_t)M * K, w_off);
  fill_i8(in.p(), (size_t)N * K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-60000, 60000);
  const bool with_bias = rnd(0, 3) != 0;
  const int df[2] = {M, K}, dout[2] = {N, M};
  RuntimeShape fs(2, df), os(2, dout);
  std::vector<int8_t> plain((size_t)N * M), want((size_t)N * M);
  orig_fc(p, fs, os, in.p(), w.p(), with_bias ? bias.data() : nullptr, plain.data());
  if (H > 0 && M % H == 0)
    for (int n = 0; n < N; ++n)
      for (int m = 0; m < M; ++m)
        want[(size_t)(m / H) * N * H + (size_t)n * H + m % H] = plain[(size_t)n * M + m];
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  OutBuf out((size_t)N * M, rnd(0, 3));
  const NpuOpStats s0 = npu_stats.fc;
  const bool used = npu_fc_int8_heads(in.p(), w.p(), with_bias ? bias.data() : nullptr, out.p(),
                                      N, K, M, H, q);
  const NpuOpStats d = op_delta(s0, npu_stats.fc);
  const bool ok = used == want_used && out.guards_ok() &&
                  (!used || (out.vec() == want && d.q8_runs == d.runs && d.runs > 0));
  char msg[200];
  snprintf(msg, sizeof msg, "FC heads in[%d,%d]+%d W[%d,%d]+%d H=%d shift=%d -> %s runs=%lu", N,
           K, in_off, M, K, w_off, H, p.output_shift, used ? "npu" : "not used",
           (unsigned long)d.runs);
  report(ok, true, msg);
}

// v3 Opt F: npu_fc_int8_vt writes the FC output transposed, vt[m*ld + n] =
// out[n][m] with ld = round_up(N, 4), against the original loops. Runs twice:
// the first call fills the bias cache (sums RUNs + the RUN_Q8), the second
// one only runs the RUN_Q8. w_shift: weights_offset (0 in BERT); buf_off:
// input / filter byte offsets (not word aligned: not used).
static const int8_t* g_vt_last = nullptr;
static int g_vt_ld = 0;
static void test_fc_vt(int N, int K, int M, int w_off, int buf_off, bool want_used,
                       int in_offset = 1000) {
  FullyConnectedParams p = rand_params(w_off == 0);
  if (w_off != 0) p.weights_offset = w_off;
  if (in_offset != 1000) p.input_offset = in_offset;
  Buf8 in((size_t)N * K, buf_off), w((size_t)M * K, buf_off);
  fill_i8(in.p(), (size_t)N * K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-60000, 60000);
  const bool with_bias = rnd(0, 3) != 0;
  const int df[2] = {M, K}, dout[2] = {N, M};
  RuntimeShape fs(2, df), os(2, dout);
  std::vector<int8_t> plain((size_t)N * M);
  orig_fc(p, fs, os, in.p(), w.p(), with_bias ? bias.data() : nullptr, plain.data());
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  npu_fc_vt_cache_reset();             // the buffers here may reuse freed addresses
  bool ok = true;
  unsigned long runs[2] = {0, 0};
  bool used = false;
  for (int pass = 0; pass < 2 && ok; ++pass) {
    const NpuOpStats s0 = npu_stats.fc;
    const int8_t* vt = nullptr;
    int ld = 0;
    used = npu_fc_int8_vt(in.p(), w.p(), with_bias ? bias.data() : nullptr, N, K, M, q, &vt,
                          &ld);
    const NpuOpStats d = op_delta(s0, npu_stats.fc);
    runs[pass] = (unsigned long)d.runs;
    ok = used == want_used;
    if (!used) {
      ok = ok && d.runs == 0;
      break;
    }
    ok = ok && ld == ((N + 3) & ~3) && d.q8_runs == 1 && (pass == 0 || d.runs == 1);
    for (int m = 0; m < M && ok; ++m)
      for (int n = 0; n < N && ok; ++n) ok = vt[(size_t)m * ld + n] == plain[(size_t)n * M + m];
    g_vt_last = vt;
    g_vt_ld = ld;
  }
  char msg[200];
  snprintf(msg, sizeof msg, "FC vt in[%d,%d] W[%d,%d] in_off=%d w_off=%d buf+%d shift=%d -> %s runs=%lu,%lu",
           N, K, M, K, p.input_offset, p.weights_offset, buf_off, p.output_shift,
           used ? "npu" : "not used", runs[0], runs[1]);
  report(ok, true, msg);
}

// npu_fc_int8_repeat: every input row equals row 0, against the original FC on
// the full input. All int8 output values appear in the copy step. alias: the
// output starts at the input's row 0 (the memory planner may overlap them).
static void test_fc_repeat(int N, int K, int M, int buf_off, bool want_used, bool alias = false) {
  FullyConnectedParams p = rand_params(rnd(0, 1) == 0);
  Buf8 in((size_t)N * K, buf_off), w((size_t)M * K, buf_off);
  fill_i8(in.p(), (size_t)K);
  for (int n = 1; n < N; ++n) memcpy(in.p() + (size_t)n * K, in.p(), (size_t)K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-60000, 60000);
  const bool with_bias = rnd(0, 3) != 0;
  const int df[2] = {M, K}, dout[2] = {N, M};
  RuntimeShape fs(2, df), os(2, dout);
  std::vector<int8_t> want((size_t)N * M);
  orig_fc(p, fs, os, in.p(), w.p(), with_bias ? bias.data() : nullptr, want.data());
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  for (int n = 1; n < N; ++n) memset(in.p() + (size_t)n * K, 0x5a, (size_t)K);  // must not be read
  OutBuf out((size_t)N * M, rnd(0, 3));
  Buf8 both((size_t)N * (K > M ? K : M), 0);
  memcpy(both.p(), in.p(), (size_t)K);
  const NpuOpStats s0 = npu_stats.fc;
  const bool used = npu_fc_int8_repeat(alias ? both.p() : in.p(), w.p(),
                                       with_bias ? bias.data() : nullptr,
                                       alias ? both.p() : out.p(), N, K, M, q);
  const NpuOpStats d = op_delta(s0, npu_stats.fc);
  const std::vector<int8_t> got =
      alias ? std::vector<int8_t>(both.p(), both.p() + (size_t)N * M) : out.vec();
  // The copy is always RUN_Q8; row 0 is too unless its shift is positive.
  const unsigned long copy_runs = (unsigned long)(M + NPU_MAX_M - 1) / NPU_MAX_M;
  const bool same = got == want;
  const bool ok = used == want_used && out.guards_ok() &&
                  (!used || (same && d.fallbacks == 0 &&
                             (!npu_use_q8 ||
                              d.q8_runs == (p.output_shift > 0 ? copy_runs : d.runs))));
  char msg[200];
  snprintf(msg, sizeof msg,
           "FC repeat N=%d K=%d M=%d buf+%d alias=%d shift=%d -> %s runs=%lu q8=%lu data %s", N, K,
           M, buf_off, (int)alias, p.output_shift, used ? "npu" : "not used",
           (unsigned long)d.runs, (unsigned long)d.q8_runs, !used || same ? "same" : "DIFFERENT");
  report(ok, true, msg);
}

// v3 Opt G: an FC with several A tiles sends SET_PF for every tile but the
// first, so only the first tile is read in LOAD_A (C model counters). The
// weights are then changed and the FC run again: the C model keeps the copy a
// prefetch read, so a hit left over from the first call would give old values.
static void test_fc_pf(int B, int K, int M, int H, bool want_pf) {
  FullyConnectedParams p = rand_params(true);
  Buf8 in((size_t)B * K, 0), w((size_t)M * K, 0);
  fill_i8(in.p(), (size_t)B * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-60000, 60000);
  const int df[2] = {M, K}, dout[2] = {B, M};
  RuntimeShape fs(2, df), os(2, dout);
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  const int K4 = (K + 3) & ~3;
  int Mc = std::min(std::min(M, NPU_MAX_M), NPU_A_MAX_ROWS(K));
  if (H > 0) { Mc = std::min(Mc, H); while (H % Mc != 0) --Mc; }
  const int tiles = (M + Mc - 1) / Mc;
  bool ok = true;
  unsigned long pf[2] = {0, 0}, la[2] = {0, 0};
  for (int pass = 0; pass < 2 && ok; ++pass) {
    fill_i8(w.p(), (size_t)M * K);
    std::vector<int8_t> plain((size_t)B * M), got((size_t)B * M);
    orig_fc(p, fs, os, in.p(), w.p(), bias.data(), plain.data());
    const NpuOpStats s0 = npu_stats.fc;
    const bool used = H > 0 ? npu_fc_int8_heads(in.p(), w.p(), bias.data(), got.data(), B, K, M, H, q)
                            : npu_fc_int8(in.p(), w.p(), bias.data(), got.data(), B, K, M, q);
    pf[pass] = npu_stats.fc.prefetches - s0.prefetches;
    la[pass] = (unsigned long)(npu_stats.fc.cnt[NPU_CNT_LOAD_A] - s0.cnt[NPU_CNT_LOAD_A]);
    ok = used;
    if (H > 0) {   // heads layout: out[(m / H) * B * H + b * H + m % H]
      for (int b = 0; b < B && ok; ++b)
        for (int m = 0; m < M && ok; ++m)
          ok = got[(size_t)(m / H) * B * H + (size_t)b * H + m % H] == plain[(size_t)b * M + m];
    } else {
      ok = ok && got == plain;
    }
    const unsigned long want_n = want_pf ? (unsigned long)(tiles - 1) : 0ul;
    const unsigned long want_la = (unsigned long)((want_pf ? Mc : M) * K4 / 4 + M);   // + bias words
    ok = ok && pf[pass] == want_n && la[pass] == want_la;
  }
  char msg[200];
  snprintf(msg, sizeof msg, "FC pf in[%d,%d] W[%d,%d] H=%d tiles=%d prefetches=%lu,%lu load_a=%lu,%lu",
           B, K, M, K, H, tiles, pf[0], pf[1], la[0], la[1]);
  report(ok, true, msg);
}

// npu_bmm_int8_kn: x [R][K] times y [K][C] (y not transposed), against plain loops.
// ldo > 0: output rows ldo bytes apart; the bytes between rows stay untouched.
static void test_bmm_kn(int R, int C, int K, int x_off, int y_off, bool want_used, int ldo = 0) {
  FullyConnectedParams p = rand_params(false);
  Buf8 x((size_t)R * K, x_off), y((size_t)K * C, y_off);
  fill_i8(x.p(), (size_t)R * K);
  fill_i8(y.p(), (size_t)K * C);
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  std::vector<int8_t> want((size_t)R * C);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k)
        acc += (y.p()[(size_t)k * C + c] + q.a_offset) * (x.p()[(size_t)r * K + k] + q.b_offset);
      int32_t v = MultiplyByQuantizedMultiplier(acc, q.output_multiplier, q.output_shift) +
                  q.output_offset;
      v = std::min(std::max(v, q.act_min), q.act_max);
      want[(size_t)r * C + c] = (int8_t)v;
    }
  const int L = ldo > 0 ? ldo : C;
  OutBuf out((size_t)(R - 1) * L + C, rnd(0, 3));
  const bool used = npu_bmm_int8_kn(x.p(), y.p(), out.p(), R, C, K, q, ldo);
  bool match = true;
  if (used) {
    const std::vector<int8_t> got = out.vec();
    for (size_t i = 0; i < got.size(); ++i) {
      const size_t r = i / L, c = i % L;
      const int8_t e = c < (size_t)C ? want[r * C + c] : (int8_t)0x5a;
      match = match && got[i] == e;
    }
  }
  const bool ok = used == want_used && out.guards_ok() && match;
  char msg[160];
  snprintf(msg, sizeof msg, "BMM kn x[%d,%d]+%d y[%d,%d]+%d ldo=%d -> %s", R, K, x_off, K, C,
           y_off, ldo, used ? "npu" : "not used");
  report(ok, true, msg);
}

// npu_bmm_int8_kn_batch writing [R][batches * C] over its own inputs (as the
// memory planner may place BMM_OUT's target): stage_all must read x and y
// before the first write.
// staged: x is handed over already padded (fusion.cc ATTN hand-off) and the
// x tensor itself holds garbage.
// yt (v3 Opt F): y is handed over transposed ([batches * C][K4]) and the y
// tensor itself holds garbage; x is staged too, marked NPU-written.
static void test_bmm_kn_overlap(int batches, int R, int C, int K, long out_at,
                                bool staged = false, bool yt = false) {
  FullyConnectedParams p = rand_params(false);
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  const size_t nx = (size_t)batches * R * K, ny = (size_t)batches * K * C,
               no = (size_t)batches * R * C;
  // arena: [x][y], output placed at byte out_at (may cover x and / or y)
  const size_t total = std::max(nx + ny, (size_t)out_at + no) + 16;
  std::vector<int32_t> arena(total / 4 + 1);
  int8_t* base = (int8_t*)arena.data();
  int8_t* x = base;
  int8_t* y = base + nx;
  fill_i8(x, nx);
  fill_i8(y, ny);
  std::vector<int8_t> want(no);
  for (int b = 0; b < batches; ++b)
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) {
        int32_t acc = 0;
        for (int k = 0; k < K; ++k)
          acc += (y[(size_t)b * K * C + (size_t)k * C + c] + q.a_offset) *
                 (x[(size_t)b * R * K + (size_t)r * K + k] + q.b_offset);
        int32_t v = MultiplyByQuantizedMultiplier(acc, q.output_multiplier, q.output_shift) +
                    q.output_offset;
        v = std::min(std::max(v, q.act_min), q.act_max);
        want[(size_t)r * batches * C + (size_t)b * C + c] = (int8_t)v;
      }
  int8_t* out = base + out_at;
  const int K4 = (K + 3) & ~3;
  std::vector<int32_t> pad_store(((size_t)batches * R * K4 + 3) / 4);
  int8_t* xs = (int8_t*)pad_store.data();
  if (staged || yt) {
    for (int r = 0; r < batches * R; ++r) memcpy(xs + (size_t)r * K4, x + (size_t)r * K, K);
    fill_i8(x, nx);   // the tensor was never written
  }
  std::vector<int32_t> yt_store(((size_t)batches * C * K4 + 3) / 4);
  int8_t* yts = (int8_t*)yt_store.data();
  if (yt) {
    for (int b = 0; b < batches; ++b)
      for (int k = 0; k < K; ++k)
        for (int c = 0; c < C; ++c)
          yts[((size_t)b * C + c) * K4 + k] = y[(size_t)b * K * C + (size_t)k * C + c];
    fill_i8(y, ny);
  }
  const NpuOpStats s0 = npu_stats.bmm;
  const bool used = npu_bmm_int8_kn_batch(x, y, out, batches, R, C, K, q, (size_t)C,
                                          batches * C, true, (staged || yt) ? xs : nullptr, yt,
                                          yt ? yts : nullptr);
  const NpuOpStats d = op_delta(s0, npu_stats.bmm);
  const bool ok = used && std::equal(want.begin(), want.end(), out) &&
                  (!yt || d.a_copies == 0) && d.runs == (unsigned long)batches;
  char msg[160];
  snprintf(msg, sizeof msg, "BMM kn %d heads [%d,%d]x[%d,%d] -> [%d][%d] at +%ld over inputs%s",
           batches, R, K, K, C, R, batches * C, out_at,
           yt ? ", x staged, y^T handed over" : staged ? ", x staged" : "");
  report(ok, true, msg);
}

// npu_bmm_int8_kn_batch writing [batches][R][C] in one range (prepared and
// finished once): nothing outside it is written, against plain loops.
static void test_bmm_kn_stacked(int batches, int R, int C, int K) {
  FullyConnectedParams p = rand_params(false);
  const NpuQuant q = {p.weights_offset, p.input_offset, p.output_offset, p.output_multiplier,
                      p.output_shift, p.quantized_activation_min, p.quantized_activation_max};
  Buf8 x((size_t)batches * R * K, 0), y((size_t)batches * K * C, 0);
  fill_i8(x.p(), (size_t)batches * R * K);
  fill_i8(y.p(), (size_t)batches * K * C);
  std::vector<int8_t> want((size_t)batches * R * C);
  for (int b = 0; b < batches; ++b)
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) {
        int32_t acc = 0;
        for (int k = 0; k < K; ++k)
          acc += (y.p()[(size_t)b * K * C + (size_t)k * C + c] + q.a_offset) *
                 (x.p()[(size_t)b * R * K + (size_t)r * K + k] + q.b_offset);
        int32_t v = MultiplyByQuantizedMultiplier(acc, q.output_multiplier, q.output_shift) +
                    q.output_offset;
        v = std::min(std::max(v, q.act_min), q.act_max);
        want[((size_t)b * R + r) * C + c] = (int8_t)v;
      }
  OutBuf out(want.size(), rnd(0, 3));
  const bool used = npu_bmm_int8_kn_batch(x.p(), y.p(), out.p(), batches, R, C, K, q,
                                          (size_t)R * C, 0, false);
  const bool ok = used && out.guards_ok() && out.vec() == want;
  char msg[160];
  snprintf(msg, sizeof msg, "BMM kn %d batches [%d,%d]x[%d,%d] -> [%d][%d][%d]", batches, R, K, K,
           C, batches, R, C);
  report(ok, true, msg);
}

// npu_requantize (fast path and its fallback) against TFLM's own
// MultiplyByQuantizedMultiplier on edge and random accumulators. Left shifts
// that would overflow are skipped: they are undefined behavior in TFLM.
static void test_requant() {
  printf("== requantize vs TFLM MultiplyByQuantizedMultiplier\n");
  std::vector<int32_t> accs = {0, 1, -1, INT32_MAX, INT32_MIN, INT32_MAX - 1, INT32_MIN + 1};
  for (int k = 0; k < 31; ++k) {
    const int32_t p = (int32_t)(1u << k);
    for (int32_t d : {-1, 0, 1}) {
      accs.push_back(p + d);
      accs.push_back(-p + d);
    }
  }
  for (int i = 0; i < 300; ++i) accs.push_back((int32_t)rng());
  for (int i = 0; i < 300; ++i) accs.push_back(rnd(-(1 << 24), 1 << 24));
  const int M = (int)accs.size();

  const int32_t mults[] = {0, 1, 2, 1 << 30, (1 << 30) + 1, INT32_MAX, INT32_MAX - 1, 1518500250};
  struct Range { int32_t lo, hi; };
  const Range ranges[] = {{-128, 127}, {0, 127}, {-128, -1}, {-5, 5}, {7, 7}};
  long cases = 0, bad = 0;
  std::vector<int8_t> got(M);
  std::vector<int32_t> acc_ok(M);
  for (int it = 0; it < 3000; ++it) {
    NpuQuant q;
    q.output_multiplier = it < 8 * 42 ? mults[it % 8] : (int32_t)(rng() & 0x7fffffffu);
    q.output_shift = it < 8 * 42 ? (it / 8) - 31 : rnd(-31, 10);
    if (it % 97 == 0) q.output_multiplier = -rnd(1, INT32_MAX);  // fallback path
    const Range rg = ranges[it % 5];
    q.act_min = rg.lo;
    q.act_max = rg.hi;
    q.output_offset = rnd(-128, 127);
    q.a_offset = q.b_offset = 0;
    // keep acc << left inside int32 (TFLM: x * (1 << left), overflow is UB)
    const int left = q.output_shift > 0 ? q.output_shift : 0;
    int n = 0;
    for (int32_t a : accs) {
      const int64_t sh = (int64_t)a * ((int64_t)1 << left);
      if (sh >= INT32_MIN && sh <= INT32_MAX) acc_ok[n++] = a;
    }
    npu_requantize(acc_ok.data(), nullptr, 1, n, got.data(), q);
    for (int i = 0; i < n; ++i) {
      int32_t v = MultiplyByQuantizedMultiplier(acc_ok[i], q.output_multiplier, q.output_shift);
      v = (int32_t)((uint32_t)v + (uint32_t)q.output_offset);  // wraps like the board
      v = std::max(v, q.act_min);
      v = std::min(v, q.act_max);
      ++cases;
      if ((int8_t)v != got[i] && bad++ < 5)
        printf("  acc=%d mult=%d shift=%d ofs=%d [%d,%d]: got %d want %d\n", acc_ok[i],
               q.output_multiplier, q.output_shift, q.output_offset, q.act_min, q.act_max,
               got[i], v);
    }
  }
  // with bias, several rows (row / bias indexing of the unrolled loop)
  {
    const int rows = 3, Mb = 7;
    std::vector<int32_t> C(rows * Mb), bias(Mb);
    for (auto& x : C) x = rnd(-(1 << 26), 1 << 26);
    for (auto& x : bias) x = rnd(-60000, 60000);
    NpuQuant q = {0, 0, -3, 1518500250, -9, -128, 127};
    std::vector<int8_t> o(rows * Mb);
    npu_requantize(C.data(), bias.data(), rows, Mb, o.data(), q);
    for (int r = 0; r < rows; ++r)
      for (int m = 0; m < Mb; ++m) {
        int32_t v = MultiplyByQuantizedMultiplier(C[r * Mb + m] + bias[m], q.output_multiplier,
                                                  q.output_shift) + q.output_offset;
        v = std::min(std::max(v, q.act_min), q.act_max);
        ++cases;
        bad += (int8_t)v != o[r * Mb + m];
      }
  }
  char msg[96];
  snprintf(msg, sizeof msg, "requantize bit-exact on %ld cases (%ld mismatches)", cases, bad);
  report(bad == 0, true, msg);
}

// v3 Opt E: npu_softmax_rows (NPU_README.md section 21) on the C model against
// fast_softmax_rows on the LUT-mapped rows (fast_ops_test checks that one
// against TFLM). Bytes between rows and around the output must not change;
// rejected shapes must return false without writing anything.
static void test_softmax(int rows, int C, int stride, bool repeat, float scale, bool want_used,
                         int x_off = 0, int out_off = 0, bool overlap = false) {
  SoftmaxParams sp = {};
  int left_shift;
  PreprocessSoftmaxScaling(1.0, (double)scale, 5, &sp.input_multiplier, &left_shift);
  sp.input_left_shift = left_shift;
  sp.diff_min = -1.0 * CalculateInputRadius(5, left_shift);
  int8_t lut[256];
  fill_i8(lut, 256);
  const int rows_in = repeat ? 1 : rows;
  const size_t out_n = rows > 0 && C > 0 ? (size_t)(rows - 1) * stride + C : 0;
  const size_t guard = 64;
  std::vector<int8_t> buf(guard + out_n + guard + (size_t)rows_in * C + 8 + guard);
  fill_i8(buf.data(), buf.size());
  std::vector<int32_t> xw((rows_in * (C > 0 ? C : 1) + 8) / 4 + 2);
  int8_t* const out = buf.data() + guard + out_off;
  int8_t* const x = overlap ? out : (int8_t*)xw.data() + x_off;
  if (!overlap) fill_i8(x, (size_t)rows_in * C);
  const std::vector<int8_t> before = buf;
  const NpuOpStats s0 = npu_stats.sm;
  const bool used = npu_softmax_rows(x, out, rows, C, stride, repeat, lut, fast_softmax_exp0(sp));
  const NpuOpStats d = op_delta(s0, npu_stats.sm);
  bool ok = used == want_used && d.calls == 1 && d.fallbacks == (used ? 0u : 1u) && d.run_errors == 0;
  if (used) {
    std::vector<int8_t> want = before, v(C);
    for (int r = 0; r < rows; ++r) {
      const int8_t* xr = x + (size_t)(repeat ? 0 : r) * C;
      for (int c = 0; c < C; ++c) v[c] = lut[xr[c] + 128];
      fast_softmax_rows(sp, v.data(), want.data() + (out - buf.data()) + (size_t)r * stride, 1, C);
    }
    ok = ok && buf == want && d.runs == 2;
  } else {
    ok = ok && buf == before && d.runs == 0;
  }
  char msg[160];
  snprintf(msg, sizeof msg, "SM  rows %d C %d stride %d %s scale %g x+%d out+%d%s (%s)", rows, C,
           stride, repeat ? "repeat" : "rows", scale, x_off, out_off, overlap ? " overlap" : "",
           used ? "npu" : "cpu");
  report(ok, rows == 1000 || !want_used, msg);
}

static void print_u64_table(const char* name, uint64_t fc, uint64_t bmm) {
  printf("   %-8s %12llu %12llu\n", name, (unsigned long long)fc, (unsigned long long)bmm);
}

// ---- v3 Opt K: FC with a ReLU -> FC that skips the zeros ----------------------
// Up [M][K] with bias chosen so that `zero` % of the outputs are -128, down
// [D][M]. sparse: the second FC must use RUN_SP; else it must refuse and the
// dense FC give the same bytes. what: 1 = another call in between, 2 = other
// input tensor, 3 = filter not packed, 4 = LN_RUN in between.
static void test_fc_sp(int N, int K, int M, int D, int zero, bool sparse, int what = 0,
                       int down_in_offset = 128) {
  npu_sp_reset();
  Buf8 in((size_t)N * K), w1((size_t)M * K), w2((size_t)D * M), mid((size_t)N * M),
      out((size_t)N * D + 64);
  fill_i8(in.p(), (size_t)N * K);
  fill_i8(w1.p(), (size_t)M * K);
  fill_i8(w2.p(), (size_t)D * M);
  std::vector<int32_t> b1(M), b2(D);
  for (int m = 0; m < M; ++m) b1[m] = rnd(0, 99) < zero ? -(1 << 24) : rnd(-60000, 60000);
  for (int d = 0; d < D; ++d) b2[d] = rnd(-40000, 40000);
  const NpuQuant q1 = {0, rnd(-5, 5), -128, 1518500250, -9, -128, 127};
  const NpuQuant q2 = {0, down_in_offset, rnd(-20, 20), 1718500250, -11, -128, 127};
  if (what != 3) npu_sp_pack(w2.p(), D, M);
  const uint32_t r0 = npu_stats.fc.sp_runs, e0 = npu_stats.fc.run_errors;
  bool ok = npu_fc_int8_cap(in.p(), w1.p(), b1.data(), mid.p(), N, K, M, q1);
  // the first FC is the plain FC
  FullyConnectedParams p;
  const auto params = [&p](const NpuQuant& q) {
    p.input_offset = q.b_offset; p.weights_offset = q.a_offset; p.output_offset = q.output_offset;
    p.output_multiplier = q.output_multiplier; p.output_shift = q.output_shift;
    p.quantized_activation_min = q.act_min; p.quantized_activation_max = q.act_max;
  };
  const auto shape = [](int a, int c) { const int32_t d[2] = {a, c}; return RuntimeShape(2, d); };
  std::vector<int8_t> g1((size_t)N * M), g2((size_t)N * D);
  params(q1);
  orig_fc(p, shape(M, K), shape(N, M), in.p(), w1.p(), b1.data(), g1.data());
  ok = ok && memcmp(g1.data(), mid.p(), g1.size()) == 0;
  Buf8 other((size_t)N * M);
  memcpy(other.p(), mid.p(), (size_t)N * M);
  if (what == 1) {
    Buf8 t(64);
    npu_fc_int8(in.p(), w1.p(), b1.data(), t.p(), 1, 4, 4, q1);
  }
  if (what == 4) npu_layernorm(NpuLnJob());
  const int8_t* x = what == 2 ? other.p() : mid.p();
  memset(out.p(), 0x5a, (size_t)N * D + 64);
  const bool used = npu_fc_int8_sp(x, w2.p(), b2.data(), out.p(), N, M, D, q2);
  ok = ok && used == sparse && npu_stats.fc.run_errors == e0 &&
       (!sparse || npu_stats.fc.sp_runs - r0 == (uint32_t)(D + 127) / 128);
  if (!used) ok = ok && npu_fc_int8(x, w2.p(), b2.data(), out.p(), N, M, D, q2);
  params(q2);
  orig_fc(p, shape(D, M), shape(N, D), mid.p(), w2.p(), b2.data(), g2.data());
  ok = ok && memcmp(g2.data(), out.p(), g2.size()) == 0;
  for (int i = 0; i < 64; ++i) ok = ok && out.p()[(size_t)N * D + i] == 0x5a;
  char msg[128];
  snprintf(msg, sizeof msg, "FC -> FC N=%d K=%d M=%d D=%d zero=%d%% case %d: %s", N, K, M, D, zero,
           what, sparse ? "sparse" : "dense");
  report(ok, true, msg);
}

int main(int argc, char** argv) {
  g_verbose = argc > 1 && strcmp(argv[1], "-v") == 0;
  npu_reset_stats();
  test_requant();

  // ---- v3 Opt E softmax: BERT shapes, edges, rejected shapes ----------------
  test_softmax(1000, 125, 128, false, 0.0625f, true);   // QK^T of 8 heads into g_staged
  test_softmax(1000, 125, 128, true, 0.0625f, true);    // 2c const_row
  test_softmax(8, 125, 128, false, 0.0625f, true);      // last layer, token 0 only
  for (int i = 0; i < 40; ++i) {
    const int C = rnd(1, 128), rows = rnd(1, 40);
    test_softmax(rows, C, ((C + 3) & ~3) + 4 * rnd(0, 3), rnd(0, 1) == 1,
                 0.002f * (float)rnd(1, 20000), true);
  }
  test_softmax(1024, 128, 128, false, 1.0f, true);
  test_softmax(4, 0, 128, false, 1.0f, false);          // cols 0
  test_softmax(4, 129, 132, false, 1.0f, false);        // cols > 128
  test_softmax(1025, 4, 4, false, 1.0f, false);         // rows > 1024
  test_softmax(4, 8, 6, false, 1.0f, false);            // stride not a multiple of 4
  test_softmax(4, 8, 4, false, 1.0f, false);            // stride < cols
  test_softmax(2, 8, 65536, false, 1.0f, false);        // stride too large
  test_softmax(4, 8, 8, false, 1.0f, false, 1, 0);      // x not word aligned
  test_softmax(4, 8, 8, false, 1.0f, false, 0, 2);      // out not word aligned
  test_softmax(4, 8, 8, false, 1.0f, false, 0, 0, true);   // x and out overlap
  npu_use_sm = false;
  test_softmax(4, 8, 8, false, 1.0f, false);            // switched off
  npu_use_sm = true;

  // ---- one-row FC repeated (plan_row0) ------------------------------------
  for (int pass = 0; pass < 2; ++pass) {
    npu_use_q8 = pass == 0;                              // pass 1: RUN + CPU requantize
    test_fc_repeat(125, 512, 512, 0, true);              // BERT's output FC
    test_fc_repeat(125, 512, 512, 0, true, true);
    for (int i = 0; i < 30; ++i)
      test_fc_repeat(rnd(1, 200), rnd(1, 300), rnd(1, 300), rnd(0, 3), true);
    test_fc_repeat(512, 8, 512, 0, true);
    test_fc_repeat(513, 8, 16, 0, false);                // too many rows / columns
    test_fc_repeat(4, 8, 513, 0, false);
  }
  npu_use_q8 = true;

  // ---- BERT-Medium (seq 125, hidden 512, 8 heads x 64, FFN 2048) ----------
  // RUNs per call from NPU_README.md section 7.1, first with RUN_Q8 (Opt 3),
  // then with RUN + CPU requantize (v2). Ideal cycles from NPU_README.md
  // sections 7.1 and 12.7 (P = 32).
  g_bert_quant = true;
  g_out_off = 0;
  for (int pass = 0; pass < 2; ++pass) {
    npu_use_q8 = pass == 0;
    printf("== BERT-Medium shapes, %s\n", npu_use_q8 ? "RUN_Q8" : "RUN + CPU requantize");
    // v3 Opt D: one tile is 256 rows at K = 512 and 64 rows at K = 2048
    Expect qkvo_e; qkvo_e.runs = 2;  qkvo_e.copies_a = 0; qkvo_e.copies_b = 0;
    Expect up_e;   up_e.runs = 8;    up_e.copies_a = 0;   up_e.copies_b = 0;
    Expect down_e; down_e.runs = 8;  down_e.copies_a = 0; down_e.copies_b = 0;
    Expect pool_e; pool_e.runs = 2;
    Expect cls_e;  cls_e.runs = 1;
    const NpuOpStats qkvo = test_fc(125, 512, 512, true, true, qkvo_e, 0, 0, true);
    const NpuOpStats up   = test_fc(125, 512, 2048, true, true, up_e, 0, 0, true);
    const NpuOpStats down = test_fc(125, 2048, 512, true, true, down_e, 0, 0, true);
    const NpuOpStats pool = test_fc(1, 512, 512, true, true, pool_e, 0, 0, true);
    // classifier without bias, as in README 12.7 (with bias RUN_Q8's LOAD_A reads 2 more words)
    const NpuOpStats cls  = test_fc(1, 512, 2, true, false, cls_e, 0, 0, true);
    // BatchMatMul as the reference sees it (after micro batch_matmul.cc swaps and
    // transposes): lhs shape [...,rows,K], rhs shape [...,K,cols] but rhs memory
    // is [cols][K]  (reference reads rhs[accum_depth*j + k]). 8 heads per call.
    Expect sc_e;  sc_e.runs = 8;  sc_e.copies_a = 0; sc_e.copies_b = 0;   // K = 64
    Expect ctx_e; ctx_e.runs = 8; ctx_e.copies_a = 8; ctx_e.copies_b = 8; // K = 125: padded
    const NpuOpStats sc  = test_bmm({1, 8, 125, 64}, {1, 8, 64, 125}, sc_e, true);
    const NpuOpStats ctx = test_bmm({1, 8, 64, 125}, {1, 8, 125, 125}, ctx_e, true);

    // per inference: 8 layers x (4 x QKVO + up + down) + pooler + classifier,
    // and 8 layers of each BMM (8 heads per call)
    const uint64_t fc_runs = 8ull * (4 * qkvo.runs + up.runs + down.runs) + pool.runs + cls.runs;
    const uint64_t bmm_runs = 8ull * (sc.runs + ctx.runs);
    printf("== RUNs per inference: FC %llu + BMM %llu = %llu\n", (unsigned long long)fc_runs,
           (unsigned long long)bmm_runs, (unsigned long long)(fc_runs + bmm_runs));
    report(fc_runs + bmm_runs == 323, false, "RUNs per inference == 323");
    static const char* name[NPU_NUM_CNT] = {"LOAD_A", "LOAD_B", "COMPUTE", "WRITE_C"};
    uint64_t fc_sum = 0, bmm_sum = 0;
    printf("== Ideal NPU cycles per inference (C model, P = %d, RUN time only):\n", NPU_EMU_P);
    printf("   %-8s %12s %12s\n", "phase", "FC", "BMM");
    for (int i = 0; i < NPU_NUM_CNT; ++i) {
      const uint64_t fc = 8 * (4 * qkvo.cnt[i] + up.cnt[i] + down.cnt[i]) + pool.cnt[i] + cls.cnt[i];
      const uint64_t bmm = 8 * (sc.cnt[i] + ctx.cnt[i]);
      print_u64_table(name[i], fc, bmm);
      fc_sum += fc;
      bmm_sum += bmm;
    }
    print_u64_table("total", fc_sum, bmm_sum);
    if (NPU_EMU_P == 32) {
      const bool want = npu_use_q8 ? fc_sum == 118147617ull && bmm_sum == 5075072ull
                                   : fc_sum == 121566626ull && bmm_sum == 6203072ull;
      report(want, true, npu_use_q8 ? "ideal cycles == README 12.7 (RUN_Q8)"
                                    : "ideal cycles == README 7.1 (RUN)");
    }
  }
  npu_use_q8 = true;
  g_bert_quant = false;
  g_out_off = -1;

  // ---- BMM broadcast ------------------------------------------------------
  printf("== BMM broadcast and batch layouts\n");
  test_bmm({8, 125, 125}, {8, 125, 64});
  test_bmm({1, 125, 64}, {8, 64, 125});          // broadcast lhs
  test_bmm({2, 1, 30, 70}, {1, 3, 70, 9});       // broadcast both

  // ---- edges: K % 4, Mc boundaries (Mc = min(256, 1024 / ceil(K / 128))), M > 256 ----
  printf("== tile edges (K x M grid, failures only; -v for all)\n");
  const int Ks[] = {1, 2, 3, 4, 5, 7, 64, 125, 127, 128, 255, 256, 257, 509, 512, 513,
                    1023, 1024, 1025, 2047, 2048};
  const int Ms[] = {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 1000};
  for (int K : Ks)
    for (int M : Ms) {
      npu_use_q8 = rnd(0, 3) != 0;   // mostly RUN_Q8, some RUN
      const int K4 = (K + 3) & ~3;
      const int Mc = std::min(std::min(M, 256), 1024 / ((K + 127) / 128));
      Expect e;
      e.runs = (M + Mc - 1) / Mc;
      e.copies_a = e.copies_b = K4 != K;
      test_fc(rnd(1, 4), K, M, rnd(0, 1), rnd(0, 1), e);
    }
  for (int K : Ks)
    for (int M : Ms) {
      npu_use_q8 = rnd(0, 3) != 0;
      test_bmm({M, K}, {K, rnd(1, 5)});
    }
  npu_use_q8 = true;

  // ---- tensors not word aligned -> copied, still on the NPU ----------------
  printf("== unaligned tensors\n");
  {
    Expect e; e.runs = 1;
    e.copies_a = 0; e.copies_b = 1; test_fc(3, 512, 40, false, true, e, 1, 0, true);
    e.copies_a = 1; e.copies_b = 0; test_fc(3, 512, 40, false, true, e, 0, 2, true);
    e.copies_a = 1; e.copies_b = 1; test_fc(3, 512, 40, false, true, e, 3, 3, true);
    e.runs = 8;   // FFN down shape, filter misaligned: copied one A tile at a time
    e.copies_a = 1; e.copies_b = 0; test_fc(5, 2048, 512, false, true, e, 0, 1, true);
  }

  // ---- N split into chunks --------------------------------------------------
  printf("== N chunks\n");
  {
    // g_Bpad holds 256 KB: K4 = 2048 -> 128 vectors per chunk, 2 chunks x 1 tile
    Expect e; e.runs = 2 * 1; e.copies_a = 1; e.copies_b = 1;
    test_fc(200, 2047, 32, false, true, e, 0, 0, true);
    // RUN: g_C holds 2^18 int32: M = 4096 -> 64 vectors per chunk, 2 chunks x 16 tiles
    npu_use_q8 = false;
    e.runs = 2 * 16; e.copies_a = 0; e.copies_b = 0;
    test_fc(70, 4, 4096, false, true, e, 0, 0, true);
    // RUN_Q8 needs no g_C: one chunk x 16 tiles
    npu_use_q8 = true;
    g_bert_quant = true;
    e.runs = 16;
    test_fc(70, 4, 4096, false, true, e, 0, 0, true);
    g_bert_quant = false;
  }

  // ---- RUN_Q8 limits (NPU_README.md section 12.3), driver called directly ---
  printf("== RUN_Q8 limits\n");
  test_q8_limits(1518500250, -9, -3, -128, 127, true);
  test_q8_limits(1518500250, 0, 0, -128, 127, true);          // shift = 0
  test_q8_limits(1 << 30, -31, 5, -128, 127, true);           // shift = -31
  test_q8_limits(0x7fffffff, -4, 127, -128, 127, true);       // max mult, ofs = 127
  test_q8_limits(0, -4, -128, -128, 127, true);               // mult = 0, ofs = -128
  test_q8_limits(1518500250, -6, 10, -5, -5, true);           // act_min == act_max
  test_q8_limits(1518500250, -6, 10, 0, 127, true);           // ReLU
  test_q8_limits(1518500250, 1, 0, -128, 127, false);         // shift = +1
  test_q8_limits(1518500250, 3, 0, -128, 127, false);
  test_q8_limits(-1518500250, -6, 0, -128, 127, false);       // negative mult
  test_q8_limits(1518500250, -6, 128, -128, 127, false);      // ofs > 127
  test_q8_limits(1518500250, -6, -129, -128, 127, false);     // ofs < -128
  test_q8_limits(1518500250, -6, 0, -129, 127, false);        // act_min < -128
  test_q8_limits(1518500250, -6, 0, -128, 128, false);        // act_max > 127
  test_q8_limits(1518500250, -6, 0, 0, 255, false);           // uint8-like range
  npu_use_q8 = false;
  test_q8_limits(1518500250, -9, -3, -128, 127, false);       // RUN_Q8 switched off
  npu_use_q8 = true;

  // ---- FC written split by heads (fusion.cc FC_HEADS) -------------------------
  printf("== FC split by heads\n");
  {
    const bool bq = g_bert_quant;
    g_bert_quant = true;                       // RUN_Q8-able quantization
    test_fc_heads(125, 512, 512, 64, 0, 0, true);   // BERT Q / K / V
    test_fc_heads(7, 40, 96, 32, 1, 2, true);       // copied A and B (K % 4, unaligned)
    test_fc_heads(9, 64, 384, 128, 0, 0, true);     // H > the A tile: Mc divides H
    test_fc_heads(300, 24, 60, 12, 3, 0, true);     // odd sizes, unaligned input
    test_fc_heads(5, 32, 40, 7, 0, 0, false);       // M % H != 0
    npu_use_q8 = false;
    test_fc_heads(5, 32, 64, 16, 0, 0, false);      // RUN_Q8 off: no head split
    npu_use_q8 = true;
    g_bert_quant = bq;
  }

  // ---- v3 Opt F: FC with the output transposed (fusion.cc, V for probs x V) --
  printf("== FC transposed (v3 Opt F)\n");
  {
    const bool bq = g_bert_quant;
    g_bert_quant = true;
    test_fc_vt(125, 512, 512, 0, 0, true);          // BERT V: V^T [512][128]
    test_fc_vt(125, 512, 512, 0, 0, true, 128);     // input offset extremes
    test_fc_vt(125, 512, 512, 0, 0, true, -127);
    test_fc_vt(7, 40, 96, 5, 0, true);              // weights offset != 0: K * w_off term
    test_fc_vt(9, 64, 384, -127, 0, true, 128);
    test_fc_vt(256, 512, 256, 0, 0, true);          // 256 rows x 4 chunks = the A buffer
    test_fc_vt(1, 4, 1, 0, 0, true);
    test_fc_vt(64, 2048, 512, 0, 0, true);          // K = 2048: 64 x 16 chunks
    test_fc_vt(257, 64, 32, 0, 0, false);           // more than 256 rows
    test_fc_vt(65, 2048, 32, 0, 0, false);          // A buffer: 65 x 16 > 1024 chunks
    test_fc_vt(9, 64, 513, 0, 0, false);            // N > 512 for bias[n]
    test_fc_vt(9, 42, 64, 0, 0, false);             // K % 4 != 0
    test_fc_vt(9, 64, 64, 0, 1, false);             // input not word aligned
    npu_use_vt = false;
    test_fc_vt(125, 512, 512, 0, 0, false);         // switched off
    npu_use_vt = true;
    npu_use_q8 = false;
    test_fc_vt(125, 512, 512, 0, 0, false);         // RUN_Q8 off
    npu_use_q8 = true;
    g_bert_quant = bq;
  }

  // ---- v3 Opt G: SET_PF for the next A tile -----------------------------------
  printf("== A prefetch (v3 Opt G)\n");
  {
    const bool bq = g_bert_quant;
    g_bert_quant = true;
    test_fc_pf(125, 512, 2048, 0, true);            // BERT FFN up: 8 tiles of 256
    test_fc_pf(125, 2048, 512, 0, true);            // FFN down: 8 tiles of 64
    test_fc_pf(125, 512, 512, 64, true);            // Q / K heads: 8 tiles of 64
    test_fc_pf(1, 512, 512, 0, true);               // N = 1
    test_fc_pf(9, 64, 100, 0, true);                // one tile: no SET_PF
    test_fc_pf(9, 64, 600, 0, true);                // 3 tiles, the last one shorter
    npu_use_pf = false;
    test_fc_pf(125, 512, 2048, 0, false);           // switched off
    npu_use_pf = true;
    {
      const uint32_t p0 = npu_stats.bmm.prefetches;
      test_bmm_kn_overlap(8, 125, 64, 125, 0, true, true);   // probs x V^T: 7 SET_PF
      const uint32_t n = npu_stats.bmm.prefetches - p0;
      char msg[96];
      snprintf(msg, sizeof msg, "BMM kn 8 batches y^T: %u prefetches", n);
      report(n == 7, true, msg);
    }
    g_bert_quant = bq;
  }

  // ---- v3 Opt K: the second FC skips the zeros of the first one's ReLU --------
  printf("== FC -> FC, zeros skipped (v3 Opt K)\n");
  {
    test_fc_sp(125, 512, 2048, 512, 90, true);      // BERT FFN
    test_fc_sp(125, 512, 2048, 512, 50, true);
    test_fc_sp(1, 512, 2048, 512, 92, true);
    test_fc_sp(128, 64, 256, 128, 80, true);
    test_fc_sp(9, 64, 768, 300, 70, true);          // last block of 44 outputs
    test_fc_sp(9, 64, 512, 4, 100, true);           // everything zero
    test_fc_sp(125, 512, 2048, 512, 0, false);      // more than 65536 nonzeros
    test_fc_sp(129, 64, 256, 128, 80, false);       // N > 128
    test_fc_sp(9, 64, 300, 128, 80, false);         // M % 256 != 0
    test_fc_sp(9, 64, 512, 130, 80, false);         // D % 4 != 0: not packed
    test_fc_sp(9, 64, 512, 128, 80, false, 1);      // another FC in between
    test_fc_sp(9, 64, 512, 128, 80, false, 2);      // not the recorded tensor
    test_fc_sp(9, 64, 512, 128, 80, false, 3);      // filter not packed
    test_fc_sp(9, 64, 512, 128, 80, false, 4);      // LayerNorm in between
    test_fc_sp(9, 64, 512, 128, 80, false, 0, 127); // input offset not 128
    npu_use_sp = false;
    test_fc_sp(125, 512, 2048, 512, 90, false);     // switched off
    npu_use_sp = true;
    npu_use_q8 = false;
    test_fc_sp(9, 64, 512, 128, 80, false);         // RUN_Q8 off
    npu_use_q8 = true;
    npu_sp_reset();
  }

  // ---- BMM with the second operand [K][C] (attention probs x V) -------------
  printf("== BMM second operand not transposed\n");
  {
    const bool bq = g_bert_quant;
    g_bert_quant = true;
    test_bmm_kn(125, 64, 125, 0, 0, true);    // BERT #31 slice
    test_bmm_kn(9, 33, 40, 1, 3, true);       // K % 4 == 0, unaligned x
    test_bmm_kn(300, 17, 7, 2, 0, true);      // K = 7 (padded to 8), odd sizes
    test_bmm_kn(4, 300, 16, 0, 0, false);     // C > NPU_MAX_M: caller falls back
    test_bmm_kn(125, 64, 125, 0, 0, true, 512);   // BERT #31 head into [125][512]
    test_bmm_kn(7, 20, 30, 1, 2, true, 61);       // odd stride
    test_bmm_kn(5, 20, 30, 0, 0, false, 10);      // ldo < C
    test_bmm_kn_overlap(8, 125, 64, 125, 63488);  // BERT: target starts inside x (the probs)
    test_bmm_kn_overlap(8, 125, 64, 125, 0);      // target == x
    test_bmm_kn_overlap(3, 17, 9, 21, 900);       // covers the end of x and y
    test_bmm_kn_overlap(8, 125, 64, 125, 63488, true);   // BERT with the ATTN hand-off
    test_bmm_kn_overlap(2, 9, 12, 30, 100, true);        // blocked V^T + tail rows
    test_bmm_kn_overlap(8, 125, 64, 125, 63488, true, true);   // v3 Opt F: V^T handed over
    test_bmm_kn_overlap(3, 17, 8, 21, 900, true, true);
    test_bmm_kn_stacked(3, 17, 9, 21);                   // one out_prepare for 3 batches
    test_bmm_kn_stacked(8, 125, 64, 125);
    test_bmm_kn(7, 20, 30, 0, 0, true);           // aligned y: 4x4 blocks + K tail
    npu_use_q8 = false;
    test_bmm_kn(6, 20, 30, 0, 1, true);       // RUN + CPU requantize
    test_bmm_kn(6, 20, 30, 0, 1, false, 64);  // RUN cannot write with a row stride
    npu_use_q8 = true;
    g_bert_quant = bq;
  }

  // ---- fallbacks, still correct ---------------------------------------------
  printf("== fallbacks\n");
  {
    Expect e; e.npu = false; e.runs = 0;
    test_fc(2, 2049, 8, true, true, e, 0, 0, true);   // K > NPU_MAX_K
    test_fc(1, 5000, 3, true, true, e, 0, 0, true);
    test_fc(2, 4, 4097, true, true, e, 0, 0, true);   // M > NPU_MAX_LDC
    test_offset_fallback(-129, 0);
    test_offset_fallback(0, 129);
  }

  npu_print_stats();
  printf("\nhost test: %d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
