// Host test of the PATCHED TFLM kernels (tflm_patches) running on the NPU C model
// (interface v2), against verbatim copies of the original TFLM reference loops.
// Also checks the driver's tiling (RUN counts, padded copies, N chunks, fallbacks)
// through npu_stats, and prints RUNs and ideal NPU cycles per BERT-Medium inference.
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

static FullyConnectedParams rand_params(bool w_zero) {
  FullyConnectedParams p;
  p.input_offset = rnd(-127, 128);
  p.weights_offset = w_zero ? 0 : rnd(-127, 128);
  p.output_offset = rnd(-128, 127);
  p.output_multiplier = rnd(1 << 30, 0x7fffffff);
  p.output_shift = rnd(-14, 1);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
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
  d.a_copies = b.a_copies - a.a_copies;
  d.b_copies = b.b_copies - a.b_copies;
  d.cycles = d.run_cycles = d.requant_cycles = 0;
  d.clean_lines = d.inval_lines = 0;
  for (int i = 0; i < NPU_NUM_CNT; ++i) d.cnt[i] = b.cnt[i] - a.cnt[i];
  return d;
}

static bool expect_ok(const NpuOpStats& d, const Expect& e) {
  bool ok = d.run_errors == 0;
  ok = ok && (e.npu ? d.fallbacks == 0 && d.calls > 0 : d.fallbacks == d.calls && d.calls > 0);
  if (e.runs >= 0) ok = ok && (int)d.runs == e.runs;
  if (e.copies_a >= 0) ok = ok && (int)d.a_copies == e.copies_a;
  if (e.copies_b >= 0) ok = ok && (int)d.b_copies == e.copies_b;
  return ok;
}

// in_off / w_off: byte offset of the input / filter tensor from a word boundary.
static NpuOpStats test_fc(int B, int K, int M, bool w_zero, bool with_bias, Expect e = Expect(),
                          int in_off = 0, int w_off = 0, bool show = false) {
  FullyConnectedParams p = rand_params(w_zero);
  Buf8 in((size_t)B * K, in_off), w((size_t)M * K, w_off);
  fill_i8(in.p(), (size_t)B * K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M); for (auto& x : bias) x = rnd(-60000, 60000);
  const int di[2] = {B, K}, df[2] = {M, K}, db[1] = {M}, dout[2] = {B, M};
  RuntimeShape is(2, di), fs(2, df), bs(1, db), os(2, dout);
  std::vector<int8_t> o1((size_t)B * M), o2((size_t)B * M);
  orig_fc(p, fs, os, in.p(), w.p(), with_bias ? bias.data() : nullptr, o1.data());
  const NpuOpStats s0 = npu_stats.fc;
  reference_integer_ops::FullyConnected(p, is, in.p(), fs, w.p(), bs,
                                        with_bias ? bias.data() : nullptr, os, o2.data());
  const NpuOpStats d = op_delta(s0, npu_stats.fc);
  const bool ok = o1 == o2 && expect_ok(d, e);
  char msg[200];
  snprintf(msg, sizeof msg, "FC  in[%d,%d]+%d W[%d,%d]+%d w0=%d bias=%d  %s runs=%lu copies=%lu/%lu",
           B, K, in_off, M, K, w_off, w_zero, with_bias, d.fallbacks ? "fallback" : "npu",
           (unsigned long)d.runs, (unsigned long)d.a_copies, (unsigned long)d.b_copies);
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
  std::vector<int8_t> o1(out_n), o2(out_n);
  orig_bmm(p, lshape, l.p(), rshape, r.p(), o1.data());
  const NpuOpStats s0 = npu_stats.bmm;
  const int don[1] = {(int)out_n};
  RuntimeShape oshape(1, don);
  reference_ops::BatchMatMul<int8_t, int32_t>(p, lshape, l.p(), rshape, r.p(), oshape, o2.data());
  const NpuOpStats d = op_delta(s0, npu_stats.bmm);
  const bool ok = o1 == o2 && expect_ok(d, e);
  char msg[200];
  int n = snprintf(msg, sizeof msg, "BMM lhs[");
  for (size_t i = 0; i < ls.size(); ++i) n += snprintf(msg + n, sizeof msg - n, i ? ",%d" : "%d", ls[i]);
  n += snprintf(msg + n, sizeof msg - n, "] rhs[");
  for (size_t i = 0; i < rs.size(); ++i) n += snprintf(msg + n, sizeof msg - n, i ? ",%d" : "%d", rs[i]);
  snprintf(msg + n, sizeof msg - n, "]  %s calls=%lu runs=%lu copies=%lu/%lu",
           d.fallbacks ? "fallback" : "npu", (unsigned long)d.calls, (unsigned long)d.runs,
           (unsigned long)d.a_copies, (unsigned long)d.b_copies);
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

static void print_u64_table(const char* name, uint64_t fc, uint64_t bmm) {
  printf("   %-8s %12llu %12llu\n", name, (unsigned long long)fc, (unsigned long long)bmm);
}

int main(int argc, char** argv) {
  g_verbose = argc > 1 && strcmp(argv[1], "-v") == 0;
  npu_reset_stats();
  test_requant();

  // ---- BERT-Medium (seq 125, hidden 512, 8 heads x 64, FFN 2048) ----------
  // RUNs per call from NPU_README.md section 7.1.
  printf("== BERT-Medium shapes\n");
  Expect qkvo_e; qkvo_e.runs = 4;  qkvo_e.copies_a = 0; qkvo_e.copies_b = 0;
  Expect up_e;   up_e.runs = 16;   up_e.copies_a = 0;   up_e.copies_b = 0;
  Expect down_e; down_e.runs = 16; down_e.copies_a = 0; down_e.copies_b = 0;
  Expect pool_e; pool_e.runs = 4;
  Expect cls_e;  cls_e.runs = 1;
  const NpuOpStats qkvo = test_fc(125, 512, 512, true, true, qkvo_e, 0, 0, true);
  const NpuOpStats up   = test_fc(125, 512, 2048, true, true, up_e, 0, 0, true);
  const NpuOpStats down = test_fc(125, 2048, 512, true, true, down_e, 0, 0, true);
  const NpuOpStats pool = test_fc(1, 512, 512, true, true, pool_e, 0, 0, true);
  const NpuOpStats cls  = test_fc(1, 512, 2, true, true, cls_e, 0, 0, true);
  // BatchMatMul as the reference sees it (after micro batch_matmul.cc swaps and
  // transposes): lhs shape [...,rows,K], rhs shape [...,K,cols] but rhs memory
  // is [cols][K]  (reference reads rhs[accum_depth*j + k]). 8 heads per call.
  Expect sc_e;  sc_e.runs = 8;  sc_e.copies_a = 0; sc_e.copies_b = 0;   // K = 64
  Expect ctx_e; ctx_e.runs = 8; ctx_e.copies_a = 8; ctx_e.copies_b = 8; // K = 125: padded
  const NpuOpStats sc  = test_bmm({1, 8, 125, 64}, {1, 8, 64, 125}, sc_e, true);
  const NpuOpStats ctx = test_bmm({1, 8, 64, 125}, {1, 8, 125, 125}, ctx_e, true);

  // per inference: 8 layers x (4 x QKVO + up + down) + pooler + classifier,
  // and 8 layers of each BMM (8 heads per call)
  {
    const uint64_t fc_runs = 8ull * (4 * qkvo.runs + up.runs + down.runs) + pool.runs + cls.runs;
    const uint64_t bmm_runs = 8ull * (sc.runs + ctx.runs);
    printf("== RUNs per inference: FC %llu + BMM %llu = %llu\n", (unsigned long long)fc_runs,
           (unsigned long long)bmm_runs, (unsigned long long)(fc_runs + bmm_runs));
    report(fc_runs + bmm_runs == 517, false, "RUNs per inference == 517");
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
  }

  // ---- BMM broadcast ------------------------------------------------------
  printf("== BMM broadcast and batch layouts\n");
  test_bmm({8, 125, 125}, {8, 125, 64});
  test_bmm({1, 125, 64}, {8, 64, 125});          // broadcast lhs
  test_bmm({2, 1, 30, 70}, {1, 3, 70, 9});       // broadcast both

  // ---- edges: K % 4, Mc boundaries (Mc = min(256, 65536 / K4)), M > 256 ----
  printf("== tile edges (K x M grid, failures only; -v for all)\n");
  const int Ks[] = {1, 2, 3, 4, 5, 7, 64, 125, 127, 128, 255, 256, 257, 509, 512, 513,
                    1023, 1024, 1025, 2047, 2048};
  const int Ms[] = {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 1000};
  for (int K : Ks)
    for (int M : Ms) {
      const int K4 = (K + 3) & ~3;
      const int Mc = std::min(std::min(M, 256), 65536 / K4);
      Expect e;
      e.runs = (M + Mc - 1) / Mc;
      e.copies_a = e.copies_b = K4 != K;
      test_fc(rnd(1, 4), K, M, rnd(0, 1), rnd(0, 1), e);
    }
  for (int K : Ks)
    for (int M : Ms) test_bmm({M, K}, {K, rnd(1, 5)});

  // ---- tensors not word aligned -> copied, still on the NPU ----------------
  printf("== unaligned tensors\n");
  {
    Expect e; e.runs = 1;
    e.copies_a = 0; e.copies_b = 1; test_fc(3, 512, 40, false, true, e, 1, 0, true);
    e.copies_a = 1; e.copies_b = 0; test_fc(3, 512, 40, false, true, e, 0, 2, true);
    e.copies_a = 1; e.copies_b = 1; test_fc(3, 512, 40, false, true, e, 3, 3, true);
    e.runs = 16;  // FFN down shape, filter misaligned: copied one A tile at a time
    e.copies_a = 1; e.copies_b = 0; test_fc(5, 2048, 512, false, true, e, 0, 1, true);
  }

  // ---- N split into chunks --------------------------------------------------
  printf("== N chunks\n");
  {
    // g_Bpad holds 256 KB: K4 = 2048 -> 128 vectors per chunk, 2 chunks x 1 tile
    Expect e; e.runs = 2 * 1; e.copies_a = 1; e.copies_b = 1;
    test_fc(200, 2047, 32, false, true, e, 0, 0, true);
    // g_C holds 2^18 int32: M = 4096 -> 64 vectors per chunk, 2 chunks x 16 tiles
    e.runs = 2 * 16; e.copies_a = 0; e.copies_b = 0;
    test_fc(70, 4, 4096, false, true, e, 0, 0, true);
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
