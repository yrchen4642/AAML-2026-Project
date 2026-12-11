// =============================================================================
// q8_example_test.cc  —  EXAMPLE SW flow with RUN_Q8 (Opt 3) on the C model
// =============================================================================
// example_matrix_times_vectors() shows how FC/BMM can use RUN_Q8 (bias,
// requantize and int8 write-back in the NPU) and checks it byte for byte
// against verbatim copies of the TFLM reference loops, with RUN + CPU
// requantize as the fallback. It is a reference for project/npu_api.cc, not
// the driver itself (the driver is tested by host_test.cc). It also prints the
// C model's ideal NPU cycles per BERT-Medium inference with RUN_Q8 and with RUN.
// Build/run: bash project_tests/run_host_test.sh   (from Platform/sw)
// =============================================================================
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "tensorflow/lite/kernels/internal/common.h"  // MultiplyByQuantizedMultiplier
#include "npu_cmd.h"

static std::mt19937 rng(2026);
static int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
static void fill_i8(int8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = (int8_t)rnd(-128, 127); }

static int tests = 0, fails = 0;
static void check(bool ok, const char* what) {
  ++tests;
  if (!ok) { ++fails; printf("  FAIL: %s\n", what); }
}

// Word-aligned int8 storage (std::vector<int8_t> gives no alignment guarantee).
struct Buf8 {
  std::vector<int32_t> w;
  explicit Buf8(size_t bytes) : w((bytes + 3) / 4 + 1) {}
  int8_t* p() { return (int8_t*)w.data(); }
};

static npu_cnt_t cnt_delta(const npu_cnt_t& t0, const npu_cnt_t& t1) {
  npu_cnt_t d;
  for (int i = 0; i < NPU_NUM_CNT; ++i) d.c[i] = t1.c[i] - t0.c[i];
  return d;
}

// ---------------------------------------------------------------------------
// Example SW flow vs. TFLM reference loops
// ---------------------------------------------------------------------------
struct Quant {
  int32_t a_offset, b_offset;   // weights_offset, input_offset
  int32_t output_offset, output_multiplier;
  int output_shift;
  int32_t act_min, act_max;
};

static int g_runs = 0;
static int g_q8_runs = 0;
static bool g_use_q8 = true;   // example flow: RUN_Q8 when the quantization allows it

// RUN_Q8 limits (NPU_README.md section 12.3); otherwise RUN + CPU requantize.
static bool q8_ok(const Quant& q) {
  return q.output_multiplier >= 0 && q.output_shift >= NPU_Q8_SHIFT_MIN &&
         q.output_shift <= NPU_Q8_SHIFT_MAX && q.output_offset >= NPU_Q8_OUT_MIN &&
         q.output_offset <= NPU_Q8_OUT_MAX && q.act_min >= NPU_Q8_OUT_MIN &&
         q.act_max <= NPU_Q8_OUT_MAX && q.act_min <= q.act_max;
}

static int8_t requant(int32_t acc, const Quant& q) {
  int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, q.output_multiplier, q.output_shift);
  v += q.output_offset;
  v = std::max(v, q.act_min);
  v = std::min(v, q.act_max);
  return (int8_t)v;
}

// out[v*M + m] = requant( sum_k (A[m][k]+ao)(vec[v][k]+bo) + bias[m] )
// A is [M][K] row-major (stride K), vecs is [nvec][K] (stride K).
// Returns false -> caller runs the reference loops (fallback).
static bool example_matrix_times_vectors(const int8_t* A, const int32_t* bias, int M, int K,
                                         const int8_t* vecs, int nvec, int8_t* out,
                                         const Quant& q) {
  if (K < 1 || K > NPU_MAX_K || M < 1 || M > NPU_MAX_LDC || nvec < 1) return false;
  if (q.a_offset < NPU_OFS_MIN || q.a_offset > NPU_OFS_MAX ||
      q.b_offset < NPU_OFS_MIN || q.b_offset > NPU_OFS_MAX) return false;
  const int K4 = npu_k4(K);

  // Row stride must be K4 and base word aligned; otherwise copy with padding.
  // (FC in BERT: K = 512/2048 -> no copy. BMM context: K = 125 -> copy.)
  const int8_t* a = A;
  const int8_t* b = vecs;
  Buf8 a_pad(0), b_pad(0);
  if (K4 != K || ((uintptr_t)A & 3)) {
    a_pad = Buf8((size_t)M * K4);
    fill_i8(a_pad.p(), (size_t)M * K4);  // pad content must not matter
    for (int m = 0; m < M; ++m) memcpy(a_pad.p() + (size_t)m * K4, A + (size_t)m * K, K);
    a = a_pad.p();
  }
  if (K4 != K || ((uintptr_t)vecs & 3)) {
    b_pad = Buf8((size_t)nvec * K4);
    fill_i8(b_pad.p(), (size_t)nvec * K4);
    for (int v = 0; v < nvec; ++v) memcpy(b_pad.p() + (size_t)v * K4, vecs + (size_t)v * K, K);
    b = b_pad.p();
  }

  int Mc = std::min(M, NPU_MAX_M);
  Mc = std::min(Mc, NPU_A_BUF_BYTES / K4);

  // Opt 3: the NPU writes the int8 output itself. out is [nvec][M], so ldc = M
  // bytes and each tile starts at out + v0*M + m0 (any byte); bias moves with m0.
  // (On hardware: cbo.clean the first and last line of out before the first
  // RUN, cbo.inval the lines fully inside, and cbo.inval all of out at the end.)
  if (g_use_q8 && q8_ok(q)) {
    for (int v0 = 0; v0 < nvec; v0 += NPU_MAX_N) {
      const int nv = std::min(NPU_MAX_N, nvec - v0);
      for (int m0 = 0; m0 < M; m0 += Mc) {
        const int mc = std::min(Mc, M - m0);
        npu_set_a(a + (size_t)m0 * K4);
        npu_set_b(b + (size_t)v0 * K4);
        npu_set_c(out + (size_t)v0 * M + m0);
        npu_set_mk(mc, K);
        npu_set_nl(nv, M);
        npu_set_ofs(q.a_offset, q.b_offset);
        npu_set_bias(bias ? bias + m0 : nullptr);
        npu_set_qm(q.output_multiplier, q.output_shift);
        npu_set_qo(q.output_offset, q.act_min, q.act_max);
        ++g_runs;
        ++g_q8_runs;
        if (npu_run_q8() != NPU_STATUS_OK) return false;
      }
    }
    return true;
  }

  // C is the whole [nvec][M] int32 matrix; each RUN fills an M-tile of it.
  std::vector<int32_t> C((size_t)nvec * M);
  for (int v0 = 0; v0 < nvec; v0 += NPU_MAX_N) {
    const int nv = std::min(NPU_MAX_N, nvec - v0);
    for (int m0 = 0; m0 < M; m0 += Mc) {
      const int mc = std::min(Mc, M - m0);
      npu_set_a(a + (size_t)m0 * K4);
      npu_set_b(b + (size_t)v0 * K4);
      npu_set_c(C.data() + (size_t)v0 * M + m0);
      npu_set_mk(mc, K);
      npu_set_nl(nv, M);
      npu_set_ofs(q.a_offset, q.b_offset);
      ++g_runs;
      if (npu_run() != NPU_STATUS_OK) return false;
    }
  }
  for (int v = 0; v < nvec; ++v)
    for (int m = 0; m < M; ++m)
      out[(size_t)v * M + m] = requant(C[(size_t)v * M + m] + (bias ? bias[m] : 0), q);
  return true;
}

// verbatim reference_integer_ops::FullyConnected inner loops
static void orig_fc(const Quant& q, int B, int K, int M, const int8_t* in, const int8_t* w,
                    const int32_t* bias, int8_t* out) {
  for (int b = 0; b < B; ++b)
    for (int out_c = 0; out_c < M; ++out_c) {
      int32_t acc = 0;
      for (int d = 0; d < K; ++d)
        acc += (w[out_c * K + d] + q.a_offset) * (in[b * K + d] + q.b_offset);
      if (bias) acc += bias[out_c];
      out[out_c + M * b] = requant(acc, q);
    }
}

// verbatim reference_ops::BatchMatMul inner loops, one 2-D slice
static void orig_bmm(const Quant& q, int lhs_rows, int rhs_cols, int K, const int8_t* l,
                     const int8_t* r, int8_t* o) {
  for (int j = 0; j < rhs_cols; ++j)
    for (int i = 0; i < lhs_rows; ++i) {
      int32_t total = 0;
      for (int k = 0; k < K; ++k)
        total += (l[K * i + k] + q.a_offset) * (r[K * j + k] + q.b_offset);
      o[lhs_rows * j + i] = requant(total, q);
    }
}

static Quant rand_quant(bool w_zero) {
  Quant q;
  q.b_offset = rnd(-127, 128);
  q.a_offset = w_zero ? 0 : rnd(-127, 128);
  q.output_offset = rnd(-128, 127);
  q.output_multiplier = rnd(1 << 30, 0x7fffffff);
  q.output_shift = rnd(-14, 1);
  q.act_min = -128;
  q.act_max = 127;
  return q;
}

static npu_cnt_t test_fc(int B, int K, int M, bool w_zero, bool with_bias,
                         bool expect_npu = true, int byte_off = 0, bool bert = false) {
  Quant q = rand_quant(w_zero);
  if (bert) q.output_shift = rnd(-14, -5);
  Buf8 in((size_t)B * K + 4), w((size_t)M * K + 4);
  int8_t* pin = in.p() + byte_off;   // byte_off != 0: unaligned tensor
  fill_i8(pin, (size_t)B * K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-60000, 60000);
  std::vector<int8_t> o1((size_t)B * M), o2((size_t)B * M);
  orig_fc(q, B, K, M, pin, w.p(), with_bias ? bias.data() : nullptr, o1.data());
  const int r0 = g_runs, q0 = g_q8_runs;
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  const bool used = example_matrix_times_vectors(w.p(), with_bias ? bias.data() : nullptr, M, K,
                                                 pin, B, o2.data(), q);
  npu_read_cnts(&t1);
  if (!used) orig_fc(q, B, K, M, pin, w.p(), with_bias ? bias.data() : nullptr, o2.data());
  const bool ok = used == expect_npu && o1 == o2;
  char msg[160];
  snprintf(msg, sizeof msg, "FC  in[%d,%d] W[%d,%d] w0=%d bias=%d off=%d (%s, %d RUNs, %d RUN_Q8)",
           B, K, M, K, w_zero, with_bias, byte_off, used ? "npu" : "fallback", g_runs - r0,
           g_q8_runs - q0);
  check(ok, msg);
  if (ok && (B == 125 || B == 1) && (K == 512 || K == 2048)) printf("  pass: %s\n", msg);
  return cnt_delta(t0, t1);
}

static npu_cnt_t test_bmm(int lhs_rows, int rhs_cols, int K, bool bert = false) {
  Quant q = rand_quant(false);
  if (bert) q.output_shift = rnd(-9, -4);
  Buf8 l((size_t)lhs_rows * K), r((size_t)rhs_cols * K);
  fill_i8(l.p(), (size_t)lhs_rows * K);
  fill_i8(r.p(), (size_t)rhs_cols * K);
  std::vector<int8_t> o1((size_t)lhs_rows * rhs_cols), o2(o1.size());
  orig_bmm(q, lhs_rows, rhs_cols, K, l.p(), r.p(), o1.data());
  const int r0 = g_runs, q0 = g_q8_runs;
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  const bool used = example_matrix_times_vectors(l.p(), nullptr, lhs_rows, K, r.p(), rhs_cols,
                                                 o2.data(), q);
  npu_read_cnts(&t1);
  const bool ok = used && o1 == o2;
  char msg[160];
  snprintf(msg, sizeof msg, "BMM lhs[%d,%d] rhs[%d,%d] (%d RUNs, %d RUN_Q8)", lhs_rows, K,
           rhs_cols, K, g_runs - r0, g_q8_runs - q0);
  check(ok, msg);
  if (ok && rhs_cols == 125) printf("  pass: %s\n", msg);
  return cnt_delta(t0, t1);
}

// Ideal NPU cycles per BERT-Medium inference from the C model counters:
// 8 layers x (Q/K/V/O + FFN up + FFN down) + pooler + classifier, and
// 8 layers x 8 heads of each BMM.
static void print_bert_cycles(const char* what, const npu_cnt_t& qkvo, const npu_cnt_t& up,
                              const npu_cnt_t& down, const npu_cnt_t& pool, const npu_cnt_t& cls,
                              const npu_cnt_t& sc, const npu_cnt_t& ctx) {
  static const char* name[NPU_NUM_CNT] = {"LOAD_A", "LOAD_B", "COMPUTE", "WRITE_C"};
  uint64_t fc[NPU_NUM_CNT], bmm[NPU_NUM_CNT], fc_sum = 0, bmm_sum = 0;
  for (int i = 0; i < NPU_NUM_CNT; ++i) {
    fc[i] = 8 * (4 * (uint64_t)qkvo.c[i] + up.c[i] + down.c[i]) + pool.c[i] + cls.c[i];
    bmm[i] = 64 * ((uint64_t)sc.c[i] + ctx.c[i]);
    fc_sum += fc[i];
    bmm_sum += bmm[i];
  }
  printf("== Ideal NPU cycles per inference, %s (C model, P = %d, RUN time only):\n", what,
         NPU_EMU_P);
  printf("   %-8s %12s %12s\n", "phase", "FC", "BMM");
  for (int i = 0; i < NPU_NUM_CNT; ++i)
    printf("   %-8s %12llu %12llu\n", name[i], (unsigned long long)fc[i],
           (unsigned long long)bmm[i]);
  printf("   %-8s %12llu %12llu\n", "total", (unsigned long long)fc_sum,
         (unsigned long long)bmm_sum);
}

static void test_flow() {
  printf("== RUN_Q8 example SW flow vs TFLM reference loops\n");
  // BERT-Medium shapes (seq 125, hidden 512, FFN 2048, head dim 64), first with
  // RUN_Q8 (Opt 3), then with RUN + CPU requantize (v2)
  for (int pass = 0; pass < 2; ++pass) {
    g_use_q8 = pass == 0;
    const int q0 = g_q8_runs;
    const npu_cnt_t qkvo = test_fc(125, 512, 512, true, true, true, 0, true);
    const npu_cnt_t up   = test_fc(125, 512, 2048, true, true, true, 0, true);
    const npu_cnt_t down = test_fc(125, 2048, 512, true, true, true, 0, true);
    const npu_cnt_t pool = test_fc(1, 512, 512, true, true, true, 0, true);
    const npu_cnt_t cls  = test_fc(1, 512, 2, true, false, true, 0, true);
    const npu_cnt_t sc   = test_bmm(125, 125, 64, true);   // scores: lhs [125][64], rhs [125][64]
    const npu_cnt_t ctx  = test_bmm(64, 125, 125, true);   // context: K = 125 -> padded copy
    check((g_q8_runs > q0) == g_use_q8, g_use_q8 ? "BERT shapes all use RUN_Q8"
                                                 : "BERT shapes use RUN when RUN_Q8 is off");
    print_bert_cycles(g_use_q8 ? "Opt 3 RUN_Q8" : "v2 RUN", qkvo, up, down, pool, cls, sc, ctx);
  }
  // edges: K % 4, Mc boundaries, M > 256, ldc tiling, tiny shapes; RUN_Q8 or
  // RUN at random, and shift = 1 (RUN_Q8 refuses) falls back to RUN
  const int Ks[] = {1, 2, 3, 4, 5, 127, 128, 255, 256, 257, 509, 512, 513, 1023, 2047, 2048};
  const int Ms[] = {1, 2, 3, 31, 32, 33, 255, 256, 257, 513, 1000};
  for (int K : Ks)
    for (int M : Ms) {
      g_use_q8 = rnd(0, 3) != 0;
      test_fc(rnd(1, 4), K, M, rnd(0, 1), rnd(0, 1));
    }
  for (int K : Ks)
    for (int M : Ms) {
      g_use_q8 = rnd(0, 3) != 0;
      test_bmm(M, rnd(1, 5), K);
    }
  g_use_q8 = true;
  // unaligned input tensor -> copied, still on the NPU
  test_fc(3, 512, 40, false, true, true, 1);
  // K beyond NPU_MAX_K -> fallback, still correct
  test_fc(2, 2049, 8, true, true, /*expect_npu=*/false);
  test_fc(2, 5000, 3, true, true, /*expect_npu=*/false);
}

// RUNs per BERT-Medium inference with the same tiling (for the notes).
static void count_bert_runs() {
  auto runs = [](int M, int K) {
    const int K4 = npu_k4(K);
    const int Mc = std::min(std::min(M, NPU_MAX_M), NPU_A_BUF_BYTES / K4);
    return (M + Mc - 1) / Mc;
  };
  const int per_layer = 4 * runs(512, 512) + runs(2048, 512) + runs(512, 2048);
  const int fc = 8 * per_layer + runs(512, 512) + runs(2, 512);
  const int bmm = 64 * (runs(125, 64) + runs(64, 125));
  printf("== RUNs per inference: FC %d (per layer %d) + BMM %d = %d\n", fc, per_layer, bmm,
         fc + bmm);
}


int main() {
  test_flow();
  count_bert_runs();
  printf("q8 example: %d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
