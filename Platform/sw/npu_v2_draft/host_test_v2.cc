// =============================================================================
// host_test_v2.cc  —  host test of the interface v2 C model (DRAFT)
// =============================================================================
// Part 1: the C model itself (masking of K..K4-1, C layout with ldc, every
//         limit on both sides of its boundary, worst-case accumulation,
//         READ_CNT phase counters).
// Part 2: an EXAMPLE software flow on top of v2 (example_fc / example_bmm)
//         against verbatim copies of the TFLM reference loops. It only shows
//         that the v2 semantics are enough for bit-exact FC/BMM; the real
//         npu_api.cc is up to the SW owner. It also prints the C model's
//         ideal phase cycles per BERT-Medium inference.
// Build/run: bash npu_v2_draft/run_host_test_v2.sh   (from Platform/sw)
// =============================================================================
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "tensorflow/lite/kernels/internal/common.h"  // MultiplyByQuantizedMultiplier
#include "npu_cmd_v2.h"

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

static uint32_t run(const void* A, const void* B, void* C, uint32_t M, uint32_t K,
                    uint32_t N, uint32_t ldc, int32_t ao, int32_t bo) {
  npu_set_a(A); npu_set_b(B); npu_set_c(C);
  npu_emu_set_mk(M, K); npu_emu_set_nl(N, ldc);  // full 32-bit values
  npu_set_ofs(ao, bo);
  return npu_run();
}

// Plain reference of the RUN semantics, int64 so it cannot overflow.
static int64_t ref_dot(const int8_t* a, const int8_t* b, int K, int32_t ao, int32_t bo) {
  int64_t s = 0;
  for (int k = 0; k < K; ++k) s += (int64_t)(a[k] + ao) * (b[k] + bo);
  return s;
}

// ---------------------------------------------------------------------------
// Part 1: C model
// ---------------------------------------------------------------------------
// Random RUN with garbage in the pad bytes and a sentinel around every C row.
static void model_case(int M, int K, int N, int ldc, int32_t ao, int32_t bo) {
  const int K4 = npu_k4(K);
  Buf8 A((size_t)M * K4), B((size_t)N * K4);
  fill_i8(A.p(), (size_t)M * K4);   // pad bytes K..K4-1 are random too
  fill_i8(B.p(), (size_t)N * K4);
  const int32_t kSent = 0x5A5A5A5A;
  std::vector<int32_t> C((size_t)N * ldc + 8, kSent);
  const uint32_t st = run(A.p(), B.p(), C.data(), M, K, N, ldc, ao, bo);
  bool ok = st == NPU_STATUS_OK;
  for (int n = 0; n < N && ok; ++n)
    for (int c = 0; c < ldc && ok; ++c) {
      const int32_t got = C[(size_t)n * ldc + c];
      if (c < M) ok = got == (int32_t)ref_dot(A.p() + (size_t)c * K4, B.p() + (size_t)n * K4, K, ao, bo);
      else       ok = got == kSent;   // C words between rows stay untouched
    }
  for (int i = 0; i < 8; ++i) ok = ok && C[(size_t)N * ldc + i] == kSent;
  char msg[128];
  snprintf(msg, sizeof msg, "model M=%d K=%d N=%d ldc=%d ao=%d bo=%d", M, K, N, ldc, ao, bo);
  check(ok, msg);
}

// One limit case: expect OK (and correct C) or PARAM_ERR (and C untouched).
static void limit_case(const char* name, uint32_t M, uint32_t K, uint32_t N, uint32_t ldc,
                       int32_t ao, int32_t bo, bool expect_ok, int misalign = 0) {
  const int Mi = (int)std::min<uint32_t>(M, 300), Ki = (int)std::min<uint32_t>(K, 2100);
  const int Ni = (int)std::min<uint32_t>(N, 4200), Li = (int)std::min<uint32_t>(ldc, 4200);
  const int K4 = npu_k4(std::max(Ki, 1));
  Buf8 A((size_t)std::max(Mi, 1) * K4 + 8), B((size_t)std::max(Ni, 1) * K4 + 8);
  fill_i8(A.p(), (size_t)std::max(Mi, 1) * K4 + 8);
  fill_i8(B.p(), (size_t)std::max(Ni, 1) * K4 + 8);
  const int32_t kSent = 0x5A5A5A5A;
  std::vector<int32_t> C((size_t)std::max(Ni, 1) * std::max(Li, std::max(Mi, 1)) + 8, kSent);
  const int8_t* a = A.p() + (misalign == 1);
  const int8_t* b = B.p() + 2 * (misalign == 2);
  void* c = (int8_t*)C.data() + 3 * (misalign == 3);
  const uint32_t st = run(a, b, c, M, K, N, ldc, ao, bo);
  bool ok;
  if (expect_ok) {
    ok = st == NPU_STATUS_OK;
    for (int n = 0; n < Ni && ok; ++n)
      for (int m = 0; m < Mi && ok; ++m)
        ok = C[(size_t)n * ldc + m] == (int32_t)ref_dot(a + (size_t)m * K4, b + (size_t)n * K4, Ki, ao, bo);
  } else {
    ok = st == NPU_STATUS_PARAM_ERR;
    for (size_t i = 0; i < C.size() && ok; ++i) ok = C[i] == kSent;
  }
  char msg[160];
  snprintf(msg, sizeof msg, "limit %-22s expect %s, got status %lu", name,
           expect_ok ? "OK" : "PARAM_ERR", (unsigned long)st);
  check(ok, msg);
}

static void test_model() {
  printf("== Part 1: C model\n");
  // masking: every K % 4, with garbage pad bytes
  for (int K = 1; K <= 9; ++K) model_case(rnd(1, 9), K, rnd(1, 5), 12, rnd(-128, 128), rnd(-128, 128));
  model_case(125, 125, 64, 125, 3, -17);         // BMM context shape, K4 = 128
  model_case(64, 125, 125, 64, -128, 128);
  // ldc > M: C tile inside a wider matrix
  model_case(7, 64, 5, 300, 0, 11);
  model_case(32, 2048, 3, 512, 0, -5);
  model_case(256, 256, 2, 256, 1, 1);
  // ao != bo with both non-zero (catches swapped offsets)
  model_case(9, 33, 4, 9, 100, -100);

  // worst case accumulation: (-128-128)^2 * 2048 = 2^27
  {
    const int M = 32, K = 2048, N = 2;
    Buf8 A((size_t)M * K), B((size_t)N * K);
    memset(A.p(), 0x80, (size_t)M * K);
    memset(B.p(), 0x80, (size_t)N * K);
    std::vector<int32_t> C((size_t)N * M);
    const uint32_t st = run(A.p(), B.p(), C.data(), M, K, N, M, -128, -128);
    bool ok = st == NPU_STATUS_OK;
    for (int32_t v : C) ok = ok && v == (1 << 27);
    check(ok, "model worst-case sum = 2^27");
  }

  // limits, both sides of every boundary
  limit_case("M=0", 0, 4, 1, 4, 0, 0, false);
  limit_case("M=1", 1, 4, 1, 1, 0, 0, true);
  limit_case("M=256", 256, 4, 1, 256, 0, 0, true);
  limit_case("M=257", 257, 4, 1, 257, 0, 0, false);
  limit_case("M=0x80000001", 0x80000001u, 4, 1, 4, 0, 0, false);
  limit_case("K=0", 1, 0, 1, 1, 0, 0, false);
  limit_case("K=1", 1, 1, 1, 1, 0, 0, true);
  limit_case("K=2048", 32, 2048, 1, 32, 0, 0, true);
  limit_case("K=2049", 1, 2049, 1, 1, 0, 0, false);
  limit_case("K=0x80000004", 1, 0x80000004u, 1, 1, 0, 0, false);
  limit_case("M*K4=65536 (32x2048)", 32, 2048, 1, 32, 0, 0, true);
  limit_case("M*K4>65536 (33x2048)", 33, 2048, 1, 33, 0, 0, false);
  limit_case("M*K4=65536 (128x509)", 128, 509, 1, 128, 0, 0, true);
  limit_case("M*K4>65536 (128x513)", 128, 513, 1, 128, 0, 0, false);
  limit_case("M*K4>65536 (256x257)", 256, 257, 1, 256, 0, 0, false);
  limit_case("N=0", 1, 4, 0, 1, 0, 0, false);
  limit_case("N=4096", 1, 4, 4096, 1, 0, 0, true);
  limit_case("N=4097", 1, 4, 4097, 1, 0, 0, false);
  limit_case("ldc=M-1", 5, 4, 1, 4, 0, 0, false);
  limit_case("ldc=M", 5, 4, 2, 5, 0, 0, true);
  limit_case("ldc=4096", 5, 4, 2, 4096, 0, 0, true);
  limit_case("ldc=4097", 5, 4, 2, 4097, 0, 0, false);
  limit_case("ao=-128", 3, 8, 2, 3, -128, 0, true);
  limit_case("ao=-129", 3, 8, 2, 3, -129, 0, false);
  limit_case("ao=128", 3, 8, 2, 3, 128, 0, true);
  limit_case("ao=129", 3, 8, 2, 3, 129, 0, false);
  limit_case("bo=-129", 3, 8, 2, 3, 0, -129, false);
  limit_case("bo=129", 3, 8, 2, 3, 0, 129, false);
  limit_case("bo=0x7fffffff", 3, 8, 2, 3, 0, 0x7fffffff, false);
  limit_case("A misaligned", 3, 8, 2, 3, 0, 0, false, 1);
  limit_case("B misaligned", 3, 8, 2, 3, 0, 0, false, 2);
  limit_case("C misaligned", 3, 8, 2, 3, 0, 0, false, 3);
}

// READ_CNT: ideal counts per OK RUN, nothing for a rejected RUN, reads have
// no side effect, an unknown index reads 0. Counters are not 0 here (earlier
// RUNs counted), so every check uses deltas.
static npu_cnt_t cnt_delta(const npu_cnt_t& t0, const npu_cnt_t& t1) {
  npu_cnt_t d;
  for (int i = 0; i < NPU_NUM_CNT; ++i) d.c[i] = t1.c[i] - t0.c[i];
  return d;
}

static void cnt_case(int M, int K, int N, int ldc) {
  const int K4 = npu_k4(K);
  const uint32_t E = (uint32_t)(K + NPU_EMU_P - 1) / NPU_EMU_P;
  Buf8 A((size_t)M * K4), B((size_t)N * K4);
  std::vector<int32_t> C((size_t)N * ldc);
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  const uint32_t st = run(A.p(), B.p(), C.data(), M, K, N, ldc, 0, 0);
  npu_read_cnts(&t1);
  const npu_cnt_t d = cnt_delta(t0, t1);
  const bool ok = st == NPU_STATUS_OK && d.c[NPU_CNT_LOAD_A] == (uint32_t)(M * K4 / 4) &&
                  d.c[NPU_CNT_LOAD_B] == (uint32_t)(N * K4 / 4) &&
                  d.c[NPU_CNT_COMPUTE] == (uint32_t)(N * M) * E &&
                  d.c[NPU_CNT_WRITE_C] == (uint32_t)(N * M);
  char msg[128];
  snprintf(msg, sizeof msg, "cnt M=%d K=%d N=%d: %lu %lu %lu %lu", M, K, N,
           (unsigned long)d.c[0], (unsigned long)d.c[1], (unsigned long)d.c[2],
           (unsigned long)d.c[3]);
  check(ok, msg);
}

static void test_counters() {
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  npu_read_cnts(&t1);
  check(memcmp(&t0, &t1, sizeof t0) == 0, "cnt reading twice gives the same values");
  check(t0.c[NPU_CNT_LOAD_A] != 0, "cnt LOAD_A counted the earlier RUNs");

  // every K % 4 and K % P, M != N so LOAD_B, WRITE_C and LOAD_A all differ
  cnt_case(7, 37, 5, 9);
  cnt_case(3, 1, 11, 3);
  cnt_case(13, NPU_EMU_P, 2, 13);
  cnt_case(13, NPU_EMU_P + 1, 2, 20);
  cnt_case(32, 2048, 3, 32);

  // two RUNs add up
  {
    Buf8 A(5 * 12), B(4 * 12);
    std::vector<int32_t> C(4 * 5);
    npu_read_cnts(&t0);
    run(A.p(), B.p(), C.data(), 5, 9, 4, 5, 0, 0);
    run(A.p(), B.p(), C.data(), 5, 9, 4, 5, 0, 0);
    npu_read_cnts(&t1);
    const npu_cnt_t d = cnt_delta(t0, t1);
    const uint32_t E = (9 + NPU_EMU_P - 1) / NPU_EMU_P;
    check(d.c[0] == 2 * 5 * 3 && d.c[1] == 2 * 4 * 3 && d.c[2] == 2 * 4 * 5 * E &&
              d.c[3] == 2 * 4 * 5,
          "cnt two RUNs add up");
  }

  // a rejected RUN changes no counter (K = 0, so no buffer is touched even
  // when a mutant gets the limit check wrong)
  {
    Buf8 A(64), B(64);
    std::vector<int32_t> C(64);
    npu_read_cnts(&t0);
    const uint32_t st = run(A.p(), B.p(), C.data(), 4, 0, 1, 4, 0, 0);
    npu_read_cnts(&t1);
    check(st == NPU_STATUS_PARAM_ERR && memcmp(&t0, &t1, sizeof t0) == 0,
          "cnt PARAM_ERR RUN leaves the counters unchanged");
  }

  // unknown index reads 0, checked on the full 32 bits
  const uint32_t bad_idx[] = {4, 5, 7, 8, 0x80000000u, 0xFFFFFFFFu, 0x100u};
  bool all_zero = true;
  for (uint32_t i : bad_idx) all_zero = all_zero && npu_read_cnt(i) == 0;
  check(all_zero, "cnt unknown index reads 0");
}

// ---------------------------------------------------------------------------
// Part 2: example SW flow on v2 vs. TFLM reference loops
// ---------------------------------------------------------------------------
struct Quant {
  int32_t a_offset, b_offset;   // weights_offset, input_offset
  int32_t output_offset, output_multiplier;
  int output_shift;
  int32_t act_min, act_max;
};

static int g_runs = 0;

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

  // C is the whole [nvec][M] int32 matrix; each RUN fills an M-tile of it.
  std::vector<int32_t> C((size_t)nvec * M);
  int Mc = std::min(M, NPU_MAX_M);
  Mc = std::min(Mc, NPU_A_BUF_BYTES / K4);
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
                         bool expect_npu = true, int byte_off = 0) {
  const Quant q = rand_quant(w_zero);
  Buf8 in((size_t)B * K + 4), w((size_t)M * K + 4);
  int8_t* pin = in.p() + byte_off;   // byte_off != 0: unaligned tensor
  fill_i8(pin, (size_t)B * K);
  fill_i8(w.p(), (size_t)M * K);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd(-60000, 60000);
  std::vector<int8_t> o1((size_t)B * M), o2((size_t)B * M);
  orig_fc(q, B, K, M, pin, w.p(), with_bias ? bias.data() : nullptr, o1.data());
  const int r0 = g_runs;
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  const bool used = example_matrix_times_vectors(w.p(), with_bias ? bias.data() : nullptr, M, K,
                                                 pin, B, o2.data(), q);
  npu_read_cnts(&t1);
  if (!used) orig_fc(q, B, K, M, pin, w.p(), with_bias ? bias.data() : nullptr, o2.data());
  const bool ok = used == expect_npu && o1 == o2;
  char msg[160];
  snprintf(msg, sizeof msg, "FC  in[%d,%d] W[%d,%d] w0=%d bias=%d off=%d (%s, %d RUNs)", B, K,
           M, K, w_zero, with_bias, byte_off, used ? "npu" : "fallback", g_runs - r0);
  check(ok, msg);
  if (ok && (B == 125 || B == 1) && (K == 512 || K == 2048)) printf("  pass: %s\n", msg);
  return cnt_delta(t0, t1);
}

static npu_cnt_t test_bmm(int lhs_rows, int rhs_cols, int K) {
  const Quant q = rand_quant(false);
  Buf8 l((size_t)lhs_rows * K), r((size_t)rhs_cols * K);
  fill_i8(l.p(), (size_t)lhs_rows * K);
  fill_i8(r.p(), (size_t)rhs_cols * K);
  std::vector<int8_t> o1((size_t)lhs_rows * rhs_cols), o2(o1.size());
  orig_bmm(q, lhs_rows, rhs_cols, K, l.p(), r.p(), o1.data());
  const int r0 = g_runs;
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  const bool used = example_matrix_times_vectors(l.p(), nullptr, lhs_rows, K, r.p(), rhs_cols,
                                                 o2.data(), q);
  npu_read_cnts(&t1);
  const bool ok = used && o1 == o2;
  char msg[160];
  snprintf(msg, sizeof msg, "BMM lhs[%d,%d] rhs[%d,%d] (%d RUNs)", lhs_rows, K, rhs_cols, K,
           g_runs - r0);
  check(ok, msg);
  if (ok && rhs_cols == 125) printf("  pass: %s\n", msg);
  return cnt_delta(t0, t1);
}

// Ideal NPU cycles per BERT-Medium inference from the C model counters:
// 8 layers x (Q/K/V/O + FFN up + FFN down) + pooler + classifier, and
// 8 layers x 8 heads of each BMM.
static void print_bert_cycles(const npu_cnt_t& qkvo, const npu_cnt_t& up, const npu_cnt_t& down,
                              const npu_cnt_t& pool, const npu_cnt_t& cls, const npu_cnt_t& sc,
                              const npu_cnt_t& ctx) {
  static const char* name[NPU_NUM_CNT] = {"LOAD_A", "LOAD_B", "COMPUTE", "WRITE_C"};
  uint64_t fc[NPU_NUM_CNT], bmm[NPU_NUM_CNT], fc_sum = 0, bmm_sum = 0;
  for (int i = 0; i < NPU_NUM_CNT; ++i) {
    fc[i] = 8 * (4 * (uint64_t)qkvo.c[i] + up.c[i] + down.c[i]) + pool.c[i] + cls.c[i];
    bmm[i] = 64 * ((uint64_t)sc.c[i] + ctx.c[i]);
    fc_sum += fc[i];
    bmm_sum += bmm[i];
  }
  printf("== Ideal NPU cycles per inference (C model, P = %d, RUN time only):\n", NPU_EMU_P);
  printf("   %-8s %12s %12s\n", "phase", "FC", "BMM");
  for (int i = 0; i < NPU_NUM_CNT; ++i)
    printf("   %-8s %12llu %12llu\n", name[i], (unsigned long long)fc[i],
           (unsigned long long)bmm[i]);
  printf("   %-8s %12llu %12llu\n", "total", (unsigned long long)fc_sum,
         (unsigned long long)bmm_sum);
}

static void test_flow() {
  printf("== Part 2: example SW flow vs TFLM reference loops\n");
  // BERT-Medium shapes (seq 125, hidden 512, FFN 2048, head dim 64)
  const npu_cnt_t qkvo = test_fc(125, 512, 512, true, true);
  const npu_cnt_t up   = test_fc(125, 512, 2048, true, true);
  const npu_cnt_t down = test_fc(125, 2048, 512, true, true);
  const npu_cnt_t pool = test_fc(1, 512, 512, true, true);
  const npu_cnt_t cls  = test_fc(1, 512, 2, true, true);
  const npu_cnt_t sc   = test_bmm(125, 125, 64);   // scores: lhs [125][64], rhs [125][64]
  const npu_cnt_t ctx  = test_bmm(64, 125, 125);   // context: K = 125 -> padded copy
  print_bert_cycles(qkvo, up, down, pool, cls, sc, ctx);
  // edges: K % 4, Mc boundaries, M > 256, ldc tiling, tiny shapes
  const int Ks[] = {1, 2, 3, 4, 5, 127, 128, 255, 256, 257, 509, 512, 513, 1023, 2047, 2048};
  const int Ms[] = {1, 2, 3, 31, 32, 33, 255, 256, 257, 513, 1000};
  for (int K : Ks)
    for (int M : Ms) test_fc(rnd(1, 4), K, M, rnd(0, 1), rnd(0, 1));
  for (int K : Ks)
    for (int M : Ms) test_bmm(M, rnd(1, 5), K);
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
  test_model();
  test_counters();
  test_flow();
  count_bert_runs();
  printf("\n%d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
