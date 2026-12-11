// =============================================================================
// npu_model_test.cc  —  host test of the NPU C model (project/npu_emu.cc)
// =============================================================================
// Masking of K..K4-1, C layout with ldc, every limit on both sides of its
// boundary, worst-case accumulation, READ_CNT phase counters. The C model is
// the golden for the RTL testbench, so it is tested on its own here; the SW
// flow on top of it is tested by host_test.cc.
// RUN_Q8 (Opt 3, NPU_README.md section 12) is checked against TFLM's own
// MultiplyByQuantizedMultiplier: every K % 4, every C byte position, every
// shift, the extremes of each parameter and both sides of every limit.
// Build/run: bash project_tests/run_host_test.sh   (from Platform/sw)
// =============================================================================
#include <cmath>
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
  printf("== READ_CNT\n");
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
// RUN_Q8 (Opt 3)
// ---------------------------------------------------------------------------
struct Q8 {
  uint32_t mult, shift, ofs, act;   // raw rs1/rs2 of SET_QM and SET_QO
};

static Q8 q8_of(int32_t mult, int32_t shift, int32_t ofs, int32_t lo, int32_t hi) {
  return Q8{(uint32_t)mult, (uint32_t)shift, (uint32_t)ofs, npu_qo_rs2(lo, hi)};
}

// TFLM's MultiplyByQuantizedMultiplier; the int32 adds wrap like the hardware
// (done in uint32_t so that UBSan does not flag them).
static int8_t ref_q8(int64_t dot, int32_t bias, const Q8& q) {
  const int32_t x = (int32_t)((uint32_t)(int32_t)dot + (uint32_t)bias);
  const int32_t v = tflite::MultiplyByQuantizedMultiplier(x, (int32_t)q.mult, (int32_t)q.shift);
  int32_t y = (int32_t)((uint32_t)v + q.ofs);
  y = std::max(y, (int32_t)(int16_t)(q.act & 0xFFFFu));
  y = std::min(y, (int32_t)(int16_t)(q.act >> 16));
  return (int8_t)y;
}

static uint32_t run_q8(const void* A, const void* B, void* C, const void* bias, uint32_t M,
                       uint32_t K, uint32_t N, uint32_t ldc, int32_t ao, int32_t bo,
                       const Q8& q) {
  npu_set_a(A); npu_set_b(B); npu_set_c(C);
  npu_emu_set_mk(M, K); npu_emu_set_nl(N, ldc);
  npu_set_ofs(ao, bo);
  npu_emu_set_bias(bias);
  npu_emu_set_qm(q.mult, q.shift);
  npu_emu_set_qo(q.ofs, q.act);
  return npu_run_q8();
}

static int32_t rnd_bias() {
  switch (rnd(0, 15)) {
    case 0:  return INT32_MAX;                  // acc + bias wraps
    case 1:  return INT32_MIN;
    case 2:  return rnd(INT32_MIN, INT32_MAX);
    default: return rnd(-(1 << 20), 1 << 20);
  }
}

// Mostly a scale that spreads the outputs over int8 (|acc| ~ sqrt(K) * 2^14),
// plus the extremes of every parameter.
static Q8 rand_q8(int K) {
  int32_t mult = rnd(1 << 30, 0x7fffffff);
  int32_t shift;
  switch (rnd(0, 7)) {
    case 0: shift = rnd(NPU_Q8_SHIFT_MIN, NPU_Q8_SHIFT_MAX); break;
    case 1: shift = 0; break;
    case 2: shift = -31; break;
    case 3: mult = rnd(0, 3) == 0 ? (rnd(0, 1) ? 0 : 0x7fffffff) : rnd(0, 0x7fffffff);
            shift = rnd(-31, 0); break;
    default: {
      const double s = std::sqrt((double)K) * 16384.0;
      shift = (int32_t)std::floor(std::log2(100.0 / s)) + 1;
      shift = std::max(-31, std::min(0, shift));
    }
  }
  int32_t lo = -128, hi = 127;
  if (rnd(0, 3) == 0) { lo = rnd(-128, 127); hi = rnd(lo, 127); }
  return q8_of(mult, shift, rnd(-128, 127), lo, hi);
}

// Random RUN_Q8: garbage pad bytes, C starting at byte c_lo of a word, and a
// sentinel byte everywhere the NPU must not write (between rows, around C).
static void q8_case(int M, int K, int N, int ldc, int32_t ao, int32_t bo, int c_lo,
                    bool with_bias, const Q8& q) {
  const int K4 = npu_k4(K);
  Buf8 A((size_t)M * K4), B((size_t)N * K4);
  fill_i8(A.p(), (size_t)M * K4);
  fill_i8(B.p(), (size_t)N * K4);
  std::vector<int32_t> bias(M);
  for (auto& x : bias) x = rnd_bias();
  const size_t span = (size_t)(N - 1) * ldc + M;
  const int8_t kSent = 0x5A;
  Buf8 Cb(span + 16);
  memset(Cb.p(), kSent, span + 16);
  int8_t* C = Cb.p() + 4 + c_lo;
  const uint32_t st = run_q8(A.p(), B.p(), C, with_bias ? bias.data() : nullptr, M, K, N, ldc,
                             ao, bo, q);
  bool ok = st == NPU_STATUS_OK;
  for (long i = -4 - c_lo; i < (long)span + 8 && ok; ++i) {
    const int8_t got = C[i];
    if (i >= 0 && i < (long)span && i % ldc < M) {
      const int n = (int)(i / ldc), m = (int)(i % ldc);
      const int64_t dot = ref_dot(A.p() + (size_t)m * K4, B.p() + (size_t)n * K4, K, ao, bo);
      ok = got == ref_q8(dot, with_bias ? bias[m] : 0, q);
    } else {
      ok = got == kSent;
    }
  }
  char msg[200];
  snprintf(msg, sizeof msg, "q8 M=%d K=%d N=%d ldc=%d c_lo=%d bias=%d mult=0x%x shift=%d ofs=%d act=0x%x",
           M, K, N, ldc, c_lo, with_bias, q.mult, (int32_t)q.shift, (int32_t)q.ofs, q.act);
  check(ok, msg);
}

// One RUN_Q8 limit case: expect OK (and correct C) or PARAM_ERR (and C untouched).
// bias_mode: 0 none, 1 aligned, 2 misaligned. misalign: 1 A, 2 B.
static void q8_limit(const char* name, uint32_t M, uint32_t K, uint32_t N, uint32_t ldc,
                     const Q8& q, bool expect_ok, int bias_mode = 1, int misalign = 0) {
  const int Mi = (int)std::min<uint32_t>(std::max<uint32_t>(M, 1), 300);
  const int Ki = (int)std::min<uint32_t>(std::max<uint32_t>(K, 1), 2100);
  const int Ni = (int)std::min<uint32_t>(std::max<uint32_t>(N, 1), 4200);
  const int Li = (int)std::min<uint32_t>(std::max<uint32_t>(ldc, 1), 4200);
  const int K4 = npu_k4(Ki);
  Buf8 A((size_t)Mi * K4 + 8), B((size_t)Ni * K4 + 8);
  fill_i8(A.p(), (size_t)Mi * K4 + 8);
  fill_i8(B.p(), (size_t)Ni * K4 + 8);
  std::vector<int32_t> bias(Mi + 2);
  for (auto& x : bias) x = rnd(-5000, 5000);
  const void* bp = bias_mode == 0 ? nullptr : (const int8_t*)bias.data() + 2 * (bias_mode == 2);
  const int8_t* a = A.p() + (misalign == 1);
  const int8_t* b = B.p() + 2 * (misalign == 2);
  const size_t bytes = (size_t)Ni * std::max(Li, Mi) + 16;
  Buf8 Cb(bytes);
  memset(Cb.p(), 0x5A, bytes);
  int8_t* c = Cb.p() + 3;                      // C never needs to be aligned
  const uint32_t st = run_q8(a, b, c, bp, M, K, N, ldc, 0, 0, q);
  bool ok;
  if (expect_ok) {
    ok = st == NPU_STATUS_OK;
    for (int n = 0; n < Ni && ok; ++n)
      for (int m = 0; m < Mi && ok; ++m) {
        const int64_t dot = ref_dot(a + (size_t)m * K4, b + (size_t)n * K4, Ki, 0, 0);
        int32_t bm = 0;
        if (bp) memcpy(&bm, (const int8_t*)bp + 4 * m, 4);
        ok = c[(size_t)n * ldc + m] == ref_q8(dot, bm, q);
      }
  } else {
    ok = st == NPU_STATUS_PARAM_ERR;
    for (size_t i = 0; i < bytes && ok; ++i) ok = Cb.p()[i] == 0x5A;
  }
  char msg[160];
  snprintf(msg, sizeof msg, "q8 limit %-26s expect %s, got status %lu", name,
           expect_ok ? "OK" : "PARAM_ERR", (unsigned long)st);
  check(ok, msg);
}

static void test_q8() {
  printf("== RUN_Q8 vs TFLM MultiplyByQuantizedMultiplier\n");
  // every K % 4, every C byte offset, ldc > M, with and without bias
  for (int K = 1; K <= 9; ++K)
    for (int c_lo = 0; c_lo < 4; ++c_lo)
      q8_case(rnd(1, 9), K, rnd(1, 5), rnd(9, 14), rnd(-128, 128), rnd(-128, 128), c_lo,
              rnd(0, 1), rand_q8(K));
  // BERT shapes: QK^T rows of 125 bytes (rows start at every byte offset),
  // context, FC tiles inside a wider output
  q8_case(125, 64, 125, 125, 3, -17, 1, false, rand_q8(64));
  q8_case(64, 125, 125, 64, -128, 128, 0, false, rand_q8(125));
  q8_case(128, 512, 7, 2048, 0, 56, 0, true, rand_q8(512));
  q8_case(32, 2048, 3, 512, 0, 128, 2, true, rand_q8(2048));
  q8_case(2, 512, 1, 2, 0, 98, 3, false, rand_q8(512));      // classifier: 2 bytes
  q8_case(256, 256, 2, 256, 1, 1, 3, true, rand_q8(256));
  q8_case(1, 1, 7, 1, 0, 0, 1, true, rand_q8(1));            // ldc = 1: rows share words
  q8_case(3, 5, 9, 3, -7, 9, 2, true, rand_q8(5));
  // random shapes and parameters
  for (int i = 0; i < 300; ++i) {
    const int M = rnd(1, 256);
    const int kmax = std::min(NPU_MAX_K, NPU_A_BUF_BYTES / M / 4 * 4);
    const int K = rnd(1, std::min(kmax, 300));
    q8_case(M, K, rnd(1, 4), M + rnd(0, 9), rnd(-128, 128), rnd(-128, 128), rnd(0, 3),
            rnd(0, 1), rand_q8(K));
  }
  // every shift with a fixed scale-free input, extremes of mult and clamp
  for (int sh = -31; sh <= 0; ++sh) q8_case(17, 40, 3, 21, 5, -6, sh & 3, true, q8_of(0x7fffffff, sh, 0, -128, 127));
  q8_case(9, 33, 4, 9, 128, -128, 1, true, q8_of(0, -5, 17, -128, 127));          // mult = 0
  q8_case(9, 33, 4, 9, 128, -128, 2, true, q8_of(1 << 30, 0, -128, -128, 127));   // shift = 0
  q8_case(9, 33, 4, 9, 128, -128, 3, true, q8_of(1 << 30, -8, 127, 5, 5));        // act_min = act_max
  q8_case(9, 33, 4, 9, -128, 128, 0, true, q8_of(1 << 30, -8, -128, -128, -128));

  // limits, both sides of every boundary that RUN_Q8 adds or changes
  const Q8 ok_q = q8_of(1 << 30, -8, 0, -128, 127);
  q8_limit("ldc=M (bytes)", 5, 4, 3, 5, ok_q, true);
  q8_limit("ldc=M-1", 5, 4, 3, 4, ok_q, false);
  q8_limit("ldc=4096", 5, 4, 2, 4096, ok_q, true);
  q8_limit("ldc=4097", 5, 4, 2, 4097, ok_q, false);
  q8_limit("M=257", 257, 4, 1, 257, ok_q, false);
  q8_limit("M*K4>65536", 33, 2048, 1, 33, ok_q, false);
  q8_limit("no bias", 5, 4, 2, 5, ok_q, true, 0);
  q8_limit("bias misaligned", 5, 4, 2, 5, ok_q, false, 2);
  q8_limit("A misaligned", 5, 4, 2, 5, ok_q, false, 1, 1);
  q8_limit("B misaligned", 5, 4, 2, 5, ok_q, false, 1, 2);
  q8_limit("mult=0", 5, 4, 2, 5, q8_of(0, -8, 0, -128, 127), true);
  q8_limit("mult=0x7fffffff", 5, 4, 2, 5, q8_of(0x7fffffff, -8, 0, -128, 127), true);
  q8_limit("mult=0x80000000", 5, 4, 2, 5, Q8{0x80000000u, (uint32_t)-8, 0, npu_qo_rs2(-128, 127)}, false);
  q8_limit("shift=0", 5, 4, 2, 5, q8_of(1 << 30, 0, 0, -128, 127), true);
  q8_limit("shift=1", 5, 4, 2, 5, q8_of(1 << 30, 1, 0, -128, 127), false);
  q8_limit("shift=-31", 5, 4, 2, 5, q8_of(1 << 30, -31, 0, -128, 127), true);
  q8_limit("shift=-32", 5, 4, 2, 5, q8_of(1 << 30, -32, 0, -128, 127), false);
  q8_limit("shift=0x80000000", 5, 4, 2, 5, Q8{1u << 30, 0x80000000u, 0, npu_qo_rs2(-128, 127)}, false);
  q8_limit("ofs=127", 5, 4, 2, 5, q8_of(1 << 30, -8, 127, -128, 127), true);
  q8_limit("ofs=128", 5, 4, 2, 5, q8_of(1 << 30, -8, 128, -128, 127), false);
  q8_limit("ofs=-128", 5, 4, 2, 5, q8_of(1 << 30, -8, -128, -128, 127), true);
  q8_limit("ofs=-129", 5, 4, 2, 5, q8_of(1 << 30, -8, -129, -128, 127), false);
  q8_limit("ofs=0x100", 5, 4, 2, 5, Q8{1u << 30, (uint32_t)-8, 0x100u, npu_qo_rs2(-128, 127)}, false);
  q8_limit("act_min=-129", 5, 4, 2, 5, q8_of(1 << 30, -8, 0, -129, 127), false);
  q8_limit("act_max=128", 5, 4, 2, 5, q8_of(1 << 30, -8, 0, -128, 128), false);
  q8_limit("act_min>act_max", 5, 4, 2, 5, q8_of(1 << 30, -8, 0, 1, 0), false);
  q8_limit("act_min=act_max", 5, 4, 2, 5, q8_of(1 << 30, -8, 0, -3, -3), true);
  q8_limit("act 0x00800000 (max=128)", 5, 4, 2, 5, Q8{1u << 30, (uint32_t)-8, 0, 0x00800000u}, false);
  q8_limit("act 0x007F0080 (min=128)", 5, 4, 2, 5, Q8{1u << 30, (uint32_t)-8, 0, 0x007F0080u}, false);

  // counters: bias words go to LOAD_A, WRITE_C counts the words each row touches
  {
    const int M = 7, K = 37, N = 5, ldc = 9, c_lo = 3;
    const int K4 = npu_k4(K);
    const uint32_t E = (uint32_t)(K + NPU_EMU_P - 1) / NPU_EMU_P;
    Buf8 A((size_t)M * K4), B((size_t)N * K4), Cb((size_t)N * ldc + 8);
    std::vector<int32_t> bias(M);
    npu_cnt_t t0, t1;
    npu_read_cnts(&t0);
    const uint32_t st = run_q8(A.p(), B.p(), Cb.p() + c_lo, bias.data(), M, K, N, ldc, 0, 0, ok_q);
    npu_read_cnts(&t1);
    const npu_cnt_t d = cnt_delta(t0, t1);
    uint32_t wc = 0;
    for (int n = 0; n < N; ++n) wc += (uint32_t)(((c_lo + n * ldc) & 3) + M + 3) / 4;
    check(st == NPU_STATUS_OK && d.c[NPU_CNT_LOAD_A] == (uint32_t)(M * K4 / 4 + M) &&
              d.c[NPU_CNT_LOAD_B] == (uint32_t)(N * K4 / 4) &&
              d.c[NPU_CNT_COMPUTE] == (uint32_t)(N * M) * E && d.c[NPU_CNT_WRITE_C] == wc,
          "q8 cnt: bias in LOAD_A, WRITE_C = words touched");
    npu_read_cnts(&t0);
    const uint32_t st2 = run_q8(A.p(), B.p(), Cb.p(), bias.data(), M, K, N, ldc, 0, 0,
                                q8_of(1 << 30, 1, 0, -128, 127));
    npu_read_cnts(&t1);
    check(st2 == NPU_STATUS_PARAM_ERR && memcmp(&t0, &t1, sizeof t0) == 0,
          "q8 cnt: PARAM_ERR RUN_Q8 leaves the counters unchanged");
  }
}


int main() {
  test_model();
  test_counters();
  test_q8();
  printf("model test: %d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
