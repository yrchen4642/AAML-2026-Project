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
// LayerNorm (Opt 5, NPU_README.md section 14) is checked against TFLM's own
// int8 kernels (AddFunc, MulElementwise, SubElementwise, and
// squared_difference.cc's SquaredDifference copied verbatim): the row sums
// after pass 1 and 2 and every output byte, BERT's real parameters, random
// parameters and shapes, and both sides of every limit.
// v3 Opt G SET_PF (NPU_README.md section 23): hit only when the A address, M
// and K all match, a hit reads the copy (LOAD_A = 0), the copy is dropped by
// any RUN that passes its checks, PARAM_ERR keeps it but uses up SET_PF, and
// every prefetch limit on both sides.
// v3 Opt K SP_CAP / RUN_SP (NPU_README.md section 27): RUN_SP on the recorded
// list against a full sum over the tensor the RUN_Q8s wrote, its counts, and
// everything that has to drop the list or be refused.
// Build/run: bash project_tests/run_host_test.sh   (from Platform/sw)
// =============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "tensorflow/lite/kernels/internal/common.h"  // MultiplyByQuantizedMultiplier
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"   // TfLiteRound
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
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
  limit_case("chunks=1024 (64x2048)", 64, 2048, 1, 64, 0, 0, true);
  limit_case("chunks=1040 (65x2048)", 65, 2048, 1, 65, 0, 0, false);
  limit_case("chunks=1024 (256x512)", 256, 512, 1, 256, 0, 0, true);
  limit_case("chunks=1280 (256x513)", 256, 513, 1, 256, 0, 0, false);
  limit_case("chunks=1020 (204x640)", 204, 640, 1, 204, 0, 0, true);
  limit_case("chunks=1025, M*K4<128K (205x513)", 205, 513, 1, 205, 0, 0, false);
  limit_case("chunks=1024 (128x1024)", 128, 1024, 1, 128, 0, 0, true);
  limit_case("chunks=1032 (129x1024)", 129, 1024, 1, 129, 0, 0, false);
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
                       const Q8& q, uint32_t bias_rs2 = NPU_BIAS_ROW) {
  npu_set_a(A); npu_set_b(B); npu_set_c(C);
  npu_emu_set_mk(M, K); npu_emu_set_nl(N, ldc);
  npu_set_ofs(ao, bo);
  npu_emu_set_bias(bias, bias_rs2);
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
// bias_vec: bias[n] (v3 Opt F) instead of bias[m].
static void q8_case(int M, int K, int N, int ldc, int32_t ao, int32_t bo, int c_lo,
                    bool with_bias, const Q8& q, bool bias_vec = false) {
  const int K4 = npu_k4(K);
  Buf8 A((size_t)M * K4), B((size_t)N * K4);
  fill_i8(A.p(), (size_t)M * K4);
  fill_i8(B.p(), (size_t)N * K4);
  std::vector<int32_t> bias(bias_vec ? N : M);
  for (auto& x : bias) x = rnd_bias();
  const size_t span = (size_t)(N - 1) * ldc + M;
  const int8_t kSent = 0x5A;
  Buf8 Cb(span + 16);
  memset(Cb.p(), kSent, span + 16);
  int8_t* C = Cb.p() + 4 + c_lo;
  const uint32_t st = run_q8(A.p(), B.p(), C, with_bias ? bias.data() : nullptr, M, K, N, ldc,
                             ao, bo, q, bias_vec ? NPU_BIAS_VEC : NPU_BIAS_ROW);
  bool ok = st == NPU_STATUS_OK;
  for (long i = -4 - c_lo; i < (long)span + 8 && ok; ++i) {
    const int8_t got = C[i];
    if (i >= 0 && i < (long)span && i % ldc < M) {
      const int n = (int)(i / ldc), m = (int)(i % ldc);
      const int64_t dot = ref_dot(A.p() + (size_t)m * K4, B.p() + (size_t)n * K4, K, ao, bo);
      ok = got == ref_q8(dot, with_bias ? bias[bias_vec ? n : m] : 0, q);
    } else {
      ok = got == kSent;
    }
  }
  char msg[200];
  snprintf(msg, sizeof msg, "q8 M=%d K=%d N=%d ldc=%d c_lo=%d bias=%d%s mult=0x%x shift=%d ofs=%d act=0x%x",
           M, K, N, ldc, c_lo, with_bias, bias_vec ? "[n]" : "", q.mult, (int32_t)q.shift,
           (int32_t)q.ofs, q.act);
  check(ok, msg);
}

// One RUN_Q8 limit case: expect OK (and correct C) or PARAM_ERR (and C untouched).
// bias_mode: 0 none, 1 aligned, 2 misaligned. misalign: 1 A, 2 B. bias_rs2: SET_BIAS rs2.
static void q8_limit(const char* name, uint32_t M, uint32_t K, uint32_t N, uint32_t ldc,
                     const Q8& q, bool expect_ok, int bias_mode = 1, int misalign = 0,
                     uint32_t bias_rs2 = NPU_BIAS_ROW) {
  const int Mi = (int)std::min<uint32_t>(std::max<uint32_t>(M, 1), 300);
  const int Ki = (int)std::min<uint32_t>(std::max<uint32_t>(K, 1), 2100);
  const int Ni = (int)std::min<uint32_t>(std::max<uint32_t>(N, 1), 4200);
  const int Li = (int)std::min<uint32_t>(std::max<uint32_t>(ldc, 1), 4200);
  const int K4 = npu_k4(Ki);
  Buf8 A((size_t)Mi * K4 + 8), B((size_t)Ni * K4 + 8);
  fill_i8(A.p(), (size_t)Mi * K4 + 8);
  fill_i8(B.p(), (size_t)Ni * K4 + 8);
  std::vector<int32_t> bias(std::max(Mi, Ni) + 2);
  for (auto& x : bias) x = rnd(-5000, 5000);
  const void* bp = bias_mode == 0 ? nullptr : (const int8_t*)bias.data() + 2 * (bias_mode == 2);
  const int8_t* a = A.p() + (misalign == 1);
  const int8_t* b = B.p() + 2 * (misalign == 2);
  const size_t bytes = (size_t)Ni * std::max(Li, Mi) + 16;
  Buf8 Cb(bytes);
  memset(Cb.p(), 0x5A, bytes);
  int8_t* c = Cb.p() + 3;                      // C never needs to be aligned
  const uint32_t st = run_q8(a, b, c, bp, M, K, N, ldc, 0, 0, q, bias_rs2);
  bool ok;
  if (expect_ok) {
    ok = st == NPU_STATUS_OK;
    for (int n = 0; n < Ni && ok; ++n)
      for (int m = 0; m < Mi && ok; ++m) {
        const int64_t dot = ref_dot(a + (size_t)m * K4, b + (size_t)n * K4, Ki, 0, 0);
        int32_t bm = 0;
        if (bp) memcpy(&bm, (const int8_t*)bp + 4 * (bias_rs2 == NPU_BIAS_VEC ? n : m), 4);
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
    const int kmax = std::min(NPU_MAX_K, NPU_A_BUF_CHUNKS / M * 128);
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
  // v3 Opt F: bias[n]. The V FC with A = tokens, B = weight rows (V^T out,
  // rows 128 bytes apart), and random shapes with N up to 512
  q8_case(125, 512, 512, 128, 0, 0, 0, true, rand_q8(512), true);
  q8_case(125, 512, 64, 128, 0, 0, 0, true, rand_q8(512), true);
  q8_case(1, 1, 512, 1, 0, 0, 1, true, rand_q8(1), true);
  for (int i = 0; i < 100; ++i) {
    const int M = rnd(1, 256);
    const int kmax = std::min(NPU_MAX_K, NPU_A_BUF_CHUNKS / M * 128);
    const int K = rnd(1, std::min(kmax, 200));
    const int N = rnd(0, 3) == 0 ? rnd(400, NPU_BIAS_VEC_MAX_N) : rnd(1, 9);
    q8_case(M, K, N, M + rnd(0, 9), rnd(-128, 128), rnd(-128, 128), rnd(0, 3), rnd(0, 3) != 0,
            rand_q8(K), true);
  }

  // limits, both sides of every boundary that RUN_Q8 adds or changes
  const Q8 ok_q = q8_of(1 << 30, -8, 0, -128, 127);
  q8_limit("ldc=M (bytes)", 5, 4, 3, 5, ok_q, true);
  q8_limit("ldc=M-1", 5, 4, 3, 4, ok_q, false);
  q8_limit("ldc=4096", 5, 4, 2, 4096, ok_q, true);
  q8_limit("ldc=4097", 5, 4, 2, 4097, ok_q, false);
  q8_limit("M=257", 257, 4, 1, 257, ok_q, false);
  q8_limit("chunks=1024", 64, 2048, 1, 64, ok_q, true);
  q8_limit("chunks>1024", 65, 2048, 1, 65, ok_q, false);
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
  q8_limit("bias[n] N=512", 5, 4, 512, 5, ok_q, true, 1, 0, NPU_BIAS_VEC);
  q8_limit("bias[n] N=513", 5, 4, 513, 5, ok_q, false, 1, 0, NPU_BIAS_VEC);
  q8_limit("no bias, rs2=1, N=512", 5, 4, 512, 5, ok_q, true, 0, 0, NPU_BIAS_VEC);
  q8_limit("no bias, rs2=1, N=513", 5, 4, 513, 5, ok_q, false, 0, 0, NPU_BIAS_VEC);
  q8_limit("bias[m] N=4096", 5, 4, 4096, 5, ok_q, true, 1, 0, NPU_BIAS_ROW);
  q8_limit("bias rs2=2", 5, 4, 2, 5, ok_q, false, 1, 0, 2);
  q8_limit("bias rs2=0x80000001", 5, 4, 2, 5, ok_q, false, 1, 0, 0x80000001u);
  q8_limit("no bias, rs2=3", 5, 4, 2, 5, ok_q, false, 0, 0, 3);
  q8_limit("bias[n] misaligned", 5, 4, 2, 5, ok_q, false, 2, 0, NPU_BIAS_VEC);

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
    std::vector<int32_t> bias_n(N);
    npu_read_cnts(&t0);
    const uint32_t st3 = run_q8(A.p(), B.p(), Cb.p() + c_lo, bias_n.data(), M, K, N, ldc, 0, 0,
                                ok_q, NPU_BIAS_VEC);
    npu_read_cnts(&t1);
    const npu_cnt_t d3 = cnt_delta(t0, t1);
    check(st3 == NPU_STATUS_OK && d3.c[NPU_CNT_LOAD_A] == (uint32_t)(M * K4 / 4 + N),
          "q8 cnt: bias[n] reads N words in LOAD_A");
  }
}


// ---------------------------------------------------------------------------
// Opt 5: LayerNorm
// ---------------------------------------------------------------------------
// One op's parameters in NPU_LN_F_* order:
//   in1_ofs, in2_ofs, out_ofs, in1_mult, in1_shift, in2_mult, in2_shift, out_mult, out_shift
struct LnOp {
  int32_t f[NPU_LN_NUM_FIELDS];
};
struct LnCfg {
  LnOp op[NPU_LN_NUM_OPS];
};

// BERT's residual ADD #35 + LayerNorm #36-#45 (layer 1 after attention),
// computed from bert_medium_int8.tflite like TFLM's Prepare does.
static const LnCfg kBertLn = {{
    {{54, 56, -54, 1073741824, 0, 1795983735, -1, 1073741824, -18}},     // ADD
    {{54, -11, -128, 1073741824, 0, 2020745576, -9, 2129629777, -19}},   // SQD
    {{128, 128, -128, 0, 0, 0, 0, 1077952482, -7}},                      // MUL_A
    {{54, 128, -85, 0, 0, 0, 0, 1390209304, -7}},                        // MUL_B
    {{-11, 128, -48, 0, 0, 0, 0, 1715416755, -12}},                      // MUL_C
    {{48, 48, -48, 2075160691, -1, 1073741824, 0, 1073741824, -18}},     // SUB
    {{85, 48, -85, 1073741824, 0, 1637654111, -4, 1073741824, -18}},     // ADD_E
}};

static tflite::ArithmeticParams tf_params(const LnOp& o, int left_shift) {
  tflite::ArithmeticParams p;
  memset(&p, 0, sizeof(p));
  p.input1_offset = o.f[NPU_LN_F_IN1_OFS];
  p.input2_offset = o.f[NPU_LN_F_IN2_OFS];
  p.output_offset = o.f[NPU_LN_F_OUT_OFS];
  p.input1_multiplier = o.f[NPU_LN_F_IN1_MULT];
  p.input1_shift = o.f[NPU_LN_F_IN1_SHIFT];
  p.input2_multiplier = o.f[NPU_LN_F_IN2_MULT];
  p.input2_shift = o.f[NPU_LN_F_IN2_SHIFT];
  p.output_multiplier = o.f[NPU_LN_F_OUT_MULT];
  p.output_shift = o.f[NPU_LN_F_OUT_SHIFT];
  p.left_shift = left_shift;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  return p;
}

static int8_t tf_add(const LnOp& o, int8_t a, int8_t b) {
  return tflite::reference_integer_ops::AddFunc(a, b, tf_params(o, 20));
}
static int8_t tf_mul(const LnOp& o, int8_t a, int8_t b) {
  int8_t out;
  tflite::reference_integer_ops::MulElementwise(1, tf_params(o, 0), &a, &b, &out);
  return out;
}
static int8_t tf_sub(const LnOp& o, int8_t a, int8_t b) {
  int8_t out;
  tflite::reference_ops::SubElementwise(1, tf_params(o, 20), &a, &b, &out);
  return out;
}
// tensorflow/lite/micro/kernels/squared_difference.cc, SquaredDifference (not in a header).
static int8_t tf_sqd(const LnOp& o, int8_t x, int8_t y) {
  const tflite::ArithmeticParams params = tf_params(o, 7);
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                                 squared_raw_diff, params.output_multiplier, params.output_shift) +
                             params.output_offset;
  const int32_t clamped_output = std::min(params.quantized_activation_max,
                                          std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

static void ln_send_cfg(const LnCfg& cfg) {
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) npu_ln_set(NPU_LN_Q(op, f), cfg.op[op].f[f]);
}

static int32_t rnd_mult() {
  switch (rnd(0, 9)) {
    case 0: return 0;
    case 1: return 0x7FFFFFFF;
    case 2: return 1 << 30;
    default: return rnd(1 << 30, 0x7FFFFFFF);
  }
}
static int32_t rnd_in_ofs() {
  switch (rnd(0, 7)) {
    case 0: return -128;
    case 1: return 128;
    default: return rnd(-128, 128);
  }
}
static int32_t rnd_out_ofs() {
  switch (rnd(0, 7)) {
    case 0: return -128;
    case 1: return 127;
    default: return rnd(-128, 127);
  }
}

// Random parameters within TFLM's own ranges. Input multipliers of
// SQUARED_DIFFERENCE stay below 0.5 (shift <= -1), as TFLM's Prepare makes
// them, so (s1 - s2)^2 cannot overflow int32 in the reference.
static LnCfg rand_cfg() {
  LnCfg c;
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op) {
    int32_t* f = c.op[op].f;
    f[NPU_LN_F_IN1_OFS] = rnd_in_ofs();
    f[NPU_LN_F_IN2_OFS] = rnd_in_ofs();
    f[NPU_LN_F_OUT_OFS] = rnd_out_ofs();
    const int in_max = op == NPU_LN_OP_SQD ? -1 : 0;
    f[NPU_LN_F_IN1_MULT] = rnd_mult();
    f[NPU_LN_F_IN1_SHIFT] = rnd(-12, in_max);
    f[NPU_LN_F_IN2_MULT] = rnd_mult();
    f[NPU_LN_F_IN2_SHIFT] = rnd(-12, in_max);
    f[NPU_LN_F_OUT_MULT] = rnd_mult();
    const int r = rnd(0, 9);
    f[NPU_LN_F_OUT_SHIFT] = r == 0 ? 0 : (r == 1 ? -31 : rnd(-20, -1));
  }
  return c;
}

// One LayerNorm: pass 1, 2, 3 with the row sums and every output byte checked.
// means: 0 = from the pass 1 sums (like the CPU would), 1 = random.
static void ln_case(const char* name, const LnCfg& cfg, int R, int C, bool add, int means) {
  const int N = R * C;
  Buf8 in1(N), in2(N), gamma(C), beta(C), out(N + 8);
  fill_i8(in1.p(), N);
  fill_i8(in2.p(), N);
  fill_i8(gamma.p(), C);
  fill_i8(beta.p(), C);
  fill_i8(out.p(), N + 8);
  std::vector<int8_t> guard(out.p() + N, out.p() + N + 8);

  npu_ln_set_ptr(NPU_LN_IN1, in1.p());
  npu_ln_set_ptr(NPU_LN_IN2, in2.p());
  npu_ln_set_ptr(NPU_LN_OUT, out.p());
  npu_ln_set_ptr(NPU_LN_GAMMA, gamma.p());
  npu_ln_set_ptr(NPU_LN_BETA, beta.p());
  npu_ln_set(NPU_LN_ROWS, R);
  npu_ln_set(NPU_LN_COLS, C);
  npu_ln_set(NPU_LN_FLAGS, add ? 1 : 0);
  ln_send_cfg(cfg);

  char what[160];
  std::vector<int8_t> x(N), mean(R), rs(R);
  bool ok = npu_ln_run(1) == NPU_STATUS_OK;
  for (int r = 0; r < R; ++r) {
    int32_t sum = 0;
    for (int c = 0; c < C; ++c) {
      const int e = r * C + c;
      x[e] = add ? tf_add(cfg.op[NPU_LN_OP_ADD], in1.p()[e], in2.p()[e]) : in1.p()[e];
      sum += x[e];
    }
    ok = ok && npu_ln_rd_sum(r) == sum;
    const int32_t m = (int32_t)std::lround((double)sum / C);
    mean[r] = (int8_t)(means == 0 ? std::min(127, std::max(-128, m)) : rnd(-128, 127));
    npu_ln_set_mean(r, mean[r]);
  }
  snprintf(what, sizeof(what), "LN %s R=%d C=%d add=%d: pass 1 sums", name, R, C, add);
  check(ok, what);

  ok = npu_ln_run(2) == NPU_STATUS_OK;
  for (int r = 0; r < R; ++r) {
    int32_t sum = 0;
    for (int c = 0; c < C; ++c) sum += tf_sqd(cfg.op[NPU_LN_OP_SQD], x[r * C + c], mean[r]);
    ok = ok && npu_ln_rd_sum(r) == sum;
    rs[r] = (int8_t)rnd(-128, 127);
    npu_ln_set_rs(r, rs[r]);
  }
  snprintf(what, sizeof(what), "LN %s R=%d C=%d add=%d: pass 2 sums", name, R, C, add);
  check(ok, what);

  ok = npu_ln_run(3) == NPU_STATUS_OK;
  int bad = 0;
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      const int e = r * C + c;
      const int8_t m12 = tf_mul(cfg.op[NPU_LN_OP_MUL_A], rs[r], gamma.p()[c]);
      const int8_t m13 = tf_mul(cfg.op[NPU_LN_OP_MUL_B], x[e], m12);
      const int8_t m14 = tf_mul(cfg.op[NPU_LN_OP_MUL_C], mean[r], m12);
      const int8_t s15 = tf_sub(cfg.op[NPU_LN_OP_SUB], beta.p()[c], m14);
      const int8_t o = tf_add(cfg.op[NPU_LN_OP_ADD_E], m13, s15);
      if (out.p()[e] != o) ++bad;
    }
  }
  ok = ok && bad == 0 && std::equal(guard.begin(), guard.end(), out.p() + N);
  snprintf(what, sizeof(what), "LN %s R=%d C=%d add=%d: pass 3 output (%d bytes differ)", name, R,
           C, add, bad);
  check(ok, what);
}

// A good configuration (R = 2, C = 8) plus one change; every pass must be
// rejected without touching memory or S, and fixing the value must work again.
// The buffers hold the largest accepted change (R = 128 with C = 4, or C = 512).
const int kLnLimBytes = 1024;
static Buf8 g_ln_in1(kLnLimBytes), g_ln_in2(kLnLimBytes), g_ln_g(kLnLimBytes), g_ln_b(kLnLimBytes),
    g_ln_out(kLnLimBytes);

static void ln_good_cfg() {
  npu_ln_set_ptr(NPU_LN_IN1, g_ln_in1.p());
  npu_ln_set_ptr(NPU_LN_IN2, g_ln_in2.p());
  npu_ln_set_ptr(NPU_LN_OUT, g_ln_out.p());
  npu_ln_set_ptr(NPU_LN_GAMMA, g_ln_g.p());
  npu_ln_set_ptr(NPU_LN_BETA, g_ln_b.p());
  npu_ln_set(NPU_LN_ROWS, 2);
  npu_ln_set(NPU_LN_COLS, 8);
  npu_ln_set(NPU_LN_FLAGS, 1);
  ln_send_cfg(kBertLn);
}

static void ln_expect(bool good, const char* what) {
  char msg[160];
  int8_t before[kLnLimBytes];
  memcpy(before, g_ln_out.p(), sizeof(before));
  const int32_t s0 = npu_ln_rd_sum(0);
  bool ok = true;
  for (int pass = 1; pass <= 3; ++pass) {
    const uint32_t st = npu_ln_run(pass);
    ok = ok && st == (good ? NPU_STATUS_OK : NPU_STATUS_PARAM_ERR);
  }
  if (!good) ok = ok && memcmp(before, g_ln_out.p(), sizeof(before)) == 0 && npu_ln_rd_sum(0) == s0;
  snprintf(msg, sizeof(msg), "LN limit: %s -> %s", what, good ? "accepted" : "rejected");
  check(ok, msg);
}

static void ln_field(int op, int field, int32_t v, bool good, const char* what) {
  char msg[160];
  ln_good_cfg();
  npu_ln_set(NPU_LN_Q(op, field), v);
  snprintf(msg, sizeof(msg), "op %d field %d = %ld (%s)", op, field, (long)v, what);
  ln_expect(good, msg);
}

static void test_ln() {
  printf("== LayerNorm vs TFLM AddFunc / MulElementwise / SubElementwise / SquaredDifference\n");
  fill_i8(g_ln_in1.p(), kLnLimBytes);
  fill_i8(g_ln_in2.p(), kLnLimBytes);
  fill_i8(g_ln_g.p(), kLnLimBytes);
  fill_i8(g_ln_b.p(), kLnLimBytes);

  // BERT's shape and parameters, with and without the residual ADD
  ln_case("BERT", kBertLn, 125, 512, true, 0);
  ln_case("BERT", kBertLn, 125, 512, false, 0);
  ln_case("BERT rows=1", kBertLn, 1, 512, true, 0);
  ln_case("BERT max", kBertLn, 128, 512, true, 1);
  // random parameters and shapes
  for (int i = 0; i < 120; ++i) {
    const int R = rnd(0, 3) == 0 ? rnd(1, 4) : rnd(1, 128);
    const int C = 4 * (rnd(0, 3) == 0 ? rnd(1, 4) : rnd(1, 128));
    ln_case("random", rand_cfg(), R, C, rnd(0, 3) != 0, rnd(0, 1));
  }

  // limits
  ln_good_cfg();
  ln_expect(true, "good configuration");
  const struct { uint32_t idx, v; bool good; const char* what; } base[] = {
      {NPU_LN_ROWS, 0, false, "R = 0"},
      {NPU_LN_ROWS, 1, true, "R = 1"},
      {NPU_LN_ROWS, 128, true, "R = 128"},
      {NPU_LN_ROWS, 129, false, "R = 129"},
      {NPU_LN_ROWS, 0x80000001u, false, "R = 2^31 + 1"},
      {NPU_LN_COLS, 0, false, "C = 0"},
      {NPU_LN_COLS, 3, false, "C = 3"},
      {NPU_LN_COLS, 4, true, "C = 4"},
      {NPU_LN_COLS, 5, false, "C = 5"},
      {NPU_LN_COLS, 6, false, "C = 6"},
      {NPU_LN_COLS, 512, true, "C = 512"},
      {NPU_LN_COLS, 516, false, "C = 516"},
      {NPU_LN_COLS, 0x80000008u, false, "C = 2^31 + 8"},
      {8, 0, true, "index 8 (v3 Opt I K_LO) not checked"},
      {15, 0xFFFFFFFFu, true, "index 15 (v3 Opt I B_HI) not checked"},
      {NPU_LN_Q(0, 9), 0xFFFFFFFFu, true, "field 9 ignored"},
      {NPU_LN_Q(0, 15), 0xFFFFFFFFu, true, "field 15 ignored"},
      {128, 0xFFFFFFFFu, true, "index 128 ignored"},
      {0xFFFFFFFFu, 0xFFFFFFFFu, true, "index 2^32 - 1 ignored"},
  };
  for (const auto& b : base) {
    ln_good_cfg();
    if (b.idx == NPU_LN_ROWS) npu_ln_set(NPU_LN_COLS, 4);   // R = 128: 512 bytes
    npu_ln_set(b.idx, (int32_t)b.v);
    ln_expect(b.good, b.what);
  }
  const struct { int lo; const char* what; } addr[] = {
      {NPU_LN_IN1, "in1"}, {NPU_LN_OUT, "out"}, {NPU_LN_GAMMA, "gamma"}, {NPU_LN_BETA, "beta"}};
  Buf8 scratch(64);
  for (const auto& a : addr) {
    for (int lo = 1; lo < 4; ++lo) {
      char msg[80];
      ln_good_cfg();
      npu_ln_set_ptr(a.lo, scratch.p() + lo);
      snprintf(msg, sizeof(msg), "%s address + %d", a.what, lo);
      ln_expect(false, msg);
    }
  }
  ln_good_cfg();
  npu_ln_set_ptr(NPU_LN_IN2, scratch.p() + 2);
  ln_expect(false, "in2 address + 2 with ADD");
  npu_ln_set(NPU_LN_FLAGS, 0);
  ln_expect(true, "in2 address + 2 without ADD");

  for (int op = 0; op < NPU_LN_NUM_OPS; ++op) {
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) {
      if (f == NPU_LN_F_IN1_OFS || f == NPU_LN_F_IN2_OFS) {
        ln_field(op, f, -129, false, "in offset");
        ln_field(op, f, -128, true, "in offset");
        ln_field(op, f, 128, true, "in offset");
        ln_field(op, f, 129, false, "in offset");
      } else if (f == NPU_LN_F_OUT_OFS) {
        ln_field(op, f, -129, false, "out offset");
        ln_field(op, f, -128, true, "out offset");
        ln_field(op, f, 127, true, "out offset");
        ln_field(op, f, 128, false, "out offset");
      } else if (f == NPU_LN_F_IN1_MULT || f == NPU_LN_F_IN2_MULT || f == NPU_LN_F_OUT_MULT) {
        ln_field(op, f, -1, false, "mult");
        ln_field(op, f, 0, true, "mult");
        ln_field(op, f, 0x7FFFFFFF, true, "mult");
        ln_field(op, f, (int32_t)0x80000000u, false, "mult");
      } else {
        ln_field(op, f, 1, false, "shift");
        ln_field(op, f, 0, true, "shift");
        ln_field(op, f, -31, true, "shift");
        ln_field(op, f, -32, false, "shift");
      }
    }
  }
  // a bad value stays until the same field gets a good one
  ln_good_cfg();
  npu_ln_set(NPU_LN_Q(NPU_LN_OP_SUB, NPU_LN_F_OUT_SHIFT), 3);
  npu_ln_set(NPU_LN_Q(NPU_LN_OP_ADD, NPU_LN_F_OUT_SHIFT), -18);
  ln_expect(false, "bad SUB shift, then another field set");
  npu_ln_set(NPU_LN_Q(NPU_LN_OP_SUB, NPU_LN_F_OUT_SHIFT), -18);
  ln_expect(true, "bad SUB shift set again to -18");
  // LN_RUN's pass
  ln_good_cfg();
  for (uint32_t pass : {0u, 4u, 5u, 0x101u, 0xFFFFFFFFu}) {
    char msg[80];
    snprintf(msg, sizeof(msg), "pass %lu", (unsigned long)pass);
    check(npu_emu_ln_run(pass) == NPU_STATUS_PARAM_ERR, msg);
  }
  // rows >= 128: RD_SUM reads 0, SET_MEAN / SET_RS are ignored (no wrap to row 0)
  ln_good_cfg();
  check(npu_ln_run(1) == NPU_STATUS_OK, "LN pass 1 for the row checks");
  check(npu_emu_ln_rd_sum(128) == 0 && npu_emu_ln_rd_sum(0xFFFFFFFFu) == 0, "LN RD_SUM row >= 128");
  npu_ln_set_mean(0, 5);
  npu_ln_set_rs(0, 7);
  npu_emu_ln_set_mean(128, 99);
  npu_emu_ln_set_rs(128, 99);
  npu_ln_set(NPU_LN_ROWS, 1);
  {
    // pass 2 with MEAN[0] = 5 must match the reference: row 128 did not overwrite row 0
    int32_t sum = 0;
    const int8_t* in1 = g_ln_in1.p();
    const int8_t* in2 = g_ln_in2.p();
    for (int c = 0; c < 8; ++c)
      sum += tf_sqd(kBertLn.op[NPU_LN_OP_SQD], tf_add(kBertLn.op[NPU_LN_OP_ADD], in1[c], in2[c]), 5);
    check(npu_ln_run(2) == NPU_STATUS_OK && npu_ln_rd_sum(0) == sum, "LN SET_MEAN row 128 ignored");
  }
}

// ---------------------------------------------------------------------------
// v3 Opt G: SET_PF and the A prefetch
// ---------------------------------------------------------------------------
static uint32_t g_pf_la;   // LOAD_A of the last pf_run

// RUN (ao = 1, bo = -3, ldc = M) after SET_PF(pf, pf_m) when send is true.
static uint32_t pf_run(const int8_t* A, const int8_t* B, int32_t* C, uint32_t M, uint32_t K,
                       uint32_t N, const void* pf, uint32_t pf_m, bool send = true) {
  npu_cnt_t t0, t1;
  npu_read_cnts(&t0);
  if (send) npu_emu_set_pf(pf, pf_m);
  const uint32_t st = run(A, B, C, M, K, N, M, 1, -3);
  npu_read_cnts(&t1);
  g_pf_la = t1.c[NPU_CNT_LOAD_A] - t0.c[NPU_CNT_LOAD_A];
  return st;
}

static bool pf_c_ok(const int32_t* C, const int8_t* A, const int8_t* B, int M, int K, int N) {
  const int K4 = npu_k4(K);
  for (int n = 0; n < N; ++n)
    for (int m = 0; m < M; ++m)
      if (C[(size_t)n * M + m] != (int32_t)ref_dot(A + (size_t)m * K4, B + (size_t)n * K4, K, 1, -3))
        return false;
  return true;
}

static void test_pf() {
  printf("== SET_PF (v3 Opt G)\n");
  const int K = 300, K4 = npu_k4(K), N = 5;
  const int Ms[3] = {40, 64, 17};
  Buf8 T[3] = {Buf8((size_t)256 * K4), Buf8((size_t)256 * K4), Buf8((size_t)256 * K4)};
  for (auto& t : T) fill_i8(t.p(), (size_t)256 * K4);
  Buf8 B((size_t)N * 2048);
  fill_i8(B.p(), (size_t)N * 2048);
  std::vector<int32_t> C((size_t)N * 256);
  const uint32_t full[3] = {(uint32_t)(Ms[0] * K4 / 4), (uint32_t)(Ms[1] * K4 / 4), (uint32_t)(Ms[2] * K4 / 4)};
  char msg[160];

  // chain T0 -> T1 -> T2: the second and third RUN hit
  npu_emu_set_pf(nullptr, 0);
  run(T[2].p(), B.p(), C.data(), Ms[2], K, N, Ms[2], 1, -3);     // drops any copy left by other tests
  uint32_t st = pf_run(T[0].p(), B.p(), C.data(), Ms[0], K, N, T[1].p(), Ms[1]);
  check(st == 0 && g_pf_la == full[0] && pf_c_ok(C.data(), T[0].p(), B.p(), Ms[0], K, N), "pf chain T0 (miss, prefetch T1)");
  st = pf_run(T[1].p(), B.p(), C.data(), Ms[1], K, N, T[2].p(), Ms[2]);
  check(st == 0 && g_pf_la == 0 && pf_c_ok(C.data(), T[1].p(), B.p(), Ms[1], K, N), "pf chain T1 (hit, prefetch T2)");
  st = pf_run(T[2].p(), B.p(), C.data(), Ms[2], K, N, T[2].p(), Ms[2]);
  check(st == 0 && g_pf_la == 0 && pf_c_ok(C.data(), T[2].p(), B.p(), Ms[2], K, N), "pf chain T2 (hit, prefetch T2 again)");
  st = pf_run(T[2].p(), B.p(), C.data(), Ms[2], K, N, nullptr, 0);
  check(st == 0 && g_pf_la == 0 && pf_c_ok(C.data(), T[2].p(), B.p(), Ms[2], K, N), "pf same tile twice (hit)");
  st = pf_run(T[2].p(), B.p(), C.data(), Ms[2], K, N, nullptr, 0);
  check(st == 0 && g_pf_la == full[2], "pf without SET_PF (miss)");

  // a hit reads the copy taken during the previous RUN, not memory
  {
    Buf8 old((size_t)Ms[1] * K4);
    memcpy(old.p(), T[1].p(), (size_t)Ms[1] * K4);
    pf_run(T[0].p(), B.p(), C.data(), Ms[0], K, N, T[1].p(), Ms[1]);
    fill_i8(T[1].p(), (size_t)Ms[1] * K4);
    st = pf_run(T[1].p(), B.p(), C.data(), Ms[1], K, N, nullptr, 0);
    check(st == 0 && g_pf_la == 0 && pf_c_ok(C.data(), old.p(), B.p(), Ms[1], K, N), "pf hit reads the copy");
  }

  // M, K or address different: miss; that RUN also drops the copy, so the
  // tile changed afterwards is read again from memory
  for (int v = 0; v < 3; ++v) {
    pf_run(T[0].p(), B.p(), C.data(), Ms[0], K, N, T[1].p(), Ms[1]);
    const int8_t* a = v == 2 ? T[1].p() + K4 : T[1].p();
    const int     m = v == 0 ? Ms[1] - 1 : Ms[1];
    const int     k = v == 1 ? K - 4 : K;
    st = pf_run(a, B.p(), C.data(), m, k, N, nullptr, 0);
    snprintf(msg, sizeof msg, "pf mismatch (%s) misses", v == 0 ? "M" : v == 1 ? "K" : "address");
    check(st == 0 && g_pf_la == (uint32_t)(m * npu_k4(k) / 4) && pf_c_ok(C.data(), a, B.p(), m, k, N), msg);
    fill_i8(T[1].p(), (size_t)Ms[1] * K4);
    st = pf_run(T[1].p(), B.p(), C.data(), Ms[1], K, N, nullptr, 0);
    snprintf(msg, sizeof msg, "pf copy dropped by the (%s) miss", v == 0 ? "M" : v == 1 ? "K" : "address");
    check(st == 0 && g_pf_la == full[1] && pf_c_ok(C.data(), T[1].p(), B.p(), Ms[1], K, N), msg);
  }

  // PARAM_ERR keeps the copy but uses up SET_PF
  pf_run(T[0].p(), B.p(), C.data(), Ms[0], K, N, T[1].p(), Ms[1]);
  npu_emu_set_pf(T[2].p(), Ms[2]);
  st = run(T[0].p(), B.p(), C.data(), 0, K, N, Ms[0], 1, -3);
  check(st == NPU_STATUS_PARAM_ERR, "pf PARAM_ERR RUN");
  st = pf_run(T[1].p(), B.p(), C.data(), Ms[1], K, N, nullptr, 0, false);
  check(st == 0 && g_pf_la == 0, "pf copy kept across PARAM_ERR");
  st = pf_run(T[2].p(), B.p(), C.data(), Ms[2], K, N, nullptr, 0);
  check(st == 0 && g_pf_la == full[2], "pf SET_PF used up by PARAM_ERR");

  // limits: rs1 aligned, 1 <= rs2 <= 256, rs2 * ceil(K/128) <= 1024 for this K; rs1 = 0 ignores rs2
  {
    const size_t kBig = 140000;   // > 65 * 2048: a C model that accepts it still reads inside
    Buf8 big(kBig);
    fill_i8(big.p(), kBig);
    struct { const char* name; const void* p; uint32_t m; uint32_t k; bool ok; } cases[] = {
        {"rs2 = 256, K = 128",     big.p(),     256, 128,  true},
        {"rs2 = 257",              big.p(),     257, 128,  false},
        {"rs2 = 0",                big.p(),     0,   128,  false},
        {"rs2 = 2^31 + 1",         big.p(),     0x80000001u, 128, false},
        {"rs2 * E = 1024, K = 2048", big.p(),   64,  2048, true},
        {"rs2 * E = 1040",         big.p(),     65,  2048, false},
        {"rs2 * E = 1025, K = 640", big.p(),    205, 640,  false},
        {"rs2 * E = 1020, K = 640", big.p(),    204, 640,  true},
        {"rs1 + 1",                big.p() + 1, 8,   128,  false},
        {"rs1 + 2",                big.p() + 2, 8,   128,  false},
        {"rs1 = 0, rs2 = ~0",      nullptr,     0xFFFFFFFFu, 128, true},
    };
    for (auto& c : cases) {
      std::fill(C.begin(), C.end(), 0x5A5A5A5A);
      st = pf_run(T[0].p(), B.p(), C.data(), 1, c.k, N, c.p, c.m);
      bool ok = c.ok ? st == NPU_STATUS_OK : st == NPU_STATUS_PARAM_ERR;
      if (!c.ok)
        for (int32_t x : C) ok = ok && x == 0x5A5A5A5A;
      snprintf(msg, sizeof msg, "pf limit %-24s expect %s, got status %lu", c.name,
               c.ok ? "OK" : "PARAM_ERR", (unsigned long)st);
      check(ok, msg);
    }
  }

  // RUN_Q8: a hit gives the same C as reading A from memory, and LOAD_A only counts the bias
  {
    const Q8 q = q8_of(0x5A000000, -9, 3, -128, 127);
    std::vector<int32_t> bias(Ms[1]);
    for (auto& x : bias) x = rnd_bias();
    Buf8 C1((size_t)N * Ms[1]), C2((size_t)N * Ms[1]);
    npu_emu_set_pf(nullptr, 0);
    run_q8(T[1].p(), B.p(), C1.p(), bias.data(), Ms[1], K, N, Ms[1], 0, 7, q);
    npu_emu_set_pf(T[1].p(), Ms[1]);
    run_q8(T[0].p(), B.p(), C2.p(), nullptr, Ms[0], K, N, Ms[0], 0, 7, q);
    npu_cnt_t t0, t1;
    npu_read_cnts(&t0);
    st = run_q8(T[1].p(), B.p(), C2.p(), bias.data(), Ms[1], K, N, Ms[1], 0, 7, q);
    npu_read_cnts(&t1);
    check(st == 0 && t1.c[NPU_CNT_LOAD_A] - t0.c[NPU_CNT_LOAD_A] == (uint32_t)Ms[1] &&
              memcmp(C1.p(), C2.p(), (size_t)N * Ms[1]) == 0,
          "pf RUN_Q8 hit with bias");
  }
  npu_emu_set_pf(nullptr, 0);
  run(T[2].p(), B.p(), C.data(), Ms[2], K, N, Ms[2], 1, -3);     // leave no copy behind
}

// ---------------------------------------------------------------------------
// v3 Opt I: LN row quantizer (MEAN / VAR at the end of pass 1 / 2)
// ---------------------------------------------------------------------------
// TFLM reference_ops::QuantizedMeanOrSum, compute_sum == false (reduce.h), one output.
static int8_t tf_mean_q(int32_t sum, int n, int32_t in_zp, float in_scale, int32_t out_zp,
                        float out_scale) {
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  const float float_mean = static_cast<float>(sum) / static_cast<float>(n);
  float result = tflite::TfLiteMin(tflite::TfLiteRound(float_mean * scale + bias) + out_zp,
                                   static_cast<float>(127));
  result = tflite::TfLiteMax(result, static_cast<float>(-128));
  return static_cast<int8_t>(result);
}

// k, b the way the driver gets them (fast_ops.cc mean_quant_init, MeanQuant::fast).
static bool mq_kb(int n, int32_t in_zp, float in_scale, float out_scale, int64_t* k, int64_t* b) {
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  if (!(scale == scale) || !(bias == bias)) return false;
  const double kq = (double)scale / (double)n * 4294967296.0;
  const double bq = (double)bias * 4294967296.0;
  if (!(kq < 4398046511104.0 && kq > -4398046511104.0) ||
      !(bq < 4503599627370496.0 && bq > -4503599627370496.0))
    return false;
  *k = (int64_t)(kq + (kq >= 0 ? 0.5 : -0.5));
  *b = (int64_t)(bq + (bq >= 0 ? 0.5 : -0.5));
  return true;
}

static float rnd_log(float lo, float hi) {
  return std::exp(std::uniform_real_distribution<float>(std::log(lo), std::log(hi))(rng));
}

static long g_mq_sums, g_mq_ok;
static long g_mq_rnd, g_mq_rnd_ok;   // random / exhaustive sums only (no boundary hunting)

// Every OK result must equal TFLM's. Sums: random, all of a small range, and
// the ones next to each rounding boundary (where only the CPU can decide).
static void mq_params(const char* name, int n, int32_t in_zp, float in_scale, int32_t out_zp,
                      float out_scale, bool count = false) {
  int64_t k, b;
  if (!mq_kb(n, in_zp, in_scale, out_scale, &k, &b)) return;   // the driver leaves it to the CPU
  const long lim = std::min(65536L, 128L * n);
  const double scale = (double)(in_scale / out_scale), bias = (double)(-in_zp * (in_scale / out_scale));
  // like real rows: every sum whose result (before the clamp) is in [-140, 140]
  const double a = (-140.0 - out_zp - bias) * n / scale, c = (140.0 - out_zp - bias) * n / scale;
  const long s_lo = std::max(-lim, (long)std::floor(std::min(a, c)));
  const long s_hi = std::min(lim, (long)std::ceil(std::max(a, c)));
  std::vector<int32_t> sums;
  if (s_hi - s_lo <= 20000) {
    for (long s = s_lo; s <= s_hi; ++s) sums.push_back((int32_t)s);
  } else {
    for (int i = 0; i < 20000; ++i) sums.push_back(rnd((int)s_lo, (int)s_hi));
  }
  const size_t n_plain = sums.size();
  for (int i = 0; i < 1000; ++i) sums.push_back(rnd(-(int)lim, (int)lim));
  for (int i = 0; i < 400; ++i) {          // r = sum * scale / n + bias crosses m + 1/2
    const double m = rnd(-200, 200) + 0.5;
    const double s0 = (m - bias) * n / scale;
    if (!(s0 > -lim + 2 && s0 < lim - 2)) continue;
    for (int d = -2; d <= 2; ++d) sums.push_back((int32_t)std::floor(s0) + d);
  }
  long ok = 0, bad = 0, ok_plain = 0;
  for (size_t i = 0; i < sums.size(); ++i) {
    const int32_t s = sums[i];
    const uint32_t v = npu_emu_ln_mq(s, k, b, out_zp);
    if (!(v & 0x100u)) {
      if ((v & 0xFFu) != 0) ++bad;          // Q = 0 when OK = 0
      continue;
    }
    ++ok;
    if (i < n_plain) ++ok_plain;
    if ((int8_t)(v & 0xFFu) != tf_mean_q(s, n, in_zp, in_scale, out_zp, out_scale)) {
      if (bad < 3)
        printf("  FAIL MQ %s: n=%d sum=%ld got %d, TFLM %d\n", name, n, (long)s, (int8_t)(v & 0xFFu),
               tf_mean_q(s, n, in_zp, in_scale, out_zp, out_scale));
      ++bad;
    }
  }
  g_mq_sums += (long)sums.size();
  g_mq_ok += ok;
  if (count) {
    g_mq_rnd += (long)n_plain;
    g_mq_rnd_ok += ok_plain;
    printf("   %s: %ld of %ld sums OK (every sum with a result in [-140, 140])\n", name, ok_plain, (long)n_plain);
  }
  char what[120];
  snprintf(what, sizeof(what), "LN MQ %s: n=%d, %ld sums, %ld OK, all equal TFLM", name, n,
           (long)sums.size(), ok);
  check(bad == 0, what);
}

static void test_ln_mq() {
  printf("== LN row quantizer (v3 Opt I)\n");
  // BERT's LayerNorm MEANs (mean of x, mean of the squared differences)
  mq_params("var model", 512, -35, 0.0066556856f, 95, 5.53403916e-05f, true);
  mq_params("var model 2", 512, -95, 0.097715117f, -128, 6.52033195e-05f, true);
  mq_params("var model 3", 512, -125, 1.40893912f, -128, 0.00257768761f, true);
  const long ok0 = g_mq_rnd_ok, n0 = g_mq_rnd;
  mq_params("identity", 512, 3, 0.05f, 3, 0.05f, true);
  const long id_ok = g_mq_rnd_ok - ok0, id_n = g_mq_rnd - n0;
  // exact halves: k = 2^31, every odd sum is a tie that the Q32 test cannot see
  mq_params("halves n=2", 2, 0, 1.0f, 0, 1.0f);
  mq_params("halves zp", 2, 1, 1.0f, -3, 1.0f);
  mq_params("quarters", 4, -7, 0.5f, 5, 0.25f);
  mq_params("n=125", 125, 3, 0.1f, -2, 0.3f);
  for (int t = 0; t < 1500; ++t) {
    const int n = rnd(0, 2) == 0 ? (1 << rnd(0, 9)) : rnd(1, 512);
    const float in_s = rnd_log(1e-4f, 2.f);
    const float out_s = in_s / rnd_log(1e-2f, 3e4f);
    mq_params("rnd", n, rnd(-128, 127), in_s, rnd(-128, 127), out_s);
  }
  {
    // MEAN of x (in scale = out scale): almost every row in the NPU. The VAR
    // ones above leave more rows to the CPU (large bias, the float code's
    // error is a few % of a step).
    char what[160];
    snprintf(what, sizeof(what), "LN MQ: MEAN of x OK for >= 99%% of rows (%ld / %ld); all cases %ld of %ld OK",
             id_ok, id_n, g_mq_ok, g_mq_sums);
    check(id_ok * 100 >= id_n * 99, what);
    printf("   %s\n", what);
  }
  // fl out of [-2^16 + 1, 2^16 - 1] -> not OK; k at the 43-bit limits
  check(npu_emu_ln_mq(65536, ((int64_t)1 << 42) - 1, 0, 0) == 0, "LN MQ |fl| >= 2^16 not OK");
  check(npu_emu_ln_mq(-65536, ((int64_t)1 << 42) - 1, 0, 0) == 0, "LN MQ fl <= -2^16 not OK");
  check(npu_emu_ln_mq(1, (int64_t)1 << 32, 0, 5) == (0x100u | 6u), "LN MQ k = 2^32, zp 5");
  check(npu_emu_ln_mq(-300, (int64_t)1 << 32, 0, 0) == (0x100u | 0x80u), "LN MQ clamp -128");
  check(npu_emu_ln_mq(300, (int64_t)1 << 32, 0, 0) == (0x100u | 0x7Fu), "LN MQ clamp 127");

  // In LN_RUN: R rows, MEAN and VAR on, the rows that are not OK done like the CPU
  for (int t = 0; t < 40; ++t) {
    const int R = t < 2 ? 128 : (t < 4 ? 1 : rnd(1, 128));
    const int C = t < 2 ? 512 : 4 * rnd(1, 128);
    const bool add = rnd(0, 1);
    const LnCfg cfg = t % 3 == 0 ? kBertLn : rand_cfg();
    const int N = R * C;
    Buf8 in1(N), in2(N), gamma(C), beta(C), out(N + 8);
    fill_i8(in1.p(), N);
    fill_i8(in2.p(), N);
    fill_i8(gamma.p(), C);
    fill_i8(beta.p(), C);
    // MEAN of x: in scale = out scale; VAR: like BERT, or halves so that many rows are not OK
    const int32_t zp0 = rnd(-128, 127), zp1 = rnd(-128, 127), izp1 = rnd(-128, 127);
    const float s0 = rnd_log(1e-3f, 1.f);
    const float in_s1 = rnd_log(1e-3f, 1.f);
    const float out_s1 = t % 4 == 1 ? in_s1 * 2.f / (float)C : in_s1 / rnd_log(10.f, 3e4f);
    int64_t k0, b0, k1, b1;
    if (!mq_kb(C, zp0, s0, s0, &k0, &b0) || !mq_kb(C, izp1, in_s1, out_s1, &k1, &b1)) continue;
    npu_ln_set_ptr(NPU_LN_IN1, in1.p());
    npu_ln_set_ptr(NPU_LN_IN2, in2.p());
    npu_ln_set_ptr(NPU_LN_OUT, out.p());
    npu_ln_set_ptr(NPU_LN_GAMMA, gamma.p());
    npu_ln_set_ptr(NPU_LN_BETA, beta.p());
    npu_ln_set(NPU_LN_ROWS, R);
    npu_ln_set(NPU_LN_COLS, C);
    npu_ln_set(NPU_LN_FLAGS, (int32_t)((add ? NPU_LN_FLAG_ADD : 0u) | NPU_LN_FLAG_MQ_MEAN |
                                       NPU_LN_FLAG_MQ_VAR | NPU_LN_FLAGS_ZP(zp0, zp1)));
    // bits above 43 / 53 are not used: send garbage there
    npu_ln_set(NPU_LN_MQ_K_LO(0), (int32_t)(uint32_t)k0);
    npu_ln_set(NPU_LN_MQ_K_HI(0), (int32_t)(((uint32_t)(k0 >> 32) & 0x7FFu) | 0xA5A5A000u));
    npu_ln_set(NPU_LN_MQ_B_LO(0), (int32_t)(uint32_t)b0);
    npu_ln_set(NPU_LN_MQ_B_HI(0), (int32_t)(((uint32_t)(b0 >> 32) & 0x1FFFFFu) | 0x5A000000u));
    npu_ln_set(NPU_LN_MQ_K_LO(1), (int32_t)(uint32_t)k1);
    npu_ln_set(NPU_LN_MQ_K_HI(1), (int32_t)(uint32_t)(k1 >> 32));
    npu_ln_set(NPU_LN_MQ_B_LO(1), (int32_t)(uint32_t)b1);
    npu_ln_set(NPU_LN_MQ_B_HI(1), (int32_t)(uint32_t)(b1 >> 32));
    ln_send_cfg(cfg);
    std::vector<int8_t> mean(R), x(N);
    for (int r = 0; r < R; ++r) npu_ln_set_mean(r, rnd(-128, 127));   // stale values
    bool ok = npu_ln_run(1) == NPU_STATUS_OK;
    int not_ok = 0;
    for (int r = 0; r < R; ++r) {
      int32_t sum = 0;
      for (int c = 0; c < C; ++c) {
        const int e = r * C + c;
        x[e] = add ? tf_add(cfg.op[NPU_LN_OP_ADD], in1.p()[e], in2.p()[e]) : in1.p()[e];
        sum += x[e];
      }
      const uint32_t q = npu_ln_rd_q(r);
      ok = ok && npu_ln_rd_sum(r) == sum && q == npu_emu_ln_mq(sum, k0, b0, zp0);
      if (q & 0x100u) {
        mean[r] = (int8_t)q;
        ok = ok && mean[r] == tf_mean_q(sum, C, zp0, s0, zp0, s0);
      } else {
        ++not_ok;
        mean[r] = tf_mean_q(sum, C, zp0, s0, zp0, s0);
        npu_ln_set_mean(r, mean[r]);
      }
    }
    ok = ok && npu_ln_run(2) == NPU_STATUS_OK;
    for (int r = 0; r < R; ++r) {
      int32_t sum = 0;
      for (int c = 0; c < C; ++c) sum += tf_sqd(cfg.op[NPU_LN_OP_SQD], x[r * C + c], mean[r]);
      const uint32_t q = npu_ln_rd_q(r);
      ok = ok && npu_ln_rd_sum(r) == sum && q == npu_emu_ln_mq(sum, k1, b1, zp1);
      if (q & 0x100u) ok = ok && (int8_t)q == tf_mean_q(sum, C, izp1, in_s1, zp1, out_s1);
      else ++not_ok;
    }
    char what[120];
    snprintf(what, sizeof(what), "LN MQ in LN_RUN R=%d C=%d add=%d (%d rows not OK)", R, C, add, not_ok);
    check(ok, what);
  }
  // MQ off: Q unchanged; rows >= 128 read 0
  {
    const uint32_t q0 = npu_ln_rd_q(0);
    ln_good_cfg();
    check(npu_ln_run(1) == NPU_STATUS_OK && npu_ln_run(2) == NPU_STATUS_OK && npu_ln_rd_q(0) == q0,
          "LN MQ off: Q unchanged");
    check(npu_emu_ln_rd_q(128) == 0 && npu_emu_ln_rd_q(0xFFFFFFFFu) == 0, "LN RD_Q row >= 128");
  }
}

// ---------------------------------------------------------------------------
// v3 Opt K: SP_CAP + RUN_SP
// ---------------------------------------------------------------------------
struct SpTest {
  std::vector<int8_t> x, wt, out;      // x [128][2048] as RUN_Q8 wrote it, wt [2048][128]
  std::vector<int32_t> bias;
  std::vector<int8_t> raw;
  SpTest() : x(129 * 2048), out(128 * 160), bias(256), raw(2048 * 128 + 128) {}
  int8_t* w() { return (int8_t*)(((uintptr_t)raw.data() + 127) & ~(uintptr_t)127); }

  // One recorded tile: K = 4, A = 0, so every output is the bias' (zero % of
  // the columns at -128 for all tokens, the rest depend on the token).
  uint32_t capture(int t, int n, int zero, uint32_t cap, int m = NPU_SP_TILE) {
    Buf8 A(256 * 4), B(n * 4);
    fill_i8(A.p(), 256 * 4);
    fill_i8(B.p(), n * 4);
    for (int i = 0; i < 256; ++i) bias[i] = rnd(0, 99) < zero ? -400000 : zero ? rnd(-9000, 9000) : 400000;
    npu_emu_sp_cap(cap);
    return run_q8(A.p(), B.p(), x.data() + t * 256, bias.data(), m, 4, n, 2048, 0, 5,
                  q8_of(1 << 30, -5, -128, -128, 127));
  }
  uint32_t sp(int m, int K, int n, int ldc, const void* b, const Q8& q) {
    return run_sp_at(w(), m, K, n, ldc, 0, 128, b, NPU_BIAS_ROW, q);
  }
  uint32_t run_sp_at(const void* a, uint32_t m, uint32_t K, uint32_t n, uint32_t ldc, int ao, int bo,
                     const void* b, uint32_t mode, const Q8& q) {
    npu_set_a(a); npu_set_c(out.data());
    npu_emu_set_mk(m, K); npu_emu_set_nl(n, ldc); npu_set_ofs(ao, bo);
    npu_emu_set_bias(b, mode);
    npu_emu_set_qm(q.mult, q.shift);
    npu_emu_set_qo(q.ofs, q.act);
    return npu_run_sp();
  }
};

static void test_sp() {
  printf("== SP_CAP / RUN_SP\n");
  SpTest t;
  const Q8 q = q8_of(1518500250, -10, 3, -128, 127);
  check(t.sp(128, 256, 1, 128, nullptr, q) == NPU_STATUS_PARAM_ERR, "SP: no list yet");
  for (int r = 0; r < 24; ++r) {
    const int tiles = r == 0 ? 8 : rnd(1, 4), n = r == 1 ? 128 : rnd(1, 20), K = tiles * 256;
    bool ok = true;
    for (int i = 0; i < tiles; ++i) ok = ok && t.capture(i, n, r == 2 ? 100 : rnd(1, 99), i + 1) == NPU_STATUS_OK;
    for (int j = 0; j < 2; ++j) {                     // the list can be read more than once
      const int m = j ? rnd(1, 128) : 128, ldc = m + rnd(0, 32);
      fill_i8(t.w(), (size_t)K * 128);
      for (int i = 0; i < 128; ++i) t.bias[i] = rnd_bias();
      fill_i8(t.out.data(), t.out.size());
      std::vector<int8_t> want = t.out;
      uint32_t nz = 0, live = 0;
      for (int k = 0; k < K; ++k) {
        bool any = false;
        for (int b = 0; b < n; ++b) { const bool z = t.x[b * 2048 + k] != -128; nz += z; any |= z; }
        live += any;
      }
      for (int b = 0; b < n; ++b)
        for (int i = 0; i < m; ++i) {
          int64_t acc = 0;
          for (int k = 0; k < K; ++k) acc += (int64_t)t.w()[k * 128 + i] * (t.x[b * 2048 + k] + 128);
          want[b * ldc + i] = ref_q8(acc, t.bias[i], q);
        }
      npu_cnt_t c0, c1;
      npu_read_cnts(&c0);
      ok = ok && t.sp(m, K, n, ldc, t.bias.data(), q) == NPU_STATUS_OK && t.out == want;
      npu_read_cnts(&c1);
      const npu_cnt_t d = cnt_delta(c0, c1);
      ok = ok && d.c[NPU_CNT_LOAD_A] == live * 32 + m && d.c[NPU_CNT_LOAD_B] == 0 && d.c[NPU_CNT_COMPUTE] == nz;
    }
    char what[80];
    snprintf(what, sizeof(what), "SP tiles=%d N=%d", tiles, n);
    check(ok, what);
  }

  // limits: one wrong value at a time, the list survives a refused RUN_SP
  fill_i8(t.w(), 512 * 128);
  for (int i = 0; i < 2; ++i) t.capture(i, 3, 70, i + 1);
  const int32_t* b = t.bias.data();
  const int8_t* w = t.w();
  check(t.run_sp_at(w, 128, 512, 3, 128, 0, 128, b, 0, q) == 0, "SP good");
  check(t.run_sp_at(w + 64, 128, 512, 3, 128, 0, 128, b, 0, q) == 2, "SP A not 128-byte aligned");
  check(t.run_sp_at(w, 129, 512, 3, 129, 0, 128, b, 0, q) == 2, "SP M = 129");
  check(t.run_sp_at(w, 0, 512, 3, 128, 0, 128, b, 0, q) == 2, "SP M = 0");
  check(t.run_sp_at(w, 128, 256, 3, 128, 0, 128, b, 0, q) == 2, "SP K below the list");
  check(t.run_sp_at(w, 128, 768, 3, 128, 0, 128, b, 0, q) == 2, "SP K above the list");
  check(t.run_sp_at(w, 128, 512, 2, 128, 0, 128, b, 0, q) == 2, "SP N below the list");
  check(t.run_sp_at(w, 128, 512, 4, 128, 0, 128, b, 0, q) == 2, "SP N above the list");
  check(t.run_sp_at(w, 128, 512, 3, 127, 0, 128, b, 0, q) == 2, "SP ldc < M");
  check(t.run_sp_at(w, 128, 512, 3, 128, 1, 128, b, 0, q) == 2, "SP a_off");
  check(t.run_sp_at(w, 128, 512, 3, 128, 0, 127, b, 0, q) == 2, "SP b_off");
  check(t.run_sp_at(w, 128, 512, 3, 128, 0, 128, b, 1, q) == 2, "SP bias per vector");
  check(t.run_sp_at(w, 128, 512, 3, 128, 0, 128, b, 0, q8_of(1 << 30, 1, 0, -128, 127)) == 2, "SP shift");
  check(t.run_sp_at(w, 128, 512, 3, 128, 0, 128, b, 0, q) == 0, "SP list kept after refused RUN_SPs");

  // what drops the list
  const auto list = [&](int tiles) { return t.sp(16, tiles * 256, 3, 16, b, q) == NPU_STATUS_OK; };
  const auto one = [&]() { t.capture(0, 3, 70, 1); };
  one(); check(list(1), "SP one tile");
  one(); t.capture(1, 3, 70, 0); check(list(1), "SP_CAP 0: not recorded, list kept");
  one(); t.capture(1, 3, 70, 2); t.capture(0, 3, 70, 0); check(list(2), "SP_CAP is used once");
  one(); t.capture(2, 3, 70, 3); check(!list(1) && !list(2) && !list(3), "SP tile skipped");
  one(); t.capture(1, 4, 70, 2); check(!list(1) && !list(2), "SP N changed");
  one(); t.capture(0, 129, 70, 1); check(!list(1), "SP N = 129");
  one(); t.capture(1, 3, 70, 2, 255); check(!list(1) && !list(2), "SP M = 255");
  one(); t.capture(1, 3, 70, 9); check(!list(1) && !list(2), "SP tile 8");
  one(); t.capture(1, 3, 70, 2, 257); check(!list(1) && !list(2), "SP recorded RUN refused");
  one(); ln_good_cfg(); npu_ln_run(4); check(list(1), "SP list kept after a refused LN_RUN");
  one(); ln_good_cfg(); npu_ln_run(1); check(!list(1), "SP list dropped by LN_RUN");
  // 65536 nonzeros fit (N = 32, K = 2048), 33 tokens do not
  for (int n = 32; n <= 33; ++n) {
    for (int i = 0; i < 8; ++i) t.capture(i, n, 0, i + 1);
    check((t.sp(16, 2048, n, 16, b, q) == NPU_STATUS_OK) == (n == 32), "SP value buffer limit");
  }
}

int main() {
  test_model();
  test_counters();
  test_q8();
  test_ln();
  test_pf();
  test_ln_mq();
  test_sp();
  printf("model test: %d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
