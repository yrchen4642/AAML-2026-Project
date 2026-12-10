// =============================================================================
// npu_model_test.cc  —  host test of the NPU C model (project/npu_emu.cc)
// =============================================================================
// Masking of K..K4-1, C layout with ldc, every limit on both sides of its
// boundary, worst-case accumulation, READ_CNT phase counters. The C model is
// the golden for the RTL testbench, so it is tested on its own here; the SW
// flow on top of it is tested by host_test.cc.
// Build/run: bash project_tests/run_host_test.sh   (from Platform/sw)
// =============================================================================
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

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

int main() {
  test_model();
  test_counters();
  printf("model test: %d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
