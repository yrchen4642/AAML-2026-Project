// =============================================================================
// npu_api.cc  —  AAML 2026 Final Project: SW side of the NPU (basic version)
// =============================================================================
// Strategy (interface v1, see NPU_README.md):
//   * the NPU computes raw INT8 GEMVs  C[m] = sum_k A[m][k] * B[k]
//   * the matrix operand (FC filter / BMM lhs) is packed ONCE per call,
//     block by block, each block fits A_buf / B_buf / C_buf (NPU_README.md §3)
//   * every vector (one FC batch row / one BMM rhs row) is packed once, then
//     all blocks run on it; K-blocks are summed on the CPU
//   * offsets are folded with row sums:
//       sum (a+ao)(b+bo) = sum ab + bo*sum(a) + ao*sum(b) + K*ao*bo
//     then bias + tflite::MultiplyByQuantizedMultiplier -> bit-exact
//   * coherence with Zicbom: clean A once, clean B per vector, inval C per RUN
// =============================================================================
#include "npu_api.h"

#include <stdio.h>

#include "cbo.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

NpuStats npu_stats;

void npu_reset_stats(void) {
  npu_stats = NpuStats();
}

static void print_u64(uint64_t v) {
  // newlib-nano printf may lack %llu: print in two 9-digit halves
  const uint32_t hi = (uint32_t)(v / 1000000000ull), lo = (uint32_t)(v % 1000000000ull);
  if (hi) printf("%lu%09lu", (unsigned long)hi, (unsigned long)lo);
  else    printf("%lu", (unsigned long)lo);
}

void npu_print_stats(void) {
  printf("[NPU] fc  calls=%lu fallbacks=%lu cycles=", (unsigned long)npu_stats.fc_calls,
         (unsigned long)npu_stats.fc_fallbacks);
  print_u64(npu_stats.fc_cycles);
  printf("\n[NPU] bmm calls=%lu fallbacks=%lu cycles=", (unsigned long)npu_stats.bmm_calls,
         (unsigned long)npu_stats.bmm_fallbacks);
  print_u64(npu_stats.bmm_cycles);
  printf("\n[NPU] gemv runs=%lu errors=%lu\n", (unsigned long)npu_stats.gemv_runs,
         (unsigned long)npu_stats.gemv_errors);
}

// -----------------------------------------------------------------------------
// Static buffers (32-byte aligned and sized in whole cache lines, so cbo on
// them never touches unrelated data). .bss lives in DDR (runtime/linker.ld).
// Largest BERT-Medium FC: 2048x512 or 512x2048 -> ceil(M/4)*K = 262144 words.
// -----------------------------------------------------------------------------
#define NPU_PACK_A_WORDS ((1 << 18) + 8192)  // ~1.03 MB packed matrix
#define NPU_PACK_B_WORDS 4096                // K <= 4096
#define NPU_MAX_ROWS     4096                // M (or lhs_rows) <= 4096

static uint32_t g_A[NPU_PACK_A_WORDS] __attribute__((aligned(NPU_CACHE_LINE)));
static uint32_t g_B[NPU_PACK_B_WORDS] __attribute__((aligned(NPU_CACHE_LINE)));
static int32_t  g_C[NPU_C_BUF_WORDS]  __attribute__((aligned(NPU_CACHE_LINE)));
static int32_t  g_acc[NPU_MAX_ROWS];     // int32 accumulators of one vector
static int32_t  g_term[NPU_MAX_ROWS];    // per-row constant (offsets, bias)

// -----------------------------------------------------------------------------
// Cache maintenance (no-ops when HW does it or on the host)
// -----------------------------------------------------------------------------
static inline void cache_clean(const void* p, int words) {
#ifndef NPU_HW_COHERENCE
  const uintptr_t line = NPU_CACHE_LINE;
  uintptr_t a = (uintptr_t)p & ~(line - 1);
  const uintptr_t end = (uintptr_t)p + (uintptr_t)words * 4u;
  for (; a < end; a += line) cbo_clean((const volatile void*)a);
#else
  (void)p; (void)words;
#endif
}

// Only used on g_C, which is line aligned and line sized -> safe to inval.
static inline void cache_inval(const void* p, int words) {
#ifndef NPU_HW_COHERENCE
  const uintptr_t line = NPU_CACHE_LINE;
  uintptr_t a = (uintptr_t)p & ~(line - 1);
  const uintptr_t end = (uintptr_t)p + (uintptr_t)words * 4u;
  for (; a < end; a += line) cbo_invalidate((const volatile void*)a);
#else
  (void)p; (void)words;
#endif
}

// -----------------------------------------------------------------------------
// Packing (format: NPU_README.md §4)
// -----------------------------------------------------------------------------
void npu_pack_A(uint32_t* dst, const int8_t* A, int M, int K, int lda) {
  const int groups = (M + 3) / 4;
  for (int g = 0; g < groups; ++g) {
    const int r0 = 4 * g;
    const int8_t* a0 = A + r0 * lda;
    uint32_t* d = dst + g * K;
    if (r0 + 3 < M) {  // full group: no bounds checks in the hot loop
      const int8_t* a1 = a0 + lda;
      const int8_t* a2 = a1 + lda;
      const int8_t* a3 = a2 + lda;
      for (int k = 0; k < K; ++k) {
        d[k] = ((uint32_t)(uint8_t)a0[k] << 24) | ((uint32_t)(uint8_t)a1[k] << 16) |
               ((uint32_t)(uint8_t)a2[k] << 8) | ((uint32_t)(uint8_t)a3[k]);
      }
    } else {           // last partial group: missing rows are 0
      for (int k = 0; k < K; ++k) {
        uint32_t w = (uint32_t)(uint8_t)a0[k] << 24;
        if (r0 + 1 < M) w |= (uint32_t)(uint8_t)a0[lda + k] << 16;
        if (r0 + 2 < M) w |= (uint32_t)(uint8_t)a0[2 * lda + k] << 8;
        d[k] = w;
      }
    }
  }
}

// Packs one vector and returns sum_k B[k] (needed for the offset folding).
static inline int32_t pack_B_sum(uint32_t* dst, const int8_t* B, int K) {
  int32_t s = 0;
  for (int k = 0; k < K; ++k) {
    dst[k] = (uint32_t)(uint8_t)B[k] << 24;
    s += B[k];
  }
  return s;
}

void npu_pack_B(uint32_t* dst, const int8_t* B, int K) { (void)pack_B_sum(dst, B, K); }

// One RUN. A and B must already be clean in memory; C is invalidated here.
uint32_t npu_gemv(const uint32_t* A_packed, const uint32_t* B_packed, int32_t* C,
                  int M, int K) {
  npu_set_a(A_packed);
  npu_set_b(B_packed);
  npu_set_c(C);
  npu_set_mk(M, K);
  npu_stats.gemv_runs++;
  const uint32_t st = npu_run();
  cache_inval(C, M);
  return st;
}

// -----------------------------------------------------------------------------
// Tiling of an M x K matrix into blocks that satisfy the limits in npu_cmd.h.
// Block (mt, kt) starts at word  mt*(Mc/4)*K + ceil(mc/4)*k0  inside g_A.
// -----------------------------------------------------------------------------
struct Tiling {
  int M, K;
  int nk, Kc;  // K blocks
  int nm, Mc;  // M blocks (Mc is a multiple of 4 whenever nm > 1)
};

static Tiling make_tiling(int M, int K) {
  Tiling t;
  t.M  = M;
  t.K  = K;
  t.nk = (K + NPU_MAX_K - 1) / NPU_MAX_K;
  t.Kc = (K + t.nk - 1) / t.nk;
  int Mc = 4 * (NPU_A_BUF_WORDS / t.Kc);
  if (Mc > NPU_MAX_M) Mc = NPU_MAX_M;  // 252, multiple of 4
  if (Mc > M) Mc = M;
  t.Mc = Mc;
  t.nm = (M + Mc - 1) / Mc;
  return t;
}

static inline int block_rows(const Tiling& t, int mt) {
  const int m0 = mt * t.Mc;
  return (t.M - m0 < t.Mc) ? (t.M - m0) : t.Mc;
}
static inline int block_depth(const Tiling& t, int kt) {
  const int k0 = kt * t.Kc;
  return (t.K - k0 < t.Kc) ? (t.K - k0) : t.Kc;
}
static inline int block_offset(const Tiling& t, int mt, int kt) {
  return mt * (t.Mc / 4) * t.K + ((block_rows(t, mt) + 3) / 4) * (kt * t.Kc);
}

static inline bool fits(const Tiling& t) {
  return t.K >= NPU_MIN_K && t.K <= NPU_PACK_B_WORDS && t.M >= 1 &&
         t.M <= NPU_MAX_ROWS && ((t.M + 3) / 4) * t.K <= NPU_PACK_A_WORDS;
}

static void pack_matrix(const Tiling& t, const int8_t* A) {
  for (int mt = 0; mt < t.nm; ++mt)
    for (int kt = 0; kt < t.nk; ++kt)
      npu_pack_A(g_A + block_offset(t, mt, kt), A + mt * t.Mc * t.K + kt * t.Kc,
                 block_rows(t, mt), block_depth(t, kt), t.K);
  cache_clean(g_A, ((t.M + 3) / 4) * t.K);
}

// g_acc[m] = sum_k A[m][k] * x[k] for the vector already packed in g_B.
static bool run_matrix_vector(const Tiling& t) {
  cache_clean(g_B, t.K);
  bool ok = true;
  for (int mt = 0; mt < t.nm; ++mt) {
    const int mc = block_rows(t, mt);
    int32_t* acc = g_acc + mt * t.Mc;
    for (int kt = 0; kt < t.nk; ++kt) {
      const uint32_t st = npu_gemv(g_A + block_offset(t, mt, kt), g_B + kt * t.Kc, g_C,
                                   mc, block_depth(t, kt));
      if (st != NPU_STATUS_OK) {
        if (npu_stats.gemv_errors++ == 0)
          printf("[NPU] RUN error: status=%lu (M=%d K=%d)\n", (unsigned long)st, mc,
                 block_depth(t, kt));
        ok = false;
      }
      if (kt == 0) {
        for (int i = 0; i < mc; ++i) acc[i] = g_C[i];
      } else {
        for (int i = 0; i < mc; ++i) acc[i] += g_C[i];
      }
    }
  }
  return ok;
}

static inline int8_t requantize(int32_t acc, const NpuQuant& q) {
  int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, q.output_multiplier,
                                                    q.output_shift);
  v += q.output_offset;
  if (v < q.act_min) v = q.act_min;
  if (v > q.act_max) v = q.act_max;
  return (int8_t)v;
}

// Shared body: out[v*out_stride_v + m*out_stride_m] for v in vectors, m in rows.
static bool matrix_times_vectors(const int8_t* A, const int32_t* bias, int M, int K,
                                 const int8_t* vecs, int nvec, int8_t* out,
                                 const NpuQuant& q) {
  const Tiling t = make_tiling(M, K);
  if (!fits(t)) return false;

  const int32_t ao = q.a_offset;
  const int32_t bo = q.b_offset;

  pack_matrix(t, A);
  for (int m = 0; m < M; ++m) {
    const int8_t* a = A + m * K;
    int32_t s = 0;
    for (int k = 0; k < K; ++k) s += a[k];
    g_term[m] = bo * s + K * ao * bo + (bias ? bias[m] : 0);
  }

  bool ok = true;
  for (int v = 0; v < nvec; ++v) {
    const int32_t vterm = ao * pack_B_sum(g_B, vecs + v * K, K);
    ok &= run_matrix_vector(t);
    int8_t* o = out + v * M;
    for (int m = 0; m < M; ++m) o[m] = requantize(g_acc[m] + g_term[m] + vterm, q);
  }
  return ok;
}

// -----------------------------------------------------------------------------
// fully_connected: output[b*M + m]   (== reference out_c + output_depth*b)
// -----------------------------------------------------------------------------
bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q) {
  const uint64_t t0 = perf_get_mcycle64();
  npu_stats.fc_calls++;
  const bool ok = matrix_times_vectors(filter, bias, M, K, input, batches, output, q);
  if (!ok) npu_stats.fc_fallbacks++;
  npu_stats.fc_cycles += perf_get_mcycle64() - t0;
  return ok;
}

// -----------------------------------------------------------------------------
// batch_matmul slice: out[j*lhs_rows + i]   (== reference idx = lhs_rows*j + i)
// -----------------------------------------------------------------------------
bool npu_bmm_int8(const int8_t* lhs, const int8_t* rhs, int8_t* out, int lhs_rows,
                  int rhs_cols, int K, const NpuQuant& q) {
  const uint64_t t0 = perf_get_mcycle64();
  npu_stats.bmm_calls++;
  const bool ok = matrix_times_vectors(lhs, nullptr, lhs_rows, K, rhs, rhs_cols, out, q);
  if (!ok) npu_stats.bmm_fallbacks++;
  npu_stats.bmm_cycles += perf_get_mcycle64() - t0;
  return ok;
}

// =============================================================================
// Bit-exact C model of the NPU (NPU_README.md §5). Build with -DNPU_SW_EMU
// (project.mk: APP_DEFINES += -DNPU_SW_EMU) to run the whole SW path without
// the hardware NPU; it also checks every HW limit and alignment.
// =============================================================================
#ifdef NPU_SW_EMU
static const uint32_t* emu_a;
static const uint32_t* emu_b;
static int32_t*        emu_c;
static int             emu_m, emu_k;

void npu_emu_set_a(const void* p) { emu_a = (const uint32_t*)p; }
void npu_emu_set_b(const void* p) { emu_b = (const uint32_t*)p; }
void npu_emu_set_c(void* p)       { emu_c = (int32_t*)p; }
void npu_emu_set_mk(int M, int K) { emu_m = M; emu_k = K; }

uint32_t npu_emu_run(void) {
  const int M = emu_m, K = emu_k;
  const int a_words = ((M + 3) / 4) * K;
  if (M < 1 || M > NPU_MAX_M || K < NPU_MIN_K || K > NPU_MAX_K ||
      a_words > NPU_A_BUF_WORDS || M > NPU_C_BUF_WORDS || K > NPU_B_BUF_WORDS ||
      ((uintptr_t)emu_a & 3) || ((uintptr_t)emu_b & 3) || ((uintptr_t)emu_c & 3)) {
    printf("[NPU EMU] limit violated M=%d K=%d a_words=%d\n", M, K, a_words);
    return NPU_STATUS_AXI_ERR;
  }
  for (int m = 0; m < M; ++m) {
    const int g = m / 4, lane = m % 4;
    int32_t acc = 0;
    for (int k = 0; k < K; ++k) {
      const int8_t a = (int8_t)(emu_a[g * K + k] >> (24 - 8 * lane));
      const int8_t b = (int8_t)(emu_b[k] >> 24);
      acc += (int32_t)a * (int32_t)b;
    }
    emu_c[m] = acc;
  }
  return NPU_STATUS_OK;
}
#endif  // NPU_SW_EMU
