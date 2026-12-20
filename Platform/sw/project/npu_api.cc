// =============================================================================
// npu_api.cc  —  AAML 2026 Final Project: SW side of the NPU (interface v2 + Opt 3)
// =============================================================================
// Strategy (NPU_README.md sections 7 and 12):
//   * one RUN = one A tile (Mc rows x full K) against Nc vectors; only M is
//     tiled, K is done in one go, so no partial sums on the CPU
//   * A and B are handed to the NPU in place (TFLM row-major) when K % 4 == 0
//     and the tensor is word aligned; otherwise they are copied with row
//     stride K4 (A one tile at a time, B one N-chunk at a time)
//   * RUN_Q8 (Opt 3, default): the NPU adds the offsets and the bias,
//     requantizes like TFLM and writes int8 straight into the output tensor
//     (ldc = M bytes). Output lines: clean the partial first/last line and
//     inval the full ones before the first RUN, inval all after the last
//     (section 12.5)
//   * RUN (fallback when the quantization is outside section 12.3): the NPU
//     writes int32 [N][M] into g_C and the CPU adds the bias and requantizes,
//     bit-exact with the branch-free helpers of fast_math.h; inval g_C after
//     the RUNs of each N-chunk
//   * A, B (and the bias) are cleaned before the RUNs; constant filters and
//     biases in .rodata are cleaned only on first use
// =============================================================================
#include "npu_api.h"

#include <stdio.h>
#include <string.h>

#include "cbo.h"
#include "fast_math.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

NpuStats npu_stats;
bool npu_use_q8 = true;
bool npu_use_sm = true;
bool npu_use_vt = true;
bool npu_use_pf = true;
bool npu_use_ln_mq = true;
bool npu_use_sp = true;

void npu_reset_stats(void) {
  npu_stats = NpuStats();
}

static void print_u64(uint64_t v) {
  // newlib-nano printf may lack %llu: print in two 9-digit halves
  const uint32_t hi = (uint32_t)(v / 1000000000ull), lo = (uint32_t)(v % 1000000000ull);
  if (hi) printf("%lu%09lu", (unsigned long)hi, (unsigned long)lo);
  else    printf("%lu", (unsigned long)lo);
}

static void print_op_stats(const char* name, const NpuOpStats& s) {
  printf("[NPU] %-3s calls=%lu fallbacks=%lu runs=%lu q8_runs=%lu errors=%lu copies_a=%lu "
         "copies_b=%lu prefetches=%lu\n",
         name, (unsigned long)s.calls, (unsigned long)s.fallbacks, (unsigned long)s.runs,
         (unsigned long)s.q8_runs, (unsigned long)s.run_errors, (unsigned long)s.a_copies,
         (unsigned long)s.b_copies, (unsigned long)s.prefetches);
  printf("[NPU] %-3s cycles=", name);
  print_u64(s.cycles);
  printf(" run=");
  print_u64(s.run_cycles);
  printf(" requant=");
  print_u64(s.requant_cycles);
  printf(" clean_lines=");
  print_u64(s.clean_lines);
  printf(" inval_lines=");
  print_u64(s.inval_lines);
  const bool ln = &s == &npu_stats.ln;   // ln: CPU-side phases (layernorm_body)
  printf("\n[NPU] %-3s phase %s=", name, ln ? "setup" : "load_a");
  print_u64(s.cnt[NPU_CNT_LOAD_A]);
  printf(ln ? " rows=" : " load_b=");
  print_u64(s.cnt[NPU_CNT_LOAD_B]);
  if (!ln) {
    printf(" compute=");
    print_u64(s.cnt[NPU_CNT_COMPUTE]);
  }
  printf(ln ? " out=" : " write_c=");
  print_u64(s.cnt[NPU_CNT_WRITE_C]);
  if (s.sp_runs) printf(" sp_runs=%lu", (unsigned long)s.sp_runs);
  if (ln) printf(" mq_rows=%lu mq_cpu_rows=%lu", (unsigned long)s.mq_rows, (unsigned long)s.mq_cpu_rows);
  printf("\n");
}

void npu_print_stats(void) {
  print_op_stats("fc", npu_stats.fc);
  print_op_stats("bmm", npu_stats.bmm);
  print_op_stats("ln", npu_stats.ln);
  print_op_stats("sm", npu_stats.sm);
}

// -----------------------------------------------------------------------------
// Static buffers (32-byte aligned and sized in whole cache lines, so cbo on
// them never touches unrelated data). .bss lives in DDR (runtime/linker.ld).
// -----------------------------------------------------------------------------
#define NPU_C_WORDS    (1 << 18)          // 1 MB int32: [125][2048] (FFN up) in one chunk
#define NPU_APAD_BYTES NPU_A_BUF_BYTES    // one A tile, M * K4 <= 128 KB
#define NPU_BPAD_BYTES (1 << 18)          // 256 KB: [125][2048] in one chunk

static int32_t  g_C[NPU_C_WORDS] __attribute__((aligned(NPU_CACHE_LINE)));
static uint32_t g_Apad[NPU_APAD_BYTES / 4] __attribute__((aligned(NPU_CACHE_LINE)));
static uint32_t g_Bpad[NPU_BPAD_BYTES / 4] __attribute__((aligned(NPU_CACHE_LINE)));

// -----------------------------------------------------------------------------
// Cache maintenance (no-ops when HW does it or on the host). Both return the
// number of lines touched, for npu_stats.
// -----------------------------------------------------------------------------
// v3 Opt H (NPU_README.md section 24): one CPU instruction (custom-1, rs1 = a0,
// rs2 = a1) cleans or invalidates every line of [s, e). The D-cache walks at
// most 512 sets, one per cycle, instead of ~10 cycles per cbo. The lw after it
// cannot start before the walk is done and nothing after the lw starts before
// the lw, so the next NPU command sees memory after the write-backs.
bool npu_use_cbo_range = true;
#if defined(__riscv)
#define NPU_CBO_RANGE(word, s, e)                                                       \
  do {                                                                                  \
    register uintptr_t a0_ asm("a0") = (uintptr_t)(s);                                  \
    register uintptr_t a1_ asm("a1") = (uintptr_t)(e);                                  \
    __asm__ volatile(".word " #word "\n\tlw zero, 0(sp)" : : "r"(a0_), "r"(a1_) : "memory"); \
  } while (0)
#else
#define NPU_CBO_RANGE(word, s, e) \
  do {                            \
    (void)(s);                    \
    (void)(e);                    \
  } while (0)
#endif
static inline void cbo_range_clean(uintptr_t s, uintptr_t e) { NPU_CBO_RANGE(0x00B5002B, s, e); }
static inline void cbo_range_inval(uintptr_t s, uintptr_t e) { NPU_CBO_RANGE(0x00B5202B, s, e); }

// clean only writes dirty lines back, so the range need not be line aligned.
static inline uint32_t cache_clean(const void* p, uint32_t bytes) {
#ifndef NPU_HW_COHERENCE
  const uintptr_t line = NPU_CACHE_LINE;
  uintptr_t a = (uintptr_t)p & ~(line - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
  if (npu_use_cbo_range) {
    if (a >= end) return 0;
    cbo_range_clean(a, end);
    return (uint32_t)((end - a + line - 1) / line);
  }
  uint32_t n = 0;
  for (; a < end; a += line, ++n) cbo_clean((const volatile void*)a);
  return n;
#else
  (void)p; (void)bytes;
  return 0;
#endif
}

// inval drops whole lines: use it only where every line in the rounded range
// is either ours (g_C) or known clean (the RUN_Q8 output after out_prepare).
static inline uint32_t cache_inval(const void* p, uint32_t bytes) {
#ifndef NPU_HW_COHERENCE
  const uintptr_t line = NPU_CACHE_LINE;
  uintptr_t a = (uintptr_t)p & ~(line - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
  if (npu_use_cbo_range) {
    if (a >= end) return 0;
    cbo_range_inval(a, end);
    return (uint32_t)((end - a + line - 1) / line);
  }
  uint32_t n = 0;
  for (; a < end; a += line, ++n) cbo_invalidate((const volatile void*)a);
  return n;
#else
  (void)p; (void)bytes;
  return 0;
#endif
}

// Clean an operand the NPU reads in place. A range inside .rodata (the model's
// FC filters and biases) is never cleaned: the firmware is uploaded with
// JTAG-to-AXI straight into DDR (sw/upload.py), .rodata is used where it was
// loaded (no copy in crt0) and the CPU never writes it, so no cache line of it
// can be dirty. (A dirty line left by an earlier program after a CPU-only
// reset would not be fixed by a clean either: that case needs `make prog`.)
// Everything else (activations in the arena) is cleaned every time. Board
// only: the host has no _srodata and its cbo is a no-op anyway.
#if defined(__riscv) && !defined(NPU_HW_COHERENCE)
extern "C" const char _srodata[], _erodata[];
static uint32_t clean_operand(const void* p, uint32_t bytes) {
  const uintptr_t a = (uintptr_t)p;
  if (a >= (uintptr_t)_srodata && a + bytes <= (uintptr_t)_erodata) return 0;
  return cache_clean(p, bytes);
}
#else
static inline uint32_t clean_operand(const void* p, uint32_t bytes) {
  return cache_clean(p, bytes);
}
#endif

// Before RUN_Q8 writes [p, p + bytes) behind the cache (section 12.5): the
// partial first / last line may hold another tensor's dirty bytes, so it is
// cleaned (kept, now clean); every line fully inside is invalidated, so no
// dirty copy can be evicted later over the NPU's result. After the last RUN
// the caller invalidates the whole range (all lines are clean by then).
static inline void out_prepare(void* p, uint32_t bytes, NpuOpStats& st) {
#ifndef NPU_HW_COHERENCE
  const uintptr_t line = NPU_CACHE_LINE;
  const uintptr_t a = (uintptr_t)p, end = a + bytes;
  const uintptr_t lo = (a + line - 1) & ~(line - 1);   // first full line
  const uintptr_t hi = end & ~(line - 1);              // end of the last full line
  if (lo > hi) {                     // inside one line, partial at both ends
    cbo_clean((const volatile void*)(a & ~(line - 1)));
    st.clean_lines++;
    return;
  }
  if (a != lo)   { cbo_clean((const volatile void*)(lo - line)); st.clean_lines++; }
  if (end != hi) { cbo_clean((const volatile void*)hi);        st.clean_lines++; }
  if (npu_use_cbo_range) {
    if (lo < hi) cbo_range_inval(lo, hi);
  } else {
    for (uintptr_t l = lo; l < hi; l += line) cbo_invalidate((const volatile void*)l);
  }
  st.inval_lines += (hi - lo) / line;
#else
  (void)p; (void)bytes; (void)st;
#endif
}

// After the NPU has written [p, p + bytes) behind the cache, following
// out_prepare. Every full line inside was invalidated there and stays invalid
// as long as the CPU has not touched the range since (the dcache has no
// prefetch): then only the partial first / last line (cleaned, kept valid,
// now stale) is invalidated. touched: the CPU may have read the range (or a
// RUN failed): invalidate every line, as before.
static inline uint32_t out_finish(const void* p, uint32_t bytes, bool touched) {
#ifndef NPU_HW_COHERENCE
  if (touched) return cache_inval(p, bytes);
  const uintptr_t line = NPU_CACHE_LINE;
  const uintptr_t a = (uintptr_t)p, end = a + bytes;
  const uintptr_t lo = (a + line - 1) & ~(line - 1), hi = end & ~(line - 1);
  if (lo > hi) {                     // inside one line
    cbo_invalidate((const volatile void*)(a & ~(line - 1)));
    return 1;
  }
  uint32_t n = 0;
  if (a != lo)   { cbo_invalidate((const volatile void*)(lo - line)); ++n; }
  if (end != hi) { cbo_invalidate((const volatile void*)hi);        ++n; }
  return n;
#else
  (void)p; (void)bytes; (void)touched;
  return 0;
#endif
}

static inline bool ranges_overlap(const void* p, size_t n, const void* q, size_t m) {
  const uintptr_t a = (uintptr_t)p, b = (uintptr_t)q;
  return a < b + m && b < a + n;
}

// rows x K bytes (stride K) -> stride K4. Pad bytes K..K4-1 are left as they
// are: the NPU masks k >= K.
static uint32_t copy_rows(int8_t* dst, const int8_t* src, int rows, int K, int K4) {
  if (K4 == K) {
    memcpy(dst, src, (size_t)rows * K);
  } else {
    for (int r = 0; r < rows; ++r) memcpy(dst + (size_t)r * K4, src + (size_t)r * K, K);
  }
  return cache_clean(dst, (uint32_t)rows * K4);
}

typedef uint32_t __attribute__((may_alias)) u32_alias;   // word access to int8 data

static inline int min_i(int a, int b) { return a < b ? a : b; }

// -----------------------------------------------------------------------------
// Requantize: out = clamp(MultiplyByQuantizedMultiplier(acc + bias) + ofs),
// bit-exact with TFLM via the branch-free helpers in fast_math.h. Parameters
// outside their proven range use TFLM's function directly.
// -----------------------------------------------------------------------------
struct Requant {
  FastMbqm q;
  int32_t ofs, lo, hi;
  uint32_t range;              // hi - lo
};

static inline int8_t requant_one(int32_t acc, const Requant& r, bool left) {
  const int32_t x = left ? fast_mbqm<true>(acc, r.q) : fast_mbqm<false>(acc, r.q);
  return (int8_t)fast_clamp(wrap_add(x, r.ofs), r.lo, r.hi, r.range);
}

template <bool kBias, bool kLeft>
static void requant_rows(const int32_t* C, const int32_t* bias, int rows, int M,
                         int8_t* out, const Requant& r) {
  for (int n = 0; n < rows; ++n) {
    const int32_t* c = C + (size_t)n * M;
    int8_t* o = out + (size_t)n * M;
    int m = 0;
    for (; m + 4 <= M; m += 4) {
      o[m + 0] = requant_one(c[m + 0] + (kBias ? bias[m + 0] : 0), r, kLeft);
      o[m + 1] = requant_one(c[m + 1] + (kBias ? bias[m + 1] : 0), r, kLeft);
      o[m + 2] = requant_one(c[m + 2] + (kBias ? bias[m + 2] : 0), r, kLeft);
      o[m + 3] = requant_one(c[m + 3] + (kBias ? bias[m + 3] : 0), r, kLeft);
    }
    for (; m < M; ++m) o[m] = requant_one(c[m] + (kBias ? bias[m] : 0), r, kLeft);
  }
}

void npu_requantize(const int32_t* C, const int32_t* bias, int rows, int M, int8_t* out,
                    const NpuQuant& q) {
  Requant r;
  if (!fast_mbqm_init(&r.q, q.output_multiplier, q.output_shift) || q.act_min > q.act_max) {
    // Outside what the fast path proves: TFLM's own function.
    for (int n = 0; n < rows; ++n)
      for (int m = 0; m < M; ++m) {
        int32_t v = C[(size_t)n * M + m];
        if (bias) v += bias[m];
        v = tflite::MultiplyByQuantizedMultiplier(v, q.output_multiplier, q.output_shift);
        v += q.output_offset;
        if (v < q.act_min) v = q.act_min;
        if (v > q.act_max) v = q.act_max;
        out[(size_t)n * M + m] = (int8_t)v;
      }
    return;
  }
  r.ofs = q.output_offset;
  r.lo = q.act_min;
  r.hi = q.act_max;
  r.range = (uint32_t)(q.act_max - q.act_min);
  const bool left = r.q.left != 0;
  if (bias) {
    if (left) requant_rows<true, true>(C, bias, rows, M, out, r);
    else      requant_rows<true, false>(C, bias, rows, M, out, r);
  } else {
    if (left) requant_rows<false, true>(C, bias, rows, M, out, r);
    else      requant_rows<false, false>(C, bias, rows, M, out, r);
  }
}

// -----------------------------------------------------------------------------
// Shared body: out[n*M + m] = requant( sum_k (A[m][k]+ao)(B[n][k]+bo) + bias[m] )
// A is [M][K] and B is [N][K], both row-major with stride K.
// -----------------------------------------------------------------------------

// Quantization RUN_Q8 accepts (NPU_README.md section 12.3); M <= ldc, the
// offsets and the bias alignment are already checked by the caller.
static bool q8_ok(const NpuQuant& q) {
  return npu_use_q8 && q.output_multiplier >= 0 &&
         q.output_shift >= NPU_Q8_SHIFT_MIN && q.output_shift <= NPU_Q8_SHIFT_MAX &&
         q.output_offset >= NPU_Q8_OUT_MIN && q.output_offset <= NPU_Q8_OUT_MAX &&
         q.act_min >= NPU_Q8_OUT_MIN && q.act_max <= NPU_Q8_OUT_MAX && q.act_min <= q.act_max;
}

static bool report_error(uint32_t status, int mc, int K, int nc, bool q8, NpuOpStats& st) {
  if (st.run_errors++ == 0)
    printf("[NPU] %s error: status=%lu (M=%d K=%d N=%d)\n", q8 ? "RUN_Q8" : "RUN",
           (unsigned long)status, mc, K, nc);
  return false;
}

// head > 0 (RUN_Q8 only): output split by blocks of `head` columns,
// out[(m / head) * N * head + n * head + m % head], i.e. [M / head][N][head].
enum { kPadA = 1, kPadB = 2 };

// v3 Opt K: the record the NPU holds (SP_CAP) is of the tensor at src. Every
// RUN or LN_RUN from here forgets it first, so it only reaches the next call.
struct SpRecord {
  const int8_t* src;           // nullptr: none
  int N, K;
};
static SpRecord g_sp;

// padded & kPadA / kPadB: A / B already has row stride K4 and is word
// aligned (no copy, no clean: the caller cleaned it).
// padded & kOutReady (RUN_Q8 only): the caller did out_prepare on a range
// that covers out and does out_finish after the last call.
enum { kOutReady = 4 };
// padded & kCapture: record the outputs that are not -128 (SP_CAP, v3 Opt K).
// Ignored when the shape does not fit.
enum { kCapture = 8 };
// ldo > M (RUN_Q8 only, not with head): output row stride, out[n*ldo + m].
static bool matrix_times_vectors(const int8_t* A, const int32_t* bias, int M, int K,
                                 const int8_t* B, int N, int8_t* out, const NpuQuant& q,
                                 NpuOpStats& st, int head = 0, int padded = 0,
                                 int ldo = 0) {
  g_sp.src = nullptr;
  const bool a_padded = padded & kPadA, b_padded = padded & kPadB;
  if (K < 1 || K > NPU_MAX_K || M < 1 || M > NPU_MAX_LDC || N < 1) return false;
  if (head < 0 || (head > 0 && (M % head != 0 || !q8_ok(q)))) return false;
  if (ldo == 0) ldo = M;
  if (ldo < M || ldo > NPU_MAX_LDC || (ldo != M && (head > 0 || !q8_ok(q)))) return false;
  if (q.a_offset < NPU_OFS_MIN || q.a_offset > NPU_OFS_MAX ||
      q.b_offset < NPU_OFS_MIN || q.b_offset > NPU_OFS_MAX)
    return false;
  if ((uintptr_t)bias & 3u) return false;   // TFLM's int32 bias is always aligned

  const int K4 = npu_k4(K);
  const int lda = a_padded ? K4 : K;
  const bool copy_a = !a_padded && (K4 != K || ((uintptr_t)A & 3u));
  if ((a_padded && ((uintptr_t)A & 3u)) || (b_padded && ((uintptr_t)B & 3u))) return false;
  const int ldb = b_padded ? K4 : K;
  const bool copy_b = !b_padded && (K4 != K || ((uintptr_t)B & 3u));
  const bool q8 = q8_ok(q);

  // Tiles: Mc rows of A per RUN (NPU limits); Nc vectors per chunk (NPU limit,
  // g_Bpad when B is copied, and g_C for RUN). Every chunk runs all M tiles.
  int Mc = min_i(min_i(M, NPU_MAX_M), NPU_A_MAX_ROWS(K));
  if (head > 0) {   // one RUN must stay inside one block: Mc divides head
    Mc = min_i(Mc, head);
    while (head % Mc != 0) --Mc;
  }
  int Nc = min_i(N, NPU_MAX_N);
  if (!q8) Nc = min_i(Nc, NPU_C_WORDS / M);
  if (copy_b) Nc = min_i(Nc, NPU_BPAD_BYTES / K4);

  const bool cap = (padded & kCapture) && npu_use_sp && q8 && head == 0 && Mc == NPU_SP_TILE &&
                   Nc == N && N <= NPU_SP_MAX_N && M % NPU_SP_TILE == 0 && M <= NPU_MAX_K;

  if (copy_a) st.a_copies++;
  else if (!a_padded) st.clean_lines += clean_operand(A, (uint32_t)M * K4);
  if (copy_b) st.b_copies++;
  else if (!b_padded) st.clean_lines += clean_operand(B, (uint32_t)N * K4);

  npu_set_ofs(q.a_offset, q.b_offset);
  const uint32_t out_bytes = (uint32_t)(N - 1) * ldo + M;   // == N * M unless ldo > M
  const bool out_ready = (padded & kOutReady) != 0;
  if (out_ready && !q8) return false;
  if (q8) {
    if (bias) st.clean_lines += clean_operand(bias, (uint32_t)M * 4u);
    npu_set_qm(q.output_multiplier, q.output_shift);
    npu_set_qo(q.output_offset, q.act_min, q.act_max);
    if (!out_ready) out_prepare(out, out_bytes, st);
  }

  bool ok = true;
  for (int n0 = 0; n0 < N && ok; n0 += Nc) {
    const int nc = min_i(Nc, N - n0);
    const int8_t* b = B + (size_t)n0 * ldb;
    if (copy_b) {
      st.clean_lines += copy_rows((int8_t*)g_Bpad, b, nc, K, K4);
      b = (const int8_t*)g_Bpad;
    }
    npu_set_b(b);
    npu_set_nl(nc, head > 0 ? head : ldo);   // ldc = M (or ldo): bytes for RUN_Q8, words for RUN

    for (int m0 = 0; m0 < M; m0 += Mc) {
      const int mc = min_i(Mc, M - m0);
      const int8_t* a = A + (size_t)m0 * lda;
      if (copy_a) {
        st.clean_lines += copy_rows((int8_t*)g_Apad, a, mc, K, K4);
        a = (const int8_t*)g_Apad;
      }
      npu_set_a(a);
      npu_set_mk(mc, K);
      // v3 Opt G: name the next tile (the next one of this chunk, or tile 0 of
      // the next chunk) so the NPU reads it during this RUN and the next RUN
      // skips LOAD_A. A does not change during the call and was cleaned above;
      // not with copy_a, where g_Apad is rewritten for every tile.
      if (npu_use_pf && !copy_a) {
        const int m1 = m0 + Mc < M ? m0 + Mc : (n0 + Nc < N ? 0 : -1);
        if (m1 >= 0) {
          npu_set_pf(A + (size_t)m1 * lda, min_i(Mc, M - m1));
          st.prefetches++;
        }
      }
      st.runs++;
      uint32_t status;
      const uint64_t t0 = perf_get_mcycle64();
      if (q8) {
        npu_set_c(head > 0 ? out + (size_t)(m0 / head) * N * head + (size_t)n0 * head + m0 % head
                           : out + (size_t)n0 * ldo + m0);
        npu_set_bias(bias ? bias + m0 : nullptr);
        st.q8_runs++;
        if (cap) npu_sp_cap(m0 / NPU_SP_TILE);
        status = npu_run_q8();
      } else {
        npu_set_c(g_C + m0);
        status = npu_run();
      }
      st.run_cycles += perf_get_mcycle64() - t0;
      if (status != NPU_STATUS_OK) {
        ok = report_error(status, mc, K, nc, q8, st);
        break;
      }
    }
    if (!ok || q8) continue;

    st.inval_lines += cache_inval(g_C, (uint32_t)nc * M * 4u);
    const uint64_t t0 = perf_get_mcycle64();
    npu_requantize(g_C, bias, nc, M, out + (size_t)n0 * M, q);
    st.requant_cycles += perf_get_mcycle64() - t0;
  }

  // RUN_Q8 wrote out behind the cache: drop its lines (out_finish), all of
  // them after an error, before the CPU fallback writes it, or when a copy of
  // A / B (CPU reads between RUNs) may have loaded lines of out.
  if (q8 && !out_ready) {
    const bool touched =
        !ok ||
        (copy_a && ranges_overlap(A, (size_t)(M - 1) * lda + K, out, out_bytes)) ||
        (copy_b && ranges_overlap(B, (size_t)(N - 1) * ldb + K, out, out_bytes));
    st.inval_lines += out_finish(out, out_bytes, touched);
  }
  if (cap && ok) {
    g_sp.src = out;
    g_sp.N = N;
    g_sp.K = M;
  }
  return ok;
}

// Wraps one call: mcycle, phase counter deltas, call / fallback counts.
static bool run_op(NpuOpStats& st, const int8_t* A, const int32_t* bias, int M, int K,
                   const int8_t* B, int N, int8_t* out, const NpuQuant& q, int head = 0,
                   int padded = 0, int ldo = 0) {
  const uint64_t t0 = perf_get_mcycle64();
  npu_cnt_t c0, c1;
  npu_read_cnts(&c0);
  st.calls++;
  const bool ok = matrix_times_vectors(A, bias, M, K, B, N, out, q, st, head, padded, ldo);
  if (!ok) st.fallbacks++;
  npu_read_cnts(&c1);
  for (int i = 0; i < NPU_NUM_CNT; ++i) st.cnt[i] += (uint32_t)(c1.c[i] - c0.c[i]);
  st.cycles += perf_get_mcycle64() - t0;
  return ok;
}

// -----------------------------------------------------------------------------
// fully_connected: output[b*M + m]   (== reference out_c + output_depth*b)
// -----------------------------------------------------------------------------
bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q) {
  return run_op(npu_stats.fc, filter, bias, M, K, input, batches, output, q);
}

// fully_connected, output split by heads: output[(m/H)*batches*H + b*H + m%H]
bool npu_fc_int8_heads(const int8_t* input, const int8_t* filter, const int32_t* bias,
                       int8_t* output, int batches, int K, int M, int H, const NpuQuant& q) {
  if (H < 1) return false;
  return run_op(npu_stats.fc, filter, bias, M, K, input, batches, output, q, H);
}

// -----------------------------------------------------------------------------
// v3 Opt K: FC -> FC with a ReLU in between (NPU_README.md section 27)
// -----------------------------------------------------------------------------
#define NPU_SP_POOL_BYTES (8u << 20)      // BERT-Medium: 8 filters of [512][2048]
#define NPU_SP_MAX_PACKED 32
static int8_t g_sp_pool[NPU_SP_POOL_BYTES] __attribute__((aligned(NPU_SP_ROW)));
struct SpPacked {
  const int8_t* filter;
  int M, K;
  uint32_t ofs;                // in g_sp_pool
};
static struct {
  SpPacked p[NPU_SP_MAX_PACKED];
  int n;
  uint32_t used;
} g_spk;

void npu_sp_reset(void) {
  g_spk.n = 0;
  g_spk.used = 0;
  g_sp.src = nullptr;
}

static const int8_t* sp_find(const int8_t* filter, int M, int K) {
  for (int i = 0; i < g_spk.n; ++i)
    if (g_spk.p[i].filter == filter && g_spk.p[i].M == M && g_spk.p[i].K == K)
      return g_sp_pool + g_spk.p[i].ofs;
  return nullptr;
}

// d[k][m] = w[m][k] for one block of rows m < 128. 4 x 4 bytes at a time, 32
// columns (one cache line of each filter row) before the next 32.
static void sp_transpose(int8_t* d, const int8_t* w, int M, int K) {
  for (int k0 = 0; k0 < K; k0 += 32)
    for (int m = 0; m < M; m += 4) {
      const u32_alias* r0 = (const u32_alias*)(w + (size_t)m * K + k0);
      const u32_alias* r1 = (const u32_alias*)((const int8_t*)r0 + K);
      const u32_alias* r2 = (const u32_alias*)((const int8_t*)r1 + K);
      const u32_alias* r3 = (const u32_alias*)((const int8_t*)r2 + K);
      u32_alias* o = (u32_alias*)(d + (size_t)k0 * NPU_SP_ROW + m);
      for (int i = 0; i < 8; ++i, o += NPU_SP_ROW) {
        const uint32_t w0 = r0[i], w1 = r1[i], w2 = r2[i], w3 = r3[i];
        const uint32_t t01l = (w0 & 0x00ff00ffu) | ((w1 & 0x00ff00ffu) << 8);
        const uint32_t t01h = ((w0 >> 8) & 0x00ff00ffu) | (w1 & 0xff00ff00u);
        const uint32_t t23l = (w2 & 0x00ff00ffu) | ((w3 & 0x00ff00ffu) << 8);
        const uint32_t t23h = ((w2 >> 8) & 0x00ff00ffu) | (w3 & 0xff00ff00u);
        o[0]                  = (t01l & 0xffffu) | (t23l << 16);
        o[NPU_SP_ROW / 4]     = (t01h & 0xffffu) | (t23h << 16);
        o[2 * NPU_SP_ROW / 4] = (t01l >> 16) | (t23l & 0xffff0000u);
        o[3 * NPU_SP_ROW / 4] = (t01h >> 16) | (t23h & 0xffff0000u);
      }
    }
}

bool npu_sp_pack(const int8_t* filter, int M, int K) {
  if (!npu_use_sp || filter == nullptr || ((uintptr_t)filter & 3u)) return false;
  if (M < 4 || M > NPU_MAX_LDC || (M & 3) || K < NPU_SP_TILE || K > NPU_MAX_K || K % NPU_SP_TILE != 0)
    return false;
  if (sp_find(filter, M, K)) return true;
  const uint32_t block = (uint32_t)K * NPU_SP_ROW;
  const uint32_t bytes = (uint32_t)((M + NPU_SP_ROW - 1) / NPU_SP_ROW) * block;
  if (g_spk.n == NPU_SP_MAX_PACKED || bytes > NPU_SP_POOL_BYTES - g_spk.used) return false;
  int8_t* d = g_sp_pool + g_spk.used;
  for (int m = 0; m < M; m += NPU_SP_ROW)        // the last block's unused columns: never read
    sp_transpose(d + (size_t)(m / NPU_SP_ROW) * block, filter + (size_t)m * K,
                 min_i(NPU_SP_ROW, M - m), K);
  cache_clean(d, bytes);
  SpPacked& e = g_spk.p[g_spk.n++];
  e.filter = filter;
  e.M = M;
  e.K = K;
  e.ofs = g_spk.used;
  g_spk.used += bytes;
  return true;
}

bool npu_fc_int8_cap(const int8_t* input, const int8_t* filter, const int32_t* bias,
                     int8_t* output, int batches, int K, int M, const NpuQuant& q) {
  return run_op(npu_stats.fc, filter, bias, M, K, input, batches, output, q, 0, kCapture);
}

static bool fc_sp_body(const int8_t* wt, const int32_t* bias, int8_t* out, int N, int K, int M,
                       const NpuQuant& q, NpuOpStats& st) {
  if (bias) st.clean_lines += clean_operand(bias, (uint32_t)M * 4u);
  npu_set_ofs(0, 128);
  npu_set_qm(q.output_multiplier, q.output_shift);
  npu_set_qo(q.output_offset, q.act_min, q.act_max);
  npu_set_nl(N, M);
  out_prepare(out, (uint32_t)N * M, st);
  bool ok = true;
  for (int m = 0; m < M && ok; m += NPU_SP_ROW) {
    const int mc = min_i(NPU_SP_ROW, M - m);
    npu_set_a(wt + (size_t)(m / NPU_SP_ROW) * K * NPU_SP_ROW);
    npu_set_c(out + m);
    npu_set_mk(mc, K);
    npu_set_bias(bias ? bias + m : nullptr);
    st.runs++;
    st.sp_runs++;
    const uint64_t t0 = perf_get_mcycle64();
    const uint32_t status = npu_run_sp();
    st.run_cycles += perf_get_mcycle64() - t0;
    // PARAM_ERR on the first block: the NPU dropped the record (more than
    // NPU_SP_MAX_NZ nonzeros). Not an error, the dense FC runs.
    if (status == NPU_STATUS_PARAM_ERR && m == 0) ok = false;
    else if (status != NPU_STATUS_OK) ok = report_error(status, mc, K, N, true, st);
  }
  st.inval_lines += out_finish(out, (uint32_t)N * M, !ok);
  return ok;
}

bool npu_fc_int8_sp(const int8_t* input, const int8_t* filter, const int32_t* bias,
                    int8_t* output, int batches, int K, int M, const NpuQuant& q) {
  const bool have = g_sp.src != nullptr && g_sp.src == input && g_sp.N == batches && g_sp.K == K;
  g_sp.src = nullptr;
  if (!npu_use_sp || !have || !q8_ok(q) || q.a_offset != 0 || q.b_offset != 128 ||
      ((uintptr_t)bias & 3u) || M > NPU_MAX_LDC ||
      ranges_overlap(input, (size_t)batches * K, output, (size_t)batches * M))
    return false;                  // overlap: the dense FC could not run after an error
  const int8_t* wt = sp_find(filter, M, K);
  if (wt == nullptr) return false;
  NpuOpStats& st = npu_stats.fc;
  const uint64_t t0 = perf_get_mcycle64();
  npu_cnt_t c0, c1;
  npu_read_cnts(&c0);
  st.calls++;
  const bool ok = fc_sp_body(wt, bias, output, batches, K, M, q, st);
  if (!ok) st.fallbacks++;
  npu_read_cnts(&c1);
  for (int i = 0; i < NPU_NUM_CNT; ++i) st.cnt[i] += (uint32_t)(c1.c[i] - c0.c[i]);
  st.cycles += perf_get_mcycle64() - t0;
  return ok;
}

// -----------------------------------------------------------------------------
// batch_matmul slice: out[j*lhs_rows + i]   (== reference idx = lhs_rows*j + i)
// -----------------------------------------------------------------------------
bool npu_bmm_int8(const int8_t* lhs, const int8_t* rhs, int8_t* out, int lhs_rows,
                  int rhs_cols, int K, const NpuQuant& q) {
  return run_op(npu_stats.bmm, lhs, nullptr, lhs_rows, K, rhs, rhs_cols, out, q);
}

// -----------------------------------------------------------------------------
// batch_matmul with the second operand not transposed (TFLM adj_y = false):
// for every batch b, out_b[r*ldo + c] = sum_k (y_b[k*C + c] + a_offset) *
// (x_b[r*K + k] + b_offset), with x_b = x + b*R*K, y_b = y + b*K*C and
// out_b = out + b*out_bstride. y_b^T is built straight into g_Apad with row
// stride K4 (one transposing copy instead of TFLM's TransposeRowsColumns plus
// the padded copy of A). When every batch fits, all of x goes to g_Bpad and
// all of y^T to g_Apad before the first RUN; then the output may overlap the
// inputs (stage_all requires that, else nothing is written and false).
// -----------------------------------------------------------------------------
// a[c*K4 + k] = y[k*C + c]. Word-aligned y with C % 4 == 0: 4x4 blocks, four
// word loads (rows k..k+3, columns c..c+3) and four word stores (rows c..c+3
// of a, columns k..k+3); a's rows are word aligned (K4 % 4 == 0).

static uint32_t vt_drop_lines(const void* p, uint32_t bytes);   // v3 Opt F, below

static void build_yt(int8_t* a, const int8_t* y, int C, int K, int K4) {
  int k0 = 0;
  if (((uintptr_t)y & 3u) == 0 && (C & 3) == 0) {
    for (; k0 + 4 <= K; k0 += 4) {
      const u32_alias* r0 = (const u32_alias*)(y + (size_t)k0 * C);
      const u32_alias* r1 = (const u32_alias*)((const int8_t*)r0 + C);
      const u32_alias* r2 = (const u32_alias*)((const int8_t*)r1 + C);
      const u32_alias* r3 = (const u32_alias*)((const int8_t*)r2 + C);
      for (int c = 0; c < C; c += 4) {
        const uint32_t w0 = r0[c >> 2], w1 = r1[c >> 2], w2 = r2[c >> 2], w3 = r3[c >> 2];
        // little endian: byte j of wi is y[k0 + i][c + j]; output row c + j
        // gets bytes (w0_j, w1_j, w2_j, w3_j)
        const uint32_t t01l = (w0 & 0x00ff00ffu) | ((w1 & 0x00ff00ffu) << 8);   // j=0,2
        const uint32_t t01h = ((w0 >> 8) & 0x00ff00ffu) | (w1 & 0xff00ff00u);  // j=1,3
        const uint32_t t23l = (w2 & 0x00ff00ffu) | ((w3 & 0x00ff00ffu) << 8);
        const uint32_t t23h = ((w2 >> 8) & 0x00ff00ffu) | (w3 & 0xff00ff00u);
        u32_alias* d = (u32_alias*)(a + (size_t)c * K4 + k0);
        const size_t s = (size_t)K4 >> 2;
        d[0] = (t01l & 0xffffu) | (t23l << 16);
        d[s] = (t01h & 0xffffu) | (t23h << 16);
        d[2 * s] = (t01l >> 16) | (t23l & 0xffff0000u);
        d[3 * s] = (t01h >> 16) | (t23h & 0xffff0000u);
      }
    }
  }
  for (int c = 0; c < C; ++c) {
    int8_t* d = a + (size_t)c * K4;
    const int8_t* src = y + c;
    for (int k = k0; k < K; ++k) d[k] = src[(size_t)k * C];
  }
}

bool npu_bmm_int8_kn_batch(const int8_t* x, const int8_t* y, int8_t* out, int batches, int R,
                           int C, int K, const NpuQuant& q, size_t out_bstride, int ldo,
                           bool stage_all, const int8_t* x_staged, bool x_staged_clean,
                           const int8_t* y_t) {
  if (batches < 1 || R < 1 || C < 1 || K < 1 || K > NPU_MAX_K || C > NPU_MAX_M) return false;
  if (ldo != 0 && ldo < C) return false;
  const int K4 = npu_k4(K);
  const size_t ya = (size_t)C * K4, xb = (size_t)R * K4;
  if (y_t && ((uintptr_t)y_t & 3u)) return false;
  if (!y_t && ya > NPU_APAD_BYTES) return false;
  const bool all_y = y_t || ya * batches <= NPU_APAD_BYTES;
  if (x_staged && ((uintptr_t)x_staged & 3u)) return false;
  const bool all_x = x_staged || xb * batches <= NPU_BPAD_BYTES;
  if (stage_all && (!all_x || !all_y)) return false;
  NpuOpStats& st = npu_stats.bmm;
  int8_t* A = y_t ? (int8_t*)y_t : (int8_t*)g_Apad;
  int8_t* B = x_staged ? (int8_t*)x_staged : (int8_t*)g_Bpad;
  if (y_t) {        // written by the NPU (npu_fc_int8_vt): nothing to do
  } else if (all_y) {
    for (int b = 0; b < batches; ++b) build_yt(A + b * ya, y + (size_t)b * K * C, C, K, K4);
    st.a_copies += batches;
    st.clean_lines += cache_clean(A, (uint32_t)(ya * batches));
  }
  if (x_staged) {   // written by the CPU (ATTN) unless x_staged_clean
    if (!x_staged_clean) st.clean_lines += cache_clean(B, (uint32_t)(xb * batches));
  } else if (all_x) {
    for (int b = 0; b < batches; ++b)
      st.clean_lines += copy_rows(B + b * xb, x + (size_t)b * R * K, R, K, K4);
    st.b_copies += batches;
  }
  // RUN_Q8 with everything staged: the CPU touches nothing between the RUNs,
  // so when the batches' outputs tile one range with no gap (BMM_OUT: rows
  // of batches * C; or [batches][R][C]), prepare / finish it once instead of
  // once per batch (each batch's range spans nearly all of BMM_OUT's).
  const int L = ldo > 0 ? ldo : C;
  const bool merged_rows = out_bstride == (size_t)C && L == batches * C;
  const bool stacked = L == C && out_bstride == (size_t)R * C;
  const bool one_out = q8_ok(q) && all_x && all_y && (merged_rows || stacked);
  const uint32_t all_bytes = (uint32_t)(merged_rows ? (size_t)R * L : (size_t)batches * R * C);
  if (one_out) out_prepare(out, all_bytes, st);
  for (int b = 0; b < batches; ++b) {
    const int8_t* a = A + (all_y ? b * ya : 0);
    if (!all_y) {
      build_yt(A, y + (size_t)b * K * C, C, K, K4);
      st.a_copies++;
      st.clean_lines += cache_clean(A, (uint32_t)ya);
    }
    const int8_t* bx = all_x ? B + b * xb : x + (size_t)b * R * K;
    // v3 Opt G: with all_y every batch's A is in place before the loop and
    // nothing writes it during the loop: read the next one during this RUN.
    // matrix_times_vectors has one tile here, so it sends no SET_PF itself.
    if (npu_use_pf && all_y && b + 1 < batches) {
      npu_set_pf(A + (b + 1) * ya, C);
      st.prefetches++;
    }
    if (run_op(st, a, nullptr, C, K, bx, R, out + b * out_bstride, q, 0,
               kPadA | (all_x ? kPadB : 0) | (one_out ? kOutReady : 0), ldo))
      continue;
    npu_set_pf(nullptr, 0);   // run_op may have returned before its RUN
    if (one_out) st.inval_lines += out_finish(out, all_bytes, true);
    if (!stage_all) return false;   // inputs untouched: the caller falls back
    // Everything is staged, but the output may already have overwritten x or
    // y: finish from the staged copies on the CPU (the failed RUN_Q8's output
    // lines were invalidated by matrix_times_vectors or above).
    for (int bb = b; bb < batches; ++bb)
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
          const int8_t* av = A + bb * ya + (size_t)c * K4;
          const int8_t* bv = B + bb * xb + (size_t)r * K4;
          int32_t acc = 0;
          for (int k = 0; k < K; ++k) acc += (av[k] + q.a_offset) * (bv[k] + q.b_offset);
          int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, q.output_multiplier,
                                                            q.output_shift) + q.output_offset;
          v = v < q.act_min ? q.act_min : v;
          v = v > q.act_max ? q.act_max : v;
          out[bb * out_bstride + (size_t)r * L + c] = (int8_t)v;
        }
    // The loop only read these; NPU-written ones had no line before it and
    // their owners count on that (fusion.cc g_staged, g_vt): drop the lines.
    if (x_staged && x_staged_clean) st.inval_lines += cache_inval(B, (uint32_t)(xb * batches));
    if (y_t) st.inval_lines += vt_drop_lines(y_t, (uint32_t)(ya * batches));
    return true;
  }
  if (one_out) st.inval_lines += out_finish(out, all_bytes, false);
  return true;
}

// -----------------------------------------------------------------------------
// v3 Opt F: fully_connected the other way round, output transposed.
//   out[b][m] = requant(sum_k (in[b][k] + b_off) (W[m][k] + a_off) + bias[m])
// RUN_Q8 with A = in (batches rows), B = W rows (M vectors) and bias[n]
// (NPU_README.md section 22) writes vt[m*ld + b]. The NPU packs two A rows
// per DSP only with a zero A offset, so in's offset b_off moves to the bias:
//   bias'[m] = bias[m] + b_off * (sum_k W[m][k] + K * a_off)
// (exact in int32, wrapping or not). The sums come from one RUN with B = a
// zero vector and offsets (a_off, 1), once per filter (cached).
// -----------------------------------------------------------------------------
#define NPU_VT_BYTES   (1 << 16)    // [512][128]: BERT's V^T
#define NPU_VT_SLOTS   16
#define NPU_VT_MAX_M   NPU_BIAS_VEC_MAX_N

static uint32_t g_vt[NPU_VT_BYTES / 4] __attribute__((aligned(NPU_CACHE_LINE)));
static uint32_t g_zero[NPU_MAX_K / 4] __attribute__((aligned(NPU_CACHE_LINE)));

struct VtBias {
  const int8_t* w;
  const int32_t* bias;
  int32_t a_off, b_off, M, K;
  int32_t v[NPU_VT_MAX_M] __attribute__((aligned(NPU_CACHE_LINE)));
};
struct VtCache {               // one struct: .bss (see fusion.cc's State)
  int n;
  bool zero_clean;
  // no line of g_vt is in the D-cache: only the NPU writes g_vt, and the CPU
  // drops the lines after reading it (vt_drop_lines). false at boot (crt0
  // zeroed .bss through the cache): the first call does out_prepare.
  bool vt_no_lines;
  VtBias slot[NPU_VT_SLOTS];
};
static VtCache g_vtc __attribute__((aligned(NPU_CACHE_LINE)));

// After the CPU read part of g_vt: drop those lines (clean, since only the
// NPU writes g_vt) so the next npu_fc_int8_vt can skip out_prepare.
static uint32_t vt_drop_lines(const void* p, uint32_t bytes) {
  if ((const uint32_t*)p != g_vt) return 0;
  return cache_inval(p, bytes);
}

// bias' for this filter, computed on first use. nullptr: a RUN failed.
static const int32_t* vt_bias(const int8_t* W, const int32_t* bias, int M, int K,
                              const NpuQuant& q, NpuOpStats& st) {
  for (int i = 0; i < g_vtc.n; ++i) {
    const VtBias& s = g_vtc.slot[i];
    if (s.w == W && s.bias == bias && s.a_off == q.a_offset && s.b_off == q.b_offset &&
        s.M == M && s.K == K)
      return s.v;
  }
  if (g_vtc.n >= NPU_VT_SLOTS) return nullptr;   // more filters than BERT has
  if (!g_vtc.zero_clean) {                       // .bss: crt0 may have left dirty lines
    st.clean_lines += cache_clean(g_zero, sizeof(g_zero));
    g_vtc.zero_clean = true;
  }
  // sums[m] = sum_k (W[m][k] + a_off) * (0 + 1), into g_C (RUN, int32)
  const int K4 = npu_k4(K);
  const int Mc = min_i(min_i(M, NPU_MAX_M), NPU_A_MAX_ROWS(K));
  st.clean_lines += clean_operand(W, (uint32_t)M * K4);
  npu_set_ofs(q.a_offset, 1);
  npu_set_b(g_zero);
  for (int m0 = 0; m0 < M; m0 += Mc) {
    const int mc = min_i(Mc, M - m0);
    npu_set_a(W + (size_t)m0 * K4);
    npu_set_mk(mc, K);
    npu_set_nl(1, mc);
    npu_set_c(g_C + m0);
    st.runs++;
    const uint32_t status = npu_run();
    if (status != NPU_STATUS_OK) {
      report_error(status, mc, K, 1, false, st);
      return nullptr;
    }
  }
  st.inval_lines += cache_inval(g_C, (uint32_t)M * 4u);
  VtBias& s = g_vtc.slot[g_vtc.n++];
  s.w = W;
  s.bias = bias;
  s.a_off = q.a_offset;
  s.b_off = q.b_offset;
  s.M = M;
  s.K = K;
  for (int m = 0; m < M; ++m)
    s.v[m] = (int32_t)((uint32_t)(bias ? bias[m] : 0) + (uint32_t)q.b_offset * (uint32_t)g_C[m]);
  st.clean_lines += cache_clean(s.v, (uint32_t)M * 4u);
  return s.v;
}

static bool fc_vt_body(const int8_t* input, const int8_t* filter, const int32_t* bias,
                       int batches, int K, int M, const NpuQuant& q, NpuOpStats& st) {
  g_sp.src = nullptr;
  if (!npu_use_vt || !q8_ok(q)) return false;
  if (batches < 1 || batches > NPU_MAX_M || M < 1 || M > NPU_VT_MAX_M || K < 1 ||
      K > NPU_MAX_K || (K & 3) || batches > NPU_A_MAX_ROWS(K))
    return false;
  const int ld = npu_k4(batches);
  if ((size_t)M * ld > NPU_VT_BYTES) return false;
  if (((uintptr_t)input | (uintptr_t)filter | (uintptr_t)bias) & 3u) return false;
  if (q.a_offset < NPU_OFS_MIN || q.a_offset > NPU_OFS_MAX ||
      q.b_offset < NPU_OFS_MIN || q.b_offset > NPU_OFS_MAX)
    return false;
  const int32_t* bv = vt_bias(filter, bias, M, K, q, st);
  if (bv == nullptr) return false;

  st.clean_lines += clean_operand(input, (uint32_t)batches * K);
  int8_t* vt = (int8_t*)g_vt;
  const uint32_t out_bytes = (uint32_t)(M - 1) * ld + batches;
  npu_set_ofs(0, q.a_offset);                   // A = input (offset folded), B = W
  npu_set_qm(q.output_multiplier, q.output_shift);
  npu_set_qo(q.output_offset, q.act_min, q.act_max);
  if (!g_vtc.vt_no_lines) {                     // first call: crt0's lines
    out_prepare(vt, NPU_VT_BYTES, st);
    g_vtc.vt_no_lines = true;
  }
  npu_set_a(input);
  npu_set_mk(batches, K);
  npu_set_b(filter);
  npu_set_nl(M, ld);
  npu_set_c(vt);
  npu_set_bias_vec(bv);
  st.runs++;
  st.q8_runs++;
  const uint64_t t0 = perf_get_mcycle64();
  const uint32_t status = npu_run_q8();
  st.run_cycles += perf_get_mcycle64() - t0;
  st.inval_lines += out_finish(vt, out_bytes, status != NPU_STATUS_OK);
  if (status != NPU_STATUS_OK) return report_error(status, batches, K, M, true, st);
  return true;
}

void npu_fc_vt_unpack(int8_t* dst, int heads, int N, int H) {
  const int ld = npu_k4(N);
  const int8_t* vt = (const int8_t*)g_vt;
  for (int h = 0; h < heads; ++h)
    for (int n = 0; n < N; ++n)
      for (int d = 0; d < H; ++d)
        dst[((size_t)h * N + n) * H + d] = vt[(size_t)(h * H + d) * ld + n];
  vt_drop_lines(vt, (uint32_t)heads * H * ld);
}

void npu_fc_vt_cache_reset(void) { g_vtc.n = 0; }

// -----------------------------------------------------------------------------
// fully_connected with equal input rows: compute row 0, copy it on the NPU.
// The copy is RUN_Q8 with K = 4 on g_zero (A rows and B vectors all 0, offsets
// 0): x = 0 + bias[m], bias[m] = 2 * row[m], and multiplier 2^30 with shift 0 is
// exactly 1/2 in TFLM's rounding, so it writes row[m] to every output row.
// -----------------------------------------------------------------------------
#define NPU_REP_MAX (NPU_MAX_K / 4)   // M rows of A and N vectors of B, 4 bytes each, in g_zero
static int8_t  g_rep_row[NPU_REP_MAX] __attribute__((aligned(NPU_CACHE_LINE)));
static int32_t g_rep_bias[NPU_REP_MAX] __attribute__((aligned(NPU_CACHE_LINE)));

bool npu_fc_int8_repeat(const int8_t* input, const int8_t* filter, const int32_t* bias,
                        int8_t* output, int rows, int K, int M, const NpuQuant& q) {
  if (rows < 1 || rows > NPU_REP_MAX || M < 1 || M > NPU_REP_MAX) return false;
  NpuOpStats& st = npu_stats.fc;
  if (!run_op(st, filter, bias, M, K, input, 1, g_rep_row, q)) return false;
  for (int m = 0; m < M; ++m) g_rep_bias[m] = 2 * g_rep_row[m];
  if (!g_vtc.zero_clean) {                       // .bss: crt0 may have left dirty lines
    st.clean_lines += cache_clean(g_zero, sizeof(g_zero));
    g_vtc.zero_clean = true;
  }
  const NpuQuant one = {0, 0, 0, 1 << 30, 0, -128, 127};
  if (!run_op(st, (const int8_t*)g_zero, g_rep_bias, M, 4, (const int8_t*)g_zero, rows, output,
              one, 0, kPadA | kPadB))
    for (int r = 0; r < rows; ++r) memcpy(output + (size_t)r * M, g_rep_row, (size_t)M);
  return true;
}

void npu_cache_drop(void* p, uint32_t bytes) { npu_stats.sm.inval_lines += cache_inval(p, bytes); }

bool npu_fc_int8_vt(const int8_t* input, const int8_t* filter, const int32_t* bias,
                    int batches, int K, int M, const NpuQuant& q, const int8_t** vt, int* ld) {
  NpuOpStats& st = npu_stats.fc;
  const uint64_t t0 = perf_get_mcycle64();
  npu_cnt_t c0, c1;
  npu_read_cnts(&c0);
  st.calls++;
  const bool ok = fc_vt_body(input, filter, bias, batches, K, M, q, st);
  if (!ok) st.fallbacks++;
  npu_read_cnts(&c1);
  for (int i = 0; i < NPU_NUM_CNT; ++i) st.cnt[i] += (uint32_t)(c1.c[i] - c0.c[i]);
  st.cycles += perf_get_mcycle64() - t0;
  if (ok) {
    *vt = (const int8_t*)g_vt;
    *ld = npu_k4(batches);
  }
  return ok;
}

bool npu_bmm_int8_kn(const int8_t* x, const int8_t* y, int8_t* out, int R, int C, int K,
                     const NpuQuant& q, int ldo) {
  return npu_bmm_int8_kn_batch(x, y, out, 1, R, C, K, q, 0, ldo, false, nullptr);
}

// -----------------------------------------------------------------------------
// Opt 5: residual ADD + LayerNorm (NPU_README.md section 14.5)
// -----------------------------------------------------------------------------
static bool ln_field_ok(int field, int32_t v) {
  switch (field) {
    case NPU_LN_F_IN1_OFS:
    case NPU_LN_F_IN2_OFS:   return v >= NPU_LN_OFS_MIN && v <= NPU_LN_OFS_MAX;
    case NPU_LN_F_OUT_OFS:   return v >= -128 && v <= 127;
    case NPU_LN_F_IN1_MULT:
    case NPU_LN_F_IN2_MULT:
    case NPU_LN_F_OUT_MULT:  return v >= 0;
    default:                 return v >= -31 && v <= 0;   // shifts
  }
}

static bool ln_is_mul(int op) {
  return op == NPU_LN_OP_MUL_A || op == NPU_LN_OP_MUL_B || op == NPU_LN_OP_MUL_C;
}
static bool ln_mul_field(int f) {
  return f == NPU_LN_F_IN1_OFS || f == NPU_LN_F_IN2_OFS || f == NPU_LN_F_OUT_OFS ||
         f == NPU_LN_F_OUT_MULT || f == NPU_LN_F_OUT_SHIFT;
}

// NPU_LN_TEST_FAULT=p (host tests only): pass p runs, then reports an AXI
// error, so the fallbacks run; for p = 3 out has been written by then.
static inline uint32_t ln_run(int pass) {
  uint32_t status = npu_ln_run(pass);
#ifdef NPU_LN_TEST_FAULT
  if (pass == NPU_LN_TEST_FAULT) status = 1;
#endif
  return status;
}

// LN phases in NpuOpStats::cnt (printed as setup / rows / out): CSR setup and
// input cleans, the per-row CPU steps after passes 1 and 2, out_prepare and
// the final inval.
static int layernorm_body(const NpuLnJob& j, NpuOpStats& st) {
  const uint64_t t_setup = perf_get_mcycle64();
  const int R = j.rows, C = j.cols;
  const uintptr_t align = (uintptr_t)j.in1 | (uintptr_t)j.out | (uintptr_t)j.gamma |
                          (uintptr_t)j.beta | (j.add ? (uintptr_t)j.in2 : 0);
  if (R < 1 || R > NPU_LN_MAX_ROWS || C < 4 || C > NPU_LN_MAX_COLS || (C & 3) || (align & 3) ||
      !j.mean_of_sum || !j.rs_of_sum)
    return NPU_LN_NOT_RUN;
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f)
      if ((!ln_is_mul(op) || ln_mul_field(f)) && !ln_field_ok(f, j.q[op][f])) return NPU_LN_NOT_RUN;

  npu_ln_set_ptr(NPU_LN_IN1, j.in1);
  npu_ln_set_ptr(NPU_LN_IN2, j.add ? j.in2 : j.in1);
  npu_ln_set_ptr(NPU_LN_OUT, j.out);
  npu_ln_set_ptr(NPU_LN_GAMMA, j.gamma);
  npu_ln_set_ptr(NPU_LN_BETA, j.beta);
  npu_ln_set(NPU_LN_ROWS, R);
  npu_ln_set(NPU_LN_COLS, C);
  // v3 Opt I: per-row MEAN / VAR in the NPU (k, b within the 43 / 53 bits it uses)
  bool mq[2];
  uint32_t flags = j.add ? NPU_LN_FLAG_ADD : 0u;
  for (int i = 0; i < 2; ++i) {
    const int64_t kl = (int64_t)1 << 42, bl = (int64_t)1 << 52;
    mq[i] = npu_use_ln_mq && j.mq_ok[i] && j.mq_k[i] > -kl && j.mq_k[i] < kl && j.mq_b[i] > -bl &&
            j.mq_b[i] < bl && j.mq_zp[i] >= -128 && j.mq_zp[i] <= 127 && (i == 0 || j.rs_of_var);
    if (!mq[i]) continue;
    flags |= i == 0 ? NPU_LN_FLAG_MQ_MEAN : NPU_LN_FLAG_MQ_VAR;
    npu_ln_set(NPU_LN_MQ_K_LO(i), (int32_t)(uint32_t)(uint64_t)j.mq_k[i]);
    npu_ln_set(NPU_LN_MQ_K_HI(i), (int32_t)(uint32_t)((uint64_t)j.mq_k[i] >> 32));
    npu_ln_set(NPU_LN_MQ_B_LO(i), (int32_t)(uint32_t)(uint64_t)j.mq_b[i]);
    npu_ln_set(NPU_LN_MQ_B_HI(i), (int32_t)(uint32_t)((uint64_t)j.mq_b[i] >> 32));
  }
  flags |= NPU_LN_FLAGS_ZP(mq[0] ? j.mq_zp[0] : 0, mq[1] ? j.mq_zp[1] : 0);
  npu_ln_set(NPU_LN_FLAGS, (int32_t)flags);
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f)
      if (!ln_is_mul(op) || ln_mul_field(f)) npu_ln_set(NPU_LN_Q(op, f), j.q[op][f]);

  const uint32_t n = (uint32_t)R * (uint32_t)C;
  st.clean_lines += clean_operand(j.in1, n);
  if (j.add) st.clean_lines += clean_operand(j.in2, n);
  st.clean_lines += clean_operand(j.gamma, (uint32_t)C);
  st.clean_lines += clean_operand(j.beta, (uint32_t)C);
  st.cnt[NPU_CNT_LOAD_A] += perf_get_mcycle64() - t_setup;

  // pass 1: X = ADD(in1, in2), S = row sums -> MEAN
  uint64_t t0 = perf_get_mcycle64();
  uint32_t status = ln_run(1);
  st.run_cycles += perf_get_mcycle64() - t0;
  st.runs++;
  if (status != 0) { st.run_errors++; return NPU_LN_NOT_RUN; }
  uint64_t t_rows = perf_get_mcycle64();
  if (mq[0]) {
    // the NPU wrote MEAN[r] for the rows it could decide
    st.mq_rows += (uint32_t)R;
    for (int r = 0; r < R; ++r) {
      if (npu_ln_rd_q(r) & 0x100u) continue;
      npu_ln_set_mean(r, j.mean_of_sum(j.ctx, npu_ln_rd_sum(r)));
      st.mq_cpu_rows++;
    }
  } else {
    for (int r = 0; r < R; ++r) npu_ln_set_mean(r, j.mean_of_sum(j.ctx, npu_ln_rd_sum(r)));
  }
  st.cnt[NPU_CNT_LOAD_B] += perf_get_mcycle64() - t_rows;

  // pass 2: S = row sums of SQD(X, MEAN) -> RS
  t0 = perf_get_mcycle64();
  status = ln_run(2);
  st.run_cycles += perf_get_mcycle64() - t0;
  st.runs++;
  if (status != 0) { st.run_errors++; return NPU_LN_NOT_RUN; }
  t_rows = perf_get_mcycle64();
  if (mq[1]) st.mq_rows += (uint32_t)R;
  for (int r = 0; r < R; ++r) {
    int8_t rs;
    bool ok;
    uint32_t q = 0;
    if (mq[1]) q = npu_ln_rd_q(r);
    if (q & 0x100u) {
      ok = j.rs_of_var(j.ctx, (int8_t)q, &rs);
    } else {
      if (mq[1]) st.mq_cpu_rows++;
      ok = j.rs_of_sum(j.ctx, npu_ln_rd_sum(r), &rs);
    }
    if (!ok) return NPU_LN_NOT_RUN;
    npu_ln_set_rs(r, rs);
  }
  st.cnt[NPU_CNT_LOAD_B] += perf_get_mcycle64() - t_rows;

  // pass 3 writes out behind the cache (section 14.4)
  const uint64_t t_out = perf_get_mcycle64();
  out_prepare(j.out, n, st);
  st.cnt[NPU_CNT_WRITE_C] += perf_get_mcycle64() - t_out;
  t0 = perf_get_mcycle64();
  status = ln_run(3);
  st.run_cycles += perf_get_mcycle64() - t0;
  st.runs++;
  t0 = perf_get_mcycle64();
  // the CPU did not touch out during pass 3 (only an error needs every line)
  st.inval_lines += out_finish(j.out, n, status != 0);
  st.cnt[NPU_CNT_WRITE_C] += perf_get_mcycle64() - t0;
  if (status != 0) { st.run_errors++; return NPU_LN_OUT_BAD; }
  return NPU_LN_OK;
}

// -----------------------------------------------------------------------------
// v3 Opt E: softmax rows (NPU_README.md section 21)
// -----------------------------------------------------------------------------
static uint32_t g_smtab[NPU_SM_TAB_BYTES / 4] __attribute__((aligned(NPU_CACHE_LINE)));

static bool softmax_body(const int8_t* x, int8_t* out, int rows, int cols, int stride, bool repeat,
                         const int8_t lut[256], const int32_t exp0[256], bool out_no_lines,
                         NpuOpStats& st) {
  if (!npu_use_sm || rows < 1 || rows > NPU_SM_MAX_ROWS || cols < 1 || cols > NPU_SM_MAX_COLS ||
      stride < cols || stride >= 65536 || (stride & 3) || (((uintptr_t)x | (uintptr_t)out) & 3))
    return false;
  const uint32_t in_bytes = (uint32_t)(repeat ? 1 : rows) * (uint32_t)cols;
  const uint32_t out_bytes = (uint32_t)(rows - 1) * (uint32_t)stride + (uint32_t)cols;
  if (ranges_overlap(x, in_bytes, out, out_bytes)) return false;

  const uint64_t t_setup = perf_get_mcycle64();
  memcpy(g_smtab, lut, 256);
  memcpy((uint8_t*)g_smtab + 256, exp0, 1024);   // int32 little endian, as SM_LOAD reads it
  st.clean_lines += cache_clean(g_smtab, NPU_SM_TAB_BYTES);
  st.clean_lines += clean_operand(x, in_bytes);
  if (!out_no_lines) out_prepare(out, out_bytes, st);
  npu_sm_set_ptr(NPU_SM_SRC, x);
  npu_sm_set_ptr(NPU_SM_DST, out);
  npu_sm_set(NPU_SM_STRIDE, stride);
  npu_sm_set(NPU_SM_COLS, cols);
  npu_sm_set(NPU_SM_ROWS, rows);
  npu_sm_set(NPU_SM_MODE, repeat ? 1 : 0);
  st.cnt[NPU_CNT_LOAD_A] += perf_get_mcycle64() - t_setup;

  const uint64_t t0 = perf_get_mcycle64();
  uint32_t status = npu_sm_load(g_smtab);
  st.runs++;
  if (status == NPU_STATUS_OK) {
    status = npu_sm_run();
    st.runs++;
  }
  st.run_cycles += perf_get_mcycle64() - t0;
  const uint64_t t1 = perf_get_mcycle64();
  // the CPU did not touch out during SM_RUN (only an error needs every line)
  st.inval_lines += out_finish(out, out_bytes, status != NPU_STATUS_OK);
  st.cnt[NPU_CNT_WRITE_C] += perf_get_mcycle64() - t1;
  if (status != NPU_STATUS_OK) {
    st.run_errors++;
    return false;
  }
  return true;
}

bool npu_softmax_rows(const int8_t* x, int8_t* out, int rows, int cols, int stride, bool repeat,
                      const int8_t lut[256], const int32_t exp0[256], bool out_no_lines) {
  NpuOpStats& st = npu_stats.sm;
  const uint64_t t0 = perf_get_mcycle64();
  st.calls++;
  const bool ok = softmax_body(x, out, rows, cols, stride, repeat, lut, exp0, out_no_lines, st);
  if (!ok) st.fallbacks++;
  st.cycles += perf_get_mcycle64() - t0;
  return ok;
}

int npu_layernorm(const NpuLnJob& job) {
  g_sp.src = nullptr;              // LN_RUN overwrites the record (v3 Opt K)
  NpuOpStats& st = npu_stats.ln;
  const uint64_t t0 = perf_get_mcycle64();
  st.calls++;
  const int r = layernorm_body(job, st);
  if (r != NPU_LN_OK) st.fallbacks++;
  st.cycles += perf_get_mcycle64() - t0;
  return r;
}

