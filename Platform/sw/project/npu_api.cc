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

uint64_t npu_clean_skipped_lines;

void npu_reset_stats(void) {
  npu_stats = NpuStats();
  npu_clean_skipped_lines = 0;
}

// -----------------------------------------------------------------------------
// Known-clean ranges (section 14.15). Each entry is [lo, hi). Dropping an entry
// is always safe (the operand is then cleaned as before); adding one is safe
// only right after the NPU wrote the range behind the cache.
// -----------------------------------------------------------------------------
const int kKnown = 32;
struct KnownClean {
  uintptr_t lo[kKnown], hi[kKnown];
  int n;
};
static KnownClean g_known;   // a struct: .bss (zeroed), not .sbss

#ifdef NPU_SW_EMU
// Host check: each entry keeps a copy of its bytes from when the NPU wrote
// them. A skipped clean whose bytes differ means the CPU wrote them without
// a forget: on the board that write could still sit dirty in the cache.
#include <stdlib.h>
static uint8_t* g_known_copy[kKnown];
uint32_t npu_known_clean_violations;
static void known_copy_drop(int i) { free(g_known_copy[i]); g_known_copy[i] = nullptr; }
#endif

static void known_remove(int i) {
#ifdef NPU_SW_EMU
  known_copy_drop(i);
#endif
  for (int k = i + 1; k < g_known.n; ++k) {
    g_known.lo[k - 1] = g_known.lo[k];
    g_known.hi[k - 1] = g_known.hi[k];
#ifdef NPU_SW_EMU
    g_known_copy[k - 1] = g_known_copy[k];
    g_known_copy[k] = nullptr;
#endif
  }
  g_known.n--;
}

void npu_known_clean_reset(void) {
  while (g_known.n > 0) known_remove(g_known.n - 1);
}

void npu_known_clean_forget(const void* p, size_t bytes) {
  const uintptr_t a = (uintptr_t)p, e = a + bytes;
  for (int i = g_known.n - 1; i >= 0; --i)
    if (g_known.lo[i] < e && a < g_known.hi[i]) known_remove(i);
}

static void known_clean_add(const void* p, size_t bytes) {
  if (bytes == 0) return;
  if (g_known.n == kKnown) known_remove(0);   // full: drop the oldest
  g_known.lo[g_known.n] = (uintptr_t)p;
  g_known.hi[g_known.n] = (uintptr_t)p + bytes;
#ifdef NPU_SW_EMU
  g_known_copy[g_known.n] = (uint8_t*)malloc(bytes);
  if (g_known_copy[g_known.n]) memcpy(g_known_copy[g_known.n], p, bytes);
#endif
  g_known.n++;
}

static bool known_clean(const void* p, uint32_t bytes) {
  const uintptr_t a = (uintptr_t)p, e = a + bytes;
  for (int i = 0; i < g_known.n; ++i)
    if (g_known.lo[i] <= a && e <= g_known.hi[i]) {
#ifdef NPU_SW_EMU
      if (g_known_copy[i] && memcmp(g_known_copy[i] + (a - g_known.lo[i]), p, bytes) != 0) {
        if (npu_known_clean_violations++ == 0)
          printf("[NPU] known-clean VIOLATION: %lu bytes at %p changed since the NPU wrote them\n",
                 (unsigned long)bytes, p);
      }
#endif
      return true;
    }
  return false;
}

static void print_u64(uint64_t v) {
  // newlib-nano printf may lack %llu: print in two 9-digit halves
  const uint32_t hi = (uint32_t)(v / 1000000000ull), lo = (uint32_t)(v % 1000000000ull);
  if (hi) printf("%lu%09lu", (unsigned long)hi, (unsigned long)lo);
  else    printf("%lu", (unsigned long)lo);
}

static void print_op_stats(const char* name, const NpuOpStats& s) {
  printf("[NPU] %-3s calls=%lu fallbacks=%lu runs=%lu q8_runs=%lu errors=%lu copies_a=%lu "
         "copies_b=%lu\n",
         name, (unsigned long)s.calls, (unsigned long)s.fallbacks, (unsigned long)s.runs,
         (unsigned long)s.q8_runs, (unsigned long)s.run_errors, (unsigned long)s.a_copies,
         (unsigned long)s.b_copies);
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
  printf("\n");
}

void npu_print_stats(void) {
  print_op_stats("fc", npu_stats.fc);
  print_op_stats("bmm", npu_stats.bmm);
  print_op_stats("ln", npu_stats.ln);
  printf("[NPU] known clean: skipped_clean_lines=");
  print_u64(npu_clean_skipped_lines);
  printf("\n");
}

// -----------------------------------------------------------------------------
// Static buffers (32-byte aligned and sized in whole cache lines, so cbo on
// them never touches unrelated data). .bss lives in DDR (runtime/linker.ld).
// -----------------------------------------------------------------------------
#define NPU_C_WORDS    (1 << 18)          // 1 MB int32: [125][2048] (FFN up) in one chunk
#define NPU_APAD_BYTES NPU_A_BUF_BYTES    // one A tile, M * K4 <= 64 KB
#define NPU_BPAD_BYTES (1 << 18)          // 256 KB: [125][2048] in one chunk

static int32_t  g_C[NPU_C_WORDS] __attribute__((aligned(NPU_CACHE_LINE)));
static uint32_t g_Apad[NPU_APAD_BYTES / 4] __attribute__((aligned(NPU_CACHE_LINE)));
static uint32_t g_Bpad[NPU_BPAD_BYTES / 4] __attribute__((aligned(NPU_CACHE_LINE)));

// -----------------------------------------------------------------------------
// Cache maintenance (no-ops when HW does it or on the host). Both return the
// number of lines touched, for npu_stats.
// -----------------------------------------------------------------------------
// clean only writes dirty lines back, so the range need not be line aligned.
static inline uint32_t cache_clean(const void* p, uint32_t bytes) {
#ifndef NPU_HW_COHERENCE
  const uintptr_t line = NPU_CACHE_LINE;
  uintptr_t a = (uintptr_t)p & ~(line - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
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
  if (known_clean(p, bytes)) {
    npu_clean_skipped_lines += (bytes + NPU_CACHE_LINE - 1) / NPU_CACHE_LINE;
    return 0;
  }
  return cache_clean(p, bytes);
}
#else
static inline uint32_t clean_operand(const void* p, uint32_t bytes) {
  if (known_clean(p, bytes)) {   // the host counts the lines it would skip
    npu_clean_skipped_lines += (bytes + NPU_CACHE_LINE - 1) / NPU_CACHE_LINE;
    return 0;
  }
  return cache_clean(p, bytes);
}
#endif

// Before RUN_Q8 writes [p, p + bytes) behind the cache (section 12.5): the
// partial first / last line may hold another tensor's dirty bytes, so it is
// cleaned (kept, now clean); every line fully inside is invalidated, so no
// dirty copy can be evicted later over the NPU's result. After the last RUN
// the caller invalidates the whole range (all lines are clean by then).
static inline void out_prepare(void* p, uint32_t bytes, NpuOpStats& st) {
  // the NPU is about to change these bytes: entries over them are dropped
  // (still clean, but the host check compares bytes)
  npu_known_clean_forget(p, bytes);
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
  for (uintptr_t l = lo; l < hi; l += line) cbo_invalidate((const volatile void*)l);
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

// padded & kPadA / kPadB: A / B already has row stride K4 and is word
// aligned (no copy, no clean: the caller cleaned it).
// ldo > M (RUN_Q8 only, not with head): output row stride, out[n*ldo + m].
static bool matrix_times_vectors(const int8_t* A, const int32_t* bias, int M, int K,
                                 const int8_t* B, int N, int8_t* out, const NpuQuant& q,
                                 NpuOpStats& st, int head = 0, int padded = 0,
                                 int ldo = 0) {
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
  int Mc = min_i(min_i(M, NPU_MAX_M), NPU_A_BUF_BYTES / K4);
  if (head > 0) {   // one RUN must stay inside one block: Mc divides head
    Mc = min_i(Mc, head);
    while (head % Mc != 0) --Mc;
  }
  int Nc = min_i(N, NPU_MAX_N);
  if (!q8) Nc = min_i(Nc, NPU_C_WORDS / M);
  if (copy_b) Nc = min_i(Nc, NPU_BPAD_BYTES / K4);

  if (copy_a) st.a_copies++;
  else if (!a_padded) st.clean_lines += clean_operand(A, (uint32_t)M * K4);
  if (copy_b) st.b_copies++;
  else if (!b_padded) st.clean_lines += clean_operand(B, (uint32_t)N * K4);

  npu_set_ofs(q.a_offset, q.b_offset);
  const uint32_t out_bytes = (uint32_t)(N - 1) * ldo + M;   // == N * M unless ldo > M
  if (q8) {
    if (bias) st.clean_lines += clean_operand(bias, (uint32_t)M * 4u);
    npu_set_qm(q.output_multiplier, q.output_shift);
    npu_set_qo(q.output_offset, q.act_min, q.act_max);
    out_prepare(out, out_bytes, st);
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
      st.runs++;
      uint32_t status;
      const uint64_t t0 = perf_get_mcycle64();
      if (q8) {
        npu_set_c(head > 0 ? out + (size_t)(m0 / head) * N * head + (size_t)n0 * head + m0 % head
                           : out + (size_t)n0 * ldo + m0);
        npu_set_bias(bias ? bias + m0 : nullptr);
        st.q8_runs++;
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
  if (q8) {
    const bool touched =
        !ok ||
        (copy_a && ranges_overlap(A, (size_t)(M - 1) * lda + K, out, out_bytes)) ||
        (copy_b && ranges_overlap(B, (size_t)(N - 1) * ldb + K, out, out_bytes));
    st.inval_lines += out_finish(out, out_bytes, touched);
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
// The output is known clean after a RUN_Q8 call that succeeded (RUN: the CPU
// requantized it). Its bytes are [output, output + batches * M) either way.
bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q) {
  const bool ok = run_op(npu_stats.fc, filter, bias, M, K, input, batches, output, q);
  if (ok && q8_ok(q)) known_clean_add(output, (size_t)batches * M);
  return ok;
}

// fully_connected, output split by heads: output[(m/H)*batches*H + b*H + m%H]
bool npu_fc_int8_heads(const int8_t* input, const int8_t* filter, const int32_t* bias,
                       int8_t* output, int batches, int K, int M, int H, const NpuQuant& q) {
  if (H < 1) return false;
  const bool ok = run_op(npu_stats.fc, filter, bias, M, K, input, batches, output, q, H);
  if (ok) known_clean_add(output, (size_t)batches * M);   // heads: RUN_Q8 only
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
typedef uint32_t __attribute__((may_alias)) u32_alias;   // word access to int8 data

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
                           bool stage_all, const int8_t* x_staged) {
  if (batches < 1 || R < 1 || C < 1 || K < 1 || K > NPU_MAX_K || C > NPU_MAX_M) return false;
  if (ldo != 0 && ldo < C) return false;
  const int K4 = npu_k4(K);
  const size_t ya = (size_t)C * K4, xb = (size_t)R * K4;
  if (ya > NPU_APAD_BYTES) return false;
  const bool all_y = ya * batches <= NPU_APAD_BYTES;
  if (x_staged && ((uintptr_t)x_staged & 3u)) return false;
  const bool all_x = x_staged || xb * batches <= NPU_BPAD_BYTES;
  if (stage_all && (!all_x || !all_y)) return false;
  NpuOpStats& st = npu_stats.bmm;
  int8_t* A = (int8_t*)g_Apad;
  int8_t* B = x_staged ? (int8_t*)x_staged : (int8_t*)g_Bpad;
  if (all_y) {
    for (int b = 0; b < batches; ++b) build_yt(A + b * ya, y + (size_t)b * K * C, C, K, K4);
    st.a_copies += batches;
    st.clean_lines += cache_clean(A, (uint32_t)(ya * batches));
  }
  if (x_staged) {   // written by the CPU (ATTN): only needs cleaning
    st.clean_lines += cache_clean(B, (uint32_t)(xb * batches));
  } else if (all_x) {
    for (int b = 0; b < batches; ++b)
      st.clean_lines += copy_rows(B + b * xb, x + (size_t)b * R * K, R, K, K4);
    st.b_copies += batches;
  }
  for (int b = 0; b < batches; ++b) {
    const int8_t* a = A + (all_y ? b * ya : 0);
    if (!all_y) {
      build_yt(A, y + (size_t)b * K * C, C, K, K4);
      st.a_copies++;
      st.clean_lines += cache_clean(A, (uint32_t)ya);
    }
    const int8_t* bx = all_x ? B + b * xb : x + (size_t)b * R * K;
    if (run_op(st, a, nullptr, C, K, bx, R, out + b * out_bstride, q, 0,
               kPadA | (all_x ? kPadB : 0), ldo))
      continue;
    if (!stage_all) return false;   // inputs untouched: the caller falls back
    // Everything is staged, but the output may already have overwritten x or
    // y: finish from the staged copies on the CPU (the failed RUN_Q8's output
    // lines were invalidated by matrix_times_vectors).
    const int L = ldo > 0 ? ldo : C;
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
    return true;
  }
  return true;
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
  npu_ln_set(NPU_LN_FLAGS, j.add ? 1 : 0);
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
  for (int r = 0; r < R; ++r) npu_ln_set_mean(r, j.mean_of_sum(j.ctx, npu_ln_rd_sum(r)));
  st.cnt[NPU_CNT_LOAD_B] += perf_get_mcycle64() - t_rows;

  // pass 2: S = row sums of SQD(X, MEAN) -> RS
  t0 = perf_get_mcycle64();
  status = ln_run(2);
  st.run_cycles += perf_get_mcycle64() - t0;
  st.runs++;
  if (status != 0) { st.run_errors++; return NPU_LN_NOT_RUN; }
  t_rows = perf_get_mcycle64();
  for (int r = 0; r < R; ++r) {
    int8_t rs;
    if (!j.rs_of_sum(j.ctx, npu_ln_rd_sum(r), &rs)) return NPU_LN_NOT_RUN;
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
  known_clean_add(j.out, n);
  return NPU_LN_OK;
}

int npu_layernorm(const NpuLnJob& job) {
  NpuOpStats& st = npu_stats.ln;
  const uint64_t t0 = perf_get_mcycle64();
  st.calls++;
  const int r = layernorm_body(job, st);
  if (r != NPU_LN_OK) st.fallbacks++;
  st.cycles += perf_get_mcycle64() - t0;
  return r;
}

