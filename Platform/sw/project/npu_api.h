// =============================================================================
// npu_api.h  —  AAML 2026 Final Project: SW side of the NPU (interface v2 + Opt 3)
// =============================================================================
// Both ops are written as "matrix A x N vectors B" on the NPU:
//
//   npu_fc_int8  : fully_connected int8 (reference_integer_ops::FullyConnected)
//                  A = filter [M][K], one vector per batch row of the input
//   npu_bmm_int8 : one 2-D slice of reference_ops::BatchMatMul<int8_t,int32_t>
//                  A = lhs [lhs_rows][K], one vector per rhs row
//
// In both TFLM kernels the math is
//     acc = sum_k (A[m][k] + a_offset) * (B[k] + b_offset)
// with a_offset = params.weights_offset and b_offset = params.input_offset.
// (Note: micro batch_matmul.cc passes RHS first, so inside the reference the
//  "lhs" gets weights_offset — we follow the reference exactly.)
// With RUN_Q8 (Opt 3, NPU_README.md section 12) the NPU also adds the bias,
// requantizes and writes the int8 output tensor itself. When the quantization
// is outside RUN_Q8's limits (section 12.3) the driver uses RUN instead: the
// NPU writes int32 acc and the CPU adds the bias and requantizes (section 5).
//
// Both return false when the shape or the offsets do not fit, or the NPU
// reported an error; the caller then runs the original reference loops.
// =============================================================================
#ifndef NPU_API_H
#define NPU_API_H

#include <stdint.h>
#include <stddef.h>

#include "npu_cmd.h"

struct NpuQuant {
  int32_t a_offset;            // added to the matrix operand (weights_offset)
  int32_t b_offset;            // added to the vector operand (input_offset)
  int32_t output_offset;
  int32_t output_multiplier;
  int     output_shift;
  int32_t act_min;
  int32_t act_max;
};

// fully_connected:  input [batches][K], filter [M][K], bias [M] (nullable),
//                   output [batches][M]
bool npu_fc_int8(const int8_t* input, const int8_t* filter, const int32_t* bias,
                 int8_t* output, int batches, int K, int M, const NpuQuant& q);

// The same with the output split into blocks of H columns (M % H == 0):
// output[(m / H) * batches * H + b * H + m % H], i.e. [M / H][batches][H], the
// layout of RESHAPE [batches, M / H, H] + TRANSPOSE [1, 0, 2]. RUN_Q8 only:
// false (output possibly partly written) when it cannot be used; there is no
// CPU fallback here, the caller runs the ops unfused.
bool npu_fc_int8_heads(const int8_t* input, const int8_t* filter, const int32_t* bias,
                       int8_t* output, int batches, int K, int M, int H, const NpuQuant& q);

// fully_connected whose `rows` input rows are all equal: reads only row 0
// ([K]) and writes output [rows][M], every row the same. The NPU computes one
// row, then copies it: RUN_Q8 with A = B = 0 and bias[m] = 2 * that row
// (requantize by exactly 1/2), so no weight is read and no row is computed twice.
// Needs M <= 512 and rows <= 512. The output may overlap the input. false:
// output not written (a failed copy is finished by the CPU, not reported).
bool npu_fc_int8_repeat(const int8_t* input, const int8_t* filter, const int32_t* bias,
                        int8_t* output, int rows, int K, int M, const NpuQuant& q);

// v3 Opt K (NPU_README.md section 27): two fully_connected in a row, the first
// with a ReLU (output zero point -128), the second reading its output.
//   npu_sp_pack     (Prepare, once per filter): keeps a transposed copy of the
//                   second FC's filter, [ceil(M / 128)][K][128]. false: not
//                   packed (shape or no room), the FC just runs as before.
//   npu_fc_int8_cap: npu_fc_int8 that also records which outputs are not -128.
//   npu_fc_int8_sp : the second FC, from that record; its input tensor is only
//                   used to check that the record is of it. false: no record or
//                   no packed filter, or the NPU reported an error (output
//                   possibly partly written): run npu_fc_int8.
// The caller runs the second FC right after the first (the record is of the
// tensor as the first FC wrote it); every other npu_* call drops the record.
bool npu_sp_pack(const int8_t* filter, int M, int K);
bool npu_fc_int8_cap(const int8_t* input, const int8_t* filter, const int32_t* bias,
                     int8_t* output, int batches, int K, int M, const NpuQuant& q);
bool npu_fc_int8_sp(const int8_t* input, const int8_t* filter, const int32_t* bias,
                    int8_t* output, int batches, int K, int M, const NpuQuant& q);
// Forget every packed filter. Tests that reuse memory clear it, as above.
void npu_sp_reset(void);

// batch_matmul slice: lhs [lhs_rows][K], rhs [rhs_cols][K],
//                     out[j * lhs_rows + i]
bool npu_bmm_int8(const int8_t* lhs, const int8_t* rhs, int8_t* out,
                  int lhs_rows, int rhs_cols, int K, const NpuQuant& q);

// batch_matmul slice whose second operand is [K][C] (not transposed, TFLM's
// adj_y = false): x [R][K], y [K][C], out [R][C]; a_offset goes with y and
// b_offset with x (as npu_bmm_int8 after TFLM's TransposeRowsColumns).
// ldo > C (RUN_Q8 only): output rows ldo bytes apart, out[r*ldo + c]; used to
// write one head's slice straight into [R][heads * C].
bool npu_bmm_int8_kn(const int8_t* x, const int8_t* y, int8_t* out, int R, int C, int K,
                     const NpuQuant& q, int ldo = 0);
// All batches of such a BMM: x [batches][R][K], y [batches][K][C]; batch b's
// output starts at out + b * out_bstride, rows ldo bytes apart (0: C).
// stage_all: copy every operand into the driver's buffers before the first
// RUN, so the output may overlap x and y; false without writing anything when
// they do not fit (x: 256 KB padded, y: 64 KB padded).
// x_staged (nullable): x already padded, batch b's row r at
// x_staged + (b*R + r) * K4, word aligned, written by the CPU (it is cleaned
// here, not copied); x is then not read.
// x_staged_clean: x_staged has no dirty cache line (the NPU wrote it), no clean.
// y_t (v3 Opt F): y already transposed, y_b^T = y_t + b*C*K4 with rows K4
// apart (npu_fc_int8_vt); y is not read.
bool npu_bmm_int8_kn_batch(const int8_t* x, const int8_t* y, int8_t* out, int batches, int R,
                           int C, int K, const NpuQuant& q, size_t out_bstride, int ldo,
                           bool stage_all, const int8_t* x_staged = nullptr,
                           bool x_staged_clean = false, const int8_t* y_t = nullptr);

// v3 Opt F: fully_connected run the other way round (A = input, B = filter
// rows, bias[n]): writes the transposed output vt[m*ld + b] = output[b][m]
// to an internal buffer, ld = round_up(batches, 4); *vt and *ld tell where.
// in_offset is folded into the bias (cached per filter) so the NPU can pack.
// Needs batches <= 256, M <= 512, K % 4 == 0, RUN_Q8. false: nothing written.
bool npu_fc_int8_vt(const int8_t* input, const int8_t* filter, const int32_t* bias,
                    int batches, int K, int M, const NpuQuant& q, const int8_t** vt, int* ld);
// The last npu_fc_int8_vt result as the FC_HEADS tensor:
// dst[(h * N + n) * H + d] = output[n][h * H + d], for heads * H <= M rows.
void npu_fc_vt_unpack(int8_t* dst, int heads, int N, int H);
// Invalidate every D-cache line of [p, p + bytes) without writing back: only
// for a buffer whose contents do not matter (fusion.cc's g_staged at first use).
void npu_cache_drop(void* p, uint32_t bytes);
// The bias cache of npu_fc_int8_vt assumes a filter never changes at the same
// address (model weights). Tests that reuse memory clear it.
void npu_fc_vt_cache_reset(void);

// out[n*M + m] = clamp(MultiplyByQuantizedMultiplier(C[n*M + m] + bias[m])
//                      + output_offset), n < rows; bias may be nullptr.
// Bit-exact with TFLM; used by both ops above, exposed for the host test.
void npu_requantize(const int32_t* C, const int32_t* bias, int rows, int M, int8_t* out,
                    const NpuQuant& q);

// Opt 5 (NPU_README.md section 14): residual ADD + LayerNorm in three LN_RUN
// passes. q[op][field] are the NPU_LN_Q parameters (section 14.2); MUL ops use
// fields 0, 1, 2, 7, 8 only. Between the passes the CPU turns each row's sum
// into the int8 MEAN (mean_of_sum, pass 1) and into the int8 RS
// (rs_of_sum, pass 2: second MEAN, eps ADD and RSQRT; false stops the job
// before anything is written). out may overlap in1 / in2.
struct NpuLnJob {
  const int8_t* in1;
  const int8_t* in2;            // used when add
  int8_t* out;
  const int8_t* gamma;
  const int8_t* beta;
  int rows, cols;
  bool add;
  int32_t q[NPU_LN_NUM_OPS][NPU_LN_NUM_FIELDS];
  int8_t (*mean_of_sum)(void* ctx, int32_t sum);
  bool (*rs_of_sum)(void* ctx, int32_t sum, int8_t* rs);
  void* ctx;
  // v3 Opt I (NPU_README.md section 25): the NPU quantizes the row sums of
  // pass 1 (i = 0, MEAN) and pass 2 (i = 1, VAR) itself when mq_ok[i]: k, b,
  // zero point are MeanQuant::k, ::b, ::out_zp of a MeanQuant with ::fast.
  // Rows it cannot decide still go through mean_of_sum / rs_of_sum.
  bool mq_ok[2];
  int64_t mq_k[2], mq_b[2];
  int32_t mq_zp[2];
  bool (*rs_of_var)(void* ctx, int8_t var, int8_t* rs);   // RS from the VAR (needed for mq_ok[1])
};
// NPU_LN_OK: out written. NPU_LN_NOT_RUN: nothing written (parameters outside
// section 14.2, a pass 1 / 2 error, or rs_of_sum said stop): run the ops on
// the CPU. NPU_LN_OUT_BAD: pass 3 failed, out may be partly written (and so
// may in1 / in2 where they overlap out).
enum { NPU_LN_OK = 0, NPU_LN_NOT_RUN = 1, NPU_LN_OUT_BAD = 2 };
int npu_layernorm(const NpuLnJob& job);

// v3 Opt E (NPU_README.md section 21): softmax rows on the NPU, with the int8
// chain in front folded into lut (lut[x + 128]) and exp0 from
// fast_softmax_exp0. x: rows_in * cols int8 packed (rows_in = repeat ? 1 :
// rows), word aligned; row r of the result goes to out + r * stride (stride a
// multiple of 4, >= cols). repeat: only row 0 of x is read and computed, and
// written to all rows. The bytes between rows (stride - cols) are not written
// by the NPU but may lose dirty CPU data (out_prepare drops whole lines): the
// caller must not keep anything there. x and the rows must not overlap.
// false: nothing run (outside the limits or npu_use_sm is off), or the NPU
// reported an error (out possibly partly written): run the CPU path.
// out_no_lines (v3 Opt F): no cache line of the out range is present (the
// CPU has not touched it since out_prepare / the NPU last wrote it), so
// out_prepare is skipped.
bool npu_softmax_rows(const int8_t* x, int8_t* out, int rows, int cols, int stride, bool repeat,
                      const int8_t lut[256], const int32_t exp0[256], bool out_no_lines = false);

// Statistics for the report / debugging, one set per op type.
// runs counts every RUN and RUN_Q8; q8_runs only the RUN_Q8 ones.
// cycles is mcycle over the whole call; run_cycles and requant_cycles are the
// parts spent blocked in RUN and in bias + requantize (the rest is checks,
// padded copies and cbo). clean_lines / inval_lines count cbo.clean /
// cbo.inval (constant filters are cleaned only on first use). cnt[] sums the
// NPU phase counters (READ_CNT deltas, NPU_CNT_* order) over all calls. On the host the C model fills cnt[] with
// ideal cycles and mcycle reads 0.
struct NpuOpStats {
  uint32_t calls, fallbacks;
  uint32_t runs, run_errors;
  uint32_t q8_runs;                // RUNs done as RUN_Q8 (also counted in runs)
  uint32_t a_copies, b_copies;     // calls that copied A / B to a K4-stride buffer
  uint32_t prefetches;             // RUNs sent with SET_PF (v3 Opt G)
  uint32_t sp_runs;                // fc: RUN_SP (also counted in runs, v3 Opt K)
  uint32_t mq_rows, mq_cpu_rows;   // ln: rows quantized by the NPU / of those left to the CPU (v3 Opt I)
  uint64_t cycles, run_cycles, requant_cycles;
  uint64_t clean_lines, inval_lines;
  uint64_t cnt[NPU_NUM_CNT];
};
struct NpuStats {
  NpuOpStats fc, bmm, ln;   // ln: runs = LN_RUN passes, calls = LayerNorms
  NpuOpStats sm;            // runs = SM_LOAD + SM_RUN, calls = npu_softmax_rows
};
extern NpuStats npu_stats;

// true (default): use RUN_Q8 whenever section 12.3 allows it. false: always
// RUN + CPU requantize (the v2 flow), for A/B measurements and the host test.
extern bool npu_use_q8;
// true (default): npu_softmax_rows uses the NPU. false: it always returns
// false, so the attention softmax stays on the CPU (A/B measurements).
extern bool npu_use_sm;
// true (default): npu_fc_int8_vt uses the NPU. false: it always returns false
// (the V FC and probs x V BATCH_MATMUL go back to FC_HEADS + build_yt).
extern bool npu_use_vt;
// true (default): when an FC or BATCH_MATMUL has more than one RUN, each RUN
// names the next A tile with SET_PF (v3 Opt G) so the NPU reads it while it
// computes. false: no SET_PF (A/B measurements).
extern bool npu_use_pf;
// v3 Opt H: cache_clean / cache_inval / out_prepare use the cbo range
// instruction (one per range) instead of one cbo per line. Needs the Opt H
// bitstream; false = one cbo per line (any bitstream).
extern bool npu_use_cbo_range;
// v3 Opt I: true (default): LayerNorm lets the NPU quantize the MEAN and VAR
// of each row (needs the Opt I bitstream). false: the CPU does every row.
extern bool npu_use_ln_mq;
// v3 Opt K: true (default): npu_fc_int8_cap records and npu_fc_int8_sp uses it
// (needs the Opt K bitstream). false: both FCs run as plain npu_fc_int8.
extern bool npu_use_sp;
void npu_reset_stats(void);
void npu_print_stats(void);

#endif  // NPU_API_H
