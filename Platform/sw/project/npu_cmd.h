// =============================================================================
// npu_cmd.h  —  AAML 2026 Final Project: HW/SW interface of the NPU (v2)
// =============================================================================
// Commands, limits and SW wrappers only. The full specification (data formats,
// RUN semantics, quantization split, coherence, SW flow) is in NPU_README.md.
// Any interface change: update NPU_README.md + this file, bump NPU_IF_VERSION.
//
// One RUN = one A tile (M rows x K) against N vectors (tokens):
//   C[n*ldc + m] = sum_{k<K} (A[m][k] + a_off) * (B[n][k] + b_off)   (int32)
// A and B are plain row-major int8 with row stride K4 = round_up(K, 4) bytes.
// READ_CNT reads 4 free-running phase cycle counters (LOAD_A, LOAD_B,
// COMPUTE, WRITE_C) for profiling.
// Opt 3 (funct7 = 1): RUN_Q8 also adds bias, requantizes like TFLM's
// MultiplyByQuantizedMultiplier and writes int8 C (NPU_README.md section 12).
// Opt 5 (funct7 = 2): residual ADD + LayerNorm in three LN_RUN passes, the CPU
// computes each row's mean and rs in between (NPU_README.md section 14).
// v3 Opt E (funct7 = 4): attention softmax rows, int8 -> int8, with the
// MUL / mask ADD / ADD chain in front folded into one 256-entry table
// (NPU_README.md section 21).
// v3 Opt F: SET_BIAS rs2 = 1 indexes the bias by vector (bias[n], N <= 512)
// for FCs run with A = activations and B = weights (NPU_README.md section 22).
// v3 Opt G (funct7 = 8): SET_PF names the next A tile; the next RUN reads it
// into the other A bank while it computes, and the RUN after that skips
// LOAD_A when its A matches (NPU_README.md section 23).
// v3 Opt I: at the end of LN pass 1 / 2 the NPU quantizes each row's S to
// MEAN / VAR with mean_quant's Q32 test; rows it cannot decide are left to
// the CPU (NPU_README.md section 25).
// v3 Opt K (funct7 = 8, funct3 = 1, 2): SP_CAP makes a RUN_Q8 also record its
// nonzero outputs inside the NPU; RUN_SP is the FC that reads them, and only
// loads and multiplies the weight columns that meet a nonzero
// (NPU_README.md section 27).
// =============================================================================
#ifndef NPU_CMD_H
#define NPU_CMD_H

#include <stdint.h>

#define NPU_IF_VERSION 9   // 2 + funct7 = 1 (Opt 3) + funct7 = 2 (Opt 5) + funct7 = 4 (v3 Opt E)
                           // + SET_BIAS rs2 (v3 Opt F) + funct7 = 8 (v3 Opt G) + LN_RD_Q (v3 Opt I)
                           // + SP_CAP, RUN_SP (v3 Opt K)

// ---- Commands: cfu_raw_op(funct3, funct7 = 0, rs1, rs2) -> rd ---------------
#define NPU_F3_SET_A   0   // rs1 = byte address of A tile row 0         rd = 0
#define NPU_F3_SET_B   1   // rs1 = byte address of B row 0              rd = 0
#define NPU_F3_SET_C   2   // rs1 = byte address of C[0][0] (int32)      rd = 0
#define NPU_F3_SET_MK  3   // rs1 = M (rows), rs2 = K (depth)            rd = 0
#define NPU_F3_RUN     4   // see above; BLOCKING                        rd = status
#define NPU_F3_SET_NL  5   // rs1 = N (vectors), rs2 = ldc (C row stride, words)
#define NPU_F3_SET_OFS 6   // rs1 = a_off, rs2 = b_off (signed 32-bit)   rd = 0
#define NPU_F3_READ_CNT 7  // rs1 = counter index (below)                rd = counter

// ---- Opt 3 commands: cfu_raw_op(funct3, funct7 = 1, rs1, rs2) ----------------
// The NPU decodes only bit 0 of funct7. With funct7 = 1, funct3 0/1/2/4 below
// replace SET_A/B/C/RUN; funct3 3/5/6/7 are the same as with funct7 = 0, so
// SET_A/B/C/MK/NL/OFS are shared between RUN and RUN_Q8.
#define NPU_F7_Q8        1
#define NPU_F3_SET_BIAS  0  // rs1 = byte address of bias[0] (int32), 0 = no bias
                            // rs2 = bias index (v3 Opt F, below)
#define NPU_F3_SET_QM    1  // rs1 = output_multiplier, rs2 = output_shift
#define NPU_F3_SET_QO    2  // rs1 = output_offset, rs2 = act_min[15:0] | act_max[31:16]
#define NPU_F3_RUN_Q8    4  // int8 C, ldc in bytes; BLOCKING        rd = status
#define NPU_BIAS_ROW     0  // SET_BIAS rs2: x = acc + bias[m]
#define NPU_BIAS_VEC     1  // SET_BIAS rs2: x = acc + bias[n], needs N <= NPU_BIAS_VEC_MAX_N
                            // (other rs2 values: RUN_Q8 returns status 2)
#define NPU_BIAS_VEC_MAX_N 512

// ---- Opt 5 commands (LayerNorm): cfu_raw_op(funct3, funct7 = 2, rs1, rs2) ----
// funct7 bit 1 selects these (bit 0 is then ignored). funct3 = 7 stays
// READ_CNT for any funct7; funct3 = 6 does nothing and returns 0.
#define NPU_F7_LN          2
#define NPU_F3_LN_SET      0  // rs1 = parameter index (below), rs2 = value       rd = 0
#define NPU_F3_LN_RUN      1  // rs1 = pass 1, 2 or 3; BLOCKING                   rd = status
#define NPU_F3_LN_RD_SUM   2  // rs1 = row (< 128, else rd = 0)                   rd = S[row]
#define NPU_F3_LN_SET_MEAN 3  // rs1 = row (< 128, else ignored), rs2 = mean      rd = 0
#define NPU_F3_LN_SET_RS   4  // rs1 = row (< 128, else ignored), rs2 = rs        rd = 0
#define NPU_F3_LN_RD_Q     5  // rs1 = row (< 128, else rd = 0)  rd = OK[row] << 8 | (uint8_t)Q[row]
                              // (v3 Opt I; Q = 0 when OK = 0)

// LN_SET indices. Values are kept after LN_RUN. Other indices are ignored.
// Send the addresses (0-4) with npu_ln_set_ptr: the C model keeps host pointers.
#define NPU_LN_IN1      0   // byte address of input 1, R*C int8 (word aligned)
#define NPU_LN_IN2      1   // input 2 of the residual ADD (word aligned if used)
#define NPU_LN_OUT      2   // R*C int8 output (word aligned)
#define NPU_LN_GAMMA    3   // C int8 (word aligned)
#define NPU_LN_BETA     4   // C int8 (word aligned)
#define NPU_LN_ROWS     5   // R in [1, 128]
#define NPU_LN_COLS     6   // C in [4, 512], multiple of 4
#define NPU_LN_FLAGS    7   // bit 0: pass 1 adds input 2; v3 Opt I: bits 1, 2, 8-23 below;
                            // other bits not checked, send 0
// v3 Opt I: per-row quantizer 0 (MEAN, end of pass 1) and 1 (VAR, end of
// pass 2). v = S * k + b is (S * scale / n + bias) * 2^32, k and b from
// mean_quant_init (MeanQuant::k, ::b, only when MeanQuant::fast). The NPU uses
// k = sign-extended {K_HI[10:0], K_LO} (43 bits) and b = sign-extended
// {B_HI[20:0], B_LO} (53 bits); mean_quant_init keeps |k| < 2^42, |b| < 2^52.
#define NPU_LN_MQ_K_LO(i) (8 + 4 * (i))
#define NPU_LN_MQ_K_HI(i) (9 + 4 * (i))
#define NPU_LN_MQ_B_LO(i) (10 + 4 * (i))
#define NPU_LN_MQ_B_HI(i) (11 + 4 * (i))
#define NPU_LN_FLAG_ADD     1u
#define NPU_LN_FLAG_MQ_MEAN 2u   // pass 1 ends with Q[r] = MEAN, written to MEAN[r] when OK
#define NPU_LN_FLAG_MQ_VAR  4u   // pass 2 ends with Q[r] = VAR
#define NPU_LN_FLAGS_ZP(zp_mean, zp_var) \
  ((uint32_t)(uint8_t)(int8_t)(zp_mean) << 8 | (uint32_t)(uint8_t)(int8_t)(zp_var) << 16)
#define NPU_LN_Q(op, field) (16 + 16 * (op) + (field))   // quantization parameter

// Ops (TFLM int8 kernels, activation range fixed to [-128, 127]):
#define NPU_LN_OP_ADD    0  // pass 1: X = ADD(in1, in2)
#define NPU_LN_OP_SQD    1  // pass 2: SQUARED_DIFFERENCE(X, MEAN[r]), summed per row
#define NPU_LN_OP_MUL_A  2  // pass 3: m12 = MUL(RS[r], gamma[c])
#define NPU_LN_OP_MUL_B  3  //         m13 = MUL(X, m12)
#define NPU_LN_OP_MUL_C  4  //         m14 = MUL(MEAN[r], m12)
#define NPU_LN_OP_SUB    5  //         s15 = SUB(beta[c], m14)
#define NPU_LN_OP_ADD_E  6  //         out = ADD(m13, s15)
#define NPU_LN_NUM_OPS   7
// Fields (offset = TFLM input/output offset, mult/shift = TFLM multiplier/shift).
// MUL uses IN1_OFS, IN2_OFS, OUT_OFS, OUT_MULT and OUT_SHIFT only.
#define NPU_LN_F_IN1_OFS    0   // [-128, 128]
#define NPU_LN_F_IN2_OFS    1   // [-128, 128]
#define NPU_LN_F_OUT_OFS    2   // [-128, 127]
#define NPU_LN_F_IN1_MULT   3   // [0, 2^31 - 1]
#define NPU_LN_F_IN1_SHIFT  4   // [-31, 0]
#define NPU_LN_F_IN2_MULT   5
#define NPU_LN_F_IN2_SHIFT  6
#define NPU_LN_F_OUT_MULT   7
#define NPU_LN_F_OUT_SHIFT  8
#define NPU_LN_NUM_FIELDS   9

// ---- v3 Opt E commands (softmax): cfu_raw_op(funct3, funct7 = 4, rs1, rs2) ----
// funct7 bit 2 selects these (bits 0 and 1 are then ignored). funct3 = 7 stays
// READ_CNT; funct3 = 3 to 6 do nothing and return 0.
#define NPU_F7_SM        4
#define NPU_F3_SM_SET    0  // rs1 = parameter index (below), rs2 = value       rd = 0
#define NPU_F3_SM_LOAD   1  // rs1 = byte address of the tables (word aligned);
                            // BLOCKING, reads NPU_SM_TAB_BYTES              rd = status
#define NPU_F3_SM_RUN    2  // BLOCKING                                        rd = status

// SM_SET indices. Values are kept after SM_RUN. Other indices are ignored.
// Send the addresses with npu_sm_set_ptr: the C model keeps host pointers.
#define NPU_SM_SRC     0   // byte address of the input, rows * cols int8 packed (word aligned)
#define NPU_SM_DST     1   // byte address of output row 0 (word aligned)
#define NPU_SM_STRIDE  2   // output row stride in bytes, multiple of 4, < 65536
#define NPU_SM_COLS    3   // [1, 128]
#define NPU_SM_ROWS    4   // [1, 1024]
#define NPU_SM_MODE    5   // bit 0: repeat, row 0 only is read and computed and
                           // written to all rows; other bits not checked, send 0
#define NPU_SM_MAX_COLS  128
#define NPU_SM_MAX_ROWS  1024
// Tables (SM_LOAD): LUT[256] int8, then EXP0[256] int32 (little endian).
//   LUT[x + 128]: the int8 chain in front of the softmax for input x
//   EXP0[d]: exp_on_negative_values(...).raw() for d = max - v, or < 0 when
//            -d < diff_min (fast_ops.cc softmax_table)
#define NPU_SM_TAB_BYTES 1280

// ---- v3 Opt G command (A prefetch): cfu_raw_op(funct3, funct7 = 8, rs1, rs2) --
// funct7 bit 3 selects it (bits 0 to 2 are then ignored). funct3 = 7 stays
// READ_CNT; funct3 = 1, 2 are v3 Opt K (below); 3 to 6 do nothing and return 0.
#define NPU_F7_PF        8
#define NPU_F3_SET_PF    0  // rs1 = byte address of the next A tile (0 = none), rs2 = its M   rd = 0
// SET_PF is used by the next RUN / RUN_Q8 only: that RUN clears it, even when it
// returns PARAM_ERR. With rs1 != 0 the RUN also checks rs1 word aligned,
// 1 <= rs2 <= 256 and rs2 * ceil(K / 128) <= 1024 (K of this RUN), then reads
// rs2 rows of K4 bytes from rs1 into the other A bank while it computes.
// The next RUN whose A address, M and K all match skips LOAD_A and uses that
// copy. Every RUN that passes its checks drops the copy first; one that ends
// with an AXI error keeps no copy. A RUN with PARAM_ERR, LN and softmax
// commands keep it. SW must not change the tile between the two RUNs, and the
// tile must not overlap the C of the RUN that reads it.

// ---- v3 Opt K commands (sparse FC): cfu_raw_op(funct3, funct7 = 8, rs1, rs2) --
#define NPU_F3_SP_CAP    1  // rs1 = tile + 1 (0 = do not record)                rd = 0
#define NPU_F3_RUN_SP    2  // BLOCKING                                          rd = status
// SP_CAP is used by the next RUN / RUN_Q8 / RUN_SP only, which clears it. A
// RUN_Q8 with rs1 = t + 1 runs as usual and also records every output byte that
// is not -128, as column k = 256 * t + m of token n. Recording needs t in 0..7,
// M = 256, N <= 128, and tiles in order with one N: t = 0 starts a new list,
// t > 0 needs tiles 0..t-1 already in it. Anything else, an AXI error, more than
// NPU_SP_MAX_NZ nonzeros or a rejected RUN drops the list (the RUN itself is not
// affected); so does every accepted LN_RUN (the values live in the LN X buffer).
//
// RUN_SP, with x[n][k] the recorded bytes (K = 256 * recorded tiles):
//   C[n*ldc + m] = requant(sum_{k<K} WT[k][m] * (x[n][k] + 128) + bias[m])
// SET_A = WT, int8 [K][NPU_SP_ROW] (the weights transposed, one 128-byte row per
// k), NPU_SP_ROW-byte aligned; SET_C, SET_MK, SET_NL, SET_BIAS, SET_QM, SET_QO
// as for RUN_Q8. It returns PARAM_ERR unless there is a list, M <= NPU_SP_ROW,
// K and N are the list's, SET_OFS is (0, 128), the bias index is NPU_BIAS_ROW
// and the RUN_Q8 limits hold (SET_B is not used, SET_PF is dropped). The list
// stays, so the next 128 outputs are one more RUN_SP. Both A banks are
// overwritten: a prefetched tile is lost.
#define NPU_SP_ROW        128
#define NPU_SP_TILE       256
#define NPU_SP_MAX_N      128
#define NPU_SP_MAX_NZ     65536

#define NPU_LN_MAX_ROWS   128
#define NPU_LN_MAX_COLS   512
#define NPU_LN_OFS_MIN    (-128)   // input offsets in [-128, 128], output offsets in [-128, 127]
#define NPU_LN_OFS_MAX    128

// ---- Phase cycle counters (rs1 of NPU_F3_READ_CNT) ----------------------------
// 32-bit, free running, cleared only by the board reset. Each one counts the
// clock cycles the NPU spends in its phase, summed over every RUN. Read before
// and after a region and subtract as uint32_t (wraps after 2^32 cycles, 66 s at
// 65 MHz); accumulate the deltas in 64 bits. Any other rs1 value reads 0.
#define NPU_CNT_LOAD_A   0   // reading the A tile into the NPU
#define NPU_CNT_LOAD_B   1   // reading one B vector, N times per RUN
#define NPU_CNT_COMPUTE  2   // dot products of one B vector with the M rows
#define NPU_CNT_WRITE_C  3   // writing the M results of one vector back
#define NPU_NUM_CNT      4

// ---- RUN status (rd of NPU_F3_RUN) -------------------------------------------
#define NPU_STATUS_OK         0u
#define NPU_STATUS_AXI_ERR    1u   // AXI error response or burst mismatch
#define NPU_STATUS_PARAM_ERR  2u   // a limit below is violated; no AXI access, C untouched

// ---- Limits of one RUN (every value is checked on its full 32 bits) ---------
#define NPU_MAX_M         256
#define NPU_MAX_K         2048
#define NPU_A_BUF_CHUNKS  1024     // M * ceil(K / 128) <= 1024 (v3 Opt D; was M * K4 <= 65536)
#define NPU_A_BUF_BYTES   131072   // follows from the line above: M * K4 <= 131072
#define NPU_A_MAX_ROWS(K) (NPU_A_BUF_CHUNKS / (((K) + 127) / 128))   // largest M for this K
#define NPU_MAX_N         4096
#define NPU_MAX_LDC       4096     // M <= ldc <= 4096
#define NPU_OFS_MIN       (-128)   // a_off, b_off in [-128, 128]
#define NPU_OFS_MAX       128
#define NPU_CACHE_LINE    32       // D-cache line in bytes (cbo granularity)

// RUN_Q8 only: ldc is in bytes (M <= ldc <= NPU_MAX_LDC), C may be any byte
// address, bias must be word aligned (or 0), the bias index NPU_BIAS_ROW or
// NPU_BIAS_VEC (with N <= 512, checked with or without a bias), and
#define NPU_Q8_SHIFT_MIN  (-31)    // output_shift in [-31, 0]: right shift only
#define NPU_Q8_SHIFT_MAX  0
#define NPU_Q8_OUT_MIN    (-128)   // output_offset, act_min, act_max in [-128, 127]
#define NPU_Q8_OUT_MAX    127      // and act_min <= act_max
                                   // output_multiplier in [0, 2^31 - 1]

static inline uint32_t npu_qo_rs2(int32_t act_min, int32_t act_max) {
  return ((uint32_t)(uint16_t)act_max << 16) | (uint16_t)act_min;
}

static inline int npu_k4(int K) { return (K + 3) & ~3; }

// ---- SW wrappers --------------------------------------------------------------
// NPU_SW_EMU: run on the bit-exact C model (npu_emu.cc) instead of hardware.
// USE_SOFTWARE_CFU=1 cannot execute NPU commands, so it forces the C model.
#if defined(CFU_SOFTWARE_DEFINED) && !defined(NPU_SW_EMU)
#define NPU_SW_EMU
#endif

#ifdef NPU_SW_EMU

// Lanes P of the modeled hardware; only changes the C model's ideal COMPUTE
// count (one P-lane step per cycle). Override with -DNPU_EMU_P=4 etc.
#ifndef NPU_EMU_P
#define NPU_EMU_P 32
#endif

void     npu_emu_set_a(const void* p);
void     npu_emu_set_b(const void* p);
void     npu_emu_set_c(void* p);
void     npu_emu_set_mk(uint32_t M, uint32_t K);
void     npu_emu_set_nl(uint32_t N, uint32_t ldc);
void     npu_emu_set_ofs(int32_t a_off, int32_t b_off);
uint32_t npu_emu_run(void);
uint32_t npu_emu_read_cnt(uint32_t idx);
void     npu_emu_set_bias(const void* p, uint32_t mode);   // mode = raw rs2
void     npu_emu_set_pf(const void* p, uint32_t m);        // raw rs2
void     npu_emu_set_qm(uint32_t mult, uint32_t shift);   // raw 32-bit rs1, rs2
void     npu_emu_set_qo(uint32_t ofs, uint32_t act);      // raw 32-bit rs1, rs2
uint32_t npu_emu_run_q8(void);
void     npu_emu_sp_cap(uint32_t tile_p1);                 // raw rs1
uint32_t npu_emu_run_sp(void);
void     npu_emu_ln_set(uint32_t idx, uint32_t val);       // raw rs1, rs2
void     npu_emu_ln_set_ptr(uint32_t idx, const void* p);  // idx 0-4 (host pointers)
uint32_t npu_emu_ln_run(uint32_t pass);
uint32_t npu_emu_ln_rd_sum(uint32_t row);
void     npu_emu_ln_set_mean(uint32_t row, uint32_t val);
void     npu_emu_ln_set_rs(uint32_t row, uint32_t val);
uint32_t npu_emu_ln_rd_q(uint32_t row);
// v3 Opt I: the row quantizer alone (same arithmetic as LN_RUN's): returns
// OK << 8 | (uint8_t)Q for sum S with k, b, zero point zp.
uint32_t npu_emu_ln_mq(int32_t sum, int64_t k, int64_t b, int32_t zp);
void     npu_emu_sm_set(uint32_t idx, uint32_t val);       // raw rs1, rs2
void     npu_emu_sm_set_ptr(uint32_t idx, const void* p);  // idx 0, 1 (host pointers)
uint32_t npu_emu_sm_load(const void* tab);
uint32_t npu_emu_sm_run(void);

static inline void     npu_set_a(const void* p)              { npu_emu_set_a(p); }
static inline void     npu_set_b(const void* p)              { npu_emu_set_b(p); }
static inline void     npu_set_c(void* p)                    { npu_emu_set_c(p); }
static inline void     npu_set_mk(int M, int K)              { npu_emu_set_mk((uint32_t)M, (uint32_t)K); }
static inline void     npu_set_nl(int N, int ldc)            { npu_emu_set_nl((uint32_t)N, (uint32_t)ldc); }
static inline void     npu_set_ofs(int32_t ao, int32_t bo)   { npu_emu_set_ofs(ao, bo); }
static inline uint32_t npu_run(void)                         { return npu_emu_run(); }
static inline uint32_t npu_read_cnt(uint32_t idx)            { return npu_emu_read_cnt(idx); }
static inline void     npu_set_bias(const int32_t* p)        { npu_emu_set_bias(p, NPU_BIAS_ROW); }
static inline void     npu_set_bias_vec(const int32_t* p)    { npu_emu_set_bias(p, NPU_BIAS_VEC); }
static inline void     npu_set_pf(const void* p, int M)      { npu_emu_set_pf(p, (uint32_t)M); }
static inline void     npu_set_qm(int32_t mult, int32_t shift) {
  npu_emu_set_qm((uint32_t)mult, (uint32_t)shift);
}
static inline void npu_set_qo(int32_t ofs, int32_t act_min, int32_t act_max) {
  npu_emu_set_qo((uint32_t)ofs, npu_qo_rs2(act_min, act_max));
}
static inline uint32_t npu_run_q8(void)                      { return npu_emu_run_q8(); }
static inline void     npu_sp_cap(int tile)                  { npu_emu_sp_cap((uint32_t)(tile + 1)); }
static inline uint32_t npu_run_sp(void)                      { return npu_emu_run_sp(); }
static inline void     npu_ln_set(uint32_t idx, int32_t v)   { npu_emu_ln_set(idx, (uint32_t)v); }
static inline void     npu_ln_set_ptr(uint32_t idx, const void* p) { npu_emu_ln_set_ptr(idx, p); }
static inline uint32_t npu_ln_run(int pass)                  { return npu_emu_ln_run((uint32_t)pass); }
static inline int32_t  npu_ln_rd_sum(int row)                { return (int32_t)npu_emu_ln_rd_sum((uint32_t)row); }
static inline void     npu_ln_set_mean(int row, int32_t v)   { npu_emu_ln_set_mean((uint32_t)row, (uint32_t)v); }
static inline void     npu_ln_set_rs(int row, int32_t v)     { npu_emu_ln_set_rs((uint32_t)row, (uint32_t)v); }
static inline uint32_t npu_ln_rd_q(int row)                  { return npu_emu_ln_rd_q((uint32_t)row); }
static inline void     npu_sm_set(uint32_t idx, int32_t v)   { npu_emu_sm_set(idx, (uint32_t)v); }
static inline void     npu_sm_set_ptr(uint32_t idx, const void* p) { npu_emu_sm_set_ptr(idx, p); }
static inline uint32_t npu_sm_load(const void* tab)          { return npu_emu_sm_load(tab); }
static inline uint32_t npu_sm_run(void)                      { return npu_emu_sm_run(); }

#else  // real hardware

#include "cfu.h"

static inline void npu_set_a(const void* p) {
  cfu_raw_op(NPU_F3_SET_A, 0, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_b(const void* p) {
  cfu_raw_op(NPU_F3_SET_B, 0, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_c(void* p) {
  cfu_raw_op(NPU_F3_SET_C, 0, (uint32_t)(uintptr_t)p, 0);
}
static inline void npu_set_mk(int M, int K) {
  cfu_raw_op(NPU_F3_SET_MK, 0, (uint32_t)M, (uint32_t)K);
}
static inline void npu_set_nl(int N, int ldc) {
  cfu_raw_op(NPU_F3_SET_NL, 0, (uint32_t)N, (uint32_t)ldc);
}
static inline void npu_set_ofs(int32_t ao, int32_t bo) {
  cfu_raw_op(NPU_F3_SET_OFS, 0, (uint32_t)ao, (uint32_t)bo);
}
static inline uint32_t npu_run(void) {
  return cfu_raw_op(NPU_F3_RUN, 0, 0, 0);
}
static inline uint32_t npu_read_cnt(uint32_t idx) {
  return cfu_raw_op(NPU_F3_READ_CNT, 0, idx, 0);
}
static inline void npu_set_bias(const int32_t* p) {
  cfu_raw_op(NPU_F3_SET_BIAS, NPU_F7_Q8, (uint32_t)(uintptr_t)p, NPU_BIAS_ROW);
}
static inline void npu_set_bias_vec(const int32_t* p) {
  cfu_raw_op(NPU_F3_SET_BIAS, NPU_F7_Q8, (uint32_t)(uintptr_t)p, NPU_BIAS_VEC);
}
static inline void npu_set_pf(const void* p, int M) {
  cfu_raw_op(NPU_F3_SET_PF, NPU_F7_PF, (uint32_t)(uintptr_t)p, (uint32_t)M);
}
static inline void npu_set_qm(int32_t mult, int32_t shift) {
  cfu_raw_op(NPU_F3_SET_QM, NPU_F7_Q8, (uint32_t)mult, (uint32_t)shift);
}
static inline void npu_set_qo(int32_t ofs, int32_t act_min, int32_t act_max) {
  cfu_raw_op(NPU_F3_SET_QO, NPU_F7_Q8, (uint32_t)ofs, npu_qo_rs2(act_min, act_max));
}
static inline uint32_t npu_run_q8(void) {
  return cfu_raw_op(NPU_F3_RUN_Q8, NPU_F7_Q8, 0, 0);
}
static inline void npu_sp_cap(int tile) {   // tile = -1: do not record
  cfu_raw_op(NPU_F3_SP_CAP, NPU_F7_PF, (uint32_t)(tile + 1), 0);
}
static inline uint32_t npu_run_sp(void) {
  return cfu_raw_op(NPU_F3_RUN_SP, NPU_F7_PF, 0, 0);
}
static inline void npu_ln_set(uint32_t idx, int32_t v) {
  cfu_raw_op(NPU_F3_LN_SET, NPU_F7_LN, idx, (uint32_t)v);
}
static inline void npu_ln_set_ptr(uint32_t idx, const void* p) {
  cfu_raw_op(NPU_F3_LN_SET, NPU_F7_LN, idx, (uint32_t)(uintptr_t)p);
}
static inline uint32_t npu_ln_run(int pass) {
  return cfu_raw_op(NPU_F3_LN_RUN, NPU_F7_LN, (uint32_t)pass, 0);
}
static inline int32_t npu_ln_rd_sum(int row) {
  return (int32_t)cfu_raw_op(NPU_F3_LN_RD_SUM, NPU_F7_LN, (uint32_t)row, 0);
}
static inline void npu_ln_set_mean(int row, int32_t v) {
  cfu_raw_op(NPU_F3_LN_SET_MEAN, NPU_F7_LN, (uint32_t)row, (uint32_t)v);
}
static inline void npu_ln_set_rs(int row, int32_t v) {
  cfu_raw_op(NPU_F3_LN_SET_RS, NPU_F7_LN, (uint32_t)row, (uint32_t)v);
}
static inline uint32_t npu_ln_rd_q(int row) {
  return cfu_raw_op(NPU_F3_LN_RD_Q, NPU_F7_LN, (uint32_t)row, 0);
}
static inline void npu_sm_set(uint32_t idx, int32_t v) {
  cfu_raw_op(NPU_F3_SM_SET, NPU_F7_SM, idx, (uint32_t)v);
}
static inline void npu_sm_set_ptr(uint32_t idx, const void* p) {
  cfu_raw_op(NPU_F3_SM_SET, NPU_F7_SM, idx, (uint32_t)(uintptr_t)p);
}
static inline uint32_t npu_sm_load(const void* tab) {
  return cfu_raw_op(NPU_F3_SM_LOAD, NPU_F7_SM, (uint32_t)(uintptr_t)tab, 0);
}
static inline uint32_t npu_sm_run(void) {
  return cfu_raw_op(NPU_F3_SM_RUN, NPU_F7_SM, 0, 0);
}

#endif  // NPU_SW_EMU

// Snapshot of all 4 counters, e.g. around one FC call:
//   npu_cnt_t t0, t1; npu_read_cnts(&t0); ...; npu_read_cnts(&t1);
//   for (i...) total[i] += (uint32_t)(t1.c[i] - t0.c[i]);   // total is uint64_t
typedef struct {
  uint32_t c[NPU_NUM_CNT];
} npu_cnt_t;

static inline void npu_read_cnts(npu_cnt_t* t) {
  for (uint32_t i = 0; i < NPU_NUM_CNT; ++i) t->c[i] = npu_read_cnt(i);
}

#endif  // NPU_CMD_H
