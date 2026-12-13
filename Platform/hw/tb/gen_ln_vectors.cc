// gen_ln_vectors.cc：用 software 的 C model（sw/project/npu_emu.cc）產生 ln_tb.v 比對用的 LayerNorm 測資（Opt 5）。
// 每個 case 的 in1、in2、gamma、beta 由 xorshift32(seed) 依序產生（in1 R·C bytes、in2 R·C bytes、gamma C、beta C，
// 一個 byte 用一次 xorshift），ln_tb.v 用同一個 xorshift32 在 memory model 裡重建，所以檔案只放參數和答案。
// C model 本身在 sw/project_tests/npu_model_test.cc 和 TFLM 的 kernel 比過。
//
// 輸出格式（數字都是 hex）：
//   LN rows cols flags in1_lo in2_lo out_lo gamma_lo beta_lo seed status
//   Q 63 個量化參數（LN_SET 的 rs2 原值，op 0–6 在外層，field 0–8 在內層）
//   status = 0 時接著：
//     rows 行 mean rs（LN_SET_MEAN、LN_SET_RS 的值，int8 的 bytes）
//     rows 行 pass 1 的 S[r]
//     rows 行 pass 2 的 S[r]
//     rows·cols/4 行 out 的 words
// *_lo 是 address 的低 2 bits，用來測 alignment；status 不是 0 時三個 pass 都要回這個 status。
//
// 用法（在 Platform/hw 執行，tb/run_v2_sim.sh 會做）：
//   g++ -DNPU_SW_EMU -I../sw/project tb/gen_ln_vectors.cc ../sw/project/npu_emu.cc -o gen
//   ./gen vectors.txt
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "npu_cmd.h"

static uint32_t xs;
static uint32_t xs_next() {
  xs ^= xs << 13;
  xs ^= xs >> 17;
  xs ^= xs << 5;
  return xs;
}

// 參數另外用一個 xorshift，和資料分開
static uint32_t ps = 0x2026C0DEu;
static uint32_t ps_next() {
  ps ^= ps << 13;
  ps ^= ps >> 17;
  ps ^= ps << 5;
  return ps;
}
static int32_t prnd(int32_t lo, int32_t hi) { return lo + (int32_t)(ps_next() % (uint32_t)(hi - lo + 1)); }

struct Cfg {
  int32_t q[NPU_LN_NUM_OPS][NPU_LN_NUM_FIELDS];
};

// BERT 的 residual ADD #35 + LayerNorm #36–#45，和 npu_model_test.cc 的 kBertLn 一樣
static const Cfg kBert = {{
    {54, 56, -54, 1073741824, 0, 1795983735, -1, 1073741824, -18},
    {54, -11, -128, 1073741824, 0, 2020745576, -9, 2129629777, -19},
    {128, 128, -128, 0, 0, 0, 0, 1077952482, -7},
    {54, 128, -85, 0, 0, 0, 0, 1390209304, -7},
    {-11, 128, -48, 0, 0, 0, 0, 1715416755, -12},
    {48, 48, -48, 2075160691, -1, 1073741824, 0, 1073741824, -18},
    {85, 48, -85, 1073741824, 0, 1637654111, -4, 1073741824, -18},
}};

static int32_t rnd_mult() {
  switch (prnd(0, 9)) {
    case 0: return 0;
    case 1: return 0x7FFFFFFF;
    case 2: return 1 << 30;
    default: return prnd(1 << 30, 0x7FFFFFFF);
  }
}

// TFLM 的範圍內隨機取（SQD 的 input multiplier < 0.5，和 npu_model_test.cc 的 rand_cfg 一樣）
static Cfg rand_cfg() {
  Cfg c;
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op) {
    int32_t* f = c.q[op];
    const int r1 = prnd(0, 7), r2 = prnd(0, 7), r3 = prnd(0, 7);
    f[NPU_LN_F_IN1_OFS] = r1 == 0 ? -128 : (r1 == 1 ? 128 : prnd(-128, 128));
    f[NPU_LN_F_IN2_OFS] = r2 == 0 ? -128 : (r2 == 1 ? 128 : prnd(-128, 128));
    f[NPU_LN_F_OUT_OFS] = r3 == 0 ? -128 : (r3 == 1 ? 127 : prnd(-128, 127));
    const int in_max = op == NPU_LN_OP_SQD ? -1 : 0;
    f[NPU_LN_F_IN1_MULT] = rnd_mult();
    f[NPU_LN_F_IN1_SHIFT] = prnd(-12, in_max);
    f[NPU_LN_F_IN2_MULT] = rnd_mult();
    f[NPU_LN_F_IN2_SHIFT] = prnd(-12, in_max);
    f[NPU_LN_F_OUT_MULT] = rnd_mult();
    const int r = prnd(0, 9);
    f[NPU_LN_F_OUT_SHIFT] = r == 0 ? 0 : (r == 1 ? -31 : prnd(-20, -1));
  }
  return c;
}

struct Case {
  uint32_t rows, cols, flags;
  uint32_t lo[5];       // in1、in2、out、gamma、beta
  Cfg      cfg;
  bool     rand_means;  // 0：mean 照 pass 1 的 S 算（像 CPU），1：隨機
};

static FILE*    out;
static uint32_t case_no = 0;
static int      n_ok = 0, n_bad = 0;

// word aligned 的 buffer，前後各多 4 words，lo 加在起點
struct Buf {
  std::vector<uint32_t> w;
  explicit Buf(size_t bytes) : w(bytes / 4 + 9, 0x5A5A5A5Au) {}
  int8_t* at(uint32_t lo) { return (int8_t*)(w.data() + 4) + lo; }
};

static void emit(const Case& c) {
  const uint32_t seed = 0x9E3779B9u * ++case_no;
  const bool shape_ok = c.rows >= 1 && c.rows <= 128 && c.cols >= 4 && c.cols <= 512 && c.cols % 4 == 0;
  const uint32_t R = shape_ok ? c.rows : 1, C = shape_ok ? c.cols : 4, N = R * C;

  Buf in1(N), in2(N), outb(N), gamma(C), beta(C);
  xs = seed;
  for (uint32_t i = 0; i < N; ++i) in1.at(0)[i] = (int8_t)xs_next();
  for (uint32_t i = 0; i < N; ++i) in2.at(0)[i] = (int8_t)xs_next();
  for (uint32_t i = 0; i < C; ++i) gamma.at(0)[i] = (int8_t)xs_next();
  for (uint32_t i = 0; i < C; ++i) beta.at(0)[i] = (int8_t)xs_next();

  npu_ln_set_ptr(NPU_LN_IN1, in1.at(c.lo[0]));
  npu_ln_set_ptr(NPU_LN_IN2, in2.at(c.lo[1]));
  npu_ln_set_ptr(NPU_LN_OUT, outb.at(c.lo[2]));
  npu_ln_set_ptr(NPU_LN_GAMMA, gamma.at(c.lo[3]));
  npu_ln_set_ptr(NPU_LN_BETA, beta.at(c.lo[4]));
  npu_ln_set(NPU_LN_ROWS, (int32_t)c.rows);
  npu_ln_set(NPU_LN_COLS, (int32_t)c.cols);
  npu_ln_set(NPU_LN_FLAGS, (int32_t)c.flags);
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) npu_ln_set(NPU_LN_Q(op, f), c.cfg.q[op][f]);

  std::vector<int32_t> s1(R), s2(R);
  std::vector<int8_t>  mean(R), rs(R);
  uint32_t status = npu_ln_run(1);
  if (status == NPU_STATUS_OK) {
    for (uint32_t r = 0; r < R; ++r) {
      s1[r] = npu_ln_rd_sum((int)r);
      const long m = std::lround((double)s1[r] / (double)C);
      mean[r] = (int8_t)(c.rand_means ? (int32_t)(ps_next() & 0xFF) : (m < -128 ? -128 : (m > 127 ? 127 : m)));
      npu_ln_set_mean((int)r, mean[r]);
    }
    if (npu_ln_run(2) != NPU_STATUS_OK) { fprintf(stderr, "pass 2 rejected\n"); status = 99; }
    for (uint32_t r = 0; r < R; ++r) {
      s2[r] = npu_ln_rd_sum((int)r);
      rs[r] = (int8_t)(ps_next() & 0xFF);
      npu_ln_set_rs((int)r, rs[r]);
    }
    if (npu_ln_run(3) != NPU_STATUS_OK) { fprintf(stderr, "pass 3 rejected\n"); status = 99; }
  } else {
    if (npu_ln_run(2) != status || npu_ln_run(3) != status) { fprintf(stderr, "status differs\n"); status = 99; }
  }

  fprintf(out, "LN %x %x %x %x %x %x %x %x %x %x\n", c.rows, c.cols, c.flags, c.lo[0], c.lo[1], c.lo[2],
          c.lo[3], c.lo[4], seed, status);
  fprintf(out, "Q");
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) fprintf(out, " %x", (uint32_t)c.cfg.q[op][f]);
  fprintf(out, "\n");
  if (status == NPU_STATUS_OK) {
    for (uint32_t r = 0; r < R; ++r) fprintf(out, "%02x %02x\n", (uint8_t)mean[r], (uint8_t)rs[r]);
    for (uint32_t r = 0; r < R; ++r) fprintf(out, "%08x\n", (uint32_t)s1[r]);
    for (uint32_t r = 0; r < R; ++r) fprintf(out, "%08x\n", (uint32_t)s2[r]);
    const uint32_t* ow = (const uint32_t*)outb.at(0);
    for (uint32_t i = 0; i < N / 4; ++i) fprintf(out, "%08x\n", ow[i]);
    ++n_ok;
  } else {
    ++n_bad;
  }
}

static Case mk(uint32_t rows, uint32_t cols, uint32_t flags, const Cfg& cfg, bool rand_means = false) {
  Case c;
  c.rows = rows;
  c.cols = cols;
  c.flags = flags;
  for (int i = 0; i < 5; ++i) c.lo[i] = 0;
  c.cfg = cfg;
  c.rand_means = rand_means;
  return c;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s vectors.txt\n", argv[0]);
    return 1;
  }
  out = fopen(argv[1], "w");
  if (!out) return 1;

  // BERT 的大小和參數（第一個 case ln_tb 會印 cycles）
  emit(mk(125, 512, 1, kBert));
  emit(mk(1, 512, 0, kBert));
  emit(mk(128, 512, 1, kBert, true));
  // 小的形狀、隨機參數
  for (int i = 0; i < 40; ++i) {
    const uint32_t R = (uint32_t)prnd(1, 6), C = 4 * (uint32_t)prnd(1, 24);
    emit(mk(R, C, (uint32_t)prnd(0, 3) != 0, rand_cfg(), prnd(0, 1)));
  }
  // 邊界的形狀
  emit(mk(128, 4, 1, rand_cfg()));
  emit(mk(1, 4, 0, rand_cfg()));
  emit(mk(2, 512, 1, rand_cfg(), true));
  emit(mk(3, 340, 1, rand_cfg()));       // 1020 bytes 一列，跨 word 的列尾
  emit(mk(33, 132, 1, rand_cfg()));      // 1089 words，out 分兩段寫
  emit(mk(17, 508, 0, rand_cfg()));
  // flags 的其他 bits 不看；ADD 關掉時 in2 不對齊也可以
  {
    Case c = mk(4, 16, 0xFFFFFFFEu, rand_cfg());
    emit(c);
    c = mk(4, 16, 0, rand_cfg());
    c.lo[1] = 2;
    emit(c);
  }

  // 不合法的參數：status 2
  const uint32_t bad_rows[] = {0, 129, 0x80000001u};
  for (uint32_t r : bad_rows) emit(mk(r, 16, 1, kBert));
  const uint32_t bad_cols[] = {0, 3, 5, 6, 516, 0x80000008u};
  for (uint32_t cc : bad_cols) emit(mk(4, cc, 1, kBert));
  for (int which = 0; which < 5; ++which) {
    for (uint32_t lo = 1; lo < 4; ++lo) {
      Case c = mk(4, 16, 1, kBert);
      c.lo[which] = lo;
      emit(c);
    }
  }
  // 每個 op 的每個 field 都試一次超出範圍的值
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op) {
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) {
      Case c = mk(2, 8, 1, kBert);
      int32_t v;
      if (f == NPU_LN_F_IN1_OFS || f == NPU_LN_F_IN2_OFS)
        v = prnd(0, 1) ? -129 : 129;
      else if (f == NPU_LN_F_OUT_OFS)
        v = prnd(0, 1) ? -129 : 128;
      else if (f == NPU_LN_F_IN1_MULT || f == NPU_LN_F_IN2_MULT || f == NPU_LN_F_OUT_MULT)
        v = prnd(0, 1) ? -1 : (int32_t)0x80000000u;
      else
        v = prnd(0, 1) ? 1 : -32;
      c.cfg.q[op][f] = v;
      emit(c);
    }
  }
  // 剛好在邊界上的參數都要接受
  {
    Cfg cfg = kBert;
    for (int op = 0; op < NPU_LN_NUM_OPS; ++op) {
      cfg.q[op][NPU_LN_F_IN1_OFS] = op & 1 ? 128 : -128;
      cfg.q[op][NPU_LN_F_IN2_OFS] = op & 1 ? -128 : 128;
      cfg.q[op][NPU_LN_F_OUT_OFS] = op & 1 ? 127 : -128;
    }
    cfg.q[NPU_LN_OP_ADD_E][NPU_LN_F_OUT_SHIFT] = -31;
    cfg.q[NPU_LN_OP_MUL_B][NPU_LN_F_OUT_SHIFT] = 0;
    cfg.q[NPU_LN_OP_MUL_B][NPU_LN_F_OUT_MULT] = 0x7FFFFFFF;
    emit(mk(5, 20, 1, cfg));
  }

  fclose(out);
  printf("gen_ln_vectors: %d accepted cases, %d rejected cases\n", n_ok, n_bad);
  return 0;
}
