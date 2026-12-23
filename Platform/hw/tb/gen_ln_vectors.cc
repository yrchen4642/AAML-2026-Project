// gen_ln_vectors.cc：用 software 的 C model（sw/project/npu_emu.cc）產生 ln_tb.v 比對用的 LayerNorm 測資（Opt 5）。
// 每個 case 的 in1、in2、gamma、beta 由 xorshift32(seed) 依序產生（in1 R·C bytes、in2 R·C bytes、gamma C、beta C，
// 一個 byte 用一次 xorshift），ln_tb.v 用同一個 xorshift32 在 memory model 裡重建，所以檔案只放參數和答案。
// C model 本身在 sw/project_tests/npu_model_test.cc 和 TFLM 的 kernel 比過。
//
// 輸出格式（數字都是 hex）：
//   LN rows cols flags in1_lo in2_lo out_lo gamma_lo beta_lo seed status
//   Q 63 個量化參數（LN_SET 的 rs2 原值，op 0–6 在外層，field 0–8 在內層）
//   MQ 8 個 words（v3 Opt I：LN_SET idx 8–15 的值）
//   status = 0 時接著：
//     rows 行 mean rs q1 q2（mean、rs 是 int8 的 bytes：MEAN 在 pass 1 之後的值、LN_SET_RS 的值；
//       q1、q2 是 pass 1、pass 2 之後 LN_RD_Q 的值，FLAGS bit 1、bit 2 沒開時是 0。
//       FLAGS bit 1 開著時 tb 只對 q1 的 OK = 0 的列送 LN_SET_MEAN，其他列的 MEAN 是 NPU 寫的）
//     rows 行 pass 1 的 S[r]
//     rows 行 pass 2 的 S[r]
//     rows·cols/4 行 out 的 words
// *_lo 是 address 的低 2 bits，用來測 alignment；status 不是 0 時三個 pass 都要回這個 status。
//
// 另外可以給陳彥儒從 host model 匯出的 LayerNorm 測資（ln_vectors.py 的輸出，一個目錄一組：
// add_a、add_b、gamma、beta、mean、rs、x、sqd、out 等 .hex，一行一個 byte，加上 params.txt）。
// 每組在後面多一個 LND record，答案直接用 TFLM 的結果：S1 = 每列 x 的和、S2 = 每列 sqd 的和、out = out.hex，
// 不經過 C model。格式和 LN 一樣（lo、seed 都是 0），out 的 words 後面接著資料的 words：
//   in1 rows·cols/4 行、in2 rows·cols/4 行（flags = 1 才有）、gamma cols/4 行、beta cols/4 行
// 同一組資料也拿 C model 跑一次，S1、S2、out 和 TFLM 不一樣就印出來並回傳 1。
//
// 用法（在 Platform/hw 執行，tb/run_v2_sim.sh 會做）：
//   g++ -DNPU_SW_EMU -I../sw/project tb/gen_ln_vectors.cc ../sw/project/npu_emu.cc -o gen
//   ./gen vectors.txt [彥儒的 case 目錄 ...]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
  uint32_t mq[8];       // v3 Opt I：LN_SET idx 8–15
};

static FILE*    out;
static uint32_t case_no = 0;
static int      n_ok = 0, n_bad = 0;
static int      n_mq = 0;                   // v3 Opt I：開了量化器的 case
static long     n_mq_rows = 0, n_mq_not_ok = 0;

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
  for (int i = 0; i < 8; ++i) npu_ln_set(NPU_LN_MQ_K_LO(0) + (uint32_t)i, (int32_t)c.mq[i]);

  std::vector<int32_t>  s1(R), s2(R);
  std::vector<int8_t>   mean(R), rs(R);
  std::vector<uint32_t> q1(R, 0), q2(R, 0);
  uint32_t status = npu_ln_run(1);
  if (status == NPU_STATUS_OK) {
    for (uint32_t r = 0; r < R; ++r) {
      s1[r] = npu_ln_rd_sum((int)r);
      if (c.flags & NPU_LN_FLAG_MQ_MEAN) q1[r] = npu_ln_rd_q((int)r);
      if (q1[r] & 0x100u) {               // NPU 寫了 MEAN
        mean[r] = (int8_t)q1[r];
        continue;
      }
      const long m = std::lround((double)s1[r] / (double)C);
      mean[r] = (int8_t)(c.rand_means ? (int32_t)(ps_next() & 0xFF) : (m < -128 ? -128 : (m > 127 ? 127 : m)));
      npu_ln_set_mean((int)r, mean[r]);
    }
    if (npu_ln_run(2) != NPU_STATUS_OK) { fprintf(stderr, "pass 2 rejected\n"); status = 99; }
    for (uint32_t r = 0; r < R; ++r) {
      s2[r] = npu_ln_rd_sum((int)r);
      if (c.flags & NPU_LN_FLAG_MQ_VAR) q2[r] = npu_ln_rd_q((int)r);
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
  fprintf(out, "\nMQ");
  for (int i = 0; i < 8; ++i) fprintf(out, " %x", c.mq[i]);
  fprintf(out, "\n");
  if (status == NPU_STATUS_OK) {
    for (uint32_t r = 0; r < R; ++r)
      fprintf(out, "%02x %02x %03x %03x\n", (uint8_t)mean[r], (uint8_t)rs[r], q1[r], q2[r]);
    if (c.flags & (NPU_LN_FLAG_MQ_MEAN | NPU_LN_FLAG_MQ_VAR)) {
      for (uint32_t r = 0; r < R; ++r) {
        n_mq_rows += (c.flags & NPU_LN_FLAG_MQ_MEAN ? 1 : 0) + (c.flags & NPU_LN_FLAG_MQ_VAR ? 1 : 0);
        n_mq_not_ok += ((c.flags & NPU_LN_FLAG_MQ_MEAN) && !(q1[r] & 0x100u) ? 1 : 0) +
                       ((c.flags & NPU_LN_FLAG_MQ_VAR) && !(q2[r] & 0x100u) ? 1 : 0);
      }
      ++n_mq;
    }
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
  for (int i = 0; i < 8; ++i) c.mq[i] = 0;
  return c;
}

// v3 Opt I：第 i 個量化器（0 MEAN、1 VAR）的 k、b、zero point，打開 FLAGS 的 bit
static void set_mq(Case& c, int i, int64_t k, int64_t b, int32_t zp, bool garbage = false) {
  c.mq[4 * i + 0] = (uint32_t)k;
  c.mq[4 * i + 1] = ((uint32_t)((uint64_t)k >> 32) & 0x7FFu) | (garbage ? (ps_next() & 0xFFFFF800u) : 0u);
  c.mq[4 * i + 2] = (uint32_t)b;
  c.mq[4 * i + 3] = ((uint32_t)((uint64_t)b >> 32) & 0x1FFFFFu) | (garbage ? (ps_next() & 0xFFE00000u) : 0u);
  c.flags |= i == 0 ? NPU_LN_FLAG_MQ_MEAN : NPU_LN_FLAG_MQ_VAR;
  c.flags |= (uint32_t)(uint8_t)(int8_t)zp << (i == 0 ? 8 : 16);
}
// k、b 照 mean_quant_init 算（driver 送的就是這個）
static void set_mq_scales(Case& c, int i, int n, int32_t in_zp, float in_scale, int32_t out_zp, float out_scale) {
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  const double kq = (double)scale / (double)n * 4294967296.0;
  const double bq = (double)bias * 4294967296.0;
  set_mq(c, i, (int64_t)(kq + (kq >= 0 ? 0.5 : -0.5)), (int64_t)(bq + (bq >= 0 ? 0.5 : -0.5)), out_zp);
}
static int64_t rnd_bits(int bits) {   // signed, bits 寬
  const uint64_t v = (uint64_t)ps_next() << 32 | ps_next();
  return (int64_t)(v << (64 - bits)) >> (64 - bits);
}

// ---------------- 陳彥儒的 host model 測資 ----------------
static int n_gold = 0, gold_err = 0;

static bool read_hex(const std::string& path, std::vector<int8_t>& v) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  v.clear();
  unsigned b;
  while (fscanf(f, "%x", &b) == 1) v.push_back((int8_t)(uint8_t)b);
  fclose(f);
  return true;
}

// params.txt：每個 op 一行 "op N KIND: a, b -> y   [...]"，接著幾行 tensor，再一行 key=value
struct GoldOp {
  std::string sig;
  std::vector<std::pair<std::string, long long>> kv;
  bool has(const char* k) const {
    for (const auto& p : kv)
      if (p.first == k) return true;
    return false;
  }
  long long get(const char* k) const {
    for (const auto& p : kv)
      if (p.first == k) return p.second;
    return 0;
  }
};

static bool read_params(const std::string& path, std::vector<GoldOp>& ops) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  char line[2048];
  while (fgets(line, sizeof line, f)) {
    if (strncmp(line, "op ", 3) == 0) {
      const char* p = strchr(line + 3, ' ');
      std::string s = p ? p + 1 : "";
      const size_t e = s.find("   [");
      if (e != std::string::npos) s.resize(e);
      while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
      ops.push_back(GoldOp{s, {}});
      continue;
    }
    // 第一個 token 有 '=' 的那一行才是參數
    char* tok = strtok(line, " \t\n");
    if (ops.empty() || !tok || !strchr(tok, '=')) continue;
    for (; tok; tok = strtok(nullptr, " \t\n")) {
      char* eq = strchr(tok, '=');
      if (!eq) continue;
      ops.back().kv.push_back({std::string(tok, eq), strtoll(eq + 1, nullptr, 10)});
    }
  }
  fclose(f);
  return true;
}

// LayerNorm 的 11 個 op 裡 NPU 做的 7 個；輸入的順序要和 NPU 一樣
static const struct {
  int         k;
  int         op;
  const char* sig;
  int         left_shift;  // 0：MUL，沒有 left_shift
} kGoldMap[] = {
    {0, NPU_LN_OP_ADD, "ADD: add_a, add_b -> x", 20},
    {2, NPU_LN_OP_SQD, "SQUARED_DIFFERENCE: x, mean -> sqd", 7},
    {6, NPU_LN_OP_MUL_A, "MUL: rs, gamma -> m12", 0},
    {7, NPU_LN_OP_MUL_B, "MUL: x, m12 -> m13", 0},
    {8, NPU_LN_OP_MUL_C, "MUL: mean, m12 -> m14", 0},
    {9, NPU_LN_OP_SUB, "SUB: beta, m14 -> s15", 20},
    {10, NPU_LN_OP_ADD_E, "ADD: m13, s15 -> out", 20},
};

static bool gold_fail(const std::string& dir, const char* what) {
  fprintf(stderr, "golden %s: %s\n", dir.c_str(), what);
  ++gold_err;
  return false;
}

static void put_words(const std::vector<int8_t>& v) {
  for (size_t i = 0; i + 3 < v.size(); i += 4)
    fprintf(out, "%08x\n", (uint32_t)(uint8_t)v[i] | (uint32_t)(uint8_t)v[i + 1] << 8 |
                               (uint32_t)(uint8_t)v[i + 2] << 16 | (uint32_t)(uint8_t)v[i + 3] << 24);
}

static bool emit_gold(const std::string& dir) {
  std::vector<GoldOp> ops;
  if (!read_params(dir + "/params.txt", ops)) return gold_fail(dir, "no params.txt");
  if (ops.size() != 11) return gold_fail(dir, "params.txt does not list 11 ops");

  Cfg cfg;
  memset(&cfg, 0, sizeof cfg);
  for (const auto& m : kGoldMap) {
    const GoldOp& g = ops[m.k];
    if (g.sig != m.sig) {
      fprintf(stderr, "golden %s: op %d is \"%s\", expected \"%s\"\n", dir.c_str(), m.k, g.sig.c_str(), m.sig);
      ++gold_err;
      return false;
    }
    if (g.get("activation_min") != -128 || g.get("activation_max") != 127)
      return gold_fail(dir, "activation range is not [-128, 127]");
    if (m.left_shift && g.get("left_shift") != m.left_shift) return gold_fail(dir, "unexpected left_shift");
    int32_t* f = cfg.q[m.op];
    f[NPU_LN_F_IN1_OFS] = (int32_t)g.get("input1_offset");
    f[NPU_LN_F_IN2_OFS] = (int32_t)g.get("input2_offset");
    f[NPU_LN_F_OUT_OFS] = (int32_t)g.get("output_offset");
    f[NPU_LN_F_OUT_MULT] = (int32_t)g.get("output_multiplier");
    f[NPU_LN_F_OUT_SHIFT] = (int32_t)g.get("output_shift");
    if (m.left_shift) {
      if (!g.has("input1_multiplier") || !g.has("input2_multiplier"))
        return gold_fail(dir, "missing input multipliers");
      f[NPU_LN_F_IN1_MULT] = (int32_t)g.get("input1_multiplier");
      f[NPU_LN_F_IN1_SHIFT] = (int32_t)g.get("input1_shift");
      f[NPU_LN_F_IN2_MULT] = (int32_t)g.get("input2_multiplier");
      f[NPU_LN_F_IN2_SHIFT] = (int32_t)g.get("input2_shift");
    }
  }

  std::vector<int8_t> add_a, add_b, gam, bet, mean, rs, x, sqd, o;
  const char* names[] = {"add_a", "add_b", "gamma", "beta", "mean", "rs", "x", "sqd", "out"};
  std::vector<int8_t>* vecs[] = {&add_a, &add_b, &gam, &bet, &mean, &rs, &x, &sqd, &o};
  for (int i = 0; i < 9; ++i)
    if (!read_hex(dir + "/" + names[i] + ".hex", *vecs[i])) return gold_fail(dir, "missing .hex file");
  const uint32_t R = (uint32_t)mean.size(), C = gam.size() ? (uint32_t)gam.size() : 1, N = R * C;
  if (R < 1 || R > 128 || C < 4 || C > 512 || C % 4) return gold_fail(dir, "shape outside the NPU limits");
  if (rs.size() != R || bet.size() != C || add_a.size() != N || add_b.size() != N || x.size() != N ||
      sqd.size() != N || o.size() != N)
    return gold_fail(dir, "file sizes do not match R x C");

  // TFLM 的答案
  std::vector<int32_t> s1(R, 0), s2(R, 0);
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t c = 0; c < C; ++c) {
      s1[r] += x[r * C + c];
      s2[r] += sqd[r * C + c];
    }

  // C model 用同一組資料跑一次
  Buf in1(N), in2(N), outb(N), g(C), b(C);
  memcpy(in1.at(0), add_a.data(), N);
  memcpy(in2.at(0), add_b.data(), N);
  memcpy(g.at(0), gam.data(), C);
  memcpy(b.at(0), bet.data(), C);
  npu_ln_set_ptr(NPU_LN_IN1, in1.at(0));
  npu_ln_set_ptr(NPU_LN_IN2, in2.at(0));
  npu_ln_set_ptr(NPU_LN_OUT, outb.at(0));
  npu_ln_set_ptr(NPU_LN_GAMMA, g.at(0));
  npu_ln_set_ptr(NPU_LN_BETA, b.at(0));
  npu_ln_set(NPU_LN_ROWS, (int32_t)R);
  npu_ln_set(NPU_LN_COLS, (int32_t)C);
  npu_ln_set(NPU_LN_FLAGS, 1);
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) npu_ln_set(NPU_LN_Q(op, f), cfg.q[op][f]);
  int bad_s1 = 0, bad_s2 = 0, bad_out = 0;
  if (npu_ln_run(1) != NPU_STATUS_OK) return gold_fail(dir, "C model rejected the parameters");
  for (uint32_t r = 0; r < R; ++r) {
    bad_s1 += (int32_t)npu_ln_rd_sum((int)r) != s1[r];
    npu_ln_set_mean((int)r, mean[r]);
  }
  npu_ln_run(2);
  for (uint32_t r = 0; r < R; ++r) {
    bad_s2 += (int32_t)npu_ln_rd_sum((int)r) != s2[r];
    npu_ln_set_rs((int)r, rs[r]);
  }
  npu_ln_run(3);
  for (uint32_t i = 0; i < N; ++i) bad_out += outb.at(0)[i] != o[i];
  if (bad_s1 || bad_s2 || bad_out) {
    fprintf(stderr, "golden %s: C model differs from TFLM: S1 %d rows, S2 %d rows, out %d bytes\n",
            dir.c_str(), bad_s1, bad_s2, bad_out);
    ++gold_err;
  }

  fprintf(out, "LND %x %x 1 0 0 0 0 0 0 0\n", R, C);
  fprintf(out, "Q");
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) fprintf(out, " %x", (uint32_t)cfg.q[op][f]);
  fprintf(out, "\n");
  fprintf(out, "MQ 0 0 0 0 0 0 0 0\n");
  for (uint32_t r = 0; r < R; ++r) fprintf(out, "%02x %02x 000 000\n", (uint8_t)mean[r], (uint8_t)rs[r]);
  for (uint32_t r = 0; r < R; ++r) fprintf(out, "%08x\n", (uint32_t)s1[r]);
  for (uint32_t r = 0; r < R; ++r) fprintf(out, "%08x\n", (uint32_t)s2[r]);
  put_words(o);
  put_words(add_a);
  put_words(add_b);
  put_words(gam);
  put_words(bet);
  ++n_gold;
  return true;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s vectors.txt [golden case dir ...]\n", argv[0]);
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

  // v3 Opt I：pass 1、2 最後 NPU 量化每一列
  {
    // BERT 大小：MEAN of x（in scale = out scale）、VAR 讓結果大約落在 int8
    Case c = mk(125, 512, 1, kBert);
    set_mq_scales(c, 0, 512, -7, 0.05f, -7, 0.05f);
    set_mq_scales(c, 1, 512, 0, 1.0f, 3, 1.0f);
    emit(c);
    c = mk(128, 64, 1, rand_cfg());
    set_mq_scales(c, 0, 64, 10, 0.02f, 10, 0.02f);
    set_mq(c, 1, (int64_t)1 << 31, (int64_t)prnd(-100, 100) << 32, prnd(-128, 127));   // 一半的 sum 是 tie
    emit(c);
  }
  for (int i = 0; i < 30; ++i) {
    const uint32_t R = (uint32_t)prnd(1, 8), C = 4 * (uint32_t)prnd(1, 24);
    Case c = mk(R, C, (uint32_t)prnd(0, 3) != 0, rand_cfg());
    const int mode = i % 6;
    for (int q = 0; q < 2; ++q) {
      if (q == 1 && mode == 5) break;                    // 只開 MEAN
      if (q == 0 && mode == 4) continue;                 // 只開 VAR
      const int32_t zp = prnd(-128, 127);
      switch (mode) {
        case 0: set_mq(c, q, ((int64_t)1 << 32) / (int64_t)C, rnd_bits(40), zp); break;  // 平均
        case 1: set_mq(c, q, (int64_t)1 << 31, (int64_t)prnd(-3, 3) << 31, zp); break;   // tie
        case 2: set_mq(c, q, prnd(0, 1) ? ((int64_t)1 << 42) - 1 : -((int64_t)1 << 42),
                       prnd(0, 1) ? ((int64_t)1 << 52) - 1 : -((int64_t)1 << 52), zp); break;  // 極值
        case 3: set_mq(c, q, rnd_bits(43), rnd_bits(53), zp, true); break;  // 亂數，高位亂填
        default: set_mq(c, q, rnd_bits(36), rnd_bits(44), zp); break;
      }
    }
    emit(c);
  }

  // 陳彥儒的 host model 測資
  for (int i = 2; i < argc; ++i) emit_gold(argv[i]);

  fclose(out);
  printf("gen_ln_vectors: %d accepted cases, %d rejected cases, %d with the row quantizer (%ld of %ld rows not OK)",
         n_ok, n_bad, n_mq, n_mq_not_ok, n_mq_rows);
  if (argc > 2) printf(", %d host model cases (C model %s TFLM)", n_gold, gold_err ? "DIFFERS FROM" : "matches");
  printf("\n");
  return gold_err ? 1 : 0;
}
