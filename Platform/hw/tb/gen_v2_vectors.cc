// gen_v2_vectors.cc：用 software 的 C model（sw/project/npu_emu.cc）產生 NPU_tb.v 比對用的測資。
// 每個 case 的 A、B 由 xorshift32(seed) 依序產生（先 A 再 B，一個 byte 用一次 xorshift，padding bytes 也是亂數），
// NPU_tb.v 用同一個 xorshift32 在 memory model 裡重建資料，所以檔案只需要放 status 和 C。
//
// 輸出格式（數字都是 hex）：
//   CASE m k n ldc a_off b_off a_lo b_lo c_lo seed status
//   status = 0 時接著 N·M 行 C[n·ldc + m]（n 在外層）
//   CASE8 m k n ldc a_off b_off a_lo b_lo c_lo seed status bias_on bias_lo bias_sh mult shift out_off act
//   RUN_Q8（Opt 3）。status = 0 時接著 N·M 行 int8 的 C[n·ldc + m]（ldc 單位 byte）。
//   bias 在 A、B 之後由同一個 xorshift32 產生：bias[m] = (int32) xorshift >> bias_sh（arithmetic shift）。
//   mult、shift、out_off、act 是 SET_QM、SET_QO 的 rs1、rs2 原值。
// a_lo、b_lo、c_lo、bias_lo 是 address 的低 2 bits，用來測 alignment（RUN_Q8 的 C 可以不對齊）。
//
// 用法（在 Platform/hw 執行，tb/run_v2_sim.sh 會做）：
//   g++ -DNPU_SW_EMU -I../sw/project tb/gen_v2_vectors.cc ../sw/project/npu_emu.cc -o gen
//   ./gen vectors.txt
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

struct Case {
  uint32_t m, k, n, ldc;
  int32_t  ao, bo;
  uint32_t a_lo, b_lo, c_lo;
};

static FILE*    out;
static uint32_t case_no = 0;
static int      n_ok = 0, n_bad = 0;

static void emit(const Case& c) {
  const uint32_t seed = 0x9E3779B9u * ++case_no;

  // 不合法的值只用來測 status 2，C model 不會碰 memory，buffer 給最小的就好。
  const uint32_t mm  = (c.m >= 1 && c.m <= 256) ? c.m : 1;
  const uint32_t kk4 = (c.k >= 1 && c.k <= 2048) ? (uint32_t)npu_k4((int)c.k) : 4;
  const uint32_t nn  = (c.n >= 1 && c.n <= 4096) ? c.n : 1;
  const uint32_t ll  = (c.ldc >= mm && c.ldc <= 4096) ? c.ldc : mm;

  std::vector<uint8_t> a(mm * kk4 + 8), b(nn * kk4 + 8);
  std::vector<int32_t> cbuf((nn - 1) * ll + mm + 8, 0x5A5A5A5A);

  xs = seed;
  for (uint32_t i = 0; i < mm * kk4; ++i) a[i] = (uint8_t)xs_next();
  for (uint32_t i = 0; i < nn * kk4; ++i) b[i] = (uint8_t)xs_next();

  npu_set_a(a.data() + c.a_lo);
  npu_set_b(b.data() + c.b_lo);
  npu_set_c((uint8_t*)cbuf.data() + c.c_lo);
  npu_set_mk((int)c.m, (int)c.k);
  npu_set_nl((int)c.n, (int)c.ldc);
  npu_set_ofs(c.ao, c.bo);
  const uint32_t status = npu_run();

  fprintf(out, "CASE %x %x %x %x %x %x %x %x %x %x %x\n", c.m, c.k, c.n, c.ldc, (uint32_t)c.ao,
          (uint32_t)c.bo, c.a_lo, c.b_lo, c.c_lo, seed, status);
  if (status == NPU_STATUS_OK) {
    for (uint32_t n = 0; n < c.n; ++n)
      for (uint32_t m = 0; m < c.m; ++m) fprintf(out, "%08x\n", (uint32_t)cbuf[n * c.ldc + m]);
    ++n_ok;
  } else {
    ++n_bad;
  }
}

static void ok(uint32_t m, uint32_t k, uint32_t n, uint32_t ldc, int32_t ao, int32_t bo) {
  emit({m, k, n, ldc, ao, bo, 0, 0, 0});
}

struct Q8 {
  uint32_t bias_on, bias_lo, bias_sh;
  uint32_t mult, shift, ofs, act;
};

static int n8_ok = 0, n8_bad = 0;

static void emit8(const Case& c, const Q8& q) {
  const uint32_t seed = 0x9E3779B9u * ++case_no;

  const uint32_t mm  = (c.m >= 1 && c.m <= 256) ? c.m : 1;
  const uint32_t kk4 = (c.k >= 1 && c.k <= 2048) ? (uint32_t)npu_k4((int)c.k) : 4;
  const uint32_t nn  = (c.n >= 1 && c.n <= 4096) ? c.n : 1;
  const uint32_t ll  = (c.ldc >= mm && c.ldc <= 4096) ? c.ldc : mm;
  const uint32_t span = (nn - 1) * ll + mm;

  std::vector<uint8_t> a(mm * kk4 + 8), b(nn * kk4 + 8), cb(span + 16, 0x5A);
  std::vector<int32_t> bias(mm + 2);

  xs = seed;
  for (uint32_t i = 0; i < mm * kk4; ++i) a[i] = (uint8_t)xs_next();
  for (uint32_t i = 0; i < nn * kk4; ++i) b[i] = (uint8_t)xs_next();
  for (uint32_t i = 0; i < mm; ++i) bias[i] = (int32_t)xs_next() >> q.bias_sh;

  npu_set_a(a.data() + c.a_lo);
  npu_set_b(b.data() + c.b_lo);
  npu_set_c(cb.data() + 4 + c.c_lo);
  npu_set_mk((int)c.m, (int)c.k);
  npu_set_nl((int)c.n, (int)c.ldc);
  npu_set_ofs(c.ao, c.bo);
  npu_emu_set_bias(q.bias_on ? (const uint8_t*)bias.data() + q.bias_lo : nullptr, 0);
  npu_emu_set_qm(q.mult, q.shift);
  npu_emu_set_qo(q.ofs, q.act);
  const uint32_t status = npu_run_q8();

  fprintf(out, "CASE8 %x %x %x %x %x %x %x %x %x %x %x %x %x %x %x %x %x %x\n", c.m, c.k, c.n,
          c.ldc, (uint32_t)c.ao, (uint32_t)c.bo, c.a_lo, c.b_lo, c.c_lo, seed, status, q.bias_on,
          q.bias_lo, q.bias_sh, q.mult, q.shift, q.ofs, q.act);
  if (status == NPU_STATUS_OK) {
    for (uint32_t n = 0; n < c.n; ++n)
      for (uint32_t m = 0; m < c.m; ++m) fprintf(out, "%02x\n", cb[4 + c.c_lo + n * c.ldc + m]);
    ++n8_ok;
  } else {
    ++n8_bad;
  }
}

static int clog2(uint32_t k) {
  int r = 0;
  while ((1u << r) < k) ++r;
  return r;
}

// 讓輸出分布在 int8 裡的 shift（offset 小的時候 |acc| 約 sqrt(K) · 2^12）
static uint32_t spread_shift(uint32_t k, uint32_t extra) {
  int sh = -(clog2(k) / 2 + 7 + (int)extra);
  if (sh < -31) sh = -31;
  return (uint32_t)sh;
}

// 合法的 RUN_Q8：C 從 C_base + c_lo 開始，bias_on 時 bias word aligned
static void q8(uint32_t m, uint32_t k, uint32_t n, uint32_t ldc, int32_t ao, int32_t bo,
               uint32_t c_lo, uint32_t bias_on, uint32_t bias_sh, uint32_t mult, int32_t shift,
               int32_t ofs, int32_t lo, int32_t hi) {
  emit8({m, k, n, ldc, ao, bo, 0, 0, c_lo},
        {bias_on, 0, bias_sh, mult, (uint32_t)shift, (uint32_t)ofs, npu_qo_rs2(lo, hi)});
}

// RUN_Q8 參數不合法（shape 合法），q 是原值
static void q8_bad(const Q8& q, uint32_t a_lo = 0, uint32_t b_lo = 0, uint32_t c_lo = 1) {
  emit8({8, 4, 2, 9, 0, 0, a_lo, b_lo, c_lo}, q);
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <out.txt>\n", argv[0]);
    return 1;
  }
  out = fopen(argv[1], "w");
  if (!out) return 1;

  // 1. 小尺寸、K % 4 的四種情況、offset 的極端值、ldc > M
  ok(1, 1, 1, 1, 0, 0);
  ok(1, 3, 2, 1, -128, 128);
  ok(3, 5, 2, 4, 128, -128);
  ok(2, 33, 3, 5, 37, -99);
  ok(7, 31, 2, 7, -1, 1);
  ok(5, 32, 2, 9, 0, 0);
  ok(4, 64, 3, 4, -128, -128);
  ok(9, 63, 2, 12, 128, 128);
  ok(16, 65, 4, 16, 5, -7);

  // 2. 邊界：M·K4 剛好 65536、A buffer 最壞的排法（K = 257）、ldc = 4096
  ok(256, 256, 2, 256, -128, 128);
  ok(32, 2048, 2, 32, 128, -128);
  ok(252, 257, 2, 252, -5, 3);
  ok(1, 2048, 3, 1, 127, -127);
  ok(256, 1, 3, 4096, -128, -128);
  ok(255, 253, 1, 4096, 1, 0);

  // 3. BERT-Medium 的 tiles，N = 125 個 tokens（input offset 是 -zero_point，weight offset 0）
  ok(128, 512, 125, 512, 128, 0);       // Q/K/V/O、FFN up 的一個 tile
  ok(32, 2048, 125, 512, 3, 0);         // FFN down
  ok(125, 64, 125, 125, -20, 7);        // QKᵀ
  ok(64, 125, 125, 64, 128, -1);        // AV

  // 3b. v3 Opt C（P = 128）：a_off = 0、b_off ≠ -128、K > P 時一次算兩列
  ok(127, 512, 3, 127, 0, 128);         // M 是奇數：最後一列單獨算；b_off = 128
  ok(255, 257, 2, 255, 0, -127);        // K = 257：每列 3 個 entries，最後一個 1 lane；b_off = -127
  ok(1, 2048, 2, 1, 0, 5);              // M = 1：只有單獨的一列
  ok(2, 129, 3, 2, 0, 0);               // K = P + 1
  ok(256, 256, 3, 256, 0, 17);          // M = 256
  ok(3, 128, 2, 3, 0, 1);               // K = P：每列只有 1 個 entry，不 pack
  ok(8, 200, 2, 8, 0, -128);            // b_off = -128：不 pack
  ok(8, 200, 2, 8, 1, 0);               // a_off ≠ 0：不 pack

  // 3c. v3 Opt D：M·ceil(K/128) ≤ 1024（A 最多 128 KB）
  ok(64, 2048, 2, 64, -128, 128);       // 剛好 1024，128 KB
  ok(64, 2048, 2, 64, 0, -127);         // 同上，pack
  ok(256, 512, 2, 256, 0, 9);           // 1024，pack
  ok(128, 1024, 2, 128, 3, -3);         // 1024
  ok(204, 513, 2, 204, 0, 2);           // 1020，每列 5 個 entries，最後一個 1 lane
  ok(255, 384, 2, 255, 0, 128);         // 765，M 是奇數

  // 4. 隨機尺寸
  uint32_t r = 2026;
  auto rnd = [&r](uint32_t mod) {
    r ^= r << 13;
    r ^= r >> 17;
    r ^= r << 5;
    return r % mod;
  };
  for (int i = 0; i < 40; ++i) {
    const uint32_t m    = 1 + rnd(256);
    uint32_t       kmax = (1024 / m) * 128;    // M·ceil(K/128) ≤ 1024
    if (kmax > 2048) kmax = 2048;
    const uint32_t k   = 1 + rnd(kmax);
    const uint32_t n   = 1 + rnd(4);
    const uint32_t ldc = m + rnd(6);
    ok(m, k, n, ldc, (int32_t)rnd(257) - 128, (int32_t)rnd(257) - 128);
  }

  // 5. 參數不合法：status 2。用完整 32 bits 檢查，低 bits 看起來合法也要擋。
  ok(0, 8, 1, 8, 0, 0);
  ok(257, 1, 1, 257, 0, 0);
  ok(8, 0, 1, 8, 0, 0);
  ok(8, 2049, 1, 8, 0, 0);
  ok(65, 2048, 1, 65, 0, 0);            // M·ceil(K/128) = 1040
  ok(256, 513, 1, 256, 0, 0);           // 1280
  ok(205, 513, 1, 205, 0, 0);           // 1025，M·K4 = 105780 沒超過 128 KB
  ok(129, 1024, 1, 129, 0, 0);          // 1032
  ok(0x208, 4, 1, 0x208, 0, 0);         // M = 520，低 9 bits 是 8，ldc 也是 520
  ok(8, 4, 0, 8, 0, 0);
  ok(8, 4, 4097, 8, 0, 0);
  ok(8, 4, 1, 7, 0, 0);                 // ldc < M
  ok(8, 4, 1, 4097, 0, 0);
  ok(8, 4, 1, 8, -129, 0);
  ok(8, 4, 1, 8, 129, 0);
  ok(8, 4, 1, 8, 0, -129);
  ok(8, 4, 1, 8, 0, 129);
  ok(8, 4, 1, 8, (int32_t)0x80000000u, 0);
  ok(8, 4, 1, 8, 0, 0x7FFFFFFF);
  ok(8, 4, 1, 8, 256, 0);               // 低 9 bits 是 -256
  ok(8, 4, 1, 8, 0, -256);
  ok(0x101, 4, 1, 0x101, 0, 0);         // 低 8 bits 是 1
  ok(0x200, 4, 1, 0x200, 0, 0);         // 低 9 bits 是 0
  ok(0xFFFFFFFFu, 4, 1, 8, 0, 0);
  ok(8, 0x1004, 1, 8, 0, 0);            // 低 12 bits 是 4
  ok(8, 0x10000, 1, 8, 0, 0);
  ok(8, 4, 0x2001, 8, 0, 0);            // 低 13 bits 是 1
  ok(8, 4, 1, 0x2008, 0, 0);            // 低 13 bits 是 8
  ok(8, 4, 1, 0xFFFFFFFFu, 0, 0);
  emit({8, 4, 1, 8, 0, 0, 1, 0, 0});
  emit({8, 4, 1, 8, 0, 0, 0, 2, 0});
  emit({8, 4, 1, 8, 0, 0, 0, 0, 3});

  // 6. RUN_Q8：C 從 4 種 byte 位置開始、K % 4 的四種情況、ldc = M（列和列共用 word）、有沒有 bias
  for (uint32_t c_lo = 0; c_lo < 4; ++c_lo)
    for (uint32_t k = 1; k <= 5; ++k) {
      const uint32_t m = 1 + rnd(9), ldc = m + rnd(3) * (c_lo & 1);
      q8(m, k, 1 + rnd(4), ldc, (int32_t)rnd(7) - 3, (int32_t)rnd(7) - 3, c_lo, k & 1, rnd(32),
         0x40000000u | rnd(1u << 30), (int32_t)spread_shift(k, rnd(3)), (int32_t)rnd(256) - 128,
         -128, 127);
    }
  q8(1, 9, 7, 1, 2, -1, 3, 1, 20, 0x5A5A5A5A, -10, 0, -128, 127);    // M = 1、ldc = 1：7 bytes 連在一起
  q8(4, 31, 3, 4, 1, 1, 3, 1, 12, 0x7FFFFFFF, -9, -7, -128, 127);     // 從 byte 3 開始的 4 bytes 跨 2 words
  q8(256, 256, 2, 256, -1, 2, 3, 1, 8, 0x6D3A06D4, -11, 5, -128, 127); // M = 256 從 byte 3 開始：65 words
  q8(256, 256, 2, 257, 0, 0, 3, 0, 0, 0x6D3A06D4, -11, -1, -128, 127);
  q8(252, 257, 2, 252, 1, 1, 1, 1, 16, 0x4CCCCCCD, -11, 0, -128, 127);
  q8(32, 2048, 2, 32, 1, -1, 2, 1, 4, 0x55555555, -13, 3, -128, 127);
  q8(256, 1, 3, 4096, 3, 3, 2, 1, 22, 0x7FFFFFFF, -7, 0, -128, 127); // ldc = 4096
  // 參數的極端值：shift = 0、-31，mult = 0、2^31 - 1，out_off ±，act_min = act_max，ReLU
  q8(9, 40, 2, 11, 2, 3, 1, 1, 0, 0x7FFFFFFF, 0, 127, -128, 127);
  q8(9, 40, 2, 11, 2, 3, 2, 1, 0, 0x7FFFFFFF, -31, -128, -128, 127);
  q8(9, 40, 2, 11, 2, 3, 3, 1, 0, 0, -5, 17, -128, 127);
  q8(9, 40, 2, 11, 2, 3, 0, 1, 18, 0x40000000, -10, -3, 5, 5);
  q8(9, 40, 2, 11, 2, 3, 1, 1, 18, 0x40000000, -10, -128, -128, -128);
  q8(9, 40, 2, 11, 2, 3, 2, 1, 18, 0x40000000, -10, -128, -128, 127);  // FFN up：zp_out = -128 的 ReLU
  q8(9, 40, 2, 11, 2, 3, 3, 1, 18, 0x40000000, -10, 30, 30, 127);      // act_min = zp_out 的 ReLU
  for (uint32_t sh = 0; sh < 32; ++sh)
    q8(5, 12, 1, 5, 1, -2, sh & 3, sh & 1, rnd(32), 0x40000000u | rnd(1u << 30), -(int32_t)sh,
       (int32_t)rnd(256) - 128, -128, 127);

  // 7. RUN_Q8 的 BERT-Medium tiles（input offset = -zero_point）。資料是亂數，shift 選讓輸出分散在 int8 的值；
  //    第一個用 op #17 的 multiplier 和 output offset（實際 shift 是 -9）。
  q8(128, 512, 125, 512, 0, 56, 0, 1, 14, 1649841118u, -11, -3, -128, 127);  // Q/K/V/O、FFN up 的一個 tile
  q8(32, 2048, 125, 512, 0, 3, 0, 1, 14, 0x5F5E1000u, -12, 9, -128, 127);    // FFN down
  q8(64, 2048, 125, 512, 0, 3, 0, 1, 14, 0x5F5E1000u, -12, 9, -128, 127);    // FFN down，v3 Opt D 的 tile
  q8(256, 512, 125, 512, 0, 56, 0, 1, 14, 1649841118u, -11, -3, -128, 127);  // Q/K/V/O、FFN up，v3 Opt D 的 tile
  q8(125, 64, 125, 125, -20, 7, 0, 0, 0, 0x7A120000u, -10, -1, -128, 127);   // QKᵀ：每列 125 bytes
  q8(64, 125, 125, 64, 128, -1, 0, 0, 0, 0x4C4B4000u, -12, 4, -128, 127);    // AV
  q8(2, 512, 1, 2, 0, 98, 2, 1, 14, 0x6B8F2A31u, -10, 12, -128, 127);        // classifier：2 bytes
  // v3 Opt C 的 pack：M 是奇數、C 從不同的 byte 開始、b_off 的兩個極端
  q8(127, 512, 5, 127, 0, 77, 1, 1, 14, 1649841118u, -11, -3, -128, 127);
  q8(33, 1984, 3, 35, 0, -127, 2, 1, 14, 0x5F5E1000u, -12, 9, -128, 127);
  q8(1, 300, 4, 1, 0, 128, 3, 1, 14, 0x6B8F2A31u, -10, 0, -128, 127);
  q8(256, 129, 2, 256, 0, 0, 0, 0, 0, 0x4CCCCCCDu, -9, 5, -128, 127);

  // 8. RUN_Q8 隨機尺寸和參數
  for (int i = 0; i < 40; ++i) {
    const uint32_t m    = 1 + rnd(256);
    uint32_t       kmax = (1024 / m) * 128;    // M·ceil(K/128) ≤ 1024
    if (kmax > 2048) kmax = 2048;
    const uint32_t k     = 1 + rnd(kmax);
    const bool     small = rnd(4) != 0;
    const int32_t  ao    = small ? (int32_t)rnd(7) - 3 : (int32_t)rnd(257) - 128;
    const int32_t  bo    = small ? (int32_t)rnd(7) - 3 : (int32_t)rnd(257) - 128;
    const int32_t  shift = rnd(5) == 0 ? -(int32_t)rnd(32) : (int32_t)spread_shift(k, rnd(3));
    int32_t lo = -128, hi = 127;
    if (rnd(4) == 0) {
      lo = (int32_t)rnd(256) - 128;
      hi = lo + (int32_t)rnd((uint32_t)(128 - lo));
    }
    q8(m, k, 1 + rnd(4), m + rnd(6), ao, bo, rnd(4), rnd(2), rnd(32), 0x40000000u | rnd(1u << 30),
       shift, (int32_t)rnd(256) - 128, lo, hi);
  }

  // 9. RUN_Q8 參數不合法：status 2。邊界兩側都測（合法那側在上面），用完整 32 bits 檢查。
  const uint32_t act_full = npu_qo_rs2(-128, 127);
  q8_bad({1, 0, 0, 0x80000000u, (uint32_t)-8, 0, act_full});              // mult ≥ 2^31
  q8_bad({1, 0, 0, 0xFFFFFFFFu, (uint32_t)-8, 0, act_full});
  q8_bad({1, 0, 0, 0x40000000u, 1, 0, act_full});                         // shift = 1
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-32, 0, act_full});             // shift = -32，低 5 bits 是 0
  q8_bad({1, 0, 0, 0x40000000u, 0x80000000u, 0, act_full});
  q8_bad({1, 0, 0, 0x40000000u, 0x7FFFFFFFu, 0, act_full});
  q8_bad({1, 0, 0, 0x40000000u, 0xFFFFFFC1u, 0, act_full});               // -63，低 5 bits 是 1
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 128, act_full});            // out_off = 128
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, (uint32_t)-129, act_full});
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0x100, act_full});          // 低 8 bits 是 0
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0xFFFFFF00u, act_full});    // -256
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0, npu_qo_rs2(-129, 127)});
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0, npu_qo_rs2(-128, 128)});
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0, npu_qo_rs2(1, 0)});      // act_min > act_max
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0, 0x007F0080u});           // act_min = 128，低 8 bits 是 -128
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0, 0x0080FF80u});           // act_max = 128
  q8_bad({1, 0, 0, 0x40000000u, (uint32_t)-8, 0, 0xFF7F0000u});           // act_max = -129
  q8_bad({1, 1, 0, 0x40000000u, (uint32_t)-8, 0, act_full});              // bias 不對齊
  q8_bad({1, 2, 0, 0x40000000u, (uint32_t)-8, 0, act_full});
  q8_bad({1, 3, 0, 0x40000000u, (uint32_t)-8, 0, act_full});
  q8_bad({0, 0, 0, 0x40000000u, (uint32_t)-8, 0, act_full}, 1, 0, 0);     // A 不對齊
  q8_bad({0, 0, 0, 0x40000000u, (uint32_t)-8, 0, act_full}, 0, 2, 3);     // B 不對齊
  emit8({8, 4, 2, 7, 0, 0, 0, 0, 1}, {1, 0, 0, 0x40000000u, (uint32_t)-8, 0, act_full}); // ldc < M
  emit8({8, 4, 2, 4097, 0, 0, 0, 0, 1}, {1, 0, 0, 0x40000000u, (uint32_t)-8, 0, act_full});
  emit8({33, 2048, 1, 33, 0, 0, 0, 0, 1}, {1, 0, 0, 0x40000000u, (uint32_t)-8, 0, act_full});

  fclose(out);
  printf("%d status-0 cases, %d status-2 cases; RUN_Q8: %d status-0, %d status-2\n", n_ok, n_bad,
         n8_ok, n8_bad);
  return 0;
}
