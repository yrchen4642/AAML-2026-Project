// gen_v2_vectors.cc：用 software 的 C model（sw/npu_v2_draft/npu_emu_v2.cc）產生 NPU_tb.v 比對用的測資。
// 每個 case 的 A、B 由 xorshift32(seed) 依序產生（先 A 再 B，一個 byte 用一次 xorshift，padding bytes 也是亂數），
// NPU_tb.v 用同一個 xorshift32 在 memory model 裡重建資料，所以檔案只需要放 status 和 C。
//
// 輸出格式（數字都是 hex）：
//   CASE m k n ldc a_off b_off a_lo b_lo c_lo seed status
//   status = 0 時接著 N·M 行 C[n·ldc + m]（n 在外層）
// a_lo、b_lo、c_lo 是 address 的低 2 bits，用來測 alignment。
//
// 用法（在 Platform/hw 執行，tb/run_v2_sim.sh 會做）：
//   g++ -DNPU_SW_EMU -I../sw/npu_v2_draft tb/gen_v2_vectors.cc ../sw/npu_v2_draft/npu_emu_v2.cc -o gen
//   ./gen vectors.txt
#include <cstdint>
#include <cstdio>
#include <vector>

#include "npu_cmd_v2.h"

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
    uint32_t       kmax = (65536 / m) & ~3u;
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
  ok(33, 2048, 1, 33, 0, 0);            // M·K4 = 67584
  ok(256, 257, 1, 256, 0, 0);           // K4 = 260，M·K4 = 66560
  ok(255, 257, 1, 255, 0, 0);           // M·K = 65535 沒超過，M·K4 = 66300 超過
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

  fclose(out);
  printf("%d status-0 cases, %d status-2 cases\n", n_ok, n_bad);
  return 0;
}
