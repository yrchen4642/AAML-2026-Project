// v3 Opt K 的測資：用 C model（sw/project/npu_emu.cc）跑一串指令，把每個指令、memory 和預期結果寫成
// sp_tb.v 讀的文字檔。同時在這裡檢查 C model 的 RUN_SP 和完整算（不跳過 0）的 RUN_Q8 結果一樣。
// 用法：gen_sp_vectors OUT.txt [big]    big：BERT 的大小（N = 125、K = 2048），給 Verilator 跑
//
// 檔案格式（每行一個動作，數字是 hex）：
//   W addr n w0 w1 ...            寫 memory（word address = addr / 4）
//   C f3 f7 rs1 rs2 rd            送指令，rd 要一樣
//   K addr n w0 w1 ...            比 memory
//   B r w                         上一個指令讀、寫的 beats 要剛好是這個數
//   S mode                        AXI 的 stall（0 沒有、1 隨機）
//   E kind n                      下一個指令的第 n 個 R beat（kind 1）或 B response（kind 2）回 SLVERR
//   Q                             結束
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "npu_cmd.h"

static const uint32_t BASE = 0x80000000u, SIZE = 1u << 21;
static uint8_t* mem;
static FILE* out;
static int fails, n_sp, n_perr, n_ovf, n_err;
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
static int pick(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }

static void put(char op, uint32_t off, uint32_t bytes) {
  fprintf(out, "%c %x %x", op, off / 4, (bytes + 3) / 4);
  for (uint32_t i = 0; i < (bytes + 3) / 4; ++i) {
    uint32_t w;
    memcpy(&w, mem + (off & ~3u) + 4 * i, 4);
    fprintf(out, " %x", w);
  }
  fprintf(out, "\n");
}
static void cmd(int f3, int f7, uint32_t a, uint32_t b, uint32_t rd) { fprintf(out, "C %x %x %x %x %x\n", f3, f7, a, b, rd); }

static void set_a(uint32_t o) { npu_set_a(mem + o); cmd(0, 0, BASE + o, 0, 0); }
static void set_b(uint32_t o) { npu_set_b(mem + o); cmd(1, 0, BASE + o, 0, 0); }
static void set_c(uint32_t o) { npu_set_c(mem + o); cmd(2, 0, BASE + o, 0, 0); }
static void set_mk(int m, int k) { npu_set_mk(m, k); cmd(3, 0, m, k, 0); }
static void set_nl(int n, int l) { npu_set_nl(n, l); cmd(5, 0, n, l, 0); }
static void set_ofs(int a, int b) { npu_set_ofs(a, b); cmd(6, 0, a, b, 0); }
static void set_bias(uint32_t o, uint32_t mode) {
  npu_emu_set_bias(o ? mem + o : nullptr, mode);
  cmd(0, 1, o ? BASE + o : 0, mode, 0);
}
static void set_q(int mult, int sh, int ofs, int lo, int hi) {
  npu_set_qm(mult, sh); cmd(1, 1, mult, sh, 0);
  npu_set_qo(ofs, lo, hi); cmd(2, 1, ofs, npu_qo_rs2(lo, hi), 0);
}
static void set_pf(uint32_t o, int m) { npu_set_pf(o ? mem + o : nullptr, m); cmd(0, 8, o ? BASE + o : 0, m, 0); }
static void sp_cap(uint32_t t1) { npu_emu_sp_cap(t1); cmd(1, 8, t1, 0, 0); }
static uint32_t run_q8() { uint32_t s = npu_run_q8(); cmd(4, 1, 0, 0, s); return s; }
static uint32_t run_sp() {
  npu_cnt_t a, b;
  npu_read_cnts(&a);
  const uint32_t s = npu_run_sp();
  npu_read_cnts(&b);
  cmd(2, 8, 0, 0, s);
  fprintf(out, "B %x %x\n", b.c[0] - a.c[0], b.c[3] - a.c[3]);
  s == NPU_STATUS_OK ? ++n_sp : ++n_perr;
  return s;
}

// memory 配置
enum { A0 = 0x1000, B0 = 0x24000, X0 = 0x28000, WT0 = 0x100000, WR0 = 0x180000, BI0 = 0x26000, C0 = 0x70000, LN0 = 0x27000, PF0 = 0x6C000 };

struct List { int tiles, n; };

// 一個 tile：K = 4 的 RUN_Q8，用 bias 控制輸出是 -128 的比例。zero 0–100（%）
static uint32_t capture(int t, int n, int zero, uint32_t cap, int m = 256) {
  for (int i = 0; i < 256 * 4; ++i) mem[A0 + i] = (uint8_t)rnd();
  for (int i = 0; i < n * 4; ++i) mem[B0 + i] = (uint8_t)rnd();
  // 每個輸出 = clamp((dot + bias) >> 6 - 128)。dot 的大小約 ±10000
  for (int i = 0; i < 256; ++i) {
    int32_t b;
    if (zero == 0) b = 400000;
    else if (zero == 100) b = -400000;
    else if (pick(0, 99) < zero) b = pick(0, 9) ? -400000 : -9000;       // 整個 k 都是 0，或偶爾不是
    else b = pick(-9000, 9000);
    memcpy(mem + BI0 + 4 * i, &b, 4);
  }
  put('W', A0, 1024); put('W', B0, n * 4); put('W', BI0, 1024);
  set_a(A0); set_b(B0); set_c(X0 + t * 256); set_mk(m, 4); set_nl(n, 2048);
  set_ofs(0, 5); set_bias(BI0, 0);
  set_q(1 << 30, -5, -128, -128, 127);
  sp_cap(cap);
  const uint32_t s = run_q8();
  return s;
}

static void check_c(uint32_t o, int m, int n, int ldc) {
  const uint32_t lo = (o - 8) & ~3u, hi = (o + (n - 1) * ldc + m + 11) & ~3u;
  put('K', lo, hi - lo);
}

// M 個輸出的 RUN_SP，並和完整算的 RUN_Q8（int32 部分用一般的迴圈）比
static void sparse(int tiles, int n, int m, int ldc, uint32_t c, bool bias, int wmode, int err = 0) {
  const int K = tiles * 256;
  for (int k = 0; k < K; ++k)
    for (int i = 0; i < 128; ++i)
      mem[WT0 + k * 128 + i] = wmode == 1 ? 0x80 : wmode == 2 ? (i & 1 ? 0x80 : 0x7f) : (uint8_t)rnd();
  for (int i = 0; i < 128; ++i) {
    const int32_t b = (int32_t)rnd() >> pick(4, 12);
    memcpy(mem + BI0 + 4 * i, &b, 4);
  }
  for (uint32_t i = 0; i < (uint32_t)(n * ldc + 32); ++i) mem[c - 16 + i] = (uint8_t)rnd();
  put('W', WT0, K * 128); put('W', BI0, 512); put('W', (c - 16) & ~3u, n * ldc + 36);
  set_a(WT0); set_c(c); set_mk(m, K); set_nl(n, ldc); set_ofs(0, 128);
  set_bias(bias ? BI0 : 0, 0);
  const int sh = -pick(8, 14), mult = (1 << 30) + (int)(rnd() >> 3), ofs = pick(-128, 127);
  int lo = -128, hi = 127;
  if (!pick(0, 3)) { lo = pick(-128, 0); hi = pick(0, 127); }
  set_q(mult, sh, ofs, lo, hi);
  if (err) {                                  // 這次會出錯，結果不比；C 的內容之後重新寫
    fprintf(out, "E %x %x\n", err, err == 1 ? pick(100, 400) : pick(0, n - 1));
    cmd(2, 8, 0, 0, 1);
    put('W', (c - 16) & ~3u, n * ldc + 36);
    ++n_err;
  }
  if (run_sp() != NPU_STATUS_OK) { check_c(c, m, n, ldc); return; }
  check_c(c, m, n, ldc);
  // 和 dense 比：W[m][K]，B = 記錄時寫出來的輸出（X0，stride 2048）
  std::vector<int8_t> ref(n * ldc + 8);
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < K; ++k) mem[WR0 + (size_t)i * K + k] = mem[WT0 + k * 128 + i];
  for (int i = 0; i < m; i += 64)
    for (int j = 0; j < n; ++j) {
      npu_set_a(mem + WR0 + (size_t)i * K); npu_set_b(mem + X0 + j * 2048); npu_set_c(&ref[j * ldc + i]);
      npu_set_mk(m - i < 64 ? m - i : 64, K); npu_set_nl(1, ldc);
      npu_emu_set_bias(bias ? mem + BI0 + 4 * i : nullptr, 0);
      if (npu_run_q8() != NPU_STATUS_OK) { printf("dense run rejected\n"); ++fails; }
    }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      if ((int8_t)mem[c + j * ldc + i] != ref[j * ldc + i]) {
        if (fails++ < 5) printf("FAIL sparse != dense n=%d m=%d\n", j, i);
      }
}

static bool build(int tiles, int n, int zero) {
  for (int t = 0; t < tiles; ++t)
    if (capture(t, n, zero < 0 ? pick(0, 100) : zero, t + 1) != NPU_STATUS_OK) return false;
  return true;
}

static void ln_run(uint32_t pass, bool ok) {
  for (int i = 0; i < 64; ++i) mem[LN0 + i] = (uint8_t)rnd();
  put('W', LN0, 64);
  for (uint32_t i = 0; i < 5; ++i) { npu_ln_set_ptr(i, mem + LN0 + 8 * i); cmd(0, 2, i, BASE + LN0 + 8 * i, 0); }
  npu_ln_set(NPU_LN_ROWS, ok ? 1 : 0); cmd(0, 2, NPU_LN_ROWS, ok ? 1 : 0, 0);
  npu_ln_set(NPU_LN_COLS, 4); cmd(0, 2, NPU_LN_COLS, 4, 0);
  npu_ln_set(NPU_LN_FLAGS, 0); cmd(0, 2, NPU_LN_FLAGS, 0, 0);
  for (int op = 0; op < NPU_LN_NUM_OPS; ++op)
    for (int f = 0; f < NPU_LN_NUM_FIELDS; ++f) { npu_ln_set(NPU_LN_Q(op, f), 0); cmd(0, 2, NPU_LN_Q(op, f), 0, 0); }
  cmd(1, 2, pass, 0, npu_ln_run(pass));
}

int main(int argc, char** argv) {
  if (argc < 2 || !(out = fopen(argv[1], "w"))) return 2;
  const bool big = argc > 2;
  mem = (uint8_t*)aligned_alloc(4096, SIZE);
  memset(mem, 0, SIZE);

  // 沒有 list 時不能跑
  fprintf(out, "S 0\n");
  sparse(1, 1, 1, 4, C0, true, 0);
  if (big) {
    for (int r = 0; r < 4; ++r) {
      fprintf(out, "S %d\n", r & 1);
      static const int z[4] = {92, 75, 97, 50};
      build(8, 125, z[r]);
      for (int b = 0; b < 2; ++b) sparse(8, 125, 128, 512, C0 + 128 * b, true, 0);
    }
    // 剛好放滿、多一個 token 就放不下
    fprintf(out, "S 0\n");
    build(8, 32, 0);
    sparse(8, 32, 128, 512, C0, false, 1);
    sparse(8, 32, 128, 512, C0, false, 2);
    n_ovf += 1;
    build(8, 33, 0);
    sparse(8, 33, 128, 512, C0, false, 0);
  } else {
    // 各種 tiles、N、密度；每個 list 跑 1–3 次 RUN_SP，M、ldc、C 的位置都不一樣
    for (int r = 0; r < 36; ++r) {
      fprintf(out, "S %d\n", r % 3 == 2);
      const int tiles = r < 3 ? 1 + r : (r % 9 == 0 ? 8 : pick(1, 4));
      const int n = r % 7 == 0 ? 1 : (r % 11 == 5 ? 128 : pick(1, 24));
      static const int z[6] = {-1, 100, 0, 95, 85, 60};
      build(tiles, n, z[r % 6]);
      for (int j = pick(1, 3); j > 0; --j) {
        const int m = pick(0, 2) ? 128 : pick(1, 128);
        sparse(tiles, n, m, m + pick(0, 1) * pick(0, 40), C0 + pick(0, 7), pick(0, 3) != 0, pick(0, 9) == 0 ? 2 : 0);
      }
      if (r % 5 == 1) {                       // 中間插一般的 RUN（有 prefetch），list 還要在，RUN_SP 之後 A 要重讀
        for (int i = 0; i < 4096; ++i) mem[A0 + i] = (uint8_t)rnd();
        put('W', A0, 4096);
        set_a(A0); set_b(B0); set_c(PF0); set_mk(4, 256); set_nl(1, 4); set_ofs(0, 3); set_bias(0, 0);
        set_pf(A0 + 1024, 4);
        run_q8();
        sparse(tiles, n, 128, 128, C0, true, 0);
        set_a(A0 + 1024); set_b(B0); set_c(PF0 + 64); set_mk(4, 256); set_nl(1, 4); set_ofs(0, 3);
        set_bias(0, 0);
        run_q8();
        put('K', PF0, 128);
      }
      if (r % 6 == 3) sparse(tiles, n, 128, 128, C0, true, 0, 1);    // R 出錯，重跑要對
      if (r % 6 == 4) sparse(tiles, n, 128, 132, C0 + 2, true, 0, 2);  // B 出錯
    }
    // 參數不合法：每次只錯一個，list 不變；最後再跑一次對的
    build(2, 3, 70);
    sparse(2, 3, 128, 128, C0, true, 0);
    for (int bad = 0; bad < 15; ++bad) {
      set_a(WT0 + (bad == 0 ? 64 : 0));
      set_c(C0);
      set_mk(bad == 1 ? 129 : bad == 2 ? 0 : 128, bad == 3 ? 256 : bad == 4 ? 768 : 512);
      set_nl(bad == 5 ? 2 : bad == 6 ? 4 : 3, bad == 7 ? 127 : bad == 8 ? 4097 : 128);
      set_ofs(bad == 9, bad == 10 ? 127 : 128);
      set_bias(bad == 11 ? BI0 + 2 : BI0, bad == 12);
      set_q(1 << 30, bad == 13 ? 1 : -8, bad == 14 ? 128 : 0, -128, 127);
      if (run_sp() != NPU_STATUS_PARAM_ERR) { printf("FAIL bad=%d accepted\n", bad); ++fails; }
    }
    put('K', C0 - 8, 3 * 128 + 16);
    sparse(2, 3, 128, 128, C0, true, 0);
    // prefetch 的位址、M、K 都和 RUN_SP 一樣：不能當成命中（有 bias、沒有 bias 各一次）
    build(1, 3, 60);
    for (int b = 0; b < 2; ++b) {
      set_a(A0); set_b(B0); set_c(PF0); set_mk(64, 256); set_nl(1, 64); set_ofs(0, 3); set_bias(0, 0);
      put('W', A0, 64 * 256); put('W', B0, 256);
      set_pf(WT0, 64);
      run_q8();
      sparse(1, 3, 64, 64, C0, b == 0, 0);
    }
    build(2, 3, 70);
    ln_run(1, false);                          // 被拒絕的 LN_RUN 不影響
    sparse(2, 3, 128, 128, C0, true, 0);
    ln_run(1, true);
    sparse(2, 3, 128, 128, C0, true, 0);       // 要回 PARAM_ERR
    // 記錄的順序和條件不對就沒有 list
    for (int bad = 0; bad < 8; ++bad) {
      build(1, 3, 60);
      switch (bad) {
        case 0: capture(2, 3, 60, 3); break;                 // 跳過一個 tile
        case 1: capture(1, 4, 60, 2); break;                 // N 不同
        case 2: capture(0, 129, 60, 1); break;               // N 太大
        case 3: capture(1, 3, 60, 2, 255); break;            // M 不是 256
        case 4: capture(1, 3, 60, 9); break;                 // tile 8
        case 5: capture(1, 3, 60, 0x80000002u); break;       // 高位要看
        case 6: capture(1, 3, 60, 2, 257); break;            // RUN 被拒絕
        case 7:                                              // 一般的 RUN（int32）
          set_c(X0); set_nl(1, 256); sp_cap(2);
          cmd(4, 0, 0, 0, npu_run());
          break;
      }
      // K 是壞掉的那次之前、之後的 tile 數，都要被拒絕
      for (int t = 1; t <= 3; ++t) sparse(t, 3, 16, 16, C0, true, 0);
    }
    // 記錄的那次 RUN 出錯：list 丟掉
    build(1, 3, 60);
    set_c(X0 + 256); sp_cap(2);
    fprintf(out, "E 2 1\n");
    cmd(4, 1, 0, 0, 1);
    npu_emu_sp_cap(99); npu_emu_run_q8();      // C model 沒有 AXI error，用這個丟掉 list
    sparse(1, 3, 16, 16, C0, true, 0);
    sparse(2, 3, 16, 16, C0, true, 0);
    // SP_CAP 只給下一筆 RUN；0 = 不記錄
    build(1, 3, 60);
    capture(1, 3, 60, 0);
    sparse(1, 3, 16, 16, C0, true, 0);
  }
  fprintf(out, "Q\n");
  fclose(out);
  printf("gen_sp_vectors: %d RUN_SP, %d rejected, %d AXI errors, %d mismatches against dense\n", n_sp, n_perr, n_err, fails);
  return fails != 0;
}
