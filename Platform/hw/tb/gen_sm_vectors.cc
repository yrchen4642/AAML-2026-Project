// gen_sm_vectors.cc：用 software 的 C model（sw/project/npu_emu.cc）產生 sm_tb.v 比對用的 softmax 測資（v3 Opt E）。
// 每個 case 先拿 C model 和 TFLM 的 reference_ops::Softmax（輸入是 LUT 之後的 v）比，不一樣就印出來並回傳 1，
// 所以 sm_tb 比的答案等於 TFLM 的結果。
//
// EXP0 照 sw/project/fast_ops.cc 的 softmax_table 建（gemmlowp 的 exp_on_negative_values），
// softmax 的參數照 TFLM softmax_common.cc（PreprocessSoftmaxScaling、CalculateInputRadius，beta = 1）。
//
// 輸出格式（數字都是 hex）：
//   SM rows cols stride mode src_lo dst_lo status
//   320 行 table 的 words（LUT 64 words、EXP0 256 words，little endian）
//   ceil(rows_in·cols / 4) 行 input 的 words（rows_in = mode bit 0 ? 1 : rows，最後一個 word 不足的 bytes 補亂數）
//   status = 0 時接著 rows·ceil(cols / 4) 行 output 的 words（第 r 列第 w 個 word，超過 cols 的 bytes 是 0，tb 不比）
// src_lo、dst_lo 是 address 的低 2 bits，用來測 alignment。
//
// 用法（在 Platform/hw 執行，tb/run_v2_sim.sh 會做）：
//   g++ -DNPU_SW_EMU -I../sw/project -isystem <tflite-micro 和 third_party> tb/gen_sm_vectors.cc
//       ../sw/project/npu_emu.cc <tflite-micro>/tensorflow/lite/kernels/internal/quantization_util.cc -o gen
//   ./gen vectors.txt
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "npu_cmd.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"

using namespace tflite;

static uint32_t xs = 0x50F7A11Du;
static uint32_t xs_next() {
  xs ^= xs << 13;
  xs ^= xs >> 17;
  xs ^= xs << 5;
  return xs;
}
static int32_t rnd(int32_t lo, int32_t hi) { return lo + (int32_t)(xs_next() % (uint32_t)(hi - lo + 1)); }
static float rndlog(float lo, float hi) {
  const double u = (xs_next() >> 8) / 16777216.0;
  return (float)std::exp(std::log(lo) + u * (std::log(hi) - std::log(lo)));
}

static SoftmaxParams softmax_params(float in_scale) {   // softmax_common.cc，beta = 1
  SoftmaxParams p = {};
  int left_shift;
  PreprocessSoftmaxScaling(1.0, (double)in_scale, 5, &p.input_multiplier, &left_shift);
  p.input_left_shift = left_shift;
  p.diff_min = -1.0 * CalculateInputRadius(5, p.input_left_shift);
  return p;
}

// fast_ops.cc 的 softmax_table：EXP0[d]，-d < diff_min 時是 -1
static void build_exp0(const SoftmaxParams& p, int32_t exp0[256]) {
  typedef gemmlowp::FixedPoint<int32_t, 5> FScaledDiff;
  for (int d = 0; d < 256; ++d) {
    if (-d >= p.diff_min) {
      const int32_t r =
          MultiplyByQuantizedMultiplierGreaterThanOne(-d, p.input_multiplier, p.input_left_shift);
      exp0[d] = gemmlowp::exp_on_negative_values(FScaledDiff::FromRaw(r)).raw();
    } else {
      exp0[d] = -1;
    }
  }
}

enum LutKind { kLutRandom, kLutIdentity, kLutConst, kLutNarrow, kLutMonotone, kNumLutKinds };

static void build_lut(int kind, uint8_t lut[256]) {
  const int c0 = rnd(-128, 127), lo = rnd(-128, 120), w = rnd(0, 7);
  for (int i = 0; i < 256; ++i) {
    int v;
    switch (kind) {
      case kLutIdentity: v = i - 128; break;
      case kLutConst:    v = c0; break;
      case kLutNarrow:   v = lo + rnd(0, w); break;                 // 每一列只有幾個不同的值
      case kLutMonotone: v = std::min(127, std::max(-128, (i - 128) * rnd(1, 3) / 2 + c0 / 4)); break;
      default:           v = rnd(-128, 127); break;
    }
    lut[i] = (uint8_t)(int8_t)v;
  }
}

static int failures = 0;

static void emit_case(FILE* f, int rows, int cols, uint32_t stride, uint32_t mode, int src_lo,
                      int dst_lo, float in_scale, int lut_kind) {
  const SoftmaxParams p = softmax_params(in_scale);
  uint8_t tab[NPU_SM_TAB_BYTES] __attribute__((aligned(4)));
  int32_t exp0[256];
  build_lut(lut_kind, tab);
  build_exp0(p, exp0);
  for (int i = 0; i < 256; ++i)
    for (int b = 0; b < 4; ++b) tab[256 + 4 * i + b] = (uint8_t)((uint32_t)exp0[i] >> (8 * b));

  const int rows_in = (mode & 1u) ? 1 : rows;
  const int in_words = (rows_in * cols + 3) / 4;
  std::vector<uint8_t> in(4 * (size_t)in_words + 4);
  for (size_t i = 0; i < in.size(); ++i) in[i] = (uint8_t)xs_next();

  // C model：status 用參數本身判斷，address 用 host 的 buffer 加上 lo
  const int cw = (cols + 3) / 4;
  std::vector<uint8_t> out((size_t)rows * (stride ? stride : 4) + 4 * (size_t)cw + 8, 0);
  npu_emu_sm_load(tab);
  npu_emu_sm_set_ptr(NPU_SM_SRC, in.data() + src_lo);
  npu_emu_sm_set_ptr(NPU_SM_DST, out.data() + dst_lo);
  npu_emu_sm_set(NPU_SM_STRIDE, stride);
  npu_emu_sm_set(NPU_SM_COLS, (uint32_t)cols);
  npu_emu_sm_set(NPU_SM_ROWS, (uint32_t)rows);
  npu_emu_sm_set(NPU_SM_MODE, mode);
  // C model 的 src 要從 in.data() 開始（tb 的 src 是 SRC_AREA + lo，讀的 bytes 從 lo 開始）
  const uint32_t status = npu_emu_sm_run();

  fprintf(f, "SM %x %x %x %x %x %x %x\n", rows, cols, stride, mode, src_lo, dst_lo, status);
  for (int i = 0; i < NPU_SM_TAB_BYTES / 4; ++i)
    fprintf(f, "%08x\n", (uint32_t)tab[4 * i] | (uint32_t)tab[4 * i + 1] << 8 |
                             (uint32_t)tab[4 * i + 2] << 16 | (uint32_t)tab[4 * i + 3] << 24);
  for (int i = 0; i < in_words; ++i) {
    const uint8_t* b = in.data() + src_lo + 4 * i;
    fprintf(f, "%08x\n", (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24);
  }
  if (status != NPU_STATUS_OK) return;

  // TFLM：v = LUT[x + 128] 之後的 softmax
  std::vector<int8_t> v((size_t)rows_in * cols), ref((size_t)rows_in * cols);
  for (size_t i = 0; i < v.size(); ++i) v[i] = (int8_t)tab[in[src_lo + i] ^ 0x80u];
  const int32_t dims[2] = {rows_in, cols};
  const RuntimeShape s(2, dims);
  reference_ops::Softmax(p, s, v.data(), s, ref.data());
  int bad = 0;
  for (int r = 0; r < rows; ++r) {
    const int ri = (mode & 1u) ? 0 : r;
    for (int c = 0; c < cols; ++c)
      if ((int8_t)out[dst_lo + (size_t)r * stride + c] != ref[(size_t)ri * cols + c]) ++bad;
  }
  if (bad) {
    printf("FAIL C model vs TFLM: rows=%d cols=%d mode=%u scale=%g lut=%d: %d mismatches\n", rows, cols,
           mode, in_scale, lut_kind, bad);
    ++failures;
  }
  for (int r = 0; r < rows; ++r)
    for (int w = 0; w < cw; ++w) {
      uint32_t word = 0;
      for (int b = 0; b < 4; ++b)
        if (4 * w + b < cols) word |= (uint32_t)out[dst_lo + (size_t)r * stride + 4 * w + b] << (8 * b);
      fprintf(f, "%08x\n", word);
    }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s vectors.txt\n", argv[0]);
    return 2;
  }
  FILE* f = fopen(argv[1], "w");
  if (!f) return 2;
  int n = 0;

  // BERT 的 attention：8 個 head × 125 列 × 125，輸出寫到 128 bytes 一列（g_staged）
  emit_case(f, 1000, 125, 128, 0, 0, 0, 0.0625f, kLutRandom), ++n;
  emit_case(f, 1000, 125, 128, 1, 0, 0, 0.0625f, kLutConst), ++n;   // 2c：只算第 0 列
  // 邊界的 cols、各種 LUT 和 scale
  const int edge_cols[] = {1, 2, 3, 4, 5, 7, 8, 31, 64, 125, 127, 128};
  for (int c : edge_cols)
    for (int k = 0; k < kNumLutKinds; ++k) {
      const int rows = rnd(1, 12);
      emit_case(f, rows, c, (uint32_t)(((c + 3) & ~3) + 4 * rnd(0, 2)), 0, 0, 0, rndlog(1e-3f, 100.f), k);
      ++n;
    }
  // 亂數：rows、cols、stride、mode、scale
  for (int i = 0; i < 60; ++i) {
    const int cols = rnd(1, 128), rows = rnd(1, i < 50 ? 24 : 300);
    const uint32_t stride = (uint32_t)(((cols + 3) & ~3) + 4 * rnd(0, 3));
    emit_case(f, rows, cols, stride, (uint32_t)(rnd(0, 3) == 0), 0, 0, rndlog(1e-3f, 100.f),
              rnd(0, kNumLutKinds - 1));
    ++n;
  }
  emit_case(f, 1024, 128, 128, 0, 0, 0, 0.1f, kLutRandom), ++n;   // 最大：128 KB 的 input
  // 參數不合法（status 2）
  emit_case(f, 4, 0, 4, 0, 0, 0, 1.f, kLutRandom), ++n;          // cols 0
  emit_case(f, 4, 129, 132, 0, 0, 0, 1.f, kLutRandom), ++n;      // cols 129
  emit_case(f, 0, 8, 8, 0, 0, 0, 1.f, kLutRandom), ++n;          // rows 0
  emit_case(f, 1025, 4, 4, 0, 0, 0, 1.f, kLutRandom), ++n;       // rows 1025
  emit_case(f, 4, 8, 10, 0, 0, 0, 1.f, kLutRandom), ++n;         // stride 沒對齊
  emit_case(f, 2, 8, 65536, 0, 0, 0, 1.f, kLutRandom), ++n;      // stride 65536
  emit_case(f, 4, 8, 8, 0, 1, 0, 1.f, kLutRandom), ++n;          // src 沒對齊
  emit_case(f, 4, 8, 8, 0, 0, 2, 1.f, kLutRandom), ++n;          // dst 沒對齊
  emit_case(f, 3, 9, 12, 1, 3, 0, 1.f, kLutRandom), ++n;         // repeat 也一樣要檢查
  fclose(f);
  printf("gen_sm_vectors: %d cases, C model vs TFLM %s\n", n, failures ? "FAILED" : "all equal");
  return failures ? 1 : 0;
}
