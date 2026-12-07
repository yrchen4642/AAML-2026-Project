// Host test of the PATCHED TFLM kernels (tflm_patches) running on the NPU C model,
// against verbatim copies of the original TFLM reference loops.
// Build: see run_host_test.sh (g++ -std=c++11 -DNPU_SW_EMU, real TFLM headers).
#include <cstdio>
#include <random>
#include <vector>
#include <algorithm>

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"            // patched
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"  // patched
#include "npu_api.h"

using namespace tflite;

static std::mt19937 rng(2026);
static int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
static std::vector<int8_t> rand_i8(size_t n) {
  std::vector<int8_t> v(n); for (auto& x : v) x = (int8_t)rnd(-128, 127); return v;
}

// ---- verbatim original loops (upstream reference_integer_ops::FullyConnected) ----
static void orig_fc(const FullyConnectedParams& params, const RuntimeShape& filter_shape,
                    const RuntimeShape& output_shape, const int8_t* input_data,
                    const int8_t* filter_data, const int32_t* bias_data, int8_t* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b)
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      int32_t acc = 0;
      for (int d = 0; d < accum_depth; ++d)
        acc += (filter_data[out_c * accum_depth + d] + filter_offset) *
               (input_data[b * accum_depth + d] + input_offset);
      if (bias_data) acc += bias_data[out_c];
      acc = MultiplyByQuantizedMultiplier(acc, params.output_multiplier, params.output_shift);
      acc += params.output_offset;
      acc = std::max(acc, params.quantized_activation_min);
      acc = std::min(acc, params.quantized_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
    }
}

// ---- verbatim original loops (upstream reference_ops::BatchMatMul<T,AccumT>) ----
static void orig_bmm(const FullyConnectedParams& params, const RuntimeShape& lhs_shape,
                     const int8_t* lhs_data, const RuntimeShape& rhs_shape,
                     const int8_t* rhs_data, int8_t* output_data) {
  const RuntimeShape el = RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape er = RuntimeShape::ExtendedShape(5, rhs_shape);
  const int bd0 = reference_ops::batch_matmul::broadcast_dim(el.Dims(0), er.Dims(0));
  const int bd1 = reference_ops::batch_matmul::broadcast_dim(el.Dims(1), er.Dims(1));
  const int bd2 = reference_ops::batch_matmul::broadcast_dim(el.Dims(2), er.Dims(2));
  const int le0 = reference_ops::batch_matmul::extent(el, 0), le1 = reference_ops::batch_matmul::extent(el, 1),
            le2 = reference_ops::batch_matmul::extent(el, 2);
  const int re0 = reference_ops::batch_matmul::extent(er, 0), re1 = reference_ops::batch_matmul::extent(er, 1),
            re2 = reference_ops::batch_matmul::extent(er, 2);
  const int lhs_rows = el.Dims(3), rhs_cols = er.Dims(4), accum_depth = el.Dims(4);
  for (int b0 = 0; b0 < bd0; ++b0) for (int b1 = 0; b1 < bd1; ++b1) for (int b2 = 0; b2 < bd2; ++b2) {
    const int8_t* l = lhs_data + b0 * le0 + b1 * le1 + b2 * le2;
    const int8_t* r = rhs_data + b0 * re0 + b1 * re1 + b2 * re2;
    int8_t* o = output_data + ((b0 * bd1 * bd2) + b1 * bd2 + b2) * lhs_rows * rhs_cols;
    for (int j = 0; j < rhs_cols; ++j) for (int i = 0; i < lhs_rows; ++i) {
      int32_t total = 0;
      for (int k = 0; k < accum_depth; ++k)
        total += (l[accum_depth * i + k] + params.weights_offset) *
                 (r[accum_depth * j + k] + params.input_offset);
      int32_t v = MultiplyByQuantizedMultiplier(total, params.output_multiplier, params.output_shift);
      v += params.output_offset;
      v = std::max(v, params.quantized_activation_min);
      v = std::min(v, params.quantized_activation_max);
      o[lhs_rows * j + i] = (int8_t)v;
    }
  }
}

static FullyConnectedParams rand_params(bool w_zero) {
  FullyConnectedParams p;
  p.input_offset = rnd(-127, 128);
  p.weights_offset = w_zero ? 0 : rnd(-127, 128);
  p.output_offset = rnd(-128, 127);
  p.output_multiplier = rnd(1 << 30, 0x7fffffff);
  p.output_shift = rnd(-14, 1);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  return p;
}

static int tests = 0, fails = 0;

static void test_fc(int B, int K, int M, bool w_zero, bool with_bias = true,
                    bool expect_npu = true) {
  FullyConnectedParams p = rand_params(w_zero);
  auto in = rand_i8((size_t)B * K), w = rand_i8((size_t)M * K);
  std::vector<int32_t> bias(M); for (auto& x : bias) x = rnd(-60000, 60000);
  const int di[2] = {B, K}, df[2] = {M, K}, db[1] = {M}, dout[2] = {B, M};
  RuntimeShape is(2, di), fs(2, df), bs(1, db), os(2, dout);
  std::vector<int8_t> o1((size_t)B * M), o2((size_t)B * M);
  orig_fc(p, fs, os, in.data(), w.data(), with_bias ? bias.data() : nullptr, o1.data());
  const uint32_t fb0 = npu_stats.fc_fallbacks;
  reference_integer_ops::FullyConnected(p, is, in.data(), fs, w.data(), bs,
                                        with_bias ? bias.data() : nullptr, os, o2.data());
  const bool used = npu_stats.fc_fallbacks == fb0;
  const bool ok = (used || !expect_npu) && o1 == o2;
  ++tests; fails += !ok;
  printf("FC  in[%d,%d] W[%d,%d] fo0=%d bias=%d : %s\n", B, K, M, K, w_zero, with_bias,
         !ok ? (used ? "MISMATCH" : "FALLBACK") : used ? "PASS" : "PASS (fallback, expected)");
}

static void test_bmm(std::vector<int> ls, std::vector<int> rs, bool expect_npu = true) {
  FullyConnectedParams p = rand_params(false);
  RuntimeShape lshape(ls.size(), ls.data()), rshape(rs.size(), rs.data());
  auto l = rand_i8(lshape.FlatSize()), r = rand_i8(rshape.FlatSize());
  const RuntimeShape el = RuntimeShape::ExtendedShape(5, lshape), er = RuntimeShape::ExtendedShape(5, rshape);
  size_t out_n = (size_t)std::max(el.Dims(0), er.Dims(0)) * std::max(el.Dims(1), er.Dims(1)) *
                 std::max(el.Dims(2), er.Dims(2)) * el.Dims(3) * er.Dims(4);
  std::vector<int8_t> o1(out_n), o2(out_n);
  orig_bmm(p, lshape, l.data(), rshape, r.data(), o1.data());
  const uint32_t fb0 = npu_stats.bmm_fallbacks, c0 = npu_stats.bmm_calls;
  const int don[1] = {(int)out_n};
  RuntimeShape oshape(1, don);
  reference_ops::BatchMatMul<int8_t, int32_t>(p, lshape, l.data(), rshape, r.data(), oshape, o2.data());
  const bool used = npu_stats.bmm_fallbacks == fb0 && npu_stats.bmm_calls > c0;
  const bool ok = (used || !expect_npu) && o1 == o2;
  ++tests; fails += !ok;
  printf("BMM lhs[");
  for (size_t i = 0; i < ls.size(); ++i) printf(i ? ",%d" : "%d", ls[i]);
  printf("] rhs[");
  for (size_t i = 0; i < rs.size(); ++i) printf(i ? ",%d" : "%d", rs[i]);
  printf("] : %s\n", !used ? "FALLBACK" : ok ? "PASS" : "MISMATCH");
}

int main() {
  npu_reset_stats();
  // BERT-Medium (seq 125, hidden 512, 8 heads x 64, FFN 2048)
  test_fc(125, 512, 512, true);
  test_fc(125, 512, 2048, true);
  test_fc(125, 2048, 512, true);
  test_fc(1, 512, 512, true);
  test_fc(1, 512, 2, true);
  // BatchMatMul as the reference sees it (after micro batch_matmul.cc swaps and
  // transposes): lhs shape [...,rows,K], rhs shape [...,K,cols] but rhs memory
  // is [cols][K]  (reference reads rhs[accum_depth*j + k]).
  test_bmm({1, 8, 125, 64}, {1, 8, 64, 125});    // scores: K = head dim 64
  test_bmm({1, 8, 64, 125}, {1, 8, 125, 125});   // context: K = seq 125
  test_bmm({8, 125, 125}, {8, 125, 64});
  test_bmm({1, 125, 64}, {8, 64, 125});          // broadcast lhs
  test_bmm({2, 1, 30, 70}, {1, 3, 70, 9});       // broadcast both
  // edges around tile limits / partial groups / tiny K
  int Ks[] = {1, 2, 3, 4, 5, 253, 254, 255, 256, 509, 777};
  int Ms[] = {1, 2, 3, 5, 251, 252, 253, 257, 1023};
  for (int K : Ks) for (int M : Ms) test_fc(rnd(1, 3), K, M, rnd(0, 1), rnd(0, 1));
  for (int K : Ks) for (int M : Ms) test_bmm({M, K}, {K, rnd(1, 4)});
  // oversize -> reference fallback, still correct
  test_fc(1, 5000, 3, true, true, /*expect_npu=*/false);

  npu_print_stats();
  printf("\n%d / %d passed\n", tests - fails, tests);
  return fails ? 1 : 0;
}
