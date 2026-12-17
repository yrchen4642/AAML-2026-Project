#!/bin/bash
# v2 NPU 的 simulation，在 Platform/hw 執行：bash tb/run_v2_sim.sh
#   1. 用 software 的 C model（sw/project/npu_emu.cc）產生 NPU_tb 的測資
#   2. dot_array_tb（P = 32、64、128、4）、axi_read_engine_tb、axi_write_engine_tb、requant_unit_tb（Opt 3）
#   3. NPU_tb（v2 interface 和 Opt 3 的 RUN_Q8，含 C model 測資）
#   4. ln_tb（Opt 5 的 LayerNorm，C model 測資由 gen_ln_vectors 產生）
#      LN_GOLDEN=<陳彥儒的 ln_vectors 目錄> 時另外加上 host model 匯出的真實資料（不在 repo 裡，15 組約多 30 分鐘）：
#      C model 先和 TFLM 比，ln_tb 再拿 RTL 和 TFLM 的結果比
#   5. sm_tb（v3 Opt E 的 softmax，gen_sm_vectors 先拿 C model 和 TFLM 的 softmax 比，再產生測資）
# 產生的檔案放在 $OUT（預設 /tmp/npu_v2_sim），不會留在 repo 裡。
set -e
OUT=${OUT:-/tmp/npu_v2_sim}
SW=../sw/project
TFLM=../../tflite-micro
V2="srcs/NPU.v srcs/gemm_engine.v srcs/dot_array.v srcs/tile_buffer.v srcs/axi_read_engine.v srcs/axi_write_engine.v srcs/requant_unit.v \
    srcs/ln_engine.v srcs/ln_mbqm.v srcs/ln_mul.v srcs/ln_addsub.v srcs/ln_sqd.v srcs/ln_tail.v srcs/softmax_engine.v"
mkdir -p "$OUT"

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW tb/gen_v2_vectors.cc $SW/npu_emu.cc -o "$OUT/gen_v2_vectors"
"$OUT/gen_v2_vectors" "$OUT/npu_v2_vectors.txt" | grep -v "^\[NPU EMU\]"

check() {
  # 最後一行要是 PASS
  local name=$1 log=$2
  if tail -1 "$log" | grep -q "^PASS"; then
    echo "$name: $(tail -1 "$log")"
  else
    echo "$name: FAILED (see $log)"
    exit 1
  fi
}

for P in 32 64 128 4; do
  iverilog -g2005 -Pdot_array_tb.P=$P -o "$OUT/dot_array_tb_$P.vvp" tb/dot_array_tb.v srcs/dot_array.v
  vvp -n "$OUT/dot_array_tb_$P.vvp" > "$OUT/dot_array_tb_$P.log"
  check "dot_array_tb P=$P" "$OUT/dot_array_tb_$P.log"
done

iverilog -g2005 -o "$OUT/axi_read_engine_tb.vvp" tb/axi_read_engine_tb.v srcs/axi_read_engine.v
vvp -n "$OUT/axi_read_engine_tb.vvp" > "$OUT/axi_read_engine_tb.log"
check axi_read_engine_tb "$OUT/axi_read_engine_tb.log"

iverilog -g2005 -o "$OUT/axi_write_engine_tb.vvp" tb/axi_write_engine_tb.v srcs/axi_write_engine.v
vvp -n "$OUT/axi_write_engine_tb.vvp" > "$OUT/axi_write_engine_tb.log"
check axi_write_engine_tb "$OUT/axi_write_engine_tb.log"

iverilog -g2005 -o "$OUT/requant_unit_tb.vvp" tb/requant_unit_tb.v srcs/requant_unit.v
vvp -n "$OUT/requant_unit_tb.vvp" > "$OUT/requant_unit_tb.log"
check requant_unit_tb "$OUT/requant_unit_tb.log"

iverilog -g2005 -o "$OUT/NPU_tb.vvp" tb/NPU_tb.v $V2
vvp -n "$OUT/NPU_tb.vvp" +vectors="$OUT/npu_v2_vectors.txt" > "$OUT/NPU_tb.log"
check NPU_tb "$OUT/NPU_tb.log"

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW tb/gen_ln_vectors.cc $SW/npu_emu.cc -o "$OUT/gen_ln_vectors"
GOLD=""
if [ -n "${LN_GOLDEN:-}" ]; then
  GOLD=$(ls -d "$LN_GOLDEN"/*/ln_op*)
fi
"$OUT/gen_ln_vectors" "$OUT/ln_vectors.txt" $GOLD > "$OUT/gen_ln_vectors.log" ||
  { grep -v "^\[NPU EMU\]" "$OUT/gen_ln_vectors.log"; echo "gen_ln_vectors: FAILED"; exit 1; }
grep -v "^\[NPU EMU\]" "$OUT/gen_ln_vectors.log"
iverilog -g2005 -o "$OUT/ln_tb.vvp" tb/ln_tb.v $V2
vvp -n "$OUT/ln_tb.vvp" +vectors="$OUT/ln_vectors.txt" > "$OUT/ln_tb.log"
grep "^NOTE" "$OUT/ln_tb.log" || true
check ln_tb "$OUT/ln_tb.log"

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW -isystem $TFLM -isystem $TFLM/third_party/gemmlowp \
    -isystem $TFLM/third_party/flatbuffers/include -isystem $TFLM/third_party/ruy \
    tb/gen_sm_vectors.cc $SW/npu_emu.cc $TFLM/tensorflow/lite/kernels/internal/quantization_util.cc -o "$OUT/gen_sm_vectors"
"$OUT/gen_sm_vectors" "$OUT/sm_vectors.txt" | grep -v "^\[NPU EMU\]"
iverilog -g2005 -o "$OUT/sm_tb.vvp" tb/sm_tb.v $V2
vvp -n "$OUT/sm_tb.vvp" +vectors="$OUT/sm_vectors.txt" > "$OUT/sm_tb.log"
grep "^NOTE" "$OUT/sm_tb.log" || true
check sm_tb "$OUT/sm_tb.log"

verilator --lint-only -Wall --top-module NPU $V2
echo "verilator lint: clean"
