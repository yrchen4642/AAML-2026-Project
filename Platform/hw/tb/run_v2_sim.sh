#!/bin/bash
# v2 NPU 的 simulation，在 Platform/hw 執行：bash tb/run_v2_sim.sh
#   1. 用 software 的 C model（sw/project/npu_emu.cc）產生 NPU_tb 的測資
#   2. dot_array_tb（P = 32、64、128、4）、axi_read_engine_tb、axi_write_engine_tb、requant_unit_tb（Opt 3）
#   3. NPU_tb（v2 interface 和 Opt 3 的 RUN_Q8，含 C model 測資）
#   4. ln_tb（Opt 5 的 LayerNorm，C model 測資由 gen_ln_vectors 產生）
#      LN_GOLDEN=<陳彥儒的 ln_vectors 目錄> 時另外加上 host model 匯出的真實資料（不在 repo 裡，15 組約多 30 分鐘）：
#      C model 先和 TFLM 比，ln_tb 再拿 RTL 和 TFLM 的結果比
#   5. sm_tb（v3 Opt E 的 softmax，gen_sm_vectors 先拿 C model 和 TFLM 的 softmax 比，再產生測資）
#   6. sp_tb（v3 Opt K 的 SP_CAP、RUN_SP，gen_sp_vectors 先拿 C model 和不跳過 0 的 RUN_Q8 比，再產生測資）
#      用 Verilator 跑，一般大小和 BERT 大小（K = 2048、N = 125）各一組
#   有 Vivado 的 unisims（VIVADO_UNISIMS）時，另外比 dsp_lane 的 DSP48E1 和 simulation 用的行為描述
# 所有 testbench 同時跑，最後一起檢查。
# 產生的檔案放在 $OUT（預設 /tmp/npu_v2_sim），不會留在 repo 裡。
set -e
OUT=${OUT:-/tmp/npu_v2_sim}
SW=../sw/project
TFLM=../../tflite-micro
V2="srcs/NPU.v srcs/gemm_engine.v srcs/dot_array.v srcs/tile_buffer.v srcs/axi_read_engine.v srcs/axi_write_engine.v srcs/requant_unit.v \
    srcs/ln_engine.v srcs/ln_mbqm.v srcs/ln_mul.v srcs/ln_addsub.v srcs/ln_sqd.v srcs/ln_tail.v srcs/softmax_engine.v srcs/dsp_lane.v srcs/sparse_unit.v"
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

SMALL=""
for P in 32 64 128 4; do
  iverilog -g2005 -Pdot_array_tb.P=$P -o "$OUT/dot_array_tb_$P.vvp" tb/dot_array_tb.v srcs/dot_array.v srcs/dsp_lane.v
  SMALL="$SMALL dot_array_tb_$P"
done
iverilog -g2005 -o "$OUT/axi_read_engine_tb.vvp" tb/axi_read_engine_tb.v srcs/axi_read_engine.v
iverilog -g2005 -o "$OUT/axi_write_engine_tb.vvp" tb/axi_write_engine_tb.v srcs/axi_write_engine.v
iverilog -g2005 -o "$OUT/requant_unit_tb.vvp" tb/requant_unit_tb.v srcs/requant_unit.v
SMALL="$SMALL axi_read_engine_tb axi_write_engine_tb requant_unit_tb"
for T in $SMALL; do
  vvp -n "$OUT/$T.vvp" > "$OUT/$T.log" &
done

# NPU_tb 用 iverilog 要 40 分鐘以上，改用 Verilator（-O0：預設的最佳化在這個 testbench 上轉換太久）。
# register 和 memory 的初始值用亂數（rand+reset+2），有沒有初始化的問題才看得到。
NPU_VL="--cc --exe --main --timing -O0 --default-language 1364-2005 -Wno-fatal -Wno-lint -Wno-style --x-assign unique --x-initial unique"
( verilator $NPU_VL --top-module NPU_tb --Mdir "$OUT/NPU_tb" tb/NPU_tb.v $V2 > "$OUT/NPU_tb_build.log" 2>&1 &&
  make -C "$OUT/NPU_tb" -f VNPU_tb.mk -j 8 OPT_FAST=-O1 OPT_SLOW=-O0 >> "$OUT/NPU_tb_build.log" 2>&1 &&
  "$OUT/NPU_tb/VNPU_tb" +vectors="$OUT/npu_v2_vectors.txt" +verilator+rand+reset+2 +verilator+seed+1 | grep -v "^- " > "$OUT/NPU_tb.log" ) &

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW tb/gen_ln_vectors.cc $SW/npu_emu.cc -o "$OUT/gen_ln_vectors"
GOLD=""
if [ -n "${LN_GOLDEN:-}" ]; then
  GOLD=$(ls -d "$LN_GOLDEN"/*/ln_op*)
fi
"$OUT/gen_ln_vectors" "$OUT/ln_vectors.txt" $GOLD > "$OUT/gen_ln_vectors.log" ||
  { grep -v "^\[NPU EMU\]" "$OUT/gen_ln_vectors.log"; echo "gen_ln_vectors: FAILED"; exit 1; }
grep -v "^\[NPU EMU\]" "$OUT/gen_ln_vectors.log"
iverilog -g2005 -o "$OUT/ln_tb.vvp" tb/ln_tb.v $V2
vvp -n "$OUT/ln_tb.vvp" +vectors="$OUT/ln_vectors.txt" > "$OUT/ln_tb.log" &

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW -isystem $TFLM -isystem $TFLM/third_party/gemmlowp \
    -isystem $TFLM/third_party/flatbuffers/include -isystem $TFLM/third_party/ruy \
    tb/gen_sm_vectors.cc $SW/npu_emu.cc $TFLM/tensorflow/lite/kernels/internal/quantization_util.cc -o "$OUT/gen_sm_vectors"
"$OUT/gen_sm_vectors" "$OUT/sm_vectors.txt" | grep -v "^\[NPU EMU\]"
iverilog -g2005 -o "$OUT/sm_tb.vvp" tb/sm_tb.v $V2
vvp -n "$OUT/sm_tb.vvp" +vectors="$OUT/sm_vectors.txt" > "$OUT/sm_tb.log" &

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW tb/gen_sp_vectors.cc $SW/npu_emu.cc -o "$OUT/gen_sp_vectors"
"$OUT/gen_sp_vectors" "$OUT/sp_vectors.txt" | grep -v "^\[NPU EMU\]"
"$OUT/gen_sp_vectors" "$OUT/sp_big_vectors.txt" big | grep -v "^\[NPU EMU\]"
verilator --binary -j 4 -O3 --timing -Wno-fatal -Wno-lint -Wno-style --x-assign unique --x-initial unique --top-module sp_tb --Mdir "$OUT/sp_tb" tb/sp_tb.v $V2 \
    > "$OUT/sp_tb_build.log" 2>&1 || { echo "sp_tb: build FAILED (see $OUT/sp_tb_build.log)"; exit 1; }
"$OUT/sp_tb/Vsp_tb" +verilator+rand+reset+2 +verilator+seed+1 +vectors="$OUT/sp_vectors.txt" | grep -v "^- " > "$OUT/sp_tb.log" &
"$OUT/sp_tb/Vsp_tb" +verilator+rand+reset+2 +verilator+seed+1 +vectors="$OUT/sp_big_vectors.txt" +verbose | grep -v "^- " > "$OUT/sp_big_tb.log" &

VIVADO_UNISIMS=${VIVADO_UNISIMS:-$HOME/Xilinx/Vivado/2024.1/data/verilog/src}
if [ -f "$VIVADO_UNISIMS/unisims/DSP48E1.v" ]; then
  # 同一個檔案編兩次：dsp_lane 用 DSP48E1，dsp_lane_ref 用行為描述
  { echo '`undef SYNTHESIS'; sed 's/module dsp_lane/module dsp_lane_ref/' srcs/dsp_lane.v; echo '`define SYNTHESIS'; cat srcs/dsp_lane.v; } \
      > "$OUT/dsp_lane_both.v"
  iverilog -g2012 -s dsp_lane_tb -s glbl -o "$OUT/dsp_lane_tb.vvp" "$OUT/dsp_lane_both.v" tb/dsp_lane_tb.v \
      "$VIVADO_UNISIMS/unisims/DSP48E1.v" "$VIVADO_UNISIMS/glbl.v"
  vvp -n "$OUT/dsp_lane_tb.vvp" > "$OUT/dsp_lane_tb.log" &
  SMALL="$SMALL dsp_lane_tb"
fi

wait
grep -h "^NOTE" "$OUT/ln_tb.log" "$OUT/sm_tb.log" || true
for T in $SMALL; do
  check "$T" "$OUT/$T.log"
done
check NPU_tb "$OUT/NPU_tb.log"
check ln_tb "$OUT/ln_tb.log"
check sm_tb "$OUT/sm_tb.log"
check sp_tb "$OUT/sp_tb.log"
check "sp_tb (BERT size)" "$OUT/sp_big_tb.log"

verilator --lint-only -Wall --top-module NPU $V2
echo "verilator lint: clean"
