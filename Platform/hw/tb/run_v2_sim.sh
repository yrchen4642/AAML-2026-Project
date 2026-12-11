#!/bin/bash
# v2 NPU 的 simulation，在 Platform/hw 執行：bash tb/run_v2_sim.sh
#   1. 用 software 的 C model（sw/npu_v2_draft/npu_emu_v2.cc）產生 NPU_tb 的測資
#   2. dot_array_tb（P = 32、64、4）、axi_read_engine_tb、axi_write_engine_tb、requant_unit_tb（Opt 3）
#   3. NPU_tb（v2 interface 和 Opt 3 的 RUN_Q8，含 C model 測資）
# 產生的檔案放在 $OUT（預設 /tmp/npu_v2_sim），不會留在 repo 裡。
set -e
OUT=${OUT:-/tmp/npu_v2_sim}
SW=../sw/npu_v2_draft
V2="srcs/NPU.v srcs/gemm_engine.v srcs/dot_array.v srcs/tile_buffer.v srcs/axi_read_engine.v srcs/axi_write_engine.v srcs/requant_unit.v"
mkdir -p "$OUT"

g++ -std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -I$SW tb/gen_v2_vectors.cc $SW/npu_emu_v2.cc -o "$OUT/gen_v2_vectors"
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

for P in 32 64 4; do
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

verilator --lint-only -Wall --top-module NPU $V2
echo "verilator lint: clean"
