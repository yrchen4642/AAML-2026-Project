#!/bin/bash
# v3 Opt H（cbo range）的 CPU 檢查，在 Platform/hw 執行：
#   bash tb/run_cbo_eq.sh [seed 數] [每個 seed 的 cycles] [cbo_range_tb 每個 seed 的操作數]
# 從 git 取出改之前（e8efc18）的 Backend_top、Decode、Control、MEM、dcache_pro，module 名稱加上 _old，
#   tb/cbo_eq_tb.v    ：和現在的版本吃同樣的隨機指令（沒有 cbo range），每個 cycle 比對
#   tb/cbo_range_tb.v ：舊的每個 line 一條 cbo、新的一條 cbo range，最後比對 memory 和 register
# 產生的檔案放在 $OUT（預設 /tmp/cbo_eq）。
set -e
cd "$(dirname "$0")/.."
BASE=e8efc18
NSEED=${1:-8}
NCYC=${2:-300000}
NOPS=${3:-300}
OUT=${OUT:-/tmp/cbo_eq}
SRC=srcs/sources_1
mkdir -p "$OUT/old"

for f in Backend_top Decode Control MEM dcache_pro; do
  git show "$BASE:Platform/hw/$SRC/imports/$f.v" |
    sed -E "s/\bmodule $f\b/module ${f}_old/; s/^(\s*)Decode m_ID/\1Decode_old m_ID/; s/^(\s*)Control m_Control/\1Control_old m_Control/; s/^(\s*)MEM m_MEM/\1MEM_old m_MEM/; s/^(\s*)dcache_pro m_dcache/\1dcache_pro_old m_dcache/" \
    > "$OUT/old/${f}_old.v"
done

# ALU_top.v:18 的 port 寬度 warning 是 CPU 原本就有的
iverilog -g2012 -o "$OUT/eq.vvp" -I $SRC -I $SRC/imports -y $SRC/imports -y $SRC -Y .v \
  tb/cbo_eq_tb.v "$OUT"/old/*.v 2>&1 | grep -v "ALU_top.v:18" || true

iverilog -g2012 -o "$OUT/range.vvp" -I $SRC -I $SRC/imports -y $SRC/imports -y $SRC -Y .v \
  tb/cbo_range_tb.v "$OUT"/old/*.v 2>&1 | grep -v "ALU_top.v:18" || true

for s in $(seq 1 "$NSEED"); do
  vvp -n "$OUT/eq.vvp" +seed=$s +ncyc=$NCYC > "$OUT/seed_$s.log" &
  vvp -n "$OUT/range.vvp" +seed=$s +nops=$NOPS > "$OUT/range_$s.log" &
done
wait

fail=0
for s in $(seq 1 "$NSEED"); do
  echo "seed $s: $(grep '^cycles' "$OUT/seed_$s.log")"
  if ! tail -1 "$OUT/seed_$s.log" | grep -q "^PASS"; then
    echo "seed $s: FAILED (see $OUT/seed_$s.log)"
    fail=1
  fi
  echo "range seed $s: $(grep '^program' "$OUT/range_$s.log" | cut -c10-)"
  echo "               $(grep '^cycles' "$OUT/range_$s.log")"
  if ! tail -1 "$OUT/range_$s.log" | grep -q "^PASS"; then
    echo "range seed $s: FAILED (see $OUT/range_$s.log)"
    fail=1
  fi
done
[ $fail -eq 0 ] && echo "cbo_eq: PASS ($NSEED seeds x $NCYC cycles, cbo_range_tb $NSEED seeds x $NOPS ops)"
exit $fail
