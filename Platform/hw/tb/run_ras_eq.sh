#!/bin/bash
# CPU 的 RAS timing 修改的等價檢查，在 Platform/hw 執行：bash tb/run_ras_eq.sh [seed 數] [每個 seed 的 cycles]
# 從 git 取出改之前（5a0f03b）的 RAS.v、PipelineCtrl.v、Backend_top.v，module 名稱加上 _old，
# 和現在的版本一起跑 tb/ras_eq_tb.v。產生的檔案放在 $OUT（預設 /tmp/ras_eq）。
set -e
cd "$(dirname "$0")/.."
BASE=5a0f03b
NSEED=${1:-8}
NCYC=${2:-300000}
OUT=${OUT:-/tmp/ras_eq}
SRC=srcs/sources_1
mkdir -p "$OUT/old"

for f in RAS PipelineCtrl Backend_top; do
  git show "$BASE:Platform/hw/$SRC/imports/$f.v" |
    sed -E "s/\bmodule $f\b/module ${f}_old/; s/^(\s*)RAS m_RAS/\1RAS_old m_RAS/; s/^PipelineCtrl m_PipelineCtrl/PipelineCtrl_old m_PipelineCtrl/" \
    > "$OUT/old/${f}_old.v"
done

# ALU_top.v:18 的 port 寬度 warning 是 CPU 原本就有的
iverilog -g2012 -o "$OUT/eq.vvp" -I $SRC -I $SRC/imports -y $SRC/imports -y $SRC -Y .v \
  tb/ras_eq_tb.v "$OUT"/old/*.v 2>&1 | grep -v "ALU_top.v:18" || true

for s in $(seq 1 "$NSEED"); do
  vvp -n "$OUT/eq.vvp" +seed=$s +ncyc=$NCYC > "$OUT/seed_$s.log" &
done
wait

fail=0
for s in $(seq 1 "$NSEED"); do
  echo "seed $s: $(grep '^cycles' "$OUT/seed_$s.log")"
  if ! tail -1 "$OUT/seed_$s.log" | grep -q "^PASS"; then
    echo "seed $s: FAILED (see $OUT/seed_$s.log)"
    fail=1
  fi
done
[ $fail -eq 0 ] && echo "ras_eq: PASS ($NSEED seeds x $NCYC cycles)"
exit $fail
