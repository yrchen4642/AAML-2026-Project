#!/bin/bash
# Host test of the interface v2 C model (DRAFT).
# Run from Platform/sw:  bash npu_v2_draft/run_host_test_v2.sh
#   1. normal build, plus ASan/UBSan build: must pass
#   2. one build per injected bug (MUT_*): each must FAIL
# NPU_EMU_P=4 bash ... prints the ideal cycles for P = 4 lanes (default 32).
set -e
TFLM=../../tflite-micro
OUT=${OUT:-/tmp/npu_v2_host_test}
FLAGS="-std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -DNPU_EMU_P=${NPU_EMU_P:-32} -Inpu_v2_draft -I$TFLM \
  -I$TFLM/third_party/gemmlowp -I$TFLM/third_party/flatbuffers/include -I$TFLM/third_party/ruy"
SRCS="npu_v2_draft/host_test_v2.cc npu_v2_draft/npu_emu_v2.cc"

g++ $FLAGS $SRCS -o $OUT
$OUT | grep -v "^\[NPU EMU\]"

g++ $FLAGS -g -fsanitize=address,undefined -fno-sanitize-recover=all $SRCS -o ${OUT}_san
${OUT}_san > /dev/null && echo "ASan/UBSan: clean"

caught=0; total=0
for mut in MUT_NO_MASK MUT_LDC_IGNORED MUT_SWAP_OFS MUT_NO_OFS_CHECK MUT_LIMIT_M \
           MUT_Q8_SINGLE_ROUND MUT_Q8_NO_BIAS MUT_Q8_NO_CLAMP MUT_Q8_LDC_WORDS MUT_Q8_SHIFT_POS \
           MUT_CNT_ON_ERR MUT_CNT_IDX_WRAP; do
  total=$((total + 1))
  g++ $FLAGS -D$mut $SRCS -o ${OUT}_mut
  if ${OUT}_mut > ${OUT}_mut.log 2>&1; then
    echo "mutant $mut: NOT caught"
  else
    caught=$((caught + 1))
    echo "mutant $mut: caught ($(grep -c '  FAIL' ${OUT}_mut.log) failing checks)"
  fi
done
echo "mutants caught: $caught / $total"
[ $caught -eq $total ]
