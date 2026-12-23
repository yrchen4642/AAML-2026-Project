#!/bin/bash
# Host tests of the NPU SW (interface v2), no board needed.
# Run from Platform/sw:  bash project_tests/run_host_test.sh [-v]
#   1. npu_model_test: the C model itself (project/npu_emu.cc), RUN, RUN_Q8 and
#      the Opt 5 LayerNorm commands
#   2. host_test: patched TFLM kernels -> npu_api.cc -> C model, byte-exact
#      against the original reference loops; npu_softmax_rows (v3 Opt E)
#      against fast_softmax_rows
#   3. fast_ops_test: project/fast_ops.cc (ADD, SUB, MUL, SQUARED_DIFFERENCE,
#      SOFTMAX, MEAN) against the unmodified TFLM reference kernels
#   4. q8_example_test: example FC/BMM flow with RUN_Q8 (Opt 3) against the
#      TFLM reference loops, a reference for npu_api.cc
#   5. all four again under ASan/UBSan
#   6. one build per injected C-model bug (MUT_*): each must FAIL
# NPU_EMU_P=4 bash ... prints the ideal cycles for P = 4 lanes (default 32).
set -e -o pipefail   # a failing test fails the script even when piped through grep
TFLM=../../tflite-micro
OUT=${OUT:-/tmp/npu_host_test}
FLAGS="-std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -DNPU_EMU_P=${NPU_EMU_P:-32} \
  -Iproject -Iapp -isystem tflm_patches -isystem $TFLM \
  -isystem $TFLM/third_party/gemmlowp -isystem $TFLM/third_party/flatbuffers/include \
  -isystem $TFLM/third_party/ruy"
MODEL_SRCS="project_tests/npu_model_test.cc project/npu_emu.cc"
HOST_SRCS="project_tests/host_test.cc project/npu_api.cc project/npu_emu.cc project/fast_ops.cc \
  $TFLM/tensorflow/lite/kernels/internal/quantization_util.cc"
Q8_SRCS="project_tests/q8_example_test.cc project/npu_emu.cc"
# Golden for fast_ops: the pristine tree only (no tflm_patches on the path).
FAST_FLAGS="-std=c++11 -O2 -Wall -Wextra -Iproject -isystem $TFLM \
  -isystem $TFLM/third_party/gemmlowp -isystem $TFLM/third_party/flatbuffers/include \
  -isystem $TFLM/third_party/ruy"
FAST_SRCS="project_tests/fast_ops_test.cc project/fast_ops.cc \
  $TFLM/tensorflow/lite/kernels/internal/quantization_util.cc"

g++ $FLAGS $MODEL_SRCS -o ${OUT}_model
g++ $FLAGS $HOST_SRCS -o $OUT
${OUT}_model | grep -v "^\[NPU EMU\]"
$OUT "$@" | grep -v "^\[NPU EMU\]"
g++ $FAST_FLAGS $FAST_SRCS -o ${OUT}_fast
${OUT}_fast "$@"
g++ $FLAGS $Q8_SRCS -o ${OUT}_q8
${OUT}_q8 | grep -v "^\[NPU EMU\]"

SAN="-g -fsanitize=address,undefined -fno-sanitize-recover=all"
san() {   # name, flags, sources
  g++ $2 $SAN $3 -o ${OUT}_$1_san && ${OUT}_$1_san > /dev/null
}
san model "$FLAGS" "$MODEL_SRCS" & p1=$!
san host "$FLAGS" "$HOST_SRCS" & p2=$!
san fast "$FAST_FLAGS" "$FAST_SRCS" & p3=$!
san q8 "$FLAGS" "$Q8_SRCS" & p4=$!
# one wait per line: set -e does not stop inside an && list
wait $p1
wait $p2
wait $p3
wait $p4
echo "ASan/UBSan: clean"

MUTS="MUT_NO_MASK MUT_LDC_IGNORED MUT_SWAP_OFS MUT_NO_OFS_CHECK MUT_LIMIT_M \
      MUT_Q8_SINGLE_ROUND MUT_Q8_NO_BIAS MUT_Q8_NO_CLAMP MUT_Q8_LDC_WORDS MUT_Q8_SHIFT_POS \
      MUT_CNT_ON_ERR MUT_CNT_IDX_WRAP MUT_LN_NO_PARAM_CHECK MUT_LN_SUB_SWAP MUT_LN_SUM_ROW_SHIFT \
      MUT_BIAS_VEC_AS_ROW MUT_BIAS_VEC_NO_N_CHECK MUT_PF_NO_LIMIT MUT_PF_NO_K_CHECK MUT_PF_STALE \
      MUT_LN_MQ_NO_MARGIN MUT_SP_NO_ORDER MUT_SP_NO_OVERFLOW MUT_SP_NO_K_CHECK MUT_SP_LN_KEEPS"
# 4 at a time; each prints its own line
run_mut() {
  g++ $FLAGS -D$1 $MODEL_SRCS -o ${OUT}_$1 || { echo "mutant $1: build FAILED"; return; }
  if ${OUT}_$1 > ${OUT}_$1.log 2>&1; then
    echo "mutant $1: NOT caught"
  else
    echo "mutant $1: caught ($(grep -c '  FAIL' ${OUT}_$1.log) failing checks)"
  fi
  rm -f ${OUT}_$1
}
export -f run_mut
export FLAGS MODEL_SRCS OUT
echo $MUTS | xargs -n 1 -P 4 bash -c 'run_mut "$0"' | tee ${OUT}_muts.log
total=$(echo $MUTS | wc -w)
caught=$(grep -c ": caught (" ${OUT}_muts.log || true)
echo "mutants caught: $caught / $total"
[ $caught -eq $total ]
