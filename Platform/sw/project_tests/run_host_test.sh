#!/bin/bash
# Host tests of the NPU SW (interface v2), no board needed.
# Run from Platform/sw:  bash project_tests/run_host_test.sh [-v]
#   1. npu_model_test: the C model itself (project/npu_emu.cc)
#   2. host_test: patched TFLM kernels -> npu_api.cc -> C model, byte-exact
#      against the original reference loops
#   3. fast_ops_test: project/fast_ops.cc (ADD, SUB, MUL, SQUARED_DIFFERENCE,
#      SOFTMAX, MEAN) against the unmodified TFLM reference kernels
#   4. all three again under ASan/UBSan
#   5. one build per injected C-model bug (MUT_*): each must FAIL
# NPU_EMU_P=4 bash ... prints the ideal cycles for P = 4 lanes (default 32).
set -e
TFLM=../../tflite-micro
OUT=${OUT:-/tmp/npu_host_test}
FLAGS="-std=c++11 -O2 -Wall -Wextra -DNPU_SW_EMU -DNPU_EMU_P=${NPU_EMU_P:-32} \
  -Iproject -Iapp -isystem tflm_patches -isystem $TFLM \
  -isystem $TFLM/third_party/gemmlowp -isystem $TFLM/third_party/flatbuffers/include \
  -isystem $TFLM/third_party/ruy"
MODEL_SRCS="project_tests/npu_model_test.cc project/npu_emu.cc"
HOST_SRCS="project_tests/host_test.cc project/npu_api.cc project/npu_emu.cc"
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

g++ $FLAGS -g -fsanitize=address,undefined -fno-sanitize-recover=all $MODEL_SRCS -o ${OUT}_model_san
g++ $FLAGS -g -fsanitize=address,undefined -fno-sanitize-recover=all $HOST_SRCS -o ${OUT}_san
g++ $FAST_FLAGS -g -fsanitize=address,undefined -fno-sanitize-recover=all $FAST_SRCS -o ${OUT}_fast_san
${OUT}_model_san > /dev/null && ${OUT}_san > /dev/null && ${OUT}_fast_san > /dev/null && \
  echo "ASan/UBSan: clean"

caught=0; total=0
for mut in MUT_NO_MASK MUT_LDC_IGNORED MUT_SWAP_OFS MUT_NO_OFS_CHECK MUT_LIMIT_M \
           MUT_CNT_ON_ERR MUT_CNT_IDX_WRAP; do
  total=$((total + 1))
  g++ $FLAGS -D$mut $MODEL_SRCS -o ${OUT}_mut
  if ${OUT}_mut > ${OUT}_mut.log 2>&1; then
    echo "mutant $mut: NOT caught"
  else
    caught=$((caught + 1))
    echo "mutant $mut: caught ($(grep -c '  FAIL' ${OUT}_mut.log) failing checks)"
  fi
done
echo "mutants caught: $caught / $total"
[ $caught -eq $total ]
