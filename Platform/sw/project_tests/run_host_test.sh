#!/bin/bash
# Host bit-exact test of the patched kernels on the NPU C model.
# Run from Platform/sw:  bash project_tests/run_host_test.sh
set -e
TFLM=../../tflite-micro
g++ -std=c++11 -O2 -Wall -DNPU_SW_EMU \
  -Itflm_patches -I$TFLM -Iproject -Iapp \
  -I$TFLM/third_party/gemmlowp -I$TFLM/third_party/flatbuffers/include -I$TFLM/third_party/ruy \
  project_tests/host_test.cc project/npu_api.cc -o /tmp/npu_host_test
/tmp/npu_host_test
