# Model tools

The custom model `sw/models/bert_medium_int8.tflite` is made from the original
model by `trim_last_layer`. The original model is in git history, before
commit 71f7494. See `sw/project/NPU_README.md` section 14 for why the result
is bit-identical.

Build from `Platform/`, after the TFLM tree has been prepared (any sw build
does that):

```bash
S=build/sw/src
FB="-I$S -I$S/third_party/flatbuffers/include $S/tensorflow/lite/schema/schema_utils.cc"
g++ -O1 -std=c++17 sw/project_tests/model_tools/trim_last_layer.cc $FB -o build/trim_last_layer
g++ -O1 -std=c++17 sw/project_tests/model_tools/model_dump.cc $FB -o build/model_dump
```

Use:

```bash
build/trim_last_layer ORIGINAL.tflite sw/models/bert_medium_int8.tflite
build/model_dump sw/models/bert_medium_int8.tflite 305 358   # ops 305..358
```

To verify, build the host model (`project_tests/host_model`) once with the
original model and once with the new one. Then run `compare_random.sh` on the
two binaries. The logits must be identical, with and without
`-DAAML_NO_FUSION -DAAML_NO_FAST_OPS`.
