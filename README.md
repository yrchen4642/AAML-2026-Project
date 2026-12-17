# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### Custom model
We use a **modified model** (allowed by the spec's custom model rule):
`Platform/sw/models/bert_medium_int8.tflite`. It keeps the original file name
and replaces the original, so the default `MODEL_FILE=bert_medium_int8.tflite`
builds it. The build generates the C files from the `.tflite`:
`model_data.c` and `Platform/build/sw/generated/model_data.h`.

- What changed: the classifier only reads token 0 of the last encoder layer
  (pooler `STRIDED_SLICE`). In that layer only K and V need all 125 tokens, so a
  `STRIDED_SLICE` (token 0) was inserted. Q, attention, the output projection,
  both residual ADDs, both LayerNorms and the FFN now run on 1 row instead of 125.
- Weights and quantization parameters are unchanged, and every remaining op
  works row by row. The logits are therefore **bit-identical** to the original
  model's for any input. Checked on the host with the plain TFLM kernels
  (200 random inputs) and with our kernels (5 public samples + 400 random inputs).
- The tool that made it, and the details: `Platform/sw/project_tests/model_tools/`
  and `Platform/sw/project/NPU_README.md` section 15.
- The generated `model_data.h` only declares `g_model` and `g_model_len`; the
  model bytes go to `model_data.c` (about 206 MB of C source, over GitHub's
  100 MB file limit). Neither is committed: `make prog` / `make run` regenerate
  both from the committed `.tflite` with the provided Makefile rule.

### Attention layers with constant scores (skipped work, exact for any input)
In 6 of the 8 attention layers (layers 0, 2, 3, 5, 6, 7) the score scale `MUL`
gives the same int8 value for all 256 inputs, given the model's quantization
parameters and its constant. Every score row then equals the attention-mask
row, so the result does not depend on Q or K.

- What we skip there: the Q and K `FULLY_CONNECTED` (with their `RESHAPE` /
  `TRANSPOSE`) and the Q*K^T `BATCH_MATMUL`. The scale/mask/softmax chain
  computes row 0 and copies it to the other rows. P*V and the output projection
  still run on the NPU. Per inference, 38 FC and 80 BMM calls run, all on the NPU.
- The check looks only at the quantization parameters and the model constant,
  never at the input, so it holds for any input (hidden cases included). Layers
  1 and 4 do not pass the check and run in full.
- Checked on the host: 5 public samples plus 400 random inputs give logits
  bit-identical to the original model run with the plain TFLM kernels.
- Details: `Platform/sw/project/NPU_README.md` section 16. Switch:
  `APP_DEFINES += -DAAML_NO_CONST_ATTN`.

### Clock: 60 MHz
`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h` is set to 60 MHz
(changed only through this setting, as the spec allows). With the v3 NPU
(128 MACs per cycle) the full SoC misses timing at 65 MHz: the failing path is
inside the CPU (D-cache hit -> stall -> instruction buffer), not in the NPU.
At 60 MHz the post-route WNS is +0.103 ns with v3 Opt B, +0.246 ns with
v3 Opt D, +0.245 ns with v3 Opt E, +0.228 ns with v3 Opt G and +0.044 ns with
the current design (v3 Opt I). The worst path is again that CPU path; the
cbo range instruction of v3 Opt H added one decode on it. Details:
`Platform/sw/project/NPU_README.md` sections 18–25.

### Build settings: `Platform/sw/project.mk` is committed
It is added with `git add -f` (allowed by the TAs) so grading builds the same
configuration we tested on the board:
`MODEL_FILE := bert_medium_int8.tflite`, `MODEL_PROFILE := bert_stream_fe`,
`TENSOR_ARENA_SIZE := 4194304` (4 MiB). No `APP_EXTRA_SRCS` or `APP_DEFINES`
are needed: the Makefile already compiles everything in `Platform/sw/project/`.

### Extra work in `Prepare`
Seven patched kernels (`ADD`, `SUB`, `MUL`, `SQUARED_DIFFERENCE`, `RSQRT`,
`MEAN`, `SOFTMAX`) first run the stock TFLM `Prepare`, then copy the
quantization parameters it computed (offsets, multipliers, shifts, activation
range) into a per-node table for the fusion code (`aaml_fusion_register_*` in
`Platform/sw/project/fusion.cc`). Nothing else is done in `Prepare`: no weight
pre-packing and no extra tensors, and the `FULLY_CONNECTED` and `BATCH_MATMUL`
`Prepare` are unchanged. The fusion plan (which op chains are fused, and the
constant-score check above) is built in the first `Eval` call, so its cost is
counted in the first inference.
