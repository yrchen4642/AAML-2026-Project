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

### Custom memory layout
A **custom memory layout is used** for the filter of the second FFN
`FULLY_CONNECTED` in each of the 8 encoder layers. The NPU reads a transposed
copy, int8 `[4][2048][128]` (blocks of 128 outputs, then one 128-byte row per
input column), instead of the `.tflite` layout `[512][2048]`. The copy (8 MB,
static) is built from the model's weights in `Prepare`; the `.tflite` is not
changed by this. Why: the FC's input is a ReLU output, about 92% of it is the
zero point, and those terms are exactly 0 (filter zero point 0). The NPU only
reads and multiplies the columns that meet a nonzero, so the result is
bit-identical for any input. Details: `Platform/sw/project/NPU_README.md`
section 27. Switch: `APP_DEFINES += -DAAML_NO_FC_SP`.

### Attention layers with constant scores (skipped work, exact for any input)
In 6 of the 8 attention layers (layers 0, 2, 3, 5, 6, 7) the score scale `MUL`
gives the same int8 value for all 256 inputs, given the model's quantization
parameters and its constant. Every score row then equals the attention-mask
row, so the result does not depend on Q or K.

- What we skip there: the Q and K `FULLY_CONNECTED` (with their `RESHAPE` /
  `TRANSPOSE`) and the Q*K^T `BATCH_MATMUL`. The scale/mask/softmax chain
  computes row 0 only.
- In 5 of these layers (all but the last, which already runs on token 0 only)
  every row of P*V and of the output projection is equal too. The NPU computes
  row 0 of both and then copies the projection's row to all 125 rows.
- Per inference, 38 `FULLY_CONNECTED` operators run, all on the NPU. The driver
  counter prints 43 FC calls because each of the 5 copies is counted as one
  more call. `BATCH_MATMUL` takes 80 calls (one per head), also all on the NPU.
- The check looks only at the quantization parameters and the model constant,
  never at the input, so it holds for any input (hidden cases included). Layers
  1 and 4 do not pass the check and run in full.
- Checked on the host: 5 public samples plus 400 random inputs give logits
  bit-identical to the original model run with the plain TFLM kernels.
- Details: `Platform/sw/project/NPU_README.md` section 16. Switch:
  `APP_DEFINES += -DAAML_NO_CONST_ATTN` (`-DAAML_NO_ROW0` turns off only the
  one-row P*V and output projection).

### Clock: 90 MHz
`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h` is set to 90 MHz
(changed only through this setting, in 5 MHz increments as the spec allows).
In v3 Opt J, internal CPU and NPU critical paths were pipelined and reset
fanout was localized (without changing the ISA, memory map, AXI interfaces,
`build_SoC.tcl`, or `.xdc`), raising the full-SoC post-route frequency from
60 MHz to 90 MHz with WNS = +0.182 ns and WHS = +0.007 ns (0 failing endpoints).
Combined with 4-outstanding AXI4 bursts and full-tail prefetch, average
inference time drops to 0.270 s (24.27M cycles, 5-sample total 1,374 ms,
5/5 golden PASS). With v3 Opt K (the second FFN FC skips zero inputs) the
average is 0.190 s (17.11M cycles, 5-sample total 988 ms, 5/5 golden PASS,
WNS = +0.162 ns, WHS = +0.008 ns). Details:
`Platform/sw/project/NPU_README.md` sections 18–27.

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
`Platform/sw/project/fusion.cc`). The patched `TANH` kernel
(`Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/tanh.cc`) also builds
a 256-entry int8 table in `Prepare`: it runs the stock
`reference_integer_ops::Tanh` once on all 256 int8 input values with the same
parameters, and `Eval` looks each element up, so the output is bit-identical to
the reference for any input. The patched `FULLY_CONNECTED` `Prepare` runs the
stock code and then, for a constant int8 filter with zero point 0 whose input
zero point is -128, builds the transposed copy of the filter described in
"Custom memory layout" above (`npu_sp_pack` in `Platform/sw/project/npu_api.cc`).
No other weight is pre-packed, no extra tensors are made, and the
`BATCH_MATMUL` `Prepare` is unchanged. The fusion plan (which op chains are fused, and the
constant-score check above) is built in the first `Eval` call, so its cost is
counted in the first inference.
