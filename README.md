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

### Clock: 90 MHz
`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h` is set to 90 MHz
(changed only through this setting, in 5 MHz increments as the spec allows).
In v3 Opt J, internal CPU and NPU critical paths were pipelined and reset
fanout was localized (without changing the ISA, memory map, AXI interfaces,
`build_SoC.tcl`, or `.xdc`), raising the full-SoC post-route frequency from
60 MHz to 90 MHz with WNS = +0.182 ns and WHS = +0.007 ns (0 failing endpoints).
Combined with 4-outstanding AXI4 bursts and full-tail prefetch, average
inference time drops to 0.270 s (24.27M cycles, 5-sample total 1,374 ms,
5/5 golden PASS). Details: `Platform/sw/project/NPU_README.md` sections 18–26.
