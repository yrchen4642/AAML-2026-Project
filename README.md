# Final Project: BERT-Medium Accelerator

An INT8 BERT-Medium accelerator on the TinyRISC-V SoC (Arty A7-100T). The NPU
runs all `FULLY_CONNECTED` and `BATCH_MATMUL` work, and also the residual ADD,
LayerNorm and attention softmax.

**This submission uses a custom model and a custom memory layout.** Both are
described in [Additional Comment](#additional-comment).

## Final result

| Item | Result |
|---|---|
| Latency | **0.190 s** per inference (17.11M cycles, average of samples 1-4) |
| 5 public samples | 988 ms in total, including the first run (227 ms) |
| Golden test | 5/5 PASS |
| Clock | 90 MHz |
| Timing (post-route, full SoC) | WNS +0.162 ns, WHS +0.008 ns, 0 failing endpoints |
| LUT | 48,423 (76.4%) |
| FF | 48,612 (38.3%) |
| BRAM tile | 124.5 (92.2%) |
| DSP | 202 (84.2%) |

Built with Vivado 2024.1 and `make prog`, measured on the board on 2026-12-20.

## Hardware architecture

<img src="docs/diagrams/npu_architecture.png" alt="NPU architecture" width="700">

The CPU sets parameters and starts the NPU with custom instructions, then waits
until the NPU is done. The three engines read and write DDR directly through one
shared AXI master, and only one engine runs at a time.

| Engine | Work | LUT | BRAM tile | DSP |
|---|---|---|---|---|
| `gemm_engine` | FC and BMM: 128 lanes, bias, requantize, int8 write-back, zero skipping | 12,070 | 89.5 | 134 |
| `ln_engine` | Residual ADD + LayerNorm in three passes, 64 KB buffer | 4,755 | 16 | 43 |
| `softmax_engine` | Attention score scale, mask and softmax | 3,114 | 0 | 21 |

- `gemm_engine` has two 128 KB A buffers (weights) and a two-bank B buffer
  (inputs), so it loads the next data while it computes.
- Every engine gives the same int8 output as the TFLM reference kernels.
- RTL: `Platform/hw/srcs/`. Driver: `Platform/sw/project/npu_api.cc`.

## Main optimizations

1. **MAC array, 4 to 128 lanes.** In FC, one DSP multiplies two weights by the
   same input, so the array does up to 256 MACs per cycle.
2. **Requantize in the NPU.** Bias, requantization and int8 write-back moved
   from the CPU to a pipeline behind the MAC array.
3. **Residual ADD, LayerNorm and softmax in the NPU.** After FC and BMM became
   fast, these ops took most of the time on the CPU.
4. **Overlapped memory access.** Reading B, computing and writing C overlap, the
   next A tile is prefetched, and AXI allows 4 outstanding bursts.
5. **Zero skipping.** The input of the second FFN FC is a ReLU output and about
   92% of it is zero. The NPU records the nonzero values and their positions
   while it computes the first FC, then reads and multiplies only the weights
   it needs.
6. **CPU changes.** One new custom instruction cleans or invalidates a whole
   address range of the D-cache. The critical paths of the CPU and the NPU were
   pipelined, which raised the clock from 60 to 90 MHz.
7. **Software fusion.** Chains of int8 ops run as one step, and FC and BMM write
   their outputs directly in the layout the next op needs. `TANH` and the
   attention score chain use lookup tables.
8. **Skipped work.** Attention scores that do not depend on the input are not
   computed, and the last encoder layer runs on token 0 only. The logits do not
   change (see [Additional Comment](#additional-comment)).

## Results by version

All rows passed the 5 public samples on the board. Timing and utilization are
post-route numbers of the full SoC.

| Version | Main changes | Clock (MHz) | Time per inference | WNS (ns) | LUT | BRAM tile | DSP |
|---|---|---|---|---|---|---|---|
| v1 | First NPU: one token per run, 4 MACs per cycle | 65 | 98.0 s | +0.331 | 29,325 | 19.5 | 12 |
| v2 | 64 lanes; requantize, residual ADD and LayerNorm in the NPU; op fusion, custom model, constant-score attention | 65 | 1.87 s | +0.151 | 35,856 | 75 | 124 |
| v3 Opt C | 128 lanes, overlapped read / compute / write, two weights per DSP | 60 | 1.02 s | +0.537 | 41,778 | 83 | 178 |
| v3 Opt E | A tiles up to 128 KB, attention softmax in the NPU | 60 | 0.637 s | +0.245 | 44,881 | 83 | 198 |
| v3 Opt G | Prefetch of the next A tile | 60 | 0.498 s | +0.228 | 46,411 | 115 | 199 |
| v3 Opt I | D-cache range instruction, LayerNorm mean and variance quantized in the NPU | 60 | 0.419 s | +0.044 | 47,799 | 115 | 202 |
| v3 Opt J | 4 outstanding AXI bursts, 90 MHz | 90 | 0.270 s | +0.182 | 46,801 | 115 | 202 |
| **v3 Opt K** | Zero skipping in the second FFN FC, `TANH` and attention tables, one-row P*V and output FC | 90 | **0.190 s** | +0.162 | 48,423 | 124.5 | 202 |

- The firmware also changed between rows, so the speedup of a row is not from
  the hardware alone.
- Time is sample 0 for v1, the average of samples 0-4 for v2, and the average of
  samples 1-4 for v3.
- Each row contains the changes of the versions between it and the row above.

More details (in Chinese): [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) has every
version with its measurements and verification, and
[NPU_README.md](Platform/sw/project/NPU_README.md) has the instruction set, the
hardware and the driver. [BASELINE_LAB2.md](BASELINE_LAB2.md) has the Lab 2
baseline (87.8 s per inference).

## Additional Comment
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
To reach it we changed the RTL of the CPU and the NPU. The memory map, the AXI
interfaces, `build_SoC.tcl` and the `.xdc` are not changed. Details:
`Platform/sw/project/NPU_README.md` section 26.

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
