# Final Project: BERT-Medium Accelerator

An INT8 BERT-Medium accelerator on the TinyRISC-V SoC (Arty A7-100T). The NPU
runs all `FULLY_CONNECTED` and `BATCH_MATMUL` work, and also the residual ADD,
LayerNorm and attention softmax.

**This submission uses a custom model and a custom memory layout.** Both are
described in [Additional Comment](#additional-comment).

## Final result

| Item | Result |
|---|---|
| Latency | **0.198 s** per inference (17.79M cycles, average of the 5 public samples) |
| 5 public samples | 988 ms in total, including the first run (227 ms) |
| Golden test | 5/5 PASS |
| Clock | 90 MHz |
| Timing (post-route, full SoC) | WNS +0.162 ns, WHS +0.008 ns, 0 failing endpoints |
| Utilization | 48,423 LUT (76.4%), 48,612 FF (38.3%), 124.5 BRAM tiles (92.2%), 202 DSP (84.2%) |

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
2. **Requantize, residual ADD, LayerNorm and softmax in the NPU.** They took
   most of the CPU time once FC and BMM were fast.
3. **Overlapped memory access.** Reading B, computing and writing C overlap, the
   next A tile is prefetched, and AXI allows 4 outstanding bursts.
4. **Zero skipping.** About 92% of the input of the second FFN FC is zero (ReLU
   output). The NPU reads and multiplies only the weights that meet a nonzero.
5. **CPU changes.** One new instruction cleans or invalidates a whole address
   range of the D-cache. Pipelining the critical paths of the CPU and the NPU
   raised the clock from 60 to 90 MHz.
6. **Software.** One driver runs FC and BMM as a weight tile times all tokens,
   chains of int8 ops run as one step in the layout the next op needs, and
   work that cannot change the logits is skipped (see [Additional Comment](#additional-comment)).

## Results by version

All rows passed the 5 public samples on the board. Timing and utilization are
post-route numbers of the full SoC.

| Version | Main changes | Clock (MHz) | Time per inference | WNS (ns) | LUT | BRAM tile | DSP |
|---|---|---|---|---|---|---|---|
| v1 | First NPU: one token per run, 4 MACs per cycle | 65 | 98.0 s | +0.331 | 29,325 | 19.5 | 12 |
| v2 | 64 lanes; requantize, ADD and LayerNorm in the NPU; op fusion; custom model; constant-score attention | 65 | 1.87 s | +0.151 | 35,856 | 75 | 124 |
| v3 Opt C | 128 lanes, overlapped read / compute / write, two weights per DSP | 60 | 1.03 s | +0.537 | 41,778 | 83 | 178 |
| v3 Opt E | A tiles up to 128 KB, attention softmax in the NPU | 60 | 0.641 s | +0.245 | 44,881 | 83 | 198 |
| v3 Opt G | Prefetch of the next A tile | 60 | 0.505 s | +0.228 | 46,411 | 115 | 199 |
| v3 Opt I | D-cache range instruction, LayerNorm mean and variance in the NPU | 60 | 0.426 s | +0.044 | 47,799 | 115 | 202 |
| v3 Opt J | 4 outstanding AXI bursts, 90 MHz | 90 | 0.275 s | +0.182 | 46,801 | 115 | 202 |
| **v3 Opt K** | Zero skipping, `TANH` and attention tables, one-row P*V and output FC | 90 | **0.198 s** | +0.162 | 48,423 | 124.5 | 202 |

- The firmware also changed between rows, so the speedup of a row is not from
  the hardware alone.
- Time is sample 0 for v1 and the average of the 5 public samples for v2 and v3.

More details (in Chinese): [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) (every
version), [NPU_README.md](Platform/sw/project/NPU_README.md) (instruction set,
hardware, driver) and [BASELINE_LAB2.md](BASELINE_LAB2.md) (Lab 2 baseline,
87.8 s per inference; in English).

## Software optimizations
### NPU driver (`Platform/sw/project/npu_api.cc`)

- **One kernel for FC and BMM.** Both run as one weight matrix times many
  vectors: `C[n][m] = Σ_k (A[m][k] + a_off)(B[n][k] + b_off)`. A tile of A is
  loaded once and used by all 125 tokens. This cut the NPU runs per inference
  from 941,081 (v1, one token per run) to 323 (section 7).
- **Tiling and padding.** The driver splits M to fit the A buffer
  (`Mc = min(M, 256, floor(1024 / ceil(K / 128)))`) and copies operands whose K
  is not a multiple of 4 into padded buffers.
- **Cache coherence.** The D-cache is write-back and the NPU reads and writes
  DDR directly. Before a run the driver cleans the inputs and the partial
  cache lines at both ends of the output, and invalidates the rest of the
  output. Weights in `.rodata` are never cleaned. After the run, only the
  partial lines are invalidated again (section 6).
- **Checks and fallback.** Shapes and quantization parameters are checked
  before every call. If the NPU cannot run an op, or returns an error, the op
  runs on the CPU with the same result. `npu_print_stats()` reports calls,
  runs, fallbacks, errors and cycles per op type.

### Op fusion and CPU ops (`fusion.cc`, `fast_ops.cc`)

- **Bit-exact CPU kernels.** Table-based int8 ADD, SUB, MUL,
  SQUARED_DIFFERENCE, MEAN, softmax and block TRANSPOSE. The ops other than FC
  and BMM went from 3.42G to 0.619G cycles per inference (52.6 s to 9.5 s at
  65 MHz; section 10).
- **Op fusion.** Chains of int8 ops run as one step, and the intermediate
  tensors are never written:
  - FC writes Q, K and V directly in the head layout, so RESHAPE and TRANSPOSE
    are skipped.
  - The attention BMM writes directly in the layout after TRANSPOSE and
    RESHAPE.
  - Softmax writes its output in the layout the next BMM reads.

  On the same Opt 3 bitstream this cut 782.55M to 469.4M cycles per inference
  (−40.0%, 12.04 s to 7.22 s; section 13).
- **Residual ADD + LayerNorm on the NPU.** The driver runs the 11 ops of each
  residual ADD and LayerNorm as one `ln_engine` call (three passes). The CPU
  computes only one RSQRT per row. Together with the `ln_engine` hardware this
  cut 421M to 167.5M cycles per inference (section 14.9).
- **Integer LayerNorm mean and less cache work.** The row MEAN is computed in
  integer math with the same result as TFLM's float code. Cache cleans and
  invalidates that are not needed were removed. On the same v3 bitstream this
  cut 84M to 67M cycles per inference (−20%, 1.40 s to 1.12 s at 60 MHz;
  sections 14.10 and 14.11).

### Attention and CPU ops

- **Constant-score attention.** See
  [Attention layers with constant scores](#attention-layers-with-constant-scores).
  On v2 it cut 167.5M to 121.35M cycles per inference (−27.6%).
- **`TANH` table.** Built in `Prepare` with the stock reference function;
  `Eval` only looks each element up. −0.50M cycles per inference.
- **Attention table cache.** Each attention layer keeps its 256-entry score
  table (`run_attn` in `Platform/sw/project/fusion.cc`) and rebuilds it only
  when its constants or mask row change. −1.03M cycles per inference after
  the first.

All three are bit-identical to the TFLM reference for any input.

## Verification

- **Host** (`Platform/sw/project_tests/`): `host_model/` runs the same TFLM
  code on x86 with a C model of the NPU, 5 samples in seconds.
  `compare_random.sh` checks 400 random inputs against the original model on
  stock TFLM (bit-identical logits), `dump_diff.py` finds the first op whose
  output differs, and `run_host_test.sh` runs the unit, ASan and mutant tests.
- **Board:** `project_tests/board/run_board.py` programs the board, runs menu
  `t` and records cycles and PASS/FAIL.
- **Branches:** `hw-vN` and `sw-vN` merge into `integration-vN`, pass both
  checks, then merge into `main` (tags `v1`–`v3`). `baseline-lab2` holds the
  Lab 2 baseline.
- **Final check:** a clean clone of `main` (tag `v3`) with a rebuilt bitstream
  and firmware gave 5/5 PASS, 987 ms for the 5 samples, WNS +0.162 ns.

## Additional Comment

Section numbers below refer to
[NPU_README.md](Platform/sw/project/NPU_README.md).

### Custom model
We use a **modified model**, `Platform/sw/models/bert_medium_int8.tflite`. It
replaces the original file under the same name, so the default `MODEL_FILE`
builds it.

- **Change:** the classifier reads only token 0 of the last encoder layer, so we
  inserted a `STRIDED_SLICE` there. Only K and V still run on all 125 tokens; the
  rest of that layer runs on 1.
- **Same result:** weights and quantization parameters are unchanged, and the
  logits are **bit-identical** to the original model's for any input.
- **Converted `.h`:** `make prog` / `make run` generate it from the committed
  `.tflite`. As C source the model is about 206 MB, over GitHub's 100 MB limit,
  so the repo has only the `.tflite`.

Details: section 15.

### Custom memory layout
A **custom memory layout is used** for the filter of the second FFN
`FULLY_CONNECTED` in all 8 encoder layers. For zero skipping, the NPU reads a
transposed copy, int8 `[4][2048][128]`, instead of the `.tflite` layout
`[512][2048]`. The copy (8 MB in total) is built from the model's weights in
`Prepare`. Details: section 27.

### Attention layers with constant scores
In 6 of the 8 attention layers, the score scale `MUL` gives the same int8 value
for all 256 possible inputs, so the scores depend only on the attention mask. We
skip Q, K and Q*K^T there. In 5 of these layers all rows of P*V and of the output
FC are also equal, so the NPU computes one row and copies it.

The check uses only the model's parameters, never the input, so it holds for any
input, including hidden cases. 38 `FULLY_CONNECTED` operators run per inference;
the driver prints 43 because it counts the 5 copies too. Details: section 16.

### Extra work in `Prepare`
All of it runs after the stock TFLM `Prepare`, and depends only on the model:

- The patched kernels record their quantization parameters for op fusion.
- `TANH` fills a 256-entry table using the stock reference function.
- `FULLY_CONNECTED` builds the transposed filter copy described above.

Details: section 9.

### Clock and build settings
- `PLATFORM_CLOCK_HZ` is 90 MHz. The memory map, the AXI interfaces,
  `build_SoC.tcl` and the `.xdc` are not changed.
- `Platform/sw/project.mk` is committed, so grading builds the configuration we
  tested: `MODEL_FILE := bert_medium_int8.tflite`,
  `MODEL_PROFILE := bert_stream_fe`, `TENSOR_ARENA_SIZE := 4194304`.
