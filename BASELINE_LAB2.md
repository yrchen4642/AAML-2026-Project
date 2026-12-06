# Lab 2 baseline (branch `baseline-lab2`)

The BASIC rule asks for "at least the Lab 2 baseline" speed. This branch runs
BERT-Medium with FC and BATCH_MATMUL on Lab 2's NPU, so we have a measured
number to compare our NPU against. It is a reference point only: it is not a
submission and is never merged into `main`.

## What it is

| Part | File | Notes |
|---|---|---|
| FC / BMM kernel hooks | `tflm_patches/.../reference/integer_ops/fully_connected.h`, `reference/batch_matmul.h` | Copied unchanged from `integration-basic-v1` |
| Driver (same `npu_api.h` entry points) | `project/npu_api.h`, `project/lab2_npu.{h,cc}` | Lab 2 Part 1 commands only: `CFG`, `LOAD_A`, `MAC`, `RUN_AB`, `STATUS` |
| Micro-benchmark | `project/lab2_bench.cc` | Cycles per output at K = 64, 125, 512, 1024, 2048, checked against the CPU |
| Menu | `project/proj_menu.cc` | `l` → `b` bench, `r` toggle mode, `p` per-operator profile |

Math (Lab 2's NPU adds the offset to the operand loaded first, the A slot):

```
sum_k (a + ao)(x + bo) = NPU(x first, offset bo; w = matrix row) + ao * sum_k (x + bo)
```

Bias, requantization (`MultiplyByQuantizedMultiplier`), the output offset and
the clamp stay on the CPU. Activations are written back with `cbo.clean`
before the NPU reads them. The FC filter is read-only and needs no clean.

Two ways to issue each output (`r` toggles; the default is mode 0):

- **mode 0**, `RUN_AB` per output: the NPU burst-reads both the input row and
  the weight row for every output. This is Lab 2 Part 1 as written.
- **mode 1**, `LOAD_A` once per input row, then `MAC` per output: only the
  weight row is read per output. This is a stronger Lab 2-style variant.

## How to run

The bitstream is Lab 2's (`lab2/Platform/build/out.bit`, 50 MHz). Its
platform matches this template except for the NPU. It is not in this repo;
copy it to `Platform/build/bits/lab2_50MHz.bit`.

`project.mk` is the usual one plus the clock, used only for the ms printout:

```make
APP_DEFINES += -DPLATFORM_CLOCK_HZ=50000000u
```

Then, in WSL from `Platform/`:

```bash
make sw_build
python3 sw/project_tests/board/run_board.py --no-build \
    --bit build/bits/lab2_50MHz.bit --keys lbp0rp0xt --label baseline-lab2
```

`lbp0rp0xt` runs: the bench, a profile of sample 0 in mode 0, a profile in
mode 1, then `t` (all 5 samples, mode 1 stays selected). `npu_print_stats`
after each profile must show `fallbacks=0` and `errors=0`.

## Results (2026-12-07, board, Lab 2 bitstream at 50 MHz)

Micro-benchmark, cycles per output (4 input rows x 64 weight rows; every K
checked against the CPU with offsets 128 / -127 / 0 / 37 and odd alignment):

| K | Lab 2 `hw_simd_mac` as written | RUN_AB only | mode 0 FC (bias + requant) | mode 1 FC | CPU loop |
|---|---|---|---|---|---|
| 64 (QKᵀ) | 328 | 213 | 272 | 205 | 814 |
| 125 (P·V) | 394 | 247 | 302 | 225 | 1575 |
| 512 (Q/K/V/O, FFN1) | 857 | 478 | 536 | 353 | 6985 |
| 1024 | 1444 | 772 | 832 | 522 | 14008 |
| 2048 (FFN2) | 2798 | 1548 | 1609 | 990 | 28106 |

Whole model, sample 0 (`Invoke` cycles; FC 50 calls and BMM 128 calls, all
on the NPU, 0 fallbacks, 0 errors):

| | Total | FC | BMM | Other ops |
|---|---|---|---|---|
| mode 0 (RUN_AB per output) | 6,799,081,870 | 2,967,485,013 | 416,539,215 | about 3.41G |
| mode 1 (LOAD_A + MAC) | 5,649,226,710 | 1,913,514,305 | 320,648,637 | about 3.41G |

All 5 public samples with `t` (mode 1): 5/5 PASS, 5,640,574,926 to
5,649,963,714 cycles, 28,234,891,116 in total (about 113 s per sample at
50 MHz). The outputs are identical to the software baseline.

"Other ops" are the unchanged TFLM reference kernels: LayerNorm 1.58G,
Softmax 0.95G, the attention score chain (MUL, ADD mask, ADD) 0.68G, residual
ADD 0.15G, TRANSPOSE/RESHAPE 0.04G.
