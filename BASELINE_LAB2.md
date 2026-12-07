# Lab 2 baseline

The BASIC rule asks for "at least the Lab 2 baseline" speed, and the TA does
not publish that number. So we ran BERT-Medium with FC and BATCH_MATMUL on our
Lab 2 NPU and measured it. It is a reference point only, not a submission.

The code is on branch `baseline-lab2`; `main` keeps only this file. The Lab 2
driver implements the same `npu_api.h` entry points as our own NPU driver, so
the two cannot be built into one firmware.

## Summary (board, 65 MHz, sample 0)

| | Total cycles | Time | FC + BMM | Other ops | Correctness |
|---|---|---|---|---|---|
| Lab 2 mode 0 (`RUN_AB` per output) | 6.90G | 106.2 s | 3.49G | 3.42G | sample 0 PASS |
| Lab 2 mode 1 (`LOAD_A` + `MAC`) | 5.71G | 87.8 s | 2.29G | 3.42G | 5/5 PASS |
| v1 (`integration-basic-v1` 6b1df74) | 6.37G | 98 s | 2.96G | 3.42G | 5/5 PASS |

At the same 65 MHz clock, v1 is 8% faster than mode 0 and 12% slower than
mode 1. For FC + BMM alone it is 15% faster than mode 0 and 29% slower than
mode 1.

## What it is

| Part | File | Notes |
|---|---|---|
| Lab 2 NPU RTL | `hw/srcs/NPU.v`, `hw/srcs/npu_*.v` | Copied unchanged from our Lab 2 submission; replaces the template NPU. The rest of the SoC is the template's |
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

On branch `baseline-lab2`. `project.mk` is the usual one (BERT,
`bert_stream_fe`, arena 8000000); the clock is the template default, 65 MHz.
In WSL from `Platform/`:

```bash
make prog        # builds Lab 2's NPU into this template at 65 MHz (about 35 min)
make sw_build
python3 sw/project_tests/board/run_board.py --no-build \
    --bit build/out.bit --keys lbp0rp0xt --label baseline-lab2
```

`lbp0rp0xt` runs: the bench, a profile of sample 0 in mode 0, a profile in
mode 1, then `t` (all 5 samples, mode 1 stays selected). `npu_print_stats`
after each profile must show `fallbacks=0` and `errors=0`.

## Results at 65 MHz (2026-12-07, board)

Lab 2's NPU built into this template at 65 MHz: WNS +0.431 ns, WHS +0.012 ns.

Whole model, sample 0 (`Invoke` cycles; FC 50 calls and BMM 128 calls, all on
the NPU, 0 fallbacks, 0 errors; FC, BMM and other ops are the per-operator
profile sums):

| | Total | FC | BMM | Other ops |
|---|---|---|---|---|
| mode 0 (RUN_AB per output) | 6,904,184,530 | 3,043,044,562 | 445,364,035 | 3,415,530,816 |
| mode 1 (LOAD_A + MAC) | 5,706,082,344 | 1,952,095,868 | 338,203,731 | 3,415,537,806 |

All 5 public samples with `t` (mode 1): 5/5 PASS, 5,697,218,696 to
5,706,813,483 cycles, about 87.8 s per sample.

Micro-benchmark, cycles per output:

| K | Lab 2 `hw_simd_mac` as written | RUN_AB only | mode 0 FC (bias + requant) | mode 1 FC | CPU loop |
|---|---|---|---|---|---|
| 64 (QKᵀ) | 341 | 225 | 287 | 211 | 818 |
| 125 (P·V) | 407 | 259 | 315 | 232 | 1584 |
| 512 (Q/K/V/O, FFN1) | 877 | 493 | 551 | 360 | 7094 |
| 1024 | 1466 | 790 | 849 | 530 | 14235 |
| 2048 (FFN2) | 2837 | 1579 | 1642 | 1006 | 28567 |

Every number is higher than at 50 MHz: 1–2% for the whole model, up to 6% for
the short K = 64 bench. The DDR does not speed up with the CPU clock, so each
DDR access costs a few more CPU cycles.

## Results at 50 MHz (2026-12-07, Lab 2's own bitstream)

The first run used the bitstream from our Lab 2 repo (50 MHz) with
`APP_DEFINES += -DPLATFORM_CLOCK_HZ=50000000u` in `project.mk`, used only for
the ms printout.

Micro-benchmark, cycles per output (4 input rows x 64 weight rows; every K
checked against the CPU with offsets 128 / -127 / 0 / 37 and odd alignment):

| K | Lab 2 `hw_simd_mac` as written | RUN_AB only | mode 0 FC (bias + requant) | mode 1 FC | CPU loop |
|---|---|---|---|---|---|
| 64 (QKᵀ) | 328 | 213 | 272 | 205 | 814 |
| 125 (P·V) | 394 | 247 | 302 | 225 | 1575 |
| 512 (Q/K/V/O, FFN1) | 857 | 478 | 536 | 353 | 6985 |
| 1024 | 1444 | 772 | 832 | 522 | 14008 |
| 2048 (FFN2) | 2798 | 1548 | 1609 | 990 | 28106 |

Whole model, sample 0:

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
