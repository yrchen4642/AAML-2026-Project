# Host whole-model simulator

Runs the full BERT model on the PC (x86-64, WSL) with the **same TFLM sources
the board build compiles**: `Platform/build/sw/src`, with `tflm_patches`
copied in and the same compatibility fixes. A full check takes seconds or
minutes instead of a 13-minute board run per sample.

Everything below runs from `Platform/sw` inside WSL.

## Build

```bash
make -C project_tests/host_model -j12
# binary: Platform/build/sw/host/host_model
```

- `HOST_DEFINES=-DNPU_SW_EMU=1` passes defines to `project/` files and
  `host_main.cc`, like `APP_DEFINES` on the board. TFLM kernels do not see
  them, exactly as on the board.
- `HOST_EXCLUDE` lists `project/*.cc` files that only make sense on the
  board (menus, CSR/MMIO access).
- `SW_BUILD=<dir>` uses another build tree, e.g. a second worktree.

## Use

| Command | What it checks |
|---|---|
| `host_model --golden` | 5 public samples against the golden logits (exit 1 on FAIL) |
| `host_model --golden --sample 2 --dump s2.bin` | also writes every op's output tensors |
| `python3 project_tests/host_model/dump_diff.py ref.bin new.bin` | first op whose output differs, then the rest |
| `... dump_diff.py ref.bin new.bin --row0 328-352` | same, but for ops 328–352 only row 0 is compared (for kernels that compute only the [CLS] row) |
| `project_tests/host_model/compare_random.sh REF_BIN NEW_BIN 200` | 200 random inputs; logits must match bit for bit |

Timings on a 12-thread laptop under WSL:
- `--golden` (5 samples): about 8 s.
- `compare_random.sh` with 200 cases: about 2 min.
- A dump of one sample: about 22 MB.

On a branch that has `project/npu_api.h`, each invoke also prints the NPU
call, fallback and error counts on stderr. Build that branch with
`HOST_DEFINES=-DNPU_SW_EMU=1` so the FC/BMM kernels run on the C model.

Random cases cycle through six mask shapes (prefix, non-prefix, all 0, all 1,
length 1, values 1/2) and two id styles (sentence-like and uniform). Logits
are printed as raw float bits.

To compare a change against the reference, keep a copy of the reference
binary (for example `cp ../build/sw/host/host_model /tmp/host_ref`), rebuild
with the change, then diff the dumps or run `compare_random.sh`.

## Limits

- The arena is 2× `TENSOR_ARENA_SIZE`, because TFLM's persistent structs
  hold 64-bit pointers on the host. The memory plan for tensors is the same.
  The "arena used" line on stderr is therefore an upper bound for the board.
- `-ffp-contract=off` and SSE float keep the float steps (MEAN, RSQRT,
  QUANTIZE, DEQUANTIZE) identical to the rv32 soft-float results. Compare
  against the board again whenever a kernel adds new float math.
  Board check (12/3, template software baseline, 5 public samples): all 10
  logits match the board to the printed 6 decimals. The model ends in
  DEQUANTIZE of an int8 [1,2], so the int8 outputs, and hence the float
  bits, are the same.
- Cycle counts are not simulated; use the board for timing.
