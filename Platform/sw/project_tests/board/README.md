# Board runner

`run_board.py` runs the firmware on the Arty without a keyboard. It reuses
`upload.py`'s own functions, so the official `make prog` / `make run` flow
stays untouched.

Steps:
1. `make sw_build`
2. open the serial port, then `make prog`. The boot ROM prints `SYNC`
   only once, right after programming, so the port must already be open.
3. upload
4. press the menu keys
5. capture the UART log
6. append one CSV row per sample

Run it from `Platform/` inside WSL, in a shell where `vivado` is on `PATH`,
with the board attached (`usbipd attach --wsl --busid <id>` on Windows):

```bash
python3 sw/project_tests/board/run_board.py --keys t --label sw-baseline
```

| Option | Meaning |
|---|---|
| `--keys KEYS` | menu keys, one per prompt (default `t`: 5 public samples) |
| `--no-prog` | skip `make prog`. Only safe right after a fresh program: CPU reset does not clear the D-cache, so stale lines from the last program can corrupt a new upload |
| `--no-build` | skip `make sw_build` |
| `--bit FILE` | program this bitstream with `hw/program.tcl` instead of `make prog`. It kills only the JTAG upload server and `hw_server`, so a Vivado build running elsewhere survives (`make prog` runs `killall vivado`) |
| `--bin FILE` | upload this binary instead of `build/sw/main.bin` (no build) |
| `--platform DIR` | build and upload from another `Platform/`, e.g. a worktree. Logs and the CSV still go to this checkout's `build/` |
| `--timeout MIN` | give up this many minutes after the last key (default 120) |
| `--label NAME` | stored in the CSV (default: git branch) |
| `--csv FILE` | default `build/board_results.csv` |

Outputs:
- `build/board_logs/<time>_<label>.log`: the full UART log.
- CSV columns: `when, label, git, keys, sample, status, cycles, ms, clock_hz,
  logit0, logit1, upload_s, log`.
- The exit code is 0 only when every sample PASSes.
- A per-operator profile (`--keys lp0`: lab menu, Profile, sample 0) is also
  saved as `build/profiles/<time>_<label>_ops.csv` (index, op, cycles,
  permille) and `_types.csv` (op, calls, cycles, permille).
