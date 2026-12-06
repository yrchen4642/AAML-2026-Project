#!/usr/bin/env python3
"""Run the firmware on the board without a keyboard.

Programs the FPGA, builds, uploads with upload.py's own functions, presses
menu keys, captures the UART log and appends per-sample results to a CSV.
The official `make prog` / `make run` flow is untouched.

Run from Platform/ inside WSL, in a shell where `vivado` is on PATH:
    python3 sw/project_tests/board/run_board.py --keys t --label sw-baseline

    --keys KEYS    menu keys, one per prompt (default: t = 5 public samples)
    --no-prog      skip `make prog`. Only safe right after a fresh program:
                   CPU reset does not clear the D-cache, so a second upload
                   without re-programming can be corrupted by stale lines.
    --no-build     skip `make sw_build`
    --bit FILE     program this bitstream with hw/program.tcl instead of
                   `make prog`. Kills only the JTAG upload server and
                   hw_server, so a Vivado build elsewhere keeps running.
    --bin FILE     upload this binary instead of build/sw/main.bin (no build)
    --platform DIR build and upload from another Platform/ (e.g. a worktree);
                   logs and the CSV still go to this checkout's build/
    --timeout MIN  give up this many minutes after the last key (default 120)
    --label NAME   stored in the CSV (default: git branch name)
    --csv FILE     default: build/board_results.csv

Logs go to build/board_logs/<time>_<label>.log. A per-operator profile
(menu l -> p) is also saved as build/profiles/<time>_<label>_{ops,types}.csv.
"""
import argparse
import csv
import datetime
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLATFORM = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(PLATFORM, 'sw'))
import serial  # noqa: E402
import upload  # noqa: E402  (find_port, start_vivado_server, do_upload)

PROMPT = re.compile(r'\w+> $')       # menu_print() ends with "<prompt>> "
ITEM_DONE = re.compile(r'\n---\r?\n')  # menu_run() prints "---" after an item


def git(platform, *args):
    try:
        return subprocess.check_output(['git', '-C', platform, *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ''


def make(platform, target):
    print(f'>> make -C {platform} {target}', flush=True)
    if subprocess.call(['make', '-C', platform, target]) != 0:
        sys.exit(f'>> make {target} failed')


def program_bit(bit):
    """Program `bit` like run_hw.sh does, without `killall vivado`."""
    print(f'>> programming {bit}', flush=True)
    subprocess.call(['pkill', '-9', '-f', 'jtag_server.tcl'], stderr=subprocess.DEVNULL)
    subprocess.call(['killall', '-9', 'hw_server'], stderr=subprocess.DEVNULL)
    time.sleep(1)
    tcl = os.path.join(PLATFORM, 'hw', 'program.tcl')
    if subprocess.call(['vivado', '-mode', 'batch', '-source', tcl, '-notrace',
                        '-nolog', '-nojournal', '-tclargs', os.path.abspath(bit)],
                       cwd='/tmp') != 0:
        sys.exit('>> programming failed')


PROFILE_OP = re.compile(r'^  #(\d+)\s+(\S+)\s+(\d+)\s+(\d+)\.(\d)%', re.M)
PROFILE_TYPE = re.compile(r'^  ([A-Z_0-9]+)\s+(\d+)\s+(\d+)\s+(\d+)\.(\d)%', re.M)


def save_profiles(text, stem):
    """Save every profile in `text`: <stem>_ops.csv, then <stem>_2_ops.csv..."""
    starts = [m.start() for m in re.finditer(re.escape('[PROFILE] per operator ('), text)]
    for n, start in enumerate(starts):
        save_profile(text, start, stem if n == 0 else f'{stem}_{n + 1}')


def save_profile(text, start, stem):
    """Write the [PROFILE] tables that begin at `start` as two CSVs."""
    split = text.find('[PROFILE] per operator type', start)
    end = text.find('[PROFILE] ', split + 1)
    ops = PROFILE_OP.findall(text[start:split])
    types = PROFILE_TYPE.findall(text[split:end])
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    with open(stem + '_ops.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'op', 'cycles', 'permille'])
        for i, op, cyc, a, b in ops:
            w.writerow([i, op, cyc, int(a) * 10 + int(b)])
    with open(stem + '_types.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['op', 'calls', 'cycles', 'permille'])
        for op, calls, cyc, a, b in types:
            w.writerow([op, calls, cyc, int(a) * 10 + int(b)])
    print(f'>> profile: {len(ops)} ops, {len(types)} types -> {stem}_*.csv', flush=True)


class Uart:
    """Serial reader that mirrors everything to stdout and a log file."""

    def __init__(self, ser, log):
        self.ser, self.log, self.text = ser, log, ''

    def poll(self):
        if self.ser.in_waiting:
            chunk = self.ser.read(self.ser.in_waiting).decode('utf-8', 'replace')
            sys.stdout.write(chunk)
            sys.stdout.flush()
            self.log.write(chunk)
            self.log.flush()
            self.text += chunk
            return True
        time.sleep(0.01)
        return False

    def wait_for(self, pattern, start, timeout_s, what):
        """Wait until `pattern` matches self.text[start:]; return the match end."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            m = pattern.search(self.text, start)
            if m:
                return m.end()
            self.poll()
        sys.exit(f'\n>> timed out after {timeout_s:.0f}s waiting for {what}')


def parse_samples(text):
    """Per-sample rows from the 't' (TFLM inference) output."""
    rows = []
    parts = re.split(r'=+ Running Test Case (\d+) =+', text)
    for idx, body in zip(parts[1::2], parts[2::2]):
        cycles = re.search(r'Cycles: (\d+)', body)
        ms = re.search(r'Time \((\d+) Hz\): (\d+) ms', body)
        logits = re.findall(r'Output\[\d+\]: Actual=(\S+), Golden=\S+ \[\w+\]', body)
        status = ('PASS' if 'ALL OUTPUTS PASS' in body else
                  'FAIL' if 'FAIL' in body else 'INCOMPLETE')
        rows.append(dict(sample=int(idx), status=status,
                         cycles=cycles.group(1) if cycles else '',
                         ms=ms.group(2) if ms else '',
                         clock_hz=ms.group(1) if ms else '',
                         logit0=logits[0] if len(logits) > 0 else '',
                         logit1=logits[1] if len(logits) > 1 else ''))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--keys', default='t')
    ap.add_argument('--no-prog', action='store_true')
    ap.add_argument('--no-build', action='store_true')
    ap.add_argument('--bit')
    ap.add_argument('--bin')
    ap.add_argument('--platform', default=PLATFORM)
    ap.add_argument('--timeout', type=float, default=120.0)
    ap.add_argument('--label', default='')
    ap.add_argument('--csv', default=os.path.join(PLATFORM, 'build', 'board_results.csv'))
    args = ap.parse_args()

    plat = os.path.abspath(args.platform)
    label = args.label or git(plat, 'rev-parse', '--abbrev-ref', 'HEAD') or 'unknown'
    rev = git(plat, 'rev-parse', '--short', 'HEAD') + ('-dirty' if git(plat, 'status', '--porcelain', '--untracked-files=no') else '')
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    log_dir = os.path.join(PLATFORM, 'build', 'board_logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f'{stamp}_{re.sub(r"[^A-Za-z0-9_.-]", "_", label)}.log')
    bin_path = args.bin or os.path.join(plat, 'build', 'sw', 'main.bin')

    if not args.no_build and not args.bin:
        make(plat, 'sw_build')

    port = upload.find_port()
    if not port:
        sys.exit('>> no USB serial port (is the board attached to WSL with usbipd?)')

    # The boot ROM prints SYNC once, right after programming. Open the port
    # first so the tty buffers it while `make prog` and the JTAG server start.
    with serial.Serial(port, 115200, timeout=0.1) as ser, open(log_path, 'w') as log:
        ser.reset_input_buffer()
        uart = Uart(ser, log)
        print(f'>> listening on {port}, log {log_path}', flush=True)
        if args.bit:
            program_bit(args.bit)
        elif not args.no_prog:
            make(plat, 'prog')
        upload.start_vivado_server()
        uart.wait_for(re.compile('SYNC'), 0, 60,
                      'SYNC (with --no-prog, press the CPU reset button)')

        t0 = time.time()
        if not upload.do_upload(bin_path):
            sys.exit('>> upload failed')
        upload_s = time.time() - t0
        print(f'>> upload {os.path.getsize(bin_path) / 1e6:.1f} MB in {upload_s:.1f}s', flush=True)
        ser.write(upload.BOOT_DONE)
        ser.flush()

        pos = uart.wait_for(PROMPT, len(uart.text), 60, 'the main menu')
        for i, key in enumerate(args.keys):
            ser.write(key.encode())
            ser.flush()
            if i + 1 < len(args.keys):
                # An item such as a profile can run for minutes before its
                # prompt comes back, so use the full timeout here too.
                pos = uart.wait_for(PROMPT, pos, args.timeout * 60,
                                    f'the menu after "{key}"')
        done = uart.wait_for(ITEM_DONE, pos, args.timeout * 60, f'"{args.keys[-1]}" to finish')
        uart.wait_for(PROMPT, done, 10, 'the menu prompt')

    save_profiles(uart.text, os.path.join(PLATFORM, 'build', 'profiles',
                                         os.path.basename(log_path)[:-4]))
    rows = parse_samples(uart.text)
    new_file = not os.path.exists(args.csv)
    fields = ['when', 'label', 'git', 'keys', 'sample', 'status', 'cycles', 'ms',
              'clock_hz', 'logit0', 'logit1', 'upload_s', 'log']
    with open(args.csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        common = dict(when=stamp, label=label, git=rev, keys=args.keys,
                      upload_s=f'{upload_s:.1f}', log=os.path.relpath(log_path, PLATFORM))
        for r in rows or [dict(sample='', status='LOG_ONLY')]:
            w.writerow({**common, **r})

    print(f'\n>> {len(rows)} sample(s): ' +
          ', '.join(f'{r["sample"]}:{r["status"]}:{r["cycles"]}' for r in rows) +
          f'\n>> csv {args.csv}')
    sys.exit(0 if all(r['status'] == 'PASS' for r in rows) else 1)


if __name__ == '__main__':
    main()
