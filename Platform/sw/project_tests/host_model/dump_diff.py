#!/usr/bin/env python3
"""Compare two per-op dumps written by `host_model --dump FILE`.

Reports the first op whose output differs (that op, or its kernel, is where a
mismatch starts), then a one-line summary for every later differing op.

usage: dump_diff.py REF.bin NEW.bin [--all]
"""
import struct
import sys

HDR = struct.Struct('<4sIIiII6iI32s')
TYPES = {1: 'f32', 2: 'i32', 3: 'u8', 4: 'i64', 7: 'i16', 9: 'i8'}


def read_dump(path):
    """Return [(key, rec)] in file order; key = (invoke, op, tensor)."""
    recs = []
    with open(path, 'rb') as f:
        while True:
            raw = f.read(HDR.size)
            if not raw:
                break
            if len(raw) != HDR.size:
                sys.exit(f'{path}: truncated header')
            magic, inv, op, tensor, ty, ndims, *rest = HDR.unpack(raw)
            if magic != b'OPDP':
                sys.exit(f'{path}: bad record magic {magic!r}')
            dims, nbytes, tag = rest[:ndims], rest[6], rest[7]
            data = f.read(nbytes)
            recs.append(((inv, op, tensor),
                         dict(tag=tag.rstrip(b'\0').decode(), dims=dims, type=ty, data=data)))
    return recs


def describe_int8_diff(a, b, dims):
    """Count differing elements, max |diff| and the first few (row, col)."""
    cols = dims[-1] if dims else 1
    bad = [i for i in range(len(a)) if a[i] != b[i]]
    sa = lambda v: v - 256 if v > 127 else v
    maxd = max(abs(sa(a[i]) - sa(b[i])) for i in bad)
    rows = sorted({i // cols for i in bad})
    first = ', '.join(f'[{i // cols},{i % cols}] {sa(a[i])}->{sa(b[i])}' for i in bad[:4])
    return f'{len(bad)} elems differ, max |d|={maxd}, rows {rows[:8]}{"..." if len(rows) > 8 else ""}; {first}'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    show_all = '--all' in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    ref, new = (read_dump(p) for p in args)
    new_by_key = dict(new)
    if len(ref) != len(new):
        print(f'record count differs: {len(ref)} vs {len(new)}')

    first_bad, n_bad = None, 0
    for key, r in ref:
        n = new_by_key.get(key)
        inv, op, tensor = key
        where = f'invoke {inv} op {op:3d} {r["tag"]:<20s} t{tensor} {list(r["dims"])}'
        if n is None:
            print(f'{where}: missing in {args[1]}')
            n_bad += 1
            continue
        if n['dims'] != r['dims'] or n['type'] != r['type']:
            print(f'{where}: shape/type differ ({list(n["dims"])}, {TYPES.get(n["type"])})')
            n_bad += 1
            continue
        if n['data'] == r['data']:
            continue
        n_bad += 1
        if first_bad is None or show_all:
            detail = (describe_int8_diff(r['data'], n['data'], r['dims']) if r['type'] == 9
                      else f'{TYPES.get(r["type"], r["type"])} bytes differ')
            print(f'{"FIRST " if first_bad is None else ""}{where}: {detail}')
            first_bad = first_bad or key
        elif n_bad <= 12:
            print(f'      {where}')
    msg = f'{len(ref) - n_bad}/{len(ref)} op outputs identical'
    if first_bad:
        msg += f', first difference at invoke {first_bad[0]} op {first_bad[1]}'
    print(msg)
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == '__main__':
    main()
