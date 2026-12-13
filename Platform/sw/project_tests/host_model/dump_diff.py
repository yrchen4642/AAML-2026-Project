#!/usr/bin/env python3
"""Compare two per-op dumps written by `host_model --dump FILE`.

Reports the first op whose output differs (that op, or its kernel, is where a
mismatch starts), then a one-line summary for every later differing op.

usage: dump_diff.py REF.bin NEW.bin [--all] [--row0 OPS]

  --all        print the details of every differing op, not only the first
  --row0 OPS   for these ops compare only row 0 of each output, e.g.
               --row0 328-352 or --row0 318-321,328-352. Row 0 is index 0
               along the first dimension larger than 1 ([1,125,512] ->
               the first 512 values, [1,125,1] -> the first value). Use it
               for kernels that, by design, compute only the [CLS] row.
"""
import struct
import sys

HDR = struct.Struct('<4sIIiII6iI32s')
TYPES = {1: 'f32', 2: 'i32', 3: 'u8', 4: 'i64', 7: 'i16', 9: 'i8'}
ELEM_BYTES = {1: 4, 2: 4, 3: 1, 4: 8, 7: 2, 9: 1}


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


def parse_ops(spec):
    """'328-352,360' -> {328, ..., 352, 360}."""
    ops = set()
    for part in spec.split(','):
        lo, _, hi = part.strip().partition('-')
        try:
            lo, hi = int(lo), int(hi or lo)
        except ValueError:
            sys.exit(f'--row0: bad op list {spec!r}')
        if lo > hi:
            sys.exit(f'--row0: bad range {part!r}')
        ops.update(range(lo, hi + 1))
    return ops


def row0_bytes(dims, ty, nbytes):
    """Byte length of row 0: index 0 along the first dimension > 1."""
    lead = next((d for d in dims if d > 1), 1)
    if nbytes % lead or (nbytes // lead) % ELEM_BYTES.get(ty, 1):
        sys.exit(f'--row0: cannot split {list(dims)} ({nbytes} bytes) into rows')
    return nbytes // lead


def describe_int8_diff(a, b, dims):
    """Count differing elements, max |diff| and the first few (row, col)."""
    cols = dims[-1] if dims else 1
    bad = [i for i in range(len(a)) if a[i] != b[i]]
    sa = lambda v: v - 256 if v > 127 else v
    maxd = max(abs(sa(a[i]) - sa(b[i])) for i in bad)
    rows = sorted({i // cols for i in bad})
    first = ', '.join(f'[{i // cols},{i % cols}] {sa(a[i])}->{sa(b[i])}' for i in bad[:4])
    return f'{len(bad)} elems differ, max |d|={maxd}, rows {rows[:8]}{"..." if len(rows) > 8 else ""}; {first}'


def parse_args(argv):
    files, show_all, row0 = [], False, set()
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--all':
            show_all = True
        elif a == '--row0' and i + 1 < len(argv):
            row0 |= parse_ops(argv[i + 1])
            i += 1
        elif a.startswith('--row0='):
            row0 |= parse_ops(a[len('--row0='):])
        elif a.startswith('--'):
            sys.exit(f'unknown option {a}\n\n{__doc__}')
        else:
            files.append(a)
        i += 1
    if len(files) != 2:
        sys.exit(__doc__)
    return files, show_all, row0


def main():
    args, show_all, row0_ops = parse_args(sys.argv[1:])
    ref, new = (read_dump(p) for p in args)
    new_by_key = dict(new)
    if len(ref) != len(new):
        print(f'record count differs: {len(ref)} vs {len(new)}')

    first_bad, n_bad, n_row0 = None, 0, 0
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
        a, b, dims = r['data'], n['data'], r['dims']
        if op in row0_ops:
            k = row0_bytes(dims, r['type'], len(a))
            a, b = a[:k], b[:k]
            where += ' row 0'
            n_row0 += 1
        if a == b:
            continue
        n_bad += 1
        if first_bad is None or show_all:
            detail = (describe_int8_diff(a, b, dims) if r['type'] == 9
                      else f'{TYPES.get(r["type"], r["type"])} bytes differ')
            print(f'{"FIRST " if first_bad is None else ""}{where}: {detail}')
            first_bad = first_bad or key
        elif n_bad <= 12:
            print(f'      {where}')
    msg = f'{len(ref) - n_bad}/{len(ref)} op outputs identical'
    if n_row0:
        msg += f' ({n_row0} compared on row 0 only)'
    if first_bad:
        msg += f', first difference at invoke {first_bad[0]} op {first_bad[1]}'
    print(msg)
    if row0_ops and not n_row0:
        print('warning: no op in the --row0 list was found in the dump')
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == '__main__':
    main()
