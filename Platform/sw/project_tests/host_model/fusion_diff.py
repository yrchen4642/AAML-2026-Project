#!/usr/bin/env python3
"""Check a fused build against an unfused one with two per-op dumps.

A fused chain (project/fusion.cc) writes only its last op's output; the other
ops of the chain are skipped, so their outputs stay whatever the arena held.
This passes when every op that differs is followed, at the end of its run of
differing ops, by an op whose output is identical (the chain's output), and
no op outside such runs differs. It prints the counts per op type.

    make -C project_tests/host_model HOST_DEFINES="-DNPU_SW_EMU=1 -DAAML_NO_FUSION"
    (touch project/fusion.cc first: make does not track HOST_DEFINES)
    host_model --golden --sample 3 --dump ref.bin
    ... rebuild without -DAAML_NO_FUSION ...
    host_model --golden --sample 3 --dump new.bin
    fusion_diff.py ref.bin new.bin [EXPECTED_SKIPPED_OPS]

usage: fusion_diff.py REF.bin NEW.bin [EXPECTED_SKIPPED_OPS]
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_diff import read_dump  # noqa: E402


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    ref = read_dump(sys.argv[1])
    new = dict(read_dump(sys.argv[2]))
    ops = collections.OrderedDict()
    for key, r in ref:
        n = new.get(key)
        same = n is not None and n['data'] == r['data']
        tag, prev = ops.get(key[1], (r['tag'], True))
        ops[key[1]] = (tag, prev and same)
    diff = [op for op, (_, same) in ops.items() if not same]
    ends = sorted({op + 1 for op in diff} - set(diff))
    ok = all(o in ops and ops[o][1] for o in ends)
    print(f'ops {len(ops)}: identical {len(ops) - len(diff)}, skipped (differ) {len(diff)}')
    print('  skipped by type:', dict(collections.Counter(ops[o][0] for o in diff)))
    print('  chain outputs  :', dict(collections.Counter(ops[o][0] for o in ends if o in ops)),
          'identical' if ok else 'DIFFER')
    if len(sys.argv) == 4 and len(diff) != int(sys.argv[3]):
        print(f'expected {sys.argv[3]} skipped ops')
        ok = False
    print('fusion dump check:', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
