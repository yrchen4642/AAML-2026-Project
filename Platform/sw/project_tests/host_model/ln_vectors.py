#!/usr/bin/env python3
"""Export LayerNorm test vectors from host_model dumps (for the NPU LN unit).

A LayerNorm in the model is 11 ops starting at its residual ADD:

  k  op                 output   inputs
  0  ADD                x        add_a, add_b      (residual add)
  1  MEAN               mean     x                 (last axis, keep_dims)
  2  SQUARED_DIFFERENCE sqd      x, mean
  3  MEAN               var      sqd
  4  ADD                var_eps  var, eps
  5  RSQRT              rs       var_eps
  6  MUL                m12      rs, gamma
  7  MUL                m13      x, m12
  8  MUL                m14      mean, m12
  9  SUB                s15      beta, m14
 10  ADD                out      m13, s15

(The input order of each op is the model's; params.txt lists it.)

For every invoke in the dump and every LN start op it writes
  OUT/<case>/ln_opNNN/<name>.hex   one byte per line, two hex digits, row-major
  OUT/<case>/ln_opNNN/params.txt   per op: tensors, shapes, scale / zero point,
                                    and the integer parameters TFLM computes in
                                    Prepare (offsets, multipliers, shifts)
  OUT/<case>/ln_opNNN/params.json  the same, for scripts
and recomputes every op with those parameters (TFLM's integer / float32
arithmetic) to check them against the dumped outputs, byte for byte.

Use a dump from the reference build (host_model.template_ref): fused builds
leave the intermediate tensors unwritten.

usage: ln_vectors.py MODEL.tflite DUMP.bin OUTDIR [--ops 6,35,329] [--case PREFIX]
Needs the `tflite` and `flatbuffers` Python packages (pure Python).
"""
import argparse
import json
import math
import os
import struct
import sys

import tflite
from tflite.BuiltinOperator import BuiltinOperator

OP_NAMES = {v: k for k, v in BuiltinOperator.__dict__.items() if not k.startswith('_')}
PATTERN = ['ADD', 'MEAN', 'SQUARED_DIFFERENCE', 'MEAN', 'ADD', 'RSQRT',
           'MUL', 'MUL', 'MUL', 'SUB', 'ADD']
OUT_NAMES = ['x', 'mean', 'sqd', 'var', 'var_eps', 'rs', 'm12', 'm13', 'm14', 's15', 'out']
CONST_NAMES = {4: 'eps', 6: 'gamma', 9: 'beta'}
HDR = struct.Struct('<4sIIiII6iI32s')


# ---- float32 and TFLM integer arithmetic -----------------------------------
def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def tround(x):   # TfLiteRound / std::round: half away from zero
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def quantize_multiplier(d):
    if d == 0:
        return 0, 0
    q, shift = math.frexp(d)
    qf = tround(q * (1 << 31))
    if qf == (1 << 31):
        qf //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return int(qf), shift


def srdhm(a, b):
    if a == b == -(1 << 31):
        return (1 << 31) - 1
    ab = a * b
    v = ab + ((1 << 30) if ab >= 0 else (1 - (1 << 30)))
    q = abs(v) // (1 << 31)
    return q if v >= 0 else -q


def rdbpot(x, e):
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)


def mbqm(x, mult, shift):   # MultiplyByQuantizedMultiplier (and ...SmallerThanOneExp)
    left = shift if shift > 0 else 0
    right = 0 if shift > 0 else -shift
    return rdbpot(srdhm(x * (1 << left), mult), right)


def clamp8(v):
    return -128 if v < -128 else 127 if v > 127 else v


# ---- model -----------------------------------------------------------------
class Model:
    def __init__(self, path):
        self.buf = open(path, 'rb').read()
        self.m = tflite.Model.GetRootAsModel(self.buf, 0)
        self.g = self.m.Subgraphs(0)

    def op(self, i):
        op = self.g.Operators(i)
        oc = self.m.OperatorCodes(op.OpcodeIndex())
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        outs = [op.Outputs(j) for j in range(op.OutputsLength())]
        return OP_NAMES.get(code, str(code)), ins, outs

    def tensor(self, t):
        x = self.g.Tensors(t)
        q = x.Quantization()
        b = self.m.Buffers(x.Buffer())
        n = b.DataLength() if b else 0
        return dict(index=t, name=x.Name().decode(),
                    shape=[x.Shape(j) for j in range(x.ShapeLength())],
                    scale=f32(q.Scale(0)) if q and q.ScaleLength() else None,
                    zero_point=int(q.ZeroPoint(0)) if q and q.ZeroPointLength() else None,
                    const=bytes(b.Data(j) for j in range(n)) if n else None)


# ---- TFLM Prepare parameters (int8) -------------------------------------------
def prepare(kind, ins, out):
    a = ins[0]
    b = ins[1] if len(ins) > 1 else None
    p = {}
    if kind in ('ADD', 'SUB'):
        p.update(input1_offset=-a['zero_point'], input2_offset=-b['zero_point'],
                 output_offset=out['zero_point'], left_shift=20)
        twice = 2.0 * max(a['scale'], b['scale'])   # SUB: float, exact (x2)
        p['input1_multiplier'], p['input1_shift'] = quantize_multiplier(a['scale'] / twice)
        p['input2_multiplier'], p['input2_shift'] = quantize_multiplier(b['scale'] / twice)
        p['output_multiplier'], p['output_shift'] = quantize_multiplier(
            twice / ((1 << 20) * out['scale']))
    elif kind == 'SQUARED_DIFFERENCE':
        p.update(input1_offset=-a['zero_point'], input2_offset=-b['zero_point'],
                 output_offset=out['zero_point'], left_shift=7)
        twice = 2.0 * max(a['scale'], b['scale'])
        p['input1_multiplier'], p['input1_shift'] = quantize_multiplier(a['scale'] / twice)
        p['input2_multiplier'], p['input2_shift'] = quantize_multiplier(b['scale'] / twice)
        p['output_multiplier'], p['output_shift'] = quantize_multiplier(
            (twice * twice) / f32((1 << 14) * out['scale']))
    elif kind == 'MUL':
        p.update(input1_offset=-a['zero_point'], input2_offset=-b['zero_point'],
                 output_offset=out['zero_point'])
        p['output_multiplier'], p['output_shift'] = quantize_multiplier(
            a['scale'] * b['scale'] / out['scale'])
    elif kind == 'MEAN':
        p.update(input_zero_point=a['zero_point'], input_scale=a['scale'],
                 output_zero_point=out['zero_point'], output_scale=out['scale'],
                 note='float32: scale = in_scale / out_scale; bias = -in_zp * scale; '
                      'mean = (float)sum / (float)N; '
                      'out = clamp(round(mean * scale + bias) + out_zp)')
    elif kind == 'RSQRT':
        p.update(input_offset=a['zero_point'], output_offset=out['zero_point'])
        s = 1.0 / f32(f32(math.sqrt(a['scale'])) * out['scale'])
        p['multiplier'], p['shift'] = quantize_multiplier(s)
        p['note'] = 'TFLM elementwise.cc RsqrtEvalQuantized (kShift = 20); not recomputed here'
    p['activation_min'], p['activation_max'] = -128, 127
    return p


# ---- recompute (broadcast over the output shape) ------------------------------
def index_map(in_shape, out_shape):
    """For each flat output index, the flat input index (numpy-style broadcast)."""
    r = len(out_shape)
    shp = [1] * (r - len(in_shape)) + list(in_shape)
    strides, s = [0] * r, 1
    for i in range(r - 1, -1, -1):
        strides[i] = 0 if shp[i] == 1 else s
        s *= shp[i]
    idx = [0]
    for i in range(r):
        idx = [base + j * strides[i] for base in idx for j in range(out_shape[i])]
    return idx


def s8(bs):
    return [v - 256 if v > 127 else v for v in bs]


def recompute(kind, p, ins, out_shape, data):
    n = 1
    for d in out_shape:
        n *= d
    if kind in ('ADD', 'SUB', 'SQUARED_DIFFERENCE', 'MUL'):
        x = s8(data[0]); y = s8(data[1])
        ix = index_map(ins[0]['shape'], out_shape); iy = index_map(ins[1]['shape'], out_shape)
        res = []
        for k in range(n):
            a = p['input1_offset'] + x[ix[k]]
            b = p['input2_offset'] + y[iy[k]]
            if kind == 'MUL':
                v = p['output_offset'] + mbqm(a * b, p['output_multiplier'], p['output_shift'])
            else:
                sa = mbqm(a * (1 << p['left_shift']), p['input1_multiplier'], p['input1_shift'])
                sb = mbqm(b * (1 << p['left_shift']), p['input2_multiplier'], p['input2_shift'])
                raw = sa + sb if kind == 'ADD' else sa - sb
                if kind == 'SQUARED_DIFFERENCE':
                    raw = raw * raw
                v = p['output_offset'] + mbqm(raw, p['output_multiplier'], p['output_shift'])
            res.append(clamp8(v))
        return res
    if kind == 'MEAN':   # last axis, keep_dims
        x = s8(data[0]); c = ins[0]['shape'][-1]
        scale = f32(p['input_scale'] / p['output_scale'])
        bias = f32(-p['input_zero_point'] * scale)
        res = []
        for r in range(len(x) // c):
            m = f32(float(sum(x[r * c:(r + 1) * c])) / float(c))
            v = tround(f32(f32(m * scale) + bias)) + p['output_zero_point']
            res.append(int(max(-128, min(127, v))))
        return res
    return None


def hexfile(path, bs):
    with open(path, 'w', newline='\n') as f:
        f.write(''.join('%02x\n' % b for b in bs))


# ---- main ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('dump'); ap.add_argument('outdir')
    ap.add_argument('--ops', default='6,35,329', help='residual ADD op of each LN')
    ap.add_argument('--case', default='inv', help='case directory prefix')
    a = ap.parse_args()
    model = Model(a.model)
    starts = [int(s) for s in a.ops.split(',')]

    lns, need = [], set()
    for st in starts:
        ops = []
        for k, kind in enumerate(PATTERN):
            name, ins, outs = model.op(st + k)
            if name != kind or len(outs) != 1:
                sys.exit(f'op {st + k} is {name}, expected {kind}: not an LN at {st}')
            ops.append((st + k, name, ins, outs[0]))
        names = {}
        name0, ins0 = ops[0][1], ops[0][2]
        names[ins0[0]], names[ins0[1]] = 'add_a', 'add_b'
        for k, (_, _, ins, o) in enumerate(ops):
            names[o] = OUT_NAMES[k]
        for k, cname in CONST_NAMES.items():
            for t in ops[k][2]:
                if t not in names:
                    names[t] = cname
        for _, kind, ins, o in ops:
            for t in ins[:1] if kind in ('MEAN', 'RSQRT') else ins:
                need.add(t)
            need.add(o)
        lns.append((st, ops, names))

    tinfo = {}
    for _, ops, _ in lns:
        for _, kind, ins, o in ops:
            for t in (ins[:1] if kind in ('MEAN', 'RSQRT') else ins) + [o]:
                if t not in tinfo:
                    tinfo[t] = model.tensor(t)

    # dumped tensors, per invoke
    dumped = {}
    with open(a.dump, 'rb') as f:
        while True:
            raw = f.read(HDR.size)
            if not raw:
                break
            magic, inv, op, t, ty, nd, *rest = HDR.unpack(raw)
            if magic != b'OPDP':
                sys.exit('bad dump record')
            data = f.read(rest[6])
            if t in need:
                dumped.setdefault(inv, {})[t] = data

    ok_all = True
    for inv in sorted(dumped):
        for st, ops, names in lns:
            d = os.path.join(a.outdir, f'{a.case}{inv}', f'ln_op{st:03d}')
            os.makedirs(d, exist_ok=True)
            tens = {}
            for t, nm in names.items():
                info = tinfo[t]
                bs = info['const'] if info['const'] is not None else dumped[inv].get(t)
                if bs is None:
                    sys.exit(f'invoke {inv}: tensor {t} ({nm}) is neither constant nor dumped')
                tens[t] = bs
                hexfile(os.path.join(d, nm + '.hex'), bs)
            report, lines = [], []
            for k, (opi, kind, ins, o) in enumerate(ops):
                used = ins[:1] if kind in ('MEAN', 'RSQRT') else ins
                p = prepare(kind, [tinfo[t] for t in used], tinfo[o])
                got = recompute(kind, p, [tinfo[t] for t in used], tinfo[o]['shape'],
                                [tens[t] for t in used])
                want = s8(tens[o])
                if got is None:
                    check = 'not recomputed'
                else:
                    bad = sum(1 for u, v in zip(got, want) if u != v) + abs(len(got) - len(want))
                    check = 'bit-exact (%d bytes)' % len(want) if bad == 0 else 'MISMATCH %d of %d' % (bad, len(want))
                    ok_all &= bad == 0
                desc = lambda t: dict(name=names[t], tensor=t, shape=tinfo[t]['shape'],
                                      scale=tinfo[t]['scale'], zero_point=tinfo[t]['zero_point'],
                                      const=tinfo[t]['const'] is not None)
                report.append(dict(op=opi, kind=kind, inputs=[desc(t) for t in used],
                                   output=desc(o), params=p, check=check))
                lines.append(f'op {opi} {kind}: ' + ', '.join(names[t] for t in used) +
                             f' -> {names[o]}   [{check}]')
                for t in used + [o]:
                    lines.append('    %-8s t%-4d shape %-14s scale %.9g zp %d%s' % (
                        names[t], t, 'x'.join(map(str, tinfo[t]['shape'])), tinfo[t]['scale'],
                        tinfo[t]['zero_point'], '  (constant)' if tinfo[t]['const'] is not None else ''))
                lines.append('    ' + ' '.join(f'{k2}={v2}' for k2, v2 in p.items() if k2 != 'note'))
                if 'note' in p:
                    lines.append('    ' + p['note'])
            with open(os.path.join(d, 'params.txt'), 'w', newline='\n') as f:
                f.write(f'LayerNorm at op {st}, invoke {inv}\n\n' + '\n'.join(lines) + '\n')
            with open(os.path.join(d, 'params.json'), 'w', newline='\n') as f:
                json.dump(dict(ln_start_op=st, invoke=inv, ops=report), f, indent=1)
            print(f'{a.case}{inv} ln_op{st:03d}: ' +
                  ', '.join(f'{r["kind"]}@{r["op"]} {r["check"].split(" ")[0]}' for r in report))
    print('ALL RECOMPUTED OPS BIT-EXACT' if ok_all else 'SOME OPS MISMATCH')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
