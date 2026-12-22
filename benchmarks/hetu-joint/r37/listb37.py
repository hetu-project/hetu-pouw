"""python r37/listb37.py SAMPLEDIR OUTPUT.json  (PyTorch CUDA + Triton)

Exact S on archived E4M3FN codes. Compare the third product only, keeping
the activation and weight residual paths identical. We reserve K slots/row
for variable-length records but visit only the actual lengths (masked tails).
No model, external scales, destination rounding or data transfer in timing.
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
import triton
import triton.language as tl


def lut_rows(is_w, scale):
    for b in range(256):
        if b & 127 == 127:  # rejected before launch
            yield (0,)*6
            continue
        e, m = divmod(b & 127, 8)
        x = (-1 if b & 128 else 1) * (m if not e else (8+m) << (e-1))
        retained = x if x % scale == 0 and (is_w or abs(x) <= 30720*scale) else 0
        z = retained//scale - (0 if is_w else 8)
        candidates = []
        for d in range(-128, 128):
            u, r = divmod(z-239*d, 16)
            v = u-d if is_w else d-u
            if r == 0 and -128 <= u <= 127 and -128 <= v <= 127:
                candidates.append((abs(d), u, v, d))
        _, u, v, d = min(candidates)
        assert 255*u + (-239 if is_w else 239)*v == z
        residual = x - retained
        yield (u, v, d, retained if is_w else x, residual,
               int(d != 0) + 32*int(residual != 0))


def tables(weight):
    data = [list(lut_rows(weight, scale)) for scale in
            ((8, 16, 32, 64) if weight else (1, 2, 4, 8))]
    return torch.tensor(data, dtype=torch.int32, device="cuda").transpose(1, 2).contiguous()


@triton.jit
def _compact(k, value, row, I, V, Length, K: tl.constexpr):
    nz = (value != 0) & (k < K)
    pos = tl.cumsum(nz.to(tl.int32), axis=0)
    tl.store(I + row*K + pos-1, k, mask=nz)
    tl.store(V + row*K + pos-1, value, mask=nz)
    tl.store(Length + row, tl.sum(nz.to(tl.int32), axis=0))


@triton.jit
def _pack(Raw, Lut, U, V, D, Main, RI, RV, RN, DI, DV, DN, G, Bias,
          K: tl.constexpr, BLOCK: tl.constexpr, WEIGHT: tl.constexpr, LIST: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    addr = row*K + k
    ok = k < K
    b = tl.load(Raw + addr, ok, 0).to(tl.int32)
    if WEIGHT:
        # Lower two bits break ties in favor of the smaller g.
        best = tl.sum(tl.load(Lut + 5*256 + b, ok, 0), axis=0)*4
        for l in tl.static_range(1, 4):
            cost = tl.sum(tl.load(Lut + (l*6+5)*256 + b, ok, 0), axis=0)
            best = tl.minimum(best, cost*4+l)
        sel = best & 3
        tl.store(G + row, 8 << sel)
        b = b + sel*(6*256)
    u = tl.load(Lut + b)
    v = tl.load(Lut + 256 + b)
    d = tl.load(Lut + 512 + b)
    main = tl.load(Lut + 768 + b, ok, 0)
    res = tl.load(Lut + 1024 + b, ok, 0)
    tl.store(U + addr, u, ok)
    tl.store(V + addr, v, ok)
    tl.store(Main + addr, main, ok)
    if WEIGHT:
        tl.store(Bias + row, 8 * tl.sum(main.to(tl.int64), axis=0))
    if WEIGHT and LIST:
        _compact(k, d, row, DI, DV, DN, K)
    else:
        tl.store(D + addr, d, ok)
    # e entries (high and low combined) or F entries. Always include both paths.
    _compact(k, res, row, RI, RV, RN, K)


@triton.jit
def _indexed(I, V, Len, DenseT, Out, K: tl.constexpr, N: tl.constexpr,
             WIDE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    col = tl.program_id(1)*BN + tl.arange(0, BN)
    count = tl.load(Len + r)
    acc = tl.full((BN,), 0, tl.int64 if WIDE else tl.int32)
    for start in range(0, count, BK):
        q = start + tl.arange(0, BK)
        idx = tl.load(I + r*K + q, q < count, 0).to(tl.int32)
        val = tl.load(V + r*K + q, q < count, 0)
        x = tl.load(DenseT + idx[:, None]*N + col[None, :],
                    mask=q[:, None] < count, other=0)
        if WIDE:
            prod = x.to(tl.int64) * val[:, None].to(tl.int64)
        else:
            prod = x.to(tl.int32) * val[:, None].to(tl.int32)
        acc += tl.sum(prod, axis=0)
    tl.store(Out + r*N + col, acc)


@triton.jit
def _merge(A, B, C, G, Bias, EW, XF, Out, t,
           M: tl.constexpr, N: tl.constexpr, LIST: tl.constexpr):
    p = tl.program_id(0)*256 + tl.arange(0, 256)
    j = p % N
    trans = j*M + p//N
    a = tl.load(A + p).to(tl.int64)
    b = tl.load(B + p).to(tl.int64)
    if LIST:
        c = tl.load(C + trans).to(tl.int64)
    else:
        c = tl.load(C + p).to(tl.int64)
    dots = 4080*a + 3824*b + 60945*c
    core = dots * tl.load(G + j) + tl.load(Bias + j)
    tl.store(Out + p, core*t + tl.load(EW + p) + tl.load(XF + trans))


def buf(shape, dtype):
    return torch.empty(shape, device="cuda", dtype=dtype)


class Pack:
    def __init__(self, raw, weight, indexed):
        self.raw, self.weight, self.indexed = raw, weight, indexed
        n, k = raw.shape
        self.u, self.v = (buf(raw.shape, torch.int8) for _ in range(2))
        self.d = None if weight and indexed else buf(raw.shape, torch.int8)
        self.main = buf(raw.shape, torch.int32)
        self.res = self.records(torch.int32)
        self.ds = self.records(torch.int8) if weight and indexed else (None,)*3
        self.g = buf(n, torch.int32) if weight else None
        self.bias = buf(n, torch.int64) if weight else None

    def records(self, dtype):
        n, k = self.raw.shape
        assert k < 32768
        return buf((n,k), torch.int16), buf((n,k), dtype), buf(n, torch.int32)

    def pack(self, lut):
        n, k = self.raw.shape
        _pack[(n,)](self.raw, lut, self.u, self.v, self.d, self.main,
                    *self.res, *self.ds, self.g, self.bias, k,
                    triton.next_power_of_2(k), self.weight, self.indexed, num_warps=8)
        self.main_t = self.main.T.contiguous()
        if not self.weight and self.indexed:
            self.d_t = self.d.T.contiguous()


def indexed(rec, dense_t, wide):
    k, n = dense_t.shape
    rows = rec[2].numel()
    assert n % 32 == 0
    out = buf((rows, n), torch.int64 if wide else torch.int32)
    _indexed[(rows, n//32)](*rec, dense_t, out, k, n, wide, 32, 32)
    return out


def run(x, w, lx, lw, t, refresh):
    if refresh:
        w.pack(lw)
    x.pack(lx)
    a = torch._int_mm(x.u, w.u.T)
    b = torch._int_mm(x.v, w.v.T)
    c = indexed(w.ds, x.d_t, False) if w.indexed else torch._int_mm(x.d, w.d.T)
    ew = indexed(x.res, w.main_t, True)
    xf = indexed(w.res, x.main_t, True)
    m, n = a.shape
    assert m*n % 256 == 0
    out = buf((m, n), torch.int64)
    _merge[(m*n//256,)](a, b, c, w.g, w.bias, ew, xf, out, t, m, n, w.indexed)
    return out


def read(path, dtype, shape):
    a = torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).reshape(shape)
    if dtype == torch.uint8 and ((a & 127) == 127).any():
        raise ValueError(f"NaN codes in {path}")
    return a.cuda()


def integer_fp8(a):
    # Independent native decoder. All partial sums have |s| <= K*229376**2 < 2**53.
    return a.view(torch.float8_e4m3fn).float().double() * 512


def measure(fn, count):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    stop.record()
    stop.synchronize()
    tic = time.perf_counter()
    start.record()
    for _ in range(count):
        ans = fn()
    stop.record()
    stop.synchronize()
    wall = 1e3*(time.perf_counter()-tic)/count
    return ans, start.elapsed_time(stop)/count, wall


def verify(got, target, label):
    delta = (got-target).abs()
    wrong, worst = torch.count_nonzero(delta).item(), delta.max().item()
    if wrong:
        raise ArithmeticError(f"{label} mismatches={wrong} max_abs={worst}")
    return worst


SCALES = (1, 2, 4, 8)
METHODS = ("dense", "list")
MODES = ("ready", "repack")


def select(group, layer_id, request):
    if request != "adaptive":
        return request
    if group == "out64":
        return 8
    return 2 if 5 <= layer_id <= 16 else 1


def dispatch(group, layer_id, request, x, w, tables_x, lw, mode):
    t = select(group, layer_id, request)
    return run(x, w, tables_x[t], lw, t, mode == "repack")


def layer(group, layer_id, x0, w0, dots, lx, lw, rng, args):
    xref, wref = integer_fp8(x0), integer_fp8(w0)
    gold = (xref @ wref.T).long()
    verify(gold[:, 16::32], dots, "archived dot")
    adaptive = select(group, layer_id, "adaptive")
    setups = {}
    for name in METHODS:
        x, w = Pack(x0, False, name == "list"), Pack(w0, True, name == "list")
        w.pack(lw)
        setups[name] = x, w
    dense, sparse = setups["dense"][1], setups["list"][1]
    verify(sparse.g, dense.g, "weight scale")
    verify(sparse.ds[2], torch.count_nonzero(dense.d, dim=1), "D lengths")
    info = dict(group=group, layer=layer_id, adaptive_t=adaptive,
                M=len(x0), N=len(w0), K=x0.shape[1], outputs=gold.numel(),
                D_nnz=sparse.ds[2].sum().item(), F_nnz=sparse.res[2].sum().item(),
                D_max=sparse.ds[2].max().item(), D_frac=sparse.ds[2].sum().item()/w0.numel(),
                g_counts={g: (sparse.g == g).sum().item() for g in (8,16,32,64)})
    rows, fns = {}, {}
    tables_x = dict(zip(SCALES, lx))
    for t in (*SCALES, "adaptive"):
        for name, (x, w) in setups.items():
            for mode in MODES:
                key = (name, mode, t)
                fn = lambda x=x, w=w, t=t, mode=mode: dispatch(
                    group, layer_id, t, x, w, tables_x, lw, mode)
                fns[key] = fn
                verify(fn(), gold, str(key))
                rows[key] = dict(info, method=name, mode=mode, t=t, resolved_t=select(group, layer_id, t),
                                 e_nnz=x.res[2].sum().item(),
                                 e_frac=x.res[2].sum().item()/x0.numel(),
                                 changed=0, max_abs=0, raw_ms=[], raw_wall_ms=[], order=[])
    order = list(fns)
    for rep in range(args.reps):
        if rep % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        for i, key in enumerate(order):
            y, ms, wall = measure(fns[key], args.inner)
            verify(y, gold, str(key))
            rows[key]["raw_ms"].append(ms)
            rows[key]["raw_wall_ms"].append(wall)
            rows[key]["order"].append(i)
    for row in rows.values():
        row["ms"] = statistics.median(row["raw_ms"])
        row["wall_ms"] = statistics.median(row["raw_wall_ms"])
    return list(rows.values())


def summarize(rows):
    results = []
    for group in sorted({r["group"] for r in rows}) + ["all"]:
        for mode in MODES:
            for t in (*SCALES, "adaptive"):
                s = [r for r in rows if group in ("all", r["group"]) and r["mode"] == mode
                     and r["t"] == t]
                rec = dict(group=group, mode=mode, t=t, layers=len(s)//2)
                for metric in ("ms", "wall_ms"):
                    d, l = [sum(r[metric] for r in s if r["method"] == m) for m in METHODS]
                    rec.update({"dense_"+metric:d, "list_"+metric:l, "list_saved_pct_"+metric:100*(1-l/d)})
                results.append(rec)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--inner", type=int, default=5)
    args = parser.parse_args()
    if min(args.reps, args.inner) < 1:
        parser.error("positive --reps and --inner required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = random.Random(3703)
    lx, lw = tables(False), tables(True)
    rows = []
    meta = dict(version="listb37", device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                cuda=torch.version.cuda, reps=args.reps, inner=args.inner, seed=3703,
                timing="CUDA event ms per call and synchronized host ms. Random order then reverse. "
                       "Activation packing, bias, both sparse repairs and int64 merge included. "
                       "Repack adds W selection/packing. Excludes LUT setup, validation, file I/O and H2D.",
                summary="Sum of per-layer medians. Adaptive is a separately timed arm using the frozen layer policy. "
                        "Includes Python scale dispatch per call. No model execution. Fixed input replay.",
                policy="out64 t=8, down64 t=2 on layers 5..16 inclusive else t=1",
                lists="Per-row indices and values, K capacity, masked loops of 32. e combines both tails.",
                reference="FP64 dot of native decoded FP8 times 512 per side, plus archived i64 subset")
    for group, k in (("out64",2048), ("down64",6144)):
        files = [(j, args.samples/f"{group}_{j}_full.fp8") for j in range(28)]
        if not any(path.exists() for _, path in files):
            continue
        xs = read(args.samples/f"{group}_X.fp8", torch.uint8, (28,64,k))
        ref = read(args.samples/f"{group}_dot.i64", torch.int64, (28,64,64))
        for j, path in files:
            if path.exists():
                w = read(path, torch.uint8, (2048,k))
                rows.extend(layer(group,j,xs[j],w,ref[j],lx,lw,rng,args))
                print(f"{group} layer {j}, all exact, {len(rows)} rows", flush=True)
    if not rows:
        parser.error("No full weight files found")
    results = dict(meta=meta, rows=rows, summary=summarize(rows))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
