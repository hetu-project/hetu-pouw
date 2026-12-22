"""Single-GPU E4M3FN preparation benchmark. python r37/scale37.py SAMPLEDIR OUTPUT.json
No matrix products are timed. See Hetu-Numerics-v17/core/segments.cpp:137 and
Adaptive Exact Arithmetic, sections on the weight-indexed representation and scales.
"""
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

SHAPES = {"down64": (28, 64, 6144), "ds": (28, 64, 8960), "qw": (24, 64, 4864)}
SCALES = (1, 2, 8)
G = (8, 16, 32, 64)
ARMS = ("1", "2", "8", "frozen")
ROUNDS = 12


def require(test, message):
    if not test:
        raise ValueError(message)


def policy(name, arm):
    # Zero-based inclusive interval frozen before timing. No sample fitting.
    n = SHAPES[name][0]
    if arm != "frozen":
        return [int(arm)] * n
    if name == "down64":
        return [2 if 5 <= i <= 16 else 1 for i in range(n)]
    return [2 if name == "qw" else 1] * n


def decode(c):
    e, m = divmod(c & 127, 8)
    require((e, m) != (15, 7), "nonfinite E4M3FN")
    return (-1 if c & 128 else 1) * (m if e == 0 else (8+m) << (e-1))


def digits(z, left):
    pairs = []
    for d in range(-128, 128):
        a, rem = divmod(z - 239*d, 16)
        b = d-a if left else a-d
        if rem == 0 and -128 <= a <= 127 and -128 <= b <= 127:
            pairs.append((abs(d), a, b, d))
    return min(pairs)[1:]


def make_tables():
    xs, ws = [], []
    codes = [c for c in range(256) if c & 127 != 127]
    for t in SCALES:
        xrow = [(0,)*5] * 256
        for c in codes:
            x = decode(c)
            hi = abs(x) > 30720*t
            lo = x % t != 0
            require(not (hi and lo), "overlapping exceptions")
            u, v, p = digits((0 if hi or lo else x//t)-8, True)
            h, l = x//4096 if hi else 0, x if lo else 0
            require(p == u+v and abs(h) <= 56 and abs(l) <= 60, "X digits")
            require(t*(255*u+239*v+8)+4096*h+l == x, "X reconstruction")
            xrow[c] = u, v, p, h, l
        xs.append(xrow)
    for g in G:
        wrow = [(0,)*4] * 256
        for c in codes:
            w = decode(c)
            f = w if w % g else 0
            a, b, d = digits((w-f)//g, False)
            require(d == a-b and g*(255*a-239*b)+f == w, "W reconstruction")
            wrow[c] = a, b, d, f
        ws.append(wrow)
    tested = 0
    for t, xr in zip(SCALES, xs):
        for g, wr in zip(G, ws):
            for i in codes:
                x = decode(i)
                u, v, p, h, l = xr[i]
                for j in codes:
                    w = decode(j)
                    a, b, d, f = wr[j]
                    prod = t*g*(4080*u*a+3824*v*b+60945*p*d)
                    prod += (8*t+4096*h+l)*(w-f) + x*f
                    require(prod == x*w, "scalar product identity")
                    tested += 1
    return xs, ws, tested


def read(root, name, side, hashes):
    n, m, k = SHAPES[name]
    path = root / f"{name}_{side}.fp8"
    raw = bytearray(path.read_bytes())
    require(len(raw) == n*m*k and 127 not in raw and 255 not in raw, path.name)
    hashes[path.name] = hashlib.sha256(raw).hexdigest()
    return raw


def weights(w, ws, values):
    # Untimed per-channel scale selection. First minimum wins.
    table = torch.tensor(ws, device=w.device, dtype=torch.int32)
    cost = (table[:,:,2] != 0).int() + 32*(table[:,:,3] != 0).int()
    index = w.long()
    scores = torch.stack([row[index].sum(-1) for row in cost], -1)
    best = scores.argmin(-1)
    g = torch.tensor(G, device=w.device, dtype=torch.int32)[best]
    a, b, d, f = table[best.unsqueeze(-1), index].unbind(-1)
    restored = g.unsqueeze(-1)*(255*a-239*b)+f
    require(torch.equal(restored, values[index]) and torch.equal(a-b, d), "W device check")
    return {"channels_by_g": {str(scale): int((best == j).sum().item()) for j, scale in enumerate(G)},
            "nonzero_D": int(d.count_nonzero().item()), "nonzero_F": int(f.count_nonzero().item())}


def prepare(x, lut, offsets, compact):
    # Identical batched dispatch for every arm, including layer-specific LUT offsets.
    packed = lut[x.long()+offsets].permute(3,0,1,2).contiguous()
    groups = packed[3:].reshape(2, x.shape[0], -1, 4)
    flags = groups != 0
    active = flags.any(-1)
    elements = flags.sum((2,3), dtype=torch.int32)
    visits = active.sum(-1, dtype=torch.int32)
    if compact:
        # Global index encodes high/low plane, layer, row and aligned quartet.
        # nonzero can synchronize; keep its cost in this separate arm.
        idx = torch.nonzero(active.reshape(-1), as_tuple=True)[0]
        payload = groups.reshape(-1, 4).index_select(0, idx)
        return packed, elements, visits, idx, payload
    return packed, elements, visits


def verify(x, values, tlist, out):
    t = torch.tensor(tlist, device=x.device, dtype=torch.int32)[:,None,None]
    target = values[x.long()]
    u, v, p, hi, lo = out[0].int().unbind(0)
    require(torch.equal(t*(255*u+239*v+8)+4096*hi+lo, target), "device X reconstruction")
    require(torch.equal(p, u+v), "device p")
    masks = torch.stack((target.abs() > 30720*t, target.remainder(t) != 0))
    require(torch.equal(masks, out[0][3:] != 0), "exception classification")
    n = x.shape[0]
    elems = masks.sum((2,3), dtype=torch.int32)
    visits = masks.int().reshape(2,n,-1,4).amax(-1).sum(-1, dtype=torch.int32)
    require(torch.equal(elems, out[1]) and torch.equal(visits, out[2]), "counts")
    if len(out) == 5:
        rows = out[0][3:].reshape(-1,4)
        restored = torch.zeros_like(rows).index_copy_(0, out[3], out[4])
        require(torch.equal(rows, restored) and out[3].numel() == int(visits.sum().item()), "list scatter")
    return {"scale": tlist, "high": elems[0].tolist(), "low": elems[1].tolist(),
            "high_groups": visits[0].tolist(), "low_groups": visits[1].tolist(),
            "exception_count": int(elems.sum().item()), "group_count": int(visits.sum().item())}


def bench(name, x, lut, values, compact, expected):
    plans = {a: policy(name, a) for a in ARMS}
    offsets = {a: torch.tensor([256*SCALES.index(t) for t in plan],
                               device=x.device, dtype=torch.long)[:,None,None]
               for a, plan in plans.items()}
    for a in ARMS:
        result = verify(x, values, plans[a], prepare(x, lut, offsets[a], compact))
        require(expected.setdefault(a, result) == result, "inconsistent counts")
    for _ in range(3):
        for a in ARMS:
            prepare(x, lut, offsets[a], compact)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    end.record()
    torch.cuda.synchronize()
    rows = []
    rng = random.Random(3737)
    for r in range(ROUNDS):
        if r % 4 == 0:
            order = list(ARMS)
            rng.shuffle(order)
        for pos, a in enumerate(order):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            begin.record()
            output = prepare(x, lut, offsets[a], compact)
            end.record()
            end.synchronize()
            elapsed = (time.perf_counter_ns()-start)/1e6
            rows.append({"round": r, "position": pos, "arm": a,
                         "event_ms": begin.elapsed_time(end), "wall_ms": elapsed})
            del output
        order = order[1:] + order[:1]
    return rows


def main():
    global torch
    import torch
    if len(sys.argv) != 3:
        raise SystemExit("python r37/scale37.py SAMPLEDIR OUTPUT.json")
    root, dest = map(Path, sys.argv[1:])
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    xs, ws, tested = make_tables()
    device = "cuda:0"
    info = {"scope": "Batched activation digit packing + two exception counts. pack_list adds quartet "
                     "compaction; includes nonzero sync. No dot products, inference, energy or end-to-end time.",
            "excluded": "I/O, transfers, weight checks, static LUT/plan construction, validation",
            "timing": "ms per sweep of all layers per model, device-resident uint8 input, eager PyTorch; "
                      "12 balanced rotations after validation and three warmups. Wall includes end synchronization.",
            "source": "v17/core/segments.cpp:137 zero-based; down64 5..16 => 2, else 1; ds 1; qw 2",
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "scalar_identity_cases": tested, "sha256": {}, "models": {}}
    lut = torch.tensor(xs, device=device, dtype=torch.int8).reshape(-1,5)
    values = torch.tensor([decode(i) if i & 127 != 127 else 0 for i in range(256)],
                          device=device, dtype=torch.int32)
    modes = ("pack_count", "pack_list")
    for name, shape in SHAPES.items():
        model = info["models"][name] = {"shape": shape, "counts": {}}
        def load(side):
            raw = read(root, name, side, info["sha256"])
            return torch.frombuffer(raw, dtype=torch.uint8).view(shape).to(device)
        model["weights"] = weights(load("W"), ws, values)
        x = load("X")
        for mode in modes:
            model[mode] = bench(name, x, lut, values, mode == "pack_list", model["counts"])
        print(name, {a: model["counts"][a]["group_count"] for a in ARMS}, flush=True)
    info["median_ms"] = {}
    for mode in modes:
        for metric in ("event_ms", "wall_ms"):
            med = {name: {a: median(row[metric] for row in meta[mode] if row["arm"] == a)
                          for a in ARMS} for name, meta in info["models"].items()}
            sums = {a: sum(v[a] for v in med.values()) for a in ARMS}
            best = min(sums[a] for a in ARMS[:-1])
            info["median_ms"][mode+"_"+metric] = {"by_model": med, "sum_of_model_medians": sums,
                "frozen_saved_pct_vs_best_global_fixed": 100*(1-sums["frozen"]/best)}
    dest.write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print(json.dumps(info["median_ms"], indent=2))


if __name__ == "__main__":
    main()
