"""Recompute Paper 03 device tables. Run from a directory containing raw/{G37,F37}.
Only the four JSON logs are needed. Timings are medians of raw observations,
summed across layers, groups or models as indicated. Cached results are checks,
never inputs to aggregation. Error counts describe recorded device checks.
No individual tensors are in these logs, so they cannot prove equality afresh.
"""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from statistics import median


def read(name):
    with (Path("raw") / (name + ".json")).open(encoding="utf-8") as src:
        return json.load(src)


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-12), (x, y)


def mid(values, n, cached=None):
    xs = list(values)
    assert len(xs) == n and all(0 < x < math.inf for x in xs)
    m = median(xs)
    if cached is not None:
        close(m, cached)
    return m


def saved(test, control):
    return 100 * (1 - test / control)


def fp8(doc):
    regimes = ("prepacked", "packX", "packXW")
    methods = ("fixed", "three", "five")
    arms = {a+"_"+b for a,b in product(methods, regimes)}
    rows = doc["cases"]
    expected = {(name,j,k) for name,n,k in (("qw",24,4864),("ds",28,8960))
                for j in range(n)}
    assert len(rows) == len(expected) and expected == {(r["tag"],r["layer"],r["K"]) for r in rows}
    assert doc["cuda_graphs"] and doc["unit"] == "microseconds"
    assert (doc["rounds"],doc["iterations"]) == (11,40)
    stress = doc["stress"]
    assert (stress["tag"],stress["K"]) == ("stress",512)
    for r in rows+[stress]:
        n = 2 if r is stress else doc["rounds"]
        assert r["M"] == r["N"] == 64 and r["checks_per_output"] == 4096
        assert len(r["order"]) == n and set(r["arms"]) == arms
        assert all(sorted(order) == sorted(arms) for order in r["order"])
        assert 0 <= r["unrepaired_errors"] <= r["checks_per_output"]
        for side in ("x","w"):
            assert sum(r[side+"_shift_hist"]) == 64
            assert 0 <= r[side+"_exceptions"] <= r["fixed_"+side+"_exceptions"]
        for f in ("","fixed_"):
            close(100*(r[f+"x_exceptions"]+r[f+"w_exceptions"])/(64*r["K"]),r[f+"visit_pct"])
        r["times"] = {}
        for key, arm in r["arms"].items():
            assert arm["mismatches"] == 0
            r["times"][key] = mid(arm["us"],n,arm["median_us"])/1000
    assert doc["all_equal"]
    print("\nG37/fp   ms, sum of layer medians, separate stress test")
    print("group   regime        fixed       three        five    vs5_pct  vsFixed_pct wins_vs5")
    for group in ("qw","ds","all","stress"):
        subset = [stress] if group=="stress" else [r for r in rows if group in ("all",r["tag"])]
        for regime in regimes:
            def arm(method):
                return [r["times"][method+"_"+regime] for r in subset]
            fixed, three, five = (sum(arm(a)) for a in methods)
            wins = sum(x < y for x,y in zip(arm("three"),arm("five")))
            print(f"{group:7} {regime:10} {fixed:10.6f} {three:11.6f} {five:11.6f} "
                  f"{saved(three,five):9.4f} {saved(three,fixed):11.4f} {wins}/{len(subset)}")
        dots = sum(r["M"]*r["N"] for r in subset)
        sites = sum(r["M"]*r["N"]*r["K"] for r in subset)
        wrong = sum(r["unrepaired_errors"] for r in subset)
        visits = [sum(r[f+"x_exceptions"]*r["N"] + r[f+"w_exceptions"]*r["M"]
                      for r in subset) for f in ("","fixed_")]
        print(f"  errors before {wrong}/{dots}, after 0 in each of 9 arms. "
              f"Loop visits adaptive/fixed {visits[0]}/{visits[1]} over {sites} sites "
              f"({100*visits[0]/sites:.5f}% / {100*visits[1]/sites:.5f}%)")


def sparse(doc):
    groups = doc["groups"]
    names = {"qw","ds","q3","hold","q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj"}
    assert len(groups) == len(names) and {g["name"] for g in groups} == names
    routes = ("scan","tile4","gray4","coord")
    totals = Counter()
    assert doc["reps"] == 7
    for g in groups:
        n,k,l = g["n"],g["k"],g["layers"]
        assert g["dots"] == l*n*n and g["sites"] == g["dots"]*k
        assert set(g["errors"]) == {m+suffix for m,suffix in product(routes,("","_inclusive","_after"))}
        assert all(v == 0 for v in g["errors"].values())
        for order in ("original","gray"):
            x = g[order]
            assert x["tiles"]*256 == g["sites"]
            assert len(x["per_layer"]) == l and sum(x["per_layer"]) == x["active"]
            assert 0 <= x["active"] <= x["incl_add"] <= x["tiles"]
        assert g["original"]["coord_incl_add"] == g["gray"]["coord_incl_add"]
        totals.update({key:g[key] for key in ("dots","sites","layers","uncorrected_wrong")})
        totals.update(g["counts"])
        totals.update(tiles=g["original"]["tiles"],active=g["original"]["active"],
                      gray=g["gray"]["active"],coords=g["original"]["coord_incl_add"])
        for block in [g["common"],*g["timing"].values()]:
            for obs in block.values():
                obs["raw_mid"] = mid(obs["gpu_ms"],doc["reps"],obs["ms"])
                obs["host_mid"] = mid(obs["wall_ms"],doc["reps"])
    assert doc["passed"]
    for key in totals:
        if key != "coords":
            assert totals[key] == doc["totals"][key], key
    events = sum(totals[k] for k in ("AU","cv","fallback"))
    print("\nF37/sparse   ms, sum of 10 group medians, excluding packing and both common products")
    print(f"{totals['layers']} slices, errors before {totals['uncorrected_wrong']}/{totals['dots']}, "
          f"after 0 for each route. Extra products {events}/{totals['sites']} "
          f"({100*events/totals['sites']:.6f}%), separate odd additions {totals['odd_add']}")
    for k in ("active","gray","coords"):
        den = totals["tiles"] * (4 if k == "coords" else 1)
        print(f"{k} {totals[k]}/{den} = {100*totals[k]/den:.6f}%")
    print("route   repair_only   inclusive    wall_incl   saved_vs_scan_pct   wins")
    base = [g["timing"]["scan"]["inclusive"]["raw_mid"] for g in groups]
    for route in routes:
        data = [g["timing"][route] for g in groups]
        inc = [r["inclusive"]["raw_mid"] for r in data]
        repair = sum(r["repair"]["raw_mid"] for r in data)
        wall = sum(r["inclusive"]["host_mid"] for r in data)
        close(sum(inc),doc["totals"]["inclusive_ms_sum_of_medians"][route])
        winners = [g["name"] for g,a,b in zip(groups,inc,base) if a < b]
        print(f"{route:7} {repair:11.6f} {sum(inc):11.6f} {wall:12.6f} "
              f"{saved(sum(inc),sum(base)):18.5f}   {len(winners)}/10 {' '.join(winners)}")


def scale(doc):
    plans = ("1","2","8","frozen")
    models = doc["models"]
    assert set(models) == {"down64","ds","qw"}
    assert doc["scalar_identity_cases"] == 254*254*3*4
    print("\nF37/scale   activation packing only, no dot products. Logged scalar cases",doc["scalar_identity_cases"])
    print("model    plan     exceptions     quartet_visits")
    exceptions, quartets = Counter(), Counter()
    for name, model in models.items():
        layers, n, k = model["shape"]
        assert layers == (24 if name=="qw" else 28) and n == 64
        assert sum(model["weights"]["channels_by_g"].values()) == n*layers
        counts = model["counts"]
        for a in plans:
            r = counts[a]
            for field in ("scale","high","low","high_groups","low_groups"):
                assert len(r[field]) == layers
            for j,t in enumerate(r["scale"]):
                expected = 2 if name=="qw" or (name=="down64" and 5<=j<=16) else 1
                assert t == (expected if a=="frozen" else int(a))
                for tail in ("high","low"):
                    num, groups = r[tail][j],r[tail+"_groups"][j]
                    assert 0 <= groups <= num <= 4*groups <= n*k
                    for f in (tail,tail+"_groups"):
                        assert r[f][j] == counts[str(t)][f][j]
            elems = sum(r["high"]+r["low"])
            visits = sum(r["high_groups"]+r["low_groups"])
            assert (elems,visits) == (r["exception_count"],r["group_count"])
            exceptions[a] += elems
            quartets[a] += visits
            print(f"{name:9}{a:7} {elems:12} {visits:17}")
    for a in plans:
        print(f"{'all':9}{a:7} {exceptions[a]:12} {quartets[a]:17}")
    print(f"Frozen vs lowest fixed quartet count saves "
          f"{saved(quartets['frozen'], min(quartets[a] for a in plans[:-1])):.5f}% visits")
    print("ms, sum of model medians     t1        t2        t8    frozen  saved_vs_best_fixed_pct")
    for phase, metric in product(("pack_count","pack_list"),("event_ms","wall_ms")):
        key = phase+"_"+metric
        cache = doc["median_ms"][key]
        summed = Counter()
        for name, model in models.items():
            raw = model[phase]
            assert sorted((r["round"],r["arm"]) for r in raw) == sorted(product(range(12),plans))
            assert sorted((r["round"],r["position"]) for r in raw) == list(product(range(12),range(4)))
            for a in plans:
                seq = [r for r in raw if r["arm"]==a]
                assert sorted(r["position"] for r in seq) == sorted(list(range(4))*3)
                summed[a] += mid((r[metric] for r in seq),12,cache["by_model"][name][a])
        for a in plans:
            close(summed[a],cache["sum_of_model_medians"][a])
        pct = saved(summed["frozen"],min(summed[a] for a in plans[:-1]))
        close(pct,cache["frozen_saved_pct_vs_best_global_fixed"])
        print(f"{key:22}",*(f"{summed[a]:9.6f}" for a in plans),f"{pct:12.6f}")


def lists(doc):
    meta = doc["meta"]
    assert (meta["version"],meta["reps"],meta["inner"]) == ("listb37",8,5)
    groups = ("down64","out64")
    layers = (0,14,27)
    methods = ("dense","list")
    modes = ("ready","repack")
    plans = (1,2,4,8,"adaptive")
    rows, sums = {}, Counter()
    for r in doc["rows"]:
        group, layer, method, mode, t = (r[f] for f in ("group","layer","method","mode","t"))
        key = (group,layer,method,mode,t)
        assert key not in rows
        rows[key] = r
        assert r["changed"] == r["max_abs"] == 0
        assert r["outputs"] == r["M"]*r["N"] == 64*2048
        assert r["K"] == (6144 if group=="down64" else 2048)
        choice = 8 if group=="out64" else 2 if layer==14 else 1
        assert r["adaptive_t"] == choice and r["resolved_t"] == (choice if t=="adaptive" else t)
        close(r["D_nnz"]/(r["K"]*r["N"]),r["D_frac"])
        close(r["e_nnz"]/(r["K"]*r["M"]),r["e_frac"])
        assert sum(r["g_counts"].values()) == r["N"]
        assert len(r["order"]) == 8
        for metric in ("ms","wall_ms"):
            val = mid(r["raw_"+metric],8,r[metric])
            for g in (group,"all"):
                sums[g,mode,t,method,metric] += val
    assert set(rows) == set(product(groups,layers,methods,modes,plans))
    print("\nG37/listb   six full matrices, independently timed adaptive dispatch")
    print("matrix   layer   D_nnz   D_pct  F_nnz   e_nnz for 1,2,4,8,adaptive")
    for g,j in product(groups,layers):
        block = [rows[g,j,m,mode,t] for m,mode,t in product(methods,modes,plans)]
        sequences = list(zip(*(r["order"] for r in block)))
        for seq in sequences:
            assert sorted(seq) == list(range(20))
        for a,b in zip(sequences[::2], sequences[1::2]):
            assert all(i+j2==19 for i,j2 in zip(a,b))
        r = block[0]
        for x in block:
            assert (x["D_nnz"],x["F_nnz"]) == (r["D_nnz"],r["F_nnz"])
            assert x["e_nnz"] == rows[g,j,"dense","ready",x["resolved_t"]]["e_nnz"]
        print(f"{g:8} {j:4} {r['D_nnz']:9} {100*r['D_frac']:7.3f} {r['F_nnz']:5}",
              *(rows[g,j,"dense","ready",t]["e_nnz"] for t in plans))
    matrices = [rows[g,j,"dense","ready",1] for g,j in product(groups,layers)]
    distinct = sum(r["outputs"] for r in matrices)
    d_count = sum(r["D_nnz"] for r in matrices)
    d_size = sum(r["N"]*r["K"] for r in matrices)
    print(f"Nonzero D {d_count}/{d_size} = {100*d_count/d_size:.6f}% before tail masking")
    print(f"0 errors on {distinct} output positions per arm, {len(rows)} layer-arm records.")
    cached = {(r["group"],r["mode"],r["t"]):r for r in doc["summary"]}
    assert len(cached) == len(doc["summary"]) == 30
    print("group   mode    plan       dense_ms   list_ms    dense_wall  list_wall  list_saved_pct")
    for g,mode,t in product((*groups,"all"),modes,plans):
        values = []
        for metric in ("ms","wall_ms"):
            a,b = [sums[g,mode,t,m,metric] for m in methods]
            rec = cached[g,mode,t]
            for k,v in (("dense_",a),("list_",b),("list_saved_pct_",saved(b,a))):
                close(v,rec[k+metric])
            values += [a,b]
        print(f"{g:8}{mode:8}{str(t):9}",*(f"{v:10.6f}" for v in values),f"{saved(values[1],values[0]):13.4f}")
    for method in methods:
        for mode in modes:
            best = min((sums["all",mode,t,method,"ms"],t) for t in plans[:-1])
            ad = sums["all",mode,"adaptive",method,"ms"]
            print(f"{method} {mode} adaptive vs best global fixed (t={best[1]}) saves {saved(ad,best[0]):.5f}%")
        ready,repack = [sums["all",mode,"adaptive",method,"ms"] for mode in modes]
        print(f"{method} adaptive ready vs repack saves {saved(ready,repack):.5f}%")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so all checks execute.")
    fp8(read("G37/fp"))
    sparse(read("F37/sparse"))
    scale(read("F37/scale"))
    lists(read("G37/listb"))
    print("\nAll recorded checks and recomputed table entries agree.")
