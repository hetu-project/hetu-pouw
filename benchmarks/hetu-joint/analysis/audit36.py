"""Offline verification of one final.py run. Standard library only.

    python3 -B analysis/audit36.py raw/K35
    python3 -B analysis/audit36.py raw/K35 --control D --reference E24U4

The JSON keys are arm names. E and T are total GPU joules and summed window
spans in seconds. W is E / (T * world). AI, work, total, slow, energy_saved,
extra_saved and time_saved are percentages. Positive savings favor the arm.
V_request uses the archival ZD32 scale in J/TMAC, not a measured payout.
Only matching recorded layer sets and MAC counts get savings comparisons.
Structural errors abort; numerical disagreements are reported as exact=0.
No seeded order, launcher, model code or reference report is needed.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

J_TMAC = 1.5016619978143415


def require(ok, where):
    if not ok:
        raise ValueError(where)


def nat(x):
    return type(x) is int and x >= 0


def meter(row, where):
    t0, t1, a, b = (row[k] for k in ("start", "end", "em0", "em1"))
    require(all(map(nat, (t0, t1, a, b))) and t1 > t0 and b > a
            and row["s"] == (t1-t0)/1e9 and row["j"] == (b-a)/1000,
            f"{where}: time or energy counters")
    return t0, t1, a, b


def identify(observed, traced, model, length, where):
    """Derive work from the recorded counters; separately reconstruct it from coverage."""
    depth = model["layers"]
    shape = {p["key"]: p["n"] * p["k"] for p in model["layout"]}
    require(set(shape) == set("qogd") and len(model["layout"]) == 4 and depth > 0, "layout")
    if model["alias"] == "d":
        require(depth == 28 and shape == dict(q=4608*3584, o=3584*3584, g=37888*3584, d=3584*18944),
                f"{where}: unexpected model dimensions")
    pairs = {(i, k) for i, k in traced}
    require(len(pairs) == len(traced) and all(nat(i) and i < depth and k in shape for i, k in pairs),
            f"{where}: duplicate or invalid projection")
    require(observed == length * sum(shape[k] for _, k in pairs), f"{where}: MAC vs layer trace")
    coverage = {k: sorted(i for i, name in pairs if name == k) for k in "qogd"}
    if observed == 0:
        return "D", coverage
    # U_n = n QKV and output layers along with all gate/up projections.
    # T_n additionally includes all down projections. Infer from MAC first.
    for down in (False, True):
        base = depth * (shape["g"] + down * shape["d"])
        n, rem = divmod(observed - length*base, length * (shape["q"] + shape["o"]))
        if not rem and 0 <= n <= depth:
            require(coverage["g"] == list(range(depth))
                    and coverage["q"] == coverage["o"] == list(range(n))
                    and coverage["d"] == (list(range(depth)) if down else []),
                    f"{where}: noncanonical layer coverage at {observed} MAC/request")
            return ("T" if down else "U")+str(n), coverage
    return f"MAC_{observed}", coverage


def rank_data(path, rank):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    header = rows[0]
    gpu = header["i"]
    require(header["kind"] == "session" and header["rank"] == rank and nat(gpu)
            and header["nvml"]["index"] == gpu and rows[-1]["kind"] == "complete"
            and rows[-1]["i"] == gpu, f"{path.name}: incomplete or wrong card")
    groups = {kind: [x for x in rows[1:-1] if x["kind"] == kind]
              for kind in ("model", "check", "test", "solo")}
    require(len(groups["model"]) == 1 and sum(map(len, groups.values())) == len(rows)-2,
            f"{path.name}: unexpected records")
    model = groups["model"][0]
    checks = {x["arm"]: x for x in groups["check"]}
    require(checks and len(checks) == len(groups["check"]), f"{path.name}: startup comparisons")
    key, = {x["key"] for x in checks.values()}
    name, length, batch, steps = key.split(".")
    length, batch, steps = int(length), int(batch), int(steps)
    require(name == model["alias"] and length > 0 and batch > 0 and steps == 1, f"{path.name}: shape")
    tests = {}
    for x in groups["test"]:
        a, rnd, iters = x["arm"], x["round"], x["iterations"]
        where = f"GPU {gpu} round {rnd} {a}"
        require(nat(rnd) and a in checks and nat(x["slot"]) and (rnd, a) not in tests,
                f"{where}: unexpected or duplicate arm")
        require(nat(iters) and iters > 0 and x["key"] == key and x["cases"] == batch
                and x["tokens"] == batch*length*iters and x["generated"] == batch*iters,
                f"{where}: request counts")
        c = checks[a]
        require(nat(x["mac"]) and nat(x["calls"]) and x["mac"] == c["mac"]*iters
                and x["calls"] == c["calls"]*iters and x["route_verified"] == iters,
                f"{where}: work or route verification count")
        require(all(nat(x[k]) for k in ("changed", "topdiff", "timed_changed", "correct"))
                and x["correct"] <= batch and x["topdiff"] <= batch
                and math.isfinite(x["maxdiff"]) and x["maxdiff"] >= 0, f"{where}: output statistics")
        tests[rnd, a] = x
    # Reconstruct chronology from absolute counters. File order and arm names
    # are not treated as evidence for the measured route.
    periods = sorted(meter(x, path.name) for x in groups["test"]+groups["solo"])
    require(periods and all(t1 <= t2 and e1 <= e2 for (_, t1, _, e1), (t2, _, e2, _)
                            in zip(periods, periods[1:])), f"{path.name}: overlapping or regressing counters")
    n = 1+max(i for i, _ in tests)
    require(len(tests) == n*len(checks), f"{path.name}: missing windows")
    for rnd in range(n):
        require({tests[rnd, a]["slot"] for a in checks} == set(range(len(checks))),
                f"{path.name}: incomplete slots in round {rnd}")
    iterations, = {x["iterations"] for x in tests.values()}
    routes = {}
    for a, c in checks.items():
        where = f"GPU {gpu} {a}"
        observed, rem = divmod(tests[0, a]["mac"], batch*iterations)
        require(not rem and nat(c["mac"]) and c["calls"] == len(c["traced"])
                and c["logits"] > 0 and c["logits"] % batch == 0
                and len(c["hashes"]) == len(c["top"]) == len(c["choices"]) == len(c["answers"]) == batch
                and c["correct"] == sum(i == j for i, j in zip(c["answers"], c["choices"]))
                and re.fullmatch("[0-9a-f]{64}", c["digest"]), f"{where}: startup record")
        band, coverage = identify(observed, c["traced"], model, length, where)
        routes[a] = (observed, band, coverage)
    return dict(gpu=gpu, world=header["world"], model=model, key=key, batch=batch, iters=iterations,
                rounds=n, checks=checks, tests=tests, routes=routes)


def output_counts(cards, arm, control):
    checks = changes = timed = top = tags = incorrect = 0
    maxdiff = 0.0
    for card in cards:
        c = card["checks"][arm]
        base = card["checks"][control]
        require(c["hashes"] == base["hashes"] and c["answers"] == base["answers"]
                and c["logits"] == base["logits"], f"{arm}: unequal inputs or output dimensions")
        checks += int(any(c[k] != base[k] for k in ("digest", "top", "choices"))
                      or bool(c["topdiff"] or c["changed"] or c["maxdiff"]))
        for rnd in range(card["rounds"]):
            x = card["tests"][rnd, arm]
            changes += x["changed"]
            timed += x["timed_changed"]
            top += x["topdiff"]
            tags += int(x["tags"] != [base["digest"]] or x["tags"] != [c["digest"]])
            incorrect += int(x["correct"] != base["correct"])
            maxdiff = max(maxdiff, x["maxdiff"])
    exact = not any((checks, changes, timed, top, tags, incorrect, maxdiff))
    return dict(exact=int(exact), changed=changes, timed_changed=timed, topdiff=top,
                warm_mismatch=checks, tag_mismatch=tags, correct_mismatch=incorrect, maxdiff=maxdiff)


def compare(row, base, ref):
    if (row["MAC_request"] != ref["MAC_request"] or row["coverage"] != ref["coverage"]
            or not row["exact"] or not ref["exact"] or not base["exact"]):
        return None
    delta = ref["J_request"] - row["J_request"]
    extra = ref["J_request"] - base["J_request"]
    return dict(delta=delta, energy_saved=100*delta/ref["J_request"],
                extra_saved=100*delta/extra if extra > 0 else None,
                time_saved=100*(1-row["T"]/ref["T"]))


def audit(folder, control=None, reference=None):
    p = Path(folder)
    require((p/"pass").read_text().strip() == "complete", "incomplete run")
    files = sorted(p.glob("r[0-9]*.jsonl"), key=lambda f: int(f.stem[1:]))
    require(files and [f.name for f in files] == [f"r{i}.jsonl" for i in range(len(files))], "rank files")
    cards = [rank_data(f, i) for i, f in enumerate(files)]
    first = cards[0]
    indices = [c["gpu"] for c in cards]
    world, batch, iters, n = len(cards), first["batch"], first["iters"], first["rounds"]
    require(len(set(indices)) == world == first["world"] and all(
        c[k] == first[k] for c in cards for k in ("world", "model", "key", "iters", "rounds", "routes")),
        "ranks disagree on GPU list, shape, MAC, layer coverage, rounds or iterations")
    routes = first["routes"]
    if (p/"args.json").exists():
        args = json.loads((p/"args.json").read_text())
        require(indices == args["indices"] and set(args["modes"]) == set(routes), "run metadata disagreement")
    block = p/(first["key"]+".iters")
    require(not block.exists() or int(block.read_text()) == iters, "block length")
    if control is None:
        controls = [a for a, (mac, _, _) in routes.items() if mac == 0]
        control = "D" if "D" in controls else controls[0] if len(controls) == 1 else None
    require(control in routes and not routes[control][0], "specify a zero-work --control")
    if reference is None:
        reference = next((a for a in ("U4", "E24U4") if a in routes and routes[a][0]), None)
    require(reference is None or reference in routes, "unknown --reference")
    result = {}
    for a, (mac, band, coverage) in routes.items():
        energy = duration = requests = work = 0
        for rnd in range(n):
            group = [c["tests"][rnd, a] for c in cards]
            require(len({x["slot"] for x in group}) == 1 and
                    max(x["start"] for x in group) < min(x["end"] for x in group),
                    f"{a} round {rnd}: unpaired cards")
            duration += max(x["end"] for x in group) - min(x["start"] for x in group)
            energy += sum(x["em1"] - x["em0"] for x in group)
            requests += sum(x["generated"] for x in group)
            work += sum(x["mac"] for x in group)
        require(requests == world*batch*iters*n and work == mac*requests, f"{a}: totals")
        result[a] = dict(band=band, coverage=coverage, world=world, iters=iters, rounds=n,
                         E=energy/1000, T=duration/1e9, requests=requests, J_request=energy/(1000*requests),
                         W=energy*1e6/(duration*world), ms=duration/(n*iters*1e6), mac=work,
                         MAC_request=mac, V_request=mac*J_TMAC*1e-12, **output_counts(cards, a, control))
    base = result[control]
    for row in result.values():
        b, e, v = base["J_request"], row["J_request"], row["V_request"]
        row.update(control=control, reference=reference, B=b, extra=e-b,
                   AI=100*b/e, work=100*v/e, total=100*(b+v)/e, slow=100*(row["T"]/base["T"]-1))
        row["comparisons"] = {a: compare(row, base, result[a]) for a in dict.fromkeys(
            ("U4", "E24U4", reference)) if a in result}
        comparison = row["comparisons"].get(reference)
        for k in ("delta", "energy_saved", "extra_saved", "time_saved"):
            row[k] = comparison[k] if comparison else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--control")
    parser.add_argument("--reference")
    options = parser.parse_args()
    try:
        print(json.dumps(audit(options.folder, options.control, options.reference), allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError) as exc:
        sys.exit(f"INVALID {options.folder}: {exc}")
