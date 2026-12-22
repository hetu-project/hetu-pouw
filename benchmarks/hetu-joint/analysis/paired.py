"""Offline paired energy checks for paper 05. Run with cwd containing raw/.
No report tables, external packages, accelerator access or output files required.
"""
import json
from fractions import Fraction
from math import comb
from pathlib import Path

# candidate A versus reference B, number of cards, paired rounds, passes per arm
PLAN = {
    "K37": ("MM8T4", "XM8T4", 2, 8, 3),
    "R37": ("MM8T4", "XM8T4", 1, 6, 3),
    "L36": ("XM8T4", "E24U4", 3, 8, 5),
    "P36": ("XM8T4", "E24U4", 1, 4, 2),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def paired_mj(name, a, b, cards, n, passes):
    root = Path("raw", name)
    args = json.loads((root / "args.json").read_text())
    files = sorted(root.glob("r[0-9]*.jsonl"))
    check(args["run"] == name and not args["pilot"] and args["pool"] == 1, name)
    check(len(files) == len(set(args["indices"])) == cards and (root / "pass").exists(), name)
    keep = ("D", b, a)
    result = [[0, 0, 0] for _ in range(n)]
    slots = {}
    excluded = 0
    for rank, path in enumerate(files):
        logs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        check(logs[0]["kind"] == "session" and logs[-1]["kind"] == "complete", path)
        check(logs[0]["rank"] == rank and logs[0]["i"] == args["indices"][rank], path)
        windows = {}
        for x in logs:
            if x["kind"] != "test":
                continue
            pair = (x["round"], x["arm"])
            check(pair not in windows, (path, pair))
            windows[pair] = x
            if x["arm"] == "ZM8T4":
                excluded += int(x["changed"] > 0)
        check(set(windows) == {(i,k) for i in range(n) for k in args["modes"]}, path)
        for i in range(n):
            d, ref, trial = chunk = [windows[i,k] for k in keep]
            check(d["mac"] == 0 and (trial["mac"] == ref["mac"] if name.endswith("37")
                                    else trial["mac"] > ref["mac"]), (path, i, "work"))
            for j, x in enumerate(chunk):
                label = (name, i, x["arm"])
                check(slots.setdefault(label, x["slot"]) == x["slot"], label)
                check(x["key"] == "d.512.128.1" and x["cases"] == 128 and
                      x["iterations"] == passes == x["route_verified"] and
                      x["tokens"] == passes*128*512 and x["generated"] == passes*128, label)
                check(x["tags"] == d["tags"] and x["changed"] == x["topdiff"] ==
                      x["timed_changed"] == 0, label)
                mj = x["em1"] - x["em0"]
                check(isinstance(mj, int) and mj > 0 and abs(x["j"]*1000-mj) < 1e-5, label)
                result[i][j] += mj
    if name == "P36":
        print(f"  ZM8T4 excluded from the contrast: {excluded}/{n} windows differ from D.")
    return result


def sign_test(wins, losses):
    """Two-sided exact sign test under independent fair signs, ties omitted."""
    n = wins + losses
    if n == 0:
        return None
    tail = sum(comb(n, k) for k in range(min(wins, losses)+1))
    return min(Fraction(1), Fraction(2*tail, 2**n))


def saving(d, b, a, incremental):
    denominator = b-d if incremental else b
    check(denominator > 0, "nonpositive reference energy")
    return Fraction(b-a, denominator)


def pct(x):
    return f"{float(100*x):+.6f}%"


def report(name, a, b, cards, n, passes):
    print(f"\n{name}: A={a} vs B={b}, {cards} GPU(s), {n} rounds, {passes} passes/window")
    rounds = paired_mj(name, a, b, cards, n, passes)
    print("  round   D_J          B_J          A_J       B-A_J      total       incremental")
    for i, (d, ref, trial) in enumerate(rounds):
        check(ref > d and trial > d, (name, i, "increment"))
        print(f"  {i:>3} {d/1000:12.3f} {ref/1000:12.3f} {trial/1000:12.3f} "
              f"{(ref-trial)/1000:+10.3f} {pct(saving(d,ref,trial,False)):>12} "
              f"{pct(saving(d,ref,trial,True)):>13}")
    sums = tuple(map(sum, zip(*rounds)))
    d, ref, trial = sums
    count = n*cards*passes*128
    print(f"  requests/arm={count}, summed J  D={d/1000:.3f} B={ref/1000:.3f} "
          f"A={trial/1000:.3f} B-D={(ref-d)/1000:.3f} A-D={(trial-d)/1000:.3f} "
          f"B-A={(ref-trial)/1000:+.3f}, saved/request={(ref-trial)/(1000*count):+.8f} J")
    for inc in (False, True):
        estimates = [saving(*row, inc) for row in rounds]
        loo = [saving(*(x-y for x, y in zip(sums, row)), inc) for row in rounds]
        print(f"  {'incremental' if inc else 'total'} ratio of sums={pct(saving(*sums,inc))}, "
              f"round range=[{pct(min(estimates))}, {pct(max(estimates))}], "
              f"drop one round=[{pct(min(loo))}, {pct(max(loo))}]")
    wins = sum(b0>a0 for _,b0,a0 in rounds)
    losses = sum(b0<a0 for _,b0,a0 in rounds)
    p = sign_test(wins, losses)
    print(f"  less/more/tied={wins}/{losses}/{n-wins-losses}, two-sided exact sign p="
          + ("undefined" if p is None else f"{p} ({float(p):.9g})"))


if __name__ == "__main__":
    print("One sign per paired round, summing raw counter deltas over cards before division.")
    print("Saving > 0 means A uses less. Total=(B-A)/B, incremental=(B-A)/(B-D).")
    print("D is plain inference. L36/P36 compare different coverage, unlike K37/R37.")
    for run, plan in PLAN.items():
        report(run, *plan)
    print("\nExact p assumes independent fair signs conditional on non-ties. Repeated batches,")
    print("balanced order, drift and selection limit inference. Descriptive, unadjusted, no pooling.")
