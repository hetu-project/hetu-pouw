"""Run from the directory containing raw/{L36,A36,U37}. No files are written.

Replay D and E24U4 using a constant fraction of requests. A 128-request
batch per GPU makes this also a fraction of equal-size batches in each run.
Use the measured energy of each arm per request, including all measured GPUs.
Neither a scheduler trial nor a forecast for unseen batches.
"""
from fractions import Fraction as F
import json
from pathlib import Path
from typing import NamedTuple

TARGET = F(92, 100)
SCALE = F("1.5016619978143415")  # ZD32 board joules per trillion MACs
MAC = 512 * 3584 * (28 * 37888 + 4 * (4608 + 3584))
V = SCALE * MAC / 10**12


class Pair(NamedTuple):
    n: int
    base: int       # total mJ for D
    joint: int      # total mJ for E24U4

    def ceiling(self):
        if self.joint <= self.base:
            return F(1)
        return min(F(1), (1 / TARGET - 1) * self.base / (self.joint - self.base))

    def scores(self, share):
        energy = self.base + share * (self.joint - self.base)
        return self.base / energy, share * V * 1000 * self.n / energy


def combine(pairs):
    return Pair(*(sum(column) for column in zip(*pairs)))


def load(run, rounds, cards):
    folder = Path("raw") / run
    replicas = sorted(folder.glob("r[0-9]*.jsonl"))
    assert len(replicas) == cards
    pairs = [[] for _ in range(rounds)]
    for path in replicas:
        tests = {}
        with path.open(encoding="utf-8") as file:
            for line in file:
                r = json.loads(line)
                if r["kind"] != "test" or r["arm"] not in ("D", "E24U4"):
                    continue
                k = r["round"], r["arm"]
                assert k not in tests and 0 <= k[0] < rounds
                assert r["key"] == "d.512.128.1" and r["em1"] > r["em0"]
                assert r["iterations"] == r["route_verified"] > 0
                assert r["generated"] == r["iterations"] * 128
                assert r["changed"] == r["timed_changed"] == r["topdiff"] == 0
                assert r["mac"] == (0 if k[1] == "D" else MAC * r["generated"])
                tests[k] = r
        for i in range(rounds):
            a, b = tests[i, "D"], tests[i, "E24U4"]
            assert a["tags"] == b["tags"] and a["generated"] == b["generated"]
            pairs[i].append(Pair(a["generated"], a["em1"]-a["em0"], b["em1"]-b["em0"]))
    result = [combine(rows) for rows in pairs]
    assert len({p.n for p in result}) == 1
    return result


def pct(x):
    return f"{float(100*x):.9f}"


def main():
    runs = {"L36": load("L36", 8, 3), "A36": load("A36", 4, 3), "U37": load("U37", 4, 2)}
    fitted = combine(runs["L36"]).ceiling()
    fixed = F("0.674453")
    assert abs(fitted - fixed) < F(1, 2_000_000)
    all_pairs = [p for rows in runs.values() for p in rows]
    robust = min(p.ceiling() for p in all_pairs)
    print("AI = B / [B + f(J-B)] and work = fV / [B + f(J-B)] for per-request board joules.")
    print("f is the E24U4 request share. D serves the rest. No idle work or switching cost.")
    print("Fractional linear replay permits long-run shares, ignoring integer batch counts.")
    print("The 92% constraint measures AI per joule. V is a fixed equivalent, not measured savings.")
    print("Runs differ in inputs, cards and timing. Repeats share prompts. Caps are retrospective.")
    print(f"V = {float(V):.12f} J/request. Percent columns below. Pass flags use exact fractions.")
    print("L36 mean fit", pct(fitted), "literal replay", pct(fixed), "all-round cap", pct(robust))
    print("All-round cap as an exact share:", robust, "  Rounded down to four percent decimals:",
          f"{(robust * 1_000_000 // 1) / 10_000:.4f}%")
    print("Binding rounds (zero-based):", *(f"{r}/{i}" for r, rows in runs.items()
          for i, p in enumerate(rows) if p.ceiling() == robust))
    print("B_J and J_J are board joules per request for D and E24U4.")
    print("run round n B_J J_J cap fixed_AI fixed_work pass robust_AI robust_work")
    for run, pairs in runs.items():
        for i, p in enumerate(pairs):
            ai, work = p.scores(fixed)
            rai, rwork = p.scores(robust)
            assert rai >= TARGET and (ai >= TARGET) == (p.scores(fitted)[0] >= TARGET)
            print(run, i, p.n, f"{p.base/(1000*p.n):.8f}", f"{p.joint/(1000*p.n):.8f}",
                  pct(p.ceiling()), pct(ai), pct(work), int(ai >= TARGET), pct(rai), pct(rwork))
    print("Summary uses ratios of sums. ALL weights repeated requests as recorded.")
    print("run policy share passes rounds AI work total min_AI min_work")
    for run, pairs in [*runs.items(), ("ALL", all_pairs)]:
        total = combine(pairs)
        for label, f in (("fixed", fixed), ("L36-fit", fitted),
                         ("within-run-cap", min(p.ceiling() for p in pairs)),
                         ("all-round-cap", robust)):
            if run == "ALL" and label == "within-run-cap":
                continue
            scores = [p.scores(f) for p in pairs]
            ai, work = total.scores(f)
            print(run, label, pct(f), sum(x >= TARGET for x, _ in scores), len(scores),
                  pct(ai), pct(work), pct(ai + work), pct(min(x for x, _ in scores)),
                  pct(min(y for _, y in scores)))


if __name__ == "__main__":
    main()
