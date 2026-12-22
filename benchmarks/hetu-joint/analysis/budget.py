"""Replay one recorded joint mode plus ordinary inference at a fixed floor."""
import argparse
import csv
from pathlib import Path


TABLES = Path(__file__).resolve().parent / "tables"


def records(table):
    with (TABLES / table).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mix(base, energy, value, floor):
    """Return request share, inference retention and auxiliary credit as ratios."""
    if not (base > 0 and energy > base and value >= 0 and 0 < floor <= 1):
        raise ValueError("Expected E > B > 0, V >= 0, 0 < floor <= 1")
    share = min(1.0, (1.0 / floor - 1.0) * base / (energy - base))
    cost = base + share * (energy - base)
    return share, base / cost, share * value / cost


def replay(run, floor):
    for mode in records("modes.csv"):
        if mode["run"] == run:
            b, e, v = (float(mode[key]) for key in ("B", "E", "V"))
            yield mode["arm"], mix(b, e, v, floor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("L36", "A36", "U37"), default="L36")
    parser.add_argument("--floor", type=float, default=92, help="Inference retention in percent")
    args = parser.parse_args()
    if not 0 < args.floor <= 100:
        parser.error("floor must be in (0, 100]")
    print(args.run, "replay, zero switching cost. No network credit.")
    print("arm          joint batches   inference   auxiliary")
    for arm, (q, x, y) in replay(args.run, args.floor / 100):
        print(f"{arm:12} {q:12.2%} {x:12.2%} {y:11.2%}")


if __name__ == "__main__":
    main()
