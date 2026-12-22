"""Local checks for the joint inference research code. No GPU or network."""
import argparse
import ast
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from analysis.audit36 import audit
from analysis.budget import mix, records, replay

ROOT = Path(__file__).resolve().parent


def check_tables():
    measurements = records("measurements.csv")
    assert len({(m["run"], m["arm"]) for m in measurements}) == len(measurements) == 19
    for m in measurements:
        b, e, x, y, total = (float(m[k]) for k in (
            "base_j_request", "joint_j_request", "ai_pct", "auxiliary_pct", "index"))
        assert abs(100 * b / e - x) < 0.00003, m
        assert abs(x + y - total) < 0.000002, m
    rows = records("modes.csv")
    assert len(rows) == 9
    for row in rows:
        b, e, v = (float(row[k]) for k in ("B", "E", "V"))
        assert mix(b, e, v, 1) == (0, 1, 0)
        assert mix(b, e, v, .5)[0] == 1
        assert math.isclose(b / e, float(row["AI"]) / 100)
        assert math.isclose(v / e, float(row["W"]) / 100)
        for pct in (90, 92):
            q, x, y = mix(b, e, v, pct / 100)
            assert math.isclose(100 * x, pct)
            assert math.isclose(100 * y, float(row[f"work{pct}"]))
            if pct == 92:
                assert math.isclose(100 * q, float(row["request_share92"]))
    for run, expected in (("L36", 35.85), ("A36", 34.46), ("U37", 33.10)):
        choices = list(replay(run, .92))
        assert len(choices) == 3
        arm, (_, _, work) = max(choices, key=lambda choice: choice[1][2])
        assert arm == "E24U4" and round(work * 100, 2) == expected
    print("PASS 19 configurations and three 92% scheduling replays", flush=True)


def check_sources():
    for folder in ("src", "arithmetic", "arithmetic/rounding", "analysis",
                   "scheduling", *(f"r{i}" for i in range(32, 38))):
        for path in (ROOT / folder).glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    prompts = [json.loads(line) for line in (ROOT / "src/prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    with (ROOT / "src/labels.csv").open(encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    assert len(prompts) == len(labels) == len({p["id"] for p in prompts}) == 32
    assert {p["id"] for p in prompts} == {r["id"] for r in labels}
    assert all(p["text"].strip() for p in prompts)
    assert all(r["target"] in set("ABCD") for r in labels)


def run(script, cwd, verbose, *args):
    proc = subprocess.run([sys.executable, "-B", script, *args], cwd=cwd,
                          text=True, capture_output=True)
    if proc.returncode or verbose:
        print(proc.stdout, proc.stderr, file=sys.stderr)
    proc.check_returncode()
    print("PASS", script.name, flush=True)


def check_archive(raw, work, verbose):
    # Execute only repository code. Resolve the raw directory as a data input.
    (work / "raw").symlink_to(raw.resolve(strict=True), target_is_directory=True)
    fields = {"cards": "world", "base_j_request": "B", "joint_j_request": "J_request",
              "delay_pct": "slow", "ai_pct": "AI", "auxiliary_pct": "work", "index": "total"}
    checked = 0
    for test in ("L36", "K37", "R37"):
        arms = audit(work / "raw" / test, control="D", reference="XM8T4")
        for row in records("measurements.csv"):
            if row["run"] != test:
                continue
            measured = arms[row["arm"]]
            assert measured["exact"] == 1, (test, row["arm"])
            for col, key in fields.items():
                assert abs(float(row[col]) - measured[key]) <= 5.01e-7, (test, row["arm"], col)
            checked += 1
    assert checked == 8
    print("PASS eight L36, K37 and R37 configurations against device logs", flush=True)
    for name in ("ops", "paired", "recompute", "transfer", "schedule"):
        run(ROOT / "analysis" / f"{name}.py", work, verbose)
    for table in ("modes.csv", "frontier.csv", "fixed_request_mix.csv"):
        with (work / "tables" / table).open() as f:
            actual = list(csv.DictReader(f))
        for a, b in zip(actual, records(table), strict=True):
            assert a.keys() == b.keys()
            for key in b:
                if a[key] != b[key]:
                    assert math.isclose(float(a[key]), float(b[key]),
                                        abs_tol=1e-10, rel_tol=1e-10), (table, key)
    print("PASS archive matches the three scheduling tables")


def main():
    if not __debug__ or sys.version_info < (3, 10):
        raise RuntimeError("Use Python 3.10+ without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Optional Team 3.1 evidence/raw directory")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    check_sources()
    check_tables()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        run(ROOT / "src/design.py", work, args.verbose,
            "--seed", "371821", "D", "XM8T4", "MM8T4", "MM16T4")
        for name in ("arithmetic/verify_codebook.py", "arithmetic/five.py",
                     "arithmetic/nine.py", "arithmetic/wide.py",
                     "arithmetic/numeric_check.py", "arithmetic/rounding/verify.py",
                     "r36/verify_digits.py", "analysis/digits.py"):
            script = ROOT / name
            run(script, script.parent, args.verbose)
        schedules = work / "scheduling"
        shutil.copytree(ROOT / "scheduling", schedules)
        for name in ("frontier.py", "checks.py"):
            run(schedules / name, schedules, args.verbose)
        if args.raw:
            check_archive(args.raw, work, args.verbose)


if __name__ == "__main__":
    main()
