"""Checks of attack.py: money is conserved, and where the fee-match rule starts to leak."""
import json, random
import attack as t

# 1. HETU conservation in the pool: in = out + left, for random trades
rng, worst = random.Random(7), 0.0
for _ in range(200):
    p, inn, out, bag = t.Pool(1e4, 2.1e7), 1e4, 0.0, 0.0
    for _ in range(300):
        if rng.random() < .5:
            h = 10 ** rng.uniform(0, 4); inn += h; bag += p.buy(h)
        else:
            a = bag * rng.random(); bag -= a; out += p.sell(a)
    worst = max(worst, abs(inn - out - p.h) / inn)
assert worst < 1e-9, worst

# 2. a buy followed by a sell never earns anything
assert all(t.simulate("R1 direct, fee burn", L, B, 30, 1, 1.0, 0.0, False)["excess"] <= 1e-6
           for L in (100, 1e4) for B in (1, 1e3, 1e5))

# 3. fee match against the part of the fee nobody gets back (platform cut), several settings
rows = []
for platform in (.10, .15, .20):
    for match in (0, .05, .10, .15, .20, .25):
        for emit, n in ((7200.0, 3), (7200.0, 20), (1800.0, 3)):
            t.EMIT, t.HONEST = emit, n
            t.RULES["x"] = dict(direct=True, close="curve", pool_alpha=1.0, burn=.10, platform=platform, match=match)
            rng, best = random.Random(3), -1e18
            for _ in range(250):
                s = t.strategy(rng)
                s.update(own=1.0, fee=10 ** rng.uniform(1, 4), B=10 ** rng.uniform(2, 5), T=rng.randint(30, 365), sell=0.0)
                best = max(best, t.simulate("x", **s)["excess"])
            rows.append(dict(platform=platform, match=match, emission=emit, honest=n, best_excess=best))
for r in rows:
    if r["match"] < r["platform"]:
        assert r["best_excess"] <= 1e-6, r
json.dump(rows, open("check.json", "w"), indent=0)
for pf in (.10, .15, .20):
    print(pf, {m: round(max(r["best_excess"] for r in rows if r["platform"] == pf and r["match"] == m)) for m in (0, .05, .10, .15, .20, .25)})
print("checks passed, conservation error", worst)
