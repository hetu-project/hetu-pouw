"""Alpha/HETU pool simulation. Constant-product pool, assumed numbers, no market data.

A  Bittensor-like: inject HETU plus matching Alpha, and mint Alpha to participants
B  fixed Alpha supply; all HETU buys Alpha from the pool and hands it to miners
C  rejected (see attack.py): fixed supply; half the HETU buys Alpha for miners, half joins the pool
   together with reserve Alpha at the current price (price does not move)
Every rule ends with a run on the pool: all held Alpha is sold at once.
"""
import json

DAYS, BUDGET = 365, 1440.0      # HETU per day going to the subnet (assumption)
H0, A0, FEE = 10_000.0, 10_000.0, 0.003
RESERVE = 990_000.0             # Alpha kept by the protocol in B and C; the pool starts with 1% of supply
ALPHA_OUT = 7200.0              # 1 Alpha per block, 12 s blocks


class Pool:
    def __init__(s, h, a, fee=FEE):
        s.h, s.a, s.fee = h, a, fee

    def price(s):
        return s.h / s.a

    def buy(s, h):               # HETU in, Alpha out
        x = h * (1 - s.fee)
        out = s.a * x / (s.h + x)
        s.h += h
        s.a -= out
        return out

    def sell(s, a):              # Alpha in, HETU out
        x = a * (1 - s.fee)
        out = s.h * x / (s.a + x)
        s.a += a
        s.h -= out
        return out


def run(rule, sell, revenue=0.0, steps=24):
    p, got, held, reserve, minted, burned = Pool(H0, A0), 0.0, 0.0, RESERVE, 0.0, 0.0
    for _ in range(DAYS * steps):
        b, mint = BUDGET / steps, ALPHA_OUT / steps
        if rule == "A":
            ain = min(b / p.price(), mint)
            p.h += b
            p.a += ain
            reward = mint
            minted += ain + mint
        elif rule == "B":
            reward = p.buy(b)
        else:
            reward = p.buy(b / 2)
            price0 = p.price()
            add = min(b / 2 / price0, reserve)
            p.h += add * price0
            p.a += add
            reserve -= add
        got += p.sell(reward * sell) if sell else 0.0
        held += reward * (1 - sell)
        if revenue:              # service income buys Alpha and burns it
            burned += p.buy(revenue / steps)
    put = BUDGET * DAYS
    price, pool_h = p.price(), p.h
    paper = held * price
    run_out = p.sell(held) if held else 0.0
    return dict(rule=rule, sell=sell, revenue=revenue, price_vs_start=price / (H0 / A0),
                minted=minted, burned=burned, hetu_to_sellers_pct=100 * got / put, pool_hetu=pool_h, held=held,
                reserve_left=reserve, run_recovers_pct_of_paper=100 * run_out / paper if held else None)


def frontrun(chunks, h=1000.0):
    """Attacker buys just before the day's protocol purchase and sells just after one chunk."""
    p = Pool(H0, A0)
    a = p.buy(h)
    p.buy(BUDGET / chunks)
    return p.sell(a) - h


def pump(fee=FEE, target=2.0):
    """Two equal subnets share BUDGET by price. Cost and gain of holding one price at target for a day."""
    p = Pool(H0, A0, fee)
    lo, hi = 0.0, 1e6
    for _ in range(80):
        m = (lo + hi) / 2
        q = Pool(H0, A0, fee)
        q.buy(m)
        lo, hi = (m, hi) if q.price() < target else (lo, m)
    a = p.buy(lo)
    cost = lo - p.sell(a)
    return dict(capital=lo, round_trip_cost=cost, extra_hetu_per_day=BUDGET * (target / (target + 1) - 0.5))


# self checks
p = Pool(H0, A0, 0.0)
got = p.buy(BUDGET)
assert abs(p.sell(got) - BUDGET) < 1e-6 and abs(p.price() - H0 / A0) < 1e-9
for r in ("A", "B", "C"):
    for s in (1.0, 0.5):
        q = run(r, s)
        assert q["pool_hetu"] > 0 and q["hetu_to_sellers_pct"] <= 100 * (BUDGET * DAYS + H0) / (BUDGET * DAYS)
        if r != "A":
            assert q["minted"] == 0 and q["reserve_left"] >= 0

out = dict(assumptions=dict(days=DAYS, budget_hetu_per_day=BUDGET, pool=[H0, A0], fee=FEE, alpha_out_per_day=ALPHA_OUT),
           runs=[run(r, s, v) for r in ("A", "B", "C") for s in (1.0, 0.8, 0.5) for v in (0.0, 144.0)],
           frontrun={str(c): frontrun(c) for c in (1, 24, 7200)}, price_pump=pump())
json.dump(out, open(__file__.replace("sim.py", "results.json"), "w"), indent=1)
for r in out["runs"]:
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
print(out["frontrun"], out["price_pump"])
