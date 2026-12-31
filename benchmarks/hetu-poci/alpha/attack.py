"""Search for profitable attacks on several Alpha/HETU rules. Assumed numbers, no market data.

The attacker opens one subnet next to HONEST others, buys Alpha, earns rewards, then dumps or
closes the subnet. "excess" is what the attacker nets beyond the HETU the rule meant to pay for
the work done. Positive excess means the rule leaks. Time step: one day (7,200 blocks of 12 s).
"""
import json, random, sys
from concurrent.futures import ProcessPoolExecutor

EMIT, FEE, SUPPLY, HONEST = 7200.0, 0.003, 21e6, 3
BASE = dict(alloc="work", mint=0.0, pool_alpha=0.01, lp=0.0, close=None, cap=1.0, lp_guard=False,
            direct=False, burn=0.0, platform=0.0, match=0.0)
RULES = {
    "S1 Bittensor-like":       dict(alloc="price", mint=1.0, lp=1.0, close="prorata"),
    "S2 half buy, half pool":  dict(lp=0.5, close="prorata"),
    "S3 S2, close by curve":   dict(lp=0.5, close="curve"),
    "S4 buy only":             dict(lp=0.0, close="curve"),
    "S5 S4, close pro rata":   dict(lp=0.0, close="prorata"),
    "S6 half, pool add guarded": dict(lp=0.5, close="curve", lp_guard=True),
    # round 2: rewards are paid in HETU and never touch the pool; only service fees buy Alpha
    "R1 direct, fee burn":     dict(direct=True, close="curve", pool_alpha=1.0, burn=.10, platform=.15),
    "R2 R1, match 10% of fee": dict(direct=True, close="curve", pool_alpha=1.0, burn=.10, platform=.15, match=.10),
    "R3 R1, match 20% of fee": dict(direct=True, close="curve", pool_alpha=1.0, burn=.10, platform=.15, match=.20),
    "R4 R2, close pro rata":   dict(direct=True, close="prorata", pool_alpha=1.0, burn=.10, platform=.15, match=.10),
}


class Pool:
    def __init__(s, h, a):
        s.h, s.a = h, a

    price = property(lambda s: s.h / s.a)

    def buy(s, h):
        x = h * (1 - FEE)
        o = s.a * x / (s.h + x)
        s.h += h
        s.a -= o
        return o

    def sell(s, a):
        x = a * (1 - FEE)
        o = s.h * x / (s.a + x)
        s.a += a
        s.h -= o
        return o


def ema_step(m, price, day):
    k = 3e-6 * 7200 * day / (day + 28)
    return k * min(price, 1.0) + (1 - k) * m


def simulate(rule, L, B, T, work, own, sell, close, fee=0.0, hold=0.0, age=180):
    """L lock, B HETU bought on day 0, T days, work share vs one honest subnet, own share of the
    subnet's work, sell fraction per day, close subnet at the end or not, fee HETU per day the attacker pays to its
    own subnet as a fake customer, hold share of the other miners who keep their Alpha."""
    r = {**BASE, **RULES[rule]}
    minting = r["mint"] > 0
    h0 = 10_000.0
    me = Pool(L, L if minting else SUPPLY * r["pool_alpha"])
    ho = Pool(h0, h0 if minting else SUPPLY * r["pool_alpha"])
    reserve = 0.0 if minting else SUPPLY * (1 - r["pool_alpha"])
    m_me, m_ho = 0.0, 0.0
    out = L + B
    bag = me.buy(B) if B else 0.0
    others = 0.0                       # Alpha held by the subnet's other miners: they sell at once
    got = intended = paid = 0.0
    avg = me.price
    for d in range(1, T + age + 1):
        live = d > age                 # honest subnets exist for `age` days before the attack
        n = HONEST + live
        pot = EMIT * .2
        if r["alloc"] == "price":
            tot = HONEST * m_ho + (m_me if live else 0)
            s_me = m_me / tot if live and tot else 0.0
            s_ho = m_ho / tot if tot else 1 / HONEST
        else:
            tot = HONEST + (work if live else 0)
            s_me, s_ho = (work / tot if live else 0.0), 1 / tot
        if live:
            s_me = min(s_me, r["cap"])
        for p, sh, mine in ((ho, s_ho, False), (me, s_me, True)):
            if mine and not live:
                continue
            q = pot * sh
            if r["direct"]:            # HETU goes straight to miners for verified work
                if mine:
                    paid += q
                    intended += q * own
                    got += q * own
                    if fee:            # fake customer: miners' cut comes back, platform cut is lost
                        out += fee
                        got += fee * (1 - r["burn"] - r["platform"]) * own
                        p.buy(fee * (r["burn"] + r["match"]))
                        paid += fee * r["match"]
                    if sell:
                        got += p.sell(bag * sell)
                        bag *= 1 - sell
                continue
            if minting:
                p_now = p.price
                add = min(q / p_now, 7200.0) if q else 0.0
                p.h += q
                p.a += add
                rew = r["mint"] * 7200.0
            else:
                rew = p.buy(q * (1 - r["lp"])) if q else 0.0
                x = q * r["lp"]
                if x:
                    if mine and r["lp_guard"] and p.price > 1.05 * avg:
                        x = 0.0        # price above its slow average: keep the HETU unissued
                    a = x / p.price
                    if mine:
                        a = min(a, reserve)
                        reserve -= a
                    x = a * p.price
                    p.h += x
                    p.a += a
            if mine:
                paid += q
                if not minting:
                    intended += q * (1 - r["lp"]) * own
                bag += rew * own
                p.sell(rew * (1 - own) * (1 - hold))
                others += rew * (1 - own) * hold
                if sell:
                    got += p.sell(bag * sell)
                    bag *= 1 - sell
            else:
                p.sell(rew)
        if r["alloc"] == "price":
            m_ho = ema_step(m_ho, ho.price, d)
            if live:
                m_me = ema_step(m_me, me.price, d - age)
        avg += (me.price - avg) / 30 if live else 0
    if close and r["close"] == "prorata" and bag > 0:
        got += me.h * bag / (bag + others + (me.a if minting else 0.0))
    else:
        got += me.sell(bag)
    return dict(excess=got - out - intended, paid=paid, left=me.h, net=got - out, intended=intended)


def late_buyer(rule, hold=.5):
    """Someone buys 1,000 HETU of Alpha on day 90. On day 180 an early holder (1,000 HETU on day 0)
    dumps first, then the late buyer sells. Returns both results in % of money put in."""
    r = {**BASE, **RULES[rule]}
    p = Pool(1e4, 1e4 if r["mint"] else SUPPLY * r["pool_alpha"])
    early = p.buy(1000)
    for d in range(180):
        if d == 90:
            late = p.buy(1000)
        q = EMIT * .2 / 4
        if r["direct"]:
            continue
        if r["mint"]:
            a = min(q / p.price, 7200)
            p.h += q
            p.a += a
            p.sell(r["mint"] * 7200 * (1 - hold))
            continue
        x = q * r["lp"]
        p.sell(p.buy(q - x) * (1 - hold))
        a = x / p.price
        p.h += x
        p.a += a
    return dict(early=p.sell(early) / 10 - 100, late=p.sell(late) / 10 - 100)


def strategy(rng):
    return dict(L=10 ** rng.uniform(2, 4.3), B=rng.choice([0, 10 ** rng.uniform(1, 5)]), T=rng.randint(5, 365),
                work=10 ** rng.uniform(-2, .5), own=rng.choice([1.0, rng.uniform(.1, 1)]),
                sell=rng.choice([0.0, 0.0, 1.0, rng.random()]), close=rng.random() < .5,
                fee=rng.choice([0.0, 10 ** rng.uniform(0, 4)]), hold=rng.choice([0.0, .5, 1.0]))


def search(a):
    rule, seed, n = a
    rng = random.Random(seed)
    best, leaks = None, 0
    top = []
    for _ in range(n):
        s = strategy(rng)
        o = simulate(rule, **s)
        leaks += o["excess"] > 1
        top.append((o["excess"], s, o))
        top = sorted(top, key=lambda t: -t[0])[:3]
    for i in range(n // 2):            # local refinement around the best strategies
        s = dict(rng.choice(top)[1])
        k = rng.choice(["L", "B", "T", "work", "own", "sell", "fee"])
        s[k] = {"T": lambda: max(5, min(365, int(s[k] * rng.uniform(.6, 1.6)))),
                "own": lambda: min(1.0, s[k] * rng.uniform(.8, 1.3)), "sell": lambda: min(1.0, s[k] * rng.uniform(0, 1.5)),
                "L": lambda: min(2e4, max(100, s[k] * rng.uniform(.5, 2))), "B": lambda: min(1e5, s[k] * rng.uniform(.3, 2)),
                "fee": lambda: min(1e4, max(1.0, s[k]) * rng.uniform(.3, 2)),
                "work": lambda: min(3.2, max(.01, s[k] * rng.uniform(.5, 2)))}[k]()
        o = simulate(rule, **s)
        top = sorted(top + [(o["excess"], s, o)], key=lambda t: -t[0])[:3]
    return rule, leaks / n, top[0]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    jobs = [(r, s, n) for r in RULES for s in range(4)]
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for rule, leak, top in ex.map(search, jobs):
            e = res.setdefault(rule, dict(leak=[], best=None))
            e["leak"].append(leak)
            if e["best"] is None or top[0] > e["best"][0]:
                e["best"] = top
    out = {}
    for rule, e in res.items():
        x, s, o = e["best"]
        out[rule] = dict(tried=n * 6, leak_pct=100 * sum(e["leak"]) / 4, max_excess=x, strategy=s, detail=o)
        print(f"{rule:28s} leak {out[rule]['leak_pct']:5.1f}%  max excess {x:12.0f}  paid {o['paid']:9.0f}",
              {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
    late = {r: late_buyer(r) for r in RULES}
    for r, v in late.items():
        print(f"{r:28s} early holder {v['early']:9.1f}%  late buyer {v['late']:7.1f}%")
    json.dump(dict(rules=out, late_buyer=late), open("attack.json", "w"), indent=1)
