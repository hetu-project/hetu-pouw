"""Round 3: attacks that round 2 left out. Assumed numbers, no market data. Unit: HETU unless noted.

Fee split per 100 paid: miner, platform (part may go to the subnet owner), burn (buys Alpha).
match: extra HETU issued per fee. match_to: "pool" buys and burns Alpha, "miner" pays the miner.
"""
import json, random
from attack import Pool, SUPPLY

MINER, PLATFORM, BURN = .75, .15, .10


def play(match, match_to, owner_cut=0.0, refund=0.0, window=True, L=1e4, B=0.0, T=180, real=0.0, wash=0.0,
         k=1, own=1.0, hold=0.0, daily_cap=1440.0):
    """k colluding subnets, each with `real` fees/day from real customers and `wash` fees/day from the
    attacker, who also owns the subnets and does share `own` of their work. `refund` share of the fake fees
    is taken back later; with window=False the match was already issued on the full fee.
    Returns attacker profit and the subsidy that went to people who did no work for it."""
    pools = [Pool(L, SUPPLY) for _ in range(k)]
    cash, bags = -k * (L + B), [p.buy(B) if B else 0.0 for p in pools]
    issued = earned = 0.0
    for _ in range(T):
        left = daily_cap
        for i, p in enumerate(pools):
            keep = wash * (1 - refund)
            base = keep if window else wash
            m = min(match * (real + base), left)
            left -= m
            issued += m
            cash += -keep + keep * (MINER * own + owner_cut)
            earned += real * (MINER * own + owner_cut)          # honest income from real customers
            p.buy(BURN * (real + keep) + (m if match_to == "pool" else 0.0)) if real + keep + m else None
            if match_to == "miner" and m:
                cash += m * own * base / (real + base)          # on the attacker's own fake orders
                earned += m * own * real / (real + base)
    cash += sum(p.sell(b) for p, b in zip(pools, bags))
    return dict(profit=cash, earned=earned, issued=issued)


def search(n=4000, seed=1, **fixed):
    rng, best = random.Random(seed), None
    for _ in range(n):
        s = dict(L=10 ** rng.uniform(2, 4.3), B=rng.choice([0, 10 ** rng.uniform(1, 5)]), T=rng.randint(5, 120),
                 wash=rng.choice([0, 10 ** rng.uniform(0, 4)]), own=rng.choice([1.0, rng.random()]))
        s.update(fixed)
        o = play(**s)
        if best is None or o["profit"] > best[0]:
            best = (o["profit"], s, o)
    return best


out = {}

# A. fake customers, colluding subnets, owner takes part of the platform cut
rows = []
for to in ("pool", "miner"):
    for oc in (0.0, .05, .10):
        for m in (.05, .10, .15, .20):
            x = max(search(700, seed=k, match=m, match_to=to, owner_cut=oc, k=k, daily_cap=1e9)[0] for k in (1, 3))
            rows.append(dict(match_to=to, owner_cut=oc, match=m, best_profit=x))
out["fake_customers"] = rows

# B. pay, collect the match, then take a refund
out["refund"] = {f"{to}, window={w}": search(1500, match=.05, match_to=to, refund=.9, window=w, daily_cap=1e9)[0]
                 for to in ("pool", "miner") for w in (False, True)}

# C. real customers arrive: how much of the match ends up with an early holder who does no work
out["idle_holder"] = {}
for to, m in (("none", 0.0), ("pool", .10), ("miner", .10)):
    o = play(m, to, L=1000.0, B=20000.0, T=365, real=500.0, own=0.0)
    out["idle_holder"][to] = dict(profit=o["profit"], subsidy=o["issued"], from_fees=500 * BURN * 365)

# D. crowding out: fake orders use up the daily cap that honest subnets would have received
out["crowd_out"] = {}
for m in (.05, .10):
    need = 1440 / m
    out["crowd_out"][str(m)] = dict(fake_fee_per_day=need, loss_per_day=need * (PLATFORM - m), denied_per_day=1440)

# E. tier-2 recomputation: a job is checked with probability q by m random checkers, share c of them
#    collude. One honest checker is enough to catch a fake. A fake costs nothing to make, so the stake S
#    must satisfy R * (1 - hit) <= S * hit, hit = q * (1 - c**m).
def stake_needed(q, c, m):
    hit = q * (1 - c ** m)
    return (1 - hit) / hit


out["recheck"] = {f"check {q:.0%}, collude {c:.0%}, checkers {m}": stake_needed(q, c, m)
                  for q in (.05, .20) for c in (0, .3, .5, .7) for m in (1, 3)}
rng = random.Random(5)                                   # Monte Carlo check of the formula
for q, c, m in ((.05, .5, 3), (.20, .7, 1)):
    n, S = 400_000, stake_needed(q, c, m)
    gain = sum(-S if rng.random() < q and any(rng.random() >= c for _ in range(m)) else 1 for _ in range(n)) / n
    assert abs(gain) < .15, gain


# F. paying across models. Model 0 is really `err` cheaper to run than the protocol believes.
def migrate(err, rule, days=365):
    """factor: one global pool, reward by work x factor. budget: each model has a fixed share of the pool."""
    share, path = [.5, .5], []
    for _ in range(days):
        pay = [1 + err, 1.0] if rule == "factor" else [.5 / share[0] * (1 + err), .5 / share[1]]
        avg = sum(s * p for s, p in zip(share, pay))
        share = [max(s * (p / avg) ** .5, .001) for s, p in zip(share, pay)]
        t = sum(share)
        share = [s / t for s in share]
        path.append(share[0])
    return 100 * path[-1]


out["price_factor"] = {f"{r}, error {e:.0%}": migrate(e, r) for r in ("factor", "budget") for e in (.05, .20, .50)}

# G. HETU falls 80% in fiat: what an Alpha holder keeps, and how far stake covers a job priced in fiat
p = Pool(1e4, SUPPLY)
bags = [p.buy(500) for _ in range(20)]
v0 = p.price * bags[0]
half = sum(bags[10:])
p.sell(half)
out["crash"] = dict(alpha_fiat_value_pct=100 * .2 * p.sell(bags[0]) / v0, stake_cover_fixed=2 * .2, stake_cover_revalued=2.0)

# H. launch: a sniper buys first, then real buyers bring 10,000 HETU on day one, sniper sells
def launch(L, batch, lock_sale=False):
    p = Pool(L, SUPPLY)
    if batch:                                   # everyone in the first day gets the same price
        got = p.buy(2000 + 10000)
        a, users = got * 2000 / 12000, got * 10000 / 12000
    else:
        a, users = p.buy(2000), sum(p.buy(100) for _ in range(100))
    if lock_sale:                               # launch buyers can only leave slowly, all at the same pace
        s = u = 0.0
        for _ in range(100):
            u += p.sell(users / 100)
            s += p.sell(a / 100)
        return dict(sniper=s - 2000, users=u - 10000)
    s = p.sell(a)
    return dict(sniper=s - 2000, users=p.sell(users) - 10000)


out["launch"] = {f"lock {L:.0f}, batch={b}": launch(L, b) for L in (1e3, 1e4) for b in (False, True)}
out["launch"].update({f"lock {L:.0f}, batch + slow exit": launch(L, True, True) for L in (1e3, 1e4)})

# I. the patched rule: match 5%, paid to miners after the refund window, owner gets 5 of the platform's 15
FINAL = dict(match=.05, match_to="miner", owner_cut=.05, window=True)
out["final"] = dict(tried=24000, best_profit=max(search(3000, seed=10 + i, k=1 + i % 4, refund=(0, .5)[i % 2],
                    daily_cap=1e9, **FINAL)[0] for i in range(8)))

if __name__ == "__main__":
    json.dump(out, open("round3.json", "w"), indent=1)
    for k, v in out.items():
        print("==", k)
        for r in (v if isinstance(v, list) else v.items()):
            print("  ", r)
