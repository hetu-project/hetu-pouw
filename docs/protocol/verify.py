"""Offline conformance examples for Hetu PoUW v1.0-rc.1, Python 3.9+.

Tests deterministic encodings and accounting after verification, not model
execution, network finality or signature authenticity. Nothing is issued.
"""
from dataclasses import dataclass, field
from decimal import Decimal
from hashlib import sha256
from math import comb
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
UNIT = 203_286_000_000_000
B, P = 10, 1003


def check(ok, name):
    if not ok:
        raise ValueError(name)


def H(domain, *args):
    raw = json.dumps([domain, *args], sort_keys=True, ensure_ascii=True,
                     separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def unrank(n, k, r):
    check(0 <= r < comb(n, k), "rank")
    out = []
    for i in range(n):
        size = comb(n - 1 - i, k - 1)
        if r < size:
            out.append(i)
            k -= 1
            if k == 0:
                return out
        else:
            r -= size
    raise ValueError("combination")


def draw(w):
    check(type(w) is int and 0 <= w < 2**256, "random word")
    a, d = comb(1536, 25), comb(25, 7)
    if w >= (2**256 // (a*d)) * (a*d):
        return None
    s = unrank(1536, 25, w % a)
    return s, [s[j] for j in unrank(25, 7, w // a % d)]


def tag(e, a, root, word):
    check(0 <= e < 2**64 // 35 and 0 <= a < 35, "arm")
    u = e * 35 + a
    salt = int(H("tag128/v1", 1536, e, root, word)[:32], 16)
    return ([u & 65535] + [(salt >> (16*k)) & 65535 for k in range(8)]
            + [(u >> (16*k)) & 65535 for k in (1, 2, 3)])


def amounts(grades, base, pool):
    check(type(base) is int and base >= 1 and type(pool) is int and pool >= 25,
          "price")
    check(len(grades) == 25 and all(type(x) is int and x in (0, 1) for x in grades),
          "grades")
    return [base + g * (pool // 25) for g in grades]


@dataclass
class DemoLedger:
    """Arithmetic following an already validated, terminal decision."""
    closed: set = field(default_factory=set)
    paid: set = field(default_factory=set)

    def close(self, panel, tickets, grades, complete):
        if panel in self.closed:
            return 0
        check(len(tickets) == len(set(tickets)) == 25 and self.paid.isdisjoint(tickets),
              "duplicate ticket")
        reward = sum(amounts(grades, B, P)) if complete else 0
        self.closed.add(panel)
        if complete:
            self.paid.update(tickets)
        return reward


def example():
    """Deterministic, synthetic messages. No private keys or real model states."""
    n = H("hetu/pouw/rc1", "example", "00" * 32)
    e = 1
    rows, claims = [], []
    for i in range(1536):
        kind = "STANDARD" if i % 2 == 0 else "APPLICATION"
        raw = [f"a{i}", f"b{i}"]
        rows.append([H("ticket/rc1", n, e, i), H("owner", i), kind,
                     H("raw-prompt/v2", [i] * 2000),
                     H("go-api-package-lookup", raw), H("source", raw)])
        claims.append([H("original/greedy64/v1", [i] * 64),
                       H("original/checkpoint64/v1",
                         [[H("pre", i, l), H("dec", i, l)] for l in range(32)])])
    plan = H("plan/rc1", n, e, H("cfg"), H("cat"), H("rule"), H("beacon"), 99,
             [H("reviewA"), H("reviewB")], [10, 20, 30], B, P, rows)
    locks = [H("lock/rc1", plan, i, *c) for i, c in enumerate(claims)]
    root = H("finalized/rc1", locks)
    w = "00" * 32
    selected, anchors = draw(int(w, 16))
    opens, states, grades = [], [], []
    for i in selected:
        ticket, _, kind, prompt, _, _ = rows[i]
        y, c = claims[i]
        arms = []
        if i in anchors:
            start = 5 * anchors.index(i)
            arms = [[tag(e, a, root, w), H("layers", a), H("last", a), H("loss", a)]
                    for a in range(start, start+5)]
        opens.append(H("open/rc1", root, w, i, ticket, prompt, y, c, arms))
        states.append([c, H("hidden", i), H("logits", i)])
        grades.append(int(kind == "APPLICATION" and i != 1))
    opened = H("opened/rc1", root, opens)
    vote = H("review/rc1", opened, states, grades)
    values = amounts(grades, B, P)
    return dict(N=n, plan=plan, lock0=locks[0], root=root, open0=opens[0],
                opened=opened, review=vote, grades=grades, amounts=values,
                signed_vote_digest=H("sign/rc1", n, "review", vote),
                pay=H("settle/rc1", plan, root, w, opened, vote, values))


def check_costs():
    data = json.loads((HERE / "evidence-index.json").read_text(encoding="utf-8"),
                      parse_float=Decimal)
    check(sum(data["historical_packet_bytes_each"].values()) == 729163, "file sizes")
    for label, expected in (("single", "15.72"), ("continuous", "9.64")):
        item = data["historical_costs"][label]
        sc = item["service_components_s"]
        charged = item["capture"] + sum(sc.values()) + sc["simultaneous_review"]
        check(abs(charged - item["charged_before_other_jobs"]) < Decimal("1e-8"),
              "review charged twice")
        base = item["baseline"]
        if label == "continuous":
            work = item["overlap_s"]
            extra = 100 * (charged / (base + work["baseline"]) - 1)
            check(round(extra, 2) == Decimal("8.89"), "queue cost")
            charged -= min(work["baseline"], work["work"])
        check(round(100 * (charged/base - 1), 2) == Decimal(expected), "panel cost")
        check(abs((base * Decimal("1.1") - charged) * 1000 - item["slack_ms"])
              < Decimal("0.00001"), "cost margin")
    print("Recorded overhead    single 15.72%    continuous 9.64%    full queue 8.89%")


def main():
    check_costs()
    vectors = json.loads((HERE / "vectors.json").read_text(encoding="utf-8"))
    check(59_790 * 3_400_000_000 == UNIT, "unit conversion")
    check(35 * 500 * 2 * 31 * (4096**2 + 3*4096*14336)
          == 209_337_712_640_000, "reference arithmetic")
    check(draw(2**256-1) is None, "rejection region")
    check(draw(0) == (list(range(25)), list(range(7))), "zero rank")
    book = DemoLedger()
    for v in vectors["archive"]:
        e, w = v["epoch"], v["word"]
        check(sha256(bytes.fromhex(v["signal_signature"])).hexdigest() == w,
              "word derivation only")
        s, k = draw(int(w, 16))
        check((s, k) == (v["chosen"], v["seven"]), "selection")
        tags = [tag(e, a, v["root"], w) for a in range(35)]
        check(tags[0] == v["first_header"] and tags[-1] == v["last_header"]
              and len(set(map(tuple, tags))) == 35, "headers")
        grades = [int(i in v["accepted"]) for i in s]
        check(sum(grades) == len(v["accepted"]), "sample grading")
        check(sum(grades) * (UNIT//25) == v["reference_increment"], "pricing")
        ids = [(e, i) for i in s]
        amount = book.close(e, ids, grades, True)
        check(amount == v["illustrative_total"], "illustrative payment")
        check(book.close(e, ids, grades, True) == 0, "duplicate settlement")
        print(f'{e}    selected {len(s)}    high {sum(grades)}    base {25-sum(grades)}'
              f'    hypothetical total {amount}    repeat 0')
    check(sum(amounts([1]*25, B, P)) == 1250, "all high")
    check(sum(amounts([0]*25, B, P)) == 250, "all base")
    check(book.close("expired", list(range(25)), [1]*25, False) == 0, "expired")
    check(book.close("expired", list(range(25)), [1]*25, True) == 0, "terminal")
    try:
        book.close("new", ids, grades, True)
    except ValueError as exc:
        check(str(exc) == "duplicate ticket", "duplicate error")
    else:
        raise ValueError("repeated tickets")
    demo = example()
    check(demo == vectors["rc1_encoding_only"] and sum(demo["grades"]) == 11,
          "synthetic messages")
    print("PASS    archive draw, reference units, example payments, terminal states,"
          " mixed-task encoding. No model, signature verification or transfer.")


if __name__ == "__main__":
    main()
