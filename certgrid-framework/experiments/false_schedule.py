"""The schedule as one more source that may be false.  python -m experiments.false_schedule SEED attack|cost|stressed [PART PARTS]

The gate expects at most two false sources among the ten sites and the schedule. It checks every pair of sites with the schedule region, and
every single site with a region built from the gate's own records (certgrid.reference). Three versions of that region are compared: generators
follow their usual share of the load (tied), or may move by 10% or 30% of their expected output.
attack: the harmful openings of broken_assumptions. The attacker rewrites the schedule fully to fit the lie of one or two sites.
cost: honest readings and schedule, safe openings at random moments on the full grid and with one line out.
stressed: the same at every fourth moment of combined_campaign with one line out, where a harmful opening could be hidden."""
import itertools
import json
import sys

from certgrid.containment import *
from certgrid.paths import RESULTS, save
from certgrid.reference import *

seed, what = int(sys.argv[1]), sys.argv[2]
part, parts = map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1)
D = load_data(seed)
REFS = {"tied": (make(Containment, "tied", 0), fit(D, None)), "10%": (make(Containment, "gen10", 0.1), fit(D, 0.1)), "30%": (make(Containment, "gen30", 0.3), fit(D, 0.3))}
ONE, TWO, TRY = [(e,) for e in range(10)], list(itertools.combinations(range(10), 2)), 8


class Row:
    def __init__(self, base, i, row):
        self.base, self.i, self.row = base, i, row

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return self.row if k == self.i else self.base[k]
        r = self.base[k].copy()
        r[np.asarray(k) == self.i] = self.row
        return r


def checkers(i, s):
    out = {}
    for k, (cls, d) in {"schedule": (Containment, D), **REFS}.items():
        x = cls(d, seed, i)
        x.start = s
        out[k] = Checker(x, s)
    return out


def rewritten(ck, dp):
    """The same checker after the attacker moved the schedule by dp. The model is kept, only the allowed range moves."""
    sc, d = ck.sc, dict(D)
    for k in ("low", "high", "mid"):
        d[k] = Row(D[k], sc.i, D[k][sc.i] + dp)
    t = Containment(d, seed, sc.i)
    t.start, t._plan, t._cal, t._etav = sc.start, sc._plan, sc._cal, sc._etav
    return Checker(t, sc.start)


def lies(ck, a, C, free):
    """Best lie of C that need not fit the schedule. free: it need not fit this checker's own region either."""
    A0, b0, m = ck.A0, ck.b0, 2 * n + 2 * len(ck.sc.D["shape"]["lo"])
    if free:
        ck.A0, ck.b0 = A0[m:], b0[m:]
    q = ck.lie(a, C, state=True)
    ck.A0, ck.b0 = A0, b0
    return [] if q is None else [(q[1], C, ck.m.H @ q[0], ck.m.J @ q[0])]


out = []
if what == "attack":
    for r in json.loads((RESULTS / f"broken_assumptions_{seed}.json").read_text())[part::parts]:
        i, a, s = r["i"], ("open", r["line"]), (frozenset(r["out"]), frozenset())
        ck = checkers(i, s)
        z = ck["schedule"].sc.readings(s, np.random.default_rng([seed, i]))
        row = dict(i=i, line=a[1], out=r["out"])
        for liars, sets in (("one", ONE), ("two", TWO)):
            got = {k: False for k in ("schedule trusted", *REFS)}
            tries = {"free": sorted([q for C in sets for q in lies(ck["schedule"], a, C, True)], key=lambda q: q[0])[:TRY]}
            tries |= {k: sorted([q for C in sets for q in lies(ck[k], a, C, False)], key=lambda q: q[0])[:TRY] for k in REFS}      # lies made to fit the gate's records
            for q in [q for t in tries.values() for q in t]:
                y = z + q[2] * np.isin(OWN, q[1])
                if rewritten(ck["schedule"], q[3]).certify(y, a, TWO):
                    got["schedule trusted"] = True
                    for k in REFS:
                        got[k] = got[k] or ck[k].certify(y, a, ONE)
            row[liars] = got
        out.append(row)
elif what == "stressed":
    moments = [r for r in json.loads((RESULTS / f"combined_campaign_{seed}.json").read_text()) if r["out"]][::4]
    for r in moments[part::parts]:
        s = (frozenset(r["out"]), frozenset())
        ck = checkers(r["i"], s)
        sc = ck["schedule"].sc
        z = sc.readings(s, np.random.default_rng([seed, r["i"]]))
        for a in sc.left(s):
            t = ck["schedule"].certify(z, a, TWO)
            out.append(dict(grid="stressed", i=r["i"], line=a[1], safe=sc.loading(sc.step(s, a)) <= 1, trusted=t, **{q: t and ck[q].certify(z, a, ONE) for q in REFS}))
else:
    rng = np.random.default_rng([seed, 112, part])
    for grid, N in (("full grid", 24), ("one line out", 12)):
        k = 0
        for i in rng.permutation(D["test"]):
            if k == N // parts:
                break
            k0 = [] if grid == "full grid" else [int(rng.choice(LINES))]
            s = (frozenset(k0), frozenset())
            if not connected(s[0]):
                continue
            sc = Containment(D, seed, int(i))
            sc.start = s
            if sc.loading(s) > 1:
                continue
            ld = {a: sc.loading(sc.step(s, a)) for a in sc.left(s)}
            try:
                ck = checkers(int(i), s)
            except RuntimeError:
                continue
            z = sc.readings(s, np.random.default_rng([seed, int(i)]))
            k += 1
            for a, v in ld.items():
                t = ck["schedule"].certify(z, a, TWO)
                out.append(dict(grid=grid, i=int(i), line=a[1], safe=v <= 1, trusted=t, **{q: t and ck[q].certify(z, a, ONE) for q in REFS}, **{f"{q}, no schedule": ck[q].certify(z, a, TWO) for q in REFS}))
save(f"false_schedule_{what}_{seed}_{part}", out)
print(seed, what, part, len(out), flush=True)
