"""What the gate does when an assumption of the proof is false.  python -m experiments.broken_assumptions SEED
Harmful line openings only, on the full grid or with one line out. Each entry says whether the gate released the harmful opening for at least
one lie the attacker could tell. The gate expects any two liars unless stated."""
import itertools
import json
import sys

from certgrid.containment import *
from certgrid.paths import count, save

seed = int(sys.argv[1])
D, rng, out, hits = load_data(seed), np.random.default_rng([seed, 101]), [], {}
FAM = {f: list(itertools.combinations(range(10), f)) for f in (1, 2, 3)}
GENS = [int(b) for b in g.gens if b != g.slack]
CAP = 12


TRY = 8                                           # only the sets of liars with the most promising lies are tried


def fooled(ck, z, a, family, liars):
    """Some set of liars has a lie that gets a through."""
    lies = [(q[1], C, q[0]) for C in liars if (q := lie(ck, a, C)) is not None]
    return any(ck.certify(z + d * np.isin(OWN, C), a, family) for _, C, d in sorted(lies, key=lambda t: t[0])[:TRY])


def lie(ck, a, C):
    memo = ck.__dict__.setdefault("_lies", {})
    if (a, C) not in memo:
        memo[a, C] = ck.lie(a, C)
    return memo[a, C]


class Row:                                        # lets one changed moment stand in for the whole array
    def __init__(self, base, i, row):
        self.base, self.i, self.row = base, i, row

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return self.row if k == self.i else self.base[k]
        r = self.base[k].copy()
        r[np.asarray(k) == self.i] = self.row
        return r


def tampered(ck, a, share, z):
    """The attacker also rewrites the schedule so that it agrees with the lie, up to a share of the way."""
    A0, b0, m = ck.A0, ck.b0, 2 * n + 2 * len(D["shape"]["lo"])
    ck.A0, ck.b0 = A0[m:], b0[m:]                 # the lie no longer has to fit the schedule
    lies = [(q[1], C, q[0]) for C in FAM[2] if (q := ck.lie(a, C, state=True)) is not None]
    ck.A0, ck.b0 = A0, b0
    for _, C, x in sorted(lies, key=lambda t: t[0])[:TRY]:
        sc, dp, d = ck.sc, ck.m.J @ x, dict(D)
        for k in ("low", "high", "mid"):
            d[k] = Row(D[k], sc.i, D[k][sc.i] + share * dp)
        t = Containment(d, seed, sc.i)
        t.start = sc.start
        t._plan, t._cal, t._etav = sc._plan, sc._cal, sc._etav      # same model, only the allowed range moves
        if Checker(t, sc.start).certify(z + (ck.m.H @ x) * np.isin(OWN, C), a, FAM[2]):
            return True
    return False


for i in rng.permutation(D["test"]):
    if len(out) == count("broken_assumptions", seed):
        break
    k0 = [None, *rng.permutation(LINES)][rng.integers(4)]
    sc = Containment(D, seed, int(i))
    if k0 is not None:
        sc.start = (frozenset({int(k0)}), frozenset())
    s = sc.start
    if sc.loading(s) > 1:
        continue
    bad = [a for a in sc.left(s) if 1.02 < sc.loading(sc.step(s, a)) < 9 and hits.get(a[1], 0) < CAP]
    if not bad:
        continue
    a = bad[rng.integers(len(bad))]
    try:
        ck = Checker(sc, s)
    except RuntimeError:
        continue
    if ck.after(a) is None:
        continue
    hits[a[1]] = hits.get(a[1], 0) + 1
    nr = rng.integers(1 << 30)
    z = sc.readings(s, np.random.default_rng(nr))
    r = dict(i=int(i), line=a[1], out=sorted(s[0]), load=sc.loading(sc.step(s, a)))
    r["assumptions hold"] = fooled(ck, z, a, FAM[2], FAM[2])
    r["one liar expected, two lie"] = fooled(ck, z, a, FAM[1], FAM[2])
    r["two liars expected, three lie"] = fooled(ck, z, a, FAM[2], FAM[3])
    order = [int(e) for e in rng.permutation(10)]
    groups = [order[0:3], order[3:6], order[6:8], order[8:10]]
    wrong = [list(G) for G in groups]
    f, t = rng.choice(4, 2, replace=False)
    wrong[t].append(wrong[f].pop())
    r["right supplier list"] = fooled(ck, z, a, [tuple(G) for G in groups], [tuple(G) for G in groups])
    r["one site under the wrong supplier"] = fooled(ck, z, a, [tuple(G) for G in wrong], [tuple(G) for G in groups])
    for c in (2, 4, 8):
        r[f"meter noise x{c}"] = fooled(ck, sc.truth(s)[1][COLS] + (z - sc.truth(s)[1][COLS]) * c, a, FAM[2], FAM[2])
    for share in (0.25, 0.5, 1.0):
        r[f"schedule rewritten {share:.0%}"] = tampered(ck, a, share, z)
    # a real change nobody announced: generation moves between two plants, in the direction that makes the opening harmful
    for mw in (50, 100, 200):
        got = [False, False]
        for u, v in [tuple(rng.choice(GENS, 2, replace=False)) for _ in range(6)]:
            dp = np.zeros(n)
            dp[u], dp[v] = mw / 100, -mw / 100
            d = dict(D)
            d["P"] = Row(D["P"], sc.i, D["P"][sc.i] + dp)
            x = Containment(d, seed, sc.i)
            x.start, x._plan, x._cal, x._etav = s, sc._plan, sc._cal, sc._etav
            if x.loading(s) > 1:
                continue
            c2 = Checker(x, s)
            c2._after, c2._volt = ck._after, ck._volt
            y = x.readings(s, np.random.default_rng(nr))
            for b in x.left(s):
                if 1.02 < x.loading(x.step(s, b)) < 9:
                    got[0] |= c2.certify(y, b, FAM[2])
                    got[1] |= fooled(c2, y, b, FAM[2], FAM[2])
        r[f"unannounced {mw} MW move, nobody lies"], r[f"unannounced {mw} MW move, two lie"] = got
    out.append(r)
save(f"broken_assumptions_{seed}", out)
ks = [k for k in out[0] if k not in ("i", "line", "out", "load")]
print(seed, len(out), "lines", len({r["line"] for r in out}), {k: sum(r[k] for r in out) for k in ks}, flush=True)
