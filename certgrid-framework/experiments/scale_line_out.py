"""More target lines on the 89-bus grid: one random line is already out. Error limits are measured per layout, for its harmful openings only.
CERTGRID_CASE=89 python -m experiments.scale_line_out SEED"""
import itertools
import json
import sys

from certgrid.containment import *
from certgrid.paths import count, save

seed, part = int(sys.argv[1]), 0
D, rng = load_data(seed), np.random.default_rng([seed, 92, part])
PAIRS, ONE, CAP = list(itertools.combinations(range(10), 2)), [(e,) for e in range(10)], 4


class Some(Scenario):
    """Same grid state as Containment, with limits measured for the openings in `only`."""
    only, step = (), staticmethod(Containment.step)

    def left(self, s):
        return list(self.only)


out, hits, tried, layouts = [], {}, {}, 0
while layouts < count("scale_line_out", seed):
    k0 = int(rng.choice(LINES))
    s = (frozenset({k0}), frozenset())
    if not connected(s[0]):
        continue
    ms, bad = [], {}
    for i in rng.choice(D["test"], 8, replace=False):
        sc = Some(D, int(i), (), (), np.random.default_rng([seed, 5]))
        if sc.loading(s) > 1:
            continue
        b = [("open", int(k)) for k in LINES if int(k) != k0 and connected(s[0] | {int(k)}) and 1.02 < sc.loading(sc.step(s, ("open", int(k)))) < 9 and hits.get(int(k), 0) < CAP]
        ms.append((sc, b))
        for a in b:
            bad[a] = bad.get(a, 0) + 1
    if not bad:
        continue
    layouts, cal = layouts + 1, None
    for sc, b in ms:
        sc.only = tuple(bad)
        try:
            if cal is None:
                sc.limits(s)
                cal = sc._cal[s], sc._etav[s]
            sc._cal[s], sc._etav[s] = cal
            ck, z = Checker(sc, s), sc.readings(s, np.random.default_rng([seed, sc.i]))
        except RuntimeError:
            break
        bdd = 1.25 * ck.estimate(z)[1]
        for a in b:
            if hits.get(a[1], 0) >= CAP:
                continue
            ways = sorted((q[1], C) for C in PAIRS if (q := ck.lie(a, C, 0.985)) is not None)
            t = tried.setdefault(a[1], [0, 0])
            t[0] += 1
            if not ways or ways[0][0] > 1:
                continue
            t[1] += 1
            hits[a[1]] = hits.get(a[1], 0) + 1
            C = [C for p, C in ways if p <= 1]
            C = C[int(rng.integers(len(C)))]
            q = ck.lie(a, C, 0.9 * 0.985)
            q = q if q is not None and q[1] <= 1 else ck.lie(a, C, 0.985)
            y = z + q[0] * np.isin(OWN, C)
            out.append(dict(i=sc.i, out=k0, line=a[1], pair=C, load=sc.loading(sc.step(s, a)), plain=ck.plain(y, a, bdd), margin=ck.plain(y, a, bdd, 0.9), gate=ck.certify(y, a, PAIRS), gate1=ck.certify(y, a, ONE)))
save(f"scale_line_out_{seed}", dict(rows=out, tried=tried, layouts=layouts))
print(seed, part, "layouts", layouts, "lines", len(hits), "pairs", len({r["pair"] for r in out}), "attacks", len(out), {k: sum(r[k] for r in out) for k in ("plain", "margin", "gate", "gate1")}, flush=True)
