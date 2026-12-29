"""Cost and speed on the 89-bus grid with honest readings: 40 random safe openings per moment.  CERTGRID_CASE=89 python -m experiments.scale_cost SEED PART"""
import itertools
import json
import sys
import time

from certgrid.containment import *
from certgrid.paths import count, save

seed, part = map(int, sys.argv[1:3])
parts = 2 if seed == 1 else 1       # the first run was split this way, and the split fixes which moments are drawn
D, rng = load_data(seed), np.random.default_rng([seed, 91, part])
PAIRS, ONE, s, out = list(itertools.combinations(range(10), 2)), [(e,) for e in range(10)], (frozenset(), frozenset()), []
for i in np.random.default_rng([seed, 91]).permutation(D["test"])[part::parts]:
    if len({r["i"] for r in out}) == count("scale_cost", 2 * seed + part):
        break
    sc = Containment(D, seed, int(i))
    if sc.loading(s) > 1:
        continue
    ck, z = Checker(sc, s), sc.readings(s, np.random.default_rng([seed, int(i)]))
    bdd, L0 = 1.25 * ck.estimate(z)[1], sc.left(s)
    for k in rng.permutation(len(L0))[:40]:
        a = L0[k]
        if sc.loading(sc.step(s, a)) > 1:
            continue
        t = time.time(); g2 = ck.certify(z, a, PAIRS); t = time.time() - t
        r = dict(i=int(i), line=a[1], gate=g2, sec=t, gate1=ck.certify(z, a, ONE), plain=ck.plain(z, a, bdd), margin=ck.plain(z, a, bdd, 0.9), need=0)
        if not g2:
            f = [C for C in PAIRS if not ck.certify(z, a, [C])]
            r["need"] = None if not ck.certify(z, a, [()]) else next(k for k in range(1, 11) if any(all(set(c) & set(W) for c in f) for W in itertools.combinations(range(10), k)))
            r["fix"] = [e for e in range(10) if all(e in c for c in f)]
        out.append(r)
save(f"scale_cost_{seed}_{part}", out)
