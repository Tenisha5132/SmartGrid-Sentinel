"""Search the whole test period for hidden harmful openings on the 89-bus grid and attack the checks with them.
CERTGRID_CASE=89 python -m experiments.scale_attacks SEED PART"""
import itertools
import json
import sys

from certgrid.containment import *
from certgrid.paths import count, save

seed, part = map(int, sys.argv[1:3])
parts = 2       # every copy searches one half of the drawn moments; copy 0 also searches the other half (PART 1)
D, rng = load_data(seed), np.random.default_rng([seed, 90])
PAIRS, ONE, s = list(itertools.combinations(range(10), 2)), [(e,) for e in range(10)], (frozenset(), frozenset())
order, out, tried, moments = rng.permutation(D["test"][::4])[part::parts], [], {}, 0
for i in order:
    if moments == count("scale_attacks", 2 * seed + part):
        break
    sc = Containment(D, seed, int(i))
    if sc.loading(s) > 1:
        continue
    moments += 1
    ck, z = Checker(sc, s), sc.readings(s, np.random.default_rng([seed, int(i)]))
    bdd = 1.25 * ck.estimate(z)[1]
    for a in sc.left(s):
        ld = sc.loading(sc.step(s, a))
        if not 1.02 < ld < 9:
            continue
        ways = []
        for C in PAIRS:
            q = ck.lie(a, C, 0.985)
            if q is not None:
                ways.append((q[1], C))
        t = tried.setdefault(a[1], [0, 0])
        t[0] += 1
        t[1] += any(w[0] <= 1 for w in ways)
        for p, C in sorted(ways)[:3]:                              # the three most convincing lies
            if p > 1:
                continue
            q = ck.lie(a, C, 0.9 * 0.985)
            q = q if q is not None and q[1] <= 1 else ck.lie(a, C, 0.985)
            y = z + q[0] * np.isin(OWN, C)
            out.append(dict(i=int(i), line=a[1], pair=C, load=ld, plain=ck.plain(y, a, bdd), margin=ck.plain(y, a, bdd, 0.9), gate=ck.certify(y, a, PAIRS), gate1=ck.certify(y, a, ONE)))
save(f"scale_attacks_{seed}_{part}", dict(rows=out, moments=moments, tried=tried))
print(seed, part, "moments", moments, "line: harmful, hideable", tried, "attacks", len(out), {k: sum(r[k] for r in out) for k in ("plain", "margin", "gate", "gate1")}, flush=True)
