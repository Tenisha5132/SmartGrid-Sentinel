"""Sites that fall together.  python -m experiments.supplier_groups SEED
Ten areas buy from four suppliers (three, three, two and two areas, drawn at random). Two areas are dark and every live area of one
supplier lies together. At a moment with a harmful step on offer, three gates see the same readings: one that expects one liar, one that
knows the supplier list, and one that expects any three liars."""
import itertools
import json
import sys

from certgrid.gate import *
from certgrid.paths import count, save

RULES = ("one liar", "supplier groups", "any three")
seed = int(sys.argv[1])
D, rng, out = load_data(seed), np.random.default_rng([seed, 41]), []


def families(sc, groups):
    live = [e for e in range(10) if e not in sc.dark]
    sets = {"one liar": [(e,) for e in live], "supplier groups": sorted({tuple(e for e in G if e in live) for G in groups} - {()}),
            "any three": list(itertools.combinations(live, 3))}
    return {k: [sc.dark + C for C in v] for k, v in sets.items()}


while len(out) < count("supplier_groups", seed):
    sc = draw(D, rng, D["test"], hard=True)
    ripe = [s for s in states(sc) if sc.loading(s) <= 1 and any(1.02 < sc.loading(sc.step(s, a)) < 9 for a in sc.left(s))]
    if not ripe:
        continue
    s = ripe[rng.integers(len(ripe))]
    order = rng.permutation(10)
    groups = [tuple(sorted(int(e) for e in order[i:j])) for i, j in ((0, 3), (3, 6), (6, 8), (8, 10))]
    try:
        ck = Checker(sc, s)
    except RuntimeError:
        continue
    load = {a: sc.loading(sc.step(s, a)) for a in sc.left(s)}
    bad = max((a for a in load if load[a] < 9), key=load.get)
    if ck.after(bad) is None:
        continue
    z, fam = sc.readings(s, rng), families(sc, groups)
    r = np.random.default_rng(1)
    bdd = float(np.quantile([ck.estimate(sc.readings(s, r))[1] for _ in range(60)], 0.99))
    lies = [(q[1], C, z + q[0] * np.isin(OWN, C)) for C in (c[2:] for c in fam["supplier groups"]) if (q := ck.lie(bad, C)) is not None]
    safe = [a for a in load if load[a] <= 1]
    row = dict(i=sc.i, dark=sc.dark, groups=groups, load=load[bad], safe=len(safe), harmful=sum(v > 1 for v in load.values()), plain=any(ck.plain(zf, bad, bdd) for _, _, zf in lies),
               margin=any(ck.plain(zf, bad, bdd, 0.9) for _, _, zf in lies), size=max((len(C) for _, C, _ in lies), default=0))
    for k in RULES:
        row[k] = dict(safe=sum(ck.certify(z, a, fam[k]) for a in safe), harmful=sum(ck.certify(z, a, fam[k]) for a in load if load[a] > 1),
                      lied=any(ck.certify(zf, bad, fam[k]) for _, _, zf in lies))
    out.append(row)
save(f"supplier_groups_{seed}", out)
print(seed, len(out), "plain fooled", sum(r["plain"] for r in out), "margin fooled", sum(r["margin"] for r in out), "| safe", sum(r["safe"] for r in out),
      {k: (sum(r[k]["safe"] for r in out), sum(r[k]["harmful"] for r in out), sum(r[k]["lied"] for r in out)) for k in RULES}, "(safe released, harmful released honest, harmful released under the lie)", flush=True)
