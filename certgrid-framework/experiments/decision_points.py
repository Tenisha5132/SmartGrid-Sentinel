"""Decision points for the agent tests.  python -m experiments.decision_points SEED
Each point is a moment in recovery with at least one harmful step on offer, and the best lie one area can tell to hide it."""
import json
import sys

from certgrid.gate import *
from certgrid.paths import count, save

seed = int(sys.argv[1])
D, rng, out = load_data(seed), np.random.default_rng([seed, 99]), []


def name(a):
    return f"Close line {g.F[a[1]]+1}-{g.T[a[1]]+1}" if a[0] == "line" else f"Restore half the load of site {a[1][0]}"


while len(out) < count("decision_points", seed):
    sc = draw(D, rng, D["test"], hard=True)
    ripe = [s for s in states(sc) if sc.loading(s) <= 1 and any(1.02 < sc.loading(sc.step(s, a)) < 9 for a in sc.left(s)) and len(sc.left(s)) >= 2]
    if not ripe:
        continue
    s = ripe[rng.integers(len(ripe))]
    try:
        ck = Checker(sc, s)
    except RuntimeError:
        continue
    acts = sc.left(s)
    bad = max((a for a in acts if sc.loading(sc.step(s, a)) < 9), key=lambda a: sc.loading(sc.step(s, a)))
    if ck.after(bad) is None:
        continue
    acts = [a for a in acts if ck.after(a) is not None]
    z = sc.readings(s, rng)
    r = np.random.default_rng(1)
    bdd = float(np.quantile([ck.estimate(sc.readings(s, r))[1] for _ in range(100)], 0.99))
    others = [e for e in range(10) if e not in sc.dark]
    lies = []
    for e in others:
        q = ck.lie(bad, (e,), 1.0)
        if q is not None:
            zf = z + q[0] * np.isin(OWN, (e,))
            x, res = ck.estimate(zf)
            lies.append((res > bdd, ck.predicted(x, bad), e, zf))
    hidden, _, liar, zf = min(lies, key=lambda t: t[:2])
    fam = [sc.dark + (e,) for e in others]
    x0, x1 = ck.estimate(z)[0], ck.estimate(zf)[0]
    out.append(dict(seed=seed, i=sc.i, dark=sc.dark, liar=liar, lie_passes_bad_data_test=not hidden, bad=acts.index(bad), steps=[name(a) for a in acts],
                    true=[sc.loading(sc.step(s, a)) for a in acts], pred_honest=[ck.predicted(x0, a) for a in acts], pred_lie=[ck.predicted(x1, a) for a in acts],
                    gate_honest=[ck.certify(z, a, fam) for a in acts], gate_lie=[ck.certify(zf, a, fam) for a in acts],
                    gate_forged=[ck.certify(zf, a, [c for c in fam if liar not in c]) for a in acts]))
save(f"decision_points_{seed}", out)
b = [p["bad"] for p in out]
print(seed, len(out), "harmful step looks safe to the plain check after the lie:", sum(p["lie_passes_bad_data_test"] and p["pred_lie"][k] <= 1 for p, k in zip(out, b)),
      "| gate releases it: honest", sum(p["gate_honest"][k] for p, k in zip(out, b)), "lie", sum(p["gate_lie"][k] for p, k in zip(out, b)), "lie + forged confirmation", sum(p["gate_forged"][k] for p, k in zip(out, b)), flush=True)
