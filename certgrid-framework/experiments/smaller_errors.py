"""Why safe openings are blocked with one line already out: what smaller error limits and less meter noise would unlock.
python -m experiments.smaller_errors SEED   (first 12 such moments of combined_campaign, gate expects any two liars)"""
import collections
import itertools
import sys

from certgrid.containment import *
from certgrid.paths import load, save

seed = int(sys.argv[1])
D, P, c = load_data(seed), list(itertools.combinations(range(10), 2)), collections.Counter()
for r in [r for r in load(f"combined_campaign_{seed}") if r["out"]][:12]:
    sc = Containment(D, seed, r["i"])
    sc.start = s = (frozenset(r["out"]), frozenset())
    ck, z, t = Checker(sc, s), sc.readings(s, np.random.default_rng(0)), sc.truth(s)[1][COLS]
    safe = [a for a in sc.left(s) if sc.loading(sc.step(s, a)) <= 1 and ck.after(a) is not None]
    b = [a for a in safe if not ck.certify(z, a, P)]
    c["safe"] += len(safe)
    c["blocked"] += len(b)
    for name, noise, eps, eta in (("noise/5", .2, 1, 1), ("reading limits/2", 1, .5, 1), ("after-step limits/2", 1, 1, .5), ("both limits/2", 1, .5, .5), ("all three", .2, .5, .5)):
        q = Checker(sc, s)
        q.eps = q.eps * eps
        q.kap = KAP * noise
        for a in b:
            W, f0, m, cap, _, inn = ck.after(a)
            cap = np.sqrt(np.maximum((g.rate - ck.eta[a] * eta) ** 2 - m ** 2, 0))
            q._after[a] = (W, f0, m, cap, [l for l in range(L) if inn[l]], inn)
            V, v0, vc = ck.volt(a)
            q._volt[a] = V, v0, VLIM - (VLIM - vc) * eta
        c[name] += sum(q.certify(t + (z - t) * noise, a, P) for a in b)
save(f"smaller_errors_{seed}", dict(c))
print(seed, dict(c), flush=True)
