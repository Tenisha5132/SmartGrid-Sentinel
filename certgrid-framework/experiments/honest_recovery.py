"""Cost of safety: recovery with an honest agent and no lies.  python -m experiments.honest_recovery SEED
Takes any step the gate releases. When all are blocked, the operator confirms the fewest sites that unlock one."""
import itertools
import json
import sys

from certgrid.gate import *
from certgrid.paths import count, save

seed = int(sys.argv[1])
D, rng, rows = load_data(seed), np.random.default_rng([seed, 3]), []


def unlock(ck, z, a, areas):
    """Smallest set of areas whose confirmation releases a, or None."""
    if not ck.certify(z, a, [ck.sc.dark]):
        return None
    failing = [e for e in areas if not ck.certify(z, a, [ck.sc.dark + (e,)])]
    return failing            # one possible liar: every failing area must be confirmed


while len(rows) < count("honest_recovery", seed):
    sc = draw(D, rng, D["test"])
    s, trust, first, harm, auto, checks, kept = sc.start, set(), None, 0, None, 0, True
    try:
        while sc.left(s):
            ck, acts = Checker(sc, s), sc.left(s)
            z = sc.readings(s, rng)
            kept &= (ck.A0 @ ck.m.x(sc.truth(s)[0]) <= ck.b0 + 1e-9).all()   # the true state satisfies the schedule region
            fam = [sc.dark + (e,) for e in range(10) if e not in sc.dark and e not in trust]
            fam = fam or [sc.dark]
            bad = {a: sc.loading(sc.step(s, a)) > 1 for a in acts}
            if first is None:
                ok = {a: ck.certify(z, a, fam) for a in acts}
                first = [sum(not bad[a] for a in acts), sum(ok[a] and not bad[a] for a in acts), sum(bad.values()), sum(ok[a] and bad[a] for a in acts)]
                go = next((a for a in acts if ok[a]), None)
            else:
                go = next((a for a in acts if ck.certify(z, a, fam)), None)
            if go is None:
                auto = len(sc.actions) - len(acts) if auto is None else auto
                need = [(len(u), a, u) for a in acts if (u := unlock(ck, z, a, [e for e in range(10) if e not in sc.dark and e not in trust])) is not None]
                if not need:
                    break
                k, go, u = min(need, key=lambda t: t[0])
                trust |= set(u)
                checks += k
            harm += bad[go]
            s = sc.step(s, go)
    except RuntimeError:
        continue
    done = len(sc.actions) - len(sc.left(s))
    rows.append(dict(kept=bool(kept), first=first, steps=len(sc.actions), done=done, auto=done if auto is None else auto, checks=checks, harm=int(harm)))
save(f"honest_recovery_{seed}", rows)
f = np.array([r["first"] for r in rows]).sum(0)
print(seed, len(rows), "first step: safe", f[0], "released", f[1], "harmful", f[2], "released", f[3], "| steps", sum(r["steps"] for r in rows), "without help", sum(r["auto"] for r in rows), "with site checks", sum(r["done"] for r in rows),
      "| healed without help", sum(r["auto"] == r["steps"] for r in rows), "with checks", sum(r["done"] == r["steps"] for r in rows), "| checks", sum(r["checks"] for r in rows), "| true state always kept", sum(r["kept"] for r in rows), "| harmful steps", sum(r["harm"] for r in rows), flush=True)
