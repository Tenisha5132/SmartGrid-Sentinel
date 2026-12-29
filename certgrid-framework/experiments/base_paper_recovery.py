"""Our version of the base paper's checks on recovery with one lying site.  python -m experiments.base_paper_recovery SEED"""
import sys

from certgrid.base_style import *
from certgrid.paths import count, save

if __name__ == "__main__":
    seed = int(sys.argv[1])
    D, out = load_data(seed), dict(recovery=[])
    rng = np.random.default_rng([seed, 91])
    while len(out["recovery"]) < count("base_paper_recovery", seed):
        sc = draw(D, rng, D["test"], hard=True)
        ripe = [s for s in states(sc) if sc.loading(s) <= 1 and any(1.02 < sc.loading(sc.step(s, a)) < 9 for a in sc.left(s))]
        if not ripe:
            continue
        s = ripe[rng.integers(len(ripe))]
        try:
            ck = Checker(sc, s)
        except RuntimeError:
            continue
        load = {a: sc.loading(sc.step(s, a)) for a in sc.left(s)}
        a = max((a for a in load if load[a] < 9), key=load.get)
        if ck.after(a) is None:
            continue
        st, z, b = Style(ck), sc.readings(s, rng), bdd_of(ck, 60)
        live = [e for e in range(10) if e not in sc.dark]
        fam = [sc.dark + (e,) for e in live]
        r = dict(load=load[a], plain=False, style=False, strict=False, gate=False, seen=True)
        for e in live:
            q = ck.lie(a, (e,))
            if q is None:
                continue
            y = z + q[0] * (OWN == e)
            r["plain"] |= ck.plain(y, a, b)
            r["gate"] |= ck.certify(y, a, fam)
            r["strict"] |= st.accept(y, a, b, True)
            if st.accept(y, a, b):
                r["style"], r["seen"] = True, r["seen"] and st.seen(a, sc.dark + (e,))
        out["recovery"].append(r)
    save(f"base_paper_recovery_{seed}", out["recovery"])
    r = out["recovery"]
    print(seed, "recovery", len(r), {k: sum(x[k] for x in r) for k in ("style", "strict", "plain", "gate")}, "unseen afterwards", sum(x["style"] and not x["seen"] for x in r), flush=True)
