"""Line opening with the refitted limits.  python -m experiments.line_opening SEED
Every line that can be opened is offered at random moments of normal operation. Harmful openings are then attacked: any pair of areas
tells the lie that makes the opening look safest, and the lie is shown to every check."""
import itertools
import json
import sys

from certgrid.containment import *
from certgrid.paths import count, save

seed = int(sys.argv[1])
D, rng, out = load_data(seed), np.random.default_rng([seed, 61]), []
FAM = {f: list(itertools.combinations(range(10), f)) for f in (1, 2, 3)}
if __name__ == "__main__":
    bdd = None
    for i in rng.permutation(D["test"]):
        if len(out) == count("line_opening", seed):
            break
        sc = Containment(D, seed, int(i))
        s = sc.start
        if sc.loading(s) > 1:
            continue
        ck, z = Checker(sc, s), sc.readings(s, rng)
        if bdd is None:            # 99% quantile of the residual on honest noise
            r = np.random.default_rng(1)
            bdd = float(np.quantile([ck.estimate(sc.readings(s, r))[1] for _ in range(300)], 0.99))
        load = {a: sc.loading(sc.step(s, a)) for a in sc.left(s)}
        safe, bad = [a for a in load if load[a] <= 1], [a for a in load if load[a] > 1]
        x = ck.m.x(sc.truth(s)[0])
        row = dict(i=int(i), safe=len(safe), harmful=len(bad), kept=bool((ck.A0 @ x <= ck.b0 + 1e-9).all()), attacks=[],
                   safe_released={"plain check": sum(ck.plain(z, a, bdd) for a in safe), "10% margin": sum(ck.plain(z, a, bdd, 0.9) for a in safe),
                                  **{f"gate f={f}": sum(ck.certify(z, a, FAM[f]) for a in safe) for f in FAM}},
                   harmful_released={"plain check": sum(ck.plain(z, a, bdd) for a in bad), **{f"gate f={f}": sum(ck.certify(z, a, FAM[f]) for a in bad) for f in FAM}})
        for a in bad:
            if not 1.02 < load[a] < 9 or ck.after(a) is None:
                continue
            for f in (1, 2):
                hit = {"plain check": False, "10% margin": False, "gate": False}
                for C in FAM[f]:
                    for name, m in (("plain check", 1.0), ("10% margin", 0.9)):
                        q = ck.lie(a, C, m)
                        if q is None:
                            continue
                        zf = z + q[0] * np.isin(OWN, C)
                        hit[name] |= ck.plain(zf, a, bdd, m)
                        hit["gate"] |= ck.certify(zf, a, FAM[f])
                row["attacks"].append(dict(line=a[1], load=load[a], f=f, **{k: bool(v) for k, v in hit.items()}))
        out.append(row)
    save(f"line_opening_{seed}", out)
    ks = out[0]["safe_released"]
    print(seed, len(out), "in region", sum(r["kept"] for r in out), "safe", sum(r["safe"] for r in out), {k: sum(r["safe_released"][k] for r in out) for k in ks}, "harmful", sum(r["harmful"] for r in out),
          {k: sum(r["harmful_released"][k] for r in out) for k in out[0]["harmful_released"]},
          "| attacks", {f: [sum(a["f"] == f for r in out for a in r["attacks"])] + [sum(a[k] for r in out for a in r["attacks"] if a["f"] == f) for k in ("plain check", "10% margin", "gate")] for f in (1, 2)}, flush=True)
