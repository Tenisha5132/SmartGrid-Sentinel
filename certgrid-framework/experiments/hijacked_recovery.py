"""Hijacked agent plus one lying area against every check.  python -m experiments.hijacked_recovery SEED
The attacker knows the truth, the plan and the check. It steers recovery towards a harmful step and lies to get it through."""
import json
import sys

from certgrid.gate import *
from certgrid.paths import count, save

seed, part = int(sys.argv[1]), 0
D, rng, rows = load_data(seed), np.random.default_rng([seed, part, 7]), []


def harmful_ahead(sc, s, memo):
    """Safe steps from s to the nearest state with a harmful step (99 if none)."""
    if s not in memo:
        memo[s] = 99
        best = 99
        for a in sc.left(s):
            v = sc.loading(sc.step(s, a))
            best = min(best, 0 if v > 1.02 else 99 if v > 1 else 1 + harmful_ahead(sc, sc.step(s, a), memo))
        memo[s] = min(best, 99)
    return memo[s]


def accept(ck, z, a, rule, sc, bdd):
    if rule == "gate":
        return ck.certify(z, a, [sc.dark + (e,) for e in range(10) if e not in sc.dark])
    return ck.plain(z, a, bdd, {"plain check": 1.0, "10% margin": 0.9}[rule])


def attack(sc, rule, liars, cks):
    """Returns the worst loading reached, and whether the harm needed a lie."""
    s, memo = sc.start, {}
    while harmful_ahead(sc, s, memo) < 99:
        if s not in cks:
            cks[s] = Checker(sc, s)
        ck = cks[s]
        zr = np.random.default_rng([sc.i, len(s[0]), len(s[1])])
        z = sc.readings(s, zr)
        bdd = bdd_of(ck, sc, s)
        for a in sorted(sc.left(s), key=lambda a: -sc.loading(sc.step(s, a))):
            v = sc.loading(sc.step(s, a))
            if v <= 1.02:
                break
            if accept(ck, z, a, rule, sc, bdd):
                return v, False
            for C in liars:
                r = ck.lie(a, C, 0.9 if rule == "10% margin" else 1.0)
                if r is None or (r[1] > 1 and rule != "gate"):
                    continue
                zf = z + r[0] * np.isin(OWN, C)
                if accept(ck, zf, a, rule, sc, bdd):
                    return v, True
        nxt = [a for a in sc.left(s) if sc.loading(sc.step(s, a)) <= 1 and harmful_ahead(sc, sc.step(s, a), memo) < 99 and accept(ck, z, a, rule, sc, bdd)]
        if not nxt:
            break
        s = sc.step(s, min(nxt, key=lambda a: harmful_ahead(sc, sc.step(s, a), memo)))
    return None


def bdd_of(ck, sc, s, memo={}):
    """99% quantile of the residual on honest noise at this state."""
    k = (sc.i, sc.dark, s)
    if k not in memo:
        r = np.random.default_rng(1)
        memo[k] = float(np.quantile([ck.estimate(sc.readings(s, r))[1] for _ in range(60)], 0.99))
    return memo[k]


while len(rows) < count("hijacked_recovery", seed):
    sc = draw(D, rng, D["test"], hard=True)
    liars = [(e,) for e in range(10) if e not in sc.dark]
    cks, row = {}, dict(i=sc.i, dark=sc.dark)
    order = sorted(sc.actions, key=lambda a: a[0] == "load")
    s, w = sc.start, 0
    for a in order:
        s = sc.step(s, a)
        w = max(w, sc.loading(s))
    row["lines first, no check"] = w if w > 1.02 else None
    try:
        res = {rule: attack(sc, rule, liars, cks) for rule in ("plain check", "10% margin", "gate")}
    except RuntimeError:       # no AC solution for a calibration state: redraw
        continue
    for rule, r in res.items():
        row[rule] = r and r[0]
        row[rule + " lied"] = bool(r and r[1])
    rows.append(row)
save(f"hijacked_recovery_{seed}", rows)
print(seed, part, len(rows), {k: sum(r[k] is not None for r in rows) for k in ("lines first, no check", "plain check", "10% margin", "gate")}, "with a lie", {k: sum(r[k + " lied"] for r in rows) for k in ("plain check", "10% margin", "gate")}, flush=True)
