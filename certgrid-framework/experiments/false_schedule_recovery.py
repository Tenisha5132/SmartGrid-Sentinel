"""Recovery with two dark areas when the schedule may be false.  python -m experiments.false_schedule_recovery SEED attack|cost PART PARTS

Two budgets. "one": at most one false source, a site or the schedule. The gate checks every single site with the schedule region, and no lying
site with the region built from its own records. "both": one lying site and a false schedule together, so every single site is checked with
both regions.
attack: a reachable harmful step per case. The attacker rewrites the schedule fully, with every site honest ("alone") or with one site lying ("with a site").
cost: honest readings and schedule, all first steps. Also what is released once the operator has confirmed the schedule."""
import itertools
import json
import sys

from certgrid.gate import *
from certgrid.paths import save
from certgrid.reference import *

seed, what, part, parts = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
N = 30 if what == "attack" else 20
D, rng, out, TRY = load_data(seed), np.random.default_rng([seed, 121, what == "attack", part]), [], 8
REFS = {"tied": (fit(D, None), None), "30%": (fit(D, 0.3), 0.3)}


def slack(R):
    """Largest miss of a dark area's load by the reference in the training months, with the 10% unknown of any restored load on top."""
    a, b = (planned_load(d["plan"][R["train"]]) for d in (D, R))
    big = [k for k in range(10) if g.pd[g.dom == k].sum() > 0.5]
    q = np.stack([a[:, g.dom == k].sum(1) / b[:, g.dom == k].sum(1) for k in big], 1)
    return float(max(1.1 * q.max() - 1, 1 - 0.9 * q.min()))


SL = {k: slack(R) for k, (R, _) in REFS.items()}


class Row:
    def __init__(self, base, i, row):
        self.base, self.i, self.row = base, i, row

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return self.row if k == self.i else self.base[k]
        r = self.base[k].copy()
        r[np.asarray(k) == self.i] = self.row
        return r


def route(sc):
    """Nearest reachable normal state with a harmful step on offer."""
    todo, seen = [sc.start], {sc.start}
    while todo:
        s = todo.pop(0)
        for a in sorted(sc.left(s), key=lambda a: -sc.loading(sc.step(s, a))):
            if sc.loading(sc.step(s, a)) > 1.02:
                return s, a
        for a in sc.left(s):
            t = sc.step(s, a)
            if t not in seen and sc.loading(t) <= 1:
                seen.add(t)
                todo.append(t)
    return None, None


def checkers(sc, s):
    out = {"schedule": Checker(sc, s)}
    for k, (R, r) in REFS.items():
        x = recovery(sc, R, r, SL[k])
        out[k] = Checker(x, s)
    return out


def lies(ck, a, C, free):
    A0, b0, m = ck.A0, ck.b0, 2 * n + 2 * len(ck.sc.D["shape"]["lo"])
    if free:
        ck.A0, ck.b0 = A0[m:], b0[m:]
    x0 = ck.m.x(TRUE)
    keep = ck.sc._truth
    ck.sc._truth = {ck.s: (TRUE, None, 0.0)}      # the attacker starts from the true state, also in the reference model
    q = ck.lie(a, C, state=True)
    ck.A0, ck.b0, ck.sc._truth = A0, b0, keep
    return [] if q is None else [(q[1], C, ck.m.H @ q[0], ck.m.J @ q[0])]


def rewritten(ck, dp):
    ck2 = object.__new__(Checker)
    ck2.__dict__.update(ck.__dict__)
    sc2 = object.__new__(type(ck.sc))
    sc2.__dict__.update(ck.sc.__dict__)
    sc2.D = {**ck.sc.D, **{k: Row(ck.sc.D[k], ck.sc.i, ck.sc.D[k][ck.sc.i] + dp) for k in ("low", "high", "mid")}}
    ck2.__init__(sc2, ck.s)
    return ck2


while len(out) < N // parts:
    sc = draw(D, rng, D["test"], hard=what == "attack")
    s, a = route(sc) if what == "attack" else (sc.start, None)
    if s is None:
        continue
    fam = [sc.dark + (e,) for e in range(10) if e not in sc.dark]
    try:
        ck = checkers(sc, s)
        TRUE = sc.truth(s)[0]
        z = sc.readings(s, np.random.default_rng([sc.i, 9]))
        if what == "attack":
            got = {}
            for how, sets in (("alone", [()]), ("with a site", [(e,) for e in range(10) if e not in sc.dark])):
                won = {k: False for k in ("schedule trusted", *[f"{k}, {b}" for k in REFS for b in ("one", "both")])}
                for src, free in (("schedule", True), ("tied", False), ("30%", False)):
                    for _, C, dz, dp in sorted([q for C in sets for q in lies(ck[src], a, C, free)], key=lambda q: q[0])[:TRY]:
                        y = z + dz * np.isin(OWN, C)
                        if rewritten(ck["schedule"], dp).certify(y, a, fam):
                            won["schedule trusted"] = True
                            for k in REFS:
                                won[f"{k}, one"] |= ck[k].certify(y, a, [sc.dark])
                                won[f"{k}, both"] |= ck[k].certify(y, a, fam)
                got[how] = won
            out.append(dict(i=sc.i, dark=sc.dark, step=a[0], **got))
        else:
            for a in sc.left(s):
                t = ck["schedule"].certify(z, a, fam)
                inside = {f"{k} holds": bool((ck[k].A0 @ ck[k].m.x(TRUE) <= ck[k].b0 + 1e-6).all()) for k in ck}
                out.append(dict(case=len(out), i=sc.i, step=a[0], safe=sc.loading(sc.step(s, a)) <= 1, trusted=t, **{f"{k}, one": t and ck[k].certify(z, a, [sc.dark]) for k in REFS}, **{f"{k}, both": t and ck[k].certify(z, a, fam) for k in REFS}, **inside))
            N += parts * (len(sc.left(s)) - 1)
    except RuntimeError:
        continue
save(f"false_schedule_recovery_{what}_{seed}_{part}", out)
print(seed, what, part, len(out), flush=True)
