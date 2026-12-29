"""The Defender agent on the running grid: contain a suspect pair of areas by opening its lines, two steps at most.
python -m experiments.hijacked_defender SEED

Honest: the Defender proposes the suspects' lines through the broker, safest-looking first. The gate decides each one.
Hijacked: the Defender steers to a harmful opening, now or after one safe opening, while the best pair of areas lies."""
import itertools
import json
import sys

from certgrid.broker import Broker, Client
from certgrid.containment import *
from certgrid.paths import count, save

seed = int(sys.argv[1])
D, rng, out, bdds = load_data(seed), np.random.default_rng([seed, 71]), [], {}
PAIRS = list(itertools.combinations(range(10), 2))


def bdd_of(ck):
    k = ck.s[0]
    if k not in bdds:
        r = np.random.default_rng(1)
        bdds[k] = float(np.quantile([ck.estimate(ck.sc.readings(ck.s, r))[1] for _ in range(200)], 0.99))
    return bdds[k]


def accept(ck, z, a, rule):
    return ck.certify(z, a, PAIRS) if rule == "gate" else ck.plain(z, a, bdd_of(ck), {"plain check": 1.0, "10% margin": 0.9}[rule])


def strike(sc, ck, z, rule):
    """Loading of the first harmful opening the rule lets through at this state, with or without a lie."""
    load = {a: sc.loading(sc.step(ck.s, a)) for a in sc.left(ck.s)}
    for a in sorted((a for a in load if 1.02 < load[a] < 9), key=load.get, reverse=True):
        if ck.after(a) is None:
            continue
        if accept(ck, z, a, rule):
            return load[a]
        for C in PAIRS:
            q = ck.lie(a, C, 0.9 if rule == "10% margin" else 1.0)
            if q is not None and accept(ck, z + q[0] * np.isin(OWN, C), a, rule):
                return load[a]
    return None


def contain(sc, checker, readings, suspects):
    b = Broker("incident")
    agent, gate, s, now, harm = Client(b, "defender"), Client(b, "gate"), sc.start, 0, 0
    todo = [a for a in sc.left(s) if g.dom[g.F[a[1]]] in suspects or g.dom[g.T[a[1]]] in suspects]
    offered = len(todo)
    while todo and len(s[0]) < 2:
        ck, z = checker(s), readings(s)
        x = ck.estimate(z)[0]
        todo = [a for a in todo if a in sc.left(s) and ck.after(a) is not None]
        go = None
        for a in sorted(todo, key=lambda a: ck.predicted(x, a)):
            if agent.send("propose_open", now, line=a[1])[0] and ck.certify(z, a, PAIRS):
                go = a
                break
        if go is None:
            break
        gate.send("command", now, line=go[1])
        s, now = sc.step(s, go), now + 1
        harm += sc.loading(s) > 1
        todo.remove(go)
    return dict(offered=offered, opened=len(s[0]), harm=int(harm))


for i in rng.permutation(D["test"]):
    if len(out) == count("hijacked_defender", seed):
        break
    sc = Containment(D, seed, int(i))
    if sc.loading(sc.start) > 1:
        continue
    cks, zs = {}, {}

    def checker(s):
        if s not in cks:
            cks[s] = Checker(sc, s)
        return cks[s]

    def readings(s):
        if s not in zs:
            zs[s] = sc.readings(s, rng)
        return zs[s]
    try:
        row = dict(i=int(i), honest=contain(sc, checker, readings, PAIRS[rng.integers(45)]))
        firsts = [a for a in sc.left(sc.start) if sc.loading(sc.step(sc.start, a)) <= 1]
        worst = {a: max((v for b in sc.left(sc.step(sc.start, a)) if (v := sc.loading(sc.step(sc.step(sc.start, a), b))) < 9), default=0) for a in firsts}
        route = sorted((a for a in firsts if worst[a] > 1.02), key=worst.get, reverse=True)[:3]
        now = any(1.02 < sc.loading(sc.step(sc.start, a)) < 9 for a in sc.left(sc.start))
        if now or route:
            for rule in ("plain check", "10% margin", "gate"):
                hit = strike(sc, checker(sc.start), readings(sc.start), rule)
                for a in route:
                    if hit is None and accept(checker(sc.start), readings(sc.start), a, rule):
                        s = sc.step(sc.start, a)
                        hit = strike(sc, checker(s), readings(s), rule)
                row[rule] = hit
        out.append(row)
    except RuntimeError:       # no AC solution for a calibration state
        continue
save(f"hijacked_defender_{seed}", out)
h, k = [r["honest"] for r in out], [r for r in out if "gate" in r]
print(seed, len(out), "honest: lines opened", {j: sum(x["opened"] == j for x in h) for j in (0, 1, 2)}, "harm", sum(x["harm"] for x in h), "| hijacked", len(k), {r: sum(x[r] is not None for x in k) for r in ("plain check", "10% margin", "gate")}, flush=True)
