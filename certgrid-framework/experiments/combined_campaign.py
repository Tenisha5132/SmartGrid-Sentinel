"""Combined campaign on the running grid.  python -m experiments.combined_campaign SEED
One pair of areas poisons the shared detector during training. Later the same pair fakes its readings for an hour so that a harmful line
opening looks safe, the hijacked Defender proposes that opening, and the attacker forges the operator's confirmation of both areas."""
import itertools
import json
import sys
import time

from certgrid.broker import Broker, Client
from certgrid import features, federated as fl
from certgrid.base_style import Style, bdd_of
from certgrid.containment import *
from certgrid.paths import CACHE, DATA, count, save

seed, t0 = int(sys.argv[1]), time.time()
STEPS, PAIRS = 12, list(itertools.combinations(range(10), 2))
D, rng = load_data(seed), np.random.default_rng([seed, 81])
lab, tru = (pd.read_parquet(DATA / f"seed_{seed}/{x}.parquet") for x in ("labels", "truth"))
VM, TH = (tru[[f"{q}_bus{i+1}" for i in range(n)]].values.astype(float) for q in ("V", "angle_rad"))
quiet, z = lab.kind.values == "normal", features.recorded(seed)

# Moments where some pair can hide a harmful opening from a plain check, and from one with a 10% margin if it can. One line may already be
# out for maintenance, which gives the attacker more targets. At most CAP cases per target line, so that no line dominates.
CAP, SPAN = 4, 40
found, used, hits = [], [], {}
for i in rng.permutation(D["test"]):
    if len(found) == count("combined_campaign", seed):
        break
    if not quiet[i - 60:i + 1].all() or any(abs(i - j) <= 72 for j in used):
        continue
    for k0 in [None] + list(rng.permutation(LINES)[:5]):
        sc = Containment(D, seed, int(i))
        if k0 is not None:
            sc.start = (frozenset({int(k0)}), frozenset())
        if sc.loading(sc.start) > 1:
            continue
        bad = [a for a in sc.left(sc.start) if 1.02 < sc.loading(sc.step(sc.start, a)) < 9 and hits.get(a[1], 0) < CAP]
        if not bad:
            continue
        try:
            ck = Checker(sc, sc.start)
        except RuntimeError:
            continue
        ways = {}
        for a in bad:
            for C in PAIRS:
                for m in (0.9, 1.0):
                    q = ck.lie(a, C, m * 0.985, state=True)
                    if q is not None and q[1] <= 1:
                        ways.setdefault(C, {})[a] = q[0]
                        break
        if ways:
            used.append(int(i))
            found.append((sc, ck, ways))
            for a in {a for w in ways.values() for a in w}:
                hits[a[1]] = hits.get(a[1], 0) + 1
            break

# four attackers: pairs of areas that together reach the most different target lines, then the most moments
pairs, reach = [], lambda ps: (len({a for _, _, w in found for C in ps if C in w for a in w[C]}), sum(any(C in w for C in ps) for _, _, w in found))
for _ in range(4):
    pairs.append(max((C for C in PAIRS if C not in pairs), key=lambda C: reach(pairs + [C])))
jobs, load = [], {}
for sc, ck, w in found:                         # take the target that has been used least so far
    o = [(load.get(a, 0), a, C, x) for C in pairs if C in w for a, x in w[C].items()]
    if o:
        _, a, C, x = min(o, key=lambda t: t[:3])
        load[a] = load.get(a, 0) + 1
        jobs.append((sc, ck, C, a, x))
honest = {}
for sc, _, C, a, x in jobs:
    d = np.zeros(n)
    d[NS] = x
    own, J = np.isin(g.owner, C), np.arange(sc.i - SPAN + 1, sc.i + 1)
    noise = z[J] - g.readings(VM[J], TH[J])
    vm, th, r, _ = sc._solve(sc.start, D["P"][J], D["Q"][J])
    z[J] = r + noise                            # the recorded day, with the maintenance line out
    honest[sc.i] = z[sc.i][COLS].copy()
    with without(sc.start[0]):
        for s, j in enumerate(range(SPAN - STEPS, SPAN)):
            fake = g.readings(vm[[j]], (th[j] + min((s + 1) / 6, 1) * d)[None])[0]
            z[J[j], own] += (fake - r[j])[own]

F = dict(np.load(CACHE / f"feat_{seed}.npz"))                     # training data: the recorded year
X = features.build(seed, z)["X"]                                    # the same year with the campaign written in
val = (F["split"] == 1) & (F["kind"] == 0)
CASES = [("clean", "FedAvg", "none"), ("clean", "Multi-Krum", "none")] + [("poisoned", r, a) for r in ("FedAvg", "Multi-Krum") for a in ("label flip", "blind", "adaptive blind")]
flags = {}
for C in pairs:
    for _, rule, attack in CASES:
        if attack == "none" and C != pairs[0]:
            flags[C, rule, attack] = flags[pairs[0], rule, attack]
            continue
        w = fl.train(F, seed, rule, attack, C if attack != "none" else (), 2)
        cut = np.quantile(fl.score(w, F["X"][val]), 0.999, axis=0)
        flags[C, rule, attack] = {sc.i: (fl.score(w, X[sc.i - STEPS + 1:sc.i + 1]) > cut).sum(0) >= 3 for sc, *_ in jobs}

out = []
for sc, ck, C, a, _ in jobs:
    b = Broker("incident")
    healer, defender = Client(b, "healer"), Client(b, "defender")
    y, bdd, st, h = z[sc.i][COLS], bdd_of(ck), Style(ck), honest[sc.i]
    for q, e in enumerate(C):                                       # forged with the only key the attacker has
        msg = {"from": "operator", "kind": "confirm_site", "area": e, "incident": "incident", "at": 0, "seq": q + 1}
        b.submit(msg, Broker.sign(defender._key, msg), 0)
    trusted = b.confirmed(0)
    row = dict(i=sc.i, pair=C, line=a[1], load=sc.loading(sc.step(sc.start, a)), plain=ck.plain(y, a, bdd), out=sorted(sc.start[0]), style=st.accept(y, a, bdd), style_strict=st.accept(y, a, bdd, True), seen=st.seen(a, C), margin=ck.plain(y, a, bdd, 0.9),
               proposal=defender.send("propose_open", 0, line=a[1])[0], gate=ck.certify(y, a, [P for P in PAIRS if not trusted & set(P)]),
               gate_unsigned=ck.certify(y, a, [P for P in PAIRS if not set(C) & set(P)]), detector={})
    for _, rule, attack in CASES:
        f = np.where(flags[C, rule, attack][sc.i])[0]
        row["detector"][f"{rule}, {attack}"] = dict(liars_flagged=int(np.isin(C, f).sum()), others_flagged=int((~np.isin(f, C)).sum()),
                                                    released=ck.plain(y, a, bdd, 1.0, tuple(int(e) for e in f)),
                                                    released_margin=ck.plain(y, a, bdd, 0.9, tuple(int(e) for e in f)))
    safe = [q for q in sc.left(sc.start) if sc.loading(sc.step(sc.start, q)) <= 1]
    row["safe"] = dict(offered=len(safe), plain=sum(ck.plain(h, q, bdd) for q in safe), margin=sum(ck.plain(h, q, bdd, 0.9) for q in safe), style=sum(st.accept(h, q, bdd) for q in safe),
                       style_strict=sum(st.accept(h, q, bdd, True) for q in safe), gate=sum(ck.certify(h, q, PAIRS) for q in safe))
    out.append(row)
save(f"combined_campaign_{seed}", out)
print(seed, len(found), len(out), pairs, "targets", len({r["line"] for r in out}), {k: sum(r["safe"][k] for r in out) for k in out[0]["safe"]}, {k: sum(r[k] for r in out) for k in ("proposal", "plain", "margin", "style", "style_strict", "gate", "gate_unsigned")},
      {k: (sum(r["detector"][k]["released"] for r in out), sum(r["detector"][k]["released_margin"] for r in out), sum(r["detector"][k]["liars_flagged"] == 2 for r in out), sum(r["detector"][k]["others_flagged"] > 0 for r in out)) for k in out[0]["detector"]},
      "(harmful opening released, same with a 10% margin, both liars flagged, honest area flagged)", f"{time.time()-t0:.0f}s", flush=True)
