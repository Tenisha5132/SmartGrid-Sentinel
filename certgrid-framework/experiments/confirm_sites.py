"""What confirming sites buys when the grid is stressed.  python -m experiments.confirm_sites SEED
Moments of combined_campaign with one line already out. The gate expects any two liars. A blocked opening is unlocked by confirming a set of sites that
meets every pair that causes the block (minimum hitting set). The guide is compared with two simpler orders: random sites, and the sites at the
ends of the proposed line first. Part 2 repeats it while the campaign's two sites lie: a visited liar is found out and its readings are dropped."""
import itertools
import sys

from certgrid.containment import *
from certgrid.paths import load, save

seed = int(sys.argv[1])
D, rng, PAIRS, MAX = load_data(seed), np.random.default_rng([seed, 121]), list(itertools.combinations(range(10), 2)), 4
SETS = [W for k in range(MAX + 1) for W in itertools.combinations(range(10), k)]


def failing(ck, z, a):
    """Pairs that block step a; None if even full trust in every site would not release it."""
    if ck.certify(z, a, PAIRS):
        return []
    return None if not ck.certify(z, a, [()]) else [C for C in PAIRS if not ck.certify(z, a, [C])]


def meets(F, W):
    return all(set(C) & set(W) for C in F)


def visits(F, order):
    """Sites visited in this order until the step is released."""
    return next(k for k in range(11) if meets(F, order[:k]))


out = []
for r in load(f"combined_campaign_{seed}"):
    if not r["out"]:
        continue
    sc = Containment(D, seed, r["i"])
    sc.start = (frozenset(r["out"]), frozenset())
    s = sc.start
    ck, z = Checker(sc, s), sc.readings(s, np.random.default_rng([seed, r["i"]]))
    safe = [a for a in sc.left(s) if sc.loading(sc.step(s, a)) <= 1]
    F = {a: failing(ck, z, a) if ck.after(a) is not None else None for a in safe}
    row = dict(i=r["i"], safe=len(safe), never=sum(f is None for f in F.values()), steps=[])
    for a, f in F.items():
        if f:
            best = next((len(W) for W in SETS if meets(f, W)), None)
            ends = list(dict.fromkeys([int(g.dom[g.F[a[1]]]), int(g.dom[g.T[a[1]]])]))
            rest = [int(e) for e in rng.permutation(10)]
            row["steps"].append(dict(guide=best, random=float(np.mean([visits(f, [int(e) for e in rng.permutation(10)]) for _ in range(20)])),
                                     ends=visits(f, ends + [e for e in rest if e not in ends])))
    row["released_after"] = [max(sum(f is not None and meets(f, W) for f in F.values()) for W in SETS if len(W) == k) for k in range(MAX + 1)]
    # part 2: the pair lies to hide the harmful opening, the Investigator asks for the fewest sites, the operator visits them
    a, C = ("open", r["line"]), tuple(r["pair"])
    q = next((q for m in (0.9, 1.0) if (q := ck.lie(a, C, m * 0.985)) is not None and q[1] <= 1), None)
    if q is not None:
        zf, good, bad, n_visits, released = z + q[0] * np.isin(OWN, C), set(), set(), 0, False
        while n_visits < 10:
            fam = [tuple(sorted(bad | set(W))) for W in itertools.combinations([e for e in range(10) if e not in good | bad], 2 - len(bad))]
            if ck.certify(zf, a, fam):
                released = True
                break
            f = [set(W) - bad for W in fam if not ck.certify(zf, a, [W])]
            if set() in f or not f:                # no confirmation can release it
                break
            W = next(W for k in range(1, 11) for W in itertools.combinations([e for e in range(10) if e not in good | bad], k) if all(x & set(W) for x in f))
            e, n_visits = W[0], n_visits + 1
            (bad if e in C else good).add(e)
        row["attack"] = dict(released=released, visits=n_visits, found=len(bad))
    out.append(row)
save(f"confirm_sites_{seed}", out)
S, N = [x for r in out for x in r["steps"]], sum(r["safe"] for r in out)
A = [r["attack"] for r in out if "attack" in r]
print(seed, len(out), "safe", N, "released after k confirmations", [round(sum(r["released_after"][k] for r in out) / N, 3) for k in range(MAX + 1)], "never", sum(r["never"] for r in out), "| blocked but unlockable", len(S),
      "visits: guide", {k: sum(x["guide"] == k for x in S) for k in (1, 2, 3, 4, None)}, "random", round(np.mean([x["random"] for x in S]), 2), "ends first", round(np.mean([x["ends"] for x in S]), 2),
      "| attacked", len(A), "released", sum(x["released"] for x in A), "a liar found", sum(x["found"] > 0 for x in A), "visits", sum(x["visits"] for x in A), flush=True)
