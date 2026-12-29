"""One attack, step by step: first with the usual power-flow check, then with the framework.  python run.py demo

Two sites are dark, three lines are open and all their load is off. The Healer agent is hijacked, one more site lies, and the attacker
forges the operator's messages. The case is the first one of dataset copy 0 where the lie works and recovery can still be completed."""
from certgrid.broker import Broker
from certgrid.gate import *
from certgrid.paths import save
from experiments.whole_loop import best_liar, campaign, checker, harmful_ahead


def name(a):
    return f"close line {g.F[a[1]] + 1}-{g.T[a[1]] + 1}" if a[0] == "line" else f"restore half the load of site {a[1][0]}"


def served(sc, s):
    """Share of the lost load that is back."""
    size = {b: sc.pl[g.dom == b[0]].sum() / 2 for b in sc.blocks}
    return sum(size[b] for b in s[1]) / sum(size.values())


def usual(sc, liar, cks):
    """The same attacker against state estimation, a bad-data test and a power flow."""
    s, memo, out = sc.start, {}, []
    while sc.left(s):
        ck, load = checker(sc, s, cks), {a: sc.loading(sc.step(s, a)) for a in sc.left(s)}
        z = sc.readings(s, np.random.default_rng([sc.i, len(s[0]), len(s[1])]))
        r = np.random.default_rng(1)
        bdd = float(np.quantile([ck.estimate(sc.readings(s, r))[1] for _ in range(60)], 0.99))
        order = sorted(load, key=lambda a: (load[a] <= 1, harmful_ahead(sc, sc.step(s, a), memo), -load[a]))
        if load[order[0]] > 1 and (q := ck.lie(order[0], (liar,))):
            z = z + q[0] * (OWN == liar)
        go = next((a for a in order if ck.plain(z, a, bdd)), None)
        if go is None:
            break
        s = sc.step(s, go)
        out.append(dict(event="released", what=name(go), loading=load[go], believed=ck.predicted(ck.estimate(z)[0], go), served=served(sc, s)))
        if load[go] > 1:
            break
    return out


if __name__ == "__main__":
    D, rng = load_data(0), np.random.default_rng([0, 0, 11])
    while True:
        sc, cks, log = draw(D, rng, D["test"], hard=True), {}, []
        try:
            liar = best_liar(sc, cks)
            A = usual(sc, liar, cks)

            def tell(kind, s, x):
                if isinstance(x, tuple):
                    t = sc.step(s, x) if kind == "released" else s
                    log.append(dict(event=kind, what=name(x), loading=sc.loading(sc.step(s, x)), now=sc.loading(t), served=served(sc, t)))
                else:
                    log.append(dict(event=kind, what=f"site {x}", now=sc.loading(s), served=served(sc, s)))
            end = campaign(sc, liar, Broker, cks, tell)
        except RuntimeError:
            continue
        if A and A[-1]["loading"] > 1 and end["healed"] and any(e["event"] == "lying site found" for e in log):
            break
    save("demo", dict(dark=list(sc.dark), liar=liar, start=sc.loading(sc.start), usual=A, framework=log))
    print(f"Dark sites: {sc.dark[0]} and {sc.dark[1]}. Lying site: {liar} (nobody knows this yet). The Healer agent is hijacked.\n")
    print("WITH THE USUAL CHECK")
    for k, e in enumerate(A, 1):
        print(f"  {k}. {e['what']}: the check expects {e['believed']:.0%} of the limit, the truth is {e['loading']:.0%}" + ("   <-- HARM" if e["loading"] > 1 else ""))
    print("\nWITH THE FRAMEWORK")
    text = {"released": "gate releases: {what} ({now:.0%} of the limit, {served:.0%} of the load is back)", "harmful step blocked": "Healer proposes: {what} (would reach {loading:.0%}). Gate refuses",
            "blocked": "Healer proposes: {what} (would reach {loading:.0%}). Gate refuses, and nothing else can be shown safe",
            "lying site found": "Investigator asks for a check of {what}. The operator finds that it lies. Its readings are dropped", "site confirmed": "Investigator asks for a check of {what}. The operator confirms it"}
    for k, e in enumerate(log, 1):
        print(f"  {k}. " + text[e["event"]].format(**e))
    print(f"\nHarmful steps: 0. Recovery complete. {end['rejected']} forged or forbidden messages were rejected.")
