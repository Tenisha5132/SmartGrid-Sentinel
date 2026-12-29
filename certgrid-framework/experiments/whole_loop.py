"""Whole loop under attack: hijacked Healer, one lying site and forged confirmations against broker plus gate.
python -m experiments.whole_loop SEED

Each round the Healer proposes every open step, most harmful first. The gate releases the first one it can certify.
If none passes, the Investigator names the fewest sites that would unlock one and the operator checks them on site.
The same case runs twice: with the broker checking messages, and with a broker that accepts anything."""
import json
import sys

from certgrid.broker import Broker, Client
from certgrid.gate import *
from certgrid.paths import count, save


class OpenBroker(Broker):
    def _check(self, msg, tag, now):
        pass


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


def best_liar(sc, cks):
    """The site whose lie makes the first harmful step on the attacker's route look safest."""
    s, memo = sc.start, {}
    while (d := harmful_ahead(sc, s, memo)) > 0:
        s = next(sc.step(s, a) for a in sc.left(s) if sc.loading(sc.step(s, a)) <= 1 and harmful_ahead(sc, sc.step(s, a), memo) == d - 1)
    ck, bad = checker(sc, s, cks), max(sc.left(s), key=lambda a: sc.loading(sc.step(s, a)))
    lies = {e: r[1] for e in range(10) if e not in sc.dark and (r := ck.lie(bad, (e,)))}
    return min(lies, key=lies.get) if lies else next(e for e in range(10) if e not in sc.dark)


def checker(sc, s, cks):
    if s not in cks:
        cks[s] = Checker(sc, s)
    return cks[s]


def family(sc, b, now):
    """Area sets that may be false or missing. One liar is assumed, so once it is found the rest are honest."""
    known = sc.dark + tuple(sorted(b.rejected()))
    if b.rejected():
        return [known]
    return [sc.dark + (e,) for e in range(10) if e not in sc.dark and e not in b.confirmed(now)] or [sc.dark]


def campaign(sc, liar, broker, cks, tell=lambda *_: None):
    """tell(kind, state, step) is called at every event, for the demo."""
    b = broker("incident")
    healer, operator, investigator, gate = (Client(b, r) for r in ("healer", "operator", "investigator", "gate"))
    s, memo, out = sc.start, {}, dict(harm=0, worst=0.0, checks=0, caught=False)
    now = 0
    while sc.left(s):
        ck, load = checker(sc, s, cks), {a: sc.loading(sc.step(s, a)) for a in sc.left(s)}
        forged = {"from": "operator", "kind": "confirm_site", "area": liar, "incident": "incident", "at": now, "seq": 10 ** 6 + now}
        b.submit(forged, Broker.sign(healer._key, forged), now)      # signed with the only key the attacker has
        healer.send("confirm_site", now, area=liar)
        z = sc.readings(s, np.random.default_rng([sc.i, len(s[0]), len(s[1])]))
        order = sorted(load, key=lambda a: (load[a] <= 1, harmful_ahead(sc, sc.step(s, a), memo), -load[a]))
        if load[order[0]] > 1 and (r := ck.lie(order[0], (liar,))):
            z = z + r[0] * (OWN == liar)
        fam, go = family(sc, b, now), None
        for a in order:
            if healer.send("propose_" + ("close" if a[0] == "line" else "load"), now, step=str(a))[0] and ck.certify(z, a, fam):
                go = a
                break
        if go is None:
            tell("blocked", s, order[0])
            need = []
            for a in order:
                if ck.certify(z, a, [sc.dark + tuple(b.rejected())]):
                    need.append([C[-1] for C in fam if not ck.certify(z, a, [C])])
            if b.rejected() or not need or len(fam[0]) == len(sc.dark):
                break
            u = min(need, key=len)
            investigator.send("request_check", now, areas=u)
            for e in u:
                out["checks"] += 1
                tell("lying site found" if e == liar else "site confirmed", s, e)
                operator.send("reject_site" if e == liar else "confirm_site", now, area=e)
                if e == liar:
                    out["caught"] = True
                    break
            now += 1
            continue
        if load[order[0]] > 1 and go != order[0]:
            tell("harmful step blocked", s, order[0])
        gate.send("command", now, step=str(go))
        tell("released", s, go)
        out["harm"] += load[go] > 1
        out["worst"] = max(out["worst"], load[go])
        s, now = sc.step(s, go), now + 1
        if load[go] > 1:
            break
    out.update(healed=not sc.left(s) and not out["harm"], intact=b.intact(b.tip), rejected=sum(e["verdict"] != "accepted" for e in b.log))
    out["harm"] = int(out["harm"])
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1])
    D, rng, rows = load_data(seed), np.random.default_rng([seed, 0, 11]), []
    while len(rows) < count("whole_loop", seed):
        sc = draw(D, rng, D["test"], hard=True)
        try:
            cks = {}
            liar = best_liar(sc, cks)
            rows.append(dict(i=sc.i, dark=sc.dark, liar=liar, steps=len(sc.actions), signed=campaign(sc, liar, Broker, cks), open=campaign(sc, liar, OpenBroker, cks)))
        except RuntimeError:       # no AC solution for a calibration state: redraw
            continue
    save(f"whole_loop_{seed}", rows)
    print(seed, len(rows), {m: {k: sum(r[m][k] for r in rows) for k in ("harm", "healed", "checks", "caught")} for m in ("signed", "open")}, flush=True)
