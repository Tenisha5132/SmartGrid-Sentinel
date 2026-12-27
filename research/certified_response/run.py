"""Feasibility runs.  python run.py {release,veto} CASE DELTA RUNS F [--procs N]"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from gate import Gate, compromise_sets
from grid import Grid

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "..", "..", "dataset", "cases")


def setup(case, delta, seed, causal, trusted):
    grid = Grid(os.path.join(CASES, f"{case}.m"))
    gate, rng = Gate(grid, delta, causal=causal, trusted=trusted), np.random.default_rng(1000 + seed)
    theta, flow, low, high = gate.operating_point(rng)
    return grid, gate, rng, theta, flow, low, high, np.where(~grid.bridge)[0]


def release(args):
    """Safe actions released without attack, and unsafe actions released under an adaptive spoof."""
    case, delta, seed, f, *opts = args
    g, gate, rng, theta, flow, low, high, lines = setup(case, delta, seed, *opts)
    sets, cache, z = compromise_sets(f), {}, gate.measure(theta, rng)
    bad = [k for k in lines if gate.unsafe(flow, k)]
    safe = [k for k in lines if k not in bad]
    t = time.time()
    ok = {k for k in lines if gate.certify(z, k, sets, low, high, cache)}
    out = dict(safe=len(safe), unsafe=len(bad), gate_safe=len(ok & set(safe)), gate_unsafe=len(ok & set(bad)),
               base_safe=sum(gate.baseline(z, k) for k in safe), base10_safe=sum(gate.baseline(z, k, 0.9) for k in safe),
               gate_seconds=time.time() - t, spoof_base=0, spoof_base5=0, spoof_base10=0, spoof_gate=0, worst_loading=0.0)
    for k in bad:
        for name, margin in (("spoof_base", 1.0), ("spoof_base5", 0.95), ("spoof_base10", 0.9)):
            for C in sets:
                fake = gate.spoof(theta, C, k, low, high, margin * 0.985)  # the attacker knows the margin
                if fake is None:
                    continue
                forged, mine = gate.measure(theta, rng), np.isin(gate.own, C)
                forged[mine] = gate.measure(fake, rng)[mine]
                if gate.baseline(forged, k, margin):
                    out[name] += 1
                    if name == "spoof_base":
                        post = abs(flow + g.LODF[:, k] * flow[k]) / g.rate
                        out["worst_loading"] = max(out["worst_loading"], float(post.max()))
                        order = [C] + [q for q in sets if q != C]
                        out["spoof_gate"] += gate.certify(forged, k, order, low, high, {})
                    break
    return out


def veto(args):
    """One compromised domain forges plausible states to block actions; compare with the 2-domain certificate."""
    case, delta, seed, _, *opts = args
    g, gate, rng, theta, flow, low, high, lines = setup(case, delta, seed, *opts)
    z, one, two, c1, c2 = gate.measure(theta, rng), compromise_sets(1), compromise_sets(2), {}, {}
    k1 = [k for k in lines if gate.certify(z, k, one, low, high, c1)]
    k2 = {k for k in k1 if gate.certify(z, k, two, low, high, c2)}
    vetoed, tried = set(), 0
    for C in one:
        N = gate.hidden_directions(C)
        if N.shape[1] == 0:
            continue
        A = np.vstack([gate.Bb @ N, -gate.Bb @ N])
        b = np.r_[high - gate.Bb @ theta, -low + gate.Bb @ theta]
        for _ in range(6):
            q = gate._lp(rng.normal(size=N.shape[1]), A, b)
            if q.status != 0:
                continue
            forged, mine = z.copy(), np.isin(gate.own, C)
            forged[mine] += (gate.H @ (N @ q.x))[mine]
            cache, tried = {}, tried + 1
            vetoed |= {k for k in k1 if k not in vetoed and not gate.certify(forged, k, one, low, high, cache)}
    return dict(certified_1=len(k1), certified_2=len(k2), forgeries=tried, vetoed=len(vetoed), vetoed_in_2=len(vetoed & k2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["release", "veto"])
    p.add_argument("case")
    p.add_argument("delta", type=float)
    p.add_argument("runs", type=int)
    p.add_argument("f", type=int)
    p.add_argument("--causal", action="store_true", help="certify only that the action causes no overload")
    p.add_argument("--trusted", type=int, default=0, help="number of hardened meters")
    p.add_argument("--procs", type=int, default=1)
    a = p.parse_args()
    with Pool(a.procs) as pool:
        rows = pool.map(globals()[a.mode], [(a.case, a.delta, s, a.f, a.causal, a.trusted) for s in range(a.runs)], chunksize=1)
    total = {k: (max if k == "worst_loading" else sum)(r[k] for r in rows) for k in rows[0]}
    name = f"{a.mode}_{a.case}_delta{a.delta}_f{a.f}" + "_causal" * a.causal + f"_t{a.trusted}" * bool(a.trusted)
    with open(os.path.join(HERE, "results", name + ".json"), "w") as fh:
        json.dump(dict(runs=a.runs, total=total, per_run=rows), fh, indent=1, default=float)
    print(name, a.runs, total, flush=True)
