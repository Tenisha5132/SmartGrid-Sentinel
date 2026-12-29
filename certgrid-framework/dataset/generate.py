"""Build the 39-bus, 10-area attack dataset.  python -m dataset.generate LOAD_DIR OUT_DIR [--seed 0]"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from certgrid.acgrid import ACGrid

DAY = 288
# Largest zone to the largest area load, and so on. Area 1 has generation only; NORTH and MILLWD are not used.
ZONES = {0: "N.Y.C.", 7: "LONGIL", 8: "WEST", 6: "CENTRL", 3: "CAPITL", 5: "GENESE", 2: "HUD VL", 4: "MHK VL", 9: "DUNWOD"}
SPLITS = {"train": ("2024-01-02 05:00", "2024-09-01 04:55"), "val": ("2024-09-03 05:00", "2024-10-16 04:55"),
          "test": ("2024-10-18 05:00", "2025-01-01 04:55")}
PAIRS = [(0, 4), (0, 7), (0, 9), (1, 8), (1, 9), (2, 3), (3, 4), (3, 8), (4, 7), (4, 8), (5, 8), (6, 8)]
TEST_ONLY = [(0, 9), (2, 3), (4, 8)]  # colluding pairs that never appear in train or val
KINDS = ["tamper", "scale", "replay", "drift", "stealth1", "stealth2", "collude", "mask"]
GOALS = {"tamper": "corrupt single readings", "scale": "misreport load or generation", "replay": "hide the present state",
         "drift": "evade alarms by moving slowly", "stealth1": "false state, one area", "stealth2": "false state, two colluding areas",
         "collude": "two areas push in opposite directions", "mask": "make a harmful line opening look safe to the response agent"}
RAMP = 6
WAIT = 2 * DAY  # a mask attacker waits up to two days for a moment when its lie works
g = ACGrid()
g.rate = 0.85 * g.rate  # derated lines, so that some switching actions are harmful at high load
SWITCHABLE = np.where(~g.bridge)[0]


def solve(chunk):
    vm, th = g.solve(*chunk)
    return vm, th


def ar1(rng, T, k, sd, phi=0.95):
    from scipy.signal import lfilter
    e = rng.normal(0, sd * np.sqrt(1 - phi**2), (T + 500, k))
    return lfilter([1], [1, -phi], e, axis=0)[500:]


def hide(rng, vm, th, C, low, high):
    """Angle shifts that only meters in C can see and that keep every injection inside its schedule band (DC)."""
    I = g.interior(C)
    I = I[I != g.slack]
    if len(I) == 0:
        return None
    p = g.Bb @ th
    A = g.Bb[:, I]
    room = 0.02  # DC against AC mismatch allowance, per unit
    b = np.r_[np.maximum(high - p, 0) + room, np.maximum(p - low, 0) + room]
    c = rng.normal(size=len(I)) * np.linalg.norm(A, axis=0)
    r = linprog(c, A_ub=np.vstack([A, -A]), b_ub=b, bounds=[(-0.2, 0.2)] * len(I), method="highs")
    if r.status != 0:
        return None
    d = np.zeros(g.n)
    d[I] = r.x * rng.uniform(0.6, 1.0)
    return d if abs(g.Bb @ d).max() > 0.1 else None  # at least 10 MW of false injection


def mask(rng, th, low, high, allowed):
    """A stealthy false state under which opening a harmful line looks safe (DC). Returns areas, shift, line."""
    f = g.Bf @ th
    post = abs(f[:, None] + g.LODF[:, SWITCHABLE] * f[SWITCHABLE]) / g.rate[:, None]
    p = g.Bb @ th
    for k in rng.permutation(SWITCHABLE[(post > 1.02).any(0)]):
        other = np.arange(g.L) != k
        M = (g.Bf + g.LODF[:, [k]] * g.Bf[k])[other]
        for q in rng.permutation(10 + len(allowed)):
            C = (int(q),) if q < 10 else tuple(int(x) for x in allowed[q - 10])
            I = g.interior(C)
            I = I[I != g.slack]
            if len(I) == 0:
                continue
            A = np.vstack([M[:, I], -M[:, I], g.Bb[:, I], -g.Bb[:, I]])
            b = np.r_[0.97 * g.rate[other] - M @ th, 0.97 * g.rate[other] + M @ th,
                      np.maximum(high - p, 0) + 0.02, np.maximum(p - low, 0) + 0.02]
            r = linprog(rng.normal(size=len(I)), A_ub=A, b_ub=b, bounds=[(-0.3, 0.3)] * len(I), method="highs")
            if r.status == 0:
                d = np.zeros(g.n)
                d[I] = r.x
                return C, d, int(k)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("load_dir")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    load = pd.read_parquet(os.path.join(a.load_dir, "nyiso_load.parquet"))
    fc = pd.read_parquet(os.path.join(a.load_dir, "nyiso_forecast.parquet"))
    keep = slice(SPLITS["train"][0], SPLITS["test"][1])
    load, fc = load.loc[keep], fc.loc[keep]
    t, T = load.index, len(load)
    split = np.full(T, "gap", object)
    for s, (x, y) in SPLITS.items():
        split[(t >= x) & (t <= y)] = s
    tr = split == "train"

    # loads: every bus in an area follows its zone, plus slow bus-level variation
    peak, bias = load[tr].quantile(0.999), (load[tr] / fc[tr]).median()
    shape, plan = np.zeros((T, g.n)), np.zeros((T, g.n))
    for d, z in ZONES.items():
        m = g.dom == d
        shape[:, m] = (load[z] / peak[z]).values[:, None]
        plan[:, m] = (fc[z] * bias[z] / peak[z]).values[:, None]
    pd_ = g.pd * shape * (1 + ar1(rng, T, g.n, 0.015))
    pd_plan = g.pd * plan

    # episode calendar: one episode about every 1.4 days, more than 24 h between any two
    episodes, i, n_ep = [], DAY + 36, 0
    order = []
    while True:
        dur = int(rng.integers(6, 49))
        if i + dur >= T:
            break
        if len({split[i], split[i + dur - 1]}) == 1 and split[i] != "gap":
            if not order:
                order = list(rng.permutation(KINDS + ["load_step", "redispatch"]))
            episodes.append(dict(episode=n_ep, kind=str(order.pop()), start=i, steps=dur, split=split[i]))
            i += WAIT if episodes[-1]["kind"] == "mask" else 0
            n_ep += 1
        i += dur + DAY + 1 + int(rng.integers(0, 145))

    extra = np.zeros((T, g.n))
    for e in episodes:
        s = slice(e["start"], e["start"] + e["steps"])
        ramp = np.minimum(np.arange(1, e["steps"] + 1) / RAMP, 1)[:, None]
        if e["kind"] == "load_step":  # real change, not an attack
            d = int(rng.choice(list(ZONES)))
            e["areas"] = [d]
            pd_[s] *= 1 + ramp * rng.choice([-1, 1]) * rng.uniform(0.08, 0.2) * (g.dom == d)
        elif e["kind"] == "redispatch":
            u, v = rng.choice([x for x in g.gens if x != g.slack], 2, replace=False)
            e["areas"] = sorted({int(g.dom[u]), int(g.dom[v])})
            shift = ramp[:, 0] * rng.uniform(0.1, 0.3) * min(g.pg[u], g.pg[v]) * pd_plan[s].sum(1) / g.pd.sum()
            extra[s, u] -= shift
            extra[s, v] += shift
    share = g.pg / g.pg.sum()
    pg_plan = pd_plan.sum(1)[:, None] * 1.008 * share
    pg = pg_plan + (pd_.sum(1) - pd_plan.sum(1))[:, None] * share + extra
    qd = pd_ * (g.qd / np.where(g.pd == 0, 1, g.pd)) * (1 + ar1(rng, T, g.n, 0.01))
    P, plan_inj = pg - pd_, pg_plan - pd_plan

    with Pool(4) as pool:
        parts = pool.map(solve, [(P[i:i + 1500], -qd[i:i + 1500]) for i in range(0, T, 1500)], chunksize=1)
    vm, th = np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts])
    clean = np.vstack([g.readings(vm[i:i + 5000], th[i:i + 5000]) for i in range(0, T, 5000)])
    p_true = clean[:, g.n:2 * g.n]

    # schedule band: widest deviation seen in all but 0.1% of training steps, per bus, relative to bus size
    size = np.maximum(abs(pd_plan) + pg_plan, 1e-9)
    half = np.quantile(abs(p_true - plan_inj)[tr] / size[tr], 0.999, axis=0)
    zero = (abs(g.pd) + abs(g.pg) + g.gmax) == 0
    half[zero] = 0
    low, high = plan_inj - half * size, plan_inj + half * size

    z = clean + rng.normal(size=clean.shape) * g.sigma
    honest = z.copy()
    label = np.zeros((T, 10), np.int8)
    kind = np.full(T, "normal", object)
    epi = np.full(T, -1)
    n, L = g.n, g.L
    power = np.arange(len(g.names)) >= n
    for e in episodes:
        k, m = e["kind"], e["steps"]
        allowed = [c for c in PAIRS if e["split"] == "test" or c not in TEST_ONLY]
        found = None
        if k == "mask":
            for wait in range(0, WAIT + 1, 12):
                j = e["start"] + wait
                if split[j] != e["split"] or split[min(j + m, T) - 1] != e["split"] or j + m > T:
                    break
                mid = j + m // 2
                found = mask(rng, th[mid] - th[mid, g.slack], low[mid], high[mid], allowed)
                if found:
                    e["start"] = j
                    break
            if not found:
                k = e["kind"] = "stealth2"  # no harmful action could be masked: plain stealth instead
        s = slice(e["start"], e["start"] + m)
        ramp = np.minimum(np.arange(1, m + 1) / RAMP, 1)[:, None]
        info = {}
        if k in ("tamper", "scale", "replay", "drift"):
            C = (int(rng.integers(10)),)
            own = np.isin(g.owner, C)
            if k == "tamper":
                col = rng.choice(np.where(own & power)[0], int(rng.integers(1, 4)), replace=False)
                off = rng.choice([-1, 1], len(col)) * np.exp(rng.uniform(np.log(0.05), np.log(1.0), len(col)))
                z[s.start:s.stop, col] += off
                info = {"meters": [g.names[c] for c in col], "offset_pu": off.round(3).tolist()}
            elif k == "scale":
                f = 1 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.15)
                z[s.start:s.stop, own & power] *= f
                info = {"factor": round(f, 3)}
            elif k == "replay":
                z[s.start:s.stop, own] = honest[s.start - DAY:s.stop - DAY, own]
            else:
                col = np.where(own & power & (abs(clean[s].mean(0)) > 0.05))[0]
                end = rng.choice([-1, 1]) * rng.uniform(0.05, 0.25)
                z[s.start:s.stop, col] *= 1 + end * np.linspace(1 / m, 1, m)[:, None]
                info = {"final_factor": round(1 + end, 3)}
        elif k == "collude":
            C = tuple(int(x) for x in allowed[rng.integers(len(allowed))])
            fs = [1 + sg * rng.uniform(0.03, 0.15) for sg in (1, -1)]
            for d, f in zip(C, fs):
                z[s.start:s.stop, (g.owner == d) & power] *= f
            info = {"factors": np.round(fs, 3).tolist()}
        elif k in ("stealth1", "stealth2", "mask"):
            pool_ = [(d,) for d in range(10)] if k == "stealth1" else allowed
            mid, shift = s.start + m // 2, None
            if found:
                C, shift, line = found
            for q in rng.permutation(0 if found else len(pool_)):
                C = tuple(int(x) for x in pool_[q])
                shift = hide(rng, vm[mid], th[mid] - th[mid, g.slack], C, low[mid], high[mid])
                if shift is not None:
                    break
            if shift is None:
                e["areas"], e["kind"] = [], "none"
                continue
            own = np.isin(g.owner, C)
            fake = g.readings(vm[s], th[s] + ramp * shift)
            other = abs(fake - clean[s])[:, ~own].max()
            assert other < 1e-9, "a stealth attack must not change any honest meter"
            z[s.start:s.stop, own] += (fake - clean[s])[:, own]
            info = {"max_false_injection_mw": round(float(abs((fake - clean[s])[:, n:2 * n]).max() * 100), 1),
                    "max_false_flow_mw": round(float(abs((fake - clean[s])[:, 3 * n:3 * n + L]).max() * 100), 1)}
            if found:
                x, y = g.Bf @ (th[mid] - th[mid, g.slack]), g.Bf @ (th[mid] - th[mid, g.slack] + shift)
                over = [float((abs(q + g.LODF[:, line] * q[line]) / g.rate).max()) for q in (x, y)]
                info.update(line=f"{g.F[line]+1}-{g.T[line]+1}", true_loading_if_opened=round(over[0], 3),
                            apparent_loading_if_opened=round(over[1], 3))
        else:
            C = ()
        if C:
            e["areas"] = list(C)
            label[s.start:s.stop, list(C)] = 1
        kind[s], epi[s], e["info"] = k, e["episode"], json.dumps(info)

    os.makedirs(a.out, exist_ok=True)
    save = lambda df, name: df.astype({c: "float32" for c in df.columns if df[c].dtype == float}).to_parquet(
        os.path.join(a.out, name), compression="zstd")
    for d in range(10):
        m = g.owner == d
        save(pd.DataFrame(z[:, m], index=t, columns=[x for x, o in zip(g.names, m) if o]), f"area_{d}.parquet")
    lab = pd.DataFrame(label, index=t, columns=[f"attack_area_{d}" for d in range(10)])
    lab.insert(0, "split", split.astype(str))
    lab["kind"], lab["episode"], lab["is_attack"] = kind.astype(str), epi, label.any(1).astype("int8")
    save(lab, "labels.parquet")
    bus = [str(i + 1) for i in range(n)]
    save(pd.concat([pd.DataFrame(x, index=t, columns=[f"{q}_bus{b}" for b in bus]) for q, x in
                    (("P_plan", plan_inj), ("P_low", low), ("P_high", high))], axis=1), "schedule.parquet")
    save(pd.concat([pd.DataFrame(x, index=t, columns=[f"{q}_bus{b}" for b in bus]) for q, x in
                    (("V", vm), ("angle_rad", th), ("P", p_true))], axis=1), "truth.parquet")
    ep = pd.DataFrame([e for e in episodes if e["kind"] != "none"])
    ep["start"], ep["areas"] = t[ep["start"]], ep["areas"].map(json.dumps)
    ep["goal"] = ep.kind.map(GOALS).fillna("none: normal grid event")
    ep["meters_changed"] = [("few" if k == "tamper" else "none" if k in ("load_step", "redispatch") else "whole area") for k in ep.kind]
    ep.to_csv(os.path.join(a.out, "episodes.csv"), index=False)
    json.dump(dict(area_of_bus={b: int(d) for b, d in zip(bus, g.dom)}, zone_of_area=ZONES, base_mva=100, slack_bus=int(g.slack) + 1,
                   lines=[dict(from_bus=int(f) + 1, to_bus=int(x) + 1, rating_mva=float(r) * 100) for f, x, r in zip(g.F, g.T, g.rate)],
                   meter_sigma_pu=dict(voltage=0.002, power=0.01), splits=SPLITS, test_only_pairs=TEST_ONLY, seed=a.seed,
                   schedule_half_width=dict(zip(bus, half.round(4).tolist()))), open(os.path.join(a.out, "meta.json"), "w"), indent=1)

    S = np.hypot(clean[:, 3 * n:3 * n + L], clean[:, 3 * n + 2 * L:3 * n + 3 * L]) / g.rate
    inband = ((p_true >= low - 1e-9) & (p_true <= high + 1e-9))
    inband[:, zero] = True
    print("steps", T, "meters", z.shape[1], "attack share", label.any(1).mean().round(4))
    print("line loading: median of step maxima %.2f, max %.2f, steps over rating %.4f" % (np.median(S.max(1)), S.max(), (S.max(1) > 1).mean()))
    print("voltage range", vm.min().round(3), vm.max().round(3), "generator over capacity share", (pg[:, g.gens] > g.gmax[g.gens]).any(1).mean().round(4),
          "slack P range MW", (p_true[:, g.slack].min() * 100).round(), (p_true[:, g.slack].max() * 100).round())
    print("schedule half-width, % of bus size:", np.percentile(half[~zero] * 100, [0, 50, 100]).round(1))
    for q in SPLITS:
        print(q, "all buses inside band", inband[split == q].all(1).mean().round(4), "steps", (split == q).sum())
    print(ep.groupby(["split", "kind"]).size().unstack(0).fillna(0).astype(int))


if __name__ == "__main__":
    main()
