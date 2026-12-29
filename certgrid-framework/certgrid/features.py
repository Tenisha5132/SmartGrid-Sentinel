"""Per-area features with the same meaning in every area, so ten areas can train one detector.  python -m certgrid.features SEED"""
import sys

import numpy as np
import pandas as pd

from certgrid.acgrid import ACGrid
from certgrid.paths import CACHE, DATA

g = ACGrid()
n, L = g.n, g.L
KINDS = ["normal", "tamper", "scale", "replay", "drift", "collude", "stealth1", "stealth2", "mask", "load_step", "redispatch"]


def roll(x, w):
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), x]), 0)
    i = np.arange(1, len(x) + 1)
    j = np.maximum(i - w, 0)
    return (c[i] - c[j]) / (i - j)[:, None]


def recorded(seed):
    return pd.concat([pd.read_parquet(DATA / f"seed_{seed}/area_{d}.parquet") for d in range(10)], axis=1)[g.names].values.astype(float)


def build(seed, z=None):
    """Features of the recorded readings, or of z (all readings, one row per step). Returns the arrays."""
    D = DATA / f"seed_{seed}"
    lab = pd.read_parquet(f"{D}/labels.parquet")
    if z is None:
        z = recorded(seed)
    s = pd.read_parquet(f"{D}/schedule.parquet")
    pick = lambda q: s[[f"{q}_bus{i+1}" for i in range(n)]].values
    plan, half = pick("P_plan"), (pick("P_high") - pick("P_low")) / 2
    sp, kind = lab.split.values, lab.kind.values
    tr = (sp == "train") & (kind == "normal")
    P, Pf, Pt = z[:, n:2 * n], z[:, 3 * n:3 * n + L], z[:, 3 * n + L:3 * n + 2 * L]
    bal = P.copy()
    for k in range(L):
        bal[:, g.F[k]] -= Pf[:, k]
        bal[:, g.T[k]] -= Pt[:, k]
    line = np.empty_like(Pf)
    for k in range(L):
        X = np.c_[np.ones(tr.sum()), Pf[tr, k] ** 2]
        c = np.linalg.lstsq(X, (Pf + Pt)[tr, k], rcond=None)[0]
        line[:, k] = Pf[:, k] + Pt[:, k] - c[0] - c[1] * Pf[:, k] ** 2
    std = lambda x: (x - x[tr].mean(0)) / x[tr].std(0)
    bal, line, V = std(bal), std(line), std(z[:, :n])
    dev = (P - plan) / np.maximum(half, 0.02)
    step = np.vstack([np.zeros((1, z.shape[1])), np.diff(z, axis=0)])
    step = step / step[tr].std(0)
    F = []
    for d in range(10):
        b, own = g.dom == d, g.owner == d
        f, t = g.dom[g.F] == d, g.dom[g.T] == d
        inner, tie = f & t, f ^ t
        mm = lambda x: [abs(x).max(1), abs(x).mean(1)] if x.shape[1] else [np.zeros(len(x))] * 2
        base = mm(bal[:, b]) + mm(line[:, inner]) + mm(line[:, tie]) + mm(dev[:, b]) + [dev[:, b].mean(1)] + mm(step[:, own]) + mm(V[:, b])
        base += [abs(dev[:, ~b]).mean(1), dev[:, ~b].mean(1), abs(step[:, own]).min(1)]
        base = np.stack(base, 1)
        x = np.hstack([base, roll(base, 6), roll(base, 24)])
        F.append(np.sign(x) * np.log1p(abs(x)))
    X = np.stack(F, 1).astype("float32")
    X = (X - X[tr].mean((0, 1))) / (X[tr].std((0, 1)) + 1e-6)
    return dict(X=np.clip(X, -10, 10).astype("float32"), Y=lab[[f"attack_area_{d}" for d in range(10)]].values.astype("int8"),
             split=np.select([sp == "train", sp == "val", sp == "test"], [0, 1, 2], 3), kind=np.array([KINDS.index(k) for k in kind]), epi=lab.episode.values)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"feat_{sys.argv[1]}.npz", **build(int(sys.argv[1])))
