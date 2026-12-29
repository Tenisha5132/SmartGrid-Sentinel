"""Hourly year of normal operation of the 89-bus grid, same recipe as the 39-bus dataset (no recorded attacks; they are built in the tests).
CERTGRID_CASE=89 python -m dataset.generate89 LOAD_DIR SEED"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from certgrid.acgrid import ACGrid
from certgrid.paths import DATA, SETTINGS

SPLITS = {"train": ("2024-01-02 05:00", "2024-09-01 04:55"), "val": ("2024-09-03 05:00", "2024-10-16 04:55"), "test": ("2024-10-18 05:00", "2025-01-01 04:55")}
LOSS = SETTINGS["loss"]
ZONES = ["N.Y.C.", "LONGIL", "WEST", "CENTRL", "CAPITL", "GENESE", "HUD VL", "MHK VL", "DUNWOD", "MILLWD"]      # largest zone to largest area
seed = int(sys.argv[2])
g, rng = ACGrid(), np.random.default_rng([seed, 89])
load, fc = (pd.read_parquet(f"{sys.argv[1]}/nyiso_{x}.parquet").loc["2024-01-02 05:00":"2025-01-01 04:55"] for x in ("load", "forecast"))
g.vset = g.vset + SETTINGS["setpoint"]                          # as in certgrid/physics.py
t, T, n = load.index, len(load), g.n
split = np.full(T, "gap", object)
for s, (x, y) in SPLITS.items():
    split[(t >= x) & (t <= y)] = s
tr = split == "train"
peak, bias = load[tr].quantile(0.999), (load[tr] / fc[tr]).median()


def ar1(sd, phi=0.95):
    return lfilter([1], [1, -phi], rng.normal(0, sd * np.sqrt(1 - phi**2), (T + 500, n)), axis=0)[500:]


shape, plan = np.zeros((T, n)), np.zeros((T, n))
for d, z in zip(np.argsort([-g.pd[g.dom == d].sum() for d in range(10)]), ZONES):
    m = g.dom == d
    shape[:, m], plan[:, m] = (load[z] / peak[z]).values[:, None], (fc[z] * bias[z] / peak[z]).values[:, None]
pd_, pd_plan, h = g.pd * shape * (1 + ar1(0.015)), g.pd * plan, slice(0, T, 12)
share = g.pg / g.pg.sum()
pg_plan = LOSS * pd_plan.sum(1)[:, None] * share
pg = pg_plan + (pd_.sum(1) - pd_plan.sum(1))[:, None] * share
qd = pd_ * np.divide(g.qd, g.pd, out=np.zeros(n), where=g.pd != 0) * (1 + ar1(0.01))
P, Q, plan_inj, size = (pg - pd_)[h], -qd[h], (pg_plan - pd_plan)[h], np.maximum(abs(pd_plan) + pg_plan, 1e-9)[h]
split, t = split[h], t[h]
parts = [g.solve(P[i:i + 250], Q[i:i + 250]) for i in range(0, len(P), 250)]
vm, th = (np.vstack([p[j] for p in parts]) for j in (0, 1))
clean = g.readings(vm, th)
p = clean[:, n:2 * n]
half = np.quantile(abs(p - plan_inj)[split == "train"] / size[split == "train"], 0.999, axis=0)
half[(abs(g.pd) + abs(g.pg) + g.gmax) == 0] = 0
out, bus = DATA / f"seed_{seed}", [str(i + 1) for i in range(n)]
os.makedirs(out, exist_ok=True)
save = lambda name, *x: pd.concat([pd.DataFrame(v.astype("float32"), index=t, columns=[f"{q}_bus{b}" for b in bus]) for q, v in x], axis=1).to_parquet(f"{out}/{name}.parquet")
save("schedule", ("P_plan", plan_inj), ("P_low", plan_inj - half * size), ("P_high", plan_inj + half * size))
save("truth", ("V", vm), ("angle_rad", th))
pd.DataFrame(dict(split=split.astype(str), kind="normal"), index=t).to_parquet(f"{out}/labels.parquet")
L = g.L
S = np.hypot(clean[:, 3 * n:3 * n + L], clean[:, 3 * n + 2 * L:3 * n + 3 * L])[:, np.isfinite(g.rate)] / g.rate[np.isfinite(g.rate)]
print(seed, len(t), "max loading", np.quantile(S.max(1), [0, .5, .9, 1]).round(3), "V", vm.min().round(3), vm.max().round(3), "slack", p[:, g.slack].min().round(2), p[:, g.slack].max().round(2),
      "bus sizes", np.bincount(g.dom), "half%", np.percentile(half[half > 0] * 100, [0, 50, 100]).round(1), "nonbridge", (~g.bridge).sum(), "rated", np.isfinite(g.rate).sum(), "off-schedule at slack", abs(p - plan_inj).max(0)[g.slack].round(2))
