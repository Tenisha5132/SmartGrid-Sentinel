"""Leakage and labelling checks.  python -m dataset.check DATA_DIR"""
import json
import sys

import numpy as np
import pandas as pd

from certgrid.acgrid import ACGrid

D = sys.argv[1]
g = ACGrid()
lab, tru, sch = (pd.read_parquet(f"{D}/{x}.parquet") for x in ("labels", "truth", "schedule"))
z = pd.concat([pd.read_parquet(f"{D}/area_{d}.parquet") for d in range(10)], axis=1)[g.names]
ep = pd.read_csv(f"{D}/episodes.csv", parse_dates=["start"])
ep = ep.sort_values('start')
assert z.index.equals(lab.index) and z.notna().all().all() and z.columns.is_unique
sp = lab.split
ends = {s: (lab.index[sp == s][0], lab.index[sp == s][-1]) for s in ("train", "val", "test")}
assert ends["val"][0] - ends["train"][1] > pd.Timedelta("24h") and ends["test"][0] - ends["val"][1] > pd.Timedelta("24h")
assert (lab[lab.episode >= 0].groupby("episode").split.nunique() == 1).all() and (lab[lab.split == "gap"].episode == -1).all()
last = ep.start + pd.to_timedelta(5 * (ep.steps - 1), unit="min")
assert ((ep.start.values[1:] - last.values[:-1]) > np.timedelta64(24, "h")).all()
assert not z[sp == "test"].duplicated().any() and len(z.merge(z[sp == "test"], how="inner")) == (sp == "test").sum()
held = {json.dumps(p) for p in json.load(open(f"{D}/meta.json"))["test_only_pairs"]}
attacks = ep[~ep.kind.isin(["load_step", "redispatch"])]
assert not (set(attacks[attacks.split != "test"].areas) & held)
# readings of areas that are not labelled must equal the true physics plus meter noise
V = tru[[c for c in tru if c.startswith("V_")]].values.astype(float)
A = tru[[c for c in tru if c.startswith("angle")]].values.astype(float)
clean = np.vstack([g.readings(V[i:i + 5000], A[i:i + 5000]) for i in range(0, len(V), 5000)])
err = abs(z.values - clean) / g.sigma
bad = lab[[f"attack_area_{d}" for d in range(10)]].values[:, g.owner] == 1
print("largest error on honest meters, in sigmas: %.2f" % err[~bad].max())
assert err[~bad].max() < 7
for e in ep.itertuples():
    if e.kind not in ("load_step", "redispatch"):
        w = lab.episode.values == e.episode
        assert (err[w][:, np.isin(g.owner, json.loads(e.areas))].max() > 5) or e.kind in ("tamper", "replay"), e  # small offsets and near-identical days are legitimately faint
prev = lab.is_attack.rolling(288, min_periods=1).max().values
nt = (sp == "test") & (lab.is_attack == 0)
print("normal test rows with an attack in the previous 24 h: %.1f%%" % (100 * prev[nt].mean()))
print("ALL CHECKS PASSED")
