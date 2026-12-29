"""Simple detectors, to show the dataset is neither trivial nor broken.  python -m dataset.baselines DATA_DIR"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from certgrid.acgrid import ACGrid

D = sys.argv[1]
g = ACGrid()
n, L = g.n, g.L
lab = pd.read_parquet(f"{D}/labels.parquet")
z = pd.concat([pd.read_parquet(f"{D}/area_{d}.parquet") for d in range(10)], axis=1)[g.names].values
plan = pd.read_parquet(f"{D}/schedule.parquet")[[f"P_plan_bus{i+1}" for i in range(n)]].values
Y = lab[[f"attack_area_{d}" for d in range(10)]].values
sp, kind, epi = lab.split.values, lab.kind.values, lab.episode.values
P, Pf, Pt = z[:, n:2 * n], z[:, 3 * n:3 * n + L], z[:, 3 * n + L:3 * n + 2 * L]
clean_tr = (sp == "train") & (kind == "normal")

# physics residuals: power balance at each bus, and the two ends of each line (loss fitted as a + b*flow^2)
bal = P.copy()
for k in range(L):
    bal[:, g.F[k]] -= Pf[:, k]
    bal[:, g.T[k]] -= Pt[:, k]
line = np.empty_like(Pf)
for k in range(L):
    X = np.c_[np.ones(clean_tr.sum()), Pf[clean_tr, k] ** 2]
    c = np.linalg.lstsq(X, (Pf + Pt)[clean_tr, k], rcond=None)[0]
    line[:, k] = Pf[:, k] + Pt[:, k] - c[0] - c[1] * Pf[:, k] ** 2
bal = (bal - bal[clean_tr].mean(0)) / bal[clean_tr].std(0)
line = line / line[clean_tr].std(0)
dev = P - plan


def score_rule():
    s = np.zeros((len(z), 10))
    for d in range(10):
        s[:, d] = np.c_[abs(bal[:, g.dom == d]), abs(line[:, (g.dom[g.F] == d) | (g.dom[g.T] == d)])].max(1)
    return s


def score_ml(shared):
    rng, s = np.random.default_rng(0), np.zeros((len(z), 10))
    for d in range(10):
        own, m = g.owner == d, g.dom == d
        x = [z[:, own], np.r_[np.zeros((1, own.sum())), np.diff(z[:, own], axis=0)], bal[:, m], dev[:, m]]
        inner = (g.dom[g.F] == d) & (g.dom[g.T] == d)
        x.append(line[:, inner])
        if shared:  # neighbours' line ends and schedule deviation of the whole grid
            x += [line[:, ((g.dom[g.F] == d) | (g.dom[g.T] == d)) & ~inner], dev]
        x = np.hstack(x).astype("float32")
        tr = np.where(sp == "train")[0]
        pos, neg = tr[Y[tr, d] == 1], tr[Y[tr, d] == 0]
        ix = np.r_[pos, rng.choice(neg, 15000, replace=False)]
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, class_weight="balanced", random_state=0).fit(x[ix], Y[ix, d])
        s[:, d] = clf.predict_proba(x)[:, 1]
    return s


out = {}
for name, s in (("physics rule", score_rule()), ("local model", score_ml(False)), ("local model + neighbours", score_ml(True))):
    te, va = sp == "test", (sp == "val") & (kind == "normal")
    cut = np.quantile(s[va], 0.999, axis=0)  # per area: 1 false alarm in 1,000 normal validation steps
    hit, r = s > cut, {}
    r["PR-AUC"] = average_precision_score(Y[te].ravel(), s[te].ravel())
    q = te & (kind == "normal")
    r["false alarms/1000 area-steps"] = 1000 * hit[q].mean()
    for k in ["tamper", "scale", "replay", "drift", "collude", "stealth1", "stealth2", "mask", "load_step", "redispatch"]:
        w = te & (kind == k)
        # an episode counts as caught when an attacked area is flagged for 3 steps or more (any area for benign events)
        c = [((hit[w & (epi == e)] & ((Y[w & (epi == e)] == 1) | (k in ("load_step", "redispatch")))).any(1).sum() >= 3) for e in np.unique(epi[w])]
        r[k] = f"{sum(c)}/{len(c)}"
    out[name] = r
print(pd.DataFrame(out).to_string())
json.dump(out, open(f"{D}/baselines.json", "w"), indent=1)
