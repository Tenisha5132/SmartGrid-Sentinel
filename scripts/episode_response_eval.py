"""
Episode-level detection + full-timeline response evaluation.
Reads REAL saved test predictions; invents nothing.

Input CSV (one row per test tick), columns:
  seed, method, client, ts, y_true, risk
    ts     : original row index (or integer second) of the tick within the client's HAI file
    y_true : 0 Normal / 1 Attack
    risk   : 1 - P(Normal)
  thr (optional): alert threshold per row; default 0.5

Usage:
  python scripts/episode_response_eval.py --pred results/test_predictions.csv \
      --dt 1.0 --out results/episode_response_summary.csv
"""
import argparse
import numpy as np
import pandas as pd


def contiguous_segments(ts):
    """Split sorted ticks into runs with no gap (test split is made of blocks)."""
    breaks = np.where(np.diff(ts) > 1)[0] + 1
    return np.split(np.arange(len(ts)), breaks)


def attack_episodes(y):
    """Inclusive (start, end) index pairs of contiguous y==1 runs."""
    y = np.asarray(y).astype(int)
    d = np.diff(np.concatenate([[0], y, [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return list(zip(starts, ends))


def smooth_alerts(flag, k, n):
    """k-of-n rule: alert at tick i if >= k of the last n flags are 1."""
    return pd.Series(flag.astype(int)).rolling(n, min_periods=1).sum().to_numpy() >= k


def run_response(alert, restore_after):
    """Isolate on alert; restore after `restore_after` consecutive clean ticks."""
    iso = np.zeros(len(alert), bool)
    starts, state, clean = [], False, 0
    for i, a in enumerate(alert):
        if not state:
            if a:
                state, clean = True, 0
                starts.append(i)
        else:
            clean = 0 if a else clean + 1
            if clean >= restore_after:
                state, clean = False, 0
        iso[i] = state
    return iso, starts


def evaluate_segment(y, risk, thr, k, n, restore_after, margin):
    flag = risk > thr
    alert = smooth_alerts(flag, k, n)
    iso, starts = run_response(alert, restore_after)
    eps = attack_episodes(y)
    att = np.zeros(len(y), bool)                      # attack ticks (+ margin after end)
    for s, e in eps:
        att[s:min(len(y), e + 1 + margin)] = True
    out = dict(episodes=len(eps), detected=0, mitigated=0, delays=[], tti=[],
               isolations=len(starts), false_isolations=0,
               ticks=len(y), normal_ticks=int((~att).sum()),
               iso_ticks=int(iso.sum()), iso_ticks_normal=int((iso & ~att).sum()))
    out["false_isolations"] = sum(1 for s in starts if not att[s])
    for s, e in eps:
        a_idx = np.where(alert[s:e + 1])[0]
        if a_idx.size:
            out["detected"] += 1
            out["delays"].append(int(a_idx[0]))
        i_idx = np.where(iso[s:e + 1])[0]
        if i_idx.size:
            out["mitigated"] += 1
            out["tti"].append(int(i_idx[0]))
    return out


def evaluate_group(g, k, n, restore_after, margin, dt, thr_col):
    g = g.sort_values(["client", "ts"])
    tot = dict(episodes=0, detected=0, mitigated=0, isolations=0, false_isolations=0,
               ticks=0, normal_ticks=0, iso_ticks=0, iso_ticks_normal=0)
    delays, ttis = [], []
    for _, c in g.groupby("client"):
        ts = c["ts"].to_numpy()
        for idx in contiguous_segments(ts):
            seg = c.iloc[idx]
            thr = seg[thr_col].to_numpy()
            r = evaluate_segment(seg["y_true"].to_numpy(), seg["risk"].to_numpy(),
                                 thr, k, n, restore_after, margin)
            for key in tot:
                tot[key] += r[key]
            delays += r["delays"]; ttis += r["tti"]
    hours = tot["normal_ticks"] * dt / 3600.0
    return dict(
        episodes=tot["episodes"],
        episode_detection_rate=tot["detected"] / max(1, tot["episodes"]),
        episode_mitigation_rate=tot["mitigated"] / max(1, tot["episodes"]),
        mean_detect_delay_s=float(np.mean(delays)) * dt if delays else np.nan,
        mean_time_to_isolate_s=float(np.mean(ttis)) * dt if ttis else np.nan,
        isolations=tot["isolations"], false_isolations=tot["false_isolations"],
        false_isolations_per_hour=tot["false_isolations"] / hours if hours > 0 else np.nan,
        downtime_pct=100 * tot["iso_ticks"] / max(1, tot["ticks"]),
        normal_downtime_pct=100 * tot["iso_ticks_normal"] / max(1, tot["normal_ticks"]),
        normal_hours=hours)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", type=float, required=True, help="seconds per tick; CONFIRM from HAI timestamps")
    ap.add_argument("--restore_after", type=int, nargs="+", default=[3])
    ap.add_argument("--rules", nargs="+", default=["1/1", "2/3", "3/5", "5/10"])
    ap.add_argument("--margin", type=int, default=0)
    ap.add_argument("--thr_col", default="thr_dt", help="thr_argmax or thr_dt")
    a = ap.parse_args()
    df = pd.read_csv(a.pred)
    rows = []
    for (seed, method), g in df.groupby(["seed", "method"]):
        for rule in a.rules:
            k, n = map(int, rule.split("/"))
            for ra in a.restore_after:
                rows.append(dict(seed=seed, method=method, op=a.thr_col, rule=rule, restore_after=ra,
                                 **evaluate_group(g, k, n, ra, a.margin, a.dt, a.thr_col)))
    res = pd.DataFrame(rows)
    res.to_csv(a.out.replace(".csv", "_per_seed.csv"), index=False)
    keys = ["method", "op", "rule", "restore_after"]
    num = res.drop(columns=["seed"]).groupby(keys).agg(["mean", "std"])
    num.columns = ["_".join(c) for c in num.columns]
    num.reset_index().to_csv(a.out, index=False)
    print(num.reset_index().to_string())
