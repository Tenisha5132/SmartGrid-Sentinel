"""
Regenerate per-row TEST predictions from the SAVED checkpoints (no retraining).

For every method x seed it loads the checkpoint written by run_sceecs_revision.py,
recomputes risk = 1 - P(Normal) on each client's test block and the validation-
calibrated threshold exactly as the experiment did, and writes:

  results/test_predictions.csv   seed, method, client, ts, y_true, risk, thr_argmax, thr_dt
  results/test_time_index.csv    client, ts, time           (ts = seconds since test block start)

Checks (the script stops if one fails):
  * the test block rebuilt from the raw HAI files has the same row count as test.csv
  * its raw 'attack' label equals attack_class row by row
  * time gaps inside the block are reported (ts keeps real gaps, so replay never jumps them)
Then it recomputes pooled metrics and compares them with results/sceecs_metrics_raw.json
when that file's structure can be matched; otherwise it prints them for manual comparison.

Run from the repo root:  python scripts/save_test_predictions.py
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.revision_common import (  # noqa: E402
    CLIENTS, MODEL_DIR, load_data, predict_proba, calibrate_threshold, metric_block,
)
from models.nn_model import SmartGridModelWrapper  # noqa: E402

SEEDS = [42, 1, 2, 3, 4]
METHODS = ["centralized", "local_only", "fedavg_no_class_weights", "fedavg_class_weights"]
HAI_DIR = "dataset/hai-21.03"
META = "processed_data/episode_disjoint/split_metadata.json"
OUT_PRED = "results/test_predictions.csv"
OUT_TIME = "results/test_time_index.csv"


def read_hai(path):
    with open(path) as f:
        sep = ";" if f.readline().count(";") > 3 else ","
    return pd.read_csv(path, sep=sep)


def rebuild_test_block(meta, client):
    """Rebuild the client's test rows from raw files with the SAME sort as preprocessing."""
    info = meta["clients"][client]
    frames = []
    for fn in info["source_files"]:
        d = read_hai(os.path.join(HAI_DIR, fn))
        d["source_file"] = fn
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["time", "source_file"], kind="mergesort").reset_index(drop=True)
    cut = [c for c in info["cuts"] if c["boundary"] == "val/test"][0]["row_index"]
    assert len(df) == info["rows"], f"{client}: raw rows {len(df)} != metadata {info['rows']}"
    return df.iloc[cut:].reset_index(drop=True)


def load_model(name):
    m = SmartGridModelWrapper()
    m.load(os.path.join(MODEL_DIR, name))
    return m


def risk_of(model, X):
    return 1.0 - predict_proba(model, X)[:, 0]


def main():
    data = load_data()
    meta = json.load(open(META))
    splits = data["splits"]

    # --- time index + label check per client
    time_rows, ts_by_client = [], {}
    for c in CLIENTS:
        blk = rebuild_test_block(meta, c)
        y = splits[c]["test"]["y"]
        assert len(blk) == len(y), f"{c}: rebuilt test {len(blk)} != test.csv {len(y)}"
        raw_attack = (blk["attack"].values > 0).astype(int)
        mism = int((raw_attack != y).sum())
        assert mism == 0, f"{c}: {mism} label mismatches between raw 'attack' and attack_class"
        ts = (blk["time"] - blk["time"].iloc[0]).dt.total_seconds().round().astype(int).values
        gaps = np.diff(ts)
        print(f"{c}: test rows={len(y)}  {blk['time'].iloc[0]} -> {blk['time'].iloc[-1]}  "
              f"max gap={gaps.max()}s  non-1s gaps={int((gaps != 1).sum())}")
        ts_by_client[c] = ts
        time_rows.append(pd.DataFrame({"client": c, "ts": ts, "time": blk["time"].astype(str)}))
    pd.concat(time_rows).to_csv(OUT_TIME, index=False)

    # --- predictions from checkpoints
    out, summary = [], []
    for seed in SEEDS:
        for method in METHODS:
            per_client = {}
            if method == "local_only":
                for c in CLIENTS:
                    m = load_model(f"local_only_{c}_seed{seed}.pt")
                    thr, _ = calibrate_threshold(m, splits[c]["val"]["X"], splits[c]["val"]["y"])
                    per_client[c] = (risk_of(m, splits[c]["test"]["X"]), thr)
            else:
                m = load_model(f"{method}_seed{seed}.pt")
                thr, _ = calibrate_threshold(m, data["X_val"], data["y_val"])
                for c in CLIENTS:
                    per_client[c] = (risk_of(m, splits[c]["test"]["X"]), thr)
            ys, rs, ps_arg, ps_dt = [], [], [], []
            for c in CLIENTS:
                risk, thr = per_client[c]
                y = splits[c]["test"]["y"]
                out.append(pd.DataFrame({
                    "seed": seed, "method": method, "client": c, "ts": ts_by_client[c],
                    "y_true": y, "risk": risk, "thr_argmax": 0.5, "thr_dt": thr}))
                ys.append(y); rs.append(risk)
                ps_arg.append((risk > 0.5).astype(int)); ps_dt.append((risk > thr).astype(int))
            y, r = np.concatenate(ys), np.concatenate(rs)
            blocks = {"argmax": metric_block(y, np.concatenate(ps_arg), r),
                      "dt_threshold": metric_block(y, np.concatenate(ps_dt), r)}
            summary.append((seed, method, blocks))
            print(f"done seed={seed} {method}")

    pd.concat(out, ignore_index=True).to_csv(OUT_PRED, index=False, float_format="%.8g")
    print("wrote", OUT_PRED, OUT_TIME)

    # --- consistency check against the saved experiment output
    raw = json.load(open("results/sceecs_metrics_raw.json"))
    checked = bad = 0
    for seed, method, blocks in summary:
        try:
            saved = (raw[method][str(seed)] if str(seed) in raw[method] else raw[method][seed])["global_test"]
        except Exception:
            continue
        for op in ("argmax", "dt_threshold"):
            for k, v in blocks[op].items():
                sv = saved.get(op, {}).get(k)
                if isinstance(v, float) and isinstance(sv, float):
                    checked += 1
                    if abs(v - sv) > 1e-6:
                        bad += 1
                        print(f"MISMATCH {method} seed={seed} {op} {k}: new={v:.6f} saved={sv:.6f}")
    if checked == 0:
        print("Could not match sceecs_metrics_raw.json structure; compare these by hand:")
        for seed, method, blocks in summary:
            if seed == SEEDS[0]:
                print(method, blocks["argmax"])
    else:
        print(f"consistency check: {checked} values compared, {bad} mismatches")


if __name__ == "__main__":
    main()