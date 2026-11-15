"""
Per-episode detection table for the TEST set. Uses only saved predictions and raw HAI labels.

For each real attack episode (contiguous attack==1 run in each client's test block) it reports:
start time, duration, which process(es) were attacked (attack_P1/P2/P3 flags in the raw file),
and per method x operating point: in how many seeds the episode was detected, the median
detection delay, and the mean of the highest risk score reached inside the episode.

Run from the repo root:  python3 scripts/episode_table.py
"""
import json, os
import numpy as np
import pandas as pd
from episode_response_eval import attack_episodes   # tested helper

HAI_DIR = "dataset/hai-21.03"
META = "processed_data/episode_disjoint/split_metadata.json"
PRED = "results/test_predictions.csv"
OUT = "results/episode_table.csv"
METHODS = ["fedavg_class_weights", "fedavg_no_class_weights", "centralized", "local_only"]
OPS = ["thr_argmax", "thr_dt"]


def read_hai(path):
    with open(path) as f:
        sep = ";" if f.readline().count(";") > 3 else ","
    return pd.read_csv(path, sep=sep)


def rebuild_test_block(meta, client):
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
    assert len(df) == info["rows"]
    return df.iloc[cut:].reset_index(drop=True)


def episode_stats(risk, thr, s, e):
    """Detected? first alert offset (ticks) and max risk inside inclusive episode [s, e]."""
    hit = np.where(risk[s:e + 1] > thr[s:e + 1])[0]
    return (hit.size > 0), (int(hit[0]) if hit.size else np.nan), float(risk[s:e + 1].max())


def main():
    meta = json.load(open(META))
    pred = pd.read_csv(PRED)
    seeds = sorted(pred["seed"].unique())
    rows = []
    for client in meta["clients"]:
        blk = rebuild_test_block(meta, client)
        y = (blk["attack"].values > 0).astype(int)
        pcols = [c for c in blk.columns if c.startswith("attack_P")]
        eps = attack_episodes(y)
        # arrays per (method, seed), ordered by ts (test block is contiguous 1 Hz)
        arr = {}
        for (m, sd), g in pred[pred["client"] == client].groupby(["method", "seed"]):
            g = g.sort_values("ts")
            assert len(g) == len(y) and (g["y_true"].values == y).all(), f"{client} {m} {sd}: misaligned"
            arr[(m, sd)] = g
        for i, (s, e) in enumerate(eps, 1):
            procs = [c.replace("attack_", "") for c in pcols if blk[c].iloc[s:e + 1].max() > 0]
            row = dict(client=client, episode=i, start_time=str(blk["time"].iloc[s]),
                       duration_s=int(e - s + 1), attacked_process="+".join(procs) or "unknown")
            for m in METHODS:
                maxr = []
                for op in OPS:
                    det, delays = 0, []
                    for sd in seeds:
                        g = arr[(m, sd)]
                        d, delay, mr = episode_stats(g["risk"].values, g[op].values, s, e)
                        det += int(d)
                        if d:
                            delays.append(delay)
                        if op == "thr_argmax":
                            maxr.append(mr)
                    tag = f"{m}|{op.replace('thr_', '')}"
                    row[f"{tag}|detected_seeds"] = det
                    row[f"{tag}|median_delay_s"] = float(np.median(delays)) if delays else np.nan
                row[f"{m}|max_risk_mean"] = float(np.mean(maxr))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    show = ["client", "episode", "start_time", "duration_s", "attacked_process",
            "fedavg_class_weights|argmax|detected_seeds", "fedavg_class_weights|dt|detected_seeds",
            "fedavg_class_weights|max_risk_mean", "centralized|argmax|detected_seeds"]
    print(f"seeds: {len(seeds)}  episodes: {len(out)}")
    print(out[show].to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
