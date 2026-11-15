#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    HAI_CLIENT_FILE_MAP,
    HAI_DIR,
    HAI_LABEL_COLS,
    NUM_FEATURES,
    PROCESSED_DIR,
)

DATA_DIR = os.path.join(PROCESSED_DIR, "episode_disjoint")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")
FEATURE_PATH = os.path.join(DATA_DIR, "feature_columns.txt")
METADATA_PATH = os.path.join(DATA_DIR, "split_metadata.json")
VAL_POOL_PATH = os.path.join(DATA_DIR, "validation_pool.csv")
CLIENTS = list(HAI_CLIENT_FILE_MAP.keys())
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2
TEST_FRACTION = 0.2


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def attack_runs(labels: np.ndarray) -> list[tuple[int, int]]:
    a = labels.astype(np.int64)
    starts = np.where(np.diff(np.r_[0, a]) == 1)[0]
    ends = np.where(np.diff(np.r_[a, 0]) == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def choose_cut(labels: np.ndarray, target: int) -> int:
    target = int(target)
    for start, end in attack_runs(labels):
        if start <= target <= end:
            return start
    return target


def load_file(name: str):
    path = os.path.join(HAI_DIR, name)
    if not os.path.exists(path):
        gz = path + ".gz"
        if os.path.exists(gz):
            path = gz
        else:
            raise FileNotFoundError(f"{path} not found")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_file(name: str):
    df = load_file(name)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    feature_cols = [c for c in df.columns if c not in HAI_LABEL_COLS + ["time"]]
    if len(feature_cols) != NUM_FEATURES:
        raise ValueError(
            f"{name}: expected {NUM_FEATURES} features, got {len(feature_cols)}"
        )
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=feature_cols + HAI_LABEL_COLS + ["time"]).copy()
    df = df.drop_duplicates(
        subset=feature_cols + HAI_LABEL_COLS, keep="first"
    ).copy()
    df = df.sort_values("time", kind="mergesort").reset_index(drop=True)
    df["attack_class"] = df["attack"].astype(np.int64)
    return df, feature_cols, before


def split_client(client_name: str, files: list[str], feature_cols: list[str]):
    frames = []
    for fname in files:
        df, cols, before = clean_file(fname)
        if cols != feature_cols:
            raise ValueError(f"{fname}: feature order mismatch")
        df["source_file"] = fname
        frames.append(df)
        print(
            f"[CLEAN] {fname}: {before:,} -> {len(df):,} rows | "
            f"attacks={int(df['attack_class'].sum()):,}"
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["time", "source_file"], kind="mergesort").reset_index(
        drop=True
    )
    labels = df["attack_class"].values.astype(np.int64)
    n = len(df)
    cut_train = choose_cut(labels, int(round(TRAIN_FRACTION * n)))
    cut_val = choose_cut(labels, int(round((TRAIN_FRACTION + VAL_FRACTION) * n)))
    if not (0 < cut_train < cut_val < n):
        raise ValueError(f"{client_name}: invalid cuts {cut_train}, {cut_val}, n={n}")

    split_id = np.zeros(n, dtype=np.int64)
    split_id[cut_train:cut_val] = 1
    split_id[cut_val:] = 2

    runs = attack_runs(labels)
    for start, end in runs:
        ids = np.unique(split_id[start:end + 1])
        if len(ids) != 1:
            raise RuntimeError(
                f"{client_name}: attack episode {start}:{end} crosses a split boundary"
            )

    split_names = ["train", "val", "test"]
    parts = {}
    for idx, name in enumerate(split_names):
        mask = split_id == idx
        part = df.loc[mask].copy()
        if len(part) == 0:
            raise RuntimeError(f"{client_name}: empty {name} split")
        if part["attack_class"].nunique() < 2:
            raise RuntimeError(f"{client_name}: {name} split has one class")
        parts[name] = part

    episode_info = {name: [] for name in split_names}
    for start, end in runs:
        idx = int(split_id[start])
        episode_info[split_names[idx]].append({
            "start_time": str(df.loc[start, "time"]),
            "end_time": str(df.loc[end, "time"]),
            "rows": int(end - start + 1),
            "source_file": str(df.loc[start, "source_file"]),
        })

    cuts = []
    for cut, label in ((cut_train, "train/val"), (cut_val, "val/test")):
        cuts.append({
            "boundary": label,
            "row_index": int(cut),
            "time": str(df.loc[cut, "time"]),
            "previous_time": str(df.loc[cut - 1, "time"]),
        })

    info = {
        "source_files": files,
        "rows": int(n),
        "cuts": cuts,
        "splits": {
            name: {
                "rows": int(len(parts[name])),
                "attacks": int(parts[name]["attack_class"].sum()),
                "attack_percent": round(
                    float(parts[name]["attack_class"].mean() * 100.0), 4
                ),
                "episodes": episode_info[name],
            }
            for name in split_names
        },
    }
    return parts, info


def main():
    print("=" * 74)
    print("  HAI EPISODE-DISJOINT PREPROCESSING")
    print("=" * 74)
    os.makedirs(DATA_DIR, exist_ok=True)

    first_df, feature_cols, _ = clean_file(HAI_CLIENT_FILE_MAP[CLIENTS[0]][0])
    del first_df

    client_parts = {}
    client_info = {}
    for client in CLIENTS:
        parts, info = split_client(client, HAI_CLIENT_FILE_MAP[client], feature_cols)
        client_parts[client] = parts
        client_info[client] = info
        counts = ", ".join(
            f"{name}={len(parts[name]):,}" for name in ("train", "val", "test")
        )
        print(f"[SPLIT] {client}: {counts}")

    train_pool = pd.concat(
        [client_parts[c]["train"] for c in CLIENTS], ignore_index=True
    )
    scaler = StandardScaler()
    scaler.fit(train_pool[feature_cols].values.astype(np.float64))
    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURE_PATH, "w") as f:
        f.write("\n".join(feature_cols))

    split_hashes = {}
    val_frames = []
    for client in CLIENTS:
        cdir = os.path.join(DATA_DIR, client)
        os.makedirs(cdir, exist_ok=True)
        for name in ("train", "val", "test"):
            part = client_parts[client][name]
            scaled = pd.DataFrame(
                scaler.transform(part[feature_cols].values.astype(np.float64)),
                columns=feature_cols,
            )
            scaled["attack_class"] = part["attack_class"].values
            path = os.path.join(cdir, f"{name}.csv")
            scaled.to_csv(path, index=False)
            split_hashes[f"{client}/{name}"] = sha256_file(path)
            if name == "val":
                val_frames.append(scaled)
        client_info[client]["scaled_train_sha256"] = split_hashes[
            f"{client}/train"
        ]
        client_info[client]["scaled_val_sha256"] = split_hashes[f"{client}/val"]
        client_info[client]["scaled_test_sha256"] = split_hashes[
            f"{client}/test"
        ]

    val_pool = pd.concat(val_frames, ignore_index=True)
    val_pool.to_csv(VAL_POOL_PATH, index=False)
    val_hash = sha256_file(VAL_POOL_PATH)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Temporal, episode-disjoint HAI client splits. Each contiguous "
            "attack episode is wholly inside train, validation, or test."
        ),
        "dataset": "HAI 21.03 test1..test5.csv",
        "fractions": {
            "train": TRAIN_FRACTION,
            "validation": VAL_FRACTION,
            "test": TEST_FRACTION,
        },
        "scaler": {
            "type": "StandardScaler",
            "fit_rows": int(len(train_pool)),
            "fit_scope": "pooled training rows only; validation and test transformed",
            "path": SCALER_PATH,
        },
        "feature_columns": feature_cols,
        "num_features": len(feature_cols),
        "clients": client_info,
        "validation_pool": {
            "path": VAL_POOL_PATH,
            "rows": int(len(val_pool)),
            "attacks": int(val_pool["attack_class"].sum()),
            "sha256": val_hash,
        },
        "split_sha256": split_hashes,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    total_rows = sum(client_info[c]["rows"] for c in CLIENTS)
    total_train = sum(client_info[c]["splits"]["train"]["rows"] for c in CLIENTS)
    total_val = sum(client_info[c]["splits"]["val"]["rows"] for c in CLIENTS)
    total_test = sum(client_info[c]["splits"]["test"]["rows"] for c in CLIENTS)
    print("\n[SCALE] Fit StandardScaler on pooled training rows only")
    print(f"[TOTAL] rows={total_rows:,} train={total_train:,} val={total_val:,} "
          f"test={total_test:,}")
    print(f"[DONE] {METADATA_PATH}")


if __name__ == "__main__":
    main()
