# =============================================================================
# preprocessing/preprocess_hai.py
# Leakage-free, chronological preprocessing for the HAI 21.03 Security Dataset.
#
# Key methodology improvements:
#   1. Chronological sorting and contiguous per-file train/test splitting
#      (70% train | 300s buffer gap | ~30% held-out test) — eliminates the
#      1-second adjacent-row temporal leakage caused by random shuffling.
#   2. Strict data-locality scaling — each FL client fits its StandardScaler
#      ONLY on its own local training partition; centralized baseline fits
#      ONLY on pooled X_train.
#   3. Digital Twin evaluation pool (`heldout_test.csv`) contains ONLY
#      held-out test flows, never training flows.
#   4. Optionally extracts pure-normal samples from train1..train3.csv into
#      `hai_unsupervised_train.npz` for unsupervised anomaly baselines.
#
# Run: python preprocessing/preprocess_hai.py
# =============================================================================

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    HAI_DIR, HAI_LABELED_FILES, HAI_CLIENT_SEGMENTS, HAI_LABEL_COLS, HAI_DROP_COLS,
    PROCESSED_DIR, MODELS_DIR, NUM_FEATURES,
)

SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_LIST_PATH = os.path.join(MODELS_DIR, "feature_columns.txt")
TEMPORAL_GAP_ROWS = 300  # 5-minute buffer between train and held-out test


def load_file(name: str) -> pd.DataFrame:
    path = os.path.join(HAI_DIR, name)
    if not os.path.exists(path):
        gz = path + ".gz"
        if os.path.exists(gz):
            path = gz
        else:
            raise FileNotFoundError(
                f"{path} not found. Run: bash preprocessing/download_hai.sh"
            )
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    for c in HAI_DROP_COLS:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    feat_cols = [c for c in df.columns if c not in HAI_LABEL_COLS]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)
    df.dropna(inplace=True)
    # Keep temporal order intact; only remove exact consecutive duplicates if any
    df["attack_class"] = df["attack"].astype(int)
    df.reset_index(drop=True, inplace=True)
    print(f"[CLEAN] {n0:,} -> {len(df):,} rows (chronologically ordered)")
    return df


def chronological_split(df: pd.DataFrame, train_frac: float = 0.70, gap: int = TEMPORAL_GAP_ROWS):
    """Split a single capture session chronologically with a buffer gap."""
    n = len(df)
    cut = int(n * train_frac)
    tr_end = max(1, cut - gap)
    tr = df.iloc[:tr_end].copy()
    te = df.iloc[cut:].copy()
    return tr, te


def build_labeled_pool() -> dict:
    """Load and chronologically split each of the 5 labeled HAI test files."""
    pool = {}
    for fname in HAI_LABELED_FILES:
        print(f"[LOAD] {fname}")
        df = clean(load_file(fname))
        tr, te = chronological_split(df)
        pool[fname] = {"train": tr, "test": te}
        print(
            f"  train={len(tr):,} (atk={int(tr['attack_class'].sum()):,}) | "
            f"gap={TEMPORAL_GAP_ROWS} | "
            f"test={len(te):,} (atk={int(te['attack_class'].sum()):,})"
        )
    return pool


def build_unsupervised_normal_pool(feat_cols: list, scaler: StandardScaler, max_rows: int = 120000):
    """Sample pure-normal operation rows from HAI train1..3.csv if present."""
    train_files = ["train1.csv", "train2.csv", "train3.csv"]
    present = [f for f in train_files if os.path.exists(os.path.join(HAI_DIR, f))]
    if not present:
        print("\n[UNSUP] No HAI train1..3.csv found; skipping unsupervised normal pool.")
        return

    per_file = max_rows // len(present)
    chunks = []
    for fname in present:
        df = load_file(fname)
        for c in HAI_DROP_COLS:
            if c in df.columns:
                df.drop(columns=[c], inplace=True)
        df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        df = df.dropna(subset=feat_cols)
        if len(df) > per_file:
            # Uniform stride keeps chronological diversity across the capture
            step = max(1, len(df) // per_file)
            df = df.iloc[::step].iloc[:per_file]
        chunks.append(df[feat_cols].values.astype(np.float64))

    X_unsup = scaler.transform(np.vstack(chunks)).astype(np.float32)
    out_path = os.path.join(PROCESSED_DIR, "hai_unsupervised_train.npz")
    np.savez(out_path, X_normal=X_unsup)
    print(f"\n[UNSUP] Saved {len(X_unsup):,} pure-normal rows from {present} -> {out_path}")


def main():
    print("=" * 70)
    print("  SMARTGRID SENTINEL — HAI 21.03 PREPROCESSING (CHRONOLOGICAL)")
    print("=" * 70)
    os.makedirs(HAI_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    pool = build_labeled_pool()
    sample_df = next(iter(pool.values()))["train"]
    feat_cols = [c for c in sample_df.columns if c not in HAI_LABEL_COLS + ["attack_class"]]
    if len(feat_cols) != NUM_FEATURES:
        print(f"  [WARN] Found {len(feat_cols)} feature columns, expected {NUM_FEATURES}.")

    with open(FEATURE_LIST_PATH, "w") as f:
        f.write("\n".join(feat_cols))

    # ── Per-client 10-client partitions: distinct segments, chronological split, LOCAL scaling ──
    print("\n[SPLIT] Building non-IID 10-client partitions (local-only scaling)")
    raw_cleaned = {fname: clean(load_file(fname)) for fname in HAI_LABELED_FILES}
    for client_name, (fname, start_idx, end_idx) in HAI_CLIENT_SEGMENTS.items():
        seg_df = raw_cleaned[fname].iloc[start_idx:end_idx].reset_index(drop=True)
        tr_raw, te_raw = chronological_split(seg_df)

        local_scaler = StandardScaler()
        X_tr = local_scaler.fit_transform(tr_raw[feat_cols].values.astype(np.float64))
        X_te = local_scaler.transform(te_raw[feat_cols].values.astype(np.float64))

        tr_df = pd.DataFrame(X_tr, columns=feat_cols)
        tr_df["attack_class"] = tr_raw["attack_class"].values
        te_df = pd.DataFrame(X_te, columns=feat_cols)
        te_df["attack_class"] = te_raw["attack_class"].values

        cdir = os.path.join(PROCESSED_DIR, client_name)
        os.makedirs(cdir, exist_ok=True)
        tr_df.to_csv(os.path.join(cdir, "train.csv"), index=False)
        te_df.to_csv(os.path.join(cdir, "test.csv"), index=False)
        joblib.dump(local_scaler, os.path.join(cdir, "local_scaler.pkl"))
        print(
            f"  {client_name:<9} ({fname}[{start_idx}:{end_idx}]): "
            f"train={len(tr_df):,} (atk={int(tr_df['attack_class'].sum()):,}) | "
            f"test={len(te_df):,} (atk={int(te_df['attack_class'].sum()):,})"
        )

    # ── Centralized split: scaler fit ONLY on X_train ────────────────────────
    print("\n[SPLIT] Building centralized baseline split (scaler fit on X_train only)")
    all_tr = pd.concat([pool[f]["train"] for f in HAI_LABELED_FILES], ignore_index=True)
    all_te = pd.concat([pool[f]["test"] for f in HAI_LABELED_FILES], ignore_index=True)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(all_tr[feat_cols].values.astype(np.float64))
    X_test = scaler.transform(all_te[feat_cols].values.astype(np.float64))
    y_train = all_tr["attack_class"].values.astype(np.int64)
    y_test = all_te["attack_class"].values.astype(np.int64)

    joblib.dump(scaler, SCALER_PATH)
    np.savez(
        os.path.join(PROCESSED_DIR, "centralized_split.npz"),
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
    )
    # Save subsystem attack labels (P1, P2, P3) for attack-wise evaluation
    np.savez(
        os.path.join(PROCESSED_DIR, "heldout_subsystems.npz"),
        attack=all_te["attack"].values.astype(np.int64),
        attack_P1=all_te["attack_P1"].values.astype(np.int64),
        attack_P2=all_te["attack_P2"].values.astype(np.int64),
        attack_P3=all_te["attack_P3"].values.astype(np.int64),
    )
    print(f"  Centralized: train={len(X_train):,} (atk={int(y_train.sum()):,}) | "
          f"test={len(X_test):,} (atk={int(y_test.sum()):,})")

    # Held-out test pool for Digital Twin evaluation (never contains training rows!)
    heldout_df = pd.DataFrame(X_test, columns=feat_cols)
    heldout_df["attack_class"] = y_test
    heldout_df.to_csv(os.path.join(PROCESSED_DIR, "heldout_test.csv"), index=False)

    # Also build unsupervised normal pool if train1..3.csv are present
    build_unsupervised_normal_pool(feat_cols, scaler)

    print("\n[DONE] HAI chronological preprocessing complete.")
    print(f"  Held-out DT pool   : {PROCESSED_DIR}/heldout_test.csv")
    print(f"  Centralized split  : {PROCESSED_DIR}/centralized_split.npz")
    print(f"  10 Client parts    : {PROCESSED_DIR}/client_1..client_10/")


if __name__ == "__main__":
    main()
