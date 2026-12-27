# =============================================================================
# preprocessing/preprocess.py
# Loads the 8 official CIC-IDS-2017 CSVs, cleans them, encodes the 15 classes,
# scales features, splits 80/20, and partitions into 3 client datasets.
#
# This replaces the previous NSL-KDD-based script. It does NOT download the
# dataset automatically — CIC-IDS-2017 requires accepting UNB's license terms
# via their request form. Place the 8 official CSVs in DATASET_DIR first.
#
# Run: python preprocessing/preprocess.py
# =============================================================================

import os
import sys
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    DATASET_DIR, CIC_DATASET_DIR, CIC_EXTRACTED_DIR, PROCESSED_DIR, MODELS_DIR,
    CIC_LABEL_MAP, DROP_DUPLICATE_COLS, NON_FEATURE_COLS, NUM_CLIENTS, NUM_FEATURES,
)

SCALER_PATH = os.path.join(MODELS_DIR, "cic_scaler.pkl")
FEATURE_LIST_PATH = os.path.join(MODELS_DIR, "cic_feature_columns.txt")


def load_raw() -> pd.DataFrame:
    """Load and concatenate all CIC-IDS-2017 daily CSVs found on disk."""
    csv_paths = []
    for candidate_dir in (CIC_DATASET_DIR, CIC_EXTRACTED_DIR, DATASET_DIR):
        found = sorted(glob.glob(os.path.join(candidate_dir, "*.csv")))
        if found:
            csv_paths = found
            break
    if not csv_paths:
        raise FileNotFoundError(
            f"No CIC-IDS-2017 CSVs found in {CIC_DATASET_DIR}, {CIC_EXTRACTED_DIR}, or {DATASET_DIR}.\n"
            "Download MachineLearningCSV.zip from UNB CIC and extract it into dataset/cicids2017/."
        )
    print(f"[LOAD] Found {len(csv_paths)} CSV file(s):")
    frames = []
    for p in csv_paths:
        print(f"  - {os.path.basename(p)}")
        # CIC-IDS-2017 CSVs are large; low_memory=False avoids dtype-inference
        # warnings from mixed chunks. encoding='latin1' handles the raw
        # dataset's non-UTF8 dash character in some Web Attack labels.
        df = pd.read_csv(p, low_memory=False, encoding="latin1")
        df.columns = df.columns.str.strip()
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    print(f"[LOAD] Combined: {len(full):,} rows x {len(full.columns)} cols")
    return full


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the report's exact cleaning pipeline, step by step, with counts."""
    df = df.copy()
    n0 = len(df)
    print(f"\n[STEP 1] Starting rows: {n0:,}")

    # Drop duplicate engineered column present in the official release
    for col in DROP_DUPLICATE_COLS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # Replace inf with NaN so both are handled by the same dropna pass counts
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    n_before_nan = len(df)
    df.dropna(inplace=True)
    print(f"[STEP 2] Removed NaN/inf rows -> {len(df):,} "
          f"({n_before_nan - len(df):,} removed)")

    n_before_dup = len(df)
    df.drop_duplicates(inplace=True)
    print(f"[STEP 3] Removed exact duplicate rows -> {len(df):,} "
          f"({n_before_dup - len(df):,} removed)")

    print("[STEP 4] Encoding labels to 15 integer classes")
    df["Label"] = df["Label"].astype(str).str.strip()
    df["attack_class"] = df["Label"].map(CIC_LABEL_MAP)
    unmapped = df["attack_class"].isna().sum()
    if unmapped > 0:
        unmapped_labels = df.loc[df["attack_class"].isna(), "Label"].unique()
        print(f"  [WARN] {unmapped:,} rows had unmapped labels: {unmapped_labels[:10]}")
        df = df[df["attack_class"].notna()]
    df["attack_class"] = df["attack_class"].astype(int)

    print(f"[STEP 5] Final cleaned dataset: {len(df):,} rows "
          f"({n0 - len(df):,} total removed from raw)")
    dist = df["attack_class"].value_counts().sort_index()
    print(f"  Class distribution:\n{dist.to_string()}")
    return df


def scale_and_split(df: pd.DataFrame):
    """Stratified 80/20 split FIRST, then fit StandardScaler ONLY on X_train."""
    feat_cols = [c for c in df.columns if c not in NON_FEATURE_COLS + ["attack_class"]]

    if len(feat_cols) != NUM_FEATURES:
        print(f"  [WARN] Found {len(feat_cols)} feature columns, expected "
              f"{NUM_FEATURES}. Check DROP_DUPLICATE_COLS / raw CSV schema.")

    X = df[feat_cols].astype(np.float64).values
    y = df["attack_class"].values

    print("\n[STEP 6] Stratified 80/20 train/test split (before scaling)")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train_raw):,} | Test: {len(X_test_raw):,}")

    print(f"\n[STEP 7] Fitting StandardScaler ONLY on X_train ({X_train_raw.shape[1]} features)")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURE_LIST_PATH, "w") as f:
        f.write("\n".join(feat_cols))
    print(f"  Saved scaler -> {SCALER_PATH}")
    print(f"  Saved feature column order -> {FEATURE_LIST_PATH}")

    return (X_train, X_test, y_train, y_test), feat_cols


def split_for_clients(df: pd.DataFrame, feat_cols: list, n: int = NUM_CLIENTS):
    """Partition raw cleaned data into n client datasets with per-client local scaling."""
    print(f"\n[STEP 8] Partitioning into {n} client datasets with local-only scaling")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    chunk = len(df) // n
    client_names = ["client_A", "client_B", "client_C"][:n]
    for i, name in enumerate(client_names):
        start = i * chunk
        end = start + chunk if i < n - 1 else len(df)
        part = df.iloc[start:end].copy()
        tr_raw, te_raw = train_test_split(
            part, test_size=0.2, random_state=42, stratify=part["attack_class"]
        )
        local_scaler = StandardScaler()
        X_tr = local_scaler.fit_transform(tr_raw[feat_cols].values.astype(np.float64))
        X_te = local_scaler.transform(te_raw[feat_cols].values.astype(np.float64))

        tr = pd.DataFrame(X_tr, columns=feat_cols)
        tr["attack_class"] = tr_raw["attack_class"].values
        te = pd.DataFrame(X_te, columns=feat_cols)
        te["attack_class"] = te_raw["attack_class"].values

        cdir = os.path.join(PROCESSED_DIR, "cicids", name)
        os.makedirs(cdir, exist_ok=True)
        tr.to_csv(os.path.join(cdir, "train.csv"), index=False)
        te.to_csv(os.path.join(cdir, "test.csv"), index=False)
        print(f"  {name}: train={len(tr):,} | test={len(te):,}")


def main():
    print("=" * 70)
    print("  SMARTGRID SENTINEL — CIC-IDS-2017 PREPROCESSING (LEAKAGE-FREE)")
    print("=" * 70)
    raw = load_raw()
    cleaned = clean(raw)
    splits, feat_cols = scale_and_split(cleaned)
    split_for_clients(cleaned, feat_cols)

    X_train, X_test, y_train, y_test = splits
    np.savez(
        os.path.join(PROCESSED_DIR, "cic_centralized_split.npz"),
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
    )
    print("\n[DONE] CIC-IDS-2017 preprocessing complete.")
    print(f"  Centralized split  : {PROCESSED_DIR}/cic_centralized_split.npz")
    print(f"  Client partitions  : {PROCESSED_DIR}/cicids/client_A|B|C/")


if __name__ == "__main__":
    main()
