#!/usr/bin/env python3
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    CLASS_NAMES,
    LOCAL_BATCH_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_FEATURES,
    PROCESSED_DIR,
)
from models.nn_model import (  # noqa: E402
    DEVICE,
    SmartGridModelWrapper,
    set_global_seed,
)

CLIENTS = ["client_A", "client_B", "client_C"]
LABELS = list(range(NUM_CLASSES))
CLASS_LABEL_NAMES = [CLASS_NAMES[i] for i in LABELS]
NORMAL_ID = 0
ATTACK_ID = 1
EVAL_BATCH_SIZE = 4096
DATA_DIR = os.path.join(PROCESSED_DIR, "episode_disjoint")
MODEL_DIR = os.path.join(MODELS_DIR, "revision")
METADATA_PATH = os.path.join(DATA_DIR, "split_metadata.json")
FEATURE_PATH = os.path.join(DATA_DIR, "feature_columns.txt")


def ensure_data():
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            f"{METADATA_PATH} not found. Run preprocessing/preprocess_hai_episode.py"
        )


def load_feature_columns():
    ensure_data()
    with open(FEATURE_PATH) as f:
        cols = [line.strip() for line in f if line.strip()]
    if len(cols) != NUM_FEATURES:
        raise ValueError(f"Expected {NUM_FEATURES} features, found {len(cols)}")
    return cols


def load_split(client: str, split: str, feature_cols: list[str]):
    path = os.path.join(DATA_DIR, client, f"{split}.csv")
    df = pd.read_csv(path)
    actual = [c for c in df.columns if c != "attack_class"]
    if actual != feature_cols:
        raise ValueError(f"{path}: feature order mismatch")
    return {
        "X": df[feature_cols].values.astype(np.float32),
        "y": df["attack_class"].values.astype(np.int64),
        "path": path,
    }


def load_data():
    feature_cols = load_feature_columns()
    splits = {}
    for client in CLIENTS:
        splits[client] = {
            name: load_split(client, name, feature_cols)
            for name in ("train", "val", "test")
        }
    X_train = np.concatenate([splits[c]["train"]["X"] for c in CLIENTS])
    y_train = np.concatenate([splits[c]["train"]["y"] for c in CLIENTS])
    X_val = np.concatenate([splits[c]["val"]["X"] for c in CLIENTS])
    y_val = np.concatenate([splits[c]["val"]["y"] for c in CLIENTS])
    X_test = np.concatenate([splits[c]["test"]["X"] for c in CLIENTS])
    y_test = np.concatenate([splits[c]["test"]["y"] for c in CLIENTS])
    return {
        "feature_cols": feature_cols,
        "splits": splits,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def array_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes()
    ).hexdigest()


def predict_proba(model: SmartGridModelWrapper, X: np.ndarray) -> np.ndarray:
    model.model.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X), EVAL_BATCH_SIZE):
            xb = torch.tensor(
                X[i:i + EVAL_BATCH_SIZE], dtype=torch.float32
            ).to(DEVICE)
            logits = model.model(xb)
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not chunks:
        return np.empty((0, NUM_CLASSES), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def metric_block(y_true: np.ndarray, y_pred: np.ndarray, risk: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    if len(np.unique(y_true)) > 1:
        pr_auc = float(average_precision_score(y_true, risk))
    else:
        pr_auc = float("nan")
    per_class = {}
    for idx, class_id in enumerate(LABELS):
        per_class[CLASS_NAMES[class_id]] = {
            "precision": round(float(precision[idx]), 6),
            "recall": round(float(recall[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": int(support[idx]),
        }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(float(precision_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )), 6),
        "macro_recall": round(float(recall_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )), 6),
        "macro_f1": round(float(f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )), 6),
        "weighted_precision": round(float(precision_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
        )), 6),
        "weighted_recall": round(float(recall_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
        )), 6),
        "weighted_f1": round(float(f1_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
        )), 6),
        "pr_auc": round(pr_auc, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "class_labels": CLASS_LABEL_NAMES,
        "n_samples": int(len(y_true)),
    }


def calibrate_threshold(
    model: SmartGridModelWrapper,
    X_val: np.ndarray,
    y_val: np.ndarray,
    percentile: float = 99.0,
):
    normal_mask = y_val == NORMAL_ID
    n_normal = int(normal_mask.sum())
    if n_normal == 0:
        raise ValueError("Validation split has no Normal rows")
    probs = predict_proba(model, X_val[normal_mask])
    risks = 1.0 - probs[:, NORMAL_ID]
    return float(np.percentile(risks, percentile)), n_normal


def evaluate_operating_points(
    model: SmartGridModelWrapper,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float,
):
    probs = predict_proba(model, X)
    risk = 1.0 - probs[:, NORMAL_ID]
    argmax_pred = probs.argmax(axis=1).astype(np.int64)
    threshold_pred = (risk > threshold).astype(np.int64)
    return {
        "argmax": metric_block(y, argmax_pred, risk),
        "dt_threshold": metric_block(y, threshold_pred, risk),
    }


def compute_class_weights(y: np.ndarray, exponent: float = 1.0) -> np.ndarray:
    base = SmartGridModelWrapper.compute_class_weights(y)
    if abs(exponent - 1.0) < 1e-12:
        return base
    powered = np.power(base, exponent)
    return powered * (base.mean() / powered.mean())


def aggregate_fedavg(weight_list, sample_counts):
    total = float(sum(sample_counts))
    if total <= 0:
        raise ValueError("FedAvg received zero total samples")
    aggregated = []
    for layer_idx in range(len(weight_list[0])):
        layer = np.zeros_like(weight_list[0][layer_idx], dtype=np.float64)
        for weights, n in zip(weight_list, sample_counts):
            layer += weights[layer_idx].astype(np.float64) * (n / total)
        aggregated.append(layer.astype(weight_list[0][layer_idx].dtype))
    return aggregated


def train_centralized(X, y, epochs, exponent=None, seed=42):
    set_global_seed(seed)
    weights = compute_class_weights(y, exponent) if exponent is not None else None
    model = SmartGridModelWrapper(client_id="centralized", class_weights=weights)
    model.fit(X, y, epochs=epochs, batch_size=LOCAL_BATCH_SIZE, verbose=False)
    return model, weights


def train_local_only(splits, epochs, exponent=None, seed=42):
    set_global_seed(seed)
    models = {}
    weights = {}
    for client in CLIENTS:
        train = splits[client]["train"]
        cw = (
            compute_class_weights(train["y"], exponent)
            if exponent is not None else None
        )
        model = SmartGridModelWrapper(
            client_id=f"local-{client}", class_weights=cw
        )
        model.fit(
            train["X"], train["y"], epochs=epochs,
            batch_size=LOCAL_BATCH_SIZE, verbose=False,
        )
        models[client] = model
        weights[client] = None if cw is None else cw.tolist()
    return models, weights


def train_fedavg(
    splits,
    rounds,
    local_epochs,
    exponent=None,
    seed=42,
    on_round=None,
):
    set_global_seed(seed)
    clients = {}
    class_weights = {}
    for client in CLIENTS:
        train = splits[client]["train"]
        cw = (
            compute_class_weights(train["y"], exponent)
            if exponent is not None else None
        )
        clients[client] = SmartGridModelWrapper(
            client_id=f"fedavg-{client}", class_weights=cw
        )
        class_weights[client] = None if cw is None else cw.tolist()

    global_model = SmartGridModelWrapper(client_id="fedavg-global")
    for server_round in range(1, rounds + 1):
        weights = []
        counts = []
        for client in CLIENTS:
            train = splits[client]["train"]
            clients[client].set_weights(global_model.get_weights())
            clients[client].fit(
                train["X"], train["y"], epochs=local_epochs,
                batch_size=LOCAL_BATCH_SIZE, verbose=False,
            )
            weights.append(clients[client].get_weights())
            counts.append(len(train["X"]))
        global_model.set_weights(aggregate_fedavg(weights, counts))
        if on_round is not None:
            on_round(server_round, global_model)
    return global_model, clients, class_weights


def save_checkpoint(model: SmartGridModelWrapper, name: str) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, name)
    model.save(path)
    return path


def flatten_metric(method: str, seed: int, operating_point: str, block: dict):
    row = {
        "method": method,
        "seed": seed,
        "operating_point": operating_point,
        "n_samples": block["n_samples"],
        "accuracy": block["accuracy"],
        "macro_precision": block["macro_precision"],
        "macro_recall": block["macro_recall"],
        "macro_f1": block["macro_f1"],
        "weighted_precision": block["weighted_precision"],
        "weighted_recall": block["weighted_recall"],
        "weighted_f1": block["weighted_f1"],
        "pr_auc": block["pr_auc"],
        "cm_tn": block["confusion"]["tn"],
        "cm_fp": block["confusion"]["fp"],
        "cm_fn": block["confusion"]["fn"],
        "cm_tp": block["confusion"]["tp"],
    }
    for class_name, values in block["per_class"].items():
        key = class_name.lower()
        row[f"{key}_precision"] = values["precision"]
        row[f"{key}_recall"] = values["recall"]
        row[f"{key}_f1"] = values["f1"]
        row[f"{key}_support"] = values["support"]
    return row


def load_metadata():
    ensure_data()
    with open(METADATA_PATH) as f:
        return json.load(f)
