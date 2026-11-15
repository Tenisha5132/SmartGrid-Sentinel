#!/usr/bin/env python3
# =============================================================================
# scripts/run_sceecs_experiments.py
# Reproducible multi-seed comparison for the SC-EECS revisions:
#
#   centralized          -> one model trained on the pooled client train sets
#   local_only           -> one model per client, no parameter sharing
#   fedavg_no_class_weights
#   fedavg_class_weights
#
# All four methods are evaluated on exactly the same held-out test set: the
# union of the existing per-client test partitions produced by the unchanged
# preprocessing/preprocess_hai.py pipeline. The union is disjoint from every
# training partition, so no test row is ever seen during training.
#
# For every method/seed this script writes:
#   - per-class precision / recall / F1 (Normal, Attack)
#   - confusion matrices
#   - per-client metrics
#   - full raw metrics for both the shared test set and each client test set
#
# Nothing in this script reads or modifies previously reported numbers; every
# value is computed from the trained models during the run.
#
# Run (from the repo root):
#   python scripts/run_sceecs_experiments.py
#   python scripts/run_sceecs_experiments.py --seeds 42 1 2 3 4
# =============================================================================

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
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
    FL_ROUNDS,
    LOCAL_BATCH_SIZE,
    LOCAL_EPOCHS,
    NN_DROPOUT,
    NN_HIDDEN_LAYERS,
    NN_LR,
    NN_WEIGHT_DECAY,
    NUM_CLASSES,
    NUM_FEATURES,
    PROCESSED_DIR,
    RESULTS_DIR,
)
from models.nn_model import (  # noqa: E402
    DEVICE,
    SmartGridModelWrapper,
    set_global_seed,
)

CLIENTS = ["client_A", "client_B", "client_C"]
DEFAULT_SEEDS = [42, 1, 2, 3, 4]
LABELS = list(range(NUM_CLASSES))
CLASS_LABEL_NAMES = [CLASS_NAMES[i] for i in LABELS]

EVAL_BATCH_SIZE = 4096


# ── Data loading ─────────────────────────────────────────────────────────────
def load_client_split(client_name: str):
    cdir = os.path.join(PROCESSED_DIR, client_name)
    train_path = os.path.join(cdir, "train.csv")
    test_path = os.path.join(cdir, "test.csv")
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(
            f"Missing processed split for {client_name} in {cdir}. "
            "Run `python preprocessing/preprocess_hai.py` first."
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    feature_cols = [c for c in train_df.columns if c != "attack_class"]
    if len(feature_cols) != NUM_FEATURES:
        raise ValueError(
            f"{client_name}: expected {NUM_FEATURES} features, got {len(feature_cols)}"
        )
    return {
        "name": client_name,
        "feature_cols": feature_cols,
        "X_train": train_df[feature_cols].values.astype(np.float32),
        "y_train": train_df["attack_class"].values.astype(np.int64),
        "X_test": test_df[feature_cols].values.astype(np.float32),
        "y_test": test_df["attack_class"].values.astype(np.int64),
        "train_path": train_path,
        "test_path": test_path,
    }


def load_all_data():
    splits = {name: load_client_split(name) for name in CLIENTS}
    feature_cols = splits[CLIENTS[0]]["feature_cols"]
    for name in CLIENTS[1:]:
        if splits[name]["feature_cols"] != feature_cols:
            raise ValueError(f"Feature order mismatch for {name}")

    X_test = np.concatenate([splits[c]["X_test"] for c in CLIENTS], axis=0)
    y_test = np.concatenate([splits[c]["y_test"] for c in CLIENTS], axis=0)
    X_train_pooled = np.concatenate([splits[c]["X_train"] for c in CLIENTS], axis=0)
    y_train_pooled = np.concatenate([splits[c]["y_train"] for c in CLIENTS], axis=0)
    return splits, feature_cols, X_train_pooled, y_train_pooled, X_test, y_test


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Metrics ──────────────────────────────────────────────────────────────────
def predict_labels(model: SmartGridModelWrapper, X: np.ndarray) -> np.ndarray:
    model.model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), EVAL_BATCH_SIZE):
            xb = torch.tensor(
                X[i:i + EVAL_BATCH_SIZE], dtype=torch.float32
            ).to(DEVICE)
            preds.append(model.model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=np.int64)


def metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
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
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 6),
        "weighted_precision": round(float(precision_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)), 6),
        "weighted_recall": round(float(recall_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_labels": CLASS_LABEL_NAMES,
        "n_samples": int(len(y_true)),
    }


def evaluate_model(model: SmartGridModelWrapper, X: np.ndarray, y: np.ndarray) -> dict:
    return metric_block(y, predict_labels(model, X))


def flatten_metric_row(method: str, seed: int, block: dict) -> dict:
    row = {
        "method": method,
        "seed": seed,
        "n_samples": block["n_samples"],
        "accuracy": block["accuracy"],
        "macro_precision": block["macro_precision"],
        "macro_recall": block["macro_recall"],
        "macro_f1": block["macro_f1"],
        "weighted_precision": block["weighted_precision"],
        "weighted_recall": block["weighted_recall"],
        "weighted_f1": block["weighted_f1"],
    }
    for class_name, values in block["per_class"].items():
        key = class_name.lower()
        row[f"{key}_precision"] = values["precision"]
        row[f"{key}_recall"] = values["recall"]
        row[f"{key}_f1"] = values["f1"]
        row[f"{key}_support"] = values["support"]
    return row


# ── Training routines ────────────────────────────────────────────────────────
def train_centralized(X_train, y_train, epochs: int, weighted: bool):
    class_weights = (
        SmartGridModelWrapper.compute_class_weights(y_train) if weighted else None
    )
    model = SmartGridModelWrapper(
        client_id="centralized", class_weights=class_weights
    )
    history = model.fit(
        X_train, y_train, epochs=epochs,
        batch_size=LOCAL_BATCH_SIZE, verbose=False,
    )
    return model, history, class_weights


def train_local_only(splits, epochs: int, weighted: bool):
    models = {}
    histories = {}
    class_weights = {}
    for name in CLIENTS:
        split = splits[name]
        cw = SmartGridModelWrapper.compute_class_weights(split["y_train"]) if weighted else None
        model = SmartGridModelWrapper(client_id=f"local-{name}", class_weights=cw)
        histories[name] = model.fit(
            split["X_train"], split["y_train"], epochs=epochs,
            batch_size=LOCAL_BATCH_SIZE, verbose=False,
        )
        models[name] = model
        class_weights[name] = None if cw is None else cw.tolist()
    return models, histories, class_weights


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


def train_fedavg(splits, X_test, y_test, rounds: int, local_epochs: int, weighted: bool):
    client_models = {}
    class_weights = {}
    for name in CLIENTS:
        split = splits[name]
        cw = SmartGridModelWrapper.compute_class_weights(split["y_train"]) if weighted else None
        client_models[name] = SmartGridModelWrapper(
            client_id=f"fedavg-{name}", class_weights=cw
        )
        class_weights[name] = None if cw is None else cw.tolist()

    global_model = SmartGridModelWrapper(client_id="fedavg-global")
    round_history = []

    for server_round in range(1, rounds + 1):
        weights = []
        counts = []
        for name in CLIENTS:
            split = splits[name]
            client_models[name].set_weights(global_model.get_weights())
            client_models[name].fit(
                split["X_train"], split["y_train"], epochs=local_epochs,
                batch_size=LOCAL_BATCH_SIZE, verbose=False,
            )
            weights.append(client_models[name].get_weights())
            counts.append(len(split["X_train"]))

        global_model.set_weights(aggregate_fedavg(weights, counts))
        round_metrics = evaluate_model(global_model, X_test, y_test)
        round_history.append({
            "round": server_round,
            "aggregated_samples": int(sum(counts)),
            "global_test": round_metrics,
        })
        print(
            f"      round {server_round:02d}/{rounds} | "
            f"acc={round_metrics['accuracy']:.4f} | "
            f"macro_f1={round_metrics['macro_f1']:.4f} | "
            f"attack_recall={round_metrics['per_class']['Attack']['recall']:.4f}"
        )

    return global_model, client_models, round_history, class_weights


# ── Experiment driver ────────────────────────────────────────────────────────
def run_method(
    method: str,
    seed: int,
    splits,
    X_train_pooled,
    y_train_pooled,
    X_test,
    y_test,
    centralized_epochs: int,
    rounds: int,
    local_epochs: int,
):
    print(f"\n  [{method}] seed={seed}")
    set_global_seed(seed)

    result = {"seed": seed, "method": method}
    if method == "centralized":
        model, history, class_weights = train_centralized(
            X_train_pooled, y_train_pooled, centralized_epochs, weighted=True
        )
        result["class_weights_pooled"] = class_weights.tolist()
        result["training_history"] = history
        result["global_test"] = evaluate_model(model, X_test, y_test)
        result["per_client_test"] = {
            name: evaluate_model(model, splits[name]["X_test"], splits[name]["y_test"])
            for name in CLIENTS
        }
        result["per_client_global_test"] = {}

    elif method == "local_only":
        models, histories, class_weights = train_local_only(
            splits, centralized_epochs, weighted=True
        )
        result["class_weights_per_client"] = class_weights
        result["training_history"] = histories
        result["per_client_test"] = {}
        result["per_client_global_test"] = {}
        pooled_pred = []
        pooled_true = []
        for name in CLIENTS:
            model = models[name]
            split = splits[name]
            result["per_client_test"][name] = evaluate_model(
                model, split["X_test"], split["y_test"]
            )
            result["per_client_global_test"][name] = evaluate_model(
                model, X_test, y_test
            )
            pooled_pred.append(predict_labels(model, split["X_test"]))
            pooled_true.append(split["y_test"])
        result["global_test"] = metric_block(
            np.concatenate(pooled_true), np.concatenate(pooled_pred)
        )

    elif method in ("fedavg_no_class_weights", "fedavg_class_weights"):
        weighted = method == "fedavg_class_weights"
        global_model, client_models, round_history, class_weights = train_fedavg(
            splits, X_test, y_test, rounds, local_epochs, weighted
        )
        result["class_weights_per_client"] = class_weights
        result["round_history"] = round_history
        result["global_test"] = evaluate_model(global_model, X_test, y_test)
        result["per_client_test"] = {
            name: evaluate_model(
                global_model, splits[name]["X_test"], splits[name]["y_test"]
            )
            for name in CLIENTS
        }
        result["per_client_global_test"] = {}
        result["per_client_local_model_test"] = {
            name: evaluate_model(
                client_models[name], splits[name]["X_test"], splits[name]["y_test"]
            )
            for name in CLIENTS
        }

    else:
        raise ValueError(f"Unknown method: {method}")

    return result


def build_summary(raw_results, seeds):
    methods = sorted(raw_results.keys())
    rows = []
    for method in methods:
        for seed in seeds:
            block = raw_results[method][f"seed_{seed}"]
            rows.append(flatten_metric_row(method, seed, block["global_test"]))
    per_seed_df = pd.DataFrame(rows)

    numeric_cols = [
        c for c in per_seed_df.columns
        if c not in ("method", "seed") and not c.endswith("_support")
    ]
    grouped = per_seed_df.groupby("method")[numeric_cols]
    mean_df = grouped.mean().reset_index()
    std_df = grouped.std(ddof=1).reset_index()

    summary_csv = mean_df.merge(std_df, on="method", suffixes=("_mean", "_std"))
    summary_json = {}
    for _, row in summary_csv.iterrows():
        method = row["method"]
        summary_json[method] = {}
        for col in numeric_cols:
            summary_json[method][col] = {
                "mean": round(float(row[f"{col}_mean"]), 6),
                "std": round(float(row[f"{col}_std"]), 6) if not pd.isna(
                    row[f"{col}_std"]
                ) else 0.0,
            }
    return per_seed_df, summary_csv, summary_json


def build_per_class_csv(raw_results, seeds):
    rows = []
    for method in sorted(raw_results.keys()):
        for seed in seeds:
            block = raw_results[method][f"seed_{seed}"]["global_test"]
            for class_name, values in block["per_class"].items():
                rows.append({
                    "method": method,
                    "seed": seed,
                    "class": class_name,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1": values["f1"],
                    "support": values["support"],
                })
    return pd.DataFrame(rows)


def build_per_client_csv(raw_results, seeds):
    rows = []
    for method in sorted(raw_results.keys()):
        for seed in seeds:
            block = raw_results[method][f"seed_{seed}"]
            scopes = {
                "client_test": block.get("per_client_test", {}),
                "client_global_test": block.get("per_client_global_test", {}),
                "client_local_model_test": block.get("per_client_local_model_test", {}),
            }
            for scope, per_client in scopes.items():
                for client_name, metrics in per_client.items():
                    row = flatten_metric_row(method, seed, metrics)
                    row["client"] = client_name
                    row["scope"] = scope
                    rows.append(row)
    return pd.DataFrame(rows)


def build_confusion_json(raw_results, seeds):
    out = {}
    for method in sorted(raw_results.keys()):
        out[method] = {}
        for seed in seeds:
            block = raw_results[method][f"seed_{seed}"]
            out[method][f"seed_{seed}"] = {
                "global_test": {
                    "labels": block["global_test"]["class_labels"],
                    "matrix": block["global_test"]["confusion_matrix"],
                },
                "per_client_test": {
                    name: {
                        "labels": metrics["class_labels"],
                        "matrix": metrics["confusion_matrix"],
                    }
                    for name, metrics in block.get("per_client_test", {}).items()
                },
            }
            if block.get("per_client_local_model_test"):
                out[method][f"seed_{seed}"]["per_client_local_model_test"] = {
                    name: {
                        "labels": metrics["class_labels"],
                        "matrix": metrics["confusion_matrix"],
                    }
                    for name, metrics in block["per_client_local_model_test"].items()
                }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument(
        "--methods", nargs="+", default=[
            "centralized",
            "local_only",
            "fedavg_no_class_weights",
            "fedavg_class_weights",
        ],
    )
    parser.add_argument("--rounds", type=int, default=FL_ROUNDS)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument(
        "--centralized-epochs",
        type=int,
        default=FL_ROUNDS * LOCAL_EPOCHS,
        help="Epochs for centralized/local-only runs; defaults to the total "
             "number of local epochs each FedAvg client performs "
             "(rounds * local_epochs).",
    )
    parser.add_argument("--out-dir", default=RESULTS_DIR)
    parser.add_argument(
        "--tag", default="sceecs",
        help="Prefix for output files written into --out-dir.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    print("=" * 74)
    print("  SMARTGRID SENTINEL — SC-EECS MULTI-SEED EXPERIMENTS")
    print("=" * 74)
    print(f"  Seeds              : {args.seeds}")
    print(f"  Methods            : {args.methods}")
    print(f"  FedAvg rounds      : {args.rounds}")
    print(f"  Local epochs/round : {args.local_epochs}")
    print(f"  Centralized epochs : {args.centralized_epochs}")
    print(f"  Output dir         : {args.out_dir}")

    splits, feature_cols, X_train_pooled, y_train_pooled, X_test, y_test = load_all_data()
    print(f"\n  Shared held-out test set: {X_test.shape[0]:,} rows "
          f"({np.bincount(y_test, minlength=NUM_CLASSES).tolist()} per class)")
    print(f"  Pooled train set        : {X_train_pooled.shape[0]:,} rows")
    for name in CLIENTS:
        s = splits[name]
        print(f"    {name}: train={len(s['X_train']):,} test={len(s['X_test']):,}")

    config = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "HAI 21.03 (existing processed_data splits)",
        "preprocessing": "preprocessing/preprocess_hai.py (unchanged)",
        "feature_columns": feature_cols,
        "num_features": NUM_FEATURES,
        "num_classes": NUM_CLASSES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "clients": CLIENTS,
        "seeds": args.seeds,
        "methods": args.methods,
        "fedavg_rounds": args.rounds,
        "local_epochs_per_round": args.local_epochs,
        "local_epochs_total_per_client": (
            args.rounds * args.local_epochs
        ),
        "centralized_epochs": args.centralized_epochs,
        "local_only_epochs": args.centralized_epochs,
        "batch_size": LOCAL_BATCH_SIZE,
        "learning_rate": NN_LR,
        "weight_decay": NN_WEIGHT_DECAY,
        "dropout": NN_DROPOUT,
        "hidden_layers": NN_HIDDEN_LAYERS,
        "centralized_class_weighted": True,
        "local_only_class_weighted": True,
        "fedavg_no_class_weights_class_weighted": False,
        "fedavg_class_weights_class_weighted": True,
        "evaluation_set": (
            "union of per-client held-out test partitions, used unchanged for "
            "every method and every seed; each row is predicted exactly once"
        ),
        "std_ddof": 1,
        "data_fingerprints": {
            "pooled_train_sha256": hashlib.sha256(
                np.ascontiguousarray(X_train_pooled).tobytes()
                + np.ascontiguousarray(y_train_pooled).tobytes()
            ).hexdigest(),
            "shared_test_sha256": hashlib.sha256(
                np.ascontiguousarray(X_test).tobytes()
                + np.ascontiguousarray(y_test).tobytes()
            ).hexdigest(),
            "client_files": {
                name: {
                    "train_sha256": sha256_file(splits[name]["train_path"]),
                    "test_sha256": sha256_file(splits[name]["test_path"]),
                }
                for name in CLIENTS
            },
        },
    }

    started = time.time()
    raw_results = {method: {} for method in args.methods}
    for method in args.methods:
        for seed in args.seeds:
            result = run_method(
                method=method,
                seed=seed,
                splits=splits,
                X_train_pooled=X_train_pooled,
                y_train_pooled=y_train_pooled,
                X_test=X_test,
                y_test=y_test,
                centralized_epochs=args.centralized_epochs,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
            )
            raw_results[method][f"seed_{seed}"] = result
            block = result["global_test"]
            print(
                f"      DONE | acc={block['accuracy']:.4f} | "
                f"macro_f1={block['macro_f1']:.4f} | "
                f"Normal F1={block['per_class']['Normal']['f1']:.4f} | "
                f"Attack F1={block['per_class']['Attack']['f1']:.4f} | "
                f"Attack recall={block['per_class']['Attack']['recall']:.4f}"
            )

    elapsed = time.time() - started
    per_seed_df, summary_csv, summary_json = build_summary(raw_results, args.seeds)
    per_class_df = build_per_class_csv(raw_results, args.seeds)
    per_client_df = build_per_client_csv(raw_results, args.seeds)
    confusion = build_confusion_json(raw_results, args.seeds)

    prefix = args.tag
    raw_path = os.path.join(args.out_dir, f"{prefix}_metrics_raw.json")
    config_path = os.path.join(args.out_dir, f"{prefix}_experiment_config.json")
    per_seed_path = os.path.join(args.out_dir, f"{prefix}_metrics_per_seed.csv")
    per_class_path = os.path.join(args.out_dir, f"{prefix}_per_class_metrics.csv")
    per_client_path = os.path.join(args.out_dir, f"{prefix}_per_client_metrics.csv")
    confusion_path = os.path.join(args.out_dir, f"{prefix}_confusion_matrices.json")
    summary_csv_path = os.path.join(args.out_dir, f"{prefix}_summary_mean_std.csv")
    summary_json_path = os.path.join(args.out_dir, f"{prefix}_summary_mean_std.json")

    config["elapsed_seconds"] = round(elapsed, 3)
    with open(raw_path, "w") as f:
        json.dump({
            "config": config,
            "methods": raw_results,
            "summary": summary_json,
            "per_seed_table": per_seed_df.to_dict(orient="records"),
        }, f, indent=2)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    per_seed_df.to_csv(per_seed_path, index=False)
    per_class_df.to_csv(per_class_path, index=False)
    per_client_df.to_csv(per_client_path, index=False)
    with open(confusion_path, "w") as f:
        json.dump(confusion, f, indent=2)
    summary_csv.to_csv(summary_csv_path, index=False)
    with open(summary_json_path, "w") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 74)
    print("  SUMMARY (mean ± std across seeds, shared held-out test set)")
    print("=" * 74)
    for method in args.methods:
        s = summary_json[method]
        print(
            f"  {method:<26} acc={s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f} | "
            f"macroF1={s['macro_f1']['mean']:.4f}±{s['macro_f1']['std']:.4f} | "
            f"AttackR={s['attack_recall']['mean']:.4f}±{s['attack_recall']['std']:.4f}"
        )
    print(f"\n  Elapsed: {elapsed:.1f}s")
    print(f"  Raw metrics        -> {raw_path}")
    print(f"  Per-seed table     -> {per_seed_path}")
    print(f"  Per-class P/R/F1   -> {per_class_path}")
    print(f"  Per-client metrics -> {per_client_path}")
    print(f"  Confusion matrices -> {confusion_path}")
    print(f"  Summary mean/std   -> {summary_csv_path}")
    print(f"  Experiment config  -> {config_path}")


if __name__ == "__main__":
    main()
