#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import LOCAL_BATCH_SIZE, NN_LR, NN_WEIGHT_DECAY, RESULTS_DIR  # noqa: E402
from scripts.revision_common import (  # noqa: E402
    ATTACK_ID,
    CLASS_LABEL_NAMES,
    CLIENTS,
    MODEL_DIR,
    array_fingerprint,
    calibrate_threshold,
    evaluate_operating_points,
    flatten_metric,
    load_data,
    load_metadata,
    metric_block,
    predict_proba,
    save_checkpoint,
    train_centralized,
    train_fedavg,
    train_local_only,
)

DEFAULT_SEEDS = [42, 1, 2, 3, 4]
DEFAULT_METHODS = [
    "centralized",
    "local_only",
    "fedavg_no_class_weights",
    "fedavg_class_weights",
]
OPERATING_POINTS = ["argmax", "dt_threshold"]


def operating_arrays(model, X, threshold):
    probs = predict_proba(model, X)
    risk = 1.0 - probs[:, 0]
    return {
        "risk": risk,
        "argmax_pred": probs.argmax(axis=1).astype(np.int64),
        "threshold_pred": (risk > threshold).astype(np.int64),
    }


def single_model_result(model, X_test, y_test, X_val, y_val):
    threshold, n_normal = calibrate_threshold(model, X_val, y_val)
    arrays = operating_arrays(model, X_test, threshold)
    blocks = {
        "argmax": metric_block(y_test, arrays["argmax_pred"], arrays["risk"]),
        "dt_threshold": metric_block(
            y_test, arrays["threshold_pred"], arrays["risk"]
        ),
    }
    return {
        "threshold": threshold,
        "threshold_mean": threshold,
        "n_val_normal": n_normal,
        "global_test": blocks,
    }


def local_only_result(models, splits):
    per_client = {}
    pooled = {
        "risk": [],
        "argmax_pred": [],
        "threshold_pred": [],
        "y": [],
    }
    thresholds = {}
    for client in CLIENTS:
        model = models[client]
        val = splits[client]["val"]
        test = splits[client]["test"]
        threshold, n_normal = calibrate_threshold(
            model, val["X"], val["y"]
        )
        arrays = operating_arrays(model, test["X"], threshold)
        per_client[client] = {
            "threshold": threshold,
            "n_val_normal": n_normal,
            "global_test": {
                "argmax": metric_block(
                    test["y"], arrays["argmax_pred"], arrays["risk"]
                ),
                "dt_threshold": metric_block(
                    test["y"], arrays["threshold_pred"], arrays["risk"]
                ),
            },
        }
        thresholds[client] = threshold
        pooled["risk"].append(arrays["risk"])
        pooled["argmax_pred"].append(arrays["argmax_pred"])
        pooled["threshold_pred"].append(arrays["threshold_pred"])
        pooled["y"].append(test["y"])

    risk = np.concatenate(pooled["risk"])
    argmax_pred = np.concatenate(pooled["argmax_pred"])
    threshold_pred = np.concatenate(pooled["threshold_pred"])
    y = np.concatenate(pooled["y"])
    threshold_values = np.array(list(thresholds.values()), dtype=np.float64)
    return {
        "threshold": thresholds,
        "threshold_mean": float(threshold_values.mean()),
        "n_val_normal": int(sum(
            per_client[c]["n_val_normal"] for c in CLIENTS
        )),
        "global_test": {
            "argmax": metric_block(y, argmax_pred, risk),
            "dt_threshold": metric_block(y, threshold_pred, risk),
        },
        "per_client_test": per_client,
    }


def run_seed(method, seed, data, args):
    splits = data["splits"]
    if method == "centralized":
        model, weights = train_centralized(
            data["X_train"], data["y_train"], args.centralized_epochs,
            exponent=1.0, seed=seed,
        )
        result = single_model_result(
            model, data["X_test"], data["y_test"], data["X_val"], data["y_val"]
        )
        result["class_weights"] = weights.tolist()
        result["checkpoint"] = save_checkpoint(
            model, f"centralized_seed{seed}.pt"
        )
        return result

    if method == "local_only":
        models, weights = train_local_only(
            splits, args.centralized_epochs, exponent=1.0, seed=seed
        )
        result = local_only_result(models, splits)
        result["class_weights_per_client"] = weights
        result["checkpoints"] = {
            client: save_checkpoint(
                models[client], f"local_only_{client}_seed{seed}.pt"
            )
            for client in CLIENTS
        }
        return result

    if method in ("fedavg_no_class_weights", "fedavg_class_weights"):
        exponent = 1.0 if method == "fedavg_class_weights" else None
        model, _, weights = train_fedavg(
            splits, args.rounds, args.local_epochs,
            exponent=exponent, seed=seed,
        )
        result = single_model_result(
            model, data["X_test"], data["y_test"], data["X_val"], data["y_val"]
        )
        result["class_weights_per_client"] = weights
        result["checkpoint"] = save_checkpoint(
            model, f"{method}_seed{seed}.pt"
        )
        return result

    raise ValueError(f"Unknown method: {method}")


def write_partial(path, config, raw):
    with open(path, "w") as f:
        json.dump({
            "config": config,
            "methods": {
                method: {
                    f"seed_{seed}": value for seed, value in seeds.items()
                }
                for method, seeds in raw.items()
            },
        }, f, indent=2)


def build_tables(raw, seeds, methods):
    rows = []
    threshold_rows = []
    for method in methods:
        for seed in seeds:
            result = raw[method][seed]
            for op in OPERATING_POINTS:
                row = flatten_metric(
                    method, seed, op, result["global_test"][op]
                )
                row["threshold"] = (
                    result["threshold_mean"] if op == "dt_threshold" else np.nan
                )
                rows.append(row)

            if method == "local_only":
                for client in CLIENTS:
                    threshold_rows.append({
                        "method": method,
                        "seed": seed,
                        "client": client,
                        "threshold": result["per_client_test"][client][
                            "threshold"
                        ],
                        "n_val_normal": result["per_client_test"][client][
                            "n_val_normal"
                        ],
                    })
            else:
                threshold_rows.append({
                    "method": method,
                    "seed": seed,
                    "client": "shared",
                    "threshold": result["threshold"],
                    "n_val_normal": result["n_val_normal"],
                })

    per_seed = pd.DataFrame(rows)
    numeric = [
        c for c in per_seed.columns
        if c not in ("method", "seed", "operating_point")
        and not c.endswith("_support")
    ]
    grouped = per_seed.groupby(["method", "operating_point"])[numeric]
    mean_df = grouped.mean().reset_index()
    std_df = grouped.std(ddof=1).reset_index()
    summary = mean_df.merge(
        std_df, on=["method", "operating_point"], suffixes=("_mean", "_std")
    )
    ordered = ["method", "operating_point"]
    for col in numeric:
        if col in ("n_samples", "threshold"):
            continue
        ordered.extend([f"{col}_mean", f"{col}_std"])
    for col in ("threshold", "n_samples"):
        ordered.extend([f"{col}_mean", f"{col}_std"])
    summary = summary[ordered]
    return per_seed, summary, pd.DataFrame(threshold_rows)


def build_confusion(raw, seeds, methods):
    out = {}
    for method in methods:
        out[method] = {}
        for seed in seeds:
            result = raw[method][seed]
            entry = {
                op: {
                    "labels": CLASS_LABEL_NAMES,
                    "matrix": result["global_test"][op]["confusion_matrix"],
                }
                for op in OPERATING_POINTS
            }
            if method == "local_only":
                entry["per_client_test"] = {
                    client: {
                        op: {
                            "labels": CLASS_LABEL_NAMES,
                            "matrix": result["per_client_test"][client][
                                "global_test"
                            ][op]["confusion_matrix"],
                        }
                        for op in OPERATING_POINTS
                    }
                    for client in CLIENTS
                }
            out[method][f"seed_{seed}"] = entry
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--centralized-epochs", type=int, default=30)
    parser.add_argument("--out-dir", default=RESULTS_DIR)
    parser.add_argument("--tag", default="sceecs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(max(1, min(12, os.cpu_count() or 1)))
    data = load_data()
    metadata = load_metadata()

    print("=" * 74)
    print("  SC-EECS REVISION EXPERIMENTS")
    print("=" * 74)
    print(f"  Seeds: {args.seeds}")
    print(f"  Methods: {args.methods}")
    print(f"  Shared test rows: {len(data['X_test']):,}")
    print(f"  Validation rows: {len(data['X_val']):,}")
    print(f"  Train rows: {len(data['X_train']):,}")
    print(f"  Threshold percentile: 99 on validation Normal flows only")

    config = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": os.path.join(BASE_DIR, "processed_data", "episode_disjoint"),
        "split_metadata": metadata,
        "seeds": args.seeds,
        "methods": args.methods,
        "fedavg_rounds": args.rounds,
        "local_epochs_per_round": args.local_epochs,
        "centralized_epochs": args.centralized_epochs,
        "local_only_epochs": args.centralized_epochs,
        "batch_size": LOCAL_BATCH_SIZE,
        "learning_rate": NN_LR,
        "weight_decay": NN_WEIGHT_DECAY,
        "operating_points": {
            "argmax": "argmax of model softmax",
            "dt_threshold": "risk = 1 - P(Normal); Attack if risk > T; "
                            "T = 99th percentile of validation Normal risk",
        },
        "threshold_calibration": "training-excluded validation split only",
        "shared_test": {
            "rows": int(len(data["X_test"])),
            "attacks": int(data["y_test"].sum()),
            "sha256": array_fingerprint(data["X_test"], data["y_test"]),
        },
        "validation": {
            "rows": int(len(data["X_val"])),
            "attacks": int(data["y_val"].sum()),
            "sha256": array_fingerprint(data["X_val"], data["y_val"]),
        },
        "train": {
            "rows": int(len(data["X_train"])),
            "attacks": int(data["y_train"].sum()),
            "sha256": array_fingerprint(data["X_train"], data["y_train"]),
        },
        "model_dir": MODEL_DIR,
    }

    raw = {method: {} for method in args.methods}
    raw_path = os.path.join(args.out_dir, f"{args.tag}_metrics_raw.json")
    started = time.time()
    for method in args.methods:
        for seed in args.seeds:
            print(f"\n[{method}] seed={seed}")
            result = run_seed(method, seed, data, args)
            raw[method][seed] = result
            write_partial(raw_path, config, raw)
            for op in OPERATING_POINTS:
                block = result["global_test"][op]
                attack = block["per_class"]["Attack"]
                print(
                    f"  {op:<13} T={result['threshold_mean']:.6f} | "
                    f"Attack P/R/F1={attack['precision']:.4f}/"
                    f"{attack['recall']:.4f}/{attack['f1']:.4f} | "
                    f"PR-AUC={block['pr_auc']:.4f}"
                )

    elapsed = time.time() - started
    per_seed, summary, thresholds = build_tables(
        raw, args.seeds, args.methods
    )
    confusion = build_confusion(raw, args.seeds, args.methods)
    config["elapsed_seconds"] = round(elapsed, 3)

    per_seed_path = os.path.join(
        args.out_dir, f"{args.tag}_metrics_per_seed.csv"
    )
    summary_path = os.path.join(
        args.out_dir, f"{args.tag}_summary_mean_std.csv"
    )
    summary_json_path = os.path.join(
        args.out_dir, f"{args.tag}_summary_mean_std.json"
    )
    thresholds_path = os.path.join(
        args.out_dir, f"{args.tag}_thresholds.csv"
    )
    confusion_path = os.path.join(
        args.out_dir, f"{args.tag}_confusion_matrices.json"
    )
    config_path = os.path.join(
        args.out_dir, f"{args.tag}_experiment_config.json"
    )

    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    thresholds.to_csv(thresholds_path, index=False)
    with open(confusion_path, "w") as f:
        json.dump(confusion, f, indent=2)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    with open(summary_json_path, "w") as f:
        json.dump(summary.to_dict(orient="records"), f, indent=2)
    write_partial(raw_path, config, raw)

    print("\n" + "=" * 74)
    print("  SUMMARY")
    print("=" * 74)
    print(summary.to_string(index=False))
    print(f"\n  Summary -> {summary_path}")
    print(f"  Per-seed -> {per_seed_path}")
    print(f"  Thresholds -> {thresholds_path}")
    print(f"  Confusion matrices -> {confusion_path}")
    print(f"  Raw -> {raw_path}")
    print(f"  Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
