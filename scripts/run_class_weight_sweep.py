#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import RESULTS_DIR  # noqa: E402
from models.nn_model import SmartGridModelWrapper  # noqa: E402
from scripts.revision_common import (  # noqa: E402
    MODEL_DIR,
    calibrate_threshold,
    evaluate_operating_points,
    flatten_metric,
    load_data,
    metric_block,
    predict_proba,
    save_checkpoint,
    train_fedavg,
)

DEFAULT_SEEDS = [42, 1, 2]
DEFAULT_EXPONENTS = [0.5, 0.65, 0.8, 1.0]
OPERATING_POINTS = ["argmax", "dt_threshold"]


def validation_metrics(model, X_val, y_val):
    probs = predict_proba(model, X_val)
    risk = 1.0 - probs[:, 0]
    pred = probs.argmax(axis=1).astype(np.int64)
    return metric_block(y_val, pred, risk)


def load_or_train(data, exponent, seed, rounds, local_epochs):
    if abs(exponent - 1.0) < 1e-12:
        main_path = os.path.join(
            MODEL_DIR, f"fedavg_class_weights_seed{seed}.pt"
        )
        if os.path.exists(main_path):
            model = SmartGridModelWrapper(client_id="sweep-reuse")
            model.load(main_path)
            return model, main_path, "reused_main"
    else:
        sweep_path = os.path.join(
            MODEL_DIR, f"sweep_fedavg_cw_exp{exponent:.2f}_seed{seed}.pt"
        )
        if os.path.exists(sweep_path):
            model = SmartGridModelWrapper(client_id="sweep-reuse")
            model.load(sweep_path)
            return model, sweep_path, "reused_sweep"

    model, _, _ = train_fedavg(
        data["splits"], rounds, local_epochs,
        exponent=exponent, seed=seed,
    )
    path = save_checkpoint(
        model, f"sweep_fedavg_cw_exp{exponent:.2f}_seed{seed}.pt"
    )
    return model, path, "trained"


def summarize(df, group_cols):
    numeric = [
        c for c in df.columns
        if c not in group_cols
        and c not in ("seed",)
        and not c.endswith("_support")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    grouped = df.groupby(group_cols)[numeric]
    mean_df = grouped.mean().reset_index()
    std_df = grouped.std(ddof=1).reset_index()
    return mean_df.merge(
        std_df, on=group_cols, suffixes=("_mean", "_std")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--exponents", type=float, nargs="+", default=DEFAULT_EXPONENTS)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--out-dir", default=RESULTS_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    threads = int(os.environ.get(
        "SGS_TORCH_THREADS", min(12, os.cpu_count() or 1)
    ))
    torch.set_num_threads(max(1, threads))
    data = load_data()
    rows = []
    model_paths = []
    sweep_path = os.path.join(
        args.out_dir, "sceecs_class_weight_sweep.csv"
    )

    for exponent in args.exponents:
        for seed in args.seeds:
            print(f"\n[sweep] exponent={exponent} seed={seed}")
            model, path, source = load_or_train(
                data, exponent, seed, args.rounds, args.local_epochs
            )
            block = validation_metrics(model, data["X_val"], data["y_val"])
            attack = block["per_class"]["Attack"]
            rows.append({
                "exponent": exponent,
                "seed": seed,
                "source": source,
                "checkpoint": path,
                "accuracy": block["accuracy"],
                "macro_f1": block["macro_f1"],
                "pr_auc": block["pr_auc"],
                "attack_precision": attack["precision"],
                "attack_recall": attack["recall"],
                "attack_f1": attack["f1"],
                "cm_tn": block["confusion"]["tn"],
                "cm_fp": block["confusion"]["fp"],
                "cm_fn": block["confusion"]["fn"],
                "cm_tp": block["confusion"]["tp"],
            })
            model_paths.append(path)
            print(
                f"  validation Attack P/R/F1="
                f"{attack['precision']:.4f}/{attack['recall']:.4f}/"
                f"{attack['f1']:.4f}"
            )
            pd.DataFrame(rows).to_csv(sweep_path, index=False)

    sweep = pd.DataFrame(rows)
    sweep.to_csv(sweep_path, index=False)

    summary = summarize(sweep, ["exponent"])
    summary_path = os.path.join(
        args.out_dir, "sceecs_class_weight_sweep_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    ranked = summary.sort_values(
        ["attack_f1_mean", "attack_recall_mean"],
        ascending=[False, False],
    ).reset_index(drop=True)
    chosen = float(ranked.loc[0, "exponent"])

    choice = {
        "selection_split": "validation",
        "selection_rule": (
            "highest mean validation Attack F1 across seeds; ties broken by "
            "mean validation Attack recall"
        ),
        "seeds": args.seeds,
        "exponents": args.exponents,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "chosen_exponent": chosen,
        "validation_ranking": ranked.to_dict(orient="records"),
        "test_evaluated_once": True,
    }
    choice_path = os.path.join(
        args.out_dir, "sceecs_class_weight_choice.json"
    )
    with open(choice_path, "w") as f:
        json.dump(choice, f, indent=2)

    test_rows = []
    threshold_rows = []
    for seed in args.seeds:
        path = os.path.join(
            MODEL_DIR, f"sweep_fedavg_cw_exp{chosen:.2f}_seed{seed}.pt"
        )
        if not os.path.exists(path):
            path = os.path.join(
                MODEL_DIR, f"fedavg_class_weights_seed{seed}.pt"
            )
        model = SmartGridModelWrapper(client_id="sweep-test")
        model.load(path)
        threshold, n_normal = calibrate_threshold(
            model, data["X_val"], data["y_val"]
        )
        blocks = evaluate_operating_points(
            model, data["X_test"], data["y_test"], threshold
        )
        for op in OPERATING_POINTS:
            row = flatten_metric(
                f"fedavg_class_weights_exp{chosen}", seed, op, blocks[op]
            )
            row["threshold"] = threshold if op == "dt_threshold" else np.nan
            test_rows.append(row)
        threshold_rows.append({
            "seed": seed,
            "threshold": threshold,
            "n_val_normal": n_normal,
            "checkpoint": path,
        })

    test_df = pd.DataFrame(test_rows)
    test_path = os.path.join(
        args.out_dir, "sceecs_class_weight_test.csv"
    )
    test_df.to_csv(test_path, index=False)
    test_summary = summarize(test_df, ["method", "operating_point"])
    test_summary_path = os.path.join(
        args.out_dir, "sceecs_class_weight_test_summary.csv"
    )
    test_summary.to_csv(test_summary_path, index=False)
    thresholds_df = pd.DataFrame(threshold_rows)
    thresholds_path = os.path.join(
        args.out_dir, "sceecs_class_weight_test_thresholds.csv"
    )
    thresholds_df.to_csv(thresholds_path, index=False)

    print("\n[sweep] validation ranking")
    print(ranked.to_string(index=False))
    print(f"[sweep] chosen exponent: {chosen}")
    print("[sweep] chosen setting on test")
    print(test_summary.to_string(index=False))
    print(f"[sweep] Sweep -> {sweep_path}")
    print(f"[sweep] Choice -> {choice_path}")
    print(f"[sweep] Test -> {test_path}")


if __name__ == "__main__":
    main()
