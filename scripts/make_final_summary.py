#!/usr/bin/env python3
import json
import os
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import RESULTS_DIR  # noqa: E402

METHODS = [
    "centralized",
    "local_only",
    "fedavg_no_class_weights",
    "fedavg_class_weights",
]
OPERATING_POINTS = ["argmax", "dt_threshold"]


def read_json(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    with open(path) as f:
        return json.load(f)


def read_csv(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path)


def fmt(mean, std, digits=4):
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def table(headers, rows):
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out)


def summary_row(summary, method, op, metric):
    row = summary[
        (summary["method"] == method)
        & (summary["operating_point"] == op)
    ]
    if row.empty:
        return float("nan"), float("nan")
    return (
        float(row[f"{metric}_mean"].iloc[0]),
        float(row[f"{metric}_std"].iloc[0]),
    )


def main():
    config = read_json("sceecs_experiment_config.json")
    summary = read_csv("sceecs_summary_mean_std.csv")
    thresholds = read_csv("sceecs_thresholds.csv")
    convergence = read_csv("sceecs_convergence_fedavg_cw.csv")
    convergence_summary = read_json(
        "sceecs_convergence_fedavg_cw_summary.json"
    )
    sweep_summary = read_csv("sceecs_class_weight_sweep_summary.csv")
    choice = read_json("sceecs_class_weight_choice.json")
    test_summary = read_csv("sceecs_class_weight_test_summary.csv")
    ara = read_json("ara_summary.json")

    meta = config["split_metadata"]
    split_rows = []
    episode_total = 0
    for split in ("train", "val", "test"):
        rows = 0
        attacks = 0
        episodes = 0
        for client in meta["clients"]:
            block = meta["clients"][client]["splits"][split]
            rows += block["rows"]
            attacks += block["attacks"]
            episodes += len(block["episodes"])
        episode_total += episodes
        split_rows.append([
            split,
            f"{rows:,}",
            f"{attacks:,}",
            f"{attacks / rows * 100:.2f}%",
            episodes,
        ])

    lines = []
    lines.append("# SmartGrid Sentinel revision summary")
    lines.append("")
    lines.append("## Data protocol")
    lines.append("")
    lines.append(
        "All numbers below are generated from files in `results/` by "
        "`scripts/make_final_summary.py`."
    )
    lines.append("")
    lines.append(
        f"- Dataset: {meta['description']}"
    )
    lines.append(
        f"- Scaler: {meta['scaler']['type']}, fit on "
        f"{meta['scaler']['fit_rows']:,} training rows only; validation and "
        "test are transformed with the training scaler."
    )
    lines.append(
        f"- Threshold calibration: {config['threshold_calibration']}."
    )
    lines.append(
        f"- A/B seeds: {', '.join(str(s) for s in config['seeds'])}; "
        "convergence and sweep seeds: 42, 1, 2."
    )
    lines.append(
        f"- Shared test set: {config['shared_test']['rows']:,} rows, "
        f"{config['shared_test']['attacks']:,} Attack; used for every method."
    )
    lines.append("")
    lines.append(table(
        ["Split", "Rows", "Attack rows", "Attack %", "Whole attack episodes"],
        split_rows,
    ))
    lines.append("")
    lines.append(
        f"Whole attack episodes across all splits: {episode_total}."
    )
    lines.append("")

    lines.append("## A/B. Four methods and two operating points")
    lines.append("")
    rows = []
    for method in METHODS:
        for op in OPERATING_POINTS:
            threshold = ""
            if op == "dt_threshold":
                t_mean, t_std = summary_row(summary, method, op, "threshold")
                threshold = fmt(t_mean, t_std, 6)
            rows.append([
                method,
                op,
                threshold,
                fmt(*summary_row(summary, method, op, "attack_precision")),
                fmt(*summary_row(summary, method, op, "attack_recall")),
                fmt(*summary_row(summary, method, op, "attack_f1")),
                fmt(*summary_row(summary, method, op, "pr_auc")),
                fmt(*summary_row(summary, method, op, "accuracy")),
                fmt(*summary_row(summary, method, op, "macro_f1")),
                fmt(*summary_row(summary, method, op, "cm_tn"), 1),
                fmt(*summary_row(summary, method, op, "cm_fp"), 1),
                fmt(*summary_row(summary, method, op, "cm_fn"), 1),
                fmt(*summary_row(summary, method, op, "cm_tp"), 1),
            ])
    lines.append(table(
        [
            "Method", "Operating point", "Threshold T",
            "Attack precision", "Attack recall", "Attack F1", "PR-AUC",
            "Accuracy", "Macro F1", "TN", "FP", "FN", "TP",
        ],
        rows,
    ))
    lines.append("")
    lines.append(
        "For `local_only`, each client model predicts on its own test "
        "partition; pooling those predictions covers the shared test set "
        "exactly once."
    )
    lines.append("")
    lines.append("Per-seed and per-client threshold values:")
    lines.append("")
    lines.append(
        table(
            ["Method", "Seed", "Client", "Threshold", "Validation Normal rows"],
            [
                [
                    row["method"], row["seed"], row["client"],
                    f"{row['threshold']:.6f}", f"{row['n_val_normal']:,}",
                ]
                for _, row in thresholds.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## C. FedAvg convergence")
    lines.append("")
    final_round = int(convergence_summary["rounds"])
    final = convergence[convergence["round"] == final_round]
    c_rows = []
    for seed in convergence_summary["seeds"]:
        sub = final[final["seed"] == seed]
        if sub.empty:
            continue
        row = sub.iloc[0]
        c_rows.append([
            seed,
            f"{row['attack_precision']:.6f}",
            f"{row['attack_recall']:.6f}",
            f"{row['attack_f1']:.6f}",
        ])
    lines.append(
        f"FedAvg with class weights, {convergence_summary['rounds']} rounds, "
        f"{len(convergence_summary['seeds'])} seeds, evaluated on validation."
    )
    lines.append("")
    lines.append(table(
        ["Seed", "Attack precision", "Attack recall", "Attack F1"],
        c_rows,
    ))
    lines.append("")
    lines.append(
        f"Final-round mean ± std: precision "
        f"{fmt(final['attack_precision'].mean(), final['attack_precision'].std(ddof=1), 6)}, "
        f"recall {fmt(final['attack_recall'].mean(), final['attack_recall'].std(ddof=1), 6)}, "
        f"F1 {fmt(final['attack_f1'].mean(), final['attack_f1'].std(ddof=1), 6)}."
    )
    lines.append("")
    lines.append(
        "Plot: `results/sceecs_convergence_fedavg_cw.png` (300 dpi)."
    )
    lines.append("")

    lines.append("## D. Class-weight exponent sweep")
    lines.append("")
    lines.append(
        f"Selection split: {choice['selection_split']}; rule: "
        f"{choice['selection_rule']}."
    )
    lines.append("")
    lines.append(table(
        [
            "Exponent", "Validation Attack precision",
            "Validation Attack recall", "Validation Attack F1",
        ],
        [
            [
                f"{row['exponent']:.2f}",
                fmt(row["attack_precision_mean"], row["attack_precision_std"], 6),
                fmt(row["attack_recall_mean"], row["attack_recall_std"], 6),
                fmt(row["attack_f1_mean"], row["attack_f1_std"], 6),
            ]
            for _, row in sweep_summary.iterrows()
        ],
    ))
    lines.append("")
    lines.append(
        f"Chosen exponent: **{choice['chosen_exponent']:.2f}**. "
        "Test was evaluated once for this setting."
    )
    lines.append(
        "Exponent 1.0 test performance is reported in the A/B table and was "
        "not used for selection."
    )
    lines.append("")
    d_rows = []
    for _, row in test_summary.iterrows():
        d_rows.append([
            row["operating_point"],
            fmt(row["attack_precision_mean"], row["attack_precision_std"], 6),
            fmt(row["attack_recall_mean"], row["attack_recall_std"], 6),
            fmt(row["attack_f1_mean"], row["attack_f1_std"], 6),
            fmt(row["pr_auc_mean"], row["pr_auc_std"], 6),
            fmt(row["accuracy_mean"], row["accuracy_std"], 6),
            fmt(row["threshold_mean"], row["threshold_std"], 6),
        ])
    lines.append(table(
        [
            "Operating point", "Attack precision", "Attack recall",
            "Attack F1", "PR-AUC", "Accuracy", "Threshold T",
        ],
        d_rows,
    ))
    lines.append("")

    lines.append("## E. Digital Twin and ARA rerun")
    lines.append("")
    lines.append(
        f"- Model: `{ara['model']['checkpoint']}` "
        f"(chosen exponent {ara['model']['chosen_exponent']:.2f})."
    )
    lines.append(
        f"- Twin event pool: `{ara['data']['twin_event_pool']}`; "
        f"calibration: {ara['data']['calibration_normal_flows']:,} validation "
        "Normal flows."
    )
    lines.append(f"- Threshold T: {ara['threshold']:.6f}.")
    lines.append(f"- Total actions: {ara['total_actions']}.")
    lines.append(f"- Isolations: {ara['isolations']}.")
    lines.append(f"- Restorations: {ara['restorations']}.")
    lines.append(
        f"- Isolations at true attack ticks {ara['true_attack_ticks']}: "
        f"{ara['isolations_at_true_attack_ticks']}."
    )
    lines.append(
        f"- Isolations elsewhere: {ara['isolations_elsewhere']}."
    )
    lines.append(
        "- Isolations matching both true tick and substation: "
        f"{ara['isolations_matching_true_tick_and_substation']}."
    )
    lines.append(
        "- At tick 10, SUB-A was already isolated after the tick-8 alert, so "
        "no new tick-10 isolation event was counted."
    )
    lines.append("")

    lines.append("## Traceability")
    lines.append("")
    for name in (
        "sceecs_summary_mean_std.csv",
        "sceecs_metrics_per_seed.csv",
        "sceecs_thresholds.csv",
        "sceecs_confusion_matrices.json",
        "sceecs_convergence_fedavg_cw.csv",
        "sceecs_convergence_fedavg_cw.png",
        "sceecs_class_weight_sweep.csv",
        "sceecs_class_weight_sweep_summary.csv",
        "sceecs_class_weight_choice.json",
        "sceecs_class_weight_test.csv",
        "sceecs_class_weight_test_summary.csv",
        "ara_actions.json",
        "ara_summary.json",
    ):
        lines.append(f"- `results/{name}`")
    lines.append("")

    markdown = "\n".join(lines)
    path = os.path.join(RESULTS_DIR, "final_summary.md")
    with open(path, "w") as f:
        f.write(markdown)
    print(markdown)
    print(f"\n[summary] written -> {path}")


if __name__ == "__main__":
    main()
