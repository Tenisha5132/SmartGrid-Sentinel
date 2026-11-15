#!/usr/bin/env python3
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import RESULTS_DIR  # noqa: E402
from scripts.revision_common import (  # noqa: E402
    load_data,
    metric_block,
    predict_proba,
    save_checkpoint,
    train_fedavg,
)

DEFAULT_SEEDS = [42, 1, 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--exponent", type=float, default=1.0)
    parser.add_argument("--out-dir", default=RESULTS_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    threads = int(os.environ.get(
        "SGS_TORCH_THREADS", min(12, os.cpu_count() or 1)
    ))
    torch.set_num_threads(max(1, threads))
    data = load_data()
    rows = []
    checkpoints = {}
    csv_path = os.path.join(
        args.out_dir, "sceecs_convergence_fedavg_cw.csv"
    )

    for seed in args.seeds:
        print(f"\n[convergence] seed={seed}")

        def on_round(server_round, model):
            probs = predict_proba(model, data["X_val"])
            risk = 1.0 - probs[:, 0]
            pred = probs.argmax(axis=1).astype(np.int64)
            block = metric_block(data["y_val"], pred, risk)
            attack = block["per_class"]["Attack"]
            rows.append({
                "seed": seed,
                "round": server_round,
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
            print(
                f"  round {server_round:02d}/{args.rounds} | "
                f"Attack P/R/F1="
                f"{attack['precision']:.4f}/{attack['recall']:.4f}/"
                f"{attack['f1']:.4f} | macroF1={block['macro_f1']:.4f}"
            )

        model, _, _ = train_fedavg(
            data["splits"], args.rounds, args.local_epochs,
            exponent=args.exponent, seed=seed, on_round=on_round,
        )
        checkpoints[seed] = save_checkpoint(
            model, f"convergence_fedavg_cw_seed{seed}.pt"
        )
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    grouped = df.groupby("round")
    summary = grouped[["attack_recall", "attack_f1", "attack_precision"]].agg(
        ["mean", "std"]
    )
    final = df[df["round"] == args.rounds].copy()

    fig, ax = plt.subplots(figsize=(8, 5))
    for metric, color, label in (
        ("attack_recall", "#1f77b4", "Attack recall"),
        ("attack_f1", "#d62728", "Attack F1"),
    ):
        for seed in args.seeds:
            sub = df[df["seed"] == seed]
            ax.plot(
                sub["round"], sub[metric], color=color, alpha=0.18,
                linewidth=1.0,
            )
        mean = grouped[metric].mean()
        std = grouped[metric].std().fillna(0.0)
        ax.plot(mean.index, mean.values, color=color, linewidth=2.2, label=label)
        ax.fill_between(
            mean.index, mean.values - std.values, mean.values + std.values,
            color=color, alpha=0.16,
        )
    ax.set_xlabel("FedAvg round")
    ax.set_ylabel("Score on validation split")
    ax.set_title(
        "FedAvg with class weights: validation Attack recall and F1"
    )
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plot_path = os.path.join(
        args.out_dir, "sceecs_convergence_fedavg_cw.png"
    )
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)

    summary_payload = {
        "seeds": args.seeds,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "exponent": args.exponent,
        "evaluation_split": "validation",
        "checkpoints": {str(k): v for k, v in checkpoints.items()},
        "final_round_mean": {
            metric: float(final[metric].mean())
            for metric in ("attack_precision", "attack_recall", "attack_f1")
        },
        "final_round_std": {
            metric: float(final[metric].std(ddof=1))
            for metric in ("attack_precision", "attack_recall", "attack_f1")
        },
        "per_seed_final": final.to_dict(orient="records"),
    }
    json_path = os.path.join(
        args.out_dir, "sceecs_convergence_fedavg_cw_summary.json"
    )
    with open(json_path, "w") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n[convergence] final round mean ± std")
    for metric in ("attack_precision", "attack_recall", "attack_f1"):
        print(
            f"  {metric}: {final[metric].mean():.6f} ± "
            f"{final[metric].std(ddof=1):.6f}"
        )
    print(f"[convergence] CSV -> {csv_path}")
    print(f"[convergence] Plot -> {plot_path}")
    print(f"[convergence] Summary -> {json_path}")


if __name__ == "__main__":
    main()
