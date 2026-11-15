#!/usr/bin/env python3
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import RESULTS_DIR  # noqa: E402

PAPER_DIR = os.path.join(RESULTS_DIR, "paper")
METHODS = [
    "centralized",
    "local_only",
    "fedavg_no_class_weights",
    "fedavg_class_weights",
]
OPS = ["argmax", "dt_threshold"]
SEEDS = [42, 1, 2, 3, 4]

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
GREY = "#555555"
SUB_COLORS = {
    "SUB-A": BLUE,
    "SUB-B": VERMILLION,
    "SUB-C": GREEN,
}


def load_json(name):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{value:.{digits}f}"


def pm(mean, std, digits=4):
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def md_pm(mean, std, digits=4):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def esc(text):
    return str(text).replace("_", "\\_")


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def get_summary_row(summary, method, op):
    row = summary[(summary["method"] == method)
                  & (summary["operating_point"] == op)]
    if len(row) != 1:
        raise ValueError(f"Expected one summary row for {method}/{op}")
    return row.iloc[0]


def make_table1(summary):
    csv_rows = []
    tex_rows = []
    for method in METHODS:
        for op in OPS:
            r = get_summary_row(summary, method, op)
            if op == "argmax":
                t_csv = ""
                t_tex = "0.5"
            else:
                t_csv = (
                    f"{r['threshold_mean']:.6f} $\\pm$ "
                    f"{r['threshold_std']:.6f}"
                )
                t_tex = pm(r["threshold_mean"], r["threshold_std"], 4)
            csv_rows.append({
                "method": method,
                "operating_point": op,
                "threshold_mean": (
                    "" if op == "argmax" else r["threshold_mean"]
                ),
                "threshold_std": (
                    "" if op == "argmax" else r["threshold_std"]
                ),
                "attack_precision_mean": r["attack_precision_mean"],
                "attack_precision_std": r["attack_precision_std"],
                "attack_recall_mean": r["attack_recall_mean"],
                "attack_recall_std": r["attack_recall_std"],
                "attack_f1_mean": r["attack_f1_mean"],
                "attack_f1_std": r["attack_f1_std"],
                "pr_auc_mean": r["pr_auc_mean"],
                "pr_auc_std": r["pr_auc_std"],
            })
            tex_rows.append(
                f"{esc(method)} & {esc(op)} & {t_tex} & "
                f"{pm(r['attack_precision_mean'], r['attack_precision_std'])} & "
                f"{pm(r['attack_recall_mean'], r['attack_recall_std'])} & "
                f"{pm(r['attack_f1_mean'], r['attack_f1_std'])} & "
                f"{pm(r['pr_auc_mean'], r['pr_auc_std'])} \\\\"
            )

    csv_path = os.path.join(PAPER_DIR, "table1_main_results.csv")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Attack-class performance on the shared held-out test set. "
        "Values are mean $\\pm$ standard deviation over five seeds. "
        "$T$ is the calibrated twin threshold; argmax uses the 0.5 decision "
        "boundary. For \\texttt{local\\_only}, $T$ is the mean of the three "
        "client-specific thresholds.}",
        "\\label{tab:main-results}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{@{}llccccc@{}}",
        "\\toprule",
        "Method & Operating point & $T$ & Precision & Recall & F1 & PR-AUC \\\\",
        "\\midrule",
        *tex_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    tex_path = os.path.join(PAPER_DIR, "table1_main_results.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    return csv_path, tex_path


def make_table2_missing():
    path = os.path.join(PAPER_DIR, "table2_per_client_metrics.tex")
    text = (
        "% NOT GENERATED.\n"
        "% The current saved results do not contain per-client metrics for\n"
        "% fedavg_class_weights. results/sceecs_metrics_raw.json has only global\n"
        "% test metrics for that method, and results/sceecs_confusion_matrices.json\n"
        "% has per-client matrices only for local_only. The file\n"
        "% results/sceecs_per_client_metrics.csv is from the old random split and\n"
        "% must not be used for the revision.\n"
    )
    with open(path, "w") as f:
        f.write(text)
    return path


def make_convergence_figure(conv):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
    })
    grouped = conv.groupby("round")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    for metric, color, label in (
        ("attack_recall", BLUE, "Attack recall"),
        ("attack_f1", VERMILLION, "Attack F1"),
    ):
        for seed in sorted(conv["seed"].unique()):
            sub = conv[conv["seed"] == seed]
            ax.plot(
                sub["round"], sub[metric], color=color, alpha=0.18,
                linewidth=0.7, zorder=1,
            )
        mean = grouped[metric].mean()
        std = grouped[metric].std().fillna(0.0)
        ax.plot(
            mean.index, mean.values, color=color, linewidth=1.6,
            label=label, zorder=2,
        )
        ax.fill_between(
            mean.index, mean.values - std.values, mean.values + std.values,
            color=color, alpha=0.16, linewidth=0, zorder=1,
        )
    ax.set_xlabel("FedAvg round")
    ax.set_ylabel("Validation score")
    ax.set_xlim(1, int(conv["round"].max()))
    ax.set_ylim(0.0, 0.65)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3)
    path = os.path.join(PAPER_DIR, "fig_convergence_fedavg_cw.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def make_confusion_figure(conf):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
    })
    panels = [
        ("fedavg_class_weights", "argmax", "(a)"),
        ("fedavg_class_weights", "dt_threshold", "(b)"),
        ("centralized", "argmax", "(c)"),
        ("centralized", "dt_threshold", "(d)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 5.0))
    for ax, (method, op, label) in zip(axes.ravel(), panels):
        matrix = np.asarray(
            conf[method]["seed_42"][op]["matrix"], dtype=float
        )
        im = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
        vmax = matrix.max() if matrix.max() > 0 else 1.0
        for i in range(2):
            for j in range(2):
                value = int(matrix[i, j])
                color = "white" if matrix[i, j] > 0.55 * vmax else "black"
                ax.text(
                    j, i, f"{value:d}", ha="center", va="center",
                    color=color, fontsize=6.5,
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Attack"])
        ax.set_yticklabels(["Normal", "Attack"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.text(
            -0.18, 1.04, label, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8,
        )
        ax.tick_params(length=2, pad=1)
    fig.subplots_adjust(
        left=0.18, right=0.90, bottom=0.09, top=0.97,
        wspace=0.42, hspace=0.38,
    )
    cbar = fig.colorbar(
        im, ax=axes.ravel().tolist(), fraction=0.046, pad=0.03
    )
    cbar.ax.tick_params(labelsize=6)
    path = os.path.join(PAPER_DIR, "fig_confusion_matrices.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def make_twin_figure(events, actions, ara):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
    })
    df = pd.DataFrame(events)
    risk = (
        df.groupby(["tick", "substation"])["risk"]
        .max()
        .unstack("substation")
        .sort_index()
    )
    ticks = risk.index.to_numpy()
    threshold = float(ara["threshold"])
    attack_ticks = [int(t) for t in ara["true_attack_ticks"]]
    attack_pairs = {
        (int(p["tick"]), str(p["substation"]))
        for p in ara["true_attack_pairs"]
    }

    substations = ["SUB-A", "SUB-B", "SUB-C"]
    max_tick = int(max(df["tick"].max(), max(attack_ticks)))
    state = pd.DataFrame(
        0, index=np.arange(0, max_tick + 1), columns=substations
    )
    for action in sorted(actions, key=lambda a: (a["tick"], a["substation"])):
        tick = int(action["tick"])
        sub = str(action["substation"])
        state.loc[tick:, sub] = 1 if action["to_state"] == "isolated" else 0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.5, 4.2), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    for sub in substations:
        ax1.plot(
            ticks, risk[sub].to_numpy(), color=SUB_COLORS[sub],
            linewidth=1.2, label=sub,
        )
    for tick in attack_ticks:
        for ax in (ax1, ax2):
            ax.axvline(
                tick, color=GREY, linestyle=(0, (2, 2)),
                linewidth=0.7, alpha=0.75, zorder=0,
            )
    ax1.axhline(
        threshold, color="black", linestyle="--", linewidth=0.9,
        label=f"$T={threshold:.4f}$",
    )
    for tick, sub in sorted(attack_pairs):
        if tick in risk.index and sub in risk.columns:
            ax1.scatter(
                [tick], [risk.loc[tick, sub]], marker="*", s=28,
                color="black", zorder=4,
            )
    ax1.set_ylabel("Max risk score")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.22, linewidth=0.4)
    ax1.legend(
        loc="upper left", ncol=2, frameon=False,
        handlelength=1.2, columnspacing=0.8,
    )
    ax1.text(
        -0.18, 1.02, "(a)", transform=ax1.transAxes,
        ha="left", va="bottom", fontsize=8,
    )

    for sub in substations:
        ax2.step(
            state.index.to_numpy(), state[sub].to_numpy(),
            where="post", color=SUB_COLORS[sub], linewidth=1.2,
        )
    for action in actions:
        tick = int(action["tick"])
        sub = str(action["substation"])
        isolated = action["to_state"] == "isolated"
        ax2.scatter(
            [tick], [1 if isolated else 0],
            marker="v" if isolated else "^", s=18,
            color=SUB_COLORS[sub], zorder=4,
            edgecolor="black", linewidth=0.25,
        )
    ax2.set_xlabel("Digital-twin tick")
    ax2.set_ylabel("ARA state")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["normal", "isolated"])
    ax2.set_ylim(-0.25, 1.25)
    ax2.set_xlim(0, max_tick)
    ax2.grid(True, alpha=0.22, linewidth=0.4)
    ax2.text(
        -0.18, 1.02, "(b)", transform=ax2.transAxes,
        ha="left", va="bottom", fontsize=8,
    )

    fig.tight_layout(pad=0.35, h_pad=0.6)
    path = os.path.join(PAPER_DIR, "fig_twin_risk_timeline.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    data = risk.reset_index().melt(
        id_vars="tick", var_name="substation", value_name="max_risk"
    )
    state_long = state.reset_index().melt(
        id_vars="index", var_name="substation", value_name="ara_state"
    ).rename(columns={"index": "tick"})
    merged = data.merge(state_long, on=["tick", "substation"], how="left")
    merged.to_csv(
        os.path.join(PAPER_DIR, "fig_twin_risk_data.csv"), index=False
    )
    return path


def write_facts(
    summary, config, sweep, choice, test_summary, thresholds, ara
):
    meta = config["split_metadata"]
    clients = meta["clients"]
    lines = []
    lines.append("# Paper facts")
    lines.append("")
    lines.append(
        "All values are copied or arithmetically derived from saved files; "
        "nothing is estimated. Source files are named in each section."
    )
    lines.append("")

    lines.append("## a. Main test metrics and thresholds")
    lines.append("")
    lines.append(
        "Calibration: for the twin threshold, $T$ is the 99th percentile of "
        "the risk score $1-P(\\mathrm{Normal})$ on validation Normal rows "
        "only. Argmax uses the 0.5 decision boundary for the binary softmax. "
        "For `local_only`, each client has its own validation-calibrated $T$; "
        "the reported $T$ is the mean of the three client thresholds."
    )
    lines.append("")
    rows = []
    for method in METHODS:
        for op in OPS:
            r = get_summary_row(summary, method, op)
            if op == "argmax":
                t = "0.5 (argmax)"
            elif method == "local_only":
                t = (
                    f"{md_pm(r['threshold_mean'], r['threshold_std'], 6)} "
                    "(mean of client thresholds)"
                )
            else:
                t = md_pm(r["threshold_mean"], r["threshold_std"], 6)
            rows.append([
                f"`{method}`",
                f"`{op}`",
                t,
                md_pm(r["attack_precision_mean"], r["attack_precision_std"]),
                md_pm(r["attack_recall_mean"], r["attack_recall_std"]),
                md_pm(r["attack_f1_mean"], r["attack_f1_std"]),
                md_pm(r["pr_auc_mean"], r["pr_auc_std"]),
            ])
    lines.append(md_table(
        ["Method", "Operating point", "Threshold T", "Attack precision",
         "Attack recall", "Attack F1", "PR-AUC"],
        rows,
    ))
    lines.append("")
    lines.append(
        "Source: `results/sceecs_summary_mean_std.csv`, "
        "`results/sceecs_thresholds.csv`."
    )
    lines.append("")

    lines.append("## b. Attack episodes, attack rows and Normal rows by client")
    lines.append("")
    lines.append(
        "The split is fixed, so these counts are identical for every seed "
        "(42, 1, 2, 3, 4)."
    )
    lines.append("")
    rows = []
    for client in ["client_A", "client_B", "client_C"]:
        for split in ["train", "val", "test"]:
            d = clients[client]["splits"][split]
            rows.append([
                "42, 1, 2, 3, 4",
                client,
                split,
                len(d["episodes"]),
                f"{d['attacks']:,}",
                f"{d['rows'] - d['attacks']:,}",
            ])
    lines.append(md_table(
        ["Seeds", "Client", "Split", "Attack episodes", "Attack rows",
         "Normal rows"],
        rows,
    ))
    lines.append("")
    lines.append(
        "Source: `results/sceecs_experiment_config.json` -> "
        "`split_metadata`."
    )
    lines.append("")

    lines.append("## c. `local_only` evaluation and aggregation")
    lines.append("")
    lines.append(
        "`local_only` trains one model per client on that client's own "
        "training partition. Each model is evaluated on its own client test "
        "partition. The per-client predictions and risks are concatenated "
        "once, so the pooled evaluation covers the shared test set exactly "
        "once. Global metrics are computed from the concatenated arrays, not "
        "by averaging client metrics. Each client threshold is calibrated on "
        "that client's validation Normal rows."
    )
    lines.append("")
    rows = []
    for _, r in thresholds[thresholds["method"] == "local_only"].iterrows():
        rows.append([
            int(r["seed"]),
            r["client"],
            f"{r['threshold']:.6f}",
            f"{int(r['n_val_normal']):,}",
        ])
    lines.append(md_table(
        ["Seed", "Client", "Threshold T", "Validation Normal rows"], rows
    ))
    lines.append("")
    lines.append(
        "Source: `scripts/run_sceecs_revision.py` (evaluation code), "
        "`results/sceecs_thresholds.csv`."
    )
    lines.append("")

    lines.append("## d. Class-weight exponent sweep")
    lines.append("")
    lines.append(
        f"Selection split: `{choice['selection_split']}`; seeds 42, 1, 2. "
        f"Rule: {choice['selection_rule']}."
    )
    lines.append("")
    rows = []
    for _, r in sweep.iterrows():
        rows.append([
            f"{r['exponent']:.2f}",
            md_pm(r["attack_precision_mean"], r["attack_precision_std"], 6),
            md_pm(r["attack_recall_mean"], r["attack_recall_std"], 6),
            md_pm(r["attack_f1_mean"], r["attack_f1_std"], 6),
            md_pm(r["pr_auc_mean"], r["pr_auc_std"], 6),
        ])
    lines.append(md_table(
        ["Exponent", "Validation Attack precision",
         "Validation Attack recall", "Validation Attack F1",
         "Validation PR-AUC"],
        rows,
    ))
    lines.append("")
    lines.append(
        f"Chosen exponent: **{choice['chosen_exponent']:.2f}**."
    )
    lines.append("")
    rows = []
    for _, r in test_summary.iterrows():
        if r["operating_point"] == "argmax":
            t = "0.5 (argmax)"
        else:
            t = md_pm(r["threshold_mean"], r["threshold_std"], 6)
        rows.append([
            f"`{r['operating_point']}`",
            md_pm(r["attack_precision_mean"], r["attack_precision_std"], 6),
            md_pm(r["attack_recall_mean"], r["attack_recall_std"], 6),
            md_pm(r["attack_f1_mean"], r["attack_f1_std"], 6),
            md_pm(r["pr_auc_mean"], r["pr_auc_std"], 6),
            t,
        ])
    lines.append(
        "Chosen setting, final test evaluation (mean ± std over seeds 42, 1, 2):"
    )
    lines.append("")
    lines.append(md_table(
        ["Operating point", "Attack precision", "Attack recall",
         "Attack F1", "PR-AUC", "Threshold T"],
        rows,
    ))
    lines.append("")
    lines.append(
        "Source: `results/sceecs_class_weight_sweep_summary.csv`, "
        "`results/sceecs_class_weight_choice.json`, "
        "`results/sceecs_class_weight_test_summary.csv`."
    )
    lines.append("")

    lines.append("## e. Per-client metrics for FedAvg class-weighted")
    lines.append("")
    lines.append(
        "**MISSING.** The current saved results do not contain per-client "
        "metrics for `fedavg_class_weights`. "
        "`results/sceecs_metrics_raw.json` has only global test metrics for "
        "that method. `results/sceecs_confusion_matrices.json` has per-client "
        "matrices only for `local_only`. "
        "`results/sceecs_per_client_metrics.csv` is from the old random split "
        "(timestamp 03:00) and is not valid for the episode-disjoint revision."
    )
    lines.append("")

    lines.append("## f. ARA results")
    lines.append("")
    total_isolations = int(ara["isolations"])
    false_positive_isolations = int(ara["isolations_elsewhere"])
    fpr = (
        false_positive_isolations / total_isolations
        if total_isolations else float("nan")
    )
    lines.append(md_table(
        ["Item", "Value"],
        [
            ["Total actions", ara["total_actions"]],
            ["Isolations", total_isolations],
            ["Restorations", ara["restorations"]],
            ["Isolations at true attack ticks [10, 15, 25]",
             ara["isolations_at_true_attack_ticks"]],
            ["Isolations elsewhere", false_positive_isolations],
            ["Isolations matching true tick and substation",
             ara["isolations_matching_true_tick_and_substation"]],
            ["False-positive isolation rate",
             f"{false_positive_isolations}/{total_isolations} = {fpr:.2%}"],
        ],
    ))
    lines.append("")
    lines.append(
        "False-positive isolation rate is defined here as isolation actions "
        "not at a true attack tick divided by all isolation actions. "
        "Tick 10 SUB-A was already isolated after the tick-8 alert, so no new "
        "tick-10 isolation action was counted; 2 of the 3 true attack pairs "
        "received a new isolation action."
    )
    lines.append("")
    lines.append(
        "Source: `results/ara_summary.json`, `results/ara_actions.json`."
    )
    lines.append("")

    lines.append("## g. Model and training configuration")
    lines.append("")
    lines.append(md_table(
        ["Item", "Value"],
        [
            ["Model", "`SmartGridNN`"],
            ["Input dimension", f"{meta['num_features']} features"],
            ["Hidden layers", "64, 32"],
            ["Layer block",
             "Linear -> BatchNorm1d -> ReLU -> Dropout"],
            ["Dropout", "0.7"],
            ["Output", "2 logits (Normal, Attack)"],
            ["Optimizer", "Adam"],
            ["Learning rate", "5e-3"],
            ["Weight decay", "1e-4"],
            ["Batch size", "512"],
            ["Loss", "CrossEntropyLoss; class weights where applicable"],
            ["A/B centralized epochs", "30"],
            ["A/B local-only epochs", "30 per client"],
            ["A/B FedAvg", "10 rounds x 3 local epochs"],
            ["Convergence run", "30 rounds x 3 local epochs, seeds 42,1,2"],
            ["Sweep", "10 rounds x 3 local epochs, seeds 42,1,2"],
            ["A/B seeds", "42, 1, 2, 3, 4"],
            ["Class-weight exponent", "1.0 in A/B and convergence; swept in D"],
        ],
    ))
    lines.append("")
    lines.append(
        "Source: `config/settings.py`, `models/nn_model.py`, "
        "`scripts/revision_common.py`, "
        "`results/sceecs_experiment_config.json`, "
        "`results/sceecs_convergence_fedavg_cw_summary.json`, "
        "`results/sceecs_class_weight_choice.json`."
    )
    lines.append("")

    lines.append("## h. Dataset facts")
    lines.append("")
    total_rows = sum(c["rows"] for c in clients.values())
    total_attacks = sum(
        c["splits"][s]["attacks"]
        for c in clients.values() for s in ("train", "val", "test")
    )
    total_episodes = sum(
        len(c["splits"][s]["episodes"])
        for c in clients.values() for s in ("train", "val", "test")
    )
    rows = [
        ["Dataset", meta["dataset"]],
        ["Total rows", f"{total_rows:,}"],
        ["Features", meta["num_features"]],
        ["Total Attack rows", f"{total_attacks:,}"],
        ["Overall Attack rate", f"{total_attacks / total_rows:.4%}"],
        ["Total attack episodes", total_episodes],
    ]
    for split in ["train", "val", "test"]:
        split_rows = sum(
            c["splits"][split]["rows"] for c in clients.values()
        )
        split_attacks = sum(
            c["splits"][split]["attacks"] for c in clients.values()
        )
        rows.append([
            f"{split} rows / Attack rows / Attack rate",
            f"{split_rows:,} / {split_attacks:,} / "
            f"{split_attacks / split_rows:.4%}",
        ])
    for client in ["client_A", "client_B", "client_C"]:
        rows.append([
            f"{client} HAI files",
            ", ".join(clients[client]["source_files"]),
        ])
    lines.append(md_table(["Item", "Value"], rows))
    lines.append("")
    lines.append(
        "Source: `results/sceecs_experiment_config.json` -> "
        "`split_metadata`."
    )
    lines.append("")

    path = os.path.join(RESULTS_DIR, "paper_facts.md")
    with open(path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    return path


def main():
    os.makedirs(PAPER_DIR, exist_ok=True)
    summary = pd.read_csv(
        os.path.join(RESULTS_DIR, "sceecs_summary_mean_std.csv")
    )
    config = load_json("sceecs_experiment_config.json")
    sweep = pd.read_csv(
        os.path.join(RESULTS_DIR, "sceecs_class_weight_sweep_summary.csv")
    )
    choice = load_json("sceecs_class_weight_choice.json")
    test_summary = pd.read_csv(
        os.path.join(RESULTS_DIR, "sceecs_class_weight_test_summary.csv")
    )
    thresholds = pd.read_csv(
        os.path.join(RESULTS_DIR, "sceecs_thresholds.csv")
    )
    conv = pd.read_csv(
        os.path.join(RESULTS_DIR, "sceecs_convergence_fedavg_cw.csv")
    )
    conf = load_json("sceecs_confusion_matrices.json")
    ara = load_json("ara_summary.json")
    actions = load_json("ara_actions.json")
    events = load_json("twin_events.json")

    t1_csv, t1_tex = make_table1(summary)
    t2_tex = make_table2_missing()
    fig_conv = make_convergence_figure(conv)
    fig_conf = make_confusion_figure(conf)
    fig_twin = make_twin_figure(events, actions, ara)
    facts = write_facts(
        summary, config, sweep, choice, test_summary, thresholds, ara
    )

    print(f"paper facts -> {facts}")
    print(f"table 1 CSV -> {t1_csv}")
    print(f"table 1 LaTeX -> {t1_tex}")
    print(f"table 2 LaTeX -> {t2_tex} (MISSING data; comment only)")
    print(f"convergence figure -> {fig_conv}")
    print(f"confusion figure -> {fig_conf}")
    print(f"twin figure -> {fig_twin}")


if __name__ == "__main__":
    main()
