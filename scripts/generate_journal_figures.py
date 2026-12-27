#!/usr/bin/env python3
# =============================================================================
# scripts/generate_journal_figures.py
# Generates publication-ready (300 DPI) figures from results/journal_experiments.json
# into results/figures/ for the SmartGrid Sentinel journal manuscript.
# =============================================================================

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from config.settings import RESULTS_DIR

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
JOURNAL_PATH = os.path.join(RESULTS_DIR, "journal_experiments.json")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "font.family": "serif",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

IEEE_COL_W = 3.5
IEEE_FULL_W = 7.1


def fig_byzantine_resilience(data):
    exp4 = data["exp4_byzantine_resilience"]
    matrix = exp4["scenarios"]["f_1"] if "scenarios" in exp4 else exp4["matrix"]
    attacks = ["none", "label_flip", "sign_flip", "scale_poison"]
    atk_labels = ["Clean", "Label Flip", "Sign Flip", "Scale Poison"]
    strats = ["fedavg", "median", "trimmed_mean", "cosine_filter", "multi_krum"]
    strat_labels = ["FedAvg", "Median", "TrimMean", "CosineFilter", "Multi-Krum"]
    colors = ["#94a3b8", "#2563eb", "#0d9488", "#d97706", "#16a34a"]

    x = np.arange(len(attacks))
    w = 0.15
    fig, ax = plt.subplots(figsize=(IEEE_FULL_W, 2.8))
    for idx, (s, sl, col) in enumerate(zip(strats, strat_labels, colors)):
        vals = [matrix[a][s]["pr_auc"] * 100 for a in attacks]
        bars = ax.bar(x + (idx - 2) * w, vals, w, label=sl, color=col)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(atk_labels)
    ax.set_ylabel("PR-AUC (%)")
    ax.set_ylim(0, 82)
    ax.legend(ncol=5, fontsize=7.5, loc="upper right")
    ax.set_title("Byzantine Resilience Across 10 Regional ISO Clients (f=1 Compromised)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_byzantine_resilience.png"), bbox_inches="tight")
    plt.close(fig)
    print("[OK] fig_byzantine_resilience.png")


def fig_dp_mia_tradeoff(data):
    dp = data["exp5_dp_and_mia"]
    labels = ["None\n(inf)" if r["epsilon_delta_1e5"] is None else f"σ={r['dp_sigma']}\n(ε={r['epsilon_delta_1e5']})" for r in dp]
    pr_auc = [r["pr_auc"] * 100 for r in dp]
    atk_rec = [r["attack_recall"] * 100 for r in dp]
    mia_auc = [r["mia_roc_auc"] * 100 for r in dp]

    x = np.arange(len(dp))
    fig, ax1 = plt.subplots(figsize=(IEEE_COL_W * 1.35, 2.7))
    ax1.plot(x, pr_auc, marker="o", color="#2563eb", lw=1.6, label="PR-AUC (%)")
    ax1.plot(x, atk_rec, marker="s", color="#16a34a", lw=1.6, label="Attack Recall (%)")
    ax1.set_ylabel("Utility Metric (%)")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)

    ax2 = ax1.twinx()
    ax2.plot(x, mia_auc, marker="^", ls="--", color="#dc2626", lw=1.5, label="MIA ROC-AUC (%)")
    ax2.axhline(50.0, color="#64748b", ls=":", lw=1.0, label="Random Guess (50%)")
    ax2.set_ylabel("MIA ROC-AUC (%)", color="#dc2626")
    ax2.set_ylim(45, 62)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper right")
    ax1.set_title("Differential Privacy Utility vs. Membership Inference Risk", fontsize=9.5)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_dp_mia_tradeoff.png"), bbox_inches="tight")
    plt.close(fig)
    print("[OK] fig_dp_mia_tradeoff.png")


def fig_ieee14_fdia_vs_bdd(data):
    e2 = data["exp2_ieee14_fdia"]
    cats = ["Clean Telemetry\n(Normal FPR)", "Stealthy FDIA\n(a = Hc)", "Unstructured\nPerturbation"]
    vals = [
        e2["normal_bdd_fpr"] * 100,
        e2["stealth_fdia_bdd_detection_rate"] * 100,
        e2["unstructured_noise_bdd_detection_rate"] * 100,
    ]
    colors = ["#64748b", "#dc2626", "#16a34a"]

    fig, ax = plt.subplots(figsize=(IEEE_COL_W * 1.15, 2.5))
    bars = ax.bar(cats, vals, width=0.5, color=colors)
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("WLS χ² BDD Trigger Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title(f"IEEE 14-Bus χ² BDD Evasion (n={e2['n_trials']} trials)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_ieee14_fdia_bdd.png"), bbox_inches="tight")
    plt.close(fig)
    print("[OK] fig_ieee14_fdia_bdd.png")


def fig_ara_selfdos_ablation(data):
    ab = data["exp6_ara_and_overhead"]["ara_ablation"]
    naive = ab["naive_single_flow"]
    hard = ab["hysteresis_hardened"]

    metrics = ["Total\nIsolations", "False\nIsolations", "Self-DoS\nRate (%)"]
    v_naive = [naive["isolations"], naive["false_isolations"], naive["self_dos_rate"] * 100]
    v_hard = [hard["isolations"], hard["false_isolations"], hard["self_dos_rate"] * 100]

    # Plot counts on left subplot and Self-DoS rate on right or unified clean chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_COL_W * 1.45, 2.45))
    x = np.arange(2)
    w = 0.35
    b1 = ax1.bar(x - w / 2, v_naive[:2], w, label="Naive (≥1 flow)", color="#dc2626")
    b2 = ax1.bar(x + w / 2, v_hard[:2], w, label="Hysteresis-Hardened", color="#16a34a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Total Isolations", "False Isolations"], fontsize=8)
    ax1.set_ylabel("Count")
    ymax = max(v_naive[:2] + v_hard[:2] + [4])
    ax1.set_ylim(0, ymax * 1.35)
    for bars in (b1, b2):
        for b in bars:
            ax1.annotate(f"{int(b.get_height())}", (b.get_x() + b.get_width() / 2, b.get_height()),
                         ha="center", va="bottom", fontsize=8)
    ax1.legend(fontsize=7)
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(["Naive", "Hardened"], [v_naive[2], v_hard[2]], width=0.45, color=["#dc2626", "#16a34a"])
    for b in bars2:
        ax2.annotate(f"{b.get_height():.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("Self-DoS Rate (%)")
    ax2.set_ylim(0, max(v_naive[2], v_hard[2], 10) * 1.18)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("ARA Self-DoS Mitigation Ablation (10-Substation Digital Twin)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_ara_selfdos_ablation.png"), bbox_inches="tight")
    plt.close(fig)
    print("[OK] fig_ara_selfdos_ablation.png")


def main():
    if not os.path.exists(JOURNAL_PATH):
        raise FileNotFoundError(f"{JOURNAL_PATH} not found. Run run_journal_experiments.py first.")
    with open(JOURNAL_PATH) as f:
        data = json.load(f)

    fig_byzantine_resilience(data)
    fig_dp_mia_tradeoff(data)
    fig_ieee14_fdia_vs_bdd(data)
    fig_ara_selfdos_ablation(data)
    print(f"\nSaved journal figures -> {FIG_DIR}/")


if __name__ == "__main__":
    main()
