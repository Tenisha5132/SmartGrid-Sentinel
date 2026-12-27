#!/usr/bin/env python3
# =============================================================================
# scripts/run_journal_experiments.py
# Complete 10-client SmartGrid Sentinel journal evaluation suite:
#   1. Cross-Utility 10-Client FL (4 NYISO + 3 CAISO + 3 PJM = 10 real clients)
#      - Centralized MLP & 1D-CNN vs 10-client FedAvg, FedProx, Median,
#        TrimmedMean, CosineFilter, Multi-Krum, and 10-client FL 1D-CNN
#      - Leave-One-ISO-Out (LOIO) zero-shot generalization (NYISO / CAISO / PJM)
#   2. IEEE 14-Bus Stealthy FDIA vs. Chi-Squared WLS BDD + ML FDIA Detector (34 SCADA)
#   3. HAI 21.03 Baselines & Attack-Wise Evaluation (P1, P2, P3 & Time-to-Detect)
#   4. 10-Client Byzantine Resilience (f=1 and f=2 compromised clients, 5 aggregators)
#   5. 10-Client Differential Privacy (LayerNorm, clip=0.25) & MIA Audit
#   6. ARA Self-DoS Ablation & Latency/Communication Overhead Benchmarks
#
# Run: ./venv/bin/python scripts/run_journal_experiments.py
# =============================================================================

import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from ara.agent import AutonomousResponseAgent
from clients.base_client import apply_dp_noise, compute_dp_epsilon, poison_weights
from config.settings import DT_FLOWS_PER_TICK, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, SUBSTATIONS
from digital_twin.ieee14_physics import IEEE14PhysicsEngine
from models.nn_model import (
    DEVICE,
    SmartGridAutoencoder,
    SmartGridModelWrapper,
    set_global_seed,
)
from server.server import robust_aggregate_weights

OUT_PATH = os.path.join(RESULTS_DIR, "journal_experiments.json")
ISO10_DIR = os.path.join(PROCESSED_DIR, "iso_10")
ISO10_CLIENTS = [f"client_{i}" for i in range(1, 11)]
ISO10_INTERCONNECT = {
    **{f"client_{i}": "nyiso" for i in range(1, 5)},
    **{f"client_{i}": "caiso" for i in range(5, 8)},
    **{f"client_{i}": "pjm" for i in range(8, 11)},
}
ISO_CLASS_NAMES = {0: "Normal", 1: "FDIA", 2: "Scaling", 3: "Replay", 4: "Spike"}


def load_iso10_clients():
    """Load preprocessed 10 regional utility clients from processed_data/iso_10/."""
    datasets = {}
    ignore = {"attack_class", "is_attack", "timestamp"}
    for name in ISO10_CLIENTS:
        cdir = os.path.join(ISO10_DIR, name)
        tr_df = pd.read_csv(os.path.join(cdir, "train.csv"))
        va_df = pd.read_csv(os.path.join(cdir, "val.csv"))
        te_df = pd.read_csv(os.path.join(cdir, "test.csv"))
        feat_cols = [c for c in tr_df.columns if c not in ignore]
        datasets[name] = {
            "X_train": tr_df[feat_cols].values.astype(np.float32),
            "y_train": tr_df["attack_class"].values.astype(np.int64),
            "X_val": va_df[feat_cols].values.astype(np.float32),
            "y_val": va_df["attack_class"].values.astype(np.int64),
            "X_test": te_df[feat_cols].values.astype(np.float32),
            "y_test": te_df["attack_class"].values.astype(np.int64),
        }
    return datasets


def evaluate_global_on_clients(
    global_weights, client_eval_pairs, input_dim, num_classes, arch="mlp", norm="batch"
):
    """Evaluate a global weight vector across client test sets (sample-weighted)."""
    has_nonfinite = any(not np.all(np.isfinite(w)) for w in global_weights)
    if has_nonfinite:
        n_total = sum(len(y_te) for _, _, y_te in client_eval_pairs)
        return {
            "collapsed_nan": True,
            "accuracy": 0.0,
            "f1_weighted": 0.0,
            "precision_weighted": 0.0,
            "attack_recall": 0.0,
            "attack_precision": 0.0,
            "fpr": 0.0,
            "roc_auc": 0.5,
            "pr_auc": 0.0,
            "per_class_recall": {},
            "n_samples": int(n_total),
        }

    m = SmartGridModelWrapper(
        client_id="eval",
        input_dim=input_dim,
        num_classes=num_classes,
        dropout=0.2 if num_classes == 5 else 0.7,
        arch=arch,
        norm=norm,
    )
    m.set_weights(global_weights)
    all_probs, all_y = [], []
    for _, X_te, y_te in client_eval_pairs:
        probs = m.predict_proba(X_te)
        if not np.all(np.isfinite(probs)):
            n_total = sum(len(yt) for _, _, yt in client_eval_pairs)
            return {
                "collapsed_nan": True,
                "accuracy": 0.0,
                "f1_weighted": 0.0,
                "precision_weighted": 0.0,
                "attack_recall": 0.0,
                "attack_precision": 0.0,
                "fpr": 0.0,
                "roc_auc": 0.5,
                "pr_auc": 0.0,
                "per_class_recall": {},
                "n_samples": int(n_total),
            }
        all_probs.append(probs)
        all_y.append(y_te)

    probs_cat = np.vstack(all_probs)
    y_cat = np.concatenate(all_y)
    y_pred = probs_cat.argmax(axis=1)

    y_bin_true = (y_cat != 0).astype(int)
    p_atk = 1.0 - probs_cat[:, 0]
    y_bin_pred = (y_pred != 0).astype(int)
    tp = int(np.sum((y_bin_true == 1) & (y_bin_pred == 1)))
    fp = int(np.sum((y_bin_true == 0) & (y_bin_pred == 1)))
    tn = int(np.sum((y_bin_true == 0) & (y_bin_pred == 0)))
    fn = int(np.sum((y_bin_true == 1) & (y_bin_pred == 0)))

    per_class_recall = {}
    for cid, cname in ISO_CLASS_NAMES.items():
        if cid < num_classes:
            mask = y_cat == cid
            if mask.sum() > 0:
                per_class_recall[cname] = round(float(np.mean(y_pred[mask] == cid)), 4)

    return {
        "accuracy": round(float(accuracy_score(y_cat, y_pred)), 4),
        "f1_weighted": round(float(f1_score(y_cat, y_pred, average="weighted", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_cat, y_pred, average="weighted", zero_division=0)), 4),
        "attack_recall": round(float(tp / max(tp + fn, 1)), 4),
        "attack_precision": round(float(tp / max(tp + fp, 1)), 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "roc_auc": round(float(roc_auc_score(y_bin_true, p_atk)), 4),
        "pr_auc": round(float(average_precision_score(y_bin_true, p_atk)), 4),
        "per_class_recall": per_class_recall,
        "n_samples": int(len(y_cat)),
    }


def run_inprocess_fl(
    client_splits,
    input_dim,
    num_classes,
    rounds=10,
    local_epochs=3,
    batch_size=128,
    lr=3e-3,
    dropout=0.2,
    arch="mlp",
    norm="batch",
    weight_power=0.5,
    strategy="fedavg",
    byzantine_f=1,
    fedprox_mu=0.0,
    attack_map=None,
    dp_clip=0.0,
    dp_sigma=0.0,
    seed=42,
):
    """Run deterministic in-process FL across N clients."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    attack_map = attack_map or {}

    global_model = SmartGridModelWrapper(
        client_id="fl-init",
        lr=lr,
        input_dim=input_dim,
        num_classes=num_classes,
        dropout=dropout,
        arch=arch,
        norm=norm,
    )
    global_weights = global_model.get_weights()
    total_rejected = 0

    for _ in range(rounds):
        client_w_list = []
        client_sizes = []
        for cname, X_tr, y_tr in client_splits:
            atk = attack_map.get(cname, "none")
            y_fit = np.where(y_tr != 0, 0, 1) if atk == "label_flip" else y_tr
            cw = SmartGridModelWrapper.compute_class_weights(
                y_fit, num_classes=num_classes, power=weight_power
            )
            local = SmartGridModelWrapper(
                client_id=cname,
                lr=lr,
                class_weights=cw,
                input_dim=input_dim,
                num_classes=num_classes,
                dropout=dropout,
                arch=arch,
                norm=norm,
            )
            local.set_weights(global_weights)
            local.fit(
                X_tr,
                y_fit,
                epochs=local_epochs,
                batch_size=batch_size,
                verbose=False,
                fedprox_mu=fedprox_mu,
                global_weights=global_weights,
            )
            lw = local.get_weights()
            if atk in ("sign_flip", "scale_poison"):
                lw = poison_weights(lw, global_weights, mode=atk)
            elif dp_clip > 0.0 or dp_sigma > 0.0:
                lw = apply_dp_noise(lw, global_weights, dp_clip, dp_sigma, rng)
            client_w_list.append(lw)
            client_sizes.append(len(X_tr))

        global_weights, rejected = robust_aggregate_weights(
            client_weights=client_w_list,
            client_sizes=client_sizes,
            strategy=strategy,
            prev_weights=global_weights,
            byzantine_f=byzantine_f,
            cosine_threshold=0.0,
        )
        total_rejected += len(rejected)

    return global_weights, total_rejected


# ── Experiment 1: 10-Client Cross-Utility FL + LOIO ───────────────────────────

def exp1_cross_iso_10(iso_data):
    print("\n[EXP 1] 10-Client Cross-Utility FL (4 NYISO + 3 CAISO + 3 PJM, smoothed weights)...")
    input_dim = 14
    num_classes = 5

    X_pool_tr = np.vstack([iso_data[c]["X_train"] for c in ISO10_CLIENTS])
    y_pool_tr = np.concatenate([iso_data[c]["y_train"] for c in ISO10_CLIENTS])
    eval_pairs = [(c, iso_data[c]["X_test"], iso_data[c]["y_test"]) for c in ISO10_CLIENTS]
    train_splits = [(c, iso_data[c]["X_train"], iso_data[c]["y_train"]) for c in ISO10_CLIENTS]

    results = {
        "n_clients": 10,
        "train_samples": int(len(X_pool_tr)),
        "test_samples": int(sum(len(y) for _, _, y in eval_pairs)),
        "centralized": {},
        "federated": {},
        "leave_one_iso_out": {},
    }

    # Centralized MLP & 1D-CNN with equalized 30-epoch budget (= 10 rounds x 3 local epochs)
    for arch in ("mlp", "cnn1d"):
        set_global_seed(42)
        cw = SmartGridModelWrapper.compute_class_weights(y_pool_tr, num_classes=num_classes, power=0.5)
        m = SmartGridModelWrapper(
            client_id=f"iso10-central-{arch}",
            lr=3e-3,
            class_weights=cw,
            input_dim=input_dim,
            num_classes=num_classes,
            dropout=0.2,
            arch=arch,
        )
        m.fit(X_pool_tr, y_pool_tr, epochs=30, batch_size=256, verbose=False)
        res = evaluate_global_on_clients(m.get_weights(), eval_pairs, input_dim, num_classes, arch=arch)
        results["centralized"][arch] = res
        print(
            f"  Centralized {arch:<5} (30 ep) | Acc={res['accuracy']:.4f} | F1={res['f1_weighted']:.4f} | "
            f"AtkRec={res['attack_recall']:.4f} | FPR={res['fpr']:.4f} | PR-AUC={res['pr_auc']:.4f}"
        )

    # 10-client Federated strategies (10 rounds x 3 local epochs = 30 passes)
    fl_configs = [
        ("fedavg_mlp", "mlp", "fedavg", 0.0),
        ("fedprox_mu0.01_mlp", "mlp", "fedavg", 0.01),
        ("median_mlp", "mlp", "median", 0.0),
        ("trimmed_mean_mlp", "mlp", "trimmed_mean", 0.0),
        ("cosine_filter_mlp", "mlp", "cosine_filter", 0.0),
        ("multi_krum_mlp", "mlp", "multi_krum", 0.0),
        ("fedavg_cnn1d", "cnn1d", "fedavg", 0.0),
    ]
    for label, arch, strat, mu in fl_configs:
        gw, _ = run_inprocess_fl(
            train_splits,
            input_dim=input_dim,
            num_classes=num_classes,
            rounds=10,
            local_epochs=3,
            batch_size=128,
            lr=3e-3,
            dropout=0.2,
            arch=arch,
            weight_power=0.5,
            strategy=strat,
            fedprox_mu=mu,
        )
        res = evaluate_global_on_clients(gw, eval_pairs, input_dim, num_classes, arch=arch)
        results["federated"][label] = res
        print(
            f"  10-Client FL {label:<18} | Acc={res['accuracy']:.4f} | F1={res['f1_weighted']:.4f} | "
            f"AtkRec={res['attack_recall']:.4f} | FPR={res['fpr']:.4f} | PR-AUC={res['pr_auc']:.4f}"
        )

    # Leave-One-ISO-Out zero-shot cross-interconnect generalization
    for holdout_iso in ("nyiso", "caiso", "pjm"):
        in_splits = [
            (c, iso_data[c]["X_train"], iso_data[c]["y_train"])
            for c in ISO10_CLIENTS
            if ISO10_INTERCONNECT[c] != holdout_iso
        ]
        out_eval = [
            (c, iso_data[c]["X_test"], iso_data[c]["y_test"])
            for c in ISO10_CLIENTS
            if ISO10_INTERCONNECT[c] == holdout_iso
        ]
        gw, _ = run_inprocess_fl(
            in_splits,
            input_dim=input_dim,
            num_classes=num_classes,
            rounds=10,
            local_epochs=3,
            batch_size=128,
            lr=3e-3,
            dropout=0.2,
            weight_power=0.5,
            strategy="fedavg",
        )
        res = evaluate_global_on_clients(gw, out_eval, input_dim, num_classes)
        results["leave_one_iso_out"][holdout_iso] = res
        print(
            f"  LOIO holdout={holdout_iso:<5} ({len(in_splits)}->{len(out_eval)} clients) | "
            f"Acc={res['accuracy']:.4f} | F1={res['f1_weighted']:.4f} | "
            f"AtkRec={res['attack_recall']:.4f} | PR-AUC={res['pr_auc']:.4f}"
        )

    return results


# ── Experiment 2: IEEE 14-Bus Stealthy FDIA vs Chi-Squared BDD + ML Detector ──

def exp2_ieee14_fdia():
    print("\n[EXP 2] IEEE 14-Bus Stealthy FDIA vs. WLS Chi-Squared BDD + ML Detector...")
    eng = IEEE14PhysicsEngine()
    rng = np.random.default_rng(42)
    n_trials = 500

    norm_res, fdia_res, rand_res = [], [], []
    norm_flags, fdia_flags, rand_flags = 0, 0, 0
    peak_branches = []

    X_scada, y_scada = [], []
    for i in range(n_trials * 2):
        scale = float(rng.uniform(0.85, 1.25))
        jitter = rng.normal(0.0, 0.03, size=eng.n_bus)
        _, z_clean = eng.solve_dc_power_flow(load_scale=scale, bus_load_jitter=jitter)
        z_norm = eng.measure_with_noise(z_clean, rng)
        X_scada.append(z_norm.astype(np.float32))
        y_scada.append(0)

        z_fdia, _, _ = eng.generate_stealth_fdia(z_norm, rng, magnitude=0.08)
        X_scada.append(z_fdia.astype(np.float32))
        y_scada.append(1)

        if i < n_trials:
            _, r_n, f_n = eng.estimate_and_bdd(z_norm)
            norm_res.append(r_n); norm_flags += int(f_n)

            _, r_f, f_f = eng.estimate_and_bdd(z_fdia)
            fdia_res.append(r_f); fdia_flags += int(f_f)

            z_rand = z_norm + rng.normal(0.0, 0.08, size=z_norm.shape)
            _, r_r, f_r = eng.estimate_and_bdd(z_rand)
            rand_res.append(r_r); rand_flags += int(f_r)
            peak_branches.append(eng.check_grid_limits(z_norm)["peak_branch_pu"])

    # Train/test ML detector directly on 34-dim SCADA measurements (chronological 70/30 split)
    X_arr = np.vstack(X_scada)
    y_arr = np.array(y_scada, dtype=np.int64)
    cut = int(len(X_arr) * 0.70)
    X_tr, X_te = X_arr[:cut], X_arr[cut:]
    y_tr, y_te = y_arr[:cut], y_arr[cut:]
    mean_tr = X_tr.mean(axis=0)
    std_tr = np.maximum(X_tr.std(axis=0), 1e-6)
    X_tr_s = ((X_tr - mean_tr) / std_tr).astype(np.float32)
    X_te_s = ((X_te - mean_tr) / std_tr).astype(np.float32)

    set_global_seed(42)
    ml_det = SmartGridModelWrapper(
        client_id="ieee14-ml-fdia", lr=3e-3, input_dim=34, num_classes=2, dropout=0.2
    )
    ml_det.fit(X_tr_s, y_tr, epochs=25, batch_size=64, verbose=False)
    ml_res = ml_det.evaluate(X_te_s, y_te)

    out = {
        "n_trials": n_trials,
        "measurements": eng.m_meas,
        "states": eng.n_state,
        "dof": eng.dof,
        "bdd_threshold_p99": round(eng.bdd_threshold, 6),
        "normal_mean_residual": round(float(np.mean(norm_res)), 6),
        "normal_bdd_fpr": round(norm_flags / n_trials, 4),
        "stealth_fdia_mean_residual": round(float(np.mean(fdia_res)), 6),
        "stealth_fdia_bdd_detection_rate": round(fdia_flags / n_trials, 4),
        "unstructured_noise_mean_residual": round(float(np.mean(rand_res)), 6),
        "unstructured_noise_bdd_detection_rate": round(rand_flags / n_trials, 4),
        "max_peak_branch_pu": round(float(np.max(peak_branches)), 4),
        "ml_34scada_fdia_detector": {
            "accuracy": ml_res["accuracy"],
            "f1_weighted": ml_res["f1_weighted"],
            "attack_recall": ml_res["attack_recall"],
            "attack_precision": ml_res["attack_precision"],
            "fpr": ml_res["fpr"],
            "roc_auc": ml_res["roc_auc"],
            "pr_auc": ml_res["pr_auc"],
            "n_samples": ml_res["n_samples"],
        },
    }
    print(
        f"  WLS BDD | Normal FPR={out['normal_bdd_fpr']:.4f} | Stealth FDIA={out['stealth_fdia_bdd_detection_rate']:.4f} | "
        f"Unstructured={out['unstructured_noise_bdd_detection_rate']:.4f}"
    )
    print(
        f"  ML (34 SCADA) | Acc={ml_res['accuracy']:.4f} | FDIA Recall={ml_res['attack_recall']:.4f} | "
        f"FPR={ml_res['fpr']:.4f} | PR-AUC={ml_res['pr_auc']:.4f}"
    )
    return out


# ── Experiment 3: HAI 21.03 Baselines & Attack-Wise Evaluation ────────────────

def _compute_window_ttd(y_true_bin, y_pred_bin):
    """Compute detection rate across attack windows and mean Time-to-Detect (seconds)."""
    idx = np.where(y_true_bin == 1)[0]
    if len(idx) == 0:
        return {"windows": 0, "windows_detected": 0, "mean_ttd_sec": None}
    breaks = [i for i in range(1, len(idx)) if idx[i] - idx[i - 1] > 10]
    starts = [idx[0]] + [idx[b] for b in breaks]
    ends = [idx[b - 1] for b in breaks] + [idx[-1]]
    ttds = []
    detected = 0
    for s, e in zip(starts, ends):
        hits = np.where(y_pred_bin[s : e + 1] == 1)[0]
        if len(hits) > 0:
            detected += 1
            ttds.append(int(hits[0]))
    return {
        "windows": len(starts),
        "windows_detected": detected,
        "window_detection_rate": round(detected / max(len(starts), 1), 4),
        "mean_ttd_sec": round(float(np.mean(ttds)), 2) if ttds else None,
        "median_ttd_sec": round(float(np.median(ttds)), 2) if ttds else None,
    }


def exp3_hai_baselines():
    print("\n[EXP 3] HAI 21.03 Baselines & Subsystem Attack-Wise Evaluation...")
    split = np.load(os.path.join(PROCESSED_DIR, "centralized_split.npz"))
    X_tr = split["X_train"].astype(np.float32)
    y_tr = split["y_train"].astype(np.int64)
    X_te = split["X_test"].astype(np.float32)
    y_te = split["y_test"].astype(np.int64)

    subs = np.load(os.path.join(PROCESSED_DIR, "heldout_subsystems.npz"))
    p1 = subs["attack_P1"]
    p2 = subs["attack_P2"]
    p3 = subs["attack_P3"]

    out = {}

    # 3a. Uniform-loss MLP
    set_global_seed(42)
    m_unif = SmartGridModelWrapper(client_id="hai-uniform-mlp", class_weights=None, input_dim=79, num_classes=2)
    m_unif.fit(X_tr, y_tr, epochs=2, verbose=False)
    res_unif = m_unif.evaluate(X_te, y_te)
    out["mlp_uniform_loss"] = {k: v for k, v in res_unif.items() if k != "confusion_matrix"}

    # 3b. Saved Class-weighted Centralized MLP (from train_baseline.py)
    cw_model = SmartGridModelWrapper(client_id="hai-cw-eval", input_dim=79, num_classes=2)
    cw_ckpt = os.path.join(MODELS_DIR, "centralized_baseline.pt")
    if os.path.exists(cw_ckpt):
        cw_model.load(cw_ckpt)
        probs_cw = cw_model.predict_proba(X_te)
        pred_cw = probs_cw.argmax(axis=1)
        out["centralized_weighted_attackwise"] = {
            "P1_boiler_recall": round(float(pred_cw[p1 == 1].mean()), 4),
            "P1_samples": int((p1 == 1).sum()),
            "P2_turbine_recall": round(float(pred_cw[p2 == 1].mean()), 4),
            "P2_samples": int((p2 == 1).sum()),
            "P3_water_recall": round(float(pred_cw[p3 == 1].mean()), 4),
            "P3_samples": int((p3 == 1).sum()),
            **_compute_window_ttd(y_te, pred_cw),
        }
        print(
            f"  HAI Attack-Wise (Centralized) | P1={out['centralized_weighted_attackwise']['P1_boiler_recall']:.4f} | "
            f"P2={out['centralized_weighted_attackwise']['P2_turbine_recall']:.4f} | "
            f"P3={out['centralized_weighted_attackwise']['P3_water_recall']:.4f} | "
            f"Windows={out['centralized_weighted_attackwise']['windows_detected']}/{out['centralized_weighted_attackwise']['windows']} | "
            f"TTD={out['centralized_weighted_attackwise']['mean_ttd_sec']}s"
        )

    # 3c. 10-client FL global model attack-wise evaluation on held-out test
    fl_ckpt = os.path.join(MODELS_DIR, "fl_global.pt")
    if os.path.exists(fl_ckpt):
        fl_model = SmartGridModelWrapper(client_id="hai-fl-eval", input_dim=79, num_classes=2)
        fl_model.load(fl_ckpt)
        probs_fl = fl_model.predict_proba(X_te)
        pred_fl = probs_fl.argmax(axis=1)
        res_fl_global = fl_model.evaluate(X_te, y_te)
        out["fl_global_on_centralized_test"] = {
            **{k: v for k, v in res_fl_global.items() if k != "confusion_matrix"},
            "P1_boiler_recall": round(float(pred_fl[p1 == 1].mean()), 4),
            "P2_turbine_recall": round(float(pred_fl[p2 == 1].mean()), 4),
            "P3_water_recall": round(float(pred_fl[p3 == 1].mean()), 4),
            **_compute_window_ttd(y_te, pred_fl),
        }
        print(
            f"  HAI 10-Client FL Global        | Acc={res_fl_global['accuracy']:.4f} | AtkRec={res_fl_global['attack_recall']:.4f} | "
            f"P1={out['fl_global_on_centralized_test']['P1_boiler_recall']:.4f} | "
            f"P2={out['fl_global_on_centralized_test']['P2_turbine_recall']:.4f} | "
            f"P3={out['fl_global_on_centralized_test']['P3_water_recall']:.4f} | "
            f"TTD={out['fl_global_on_centralized_test']['mean_ttd_sec']}s"
        )

    # 3d. Class-weighted 1D-CNN
    set_global_seed(42)
    cw = SmartGridModelWrapper.compute_class_weights(y_tr, num_classes=2)
    m_cnn = SmartGridModelWrapper(client_id="hai-cnn1d", class_weights=cw, input_dim=79, num_classes=2, arch="cnn1d")
    m_cnn.fit(X_tr, y_tr, epochs=2, verbose=False)
    res_cnn = m_cnn.evaluate(X_te, y_te)
    out["cnn1d_weighted"] = {k: v for k, v in res_cnn.items() if k != "confusion_matrix"}

    # 3e. Unsupervised Autoencoder on pure-normal train1..3.csv
    unsup_path = os.path.join(PROCESSED_DIR, "hai_unsupervised_train.npz")
    if os.path.exists(unsup_path):
        set_global_seed(42)
        X_norm = np.load(unsup_path)["X_normal"].astype(np.float32)
        ae = SmartGridAutoencoder(input_dim=79, latent_dim=16).to(DEVICE)
        opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        loader = DataLoader(TensorDataset(torch.tensor(X_norm)), batch_size=512, shuffle=True)
        ae.train()
        for _ in range(5):
            for (xb,) in loader:
                xb = xb.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(ae(xb), xb)
                loss.backward()
                opt.step()

        ae.eval()
        def recon_mse(X_arr):
            errs = []
            with torch.no_grad():
                for i in range(0, len(X_arr), 4096):
                    xb = torch.tensor(X_arr[i:i + 4096]).to(DEVICE)
                    errs.append(((ae(xb) - xb) ** 2).mean(dim=1).cpu().numpy())
            return np.concatenate(errs)

        thr = float(np.percentile(recon_mse(X_norm[:10000]), 99))
        test_errs = recon_mse(X_te)
        y_pred_ae = (test_errs > thr).astype(int)
        tp = int(np.sum((y_te == 1) & (y_pred_ae == 1)))
        fp = int(np.sum((y_te == 0) & (y_pred_ae == 1)))
        tn = int(np.sum((y_te == 0) & (y_pred_ae == 0)))
        fn = int(np.sum((y_te == 1) & (y_pred_ae == 0)))
        out["autoencoder_unsupervised"] = {
            "threshold_p99": round(thr, 6),
            "accuracy": round(float(accuracy_score(y_te, y_pred_ae)), 4),
            "f1_weighted": round(float(f1_score(y_te, y_pred_ae, average="weighted", zero_division=0)), 4),
            "attack_recall": round(float(tp / max(tp + fn, 1)), 4),
            "attack_precision": round(float(tp / max(tp + fp, 1)), 4),
            "fpr": round(float(fp / max(fp + tn, 1)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, test_errs)), 4),
            "pr_auc": round(float(average_precision_score(y_te, test_errs)), 4),
            "P1_boiler_recall": round(float(y_pred_ae[p1 == 1].mean()), 4),
            "P2_turbine_recall": round(float(y_pred_ae[p2 == 1].mean()), 4),
            "P3_water_recall": round(float(y_pred_ae[p3 == 1].mean()), 4),
            **_compute_window_ttd(y_te, y_pred_ae),
            "n_samples": int(len(y_te)),
        }
        print(
            f"  HAI Autoencoder  | Acc={out['autoencoder_unsupervised']['accuracy']:.4f} | "
            f"AtkRec={out['autoencoder_unsupervised']['attack_recall']:.4f} | "
            f"PR-AUC={out['autoencoder_unsupervised']['pr_auc']:.4f}"
        )

    return out


# ── Experiment 4: 10-Client Byzantine Resilience (f=1 and f=2) ────────────────

def exp4_byzantine_resilience(iso_data):
    print("\n[EXP 4] 10-Client Byzantine Resilience (n=10, f=1 and f=2 compromised)...")
    train_splits = [(c, iso_data[c]["X_train"], iso_data[c]["y_train"]) for c in ISO10_CLIENTS]
    eval_pairs = [(c, iso_data[c]["X_test"], iso_data[c]["y_test"]) for c in ISO10_CLIENTS]

    strategies = ["fedavg", "median", "trimmed_mean", "cosine_filter", "multi_krum"]
    attacks = ["none", "label_flip", "sign_flip", "scale_poison"]
    results = {}

    for f_byz in (1, 2):
        key = f"f_{f_byz}"
        results[key] = {}
        bad_clients = ISO10_CLIENTS[:f_byz]
        for atk in attacks:
            if f_byz == 2 and atk == "none":
                continue
            results[key][atk] = {}
            atk_map = {bc: atk for bc in bad_clients} if atk != "none" else {}
            for strat in strategies:
                gw, rej = run_inprocess_fl(
                    train_splits,
                    input_dim=14,
                    num_classes=5,
                    rounds=8,
                    local_epochs=3,
                    batch_size=128,
                    lr=3e-3,
                    dropout=0.2,
                    weight_power=0.5,
                    strategy=strat,
                    byzantine_f=f_byz,
                    attack_map=atk_map,
                )
                res = evaluate_global_on_clients(gw, eval_pairs, input_dim=14, num_classes=5)
                results[key][atk][strat] = {
                    "accuracy": res["accuracy"],
                    "f1_weighted": res["f1_weighted"],
                    "attack_recall": res["attack_recall"],
                    "pr_auc": res["pr_auc"],
                    "fpr": res["fpr"],
                    "total_rejected_updates": rej,
                }
                print(
                    f"  f={f_byz} atk={atk:<12} | {strat:<13} | Acc={res['accuracy']:.4f} | "
                    f"AtkRec={res['attack_recall']:.4f} | PR-AUC={res['pr_auc']:.4f} | rej={rej}"
                )

    return {"n_clients": 10, "scenarios": results}


# ── Experiment 5: 10-Client DP (LayerNorm, Zero Buffer Corruption) & MIA ──────

def exp5_dp_and_mia(iso_data):
    print("\n[EXP 5] 10-Client Differential Privacy (LayerNorm) & MIA Audit...")
    train_splits = [(c, iso_data[c]["X_train"], iso_data[c]["y_train"]) for c in ISO10_CLIENTS]
    eval_pairs = [(c, iso_data[c]["X_test"], iso_data[c]["y_test"]) for c in ISO10_CLIENTS]
    X_mem = np.vstack([iso_data[c]["X_train"][:300] for c in ISO10_CLIENTS])
    y_mem = np.concatenate([iso_data[c]["y_train"][:300] for c in ISO10_CLIENTS])
    X_non = np.vstack([iso_data[c]["X_test"][:300] for c in ISO10_CLIENTS])
    y_non = np.concatenate([iso_data[c]["y_test"][:300] for c in ISO10_CLIENTS])

    sigmas = [0.0, 0.25, 0.5, 1.0, 2.0]
    clip_norm = 0.25
    rounds = 10
    results = []

    for sigma in sigmas:
        gw, _ = run_inprocess_fl(
            train_splits,
            input_dim=14,
            num_classes=5,
            rounds=rounds,
            local_epochs=3,
            batch_size=128,
            lr=3e-3,
            dropout=0.2,
            norm="layer",
            weight_power=0.5,
            strategy="fedavg",
            dp_clip=clip_norm if sigma > 0 else 0.0,
            dp_sigma=sigma,
        )
        res = evaluate_global_on_clients(gw, eval_pairs, input_dim=14, num_classes=5, norm="layer")

        if res.get("collapsed_nan"):
            mia_auc = 0.5
        else:
            m = SmartGridModelWrapper(
                client_id="mia-eval", input_dim=14, num_classes=5, dropout=0.2, norm="layer"
            )
            m.set_weights(gw)
            p_mem = np.clip(m.predict_proba(X_mem), 1e-12, 1.0)
            p_non = np.clip(m.predict_proba(X_non), 1e-12, 1.0)
            loss_mem = -np.log(p_mem[np.arange(len(y_mem)), y_mem])
            loss_non = -np.log(p_non[np.arange(len(y_non)), y_non])
            mia_y = np.concatenate([np.ones(len(loss_mem)), np.zeros(len(loss_non))])
            mia_score = np.concatenate([-loss_mem, -loss_non])
            mia_auc = 0.5 if not np.all(np.isfinite(mia_score)) else round(float(roc_auc_score(mia_y, mia_score)), 4)

        eps = compute_dp_epsilon(sigma=sigma, rounds=rounds, delta=1e-5)
        eps_val = None if np.isinf(eps) else round(eps, 2)
        entry = {
            "dp_sigma": sigma,
            "dp_clip": clip_norm if sigma > 0 else 0.0,
            "epsilon_delta_1e5": eps_val,
            "accuracy": res["accuracy"],
            "f1_weighted": res["f1_weighted"],
            "attack_recall": res["attack_recall"],
            "fpr": res["fpr"],
            "pr_auc": res["pr_auc"],
            "mia_roc_auc": mia_auc,
        }
        results.append(entry)
        print(
            f"  sigma={sigma:<4} | eps={str(eps_val):<6} | Acc={res['accuracy']:.4f} | "
            f"AtkRec={res['attack_recall']:.4f} | PR-AUC={res['pr_auc']:.4f} | MIA-AUC={mia_auc:.4f}"
        )

    return results


# ── Experiment 6: ARA Self-DoS Ablation & Overhead ────────────────────────────

def exp6_ara_and_overhead():
    print("\n[EXP 6] ARA Self-DoS Ablation & System Overhead...")
    with open(os.path.join(RESULTS_DIR, "twin_events.json")) as f:
        twin_events = json.load(f)

    naive = AutonomousResponseAgent(hysteresis=False)
    naive.run(twin_events)
    naive_sum = naive.summary()

    hardened = AutonomousResponseAgent(hysteresis=True)
    hardened.run(twin_events)
    hardened_sum = hardened.summary()

    flows_per_tick = DT_FLOWS_PER_TICK * len(SUBSTATIONS)
    m_hai = SmartGridModelWrapper(client_id="bench-hai", input_dim=79, num_classes=2)
    hai_bytes = sum(w.nbytes for w in m_hai.get_weights())
    X_tick = np.random.default_rng(42).normal(size=(flows_per_tick, 79)).astype(np.float32)
    _ = m_hai.predict_proba(X_tick)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = m_hai.predict_proba(X_tick)
    ms_per_tick = ((time.perf_counter() - t0) / 100.0) * 1000.0

    m_iso = SmartGridModelWrapper(client_id="bench-iso", input_dim=14, num_classes=5)
    iso_bytes = sum(w.nbytes for w in m_iso.get_weights())

    print(
        f"  ARA Naive={naive_sum['isolations']} iso ({naive_sum['false_isolations']} false, Self-DoS={naive_sum['self_dos_rate']:.4f}) | "
        f"Hardened={hardened_sum['isolations']} iso ({hardened_sum['false_isolations']} false, Self-DoS={hardened_sum['self_dos_rate']:.4f})"
    )
    return {
        "ara_ablation": {"naive_single_flow": naive_sum, "hysteresis_hardened": hardened_sum},
        "overhead": {
            "num_substations": len(SUBSTATIONS),
            "flows_per_tick": int(flows_per_tick),
            "hai_mlp_bytes_per_client_round": int(hai_bytes),
            "hai_mlp_kb_per_client_round": round(hai_bytes / 1024.0, 2),
            "iso_mlp_bytes_per_client_round": int(iso_bytes),
            "iso_mlp_kb_per_client_round": round(iso_bytes / 1024.0, 2),
            "dt_tick_latency_ms": round(ms_per_tick, 3),
            "per_flow_latency_ms": round(ms_per_tick / flows_per_tick, 4),
        },
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    iso_data = load_iso10_clients()

    bundle = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "num_clients": 10,
        "exp1_cross_iso": exp1_cross_iso_10(iso_data),
        "exp2_ieee14_fdia": exp2_ieee14_fdia(),
        "exp3_hai_baselines": exp3_hai_baselines(),
        "exp4_byzantine_resilience": exp4_byzantine_resilience(iso_data),
        "exp5_dp_and_mia": exp5_dp_and_mia(iso_data),
        "exp6_ara_and_overhead": exp6_ara_and_overhead(),
    }

    with open(OUT_PATH, "w") as f:
        json.dump(bundle, f, indent=2)
    print(f"\n[DONE] Saved 10-client journal experiment suite -> {OUT_PATH}")


if __name__ == "__main__":
    main()
