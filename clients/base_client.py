# =============================================================================
# clients/base_client.py
# Flower FL client for a smart-grid substation.
#
# Supports:
#   - Local-only data loading & local class-weighted CrossEntropyLoss
#   - FedProx proximal term (`fedprox_mu`)
#   - Client-side Differential Privacy (L2 update clipping + Gaussian noise)
#   - Simulated Byzantine attacks (`label_flip`, `sign_flip`, `scale_poison`)
#     for adversarial resilience evaluation
# =============================================================================

import argparse
import math
import os
import sys
from datetime import datetime, timezone

import flwr as fl
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (
    ACTIVE_DATASET,
    FL_SERVER_ADDRESS,
    LOCAL_EPOCHS,
    LOGS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
)
from models.nn_model import SmartGridModelWrapper, set_global_seed

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

CLIENT_NAME_MAP = {str(i): f"client_{i}" for i in range(1, 11)}


def log_client(client_id: str, msg: str, reset: bool = False):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] [CLIENT-{client_id}] {msg}"
    print(line)
    mode = "w" if reset else "a"
    with open(os.path.join(LOGS_DIR, f"client_{client_id}.log"), mode) as f:
        f.write(line + "\n")


def compute_dp_epsilon(sigma: float, rounds: int, delta: float = 1e-5) -> float:
    """
    Compute formal (epsilon, delta)-DP guarantee via Gaussian mechanism composition
    over T full-participation rounds (exact RDP -> (eps, delta) conversion).
    """
    if sigma <= 0.0:
        return float("inf")
    # Under full client participation, each round adds Gaussian noise with
    # sensitivity/std ratio 1/sigma; T-step Gaussian composition has std sigma/sqrt(T).
    best_eps = float("inf")
    for alpha in range(2, 65):
        rdp = rounds * alpha / (2.0 * (sigma ** 2))
        eps = rdp + math.log(1.0 / delta) / (alpha - 1.0)
        if eps < best_eps:
            best_eps = eps
    return float(best_eps)


def apply_dp_noise(
    local_weights: list,
    global_weights: list,
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> list:
    """Clip weight update delta to L2 norm `clip_norm` and add Gaussian noise."""
    if clip_norm <= 0.0 and noise_multiplier <= 0.0:
        return local_weights

    deltas = [lw.astype(np.float64) - gw.astype(np.float64)
              for lw, gw in zip(local_weights, global_weights)]
    # Only clip/noise floating-point parameter/buffer tensors (skip int64 counters)
    float_indices = [i for i, lw in enumerate(local_weights) if np.issubdtype(lw.dtype, np.floating)]
    total_norm = math.sqrt(sum(float(np.sum(deltas[i] ** 2)) for i in float_indices))
    scale = min(1.0, clip_norm / max(total_norm, 1e-12)) if clip_norm > 0 else 1.0

    noisy_weights = []
    for i, (lw, gw) in enumerate(zip(local_weights, global_weights)):
        if i not in float_indices:
            noisy_weights.append(lw.copy())
            continue
        clipped_delta = deltas[i] * scale
        if noise_multiplier > 0.0:
            std = noise_multiplier * clip_norm
            clipped_delta = clipped_delta + rng.normal(0.0, std, size=clipped_delta.shape)
        noisy_weights.append((gw.astype(np.float64) + clipped_delta).astype(lw.dtype))
    return noisy_weights


def poison_weights(
    local_weights: list,
    global_weights: list,
    mode: str,
    scale_factor: float = 5.0,
) -> list:
    """Apply model poisoning attack to client weights (for Byzantine defense eval)."""
    if mode == "sign_flip":
        return [
            gw - (lw - gw) if np.issubdtype(lw.dtype, np.floating) else lw.copy()
            for lw, gw in zip(local_weights, global_weights)
        ]
    if mode == "scale_poison":
        return [
            gw - scale_factor * (lw - gw) if np.issubdtype(lw.dtype, np.floating) else lw.copy()
            for lw, gw in zip(local_weights, global_weights)
        ]
    return local_weights


def load_client_data(client_id: str, data_root: str = None):
    name = CLIENT_NAME_MAP.get(str(client_id), str(client_id))
    root = data_root or (
        os.path.join(PROCESSED_DIR, "cicids") if ACTIVE_DATASET == "CICIDS" else PROCESSED_DIR
    )
    cdir = os.path.join(root, name)
    train_path = os.path.join(cdir, "train.csv")
    test_path = os.path.join(cdir, "test.csv")
    if not os.path.exists(train_path):
        hint = "preprocessing/preprocess.py" if ACTIVE_DATASET == "CICIDS" else "preprocessing/preprocess_hai.py"
        raise FileNotFoundError(f"Client data not found at {train_path}. Run `python {hint}` first.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    ignore = {"attack_class", "is_attack", "timestamp"}
    feat_cols = [c for c in train_df.columns if c not in ignore]
    X_train = train_df[feat_cols].values.astype(np.float32)
    y_train = train_df["attack_class"].values.astype(np.int64)
    X_test = test_df[feat_cols].values.astype(np.float32)
    y_test = test_df["attack_class"].values.astype(np.int64)
    return X_train, y_train, X_test, y_test


class SmartGridClient(fl.client.NumPyClient):
    """Flower client for one smart-grid substation / ISO."""

    def __init__(
        self,
        client_id: str,
        attack: str = "none",
        dp_clip: float = 0.0,
        dp_sigma: float = 0.0,
        fedprox_mu: float = 0.0,
        data_root: str = None,
    ):
        self.client_id = str(client_id)
        self.attack = attack
        self.dp_clip = dp_clip
        self.dp_sigma = dp_sigma
        self.fedprox_mu = fedprox_mu
        self.rng = np.random.default_rng(42 + int(client_id) if client_id.isdigit() else 42)

        self.X_train, self.y_train, self.X_test, self.y_test = load_client_data(
            client_id, data_root=data_root
        )
        # Optional label-flipping poisoning attack (Attack -> Normal)
        y_fit = self.y_train.copy()
        if self.attack == "label_flip":
            y_fit = np.where(y_fit != 0, 0, 1)

        self.y_fit = y_fit
        class_weights = SmartGridModelWrapper.compute_class_weights(self.y_fit)
        self.model = SmartGridModelWrapper(
            client_id=f"client-{client_id}",
            class_weights=class_weights,
            input_dim=self.X_train.shape[1],
        )
        self.round_num = 0
        log_client(
            self.client_id,
            f"Data loaded | train={len(self.X_train):,} | test={len(self.X_test):,} | "
            f"attack={self.attack} | dp_clip={self.dp_clip} dp_sigma={self.dp_sigma}",
            reset=True,
        )

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.round_num += 1
        self.model.set_weights(parameters)
        global_snapshot = [p.copy() for p in parameters] if parameters else self.model.get_weights()

        self.model.fit(
            self.X_train,
            self.y_fit,
            epochs=LOCAL_EPOCHS,
            verbose=False,
            fedprox_mu=self.fedprox_mu,
            global_weights=global_snapshot,
        )
        local_w = self.model.get_weights()

        if self.attack in ("sign_flip", "scale_poison"):
            local_w = poison_weights(local_w, global_snapshot, mode=self.attack)
        elif self.dp_clip > 0.0 or self.dp_sigma > 0.0:
            local_w = apply_dp_noise(local_w, global_snapshot, self.dp_clip, self.dp_sigma, self.rng)

        metrics = self.model.evaluate(self.X_test, self.y_test)
        log_client(
            self.client_id,
            f"round {self.round_num} | acc={metrics['accuracy']} | f1={metrics['f1_weighted']} | "
            f"atk_rec={metrics['attack_recall']} | pr_auc={metrics['pr_auc']}",
        )

        return (
            local_w,
            len(self.X_train),
            {
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1_weighted"],
                "precision": metrics["precision_weighted"],
                "recall": metrics["recall_weighted"],
                "attack_recall": metrics["attack_recall"],
                "attack_precision": metrics["attack_precision"],
                "fpr": metrics["fpr"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "round": self.round_num,
                "client_id": self.client_id,
            },
        )

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        metrics = self.model.evaluate(self.X_test, self.y_test)
        return (
            float(metrics["loss"]),
            len(self.X_test),
            {
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1_weighted"],
                "precision": metrics["precision_weighted"],
                "recall": metrics["recall_weighted"],
                "attack_recall": metrics["attack_recall"],
                "attack_precision": metrics["attack_precision"],
                "fpr": metrics["fpr"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
            },
        )


def start_client(
    client_id: str,
    attack: str = "none",
    dp_clip: float = 0.0,
    dp_sigma: float = 0.0,
    fedprox_mu: float = 0.0,
    server_address: str = FL_SERVER_ADDRESS,
):
    set_global_seed(42)
    import torch
    torch.set_num_threads(1)
    log_client(client_id, f"Starting FL client {client_id} (attack={attack})")
    client = SmartGridClient(
        client_id=client_id,
        attack=attack,
        dp_clip=dp_clip,
        dp_sigma=dp_sigma,
        fedprox_mu=fedprox_mu,
    )
    fl.client.start_numpy_client(server_address=server_address, client=client)
    log_client(client_id, "FL training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartGrid Sentinel FL Client")
    parser.add_argument("--id", required=True, help="Client ID (1, 2, or 3)")
    parser.add_argument("--attack", default="none", choices=["none", "label_flip", "sign_flip", "scale_poison"])
    parser.add_argument("--dp-clip", type=float, default=0.0)
    parser.add_argument("--dp-sigma", type=float, default=0.0)
    parser.add_argument("--fedprox-mu", type=float, default=0.0)
    parser.add_argument("--server", default=FL_SERVER_ADDRESS)
    args = parser.parse_args()
    start_client(
        client_id=args.id,
        attack=args.attack,
        dp_clip=args.dp_clip,
        dp_sigma=args.dp_sigma,
        fedprox_mu=args.fedprox_mu,
        server_address=args.server,
    )
