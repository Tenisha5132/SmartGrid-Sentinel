# =============================================================================
# server/server.py
# Byzantine-Resilient Federated Learning server using Flower (flwr).
#
# Supports:
#   - Standard FedAvg (`fedavg`)
#   - Coordinate-wise Median (`median`)
#   - Coordinate-wise Trimmed Mean (`trimmed_mean`)
#   - Cosine-Similarity Anomaly-Filtered FedAvg (`cosine_filter`)
#   - Multi-Krum (`multi_krum`, requires n >= 2f + 3; falls back to median if n < 5)
#
# Persists the final aggregated global model to `models/saved/fl_global.pt`
# and logs cybersecurity metrics per round to `results/fl_metrics.json`.
# =============================================================================

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
import numpy as np
from flwr.common import (
    EvaluateRes,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy import FedAvg

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from config.settings import (
    FL_GLOBAL_PATH,
    FL_MIN_CLIENTS,
    FL_ROUNDS,
    FL_SERVER_ADDRESS,
    LOGS_DIR,
    RESULTS_DIR,
)
from models.nn_model import SmartGridModelWrapper, set_global_seed

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SERVER_LOG = os.path.join(LOGS_DIR, "server.log")
METRICS_LOG = os.path.join(RESULTS_DIR, "fl_metrics.json")


def log_server(msg: str, reset: bool = False):
    """Write timestamped log entry to server log file."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] [SERVER] {msg}"
    print(line)
    mode = "w" if reset else "a"
    with open(SERVER_LOG, mode) as f:
        f.write(line + "\n")


# ── Pure-NumPy Byzantine-Robust Aggregation Primitives ────────────────────────

def _flatten_weights(weights: List[np.ndarray]) -> np.ndarray:
    """Flatten only floating-point tensors (exclude integer BatchNorm counters)."""
    return np.concatenate([
        w.astype(np.float64).ravel()
        for w in weights
        if np.issubdtype(w.dtype, np.floating)
    ])


def robust_aggregate_weights(
    client_weights: List[List[np.ndarray]],
    client_sizes: List[int],
    strategy: str = "fedavg",
    prev_weights: Optional[List[np.ndarray]] = None,
    trim_beta: int = 1,
    cosine_threshold: float = 0.0,
    byzantine_f: int = 1,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Aggregate client weight tensors using the selected strategy.
    Returns (aggregated_weights, rejected_client_indices).
    """
    n_clients = len(client_weights)
    if n_clients == 0:
        raise ValueError("No client weights provided to aggregate.")

    n_layers = len(client_weights[0])
    rejected = []

    if strategy == "fedavg":
        total = float(sum(client_sizes))
        agg = []
        for li in range(n_layers):
            acc = sum(
                (sz / total) * client_weights[ci][li].astype(np.float64)
                for ci, sz in enumerate(client_sizes)
            )
            agg.append(acc.astype(client_weights[0][li].dtype))
        return agg, rejected

    if strategy == "median":
        agg = []
        for li in range(n_layers):
            stacked = np.stack([cw[li].astype(np.float64) for cw in client_weights], axis=0)
            agg.append(np.median(stacked, axis=0).astype(client_weights[0][li].dtype))
        return agg, rejected

    if strategy == "trimmed_mean":
        beta = min(trim_beta, max(0, (n_clients - 1) // 2))
        agg = []
        for li in range(n_layers):
            stacked = np.stack([cw[li].astype(np.float64) for cw in client_weights], axis=0)
            if beta > 0 and n_clients > 2 * beta:
                s = np.sort(stacked, axis=0)
                trimmed = s[beta:n_clients - beta]
                agg.append(np.mean(trimmed, axis=0).astype(client_weights[0][li].dtype))
            else:
                agg.append(np.mean(stacked, axis=0).astype(client_weights[0][li].dtype))
        return agg, rejected

    if strategy == "cosine_filter":
        ref_base = prev_weights if prev_weights is not None else [
            np.median(np.stack([cw[li].astype(np.float64) for cw in client_weights], axis=0), axis=0)
            for li in range(n_layers)
        ]
        deltas = [
            _flatten_weights([
                cw[li] - ref_base[li]
                for li in range(n_layers)
                if np.issubdtype(cw[li].dtype, np.floating)
            ])
            for cw in client_weights
        ]
        med_delta = np.median(np.stack(deltas, axis=0), axis=0)
        med_norm = np.linalg.norm(med_delta) + 1e-12

        accepted = []
        for ci, d in enumerate(deltas):
            d_norm = np.linalg.norm(d) + 1e-12
            cos_sim = float(np.dot(d, med_delta) / (d_norm * med_norm))
            # Reject directional inversions OR extreme magnitude outliers (>3x median norm)
            if cos_sim < cosine_threshold or d_norm > 3.0 * med_norm:
                rejected.append(ci)
            else:
                accepted.append(ci)

        if not accepted:
            # Fallback safely to coordinate median if all updates look anomalous
            return robust_aggregate_weights(client_weights, client_sizes, strategy="median")

        total = float(sum(client_sizes[i] for i in accepted))
        agg = []
        for li in range(n_layers):
            acc = sum(
                (client_sizes[i] / total) * client_weights[i][li].astype(np.float64)
                for i in accepted
            )
            agg.append(acc.astype(client_weights[0][li].dtype))
        return agg, rejected

    if strategy == "multi_krum":
        # Multi-Krum formally requires n >= 2f + 3; fall back cleanly to median if n < 5
        if n_clients < 2 * byzantine_f + 3:
            return robust_aggregate_weights(client_weights, client_sizes, strategy="median")
        vecs = [_flatten_weights(cw) for cw in client_weights]
        k_neighbors = max(1, n_clients - byzantine_f - 2)
        scores = []
        for i in range(n_clients):
            dists = sorted(
                float(np.sum((vecs[i] - vecs[j]) ** 2))
                for j in range(n_clients) if j != i
            )
            scores.append((sum(dists[:k_neighbors]), i))
        scores.sort()
        m_keep = max(1, n_clients - byzantine_f)
        kept = [idx for _, idx in scores[:m_keep]]
        rejected = [i for i in range(n_clients) if i not in kept]
        agg = []
        for li in range(n_layers):
            acc = sum(client_weights[i][li].astype(np.float64) for i in kept) / float(len(kept))
            agg.append(acc.astype(client_weights[0][li].dtype))
        return agg, rejected

    raise ValueError(f"Unknown aggregation strategy: {strategy}")


# ── Custom Flower Strategy ────────────────────────────────────────────────────

class SmartGridFedAvg(FedAvg):
    """Byzantine-resilient FedAvg extension with model checkpointing & metrics."""

    def __init__(
        self,
        agg_strategy: str = "fedavg",
        trim_beta: int = 1,
        cosine_threshold: float = 0.0,
        out_model_path: str = FL_GLOBAL_PATH,
        out_metrics_path: str = METRICS_LOG,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.agg_strategy = agg_strategy
        self.trim_beta = trim_beta
        self.cosine_threshold = cosine_threshold
        self.out_model_path = out_model_path
        self.out_metrics_path = out_metrics_path
        self.round_metrics = []
        self.latest_weights: Optional[List[np.ndarray]] = None
        self.last_rejected: List[int] = []
        log_server(f"SmartGridFedAvg initialized (strategy={agg_strategy})")

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, FitRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:

        log_server(
            f"Round {server_round:02d} | Aggregating {len(results)} clients "
            f"via {self.agg_strategy} ({len(failures)} failures)"
        )
        if not results:
            return None, {}

        client_weights = []
        client_sizes = []
        for i, (_, fit_res) in enumerate(results):
            w = parameters_to_ndarrays(fit_res.parameters)
            client_weights.append(w)
            client_sizes.append(fit_res.num_examples)
            metrics = fit_res.metrics or {}
            acc = metrics.get("accuracy")
            if isinstance(acc, float):
                log_server(
                    f"  Client {i+1} | samples={fit_res.num_examples} | "
                    f"acc={acc:.4f} | f1={metrics.get('f1', 0):.4f} | "
                    f"atk_rec={metrics.get('attack_recall', 0):.4f}"
                )

        agg_ndarrays, rejected = robust_aggregate_weights(
            client_weights=client_weights,
            client_sizes=client_sizes,
            strategy=self.agg_strategy,
            prev_weights=self.latest_weights,
            trim_beta=self.trim_beta,
            cosine_threshold=self.cosine_threshold,
        )
        self.latest_weights = agg_ndarrays
        self.last_rejected = rejected
        if rejected:
            log_server(f"  [DEFENSE] Rejected anomalous client update indices: {rejected}")

        # Persist latest global model after every round
        self._save_global_model(agg_ndarrays)
        log_server(f"Round {server_round:02d} aggregation complete.")
        return ndarrays_to_parameters(agg_ndarrays), {"rejected_count": len(rejected)}

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:

        if not results:
            return None, {}

        total_examples = sum(r.num_examples for _, r in results)

        def wavg(key: str, default: float = 0.0) -> float:
            return sum(
                r.num_examples * float(r.metrics.get(key, default) or default)
                for _, r in results
            ) / total_examples

        weighted_loss = sum(r.num_examples * float(r.loss) for _, r in results) / total_examples
        weighted_acc = wavg("accuracy")
        weighted_f1 = wavg("f1")
        weighted_atk_rec = wavg("attack_recall")
        weighted_fpr = wavg("fpr")
        weighted_pr_auc = wavg("pr_auc")
        weighted_roc_auc = wavg("roc_auc")

        log_server(
            f"Round {server_round:02d} EVAL | "
            f"Acc={weighted_acc:.4f} | F1={weighted_f1:.4f} | "
            f"AtkRec={weighted_atk_rec:.4f} | PR-AUC={weighted_pr_auc:.4f} | "
            f"FPR={weighted_fpr:.4f} | clients={len(results)}"
        )

        round_result = {
            "round": server_round,
            "strategy": self.agg_strategy,
            "loss": round(weighted_loss, 4),
            "accuracy": round(weighted_acc, 4),
            "f1": round(weighted_f1, 4),
            "attack_recall": round(weighted_atk_rec, 4),
            "fpr": round(weighted_fpr, 4),
            "pr_auc": round(weighted_pr_auc, 4),
            "roc_auc": round(weighted_roc_auc, 4),
            "rejected_clients": self.last_rejected,
            "clients": len(results),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.round_metrics.append(round_result)
        self._save_metrics()

        return weighted_loss, {
            "accuracy": weighted_acc,
            "f1": weighted_f1,
            "attack_recall": weighted_atk_rec,
            "pr_auc": weighted_pr_auc,
            "roc_auc": weighted_roc_auc,
            "fpr": weighted_fpr,
        }

    def _save_metrics(self):
        os.makedirs(os.path.dirname(self.out_metrics_path), exist_ok=True)
        with open(self.out_metrics_path, "w") as f:
            json.dump({"strategy": self.agg_strategy, "rounds": self.round_metrics}, f, indent=2)

    def _save_global_model(self, weights: List[np.ndarray]):
        wrapper = SmartGridModelWrapper(client_id="fl-global")
        wrapper.set_weights(weights)
        wrapper.save(self.out_model_path)


def main():
    parser = argparse.ArgumentParser(description="SmartGrid Sentinel FL Server")
    parser.add_argument(
        "--strategy",
        default=os.environ.get("FL_STRATEGY", "fedavg"),
        choices=["fedavg", "median", "trimmed_mean", "cosine_filter", "multi_krum"],
    )
    parser.add_argument("--rounds", type=int, default=FL_ROUNDS)
    parser.add_argument("--min-clients", type=int, default=FL_MIN_CLIENTS)
    parser.add_argument("--address", default=FL_SERVER_ADDRESS)
    parser.add_argument("--out-model", default=FL_GLOBAL_PATH)
    parser.add_argument("--out-metrics", default=METRICS_LOG)
    args = parser.parse_args()

    set_global_seed(42)
    log_server("=" * 56, reset=True)
    log_server("SMARTGRID FL SERVER STARTING")
    log_server(f"Address    : {args.address}")
    log_server(f"Strategy   : {args.strategy}")
    log_server(f"FL Rounds  : {args.rounds}")
    log_server(f"Min clients: {args.min_clients}")
    log_server("=" * 56)

    strategy = SmartGridFedAvg(
        agg_strategy=args.strategy,
        out_model_path=args.out_model,
        out_metrics_path=args.out_metrics,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
    )

    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    log_server(f"FL training complete. Model -> {args.out_model} | Metrics -> {args.out_metrics}")


if __name__ == "__main__":
    main()
