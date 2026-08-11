# =============================================================================
# models/nn_model.py
# The 3-layer neural network described in the report:
#   Input(77) -> Dense(64) + BatchNorm + ReLU + Dropout(0.7)
#              -> Dense(32) + BatchNorm + ReLU + Dropout(0.7)
#              -> Dense(15) + Softmax
#
# This is the model actually used by every FL client. Unlike the previous
# Random Forest version, get_weights()/set_weights() here operate on real,
# fixed-shape, differentiable parameters, so FedAvg averaging is meaningful:
# each client genuinely continues training from the aggregated global model
# every round, instead of retraining an independent model from scratch.
# =============================================================================

import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix,
)

# ── Global reproducibility seed (seed=42 everywhere) ─────────────────────────
SEED = 42

def set_global_seed(seed: int = SEED):
    """Set all relevant random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make CuDNN deterministic (slight speed cost on GPU, irrelevant on CPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_global_seed(SEED)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    NUM_FEATURES, NUM_CLASSES, NN_HIDDEN_LAYERS, NN_DROPOUT,
    NN_LR, NN_WEIGHT_DECAY, LOCAL_BATCH_SIZE,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmartGridNN(nn.Module):
    """The exact architecture described in the report."""

    def __init__(self, input_dim: int = NUM_FEATURES,
                 hidden: list = None, num_classes: int = NUM_CLASSES,
                 dropout: float = NN_DROPOUT):
        super().__init__()
        hidden = hidden or NN_HIDDEN_LAYERS
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # raw logits; softmax applied via CrossEntropyLoss


class SmartGridModelWrapper:
    """
    Wraps SmartGridNN with training/eval/FL weight sync for use by both the
    centralized baseline script and the Flower FL clients.
    """

    def __init__(self, client_id: str = "centralized", lr: float = NN_LR,
                 weight_decay: float = NN_WEIGHT_DECAY, class_weights: np.ndarray = None):
        self.client_id = client_id
        self.model = SmartGridNN().to(DEVICE)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        if class_weights is not None:
            cw = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
            self.criterion = nn.CrossEntropyLoss(weight=cw)
        else:
            self.criterion = nn.CrossEntropyLoss()
        self.last_metrics = {}

    @staticmethod
    def compute_class_weights(y: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
        """Inverse-frequency class weights: rare classes (e.g. Attack) get
        proportionally higher loss weight, directly targeting the recall
        gap caused by class imbalance (e.g. 97.5% Normal / 2.5% Attack)."""
        counts = np.bincount(y, minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1)  # avoid div-by-zero for absent classes
        weights = counts.sum() / (num_classes * counts)
        return weights

    # ── FL weight sync: real parameter tensors, so FedAvg is meaningful ──────
    def get_weights(self) -> list:
        return [p.detach().cpu().numpy().copy() for p in self.model.state_dict().values()]

    def set_weights(self, weights: list):
        """Load aggregated global weights into this client's model in place."""
        if not weights:
            return
        state_dict = self.model.state_dict()
        new_state = {
            k: torch.tensor(w, dtype=v.dtype)
            for (k, v), w in zip(state_dict.items(), weights)
        }
        self.model.load_state_dict(new_state, strict=True)

    # ── Training ──────────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int = LOCAL_BATCH_SIZE,
            verbose: bool = True):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

        self.model.train()
        history = {"loss": [], "acc": []}
        for epoch in range(epochs):
            total_loss, correct, n = 0.0, 0, 0
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * len(xb)
                correct += (logits.argmax(1) == yb).sum().item()
                n += len(xb)
            epoch_loss = total_loss / n
            epoch_acc = correct / n
            history["loss"].append(epoch_loss)
            history["acc"].append(epoch_acc)
            if verbose:
                print(f"  [{self.client_id}] epoch {epoch+1}/{epochs} "
                      f"loss={epoch_loss:.4f} acc={epoch_acc:.4f}")
        return history

    # ── Evaluation ────────────────────────────────────────────────────────────
    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024) -> dict:
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        y_true = y
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                xb = X_t[i:i+batch_size].to(DEVICE)
                logits = self.model(xb)
                preds.append(logits.argmax(1).cpu().numpy())
        y_pred = np.concatenate(preds)

        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        per_class_recall = (cm.diagonal() / cm.sum(axis=1).clip(min=1)).round(4).tolist()

        metrics = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "confusion_matrix": cm.tolist(),
            "per_class_recall": per_class_recall,
            "n_samples": int(len(y_true)),
        }
        self.last_metrics = metrics
        return metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32).to(DEVICE))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=DEVICE))
        return self


if __name__ == "__main__":
    # Self-test with synthetic data (shape-only sanity check, not real results)
    print("Self-test: SmartGridModelWrapper")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(2000, NUM_FEATURES)).astype(np.float32)
    y = rng.integers(0, NUM_CLASSES, 2000)

    m = SmartGridModelWrapper(client_id="selftest")
    m.fit(X, y, epochs=2)
    metrics = m.evaluate(X, y)
    print(f"  Accuracy: {metrics['accuracy']} | F1: {metrics['f1_weighted']}")

    w1 = m.get_weights()
    m2 = SmartGridModelWrapper(client_id="selftest2")
    m2.set_weights(w1)
    w2 = m2.get_weights()
    assert all(np.allclose(a, b) for a, b in zip(w1, w2)), "Weight round-trip failed!"
    print("  Weight get/set round-trip verified: FL aggregation is functional.")
