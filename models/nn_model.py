# =============================================================================
# models/nn_model.py
# Neural network architectures and training/evaluation wrapper for
# SmartGrid Sentinel:
#   1. SmartGridNN        — 3-layer MLP (79 -> 64 -> 32 -> 2 / 77 -> 64 -> 32 -> 15)
#   2. SmartGrid1DCNN     — Temporal 1D-CNN baseline over sliding sensor windows
#   3. SmartGridAutoencoder — Unsupervised reconstruction detector (for HAI train1..3)
# =============================================================================

import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ── Global reproducibility seed ──────────────────────────────────────────────
SEED = 42


def set_global_seed(seed: int = SEED):
    """Set all relevant random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
    """3-layer MLP with BatchNorm or LayerNorm + ReLU + Dropout."""

    def __init__(
        self,
        input_dim: int = NUM_FEATURES,
        hidden: list = None,
        num_classes: int = NUM_CLASSES,
        dropout: float = NN_DROPOUT,
        norm: str = "batch",
    ):
        super().__init__()
        hidden = hidden or NN_HIDDEN_LAYERS
        layers = []
        prev = input_dim
        for h in hidden:
            norm_layer = nn.LayerNorm(h) if norm == "layer" else nn.BatchNorm1d(h)
            layers += [
                nn.Linear(prev, h),
                norm_layer,
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SmartGrid1DCNN(nn.Module):
    """Lightweight 1D-CNN operating over single-step or multi-channel feature vectors."""

    def __init__(
        self,
        input_dim: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.head(self.conv(x))


class SmartGridAutoencoder(nn.Module):
    """Unsupervised autoencoder for reconstruction-error anomaly detection."""

    def __init__(self, input_dim: int = NUM_FEATURES, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 48),
            nn.ReLU(),
            nn.Linear(48, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 48),
            nn.ReLU(),
            nn.Linear(48, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


class SmartGridModelWrapper:
    """
    Wraps SmartGridNN (or SmartGrid1DCNN) with training, cybersecurity evaluation,
    FedProx proximal regularization, and FL weight synchronization.
    """

    def __init__(
        self,
        client_id: str = "centralized",
        lr: float = NN_LR,
        weight_decay: float = NN_WEIGHT_DECAY,
        class_weights: np.ndarray = None,
        input_dim: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        dropout: float = NN_DROPOUT,
        arch: str = "mlp",
        norm: str = "batch",
    ):
        self.client_id = client_id
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.arch = arch
        self.norm = norm

        if arch == "cnn1d":
            self.model = SmartGrid1DCNN(
                input_dim=input_dim, num_classes=num_classes, dropout=min(dropout, 0.4)
            ).to(DEVICE)
        else:
            self.model = SmartGridNN(
                input_dim=input_dim, num_classes=num_classes, dropout=dropout, norm=norm
            ).to(DEVICE)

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
    def compute_class_weights(
        y: np.ndarray, num_classes: int = NUM_CLASSES, power: float = 1.0
    ) -> np.ndarray:
        """Inverse-frequency (or smoothed power < 1.0) class weights."""
        counts = np.bincount(y, minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1)
        weights = counts.sum() / (num_classes * counts)
        if power != 1.0:
            weights = weights ** power
        return weights

    # ── FL weight sync ────────────────────────────────────────────────────────
    def get_weights(self) -> list:
        return [p.detach().cpu().numpy().copy() for p in self.model.state_dict().values()]

    def set_weights(self, weights: list):
        """Load aggregated global weights into this model in place."""
        if not weights:
            return
        state_dict = self.model.state_dict()
        new_state = {}
        for (k, v), w in zip(state_dict.items(), weights):
            arr = np.asarray(w)
            if v.dtype in (torch.int64, torch.int32, torch.long):
                arr = np.round(arr)
            elif k.endswith("running_var"):
                arr = np.maximum(arr, 1e-5)
            new_state[k] = torch.tensor(arr, dtype=v.dtype)
        self.model.load_state_dict(new_state, strict=True)

    # ── Training (supports FedProx mu >= 0) ───────────────────────────────────
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int,
        batch_size: int = LOCAL_BATCH_SIZE,
        verbose: bool = True,
        fedprox_mu: float = 0.0,
        global_weights: list = None,
    ):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

        global_params = None
        if fedprox_mu > 0.0 and global_weights is not None:
            state_keys = list(self.model.state_dict().keys())
            param_names = {n for n, _ in self.model.named_parameters()}
            global_params = {
                k: torch.tensor(w, dtype=torch.float32, device=DEVICE)
                for k, w in zip(state_keys, global_weights)
                if k in param_names
            }

        self.model.train()
        history = {"loss": [], "acc": []}
        for epoch in range(epochs):
            total_loss, correct, n = 0.0, 0, 0
            for xb, yb in loader:
                if len(xb) < 2:
                    continue  # BatchNorm1d requires batch size >= 2 in train mode
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                if global_params is not None:
                    prox = 0.0
                    for name, param in self.model.named_parameters():
                        prox = prox + torch.sum((param - global_params[name]) ** 2)
                    loss = loss + 0.5 * fedprox_mu * prox
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * len(xb)
                correct += (logits.argmax(1) == yb).sum().item()
                n += len(xb)
            epoch_loss = total_loss / max(n, 1)
            epoch_acc = correct / max(n, 1)
            history["loss"].append(epoch_loss)
            history["acc"].append(epoch_acc)
            if verbose:
                print(f"  [{self.client_id}] epoch {epoch+1}/{epochs} "
                      f"loss={epoch_loss:.4f} acc={epoch_acc:.4f}")
        return history

    # ── Evaluation (with cybersecurity metrics) ───────────────────────────────
    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024) -> dict:
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        y_true = np.asarray(y, dtype=np.int64)
        probs_list = []
        total_loss = 0.0

        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                xb = X_t[i:i + batch_size].to(DEVICE)
                yb = y_t[i:i + batch_size].to(DEVICE)
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                total_loss += float(loss.item()) * len(xb)
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

        probs = np.vstack(probs_list)
        y_pred = probs.argmax(axis=1)
        avg_loss = total_loss / max(len(y_true), 1)

        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
        per_class_recall = (cm.diagonal() / cm.sum(axis=1).clip(min=1)).round(4).tolist()

        # Cybersecurity binary / attack-centric metrics
        y_bin_true = (y_true != 0).astype(int)
        p_attack = 1.0 - probs[:, 0]
        y_bin_pred = (y_pred != 0).astype(int)

        tp = int(np.sum((y_bin_true == 1) & (y_bin_pred == 1)))
        fp = int(np.sum((y_bin_true == 0) & (y_bin_pred == 1)))
        tn = int(np.sum((y_bin_true == 0) & (y_bin_pred == 0)))
        fn = int(np.sum((y_bin_true == 1) & (y_bin_pred == 0)))

        attack_recall = tp / max(tp + fn, 1)
        attack_precision = tp / max(tp + fp, 1)
        fpr = fp / max(fp + tn, 1)

        roc_auc = 0.5
        pr_auc = float(y_bin_true.mean())
        if len(np.unique(y_bin_true)) == 2:
            roc_auc = float(roc_auc_score(y_bin_true, p_attack))
            pr_auc = float(average_precision_score(y_bin_true, p_attack))

        metrics = {
            "loss": round(float(avg_loss), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "attack_recall": round(float(attack_recall), 4),
            "attack_precision": round(float(attack_precision), 4),
            "fpr": round(float(fpr), 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "confusion_matrix": cm.tolist(),
            "per_class_recall": per_class_recall,
            "n_samples": int(len(y_true)),
        }
        self.last_metrics = metrics
        return metrics

    def predict_proba(self, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                xb = X_t[i:i + batch_size].to(DEVICE)
                logits = self.model(xb)
                out.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(out)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        state = torch.load(path, map_location=DEVICE, weights_only=True)
        self.model.load_state_dict(state)
        return self


if __name__ == "__main__":
    print("Self-test: SmartGridModelWrapper")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(512, NUM_FEATURES)).astype(np.float32)
    y = rng.integers(0, NUM_CLASSES, 512)

    m = SmartGridModelWrapper(client_id="selftest")
    m.fit(X, y, epochs=2, verbose=False)
    metrics = m.evaluate(X, y)
    print(f"  Accuracy: {metrics['accuracy']} | PR-AUC: {metrics['pr_auc']} | ROC-AUC: {metrics['roc_auc']}")

    w1 = m.get_weights()
    m2 = SmartGridModelWrapper(client_id="selftest2")
    m2.set_weights(w1)
    w2 = m2.get_weights()
    assert all(np.allclose(a, b) for a, b in zip(w1, w2)), "Weight round-trip failed!"
    print("  Weight get/set round-trip verified.")
