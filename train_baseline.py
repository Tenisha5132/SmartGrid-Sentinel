# =============================================================================
# train_baseline.py
# Trains the centralized NN baseline on the chronological, leakage-free
# training split and reports full cybersecurity metrics (Accuracy, Weighted F1,
# Attack Recall, Attack Precision, FPR, ROC-AUC, PR-AUC, Confusion Matrix).
#
# Run: python train_baseline.py   (after preprocessing/preprocess_hai.py)
# =============================================================================

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import (
    PROCESSED_DIR, RESULTS_DIR, MODELS_DIR, NN_EPOCHS, CLASS_NAMES,
    NUM_FEATURES, NUM_CLASSES,
)
from models.nn_model import SmartGridModelWrapper, set_global_seed

SPLIT_PATH = os.path.join(PROCESSED_DIR, "centralized_split.npz")


def main():
    set_global_seed(42)
    print("[SEED] torch/numpy/random seeded with 42 for reproducibility")
    if not os.path.exists(SPLIT_PATH):
        raise FileNotFoundError(
            f"{SPLIT_PATH} not found. Run preprocessing/preprocess_hai.py first."
        )

    data = np.load(SPLIT_PATH)
    X_train = data["X_train"].astype(np.float32)
    X_test = data["X_test"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)
    y_test = data["y_test"].astype(np.int64)

    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    class_weights = SmartGridModelWrapper.compute_class_weights(y_train, num_classes=NUM_CLASSES)
    print(f"Class weights (inverse-frequency): {class_weights}")
    model = SmartGridModelWrapper(
        client_id="centralized-baseline",
        class_weights=class_weights,
        input_dim=X_train.shape[1],
        num_classes=NUM_CLASSES,
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(NN_EPOCHS):
        h = model.fit(X_train, y_train, epochs=1, verbose=True)
        history["train_loss"].append(h["loss"][0])
        history["train_acc"].append(h["acc"][0])

        val_metrics = model.evaluate(X_test, y_test)
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        print(
            f"Epoch {epoch+1}/{NN_EPOCHS} | val_loss={val_metrics['loss']:.4f} "
            f"| val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['f1_weighted']:.4f} "
            f"| atk_recall={val_metrics['attack_recall']:.4f} | pr_auc={val_metrics['pr_auc']:.4f}"
        )

    final_metrics = model.evaluate(X_test, y_test)
    print("\n=== FINAL CENTRALIZED BASELINE (class-weighted, chronological) ===")
    print(f"Accuracy         : {final_metrics['accuracy']}")
    print(f"F1 (weighted)    : {final_metrics['f1_weighted']}")
    print(f"Attack Recall    : {final_metrics['attack_recall']}")
    print(f"Attack Precision : {final_metrics['attack_precision']}")
    print(f"FPR              : {final_metrics['fpr']}")
    print(f"ROC-AUC / PR-AUC : {final_metrics['roc_auc']} / {final_metrics['pr_auc']}")
    print(f"Per-class recall : {dict(zip(CLASS_NAMES.values(), final_metrics['per_class_recall']))}")

    ckpt_path = os.path.join(MODELS_DIR, "centralized_baseline.pt")
    model.save(ckpt_path)
    print(f"Saved model -> {ckpt_path}")

    out = {
        "final_metrics": final_metrics,
        "history": history,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "baseline_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots()
    ax.plot(range(1, NN_EPOCHS + 1), history["train_loss"], label="Train")
    ax.plot(range(1, NN_EPOCHS + 1), history["val_loss"], label="Val")
    ax.set_title("Cross-Entropy Loss (Class-Weighted)")
    ax.legend()
    fig.savefig(os.path.join(RESULTS_DIR, "loss_curve.png"))
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(range(1, NN_EPOCHS + 1), [a * 100 for a in history["train_acc"]], label="Train")
    ax.plot(range(1, NN_EPOCHS + 1), [a * 100 for a in history["val_acc"]], label="Val")
    ax.set_title("Accuracy %")
    ax.legend()
    fig.savefig(os.path.join(RESULTS_DIR, "accuracy_curve.png"))
    plt.close(fig)

    print(f"Saved plots + metrics -> {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
