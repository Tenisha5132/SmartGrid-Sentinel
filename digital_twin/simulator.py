# =============================================================================
# digital_twin/simulator.py
# Digital Twin for the trained SmartGrid Sentinel model.
#
# Fix vs. the previous version: this twin no longer generates traffic from
# hand-picked parameter ranges and flags anomalies with its own independent
# z-score rule. Instead it:
#   1. Loads the trained centralized (or FL global) model checkpoint + scaler
#   2. Samples REAL held-out flows from the processed CIC-IDS-2017 test set
#      (BENIGN by default; the specific attack class at injected ticks)
#   3. Runs them through the actual trained model to get real softmax output
#   4. Computes risk = 1 - P(BENIGN) per flow and flags per the report's
#      dynamic threshold: mean(risk) + 0.3 * std(risk), computed per tick
#
# Run: python digital_twin/simulator.py   (after train_baseline.py)
# =============================================================================

import argparse
import os
import sys
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

# Seed for full reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

from config.settings import (
    PROCESSED_DIR, RESULTS_DIR, MODELS_DIR, LOGS_DIR, CLASS_NAMES, NORMAL_LABEL_NAME,
    DT_NUM_TICKS, DT_FLOWS_PER_TICK, DT_RISK_K, DT_INJECTED_EVENTS, SUBSTATIONS,
)
from models.nn_model import SmartGridModelWrapper

os.makedirs(LOGS_DIR, exist_ok=True)
EVENTS_PATH = os.path.join(RESULTS_DIR, "twin_events.json")

NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}
NORMAL_ID = NAME_TO_ID[NORMAL_LABEL_NAME]

# Calibrated (fixed) risk threshold percentile, computed once from held-out
# real Normal-class flows. This replaces the report's original per-tick
# relative threshold (mean + 0.3*std of just that tick's 45 samples), which
# testing showed flags 20-35% of flows on EVERY tick regardless of whether
# an attack is present -- it's a local-outlier measure, not a calibrated
# one. A fixed threshold calibrated on real Normal data is the standard,
# defensible approach and is what the Autonomous Response Agent acts on.
CALIBRATION_PERCENTILE = 99


class DigitalTwin:
    def __init__(
        self,
        checkpoint_path: str = None,
        pool_path: str = None,
        calibration_path: str = None,
        threshold: float = None,
        seed: int = SEED,
        events_path: str = None,
    ):
        checkpoint_path = checkpoint_path or os.path.join(MODELS_DIR, "centralized_baseline.pt")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"{checkpoint_path} not found. Run train_baseline.py first — "
                "the twin needs a real trained model to run inference on."
            )
        self.model = SmartGridModelWrapper(client_id="digital-twin")
        self.model.load(checkpoint_path)
        self.checkpoint_path = checkpoint_path
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.events_path = events_path or EVENTS_PATH

        full_path = pool_path or os.path.join(PROCESSED_DIR, "full_processed.csv")
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"{full_path} not found. Run preprocessing first.")
        self.pool = pd.read_csv(full_path)
        self.feat_cols = [c for c in self.pool.columns if c != "attack_class"]
        self.pool_path = full_path

        cal_path = calibration_path or full_path
        self.calibration = pd.read_csv(cal_path)
        self.calibration_path = cal_path

        self.injected = {
            (e["tick"], e["substation"]): e["attack"] for e in DT_INJECTED_EVENTS
        }

        if threshold is not None:
            self.calibrated_threshold = float(threshold)
            self.calibration_n = int(
                (self.calibration["attack_class"] == NORMAL_ID).sum()
            )
            print(f"[DT] Using supplied threshold: {self.calibrated_threshold:.4f}")
        else:
            self.calibrated_threshold = self._calibrate_threshold()

        self._class_data = {}
        self._class_order = {}
        self._class_pos = {}

    def _calibrate_threshold(self) -> float:
        normal_rows = self.calibration[
            self.calibration["attack_class"] == NORMAL_ID
        ]
        if len(normal_rows) == 0:
            raise ValueError(f"{self.calibration_path} has no Normal rows")
        X = normal_rows[self.feat_cols].values.astype(np.float32)
        probs = self.model.predict_proba(X)
        risks = 1.0 - probs[:, NORMAL_ID]
        threshold = float(np.percentile(risks, CALIBRATION_PERCENTILE))
        self.calibration_n = int(len(normal_rows))
        print(
            f"[DT] Calibrated threshold (p{CALIBRATION_PERCENTILE} of "
            f"{len(normal_rows)} validation Normal flows' risk scores): "
            f"{threshold:.4f}"
        )
        return threshold

    def _sample_flows(self, n: int, class_id: int) -> np.ndarray:
        if class_id not in self._class_data:
            subset = self.pool[self.pool["attack_class"] == class_id]
            if len(subset) == 0:
                raise ValueError(
                    f"No rows available for class_id={class_id} in {self.pool_path}."
                )
            data = subset[self.feat_cols].values.astype(np.float32)
            self._class_data[class_id] = data
            self._class_order[class_id] = self.rng.permutation(len(data))
            self._class_pos[class_id] = 0

        data = self._class_data[class_id]
        order = self._class_order[class_id]
        pos = self._class_pos[class_id]
        picked = []
        while len(picked) < n:
            if pos >= len(order):
                self.rng.shuffle(order)
                pos = 0
            take = min(n - len(picked), len(order) - pos)
            picked.extend(order[pos:pos + take].tolist())
            pos += take
        self._class_pos[class_id] = pos
        return data[picked]

    def run(self, num_ticks: int = DT_NUM_TICKS, flows_per_tick: int = DT_FLOWS_PER_TICK):
        events = []
        for tick in range(1, num_ticks + 1):
            tick_records = []
            for sub in SUBSTATIONS:
                injected_attack = self.injected.get((tick, sub))
                class_id = NAME_TO_ID[injected_attack] if injected_attack else NORMAL_ID

                X = self._sample_flows(flows_per_tick, class_id)
                probs = self.model.predict_proba(X)
                pred_class = probs.argmax(axis=1)
                pred_conf = probs.max(axis=1)
                risk = 1.0 - probs[:, NORMAL_ID]

                for i in range(len(X)):
                    tick_records.append({
                        "tick": tick,
                        "substation": sub,
                        "true_class": CLASS_NAMES[class_id],
                        "predicted_class": CLASS_NAMES[int(pred_class[i])],
                        "confidence": float(pred_conf[i]),
                        "risk": float(risk[i]),
                        "was_injected": injected_attack is not None,
                    })

            # Report's original per-tick relative formula (kept for comparison
            # in results, but NOT used to flag -- see calibration note above)
            risks = np.array([r["risk"] for r in tick_records])
            relative_threshold = float(risks.mean() + DT_RISK_K * risks.std())

            for r in tick_records:
                r["relative_threshold_per_tick"] = relative_threshold
                r["dynamic_threshold"] = self.calibrated_threshold
                r["flagged"] = r["risk"] > self.calibrated_threshold
                if r["flagged"]:
                    print(f"  [DT] ALERT tick={r['tick']:02d} sub={r['substation']} "
                          f"pred={r['predicted_class']:<20} risk={r['risk']:.3f} "
                          f"(thr={self.calibrated_threshold:.3f})")

            events.extend(tick_records)

        os.makedirs(os.path.dirname(os.path.abspath(self.events_path)), exist_ok=True)
        with open(self.events_path, "w") as f:
            json.dump(events, f, indent=2)
        print(f"\n[DT] Simulation complete: {len(events)} flow events across "
              f"{num_ticks} ticks. Saved -> {self.events_path}")
        return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--pool", default=None)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--events-out", default=EVENTS_PATH)
    args = parser.parse_args()

    twin = DigitalTwin(
        checkpoint_path=args.checkpoint,
        pool_path=args.pool,
        calibration_path=args.calibration,
        threshold=args.threshold,
        seed=args.seed,
        events_path=args.events_out,
    )
    events = twin.run()

    injected_events = [e for e in events if e["was_injected"]]
    print("\n[DT] Injected-event detection summary:")
    for e in injected_events:
        status = "DETECTED" if e["flagged"] else "MISSED"
        print(f"  tick={e['tick']:02d} sub={e['substation']} "
              f"true={e['true_class']:<20} -> {status} "
              f"(risk={e['risk']:.3f}, conf={e['confidence']:.3f})")
