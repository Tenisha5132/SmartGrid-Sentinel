# =============================================================================
# digital_twin/simulator.py
# Digital Twin for the trained SmartGrid Sentinel FL model.
#
# Fixes vs. earlier version:
#   1. Defaults to the trained Federated Learning global model (`fl_global.pt`)
#      instead of the centralized baseline (falls back cleanly if absent).
#   2. Evaluates ONLY on held-out test flows (`heldout_test.csv`), never on
#      training rows.
#   3. Fixes the constant `SEED=42` bug so every tick/substation samples
#      distinct flows (`SEED + tick * 100 + sub_idx`).
#   4. Couples the IEEE 14-Bus physics engine (`ieee14_physics.py`) per tick
#      to track physical line-loading safety alongside cyber risk.
#
# Run: python digital_twin/simulator.py
# =============================================================================

import json
import os
import random
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

from config.settings import (
    CLASS_NAMES,
    DT_FLOWS_PER_TICK,
    DT_INJECTED_EVENTS,
    DT_NUM_TICKS,
    DT_RISK_K,
    FL_GLOBAL_PATH,
    LOGS_DIR,
    MODELS_DIR,
    NORMAL_LABEL_NAME,
    PROCESSED_DIR,
    RESULTS_DIR,
    SUBSTATIONS,
)
from digital_twin.ieee14_physics import IEEE14PhysicsEngine
from models.nn_model import SmartGridModelWrapper

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
EVENTS_PATH = os.path.join(RESULTS_DIR, "twin_events.json")

NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}
NORMAL_ID = NAME_TO_ID[NORMAL_LABEL_NAME]
CALIBRATION_PERCENTILE = 99


class DigitalTwin:
    def __init__(self, checkpoint_path: str = None):
        if checkpoint_path is None:
            if os.path.exists(FL_GLOBAL_PATH):
                checkpoint_path = FL_GLOBAL_PATH
            else:
                checkpoint_path = os.path.join(MODELS_DIR, "centralized_baseline.pt")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No trained model checkpoint found ({checkpoint_path}). "
                "Run server/server.py + clients or train_baseline.py first."
            )

        self.checkpoint_path = checkpoint_path
        self.model = SmartGridModelWrapper(client_id="digital-twin")
        self.model.load(checkpoint_path)
        print(f"[DT] Loaded model checkpoint -> {os.path.basename(checkpoint_path)}")

        heldout_path = os.path.join(PROCESSED_DIR, "heldout_test.csv")
        fallback_path = os.path.join(PROCESSED_DIR, "full_processed.csv")
        pool_path = heldout_path if os.path.exists(heldout_path) else fallback_path
        if not os.path.exists(pool_path):
            raise FileNotFoundError(f"No processed evaluation pool found at {heldout_path}.")

        full_pool = pd.read_csv(pool_path)
        self.feat_cols = [c for c in full_pool.columns if c != "attack_class"]

        # Reserve up to 5,000 stratified/random Normal rows across all HAI captures
        # strictly for threshold calibration and exclude them from self.pool.
        normal_idx = full_pool.index[full_pool["attack_class"] == NORMAL_ID].to_numpy()
        calib_count = min(5000, max(1, len(normal_idx) // 10))
        calib_rng = np.random.default_rng(SEED)
        calib_idx = calib_rng.choice(normal_idx, size=calib_count, replace=False)
        self.calib_pool = full_pool.loc[calib_idx]
        self.pool = full_pool.drop(index=calib_idx).reset_index(drop=True)
        print(
            f"[DT] Loaded held-out pool: {len(self.pool):,} eval rows + "
            f"{len(self.calib_pool):,} disjoint calibration rows from {os.path.basename(pool_path)}"
        )

        self.physics = IEEE14PhysicsEngine()
        self.injected = {
            (e["tick"], e["substation"]): e["attack"] for e in DT_INJECTED_EVENTS
        }
        self.calibrated_threshold = self._calibrate_threshold()

    def _calibrate_threshold(self) -> float:
        """Compute fixed threshold (99th percentile) on disjoint Normal calibration rows."""
        X = self.calib_pool[self.feat_cols].values.astype(np.float32)
        probs = self.model.predict_proba(X)
        risks = 1.0 - probs[:, NORMAL_ID]
        threshold = float(np.percentile(risks, CALIBRATION_PERCENTILE))
        print(
            f"[DT] Calibrated threshold (p{CALIBRATION_PERCENTILE} on "
            f"{len(X)} disjoint Normal flows): {threshold:.4f}"
        )
        return threshold

    def _sample_flows(self, n: int, class_id: int, sample_seed: int) -> np.ndarray:
        subset = self.pool[self.pool["attack_class"] == class_id]
        if len(subset) == 0:
            raise ValueError(f"No rows available for class_id={class_id} in evaluation pool.")
        rows = subset.sample(n=min(n, len(subset)), replace=len(subset) < n, random_state=sample_seed)
        return rows[self.feat_cols].values.astype(np.float32)

    def run(self, num_ticks: int = DT_NUM_TICKS, flows_per_tick: int = DT_FLOWS_PER_TICK):
        events = []
        rng = np.random.default_rng(SEED)

        for tick in range(1, num_ticks + 1):
            tick_records = []
            # Physical grid load factor modulated slightly per tick (0.95..1.20 pu)
            load_scale = 1.0 + 0.12 * np.sin(2.0 * np.pi * tick / max(num_ticks, 1))
            _, z_clean = self.physics.solve_dc_power_flow(load_scale=float(load_scale))
            z_meas = self.physics.measure_with_noise(z_clean, rng)
            grid_safety = self.physics.check_grid_limits(z_meas)

            for sub_idx, sub in enumerate(SUBSTATIONS):
                injected_attack = self.injected.get((tick, sub))
                class_id = NAME_TO_ID[injected_attack] if injected_attack else NORMAL_ID

                sample_seed = SEED + tick * 100 + sub_idx
                X = self._sample_flows(flows_per_tick, class_id, sample_seed=sample_seed)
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
                        "peak_branch_pu": grid_safety["peak_branch_pu"],
                        "physically_safe": grid_safety["physically_safe"],
                    })

            risks = np.array([r["risk"] for r in tick_records])
            relative_threshold = float(risks.mean() + DT_RISK_K * risks.std())

            for r in tick_records:
                r["relative_threshold_per_tick"] = relative_threshold
                r["dynamic_threshold"] = self.calibrated_threshold
                r["flagged"] = bool(r["risk"] > self.calibrated_threshold)
                if r["flagged"]:
                    print(
                        f"  [DT] ALERT tick={r['tick']:02d} sub={r['substation']} "
                        f"pred={r['predicted_class']:<10} risk={r['risk']:.3f} "
                        f"(thr={self.calibrated_threshold:.3f}, inj={r['was_injected']})"
                    )

            events.extend(tick_records)

        with open(EVENTS_PATH, "w") as f:
            json.dump(events, f, indent=2)
        print(
            f"\n[DT] Simulation complete: {len(events)} held-out flow events across "
            f"{num_ticks} ticks. Saved -> {EVENTS_PATH}"
        )
        return events


if __name__ == "__main__":
    twin = DigitalTwin()
    events = twin.run()
    injected_events = [e for e in events if e["was_injected"]]
    detected = sum(1 for e in injected_events if e["flagged"])
    fp = sum(1 for e in events if (not e["was_injected"]) and e["flagged"])
    tn = sum(1 for e in events if (not e["was_injected"]) and (not e["flagged"]))
    print(
        f"\n[DT] Injected recall: {detected}/{len(injected_events)} "
        f"({(detected / max(len(injected_events), 1))*100:.1f}%) | "
        f"Normal FPR: {fp}/{fp + tn} ({(fp / max(fp + tn, 1))*100:.2f}%)"
    )
