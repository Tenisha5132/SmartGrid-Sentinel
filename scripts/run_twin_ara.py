#!/usr/bin/env python3
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import DT_INJECTED_EVENTS, DT_NUM_TICKS, RESULTS_DIR  # noqa: E402
from ara.agent import AutonomousResponseAgent  # noqa: E402
from digital_twin.simulator import DigitalTwin  # noqa: E402
from scripts.revision_common import MODEL_DIR, load_metadata  # noqa: E402

TWIN_EVENTS_PATH = os.path.join(RESULTS_DIR, "twin_events.json")
ARA_ACTIONS_PATH = os.path.join(RESULTS_DIR, "ara_actions.json")
ARA_SUMMARY_PATH = os.path.join(RESULTS_DIR, "ara_summary.json")
CHOICE_PATH = os.path.join(RESULTS_DIR, "sceecs_class_weight_choice.json")


def main():
    if not os.path.exists(CHOICE_PATH):
        raise FileNotFoundError(
            f"{CHOICE_PATH} not found. Run scripts/run_class_weight_sweep.py"
        )
    with open(CHOICE_PATH) as f:
        choice = json.load(f)

    exponent = float(choice["chosen_exponent"])
    candidates = []
    if abs(exponent - 1.0) < 1e-12:
        candidates.append(
            os.path.join(MODEL_DIR, "fedavg_class_weights_seed42.pt")
        )
    candidates.append(
        os.path.join(
            MODEL_DIR, f"sweep_fedavg_cw_exp{exponent:.2f}_seed42.pt"
        )
    )
    checkpoint = next((p for p in candidates if os.path.exists(p)), None)
    if checkpoint is None:
        raise FileNotFoundError(
            f"No checkpoint found for exponent {exponent}: {candidates}"
        )

    metadata = load_metadata()
    validation_pool = metadata["validation_pool"]["path"]

    twin = DigitalTwin(
        checkpoint_path=checkpoint,
        pool_path=validation_pool,
        calibration_path=validation_pool,
        seed=42,
        events_path=TWIN_EVENTS_PATH,
    )
    events = twin.run()

    agent = AutonomousResponseAgent()
    actions = agent.run(events)
    with open(ARA_ACTIONS_PATH, "w") as f:
        json.dump(actions, f, indent=2)

    true_ticks = sorted({int(e["tick"]) for e in DT_INJECTED_EVENTS})
    true_pairs = {
        (int(e["tick"]), str(e["substation"])) for e in DT_INJECTED_EVENTS
    }
    isolations = [a for a in actions if a["to_state"] == "isolated"]
    restorations = [a for a in actions if a["to_state"] == "normal"]
    true_tick_isolations = [
        a for a in isolations if int(a["tick"]) in true_ticks
    ]
    elsewhere_isolations = [
        a for a in isolations if int(a["tick"]) not in true_ticks
    ]
    true_pair_isolations = [
        a for a in isolations
        if (int(a["tick"]), str(a["substation"])) in true_pairs
    ]
    per_tick = {}
    for action in actions:
        tick = str(action["tick"])
        per_tick.setdefault(tick, {
            "isolations": 0,
            "restorations": 0,
            "true_attack_tick": int(action["tick"]) in true_ticks,
        })
        if action["to_state"] == "isolated":
            per_tick[tick]["isolations"] += 1
        elif action["to_state"] == "normal":
            per_tick[tick]["restorations"] += 1

    summary = {
        "model": {
            "checkpoint": checkpoint,
            "chosen_exponent": exponent,
            "selection_source": "results/sceecs_class_weight_choice.json",
        },
        "data": {
            "twin_event_pool": validation_pool,
            "calibration_pool": validation_pool,
            "calibration_scope": "validation Normal flows only",
            "calibration_percentile": 99,
            "calibration_normal_flows": twin.calibration_n,
            "events": len(events),
            "ticks": DT_NUM_TICKS,
        },
        "threshold": twin.calibrated_threshold,
        "true_attack_ticks": true_ticks,
        "true_attack_pairs": [
            {"tick": tick, "substation": sub} for tick, sub in sorted(true_pairs)
        ],
        "total_actions": len(actions),
        "isolations": len(isolations),
        "restorations": len(restorations),
        "isolations_at_true_attack_ticks": len(true_tick_isolations),
        "isolations_elsewhere": len(elsewhere_isolations),
        "isolations_matching_true_tick_and_substation": len(true_pair_isolations),
        "per_tick": per_tick,
    }
    with open(ARA_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[E] model checkpoint: {checkpoint}")
    print(f"[E] chosen class-weight exponent: {exponent}")
    print(f"[E] threshold T: {twin.calibrated_threshold:.6f}")
    print(f"[E] total actions: {len(actions)}")
    print(f"[E] isolations: {len(isolations)}")
    print(f"[E] restorations: {len(restorations)}")
    print(
        f"[E] isolations at true attack ticks {true_ticks}: "
        f"{len(true_tick_isolations)}"
    )
    print(f"[E] isolations elsewhere: {len(elsewhere_isolations)}")
    print(
        f"[E] isolations matching true tick and substation: "
        f"{len(true_pair_isolations)}"
    )
    print(f"[E] actions -> {ARA_ACTIONS_PATH}")
    print(f"[E] summary -> {ARA_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
