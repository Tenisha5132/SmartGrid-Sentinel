# =============================================================================
# ara/agent.py
# Hardened Autonomous Response Agent (ARA) with Self-DoS Protection &
# MITRE ATT&CK for ICS Technique Mapping.
#
# Improvements over single-flow instant isolation:
#   1. Sliding-window / persistence hysteresis:
#      - A single isolated flagged flow moves a substation to MONITOR (logs alert)
#        instead of causing an immediate grid outage (Self-DoS prevention).
#      - ISOLATED is triggered only when >= `MIN_FLAGGED_IN_TICK` (3) flows are
#        flagged in a tick OR a substation remains in MONITOR for
#        `ISOLATE_PERSISTENCE` (2) consecutive ticks.
#   2. Restores to NORMAL after `RESTORE_COOLDOWN_TICKS` (3) consecutive clean ticks.
#   3. Maps every mitigation action to MITRE ATT&CK for ICS techniques.
#   4. Reports False-Isolation (Self-DoS) rate alongside attack detection coverage.
#
# Run: python ara/agent.py   (after digital_twin/simulator.py)
# =============================================================================

import json
import os
import sys
from datetime import datetime, timezone
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import LOGS_DIR, RESULTS_DIR, SUBSTATIONS

TWIN_EVENTS_PATH = os.path.join(RESULTS_DIR, "twin_events.json")
ARA_ACTIONS_PATH = os.path.join(RESULTS_DIR, "ara_actions.json")
ARA_LOG_PATH = os.path.join(LOGS_DIR, "ara.log")

MIN_FLAGGED_IN_TICK = 3
ISOLATE_PERSISTENCE = 2
RESTORE_COOLDOWN_TICKS = 3

MITRE_ICS_MAP = {
    "Attack": {"tactic": "Impair Process Control", "technique": "T0831 - Manipulation of Control"},
    "FDIA": {"tactic": "Evasion / Impair Process Control", "technique": "T0856 - Spoof Reporting Message"},
    "Scaling": {"tactic": "Impair Process Control", "technique": "T0836 - Modify Parameter"},
    "Replay": {"tactic": "Inhibit Response Function", "technique": "T0858 - Change Operating Mode"},
    "Spike": {"tactic": "Impair Process Control", "technique": "T0831 - Manipulation of Control"},
}


class SubstationState(Enum):
    NORMAL = "normal"
    MONITOR = "monitor"
    ISOLATED = "isolated"


def log_ara(msg: str, reset: bool = False):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] [ARA] {msg}"
    print(line)
    os.makedirs(LOGS_DIR, exist_ok=True)
    mode = "w" if reset else "a"
    with open(ARA_LOG_PATH, mode) as f:
        f.write(line + "\n")


class AutonomousResponseAgent:
    """
    Hysteresis-hardened deterministic response agent for smart-grid substations.
    Supports both hardened mode (`hysteresis=True`, default) and legacy naive
    mode (`hysteresis=False`, isolate on >=1 flagged flow) for Self-DoS ablation.
    """

    def __init__(
        self,
        substations: list = None,
        cooldown: int = RESTORE_COOLDOWN_TICKS,
        min_flagged_in_tick: int = MIN_FLAGGED_IN_TICK,
        isolate_persistence: int = ISOLATE_PERSISTENCE,
        hysteresis: bool = True,
    ):
        self.substations = substations or SUBSTATIONS
        self.cooldown = cooldown
        self.min_flagged_in_tick = min_flagged_in_tick if hysteresis else 1
        self.isolate_persistence = isolate_persistence if hysteresis else 1
        self.hysteresis = hysteresis

        self.state = {s: SubstationState.NORMAL for s in self.substations}
        self.alert_streak = {s: 0 for s in self.substations}
        self.clean_streak = {s: 0 for s in self.substations}
        self.actions = []

    def _record_action(self, tick, substation, from_state, to_state, reason, evidence, was_attack_tick):
        mitre = MITRE_ICS_MAP.get(
            evidence.get("predicted_class", "Attack"),
            {"tactic": "Impair Process Control", "technique": "T0831 - Manipulation of Control"},
        )
        action = {
            "tick": tick,
            "substation": substation,
            "from_state": from_state.value,
            "to_state": to_state.value,
            "reason": reason,
            "mitre_ics": mitre if to_state != SubstationState.NORMAL else None,
            "was_attack_tick": bool(was_attack_tick),
            "evidence": evidence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.actions.append(action)
        log_ara(
            f"tick={tick:02d} {substation}: {from_state.value} -> {to_state.value} "
            f"({reason}) [true_atk={was_attack_tick}]"
        )

    def process_tick(self, tick: int, tick_events: list):
        by_sub = {s: [] for s in self.substations}
        for ev in tick_events:
            by_sub.setdefault(ev["substation"], []).append(ev)

        for sub in self.substations:
            events = by_sub.get(sub, [])
            flagged = [e for e in events if e.get("flagged")]
            has_injected = any(e.get("was_injected") for e in events)

            if flagged:
                self.clean_streak[sub] = 0
                self.alert_streak[sub] += 1
                top = max(flagged, key=lambda e: e["risk"])
                n_flagged = len(flagged)

                should_isolate = (
                    n_flagged >= self.min_flagged_in_tick
                    or self.alert_streak[sub] >= self.isolate_persistence
                )

                if should_isolate and self.state[sub] != SubstationState.ISOLATED:
                    prev = self.state[sub]
                    self._record_action(
                        tick, sub, prev, SubstationState.ISOLATED,
                        reason=f"{n_flagged} flagged flows (streak={self.alert_streak[sub]}), "
                               f"max risk {top['risk']:.3f} > {top['dynamic_threshold']:.3f}",
                        evidence={
                            "predicted_class": top["predicted_class"],
                            "confidence": top["confidence"],
                            "risk": top["risk"],
                            "flagged_count": n_flagged,
                        },
                        was_attack_tick=has_injected,
                    )
                    self.state[sub] = SubstationState.ISOLATED
                elif self.hysteresis and not should_isolate and self.state[sub] == SubstationState.NORMAL:
                    self._record_action(
                        tick, sub, SubstationState.NORMAL, SubstationState.MONITOR,
                        reason=f"low-count alert ({n_flagged} flagged flow); monitoring to prevent Self-DoS",
                        evidence={
                            "predicted_class": top["predicted_class"],
                            "confidence": top["confidence"],
                            "risk": top["risk"],
                            "flagged_count": n_flagged,
                        },
                        was_attack_tick=has_injected,
                    )
                    self.state[sub] = SubstationState.MONITOR
            else:
                self.alert_streak[sub] = 0
                if self.state[sub] == SubstationState.MONITOR:
                    self._record_action(
                        tick, sub, SubstationState.MONITOR, SubstationState.NORMAL,
                        reason="clean tick after transient monitor alert",
                        evidence={"clean_streak": 1},
                        was_attack_tick=has_injected,
                    )
                    self.state[sub] = SubstationState.NORMAL
                elif self.state[sub] == SubstationState.ISOLATED:
                    self.clean_streak[sub] += 1
                    if self.clean_streak[sub] >= self.cooldown:
                        self._record_action(
                            tick, sub, SubstationState.ISOLATED, SubstationState.NORMAL,
                            reason=f"{self.cooldown} consecutive clean ticks",
                            evidence={"clean_streak": self.clean_streak[sub]},
                            was_attack_tick=has_injected,
                        )
                        self.state[sub] = SubstationState.NORMAL
                        self.clean_streak[sub] = 0

    def run(self, twin_events: list) -> list:
        by_tick = {}
        for ev in twin_events:
            by_tick.setdefault(ev["tick"], []).append(ev)
        for tick in sorted(by_tick):
            self.process_tick(tick, by_tick[tick])
        return self.actions

    def summary(self) -> dict:
        isolations = [a for a in self.actions if a["to_state"] == "isolated"]
        false_isolations = [a for a in isolations if not a["was_attack_tick"]]
        restorations = [a for a in self.actions if a["to_state"] == "normal"]
        monitors = [a for a in self.actions if a["to_state"] == "monitor"]
        return {
            "total_actions": len(self.actions),
            "isolations": len(isolations),
            "false_isolations": len(false_isolations),
            "self_dos_rate": round(len(false_isolations) / max(len(isolations), 1), 4),
            "monitors": len(monitors),
            "restorations": len(restorations),
            "final_states": {s: st.value for s, st in self.state.items()},
        }


def main():
    if not os.path.exists(TWIN_EVENTS_PATH):
        raise FileNotFoundError(
            f"{TWIN_EVENTS_PATH} not found. Run digital_twin/simulator.py first."
        )
    with open(TWIN_EVENTS_PATH) as f:
        twin_events = json.load(f)

    log_ara("Starting Hysteresis-Hardened ARA run", reset=True)
    agent = AutonomousResponseAgent(hysteresis=True)
    actions = agent.run(twin_events)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(ARA_ACTIONS_PATH, "w") as f:
        json.dump(actions, f, indent=2)

    s = agent.summary()
    print(
        f"\n[ARA] {s['total_actions']} total actions: {s['isolations']} isolations "
        f"(false-isolation/Self-DoS={s['false_isolations']}), "
        f"{s['monitors']} monitor alerts, {s['restorations']} restorations"
    )
    print(f"[ARA] Saved -> {ARA_ACTIONS_PATH}")
    print(f"[ARA] Final substation states: {s['final_states']}")


if __name__ == "__main__":
    main()
