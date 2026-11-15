#!/usr/bin/env python3
# =============================================================================
# ara/stix_export.py
# Export Autonomous Response Agent events (results/ara_actions.json) as:
#   1. A STIX 2.1 bundle  (identity, course-of-action, incident objects)
#   2. A MISP JSON event  (one event, one attribute per ARA action)
#
# This is deliberately dependency-free: it builds the JSON structures directly
# so the export works in the same minimal environment as the rest of the repo.
# Object IDs are deterministic UUIDv4-shaped values, so re-running the exporter
# on the same ara_actions.json produces the same STIX IDs (and MISP event UUID).
# STIX requires UUIDv4 identifiers, so the deterministic hash is re-versioned
# to version 4 rather than emitted as a UUIDv5.
#
# This is an export/interchange layer only. It does not infer new detections
# and does not alter the ARA's decisions — every action maps to exactly one
# STIX incident and one MISP attribute.
#
# Run: python ara/stix_export.py
#   python ara/stix_export.py --input results/ara_actions.json \
#       --stix-out results/stix_bundle.json --misp-out results/misp_event.json
# =============================================================================

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from config.settings import RESULTS_DIR  # noqa: E402

DEFAULT_INPUT = os.path.join(RESULTS_DIR, "ara_actions.json")
DEFAULT_STIX_OUT = os.path.join(RESULTS_DIR, "stix_bundle.json")
DEFAULT_MISP_OUT = os.path.join(RESULTS_DIR, "misp_event.json")

STIX_NAMESPACE = uuid.UUID("6f6c4f6e-2f5a-4e2b-9c1d-5a7e8b9c0d1e")
STIX_SPEC_VERSION = "2.1"


def deterministic_uuid(key: str) -> uuid.UUID:
    return uuid.UUID(uuid.uuid5(STIX_NAMESPACE, key).hex, version=4)


IDENTITY_NAME = "SmartGrid Sentinel Autonomous Response Agent"
IDENTITY_ID = f"identity--{deterministic_uuid('identity:sgs-ara')}"
ISOLATE_COA_ID = f"course-of-action--{deterministic_uuid('coa:isolate')}"
RESTORE_COA_ID = f"course-of-action--{deterministic_uuid('coa:restore')}"

MISP_EVENT_UUID = str(deterministic_uuid("misp:event:sgs-ara"))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_timestamp(value):
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def stix_timestamp(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def unix_timestamp(dt: datetime) -> int:
    return int(dt.timestamp())


def deterministic_id(object_type: str, key: str) -> str:
    return f"{object_type}--{deterministic_uuid(key)}"


def load_actions(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python ara/agent.py` first — this exporter "
            "only transforms real ARA output, it never fabricates actions."
        )
    with open(path) as f:
        actions = json.load(f)
    if not isinstance(actions, list):
        raise ValueError(f"{path} must contain a JSON list of ARA actions")
    return actions


def build_stix(actions, generated_at: datetime) -> dict:
    created = stix_timestamp(generated_at)

    identity = {
        "type": "identity",
        "spec_version": STIX_SPEC_VERSION,
        "id": IDENTITY_ID,
        "created": created,
        "modified": created,
        "name": IDENTITY_NAME,
        "identity_class": "system",
        "description": (
            "Deterministic rule-based response agent that isolates and restores "
            "smart-grid substations in response to Digital Twin risk alerts."
        ),
        "x_smartgrid_export": "ara/stix_export.py",
    }

    coa_isolate = {
        "type": "course-of-action",
        "spec_version": STIX_SPEC_VERSION,
        "id": ISOLATE_COA_ID,
        "created": created,
        "modified": created,
        "created_by_ref": IDENTITY_ID,
        "name": "Isolate substation",
        "description": (
            "Transition a substation from normal to isolated when one or more "
            "flows exceed the calibrated Digital Twin risk threshold."
        ),
    }

    coa_restore = {
        "type": "course-of-action",
        "spec_version": STIX_SPEC_VERSION,
        "id": RESTORE_COA_ID,
        "created": created,
        "modified": created,
        "created_by_ref": IDENTITY_ID,
        "name": "Restore substation to normal operation",
        "description": (
            "Return an isolated substation to normal after the configured number "
            "of consecutive clean ticks."
        ),
    }

    incidents = []
    relationships = []
    for idx, action in enumerate(actions):
        action_dt = parse_timestamp(action.get("timestamp")) or generated_at
        action_ts = stix_timestamp(action_dt)
        substation = str(action.get("substation", "UNKNOWN"))
        tick = action.get("tick")
        from_state = str(action.get("from_state", "unknown"))
        to_state = str(action.get("to_state", "unknown"))
        reason = str(action.get("reason", ""))
        evidence = action.get("evidence") or {}
        confidence = evidence.get("confidence")
        risk = evidence.get("risk")

        key = (
            f"incident:{idx}:{substation}:{tick}:{from_state}:{to_state}:"
            f"{action.get('timestamp', '')}"
        )
        incident_id = deterministic_id("incident", key)
        coa_id = ISOLATE_COA_ID if to_state == "isolated" else RESTORE_COA_ID

        incident = {
            "type": "incident",
            "spec_version": STIX_SPEC_VERSION,
            "id": incident_id,
            "created": action_ts,
            "modified": action_ts,
            "created_by_ref": IDENTITY_ID,
            "name": f"{substation} {from_state} -> {to_state} at tick {tick}",
            "description": reason or f"{substation} transitioned {from_state} -> {to_state}",
            "labels": [
                "smartgrid",
                "ics",
                "autonomous-response",
                to_state,
            ],
            "external_references": [
                {
                    "source_name": "smartgrid-sentinel-ara",
                    "external_id": f"tick-{tick}-{substation}",
                }
            ],
            "x_smartgrid_substation": substation,
            "x_smartgrid_tick": tick,
            "x_smartgrid_from_state": from_state,
            "x_smartgrid_to_state": to_state,
            "x_smartgrid_reason": reason,
            "x_smartgrid_evidence": evidence,
        }
        if isinstance(confidence, (int, float)) and 0.0 <= float(confidence) <= 1.0:
            incident["confidence"] = int(round(float(confidence) * 100))
        if isinstance(risk, (int, float)):
            incident["x_smartgrid_risk"] = float(risk)

        relationship = {
            "type": "relationship",
            "spec_version": STIX_SPEC_VERSION,
            "id": deterministic_id(
                "relationship", f"relationship:{incident_id}:{coa_id}"
            ),
            "created": action_ts,
            "modified": action_ts,
            "created_by_ref": IDENTITY_ID,
            "relationship_type": "related-to",
            "source_ref": incident_id,
            "target_ref": coa_id,
            "description": (
                f"{substation} response action {from_state} -> {to_state} "
                "is associated with this mitigation course of action."
            ),
        }

        incidents.append(incident)
        relationships.append(relationship)

    objects = [identity, coa_isolate, coa_restore]
    objects.extend(incidents)
    objects.extend(relationships)

    bundle = {
        "type": "bundle",
        "id": deterministic_id(
            "bundle",
            "bundle:"
            + ";".join(obj["id"] for obj in objects),
        ),
        "objects": objects,
    }
    return bundle


def build_misp(actions, generated_at: datetime, event_info: str) -> dict:
    timestamps = [
        parse_timestamp(a.get("timestamp")) for a in actions
        if parse_timestamp(a.get("timestamp")) is not None
    ]
    event_dt = min(timestamps) if timestamps else generated_at
    max_dt = max(timestamps) if timestamps else generated_at

    attributes = []
    for idx, action in enumerate(actions):
        action_dt = parse_timestamp(action.get("timestamp")) or generated_at
        substation = str(action.get("substation", "UNKNOWN"))
        tick = action.get("tick")
        from_state = str(action.get("from_state", "unknown"))
        to_state = str(action.get("to_state", "unknown"))
        reason = str(action.get("reason", ""))
        evidence = action.get("evidence") or {}

        attributes.append({
            "uuid": str(deterministic_uuid(
                f"misp:attribute:{idx}:{substation}:{tick}:{from_state}:{to_state}:"
                f"{action.get('timestamp', '')}",
            )),
            "type": "text",
            "category": "Other",
            "to_ids": False,
            "distribution": "0",
            "timestamp": str(unix_timestamp(action_dt)),
            "value": f"{substation} {from_state}->{to_state} at tick {tick}",
            "comment": (
                f"{reason} | evidence={json.dumps(evidence, sort_keys=True)}"
            ).strip(),
            "Tag": [
                {"name": "smartgrid-sentinel"},
                {"name": f"sgs-action-{to_state}"},
            ],
        })

    event = {
        "Event": {
            "uuid": MISP_EVENT_UUID,
            "info": event_info,
            "date": event_dt.strftime("%Y-%m-%d"),
            "timestamp": str(unix_timestamp(max_dt)),
            "threat_level_id": "3",
            "analysis": "2",
            "distribution": "0",
            "published": False,
            "publish_timestamp": "0",
            "Attribute": attributes,
            "Tag": [
                {"name": "smartgrid-sentinel"},
                {"name": "autonomous-response-agent"},
                {"name": "ics"},
            ],
        }
    }
    return event


def main():
    parser = argparse.ArgumentParser(
        description="Export ARA actions to STIX 2.1 and MISP JSON"
    )
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="Path to results/ara_actions.json")
    parser.add_argument("--stix-out", default=DEFAULT_STIX_OUT,
                        help="Output path for the STIX 2.1 bundle")
    parser.add_argument("--misp-out", default=DEFAULT_MISP_OUT,
                        help="Output path for the MISP JSON event")
    parser.add_argument(
        "--event-info",
        default="SmartGrid Sentinel Autonomous Response Agent actions",
        help="MISP Event.info title",
    )
    args = parser.parse_args()

    actions = load_actions(args.input)
    generated_at = utc_now()

    bundle = build_stix(actions, generated_at)
    misp_event = build_misp(actions, generated_at, args.event_info)

    os.makedirs(os.path.dirname(os.path.abspath(args.stix_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.misp_out)), exist_ok=True)
    with open(args.stix_out, "w") as f:
        json.dump(bundle, f, indent=2)
    with open(args.misp_out, "w") as f:
        json.dump(misp_event, f, indent=2)

    isolations = sum(1 for a in actions if a.get("to_state") == "isolated")
    restorations = sum(1 for a in actions if a.get("to_state") == "normal")
    print(f"[STIX] {len(actions)} actions -> {len(bundle['objects'])} STIX objects "
          f"({isolations} isolations, {restorations} restorations)")
    print(f"[STIX] Bundle -> {args.stix_out}")
    print(f"[MISP] Event with {len(misp_event['Event']['Attribute'])} attributes "
          f"-> {args.misp_out}")


if __name__ == "__main__":
    main()
