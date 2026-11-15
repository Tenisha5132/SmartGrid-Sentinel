#!/usr/bin/env python3
import copy
import json
import os
import sys
import uuid
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import RESULTS_DIR  # noqa: E402
from ara.stix_export import (  # noqa: E402
    build_misp,
    build_stix,
    load_actions,
    utc_now,
)

PAPER_DIR = os.path.join(RESULTS_DIR, "paper")
ROOT_STIX = os.path.join(RESULTS_DIR, "stix_bundle.json")
ROOT_MISP = os.path.join(RESULTS_DIR, "misp_event.json")
CURRENT_STIX = os.path.join(PAPER_DIR, "stix_bundle_current.json")
CURRENT_MISP = os.path.join(PAPER_DIR, "misp_event_current.json")
CHECK_MD = os.path.join(PAPER_DIR, "stix_misp_check.md")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def stix_stats(bundle):
    objects = bundle.get("objects", [])
    counts = Counter(obj.get("type") for obj in objects)
    incidents = [obj for obj in objects if obj.get("type") == "incident"]
    ticks = sorted({
        obj.get("x_smartgrid_tick") for obj in incidents
        if obj.get("x_smartgrid_tick") is not None
    })
    risks = [
        obj.get("x_smartgrid_risk") for obj in incidents
        if isinstance(obj.get("x_smartgrid_risk"), (int, float))
    ]
    return counts, ticks, risks


def misp_stats(event):
    attrs = event.get("Event", {}).get("Attribute", [])
    return len(attrs), event.get("Event", {}).get("date"), event.get(
        "Event", {}
    ).get("timestamp")


def parse_stix(bundle, allow_custom=False):
    try:
        import stix2
    except Exception as exc:
        return False, f"stix2 unavailable: {exc}"
    try:
        stix2.parse(bundle, allow_custom=allow_custom)
        return True, "OK"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def sanitize_root(bundle):
    clean = copy.deepcopy(bundle)

    def new_id(value):
        if isinstance(value, str) and "--" in value:
            object_type = value.split("--", 1)[0]
            return f"{object_type}--{uuid.uuid4()}"
        return value

    clean["id"] = new_id(clean.get("id"))
    clean.pop("spec_version", None)
    for obj in clean.get("objects", []):
        for key in ("id", "created_by_ref", "source_ref", "target_ref"):
            if key in obj:
                obj[key] = new_id(obj[key])
    return clean


def example_object(bundle, object_type):
    for obj in bundle.get("objects", []):
        if obj.get("type") == object_type:
            return obj
    return None


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def main():
    os.makedirs(PAPER_DIR, exist_ok=True)
    root_stix = load_json(ROOT_STIX)
    root_misp = load_json(ROOT_MISP)
    actions = load_actions(os.path.join(RESULTS_DIR, "ara_actions.json"))

    generated_at = utc_now()
    current_stix = build_stix(actions, generated_at)
    current_misp = build_misp(
        actions,
        generated_at,
        "SmartGrid Sentinel Autonomous Response Agent actions",
    )
    write_json(CURRENT_STIX, current_stix)
    write_json(CURRENT_MISP, current_misp)

    root_counts, root_ticks, root_risks = stix_stats(root_stix)
    cur_counts, cur_ticks, cur_risks = stix_stats(current_stix)
    root_misp_count, root_misp_date, root_misp_ts = misp_stats(root_misp)
    cur_misp_count, cur_misp_date, cur_misp_ts = misp_stats(current_misp)

    root_strict = parse_stix(root_stix, allow_custom=False)
    root_custom = parse_stix(root_stix, allow_custom=True)
    cur_strict = parse_stix(current_stix, allow_custom=False)
    cur_custom = parse_stix(current_stix, allow_custom=True)
    sanitized = sanitize_root(root_stix)
    sanitized_custom = parse_stix(sanitized, allow_custom=True)

    identity = example_object(root_stix, "identity")
    incident = example_object(root_stix, "incident")
    root_attr = root_misp.get("Event", {}).get("Attribute", [])
    cur_attr = current_misp.get("Event", {}).get("Attribute", [])

    print("STIX/MISP check")
    print(f"Root STIX: {ROOT_STIX}")
    print(f"  bundle id: {root_stix.get('id')}")
    print(f"  object counts: {dict(root_counts)}")
    print(f"  incident ticks: {root_ticks}")
    print(f"  incident risks: {root_risks}")
    print(f"  strict stix2 parse: {'OK' if root_strict[0] else 'FAIL'} "
          f"{root_strict[1]}")
    print(f"  allow_custom parse: {'OK' if root_custom[0] else 'FAIL'} "
          f"{root_custom[1]}")
    print(f"Root MISP: {ROOT_MISP}")
    print(f"  attributes: {root_misp_count}; date={root_misp_date}; "
          f"timestamp={root_misp_ts}")
    print()
    print(f"Current STIX: {CURRENT_STIX}")
    print(f"  bundle id: {current_stix.get('id')}")
    print(f"  object counts: {dict(cur_counts)}")
    print(f"  incident ticks: {cur_ticks}")
    print(f"  incident risks: {cur_risks}")
    print(f"  strict stix2 parse: {'OK' if cur_strict[0] else 'FAIL'} "
          f"{cur_strict[1]}")
    print(f"  allow_custom parse: {'OK' if cur_custom[0] else 'FAIL'} "
          f"{cur_custom[1]}")
    print(f"Current MISP: {CURRENT_MISP}")
    print(f"  attributes: {cur_misp_count}; date={cur_misp_date}; "
          f"timestamp={cur_misp_ts}")
    print()
    print(f"Diagnostic sanitized root with UUIDv4 IDs, no bundle spec_version, "
          f"allow_custom=True: {'OK' if sanitized_custom[0] else 'FAIL'} "
          f"{sanitized_custom[1]}")
    print()

    print("Example object 1: root STIX identity")
    print(json.dumps(identity, indent=2))
    print()
    print("Example object 2: root STIX incident")
    print(json.dumps(incident, indent=2))
    print()
    print("Root MISP event metadata")
    print(json.dumps({
        key: root_misp.get("Event", {}).get(key)
        for key in (
            "uuid", "info", "date", "timestamp", "threat_level_id",
            "analysis", "distribution", "published", "publish_timestamp",
        )
    }, indent=2))
    print(f"Root MISP attributes: {len(root_attr)}")
    if root_attr:
        print("Root MISP attribute example")
        print(json.dumps(root_attr[0], indent=2))
    if cur_attr:
        print()
        print("Current MISP attribute example")
        print(json.dumps(cur_attr[0], indent=2))
    print()

    provenance = [
        ("STIX identity name/description/class", "Static export metadata"),
        ("STIX course-of-action names/descriptions", "Static export metadata"),
        ("STIX domain-object spec_version", "Static (2.1)"),
        ("STIX incident created/modified",
         "ARA action timestamp; export time if missing"),
        ("STIX incident name/description",
         "ARA substation, tick, from_state, to_state, reason"),
        ("STIX incident labels", "Static labels plus ARA to_state"),
        ("STIX external_references.external_id",
         "Constructed from ARA tick and substation; not an external feed ID"),
        ("STIX x_smartgrid_* properties",
         "ARA action fields; UNKNOWN/unknown fallbacks if missing"),
        ("STIX confidence",
         "ARA evidence.confidence scaled to 0-100; omitted if not numeric "
         "or outside [0,1]"),
        ("STIX relationship",
         "Static related-to pattern; refs derived from incident and COA"),
        ("STIX IDs and bundle ID",
         "Deterministic UUIDv4-shaped IDs from a local namespace; not "
         "external identifiers"),
        ("MISP event info", "Static title"),
        ("MISP event date/timestamp",
         "Derived from min/max ARA action timestamps; export time if none"),
        ("MISP event threat_level_id/analysis/distribution/published",
         "Static defaults: 3 / 2 / 0 / false"),
        ("MISP attribute uuid/timestamp/value/comment",
         "Derived from ARA action; uuid is deterministic and local"),
        ("MISP attribute type/category/to_ids/distribution",
         "Static defaults: text / Other / false / 0"),
        ("MISP tags", "Static tags plus ARA to_state"),
    ]
    print("Provenance")
    print(md_table(["Field", "Source"], provenance))
    print()
    print("This is not a live threat feed. Every object is generated from the "
          "local ARA simulation output in results/ara_actions.json; there is no "
          "external intelligence, network ingestion, or new detection "
          "inference. MISP attributes use to_ids=false.")

    lines = [
        "# STIX/MISP check",
        "",
        "This is **not a live threat feed**. Every object is generated from "
        "the local ARA simulation output in `results/ara_actions.json`; there "
        "is no external intelligence, network ingestion, or new detection "
        "inference. MISP attributes use `to_ids=false`.",
        "",
        "## Root saved files",
        "",
        md_table(["Item", "Value"], [
            ["Root STIX", f"`{ROOT_STIX}`"],
            ["Root STIX bundle ID", f"`{root_stix.get('id')}`"],
            ["Root STIX objects", str(dict(root_counts))],
            ["Root STIX incident ticks", str(root_ticks)],
            ["Root STIX incident risks", str(root_risks)],
            ["Root STIX strict stix2 parse",
             f"{'OK' if root_strict[0] else 'FAIL'}: {root_strict[1]}"],
            ["Root STIX allow_custom parse",
             f"{'OK' if root_custom[0] else 'FAIL'}: {root_custom[1]}"],
            ["Root MISP", f"`{ROOT_MISP}`"],
            ["Root MISP attributes", str(root_misp_count)],
            ["Root MISP date/timestamp",
             f"{root_misp_date} / {root_misp_ts}"],
        ]),
        "",
        "## Current regenerated files",
        "",
        md_table(["Item", "Value"], [
            ["Current STIX", f"`{CURRENT_STIX}`"],
            ["Current STIX bundle ID", f"`{current_stix.get('id')}`"],
            ["Current STIX objects", str(dict(cur_counts))],
            ["Current STIX incident ticks", str(cur_ticks)],
            ["Current STIX incident risks", str(cur_risks)],
            ["Current STIX strict stix2 parse",
             f"{'OK' if cur_strict[0] else 'FAIL'}: {cur_strict[1]}"],
            ["Current STIX allow_custom parse",
             f"{'OK' if cur_custom[0] else 'FAIL'}: {cur_custom[1]}"],
            ["Current MISP", f"`{CURRENT_MISP}`"],
            ["Current MISP attributes", str(cur_misp_count)],
            ["Current MISP date/timestamp",
             f"{cur_misp_date} / {cur_misp_ts}"],
        ]),
        "",
        "The root files are stale relative to `results/ara_actions.json`. The "
        "root STIX bundle uses UUIDv5 IDs, a bundle-level `spec_version`, and "
        "custom `x_smartgrid_*` properties. The first strict parse error is "
        "the UUIDv5 bundle ID. A diagnostic copy with UUIDv4 IDs, no bundle "
        "`spec_version`, and `allow_custom=True` parses successfully: "
        f"{'OK' if sanitized_custom[0] else 'FAIL'} "
        f"{sanitized_custom[1]}. The current exporter now emits UUIDv4-shaped "
        "deterministic IDs and no bundle-level `spec_version`; strict parsing "
        "still requires `allow_custom=True` because of the `x_smartgrid_*` "
        "properties.",
        "",
        "## Provenance",
        "",
        md_table(["Field", "Source"], provenance),
        "",
        "## Placeholders and fallbacks",
        "",
        "- `substation` falls back to `UNKNOWN`.",
        "- `from_state` and `to_state` fall back to `unknown`.",
        "- `reason` falls back to a generated transition description.",
        "- `created`/`modified` fall back to export time if the ARA timestamp "
        "is missing or unparseable.",
        "- `confidence` is omitted if not numeric or outside `[0, 1]`.",
        "- `x_smartgrid_risk` is omitted if not numeric.",
        "- `external_id` is a locally constructed `tick-<tick>-<substation>` "
        "label, not an external feed identifier.",
        "- MISP date/timestamp fall back to export time if no action "
        "timestamps are parseable.",
        "",
        "## Example objects",
        "",
        "### Root STIX identity",
        "",
        "```json",
        json.dumps(identity, indent=2),
        "```",
        "",
        "### Root STIX incident",
        "",
        "```json",
        json.dumps(incident, indent=2),
        "```",
        "",
        "### Root MISP event metadata",
        "",
        "```json",
        json.dumps({
            key: root_misp.get("Event", {}).get(key)
            for key in (
                "uuid", "info", "date", "timestamp", "threat_level_id",
                "analysis", "distribution", "published", "publish_timestamp",
            )
        }, indent=2),
        "```",
        "",
        f"Root MISP attributes: {len(root_attr)}",
        "",
    ]
    if root_attr:
        lines.extend([
            "### Root MISP attribute",
            "",
            "```json",
            json.dumps(root_attr[0], indent=2),
            "```",
            "",
        ])
    if cur_attr:
        lines.extend([
            "### Current MISP attribute",
            "",
            "```json",
            json.dumps(cur_attr[0], indent=2),
            "```",
            "",
        ])
    with open(CHECK_MD, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print()
    print(f"check report -> {CHECK_MD}")


if __name__ == "__main__":
    main()
