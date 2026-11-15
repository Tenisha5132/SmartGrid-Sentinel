# STIX/MISP check

This is **not a live threat feed**. Every object is generated from the local ARA simulation output in `results/ara_actions.json`; there is no external intelligence, network ingestion, or new detection inference. MISP attributes use `to_ids=false`.

## Root saved files

| Item | Value |
|---|---|
| Root STIX | `/home/teni/SmartGrid-Sentinel/results/stix_bundle.json` |
| Root STIX bundle ID | `bundle--207187b5-bcc2-5a67-ba75-92f24f76799b` |
| Root STIX objects | {'identity': 1, 'course-of-action': 2, 'incident': 3, 'relationship': 3} |
| Root STIX incident ticks | [1] |
| Root STIX incident risks | [0.6556688547134399, 0.6556688547134399, 0.6556688547134399] |
| Root STIX strict stix2 parse | FAIL: InvalidValueError: Invalid value for Bundle 'id': not a valid STIX identifier, must match <object-type>--<UUID>: bundle--207187b5-bcc2-5a67-ba75-92f24f76799b |
| Root STIX allow_custom parse | FAIL: InvalidValueError: Invalid value for Bundle 'id': not a valid STIX identifier, must match <object-type>--<UUID>: bundle--207187b5-bcc2-5a67-ba75-92f24f76799b |
| Root MISP | `/home/teni/SmartGrid-Sentinel/results/misp_event.json` |
| Root MISP attributes | 3 |
| Root MISP date/timestamp | 2026-11-14 / 1794691927 |

## Current regenerated files

| Item | Value |
|---|---|
| Current STIX | `/home/teni/SmartGrid-Sentinel/results/paper/stix_bundle_current.json` |
| Current STIX bundle ID | `bundle--0f7d9851-7f20-46c6-b39a-c942f2a6edc7` |
| Current STIX objects | {'identity': 1, 'course-of-action': 2, 'incident': 17, 'relationship': 17} |
| Current STIX incident ticks | [1, 5, 6, 8, 11, 12, 13, 15, 18, 19, 25, 28] |
| Current STIX incident risks | [0.8375629782676697, 0.999976396560669, 0.39535588026046753, 0.3270152807235718, 0.6283928155899048, 1.0, 0.35833579301834106, 0.9999175071716309, 0.2945842742919922] |
| Current STIX strict stix2 parse | FAIL: InvalidValueError: Invalid value for Bundle 'objects': Unexpected properties for Identity: (x_smartgrid_export). |
| Current STIX allow_custom parse | OK: OK |
| Current MISP | `/home/teni/SmartGrid-Sentinel/results/paper/misp_event_current.json` |
| Current MISP attributes | 17 |
| Current MISP date/timestamp | 2026-11-15 / 1794721834 |

The root files are stale relative to `results/ara_actions.json`. The root STIX bundle uses UUIDv5 IDs, a bundle-level `spec_version`, and custom `x_smartgrid_*` properties. The first strict parse error is the UUIDv5 bundle ID. A diagnostic copy with UUIDv4 IDs, no bundle `spec_version`, and `allow_custom=True` parses successfully: OK OK. The current exporter now emits UUIDv4-shaped deterministic IDs and no bundle-level `spec_version`; strict parsing still requires `allow_custom=True` because of the `x_smartgrid_*` properties.

## Provenance

| Field | Source |
|---|---|
| STIX identity name/description/class | Static export metadata |
| STIX course-of-action names/descriptions | Static export metadata |
| STIX domain-object spec_version | Static (2.1) |
| STIX incident created/modified | ARA action timestamp; export time if missing |
| STIX incident name/description | ARA substation, tick, from_state, to_state, reason |
| STIX incident labels | Static labels plus ARA to_state |
| STIX external_references.external_id | Constructed from ARA tick and substation; not an external feed ID |
| STIX x_smartgrid_* properties | ARA action fields; UNKNOWN/unknown fallbacks if missing |
| STIX confidence | ARA evidence.confidence scaled to 0-100; omitted if not numeric or outside [0,1] |
| STIX relationship | Static related-to pattern; refs derived from incident and COA |
| STIX IDs and bundle ID | Deterministic UUIDv4-shaped IDs from a local namespace; not external identifiers |
| MISP event info | Static title |
| MISP event date/timestamp | Derived from min/max ARA action timestamps; export time if none |
| MISP event threat_level_id/analysis/distribution/published | Static defaults: 3 / 2 / 0 / false |
| MISP attribute uuid/timestamp/value/comment | Derived from ARA action; uuid is deterministic and local |
| MISP attribute type/category/to_ids/distribution | Static defaults: text / Other / false / 0 |
| MISP tags | Static tags plus ARA to_state |

## Placeholders and fallbacks

- `substation` falls back to `UNKNOWN`.
- `from_state` and `to_state` fall back to `unknown`.
- `reason` falls back to a generated transition description.
- `created`/`modified` fall back to export time if the ARA timestamp is missing or unparseable.
- `confidence` is omitted if not numeric or outside `[0, 1]`.
- `x_smartgrid_risk` is omitted if not numeric.
- `external_id` is a locally constructed `tick-<tick>-<substation>` label, not an external feed identifier.
- MISP date/timestamp fall back to export time if no action timestamps are parseable.

## Example objects

### Root STIX identity

```json
{
  "type": "identity",
  "spec_version": "2.1",
  "id": "identity--899b7c56-a35f-5ae0-af08-d5e91582627f",
  "created": "2026-11-14T21:32:12.401109Z",
  "modified": "2026-11-14T21:32:12.401109Z",
  "name": "SmartGrid Sentinel Autonomous Response Agent",
  "identity_class": "system",
  "description": "Deterministic rule-based response agent that isolates and restores smart-grid substations in response to Digital Twin risk alerts.",
  "x_smartgrid_export": "ara/stix_export.py"
}
```

### Root STIX incident

```json
{
  "type": "incident",
  "spec_version": "2.1",
  "id": "incident--6a6c7b08-0b87-5db0-a59c-a77aef0295fd",
  "created": "2026-11-14T21:32:07.567017Z",
  "modified": "2026-11-14T21:32:07.567017Z",
  "created_by_ref": "identity--899b7c56-a35f-5ae0-af08-d5e91582627f",
  "name": "SUB-A normal -> isolated at tick 1",
  "description": "risk 0.656 exceeded threshold 0.577",
  "labels": [
    "smartgrid",
    "ics",
    "autonomous-response",
    "isolated"
  ],
  "external_references": [
    {
      "source_name": "smartgrid-sentinel-ara",
      "external_id": "tick-1-SUB-A"
    }
  ],
  "x_smartgrid_substation": "SUB-A",
  "x_smartgrid_tick": 1,
  "x_smartgrid_from_state": "normal",
  "x_smartgrid_to_state": "isolated",
  "x_smartgrid_reason": "risk 0.656 exceeded threshold 0.577",
  "x_smartgrid_evidence": {
    "predicted_class": "Attack",
    "confidence": 0.6556688547134399,
    "risk": 0.6556688547134399
  },
  "confidence": 66,
  "x_smartgrid_risk": 0.6556688547134399
}
```

### Root MISP event metadata

```json
{
  "uuid": "d4106976-566d-5e17-a6bb-8deb30174ec4",
  "info": "SmartGrid Sentinel Autonomous Response Agent actions",
  "date": "2026-11-14",
  "timestamp": "1794691927",
  "threat_level_id": "3",
  "analysis": "2",
  "distribution": "0",
  "published": false,
  "publish_timestamp": "0"
}
```

Root MISP attributes: 3

### Root MISP attribute

```json
{
  "uuid": "9504ed5b-e4c6-5517-9622-036735370999",
  "type": "text",
  "category": "Other",
  "to_ids": false,
  "distribution": "0",
  "timestamp": "1794691927",
  "value": "SUB-A normal->isolated at tick 1",
  "comment": "risk 0.656 exceeded threshold 0.577 | evidence={\"confidence\": 0.6556688547134399, \"predicted_class\": \"Attack\", \"risk\": 0.6556688547134399}",
  "Tag": [
    {
      "name": "smartgrid-sentinel"
    },
    {
      "name": "sgs-action-isolated"
    }
  ]
}
```

### Current MISP attribute

```json
{
  "uuid": "83f23768-1752-4ec2-ab45-b2aa2456168e",
  "type": "text",
  "category": "Other",
  "to_ids": false,
  "distribution": "0",
  "timestamp": "1794721834",
  "value": "SUB-A normal->isolated at tick 1",
  "comment": "risk 0.838 exceeded threshold 0.081 | evidence={\"confidence\": 0.8375629782676697, \"predicted_class\": \"Attack\", \"risk\": 0.8375629782676697}",
  "Tag": [
    {
      "name": "smartgrid-sentinel"
    },
    {
      "name": "sgs-action-isolated"
    }
  ]
}
```
