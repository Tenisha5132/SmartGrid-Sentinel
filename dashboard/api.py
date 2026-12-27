# =============================================================================
# dashboard/api.py
# FastAPI backend for the SmartGrid Sentinel TypeScript dashboard.
# Serves REAL data from results/ and logs/ directories over HTTP.
# Run: uvicorn dashboard.api:app --reload --port 8000
# =============================================================================

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

app = FastAPI(title="SmartGrid Sentinel API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_log_for_client(log_path: Path):
    """Extract latest accuracy, F1, and timestamp from a client log."""
    if not log_path.exists():
        return {"accuracy": None, "f1": None, "attack_recall": None, "last_seen": None}

    acc = f1 = atk_rec = last_seen = None
    acc_re = re.compile(r"acc=([\d.]+)")
    f1_re = re.compile(r"f1=([\d.]+)")
    rec_re = re.compile(r"atk_rec=([\d.]+)")
    ts_re = re.compile(r"\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z?)\]")

    with open(log_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m_ts = ts_re.search(line)
            m_acc = acc_re.search(line)
            m_f1 = f1_re.search(line)
            m_rec = rec_re.search(line)
            if m_ts:
                last_seen = m_ts.group(1)
            if m_acc:
                acc = float(m_acc.group(1))
            if m_f1:
                f1 = float(m_f1.group(1))
            if m_rec:
                atk_rec = float(m_rec.group(1))

    return {"accuracy": acc, "f1": f1, "attack_recall": atk_rec, "last_seen": last_seen}


@app.get("/api/fl-metrics")
def fl_metrics():
    data = _read_json(RESULTS_DIR / "fl_metrics.json")
    if data is None:
        return {"strategy": "fedavg", "rounds": []}
    return data


@app.get("/api/baseline")
def baseline():
    data = _read_json(RESULTS_DIR / "baseline_metrics.json")
    return data if data is not None else {}


@app.get("/api/twin-events")
def twin_events(limit: int = Query(default=4500, le=10000)):
    data = _read_json(RESULTS_DIR / "twin_events.json")
    if data is None:
        return []
    if isinstance(data, list):
        return data[-limit:]
    for key in ("events", "data", "records"):
        if key in data:
            return data[key][-limit:]
    return []


@app.get("/api/ara-actions")
def ara_actions():
    data = _read_json(RESULTS_DIR / "ara_actions.json")
    return data if isinstance(data, list) else []


@app.get("/api/journal-summary")
def journal_summary():
    data = _read_json(RESULTS_DIR / "journal_experiments.json")
    return data if data is not None else {}


@app.get("/api/node-status")
def node_status():
    nodes = [
        {"id": f"SUB-{i}", "location": f"HAI Client {i}", "type": "ICS Substation", "log": f"client_{i}.log"}
        for i in range(1, 11)
    ]

    now_utc = datetime.now(timezone.utc)
    result = []
    for node in nodes:
        parsed = _parse_log_for_client(LOGS_DIR / node["log"])
        status = "unknown"
        if parsed["last_seen"]:
            try:
                ts_str = parsed["last_seen"].replace("Z", "+00:00")
                last_dt = datetime.fromisoformat(ts_str)
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                age_hours = (now_utc - last_dt).total_seconds() / 3600.0
                status = "online" if age_hours < 24 else "offline"
            except Exception:
                status = "online"

        result.append({
            "id": node["id"],
            "location": node["location"],
            "type": node["type"],
            "status": status,
            "accuracy": parsed["accuracy"],
            "f1": parsed["f1"],
            "attack_recall": parsed["attack_recall"],
            "last_seen": parsed["last_seen"],
        })

    server_log = LOGS_DIR / "server.log"
    fl_rounds_done = 0
    if server_log.exists():
        with open(server_log, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "Round" in line and "aggregation complete" in line.lower():
                    fl_rounds_done += 1

    return {"nodes": result, "fl_rounds_done": fl_rounds_done}


@app.get("/api/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}
