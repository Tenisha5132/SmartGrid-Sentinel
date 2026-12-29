"""Where things live. Set CERTGRID_RESULTS to write results somewhere else, and CERTGRID_CASE=89 for the 89-bus grid."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASE = os.environ.get("CERTGRID_CASE", "39")
CASES = ROOT / "cases"
DATA = ROOT / "data" / CASE
CACHE = ROOT / "cache" / CASE
RESULTS = Path(os.environ.get("CERTGRID_RESULTS", ROOT / "results"))
SETTINGS = {"39": dict(file="case39.m", loss=1.008, setpoint=0.0),
            # setpoints lowered, or the light-load hours exceed the 1.10 voltage limit
            "89": dict(file="case89pegase.m", loss=1.024, setpoint=-0.02)}[CASE]


def count(name, seed):
    """How many cases an experiment runs for this seed. CERTGRID_QUICK=1 runs two of each."""
    k = json.loads((ROOT / "config.json").read_text())["cases"][name][seed]
    return min(k, 2) if os.environ.get("CERTGRID_QUICK") else k


def save(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, default=lambda v: v.item()))


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())
