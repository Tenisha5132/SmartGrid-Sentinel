"""Compares this run with the numbers in the paper draft (paper_numbers.json)."""
import json
import sys

from certgrid.paths import RESULTS, ROOT
from summary import summary

new, old = summary(), json.loads((ROOT / "paper_numbers.json").read_text())
(RESULTS / "summary.json").write_text(json.dumps(new, indent=1))
same, diff, missing = 0, [], [t for t in old if t not in new]
for t in new:
    for k, v in new[t].items():
        w = old.get(t, {}).get(k)
        if w is not None and abs(v - w) < 5e-4:
            same += 1
        else:
            diff.append(f"  {t} | {k}: draft {w}, this run {v}")
print(f"{same} numbers are the same as in the draft, {len(diff)} differ.")
print("\n".join(diff))
if missing:
    print("Not run yet:", ", ".join(missing))
