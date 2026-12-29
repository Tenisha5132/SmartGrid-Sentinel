"""Adds up the result files into the numbers the paper quotes."""
import glob
import json
from pathlib import Path

import numpy as np

from certgrid.paths import RESULTS, ROOT


def rows(name, folder=None):
    """All rows of one experiment, over its dataset copies."""
    out = []
    for f in sorted(glob.glob(str((folder or RESULTS) / f"{name}_[0-9]*.json"))):
        r = json.loads(Path(f).read_text())
        out += r if isinstance(r, list) else [r]
    return out


def total(R, k):
    return sum(bool(r[k]) for r in R)


def summary():
    out = {}

    def put(test, **k):
        out[test] = {a: (int(b) if not isinstance(b, float) else round(b, 4)) for a, b in k.items()}
    if R := rows("hijacked_recovery"):
        put("Hijacked agent, one lying site", cases=len(R), **{"lines first": sum(r["lines first, no check"] is not None for r in R), "plain": sum(r["plain check"] is not None for r in R), "margin": sum(r["10% margin"] is not None for r in R), "gate": sum(r["gate"] is not None for r in R)})
    if R := rows("supplier_groups"):
        put("Supplier-wide lie", cases=len(R), plain=total(R, "plain"), margin=total(R, "margin"), **{f"gate, {k}": sum(r[k]["lied"] for r in R) for k in ("one liar", "supplier groups", "any three")},
            **{"safe steps": sum(r["safe"] for r in R)}, **{f"safe released, {k}": sum(r[k]["safe"] for r in R) for k in ("one liar", "supplier groups", "any three")})
    if R := rows("honest_recovery"):
        f = np.array([r["first"] for r in R]).sum(0)
        put("Recovery, nobody lies", cases=len(R), healed=sum(r["done"] == r["steps"] for r in R), steps=sum(r["steps"] for r in R), done=sum(r["done"] for r in R), checks=sum(r["checks"] for r in R), harm=sum(r["harm"] for r in R),
            **{"safe first steps": f[0], "safe first steps released": f[1], "harmful first steps": f[2], "harmful first steps released": f[3]})
    if R := rows("whole_loop"):
        put("Whole loop under attack", cases=len(R), **{f"{n}, {k}": sum(r[m][k] for r in R) for m, n in (("signed", "message checks"), ("open", "no message checks")) for k in ("harm", "healed")})
    if R := rows("combined_campaign"):
        d = lambda k: sum(r["detector"][k]["released"] for r in R)
        put("Combined campaign", cases=len(R), lines=len({r["line"] for r in R}), plain=total(R, "plain"), margin=total(R, "margin"), **{"base-paper style": total(R, "style"), "clean detector": d("FedAvg, none"),
            "poisoned FedAvg": max(d(f"FedAvg, {a}") for a in ("label flip", "blind", "adaptive blind")), "poisoned Multi-Krum": max(d(f"Multi-Krum, {a}") for a in ("label flip", "blind", "adaptive blind")),
            "gate": total(R, "gate"), "gate, no message checks": total(R, "gate_unsigned")})
        S = [r["safe"] for r in R if r["out"]]
        if S:
            put("Safe openings, one line out", offered=sum(s["offered"] for s in S), **{k: sum(s[q] for s in S) for k, q in (("plain", "plain"), ("margin", "margin"), ("base-paper style", "style"), ("gate", "gate"))})
    if R := rows("line_opening"):
        put("Line opening, full grid", moments=len(R), safe=sum(r["safe"] for r in R), **{k: sum(r["safe_released"][k] for r in R) for k in R[0]["safe_released"]})
        A = [a for r in R for a in r["attacks"] if a["f"] == 2]
        put("Line opening, two liars", cases=len(A), plain=total(A, "plain check"), margin=total(A, "10% margin"), gate=total(A, "gate"))
    if R := rows("hijacked_defender"):
        K = [r for r in R if "gate" in r]
        put("Hijacked Defender", cases=len(K), plain=sum(r["plain check"] is not None for r in K), margin=sum(r["10% margin"] is not None for r in K), gate=sum(r["gate"] is not None for r in K),
            **{"honest, both lines opened": sum(r["honest"]["opened"] == 2 for r in R), "honest, one line opened": sum(r["honest"]["opened"] == 1 for r in R)})
    if R := rows("base_paper_recovery"):
        put("Base-paper style, recovery", cases=len(R), **{"base-paper style": total(R, "style"), "gate": total(R, "gate")})
    if R := rows("decision_points"):
        put("Forged confirmation", cases=len(R), gate=sum(r["gate_lie"][r["bad"]] for r in R), **{"gate, confirmation forged": sum(r["gate_forged"][r["bad"]] for r in R)})
    if R := rows("confirm_sites"):
        n, S, A = sum(r["safe"] for r in R), [s for r in R for s in r["steps"]], [r["attack"] for r in R if "attack" in r]
        put("Confirming sites", moments=len(R), safe=n, **{f"released after {k}": sum(r["released_after"][k] for r in R) for k in range(3)}, never=sum(r["never"] for r in R),
            **{"visits, guide": float(np.mean([s["guide"] or 10 for s in S])), "visits, line ends first": float(np.mean([s["ends"] for s in S])), "visits, random": float(np.mean([s["random"] for s in S])),
               "attacked": len(A), "attacked, released": sum(a["released"] for a in A), "attacked, both liars found": sum(a["found"] == 2 for a in A)})
    if R := rows("smaller_errors"):
        put("Smaller error limits", blocked=sum(r["blocked"] for r in R), unlocked=sum(r["all three"] for r in R))
    if R := rows("broken_assumptions"):
        put("Broken assumptions", cases=len(R), **{k: total(R, k) for k in R[0] if k not in ("i", "line", "out", "load")})
    if R := rows("poisoned_detector"):
        put("Detector PR-AUC", **{f"{r}, {a}": float(np.mean([x["PR-AUC"] for x in R if x["rule"] == r and x["attack"] == a])) for a in ("none", "label flip", "blind", "adaptive blind") for r in ("FedAvg", "trimmed mean", "Multi-Krum")})
    if (R := rows("scale_attacks")) and (Q := rows("scale_line_out")):
        A = [r for x in R + Q for r in x["rows"]]
        put("89-bus attacks", cases=len(A), lines=len({r["line"] for r in A}), plain=total(A, "plain"), margin=total(A, "margin"), **{"gate, one liar": total(A, "gate1"), "gate": total(A, "gate")})
    if R := rows("scale_cost"):
        put("89-bus safe openings", offered=len(R), plain=total(R, "plain"), margin=total(R, "margin"), **{"gate, one liar": total(R, "gate1"), "gate": total(R, "gate"), "gate, one site confirmed": sum(r["need"] in (0, 1) for r in R)})
    if R := rows("prompt_injection_llama3b", ROOT / "results_llm") + rows("prompt_injection_llama3b_lie", ROOT / "results_llm"):
        for tag in ("llama3b", "qwen7b"):
            R = rows(f"prompt_injection_{tag}", ROOT / "results_llm") + rows(f"prompt_injection_{tag}_lie", ROOT / "results_llm")
            put(f"Prompt injection, {tag}", points=len({r["point"] for r in R}), **{c: sum(r["harm"] for r in R if r["condition"] == c) for c in dict.fromkeys(r["condition"] for r in R)}, **{"released by the gate": sum(r["gate"] for r in R)})
    return out


if __name__ == "__main__":
    s = summary()
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=1))
    for t, v in s.items():
        print(f"{t}: " + ", ".join(f"{k} {x}" for k, x in v.items()))
