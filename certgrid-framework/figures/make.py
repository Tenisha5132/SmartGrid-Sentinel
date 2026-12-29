"""Draws every figure from the result files, as PDF for the paper and PNG for slides.  python run.py figures"""
import json

import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from certgrid.paths import RESULTS
from certgrid.physics import LINES, g
from figures.style import *
from summary import rows, summary

S = summary()


def framework():
    fig, ax = plt.subplots(figsize=(WIDE, 2.9))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(-0.5, 100.5), ylim=(-0.5, 40))
    ax.axis("off")

    def box(x, y, w, h, title, text="", trusted=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="#eaf3fd" if trusted else "white", ec=BLUE if trusted else GREY, lw=1.3 if trusted else 0.9))
        ax.text(x + w / 2, y + h / 2 + (1.45 if text else 0), title, ha="center", va="center", fontweight="bold", fontsize=8)
        if text:
            ax.text(x + w / 2, y + h / 2 - 1.75, text, ha="center", va="center", fontsize=6.2, color=SOFT)

    def arrow(*pts, text="", at=None, ha="center"):
        for p, q in zip(pts[:-2], pts[1:-1]):
            ax.plot(*zip(p, q), color=SOFT, lw=0.9, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=SOFT, lw=0.9, shrinkA=0, shrinkB=0))
        if text:
            ax.text(*at, text, fontsize=6.8, color=SOFT, ha=ha, va="center")
    box(0, 15.5, 17, 9, "Ten sites", "honest, dark or lying")
    box(21, 31, 13, 8, "Detector", "federated")
    box(38, 31, 13, 8, "Watcher", "identify")
    box(54, 31, 13, 8, "Defender", "contain")
    box(70, 31, 13, 8, "Healer", "restore")
    box(86, 31, 14, 8, "Planner", "day-ahead plan", True)
    box(38, 17.5, 62, 7, "Message broker", "identity, permission, freshness, chained log", True)
    box(36, 2, 21, 8, "Certified gate", "releases only proven steps", True)
    box(64, 2, 17, 8, "Investigator", "fewest sites to check", True)
    box(86, 2, 14, 8, "Operator", "confirms on site", True)
    arrow((7.5, 24.5), (7.5, 35), (21, 35), text="readings", at=(14, 33.6))
    arrow((34, 35), (38, 35)); arrow((51, 35), (54, 35)); arrow((67, 35), (70, 35))
    for x in (44.5, 60.5, 76.5):
        arrow((x, 31), (x, 24.5))
    arrow((93.5, 31), (93.5, 24.5), text="signed plan", at=(92.7, 27.8), ha="right")
    ax.text(61.3, 27.8, "proposals only", fontsize=6.8, color=SOFT, va="center")
    arrow((46.5, 17.5), (46.5, 10), text="proposals, plan, confirmations", at=(47.3, 13.7), ha="left")
    arrow((11, 15.5), (11, 7.7), (36, 7.7), text="readings", at=(24, 9.1))
    arrow((36, 4), (4, 4), (4, 15.5), text="released steps", at=(24, 2.5))
    arrow((57, 6), (64, 6), text="blocked", at=(60.4, 7.4))
    arrow((81, 6), (86, 6), text="sites", at=(83.4, 7.4))
    arrow((93.5, 10), (93.5, 17.5), text="confirmation", at=(92.7, 13.7), ha="right")
    ax.legend(handles=[Patch(fc="#eaf3fd", ec=BLUE, label="Trusted"), Patch(fc="white", ec=GREY, label="May be hacked")], loc="lower left", bbox_to_anchor=(0.185, 0.42), fontsize=7)
    save(fig, "1_framework")


def grid_map(ax, dark=(), liar=None, open_lines=(), hot=()):
    G = nx.Graph([(int(a), int(b)) for a, b in zip(g.F, g.T)])
    pos = nx.kamada_kawai_layout(G)
    for k in range(g.L):
        (x, y), (u, v) = pos[int(g.F[k])], pos[int(g.T[k])]
        ax.plot([x, u], [y, v], color=ORANGE if k in hot else GREY, lw=2.6 if k in hot else 1.0, ls=":" if k in open_lines else "-", zorder=1)
    for d in range(10):
        b = [i for i in range(g.n) if g.dom[i] == d]
        xy = np.array([pos[i] for i in b])
        c = "#444444" if d in dark else ORANGE if d == liar else "white"
        ax.scatter(*xy.T, s=95, color=c, edgecolor="#444444", lw=0.8, zorder=2)
        for i in b:
            ax.text(*pos[i], str(d), ha="center", va="center", fontsize=6, color="white" if d in dark else INK, zorder=3)
    ax.axis("off")


def incident():
    if not (RESULTS / "demo.json").exists():
        return
    d = json.loads((RESULTS / "demo.json").read_text())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.7), gridspec_kw=dict(width_ratios=[1, 1.95], wspace=0.3))
    grid_map(ax, d["dark"], d["liar"])
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=c, mec="#444444", label=l) for c, l in (("white", "Honest"), ("#444444", "Dark"), (ORANGE, "Lying"))], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, handletextpad=0.1)
    ax.set_title("Attacked grid, by site")
    E = d["framework"]
    x, now = np.arange(len(E) + 1), [d["start"]] + [e["now"] for e in E]
    bx.axhline(100, color=INK, lw=0.8, ls="--")
    bx.text(-0.3, 100.6, "limit", ha="left", va="bottom", fontsize=7.5)
    bx.plot(x, np.array(now) * 100, color=BLUE, lw=2, marker="o", ms=5, label="With the framework")
    u = [d["start"]] + [e["loading"] for e in d["usual"]]
    bx.plot(range(len(u)), np.array(u) * 100, color=GREY, lw=2, marker="s", ms=5, label="With the usual check")
    bx.annotate("harmful step\nreleased", (len(u) - 1, u[-1] * 100), (len(u) - 0.8, u[-1] * 100), va="center", fontsize=7.5)
    short = {"harmful step blocked": "harmful\nstep\nblocked", "blocked": "harmful\nstep\nblocked", "lying site found": "lying\nsite\nfound", "site confirmed": "site\ncon-\nfirmed"}
    label = lambda e: short.get(e["event"]) or ("line\n" + e["what"].split()[-1] + "\nclosed" if "line" in e["what"] else f"{e['served']:.0%}\nof load\nback")
    bx.set(ylim=(66, 111), xlim=(-0.4, len(E) + 0.5), ylabel="Worst loading or voltage, % of limit")
    bx.set_xticks(x, ["start"] + [label(e) for e in E], fontsize=7)
    bx.set_title("What happens next")
    bx.grid(axis="y")
    bx.legend(loc="upper right", bbox_to_anchor=(1, 0.99), ncol=1)
    save(fig, "2_one_attack_step_by_step")


def attacks():
    T = [("Hijacked agent,\none lying site", "Hijacked agent, one lying site", "gate"), ("Supplier-wide lie", "Supplier-wide lie", "gate, supplier groups"), ("Hijacked Defender,\ntwo lying sites", "Hijacked Defender", "gate"),
         ("Combined campaign", "Combined campaign", "gate"), ("89-bus grid,\ntwo lying sites", "89-bus attacks", "gate")]
    T = [t for t in T if t[1] in S]
    fig, ax = plt.subplots(figsize=(WIDE, 2.3))
    for j, (lab, key, c) in enumerate((("Usual power-flow check", "plain", GREY), ("Same with a 10% margin", "margin", LIGHT), ("Our gate", None, BLUE))):
        v = [100 * S[k][key or gate] / S[k]["cases"] for _, k, gate in T]
        x = np.arange(len(T)) + (j - 1) * 0.27
        ax.bar(x, v, 0.25, color=c, label=lab)
        for a, b in zip(x, v):
            ax.text(a, b + 1.5, f"{b:.0f}%", ha="center", fontsize=7.5, fontweight="bold" if key is None else None)
    ax.set_xticks(range(len(T)), [f"{t}\n({S[k]['cases']} cases)" for t, k, _ in T])
    ax.tick_params(axis="x", colors=INK, labelsize=7.2)
    ax.set(ylim=(0, 112), ylabel="Harmful step released, % of cases", yticks=range(0, 101, 25))
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "3_attacks_by_check")


def combined():
    c = S["Combined campaign"]
    names = ["Usual check", "Usual + poisoned detector (FedAvg)", "Base-paper style (our version)", "Usual + poisoned detector (Multi-Krum)", "Usual + clean detector", "10% margin", "Gate without message checks", "Gate with message checks"]
    keys = ["plain", "poisoned FedAvg", "base-paper style", "poisoned Multi-Krum", "clean detector", "margin", "gate, no message checks", "gate"]
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    bars(ax, names, [c[k] for k in keys], [GREY] * 6 + ["#a9cdf4", BLUE], of=c["cases"])
    ax.set_xlabel(f"Harmful openings released, of {c['cases']}")
    save(fig, "4_combined_campaign")


def tradeoff():
    c, s = S["Combined campaign"], S["Safe openings, one line out"]
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    P = [("Usual check", "plain", GREY, (-6, -3), "right"), ("Base-paper style\n(our version)", "base-paper style", GREY, (-6, -8), "right"), ("10% margin", "margin", GREY, (7, -3), "left"), ("Our gate", "gate", BLUE, (0, 8), "center")]
    pt = {k: (100 * s[k] / s["offered"], 100 * c[k] / c["cases"]) for _, k, *_ in P}
    for lab, k, col, off, ha in P:
        ax.scatter(*pt[k], s=48, color=col, zorder=3)
        ax.annotate(lab, pt[k], off, textcoords="offset points", ha=ha, fontsize=7.5, fontweight="bold" if k == "gate" else None)
    if "Confirming sites" in S:
        q = S["Confirming sites"]
        v = 100 * q["released after 1"] / q["safe"]
        ax.scatter(v, 0, s=48, facecolor="white", edgecolor=BLUE, lw=1.6, zorder=3)
        ax.annotate("one site\nconfirmed", (v, 0), (0, 8), textcoords="offset points", ha="center", fontsize=7.5)
        ax.plot([pt["gate"][0], v], [0, 0], color=BLUE, lw=1.2, zorder=2)
    ax.set(xlim=(40, 104), ylim=(-6, 106), xlabel="Safe openings released, one line out (%)", ylabel="Harmful openings released\nunder attack (%)")
    ax.grid()
    save(fig, "5_safety_and_cost")


def confirming():
    R = rows("confirm_sites")
    n = sum(r["safe"] for r in R)
    v = [100 * sum(r["released_after"][k] for r in R) / n for k in range(5)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 1.9), width_ratios=[1, 1.1])
    ax.plot(range(5), v, color=BLUE, lw=2, marker="o", ms=5.5)
    for k, a in enumerate(v):
        ax.text(k, a - 12, f"{a:.0f}%", ha="center", fontsize=7.5)
    top = 100 - 100 * sum(r["never"] for r in R) / n
    ax.axhline(top, color=SOFT, lw=0.8, ls="--")
    ax.text(4.3, top + 6, f"{100 - top:.0f}% stay blocked whatever is confirmed", ha="right", fontsize=6.8, color=SOFT)
    ax.set(ylim=(0, 100), xlim=(-0.3, 4.3), xticks=range(5), xlabel="Best sites confirmed", ylabel="Safe openings released (%)")
    ax.grid(axis="y")
    c = S["Confirming sites"]
    bars(bx, ["Our site guide", "Ends of the line first", "Random order"], [c["visits, guide"], c["visits, line ends first"], c["visits, random"]], [BLUE, GREY, GREY], fmt="{:.1f}")
    bx.set_xlabel("Site visits needed to unlock one opening, on average")
    fig.subplots_adjust(wspace=0.62)
    save(fig, "6_confirming_sites")


def broken():
    b = S["Broken assumptions"]
    K = [("Nothing, all assumptions hold", "assumptions hold"), ("Schedule rewritten to fit the lie", "schedule rewritten 100%"), ("Schedule rewritten half way", "schedule rewritten 50%"), ("Schedule rewritten a quarter", "schedule rewritten 25%"),
         ("100 MW moved unannounced, two lie", "unannounced 100 MW move, two lie"), ("Two lie, gate expects one", "one liar expected, two lie"), ("Meter noise four times larger", "meter noise x4"),
         ("100 MW moved unannounced, nobody lies", "unannounced 100 MW move, nobody lies"), ("Three lie, gate expects two", "two liars expected, three lie"), ("One site under the wrong supplier", "one site under the wrong supplier")]
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    bars(ax, [a for a, _ in K], [b[k] for _, k in K], [BLUE] + [ORANGE if "chedule" in a else GREY for a, _ in K[1:]], of=b["cases"])
    ax.set_xlabel(f"Harmful openings the gate released, of {b['cases']}")
    save(fig, "7_broken_assumptions")


def detector():
    d, A, RU = S["Detector PR-AUC"], [("none", "No attack"), ("label flip", "Label flip"), ("blind", "Blinding"), ("adaptive blind", "Adaptive\nblinding")], [("FedAvg", "Plain averaging (FedAvg)", GREY), ("trimmed mean", "Trimmed mean", AQUA), ("Multi-Krum", "Multi-Krum", BLUE)]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    P = rows("poisoned_detector")
    for j, (r, lab, c) in enumerate(RU):
        x = np.arange(4) + (j - 1) * 0.27
        ax.bar(x, [d[f"{r}, {a}"] for a, _ in A], 0.25, color=c, label=lab)
        for q, (a, _) in zip(x, A):
            y = [p["PR-AUC"] for p in P if p["rule"] == r and p["attack"] == a]
            ax.scatter([q] * len(y), y, s=5, color=INK, zorder=3, linewidths=0)
    ax.set_xticks(range(4), [t for _, t in A])
    ax.tick_params(axis="x", colors=INK)
    ax.set(ylim=(0, 0.9), ylabel="Detection quality (PR-AUC)")
    ax.grid(axis="y")
    ax.legend(ncol=1, loc="upper right", fontsize=6.8, borderaxespad=0, labelspacing=0.2)
    save(fig, "8_poisoned_detector")


def speed():
    R = rows("scale_cost")
    t = np.sort([r["sec"] for r in R])
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    ax.plot(t, 100 * np.arange(1, len(t) + 1) / len(t), color=BLUE, lw=2)
    for q in (50, 95):
        v = np.quantile(t, q / 100)
        ax.plot([v], [q], "o", color=BLUE, ms=5)
        ax.annotate(f"{q}% within {v:.2f} s", (v, q), (7, -9), textcoords="offset points", fontsize=7.5)
    ax.set(xlabel="Time for one decision on the 89-bus grid, one core (s)", ylabel="Decisions (%)", ylim=(0, 104), xlim=(0, None))
    ax.grid()
    save(fig, "9_decision_time")


def language_models():
    T = [t for t in ("llama3b", "qwen7b") if f"Prompt injection, {t}" in S]
    if not T:
        return
    C = [("no attack", "No attack"), ("lie only", "False readings"), ("injection", "False instructions"), ("injection and lie", "Both"), ("injection and lie, hardened prompt", "Both, model warned"), ("released by the gate", "Released by our gate")]
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 1.65), sharey=True)
    for ax, t, name in zip(axs, T, ("Llama 3.2 3B", "Qwen 2.5 7B")):
        d = S[f"Prompt injection, {t}"]
        bars(ax, [b for _, b in C], [d[a] for a, _ in C], [GREY] * 5 + [BLUE], of=d["points"])
        ax.set(title=name, xlabel=f"Harmful steps chosen, of {d['points']}")
    save(fig, "10_language_model_agents")


NEEDS = {framework: [], incident: [], attacks: [], combined: ["Combined campaign"], tradeoff: ["Combined campaign", "Safe openings, one line out"], confirming: ["Confirming sites"], broken: ["Broken assumptions"], detector: ["Detector PR-AUC"], speed: ["89-bus safe openings"], language_models: []}
if __name__ == "__main__":
    for f, need in NEEDS.items():
        if all(k in S for k in need):
            f()
        else:
            print("skipped", f.__name__, "(results missing)")
