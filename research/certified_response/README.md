# Certified response gate: feasibility prototype

Checks whether a grid action (opening one line) stays safe when up to `f` of 10 substation domains lie on all their meters.
`gate.py` holds the gate and the attacker, `grid.py` the DC model and domain split, `run.py` the experiments.

    pip install numpy scipy networkx pytest
    python run.py release case39 0.3 16 2 --causal   # case, schedule band, operating points, f
    python run.py veto case39 0.15 4 1 --causal
    python -m pytest test_gate.py

With `--causal` the gate certifies that the action causes no overload, which is the definition used in
`paper/security_analysis.tex`. Without it, the gate also blocks when a line it cannot see might already be overloaded.
`--trusted N` marks N meters as impossible to alter. With `--causal` on the 39-bus case, 6 of them barely helped (417 to 419 of 522).

Fields in `results/*.json` (`total` sums the operating points, `worst_loading` is a maximum):

| Field | Meaning |
|---|---|
| `gate_safe`, `base_safe`, `base10_safe` | Safe actions released with no attack: the gate, the plain check, the check with a 10% margin |
| `gate_unsafe` | Unsafe actions the gate released with no attack |
| `spoof_base`, `spoof_base5`, `spoof_base10` | Unsafe actions the attacker got released through the check with a 0, 5 or 10% margin, where the attacker knows the margin |
| `spoof_gate` | Attacks counted in `spoof_base` that also passed the gate |
| `vetoed`, `vetoed_in_2` | Certified actions one lying domain blocked, and how many of them held a 2-domain certificate |

Limits: DC power flow, line openings only, synthetic operating points, true injections always inside the schedule band,
normal ratings used as limits, and lines the source case leaves unrated (133 of 210 in the 89-bus case) are not checked.

Grid cases come from [MATPOWER](https://github.com/MATPOWER/matpower/tree/master/data). `case89pegase` is CC BY 4.0;
its header lists the papers to cite.
