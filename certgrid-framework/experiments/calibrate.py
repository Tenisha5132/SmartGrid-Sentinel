"""Measures the error limits for the full grid and for every single line out.  python -m experiments.calibrate SEED"""
import sys

from certgrid.containment import *

seed = int(sys.argv[1])
D = load_data(seed)
sc = Containment(D, seed, int(D["test"][0]))
for k in [None] + [a[1] for a in OPEN if SETTINGS["file"] == "case39.m"]:       # on the 89-bus grid, line-out limits are measured where needed
    s = (frozenset() if k is None else frozenset({k}), frozenset())
    if connected(s[0]):
        kept = (CACHE / f"{seed}_{'' if k is None else k}.pkl").exists()
        try:
            sc.limits(s)
            if kept:                    # draw the same numbers as a fresh run would, so that a stopped run carries on with the same past states
                sc.rng.choice(D["train"], 240, replace=False), [sc.rng.uniform(0.9, 1.1, 240) for _ in sc.blocks]
        except RuntimeError:
            print(seed, k, "no solution for some past state", flush=True)
(CACHE / f"done_{seed}").touch()
