"""The federated detector under three poisoning attacks.  python -m experiments.poisoned_detector SEED"""
import sys
import time

from certgrid.federated import *
from certgrid.paths import CACHE, save

if __name__ == "__main__":
    seed = int(sys.argv[1])
    D = dict(np.load(CACHE / f"feat_{seed}.npz"))
    out, bad = [], (5, 8)
    jobs = [(rule, "none", 0) for rule in ("FedAvg", "trimmed mean", "Multi-Krum")]
    jobs += [(rule, a, 2) for a in ("label flip", "blind", "adaptive blind") for rule in ("FedAvg", "trimmed mean", "Multi-Krum")]
    for rule, attack, m in jobs:
        t = time.time()
        w = train(D, seed, rule, attack, bad if m else (), 2)
        r = evaluate(w, D, bad)
        out.append(dict(seed=seed, rule=rule, attack=attack, **r))
        print(seed, rule, "|", attack, "|", {k: (round(v, 3) if isinstance(v, float) else f"{v[0]}/{v[1]}") for k, v in r.items()}, f"{time.time()-t:.0f}s", flush=True)
    save(f"poisoned_detector_{seed}", out)
