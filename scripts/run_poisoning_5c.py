"""
Five-client poisoning study. SAME validation and test sets as the 3-client benchmark, so
results are directly comparable. Only the TRAINING data is re-partitioned: the training rows
of the three merged clients (A = test1+test2, B = test3, C = test4+test5) are split by their
HAI source file into five clients  test1 | test2 | test3 | test4 | test5.
(test2 and test5 contribute only their earlier part to training; their later parts are the
validation/test blocks, exactly as in the 3-client split.)

Threat model, attacks and defences as in run_poisoning.py, plus 'trimmed' (coordinate-wise
trimmed mean, 1 value trimmed from each side). Malicious clients are drawn at random per seed
(recorded in runs.csv), never hand-picked.

Run from repo root:
  python3 scripts/run_poisoning_5c.py --seeds 42                 # first pass
  python3 scripts/run_poisoning_5c.py --seeds 42 1 2             # more seeds (resumes)
Needs scripts/run_poisoning.py next to it.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_poisoning import aggregate as aggregate3, boost_update, buffer_mask, poison_labels, evaluate_run  # noqa: E402

HAI_DIR = "dataset/hai-21.03"
META = "processed_data/episode_disjoint/split_metadata.json"
OUT_DIR = "results/poisoning_5c"
RUNS_CSV = os.path.join(OUT_DIR, "runs.csv")


def aggregate(defence, w_global, weight_list, counts, is_buf):
    if defence == "trimmed":                       # drop min and max per coordinate, average the rest
        out = []
        for li in range(len(w_global)):
            s = np.sort(np.stack([w[li].astype(np.float64) for w in weight_list]), axis=0)
            out.append(s[1:-1].mean(axis=0).astype(w_global[li].dtype))
        return out
    return aggregate3(defence, w_global, weight_list, counts, is_buf)


def read_hai(path):
    with open(path) as f:
        sep = ";" if f.readline().count(";") > 3 else ","
    return pd.read_csv(path, sep=sep)


def build_clients5(data, meta, CLIENTS):
    """Split each merged client's TRAIN rows by source file; verify alignment with raw labels."""
    out = {}
    for c in CLIENTS:
        info = meta["clients"][c]
        frames = []
        for fn in info["source_files"]:
            d = read_hai(os.path.join(HAI_DIR, fn)); d["source_file"] = fn; frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values(["time", "source_file"], kind="mergesort").reset_index(drop=True)
        tr = data["splits"][c]["train"]
        n_tr = info["splits"]["train"]["rows"]
        assert len(df) == info["rows"] and len(tr["y"]) == n_tr, f"{c}: row count mismatch"
        sf = df["source_file"].values[:n_tr]
        y_raw = (df["attack"].values[:n_tr] > 0).astype(int)
        assert (y_raw == tr["y"]).all(), f"{c}: train labels do not match raw labels"
        for fn in info["source_files"]:
            m = sf == fn
            if m.sum():
                out[fn.replace(".csv", "")] = {"X": tr["X"][m], "y": tr["y"][m]}
    return out


def train_5c(train_sets, rounds, local_epochs, seed, malicious, attack, defence, gamma, R):
    names = list(train_sets)
    R["set_global_seed"](seed)
    clients, y_used = {}, {}
    for c in names:
        y = train_sets[c]["y"]
        y_used[c] = poison_labels(y, attack) if c in malicious else y
        cw = R["compute_class_weights"](y_used[c], 1.0)
        clients[c] = R["SmartGridModelWrapper"](client_id=f"fedavg5-{c}", class_weights=cw)
    global_model = R["SmartGridModelWrapper"](client_id="fedavg5-global")
    is_buf = buffer_mask(list(global_model.model.state_dict().keys()))
    for _ in range(rounds):
        w_g = global_model.get_weights()
        ws, counts = [], []
        for c in names:
            clients[c].set_weights(w_g)
            clients[c].fit(train_sets[c]["X"], y_used[c], epochs=local_epochs,
                           batch_size=R["LOCAL_BATCH_SIZE"], verbose=False)
            w = clients[c].get_weights()
            if c in malicious and attack == "label_flip_scaled":
                w = boost_update(w_g, w, is_buf, gamma)
            ws.append(w); counts.append(len(train_sets[c]["X"]))
        global_model.set_weights(aggregate(defence, w_g, ws, counts, is_buf))
    return global_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--n_malicious", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--restore_after", type=int, default=30)
    ap.add_argument("--attacks", nargs="+", default=["label_flip", "label_flip_scaled"])
    ap.add_argument("--defences", nargs="+", default=["fedavg", "clip", "median", "trimmed"])
    a = ap.parse_args()

    import scripts.revision_common as rc
    R = {k: getattr(rc, k) for k in ["CLIENTS", "LOCAL_BATCH_SIZE", "SmartGridModelWrapper", "set_global_seed",
                                     "compute_class_weights", "predict_proba", "metric_block", "calibrate_threshold"]}
    data = rc.load_data()
    meta = json.load(open(META))
    train_sets = build_clients5(data, meta, R["CLIENTS"])
    print("five training clients:")
    for c, d in train_sets.items():
        print(f"  {c}: rows={len(d['y']):,} attack_rows={int(d['y'].sum()):,}")
    names = sorted(train_sets)
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(RUNS_CSV):
        old = pd.read_csv(RUNS_CSV)
        done = {(r.attack, r.defence, int(r.seed), int(r.n_malicious)) for r in old.itertuples()}
    plan = [("none", d, 0) for d in a.defences] + \
           [(at, d, k) for k in a.n_malicious for at in a.attacks for d in a.defences]
    for seed in a.seeds:
        for attack, defence, k in plan:
            if (attack, defence, seed, k) in done:
                print("skip", attack, defence, seed, k); continue
            mal = set(np.random.RandomState(seed * 100 + k).choice(names, k, replace=False)) if k else set()
            t0 = time.time()
            model = train_5c(train_sets, a.rounds, a.local_epochs, seed, mal, attack, defence, a.gamma, R)
            res = evaluate_run(model, data, R, a.restore_after)
            row = dict(attack=attack, defence=defence, seed=seed, n_malicious=k, malicious="+".join(sorted(mal)) or "none",
                       gamma=a.gamma, rounds=a.rounds, local_epochs=a.local_epochs, restore_after=a.restore_after,
                       seconds=round(time.time() - t0, 1), **res)
            pd.DataFrame([row]).to_csv(RUNS_CSV, mode="a", header=not os.path.exists(RUNS_CSV), index=False)
            print(f"done {attack}/{defence}/k={k}/seed{seed} mal={row['malicious']} in {row['seconds']}s "
                  f"recall={res['attack_recall']:.4f} episodes={res['episode_detection_rate']:.3f}", flush=True)
    runs = pd.read_csv(RUNS_CSV)
    skip = ("attack", "defence", "seed", "malicious", "n_malicious", "gamma", "rounds", "local_epochs",
            "restore_after", "seconds")
    num = [c for c in runs.columns if c not in skip]
    summ = runs.groupby(["attack", "n_malicious", "defence"])[num].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(summ.reset_index().to_string())


if __name__ == "__main__":
    main()
