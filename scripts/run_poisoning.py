"""
Poisoning study on the existing 3-client, episode-disjoint, temporal HAI setup.
Everything is computed from real training runs; nothing is estimated.

Threat model: one compromised FL participant that follows the protocol but poisons its
local training (label flipping, optionally boosting its update). Server and aggregator
are honest. The attacker wants the global detector to miss real attacks.

  attacks : none | label_flip (all Attack rows relabelled Normal) |
            label_flip_scaled (same, and its update is multiplied by --gamma)
  defences: fedavg | clip (norm-clip each update to the median update norm) | median
            (coordinate-wise median; with 3 clients it tolerates 1 bad update)

Per run it reports pooled test metrics at argmax, episode detection, and the full-timeline
response metrics (rule 1/1, restore_after fixed IN ADVANCE, never tuned on test).

Run from repo root:
  python3 scripts/run_poisoning.py --seeds 42            # quick pass first
  python3 scripts/run_poisoning.py --seeds 42 1 2        # full study (resumes if interrupted)
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT_DIR = "results/poisoning"
RUNS_CSV = os.path.join(OUT_DIR, "runs.csv")
BUFFER_KEYS = ("running_mean", "running_var", "num_batches_tracked")


# ---------------------------------------------------------------- pure functions (unit-tested)
def buffer_mask(keys):
    return [any(b in k for b in BUFFER_KEYS) for k in keys]


def poison_labels(y, attack):
    y = np.asarray(y).copy()
    if attack in ("label_flip", "label_flip_scaled"):
        y[y == 1] = 0
    return y


def boost_update(w_global, w_client, is_buf, gamma):
    """w_g + gamma*(w_c - w_g) on learnable parameters only; buffers left unchanged."""
    out = []
    for g, c, b in zip(w_global, w_client, is_buf):
        if b:
            out.append(c)
        else:
            out.append((g.astype(np.float64) + gamma * (c.astype(np.float64) - g.astype(np.float64))).astype(g.dtype))
    return out


def wavg(weight_list, counts):
    """Same arithmetic as revision_common.aggregate_fedavg."""
    total = float(sum(counts))
    agg = []
    for li in range(len(weight_list[0])):
        layer = np.zeros_like(weight_list[0][li], dtype=np.float64)
        for w, n in zip(weight_list, counts):
            layer += w[li].astype(np.float64) * (n / total)
        agg.append(layer.astype(weight_list[0][li].dtype))
    return agg


def update_norms(w_global, weight_list, is_buf):
    norms = []
    for w in weight_list:
        sq = 0.0
        for g, c, b in zip(w_global, w, is_buf):
            if not b:
                sq += float(((c.astype(np.float64) - g.astype(np.float64)) ** 2).sum())
        norms.append(np.sqrt(sq))
    return norms


def aggregate(defence, w_global, weight_list, counts, is_buf):
    if defence == "fedavg":
        return wavg(weight_list, counts)
    if defence == "median":
        out = []
        for li in range(len(w_global)):
            stack = np.stack([w[li].astype(np.float64) for w in weight_list])
            out.append(np.median(stack, axis=0).astype(w_global[li].dtype))
        return out
    if defence == "clip":
        norms = update_norms(w_global, weight_list, is_buf)
        bound = float(np.median(norms))
        clipped = []
        for w, nrm in zip(weight_list, norms):
            f = min(1.0, bound / max(nrm, 1e-12))
            cw = []
            for g, c, b in zip(w_global, w, is_buf):
                if b:
                    cw.append(c)
                else:
                    cw.append((g.astype(np.float64) + f * (c.astype(np.float64) - g.astype(np.float64))).astype(g.dtype))
            clipped.append(cw)
        return wavg(clipped, counts)
    raise ValueError(defence)


# ---------------------------------------------------------------- training / evaluation (needs torch + repo)
def train_attacked_fedavg(splits, rounds, local_epochs, seed, malicious, attack, defence, gamma, R):
    # Mirrors scripts/revision_common.train_fedavg (same seed handling, same creation order).
    CLIENTS, LOCAL_BATCH_SIZE = R["CLIENTS"], R["LOCAL_BATCH_SIZE"]
    Wrapper = R["SmartGridModelWrapper"]
    R["set_global_seed"](seed)
    clients, y_used = {}, {}
    for c in CLIENTS:
        y = splits[c]["train"]["y"]
        y_used[c] = poison_labels(y, attack) if c == malicious else y
        cw = R["compute_class_weights"](y_used[c], 1.0)       # exponent 1.0, as in fedavg_class_weights
        clients[c] = Wrapper(client_id=f"fedavg-{c}", class_weights=cw)
    global_model = Wrapper(client_id="fedavg-global")
    is_buf = buffer_mask(list(global_model.model.state_dict().keys()))
    for _ in range(rounds):
        w_g = global_model.get_weights()
        ws, counts = [], []
        for c in CLIENTS:
            tr = splits[c]["train"]
            clients[c].set_weights(w_g)
            clients[c].fit(tr["X"], y_used[c], epochs=local_epochs, batch_size=LOCAL_BATCH_SIZE, verbose=False)
            w = clients[c].get_weights()
            if c == malicious and attack == "label_flip_scaled":
                w = boost_update(w_g, w, is_buf, gamma)
            ws.append(w)
            counts.append(len(tr["X"]))
        global_model.set_weights(aggregate(defence, w_g, ws, counts, is_buf))
    return global_model


def evaluate_run(model, data, R, restore_after):
    from episode_response_eval import evaluate_group, attack_episodes
    CLIENTS = R["CLIENTS"]
    splits = data["splits"]
    thr_dt, _ = R["calibrate_threshold"](model, data["X_val"], data["y_val"])
    rows, ys, rs = [], [], []
    for c in CLIENTS:
        y = splits[c]["test"]["y"]
        risk = 1.0 - R["predict_proba"](model, splits[c]["test"]["X"])[:, 0]
        rows.append(pd.DataFrame({"client": c, "ts": np.arange(len(y)), "y_true": y, "risk": risk, "thr_argmax": 0.5, "thr_dt": thr_dt}))
        ys.append(y); rs.append(risk)
    g = pd.concat(rows, ignore_index=True)
    y, risk = np.concatenate(ys), np.concatenate(rs)
    blk = R["metric_block"](y, (risk > 0.5).astype(np.int64), risk)
    ep = evaluate_group(g, 1, 1, restore_after, 0, 1.0, "thr_argmax")
    blk_dt = R["metric_block"](y, (risk > thr_dt).astype(np.int64), risk)
    ep_dt = evaluate_group(g, 1, 1, restore_after, 0, 1.0, "thr_dt")
    return dict(
        attack_precision=blk["per_class"]["Attack"]["precision"], attack_recall=blk["per_class"]["Attack"]["recall"],
        attack_f1=blk["per_class"]["Attack"]["f1"], pr_auc=blk["pr_auc"],
        episode_detection_rate=ep["episode_detection_rate"], mean_detect_delay_s=ep["mean_detect_delay_s"],
        false_isolations_per_hour=ep["false_isolations_per_hour"], normal_downtime_pct=ep["normal_downtime_pct"],
        downtime_pct=ep["downtime_pct"], dt_threshold=float(thr_dt),
        dt_attack_precision=blk_dt["per_class"]["Attack"]["precision"],
        dt_attack_recall=blk_dt["per_class"]["Attack"]["recall"],
        dt_attack_f1=blk_dt["per_class"]["Attack"]["f1"],
        dt_episode_detection_rate=ep_dt["episode_detection_rate"],
        dt_mean_detect_delay_s=ep_dt["mean_detect_delay_s"],
        dt_false_isolations_per_hour=ep_dt["false_isolations_per_hour"],
        dt_normal_downtime_pct=ep_dt["normal_downtime_pct"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--malicious", default="client_A")
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--restore_after", type=int, default=30)
    ap.add_argument("--attacks", nargs="+", default=["none", "label_flip", "label_flip_scaled"])
    ap.add_argument("--defences", nargs="+", default=["fedavg", "clip", "median"])
    a = ap.parse_args()

    import scripts.revision_common as rc
    R = {k: getattr(rc, k) for k in ["CLIENTS", "LOCAL_BATCH_SIZE", "SmartGridModelWrapper", "set_global_seed",
                                     "compute_class_weights", "predict_proba", "metric_block", "calibrate_threshold"]}
    data = rc.load_data()
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(RUNS_CSV):
        old = pd.read_csv(RUNS_CSV)
        done = {(r.attack, r.defence, int(r.seed), r.malicious) for r in old.itertuples()}
    for seed in a.seeds:
        for attack in a.attacks:
            for defence in a.defences:
                mal = "none" if attack == "none" else a.malicious
                if (attack, defence, seed, mal) in done:
                    print("skip", attack, defence, seed); continue
                t0 = time.time()
                model = train_attacked_fedavg(data["splits"], a.rounds, a.local_epochs, seed, mal, attack,
                                              defence, a.gamma, R)
                res = evaluate_run(model, data, R, a.restore_after)
                row = dict(attack=attack, defence=defence, seed=seed, malicious=mal, gamma=a.gamma,
                           rounds=a.rounds, local_epochs=a.local_epochs, restore_after=a.restore_after,
                           seconds=round(time.time() - t0, 1), **res)
                pd.DataFrame([row]).to_csv(RUNS_CSV, mode="a", header=not os.path.exists(RUNS_CSV), index=False)
                print(f"done {attack}/{defence}/seed{seed} in {row['seconds']}s  recall={res['attack_recall']:.4f} "
                      f"episodes={res['episode_detection_rate']:.3f}", flush=True)
                if attack == "none" and defence == "fedavg":     # reproducibility check vs saved experiment
                    try:
                        ref = pd.read_csv("results/sceecs_metrics_per_seed.csv")
                        ref = ref[(ref.method == "fedavg_class_weights") & (ref.seed == seed) &
                                  (ref.operating_point == "argmax")].iloc[0]
                        print(f"  reproducibility: attack_recall new={res['attack_recall']:.6f} "
                              f"saved={ref.attack_recall:.6f}  diff={res['attack_recall'] - ref.attack_recall:+.6f}")
                    except Exception as e:
                        print("  (could not compare with saved metrics:", e, ")")
    runs = pd.read_csv(RUNS_CSV)
    num = [c for c in runs.columns if c not in ("attack", "defence", "seed", "malicious", "gamma", "rounds",
                                                 "local_epochs", "restore_after", "seconds")]
    summ = runs.groupby(["attack", "defence"])[num].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(summ.reset_index().to_string())


if __name__ == "__main__":
    main()
