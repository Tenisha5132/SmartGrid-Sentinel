"""Federated detector, ten area clients, with poisoning."""
import numpy as np
from sklearn.metrics import average_precision_score

from certgrid.features import KINDS

HID, ROUNDS, LR, BS, LOCAL = 48, 40, 0.02, 128, 40


def init(rng, m):
    s = [(m, HID), (HID, HID), (HID, 1)]
    return np.concatenate([np.r_[(rng.normal(size=a * b) * np.sqrt(2 / a)), np.zeros(b)] for a, b in s]).astype("float32")


def unpack(w, m):
    out, i = [], 0
    for a, b in [(m, HID), (HID, HID), (HID, 1)]:
        out += [w[i:i + a * b].reshape(a, b), w[i + a * b:i + a * b + b]]
        i += a * b + b
    return out


def forward(w, x):
    A, a, B, b, C, c = unpack(w, x.shape[1])
    h = np.maximum(x @ A + a, 0)
    k = np.maximum(h @ B + b, 0)
    return h, k, (k @ C + c)[:, 0]


def score(w, X):
    return np.stack([forward(w, X[:, d])[2] for d in range(10)], 1)


def local(w, x, y, rng):
    """Local training: SGD with momentum on class-balanced minibatches. Returns the update."""
    w0, w, v = w, w.copy(), np.zeros_like(w)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(LOCAL):
        q = rng.choice(neg, BS) if len(pos) == 0 else np.r_[rng.choice(pos, BS // 2), rng.choice(neg, BS // 2)]
        xb, yb = x[q], y[q]
        h, k, o = forward(w, xb)
        e = ((1 / (1 + np.exp(-np.clip(o, -60, 60))) - yb) / len(q))[:, None].astype("float32")
        _, _, B, _, C, _ = unpack(w, x.shape[1])
        gk = (e @ C.T) * (k > 0)
        gh = (gk @ B.T) * (h > 0)
        gr = np.concatenate([(xb.T @ gh).ravel(), gh.sum(0), (h.T @ gk).ravel(), gk.sum(0), (k.T @ e).ravel(), e.sum(0)])
        gr *= min(1, 5 / (np.linalg.norm(gr) + 1e-9))
        v = 0.9 * v + gr
        w -= LR * v
    return w - w0


def aggregate(U, rule, f):
    if rule == "FedAvg":
        return U.mean(0)
    if rule == "trimmed mean":
        return np.sort(U, 0)[f:len(U) - f].mean(0) if f else U.mean(0)
    if rule == "Multi-Krum":
        D = ((U[:, None] - U[None]) ** 2).sum(-1)
        s = np.sort(D, 1)[:, 1:len(U) - f - 1].sum(1)
        return U[np.argsort(s)[:len(U) - f]].mean(0)
    raise ValueError(rule)


def train(D, seed, rule, attack, bad, f):
    X, Y, tr = D["X"], D["Y"], np.where(D["split"] == 0)[0]
    rng = np.random.default_rng(1000 + seed)
    w = init(rng, X.shape[2])
    for _ in range(ROUNDS):
        U = np.stack([local(w, X[tr, d], Y[tr, d], rng) for d in range(10)])
        good = [d for d in range(10) if d not in bad]
        if attack == "label flip":        # attackers train on inverted labels
            for d in bad:
                U[d] = local(w, X[tr, d], 1 - Y[tr, d], rng)
        elif attack in ("blind", "adaptive blind"):  # teach the model that the attackers' own areas are always normal
            xb = np.concatenate([X[tr, d][Y[tr, d] == 1] for d in bad] * 1)
            for d in bad:
                xa = np.concatenate([xb, X[tr, d][Y[tr, d] == 0][: len(xb)]])
                U[d] = local(w, xa, np.zeros(len(xa), "int8"), rng)
            if attack == "blind":         # scaled so that averaging does not dilute it
                U[list(bad)] *= 10 / len(bad)
            else:                         # knows the defence: stays inside the spread of the honest updates
                mu, sd = U[good].mean(0), U[good].std(0)
                for d in bad:
                    U[d] = np.clip(U[d], mu - 1.0 * sd, mu + 1.0 * sd)
        w = w + aggregate(U, rule, f)
        if not np.isfinite(w).all():
            break
    return w


def evaluate(w, D, bad):
    X, Y, sp, kind, epi = D["X"], D["Y"], D["split"], D["kind"], D["epi"]
    te = sp == 2
    s = np.nan_to_num(score(w, X), nan=0, posinf=1e6, neginf=-1e6)
    cut = np.quantile(s[(sp == 1) & (kind == 0)], 0.999, axis=0)
    hit = s > cut
    r = {"PR-AUC": float(average_precision_score(Y[te].ravel(), s[te].ravel())),
         "false alarms per 1000": float(1000 * hit[te & (kind == 0)].mean())}
    for i, k in enumerate(KINDS[1:9], 1):
        w_ = te & (kind == i)
        c = [int((hit[q] & (Y[q] == 1)).any(1).sum() >= 3) for q in (w_ & (epi == e) for e in np.unique(epi[w_]))]
        r[k] = [sum(c), len(c)]
    # episodes that touch an attacker's area, counted caught only if that area itself is flagged
    c = [int(hit[q][:, d].sum() >= 3) for d in bad for q in (te & (epi == e) & (Y[:, d] == 1) for e in np.unique(epi[te & (Y[:, d] == 1)]))]
    r["attacker areas"] = [sum(c), len(c)]
    return r
