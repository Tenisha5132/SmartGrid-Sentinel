"""Physics: the grid, the day-ahead schedule region, and the linear model around the planned AC solution."""
from contextlib import contextmanager
from functools import cached_property

import networkx as nx
import numpy as np
import pandas as pd

from certgrid.acgrid import ACGrid
from certgrid.paths import DATA, SETTINGS

LOSS = SETTINGS["loss"]                           # planned generation over planned load
g = ACGrid()
g.vset = g.vset + SETTINGS["setpoint"]
g.rate = 0.85 * g.rate                            # derated lines, so that some switching is harmful at high load
RATED = np.isfinite(g.rate)                       # the 89-bus case gives limits for 77 of 210 lines; the others are not checked
n, L, NS = g.n, g.L, np.array(g.ns)
QF = np.divide(g.qd, g.pd, out=np.zeros(n), where=g.pd != 0)
VLIM = 0.1                                        # voltage must stay within 1 +- VLIM per unit
SHARE = g.pg / g.pg.sum()
LINES = np.where(~g.bridge)[0]
SIG, KAP, FAC, TOL = 0.01, 5.0, 1.25, 1e-6        # meter noise (p.u.), noise bound, calibration factor, LP tolerance
MARGIN = 1.25                                     # schedule region, as a multiple of the training range (set on validation)
OWN = np.r_[g.dom, g.dom[g.F], g.dom[g.T]]        # owner of each MW reading: injections, from-ends, to-ends
COLS = np.r_[n:2 * n, 3 * n:3 * n + 2 * L]
AT_F, AT_T = np.eye(n)[g.F].T, np.eye(n)[g.T].T
ADM = ("yff", "yft", "ytf", "ytt")


def load_data(seed):
    d = DATA / f"seed_{seed}"
    lab, sch, tru = (pd.read_parquet(f"{d}/{x}.parquet") for x in ("labels", "schedule", "truth"))
    pick = lambda df, q: df[[f"{q}_bus{i+1}" for i in range(n)]].values.astype(float)
    r = g.readings(pick(tru, "V"), pick(tru, "angle_rad"))
    P, normal = r[:, n:2 * n], lab.kind.values == "normal"
    part = {q: np.where((lab.split.values == q) & normal)[0] for q in ("train", "test")}
    # The dataset's band covers 99.9% of training steps per bus, and the proof needs all of them. The schedule region is
    # therefore refitted: deviations from the plan, in band units, must stay within MARGIN times the training range at
    # every bus and along every principal direction. The directions capture that areas move together.
    low, high = pick(sch, "P_low"), pick(sch, "P_high")
    mid, half = (low + high) / 2, (high - low) / 2
    moves = half[0] > 1e-3
    u = ((P - mid)[:, moves] / half[:, moves])[part["train"]]
    c = u.mean(0)
    V = np.linalg.eigh(np.cov((u - c).T))[1]
    y = (u - c) @ V
    shape = dict(moves=moves, c=c, V=V, lo=MARGIN * y.min(0) - 1e-4, hi=MARGIN * y.max(0) + 1e-4)
    blo, bhi = np.zeros(n), np.zeros(n)
    blo[moves], bhi[moves] = c + MARGIN * (u.min(0) - c), c + MARGIN * (u.max(0) - c)
    return dict(plan=pick(sch, "P_plan"), low=mid + blo * half - 1e-5, high=mid + bhi * half + 1e-5, mid=mid, half=half, shape=shape,
                P=P, Q=r[:, 2 * n:3 * n], **part)


def planned_load(plan):
    """The generator writes plan = LOSS * share * total load - load, so the plan's sum gives the total."""
    return LOSS * SHARE * (plan.sum(-1, keepdims=True) / (LOSS - 1)) - plan


@contextmanager
def without(out):
    """Grid with the lines in `out` open."""
    Y0, keep, Y = g.Y, {a: getattr(g, a) for a in ADM}, g.Y.copy()
    for k in out:
        f, t = g.F[k], g.T[k]
        Y[f, f] -= g.yff[k]; Y[t, t] -= g.ytt[k]; Y[f, t] -= g.yft[k]; Y[t, f] -= g.ytf[k]
    g.Y = Y
    for a in ADM:
        b = keep[a].copy()
        b[list(out)] = 0
        setattr(g, a, b)
    try:
        yield
    finally:
        g.Y = Y0
        for a in ADM:
            setattr(g, a, keep[a])


def connected(out):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((g.F[k], g.T[k]) for k in range(L) if k not in out)
    return nx.is_connected(G)


class Linear:
    """MW readings as affine functions of the angle deviation x from the AC solution of the plan."""

    def __init__(self, vm, th, r, Y=None):
        self.vm, self.th, self.Y = vm, th, g.Y if Y is None else Y
        F, T = g.F, g.T
        d, vv = th[F] - th[T], vm[F] * vm[T]
        a, b = np.real(1j * np.conj(g.yft) * vv * np.exp(1j * d)), np.real(-1j * np.conj(g.ytf) * vv * np.exp(-1j * d))
        A = g.A[:, NS]
        self.Jf, self.Jt = a[:, None] * A, b[:, None] * A
        self.J = AT_F @ self.Jf + AT_T @ self.Jt
        self.H = np.vstack([self.J, self.Jf, self.Jt])
        self.z0, self.th0 = r[COLS], th
        self.inj0, self.pf0 = self.z0[:n], self.z0[n:n + L]
        q = r[3 * n + 2 * L:]
        self.q = np.maximum(abs(q[:L]), abs(q[L:]))    # planned MVAr at the worse line end

    @cached_property
    def K(self):
        """Injection deviation (slack removed) to line flow."""
        return self.Jf @ np.linalg.inv(self.J[NS])

    @cached_property
    def KV(self):
        """Injection deviation (slack removed) to bus voltage. Load MVAr moves with load MW at the bus's own ratio."""
        V, d = self.vm * np.exp(1j * self.th), np.arange(n)
        I, E = self.Y @ V, V / self.vm
        dth = 1j * V[:, None] * np.conj(np.diag(I) - self.Y * V[None])        # power against angle and against voltage
        dvm = V[:, None] * np.conj(self.Y * E[None])
        dvm[d, d] += np.conj(I) * E
        a, b = NS, g.pq
        M = np.block([[dth.real[np.ix_(a, a)], dvm.real[np.ix_(a, b)]], [dth.imag[np.ix_(b, a)], dvm.imag[np.ix_(b, b)]]])
        rhs = np.vstack([np.eye(n)[a][:, NS], (np.eye(n) * QF)[b][:, NS]])
        K = np.zeros((n, len(NS)))
        K[b] = np.linalg.solve(M, rhs)[len(a):]
        return K

    def flow(self, dp):
        return self.pf0 + self.Jf @ np.linalg.solve(self.J[NS], dp)

    def x(self, th):
        return ((th - th[..., [g.slack]]) - (self.th0 - self.th0[g.slack]))[..., NS]
