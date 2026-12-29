"""AC model of a MATPOWER case: batched Newton power flow and all meter readings."""
import re

import numpy as np

from certgrid.grid import Grid, mat
from certgrid.paths import CASES, SETTINGS


class ACGrid(Grid):
    def __init__(self, path=CASES / SETTINGS["file"]):
        super().__init__(path)
        text = open(path).read()
        bus, gen, br = mat(text, "bus"), mat(text, "gen"), mat(text, "branch")
        br = br[br[:, 10] > 0]
        tap = np.where(br[:, 8] > 0, br[:, 8], 1.0) * np.exp(1j * np.pi / 180 * br[:, 9])
        ys, bc = 1 / (br[:, 2] + 1j * br[:, 3]), 1j * br[:, 4] / 2
        self.ytt, self.yff = ys + bc, (ys + bc) / abs(tap) ** 2
        self.yft, self.ytf = -ys / np.conj(tap), -ys / tap
        n, F, T = self.n, self.F, self.T
        Y = np.zeros((n, n), complex)
        np.add.at(Y, (F, F), self.yff)
        np.add.at(Y, (T, T), self.ytt)
        np.add.at(Y, (F, T), self.yft)
        np.add.at(Y, (T, F), self.ytf)
        Y[np.arange(n), np.arange(n)] += (bus[:, 4] + 1j * bus[:, 5]) / self.base
        self.Y, self.qd = Y, bus[:, 3] / self.base
        ids = {int(b): i for i, b in enumerate(bus[:, 0])}
        self.vset = np.ones(n)
        for g in gen:
            self.vset[ids[int(g[0])]] = g[5]
        self.gens = np.array(sorted(ids[int(g[0])] for g in gen))
        self.pq = np.array([i for i in range(n) if i not in set(self.gens)])
        # meters: V, P and Q at each bus; P and Q at both ends of each line
        L = self.L
        self.owner = np.r_[self.dom, self.dom, self.dom, self.dom[F], self.dom[T], self.dom[F], self.dom[T]]
        ends = [f"{F[k]+1}_{T[k]+1}" for k in range(L)]
        rev = [f"{T[k]+1}_{F[k]+1}" for k in range(L)]
        b = [str(i + 1) for i in range(n)]
        self.names = ([f"V_bus{x}" for x in b] + [f"P_bus{x}" for x in b] + [f"Q_bus{x}" for x in b]
                      + [f"P_line{x}" for x in ends] + [f"P_line{x}" for x in rev]
                      + [f"Q_line{x}" for x in ends] + [f"Q_line{x}" for x in rev])
        self.sigma = np.r_[np.full(n, 0.002), np.full(2 * n + 4 * L, 0.01)]  # per unit; 0.01 = 1 MW or 1 MVAr

    def solve(self, P, Q, iters=12):
        """P, Q: net injections (batch, n) in per unit; P at the slack and Q at generators are ignored."""
        B, n = P.shape
        ns, pq = np.array(self.ns), self.pq
        th, vm = np.zeros((B, n)), np.tile(self.vset, (B, 1))
        G, S = self.Y.real, self.Y.imag
        d = np.arange(n)
        for _ in range(iters):
            dt = th[:, :, None] - th[:, None, :]
            c, s = np.cos(dt), np.sin(dt)
            a, b = G * c + S * s, G * s - S * c
            vv = vm[:, :, None] * vm[:, None, :]
            p, q = vm * (a @ vm[:, :, None])[..., 0], vm * (b @ vm[:, :, None])[..., 0]
            miss = np.concatenate([(P - p)[:, ns], (Q - q)[:, pq]], 1)
            if abs(miss).max() < 1e-9:
                return vm, th
            H, N, J, M = vv * b, vm[:, :, None] * a, -vv * a, vm[:, :, None] * b
            H[:, d, d] = -q - S[d, d] * vm**2
            N[:, d, d] = p / vm + G[d, d] * vm
            J[:, d, d] = p - G[d, d] * vm**2
            M[:, d, d] = q / vm - S[d, d] * vm
            top = np.concatenate([H[:, ns][:, :, ns], N[:, ns][:, :, pq]], 2)
            low = np.concatenate([J[:, pq][:, :, ns], M[:, pq][:, :, pq]], 2)
            x = np.linalg.solve(np.concatenate([top, low], 1), miss[..., None])[..., 0]
            th[:, ns] += x[:, : len(ns)]
            vm[:, pq] += x[:, len(ns):]
        raise RuntimeError("power flow did not converge")

    def readings(self, vm, th):
        """Noise-free readings of every meter, in the order of self.names."""
        V = vm * np.exp(1j * th)
        s = V * np.conj(V @ self.Y.T)
        vf, vt = V[:, self.F], V[:, self.T]
        sf = vf * np.conj(self.yff * vf + self.yft * vt)
        st = vt * np.conj(self.ytf * vf + self.ytt * vt)
        return np.concatenate([vm, s.real, s.imag, sf.real, st.real, sf.imag, st.imag], 1)

    def interior(self, C):
        """Buses of C whose neighbours are all in C: only meters in C can see their state."""
        inside = np.isin(self.dom, C)
        bad = ~inside
        for f, t in zip(self.F, self.T):
            bad[f] |= not inside[t]
            bad[t] |= not inside[f]
        return np.where(~bad)[0]
