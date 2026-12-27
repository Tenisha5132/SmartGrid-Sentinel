"""Prototype of the f-compromise certified action gate (DC model, line-opening actions).

A domain is the unit of trust: a compromised domain can report any value on all of its meters.
For every set C of at most f domains, `prep` builds the states consistent with the meters outside C,
bounded meter noise, and an independent injection schedule. An action is released only if it keeps
every line within its rating for every state in every non-empty region.
"""
import itertools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.stats import chi2

SIGMA = 0.01  # meter noise, per unit
KAPPA = 5.0   # noise is bounded by KAPPA * SIGMA


class Gate:
    def __init__(self, grid, delta, sigma=SIGMA):
        # One flow meter per line (from end) and one injection meter per bus.
        n = grid.n + grid.L
        self.g, self.delta, self.sigma = grid, delta, sigma
        self.H, self.own = grid.H[:n], grid.own[:n]
        self.eps = KAPPA * sigma
        self.W = np.linalg.pinv(self.H)
        self.bdd = np.sqrt(chi2.ppf(0.99, self.H.shape[0] - self.H.shape[1])) * sigma
        self.Bb, self.Bf = grid.Bb[:, grid.ns], grid.Bf[:, grid.ns]

    @staticmethod
    def _lp(c, A, b):
        return linprog(c, A_ub=A, b_ub=b, bounds=(None, None), method="highs")

    def operating_point(self, rng, lo=0.75, hi=0.95):
        """Random load level with no base-case overload, plus the injection schedule band."""
        g = self.g
        for _ in range(500):
            scale = rng.uniform(lo, hi)
            p = g.pg * scale - g.pd * scale * (1 + rng.normal(0, 0.05, g.n))
            p[g.slack] -= p.sum()
            flow = g.PTDF @ p
            if (abs(flow) <= g.rate).all():
                break
        else:
            raise RuntimeError("no operating point without a base-case overload")
        size, mid = (abs(g.pd) + abs(g.pg)) * scale, (g.pg - g.pd) * scale
        mid[g.slack] = p[g.slack]
        low, high = mid - self.delta * size, mid + self.delta * size
        fixed = (abs(g.pd) + abs(g.pg) + g.gmax) == 0
        low[fixed] = high[fixed] = 0
        low[g.slack] -= 0.3 * size[g.slack]
        high[g.slack] += 0.3 * size[g.slack]
        theta = g.X @ p
        theta = (theta - theta[g.slack])[g.ns]
        # The soundness claim assumes the true injection lies in the schedule band.
        return theta, flow, np.minimum(low, p), np.maximum(high, p)

    def measure(self, theta, rng):
        noise = np.clip(rng.normal(0, self.sigma, len(self.H)), -self.eps, self.eps)
        return self.H @ theta + noise

    def unsafe(self, flow, k, margin=1.0):
        g = self.g
        return bool((abs(flow + g.LODF[:, k] * flow[k]) > g.rate * margin + 1e-9).any())

    def baseline(self, z, k, margin=1.0):
        """Least-squares estimate, chi-square bad-data test, then a power-flow check."""
        theta = self.W @ z
        return np.linalg.norm(z - self.H @ theta) <= self.bdd and not self.unsafe(self.Bf @ theta, k, margin)

    def prep(self, z, C, low, high):
        """Region of states consistent with C compromised, or None if C is refuted."""
        g, honest = self.g, ~np.isin(self.own, C)
        Hh, Bb = sp.csr_matrix(self.H[honest]), sp.csr_matrix(self.Bb)
        A = sp.vstack([Hh, -Hh, Bb, -Bb]).tocsr()
        b = np.r_[z[honest] + self.eps, -z[honest] + self.eps, high, -low]
        status = self._lp(np.zeros(A.shape[1]), A, b).status
        if status == 2:
            return None
        if status != 0:
            raise RuntimeError(f"feasibility LP failed with status {status}")
        lo, hi = z[g.n:] - self.eps, z[g.n:] + self.eps
        for j in np.where(np.isin(g.dom[g.F], C))[0]:
            a, c = self._lp(self.Bf[j], A, b), self._lp(-self.Bf[j], A, b)
            lo[j] = a.fun if a.status == 0 else -np.inf
            hi[j] = -c.fun if c.status == 0 else np.inf
        return A, b, lo, hi

    def region_allows(self, region, k):
        g = self.g
        A, b, lo, hi = region
        d = g.LODF[:, k]
        low = lo + np.minimum(d * lo[k], d * hi[k])
        high = hi + np.maximum(d * lo[k], d * hi[k])
        for j in np.where(~(np.maximum(high, -low) <= g.rate))[0]:  # interval test failed: solve exactly
            if j == k:
                continue
            for sign in (1, -1):
                r = self._lp(-sign * (self.Bf[j] + d[j] * self.Bf[k]), A, b)
                if r.status != 0 or -r.fun > g.rate[j]:
                    return False
        return True

    def certify(self, z, k, sets, low, high, cache):
        for C in sets:
            if C not in cache:
                cache[C] = self.prep(z, C, low, high)
            if cache[C] is not None and not self.region_allows(cache[C], k):
                return False
        return True

    def hidden_directions(self, C):
        """State changes that no meter outside C can see."""
        _, s, V = np.linalg.svd(self.H[~np.isin(self.own, C)])
        return V[np.sum(s > 1e-6):].T

    def spoof(self, theta, C, k, low, high, margin):
        """Attacker: a fake state, invisible outside C, under which opening line k looks safe."""
        g, N = self.g, self.hidden_directions(C)
        if N.shape[1] == 0:
            return None
        r = np.where(np.isfinite(g.rate) & (np.arange(g.L) != k))[0]
        M = self.Bf[r] + g.LODF[r, k][:, None] * self.Bf[k]
        A = np.vstack([M, -M, self.Bb, -self.Bb])
        b = np.r_[margin * g.rate[r], margin * g.rate[r], high, -low] - A @ theta
        q = self._lp(np.zeros(N.shape[1]), A @ N, b)
        return theta + N @ q.x if q.status == 0 else None


def compromise_sets(f, domains=10):
    return list(itertools.combinations(range(domains), f))
