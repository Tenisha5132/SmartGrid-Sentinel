"""The certified gate, the simpler checks it is compared with, and the attacker's best lie.

Checker.certify is the gate. It is ordinary code: no agent output and no learned model is read here."""
import scipy.sparse as sp
from scipy.optimize import linprog

from certgrid.scenario import *


def lp(c, A, b, **kw):
    return linprog(c, A_ub=A, b_ub=b, bounds=(None, None), method="highs", options=dict(time_limit=10), **kw)      # a time-out counts as "not shown safe"


class Checker:
    """All decision rules at one state, sharing one model."""

    def __init__(self, sc, s):
        self.sc, self.s, self.m, self.kap = sc, s, sc.model(s), KAP
        self.eps, self.eta = sc.limits(s)
        self.lo, self.hi = sc.band(s)
        m, e = self.m, self.eps
        live = np.array([k not in s[0] for k in range(L)]) & RATED
        G, glo, ghi = sc.shape(s)
        ge, g0 = abs(G) @ e[:n], G @ m.inj0
        self.A0 = np.vstack([m.J, -m.J, G @ m.J, -G @ m.J, m.Jf[live], -m.Jf[live]])
        self.b0 = np.r_[self.hi + e[:n] - m.inj0, -self.lo + e[:n] + m.inj0, ghi + ge - g0, -glo + ge + g0,
                        (g.rate + e[n:n + L] - m.pf0)[live], (g.rate + e[n:n + L] + m.pf0)[live]]
        self._after, self._regions, self._volt, self._fits = {}, {}, {}, {}

    def after(self, a):
        """Affine map from x to line MW after step a, the MW limit with the error allowance, and lines worth checking."""
        if a not in self._after:
            sc, m = self.sc, self.m
            t = sc.step(self.s, a)
            eta = self.eta[a]
            if np.isinf(eta).any():
                self._after[a] = None
                return None
            m1 = sc.model(t)
            W = m1.K @ m.J[NS]
            cap = np.sqrt(np.maximum((g.rate - eta) ** 2 - m1.q ** 2, 0)) * (g.rate > eta)
            c, h = (self.lo + self.hi) / 2 - m.inj0, (self.hi - self.lo) / 2 + self.eps[:n]
            bound = abs(m1.pf0 + m1.K @ c[NS]) + abs(m1.K) @ h[NS]
            todo = [l for l in np.where(bound > cap + TOL)[0] if l not in t[0]]
            todo.sort(key=lambda l: cap[l] - abs(m1.pf0[l]))
            self._after[a] = (W, m1.pf0, m1.q, cap, todo, np.array([l not in t[0] for l in range(L)]))
        return self._after[a]

    def volt(self, a):
        """The same for bus voltages: |v0 + V x| must stay within the limit less the error allowance."""
        if a not in self._volt:
            m1 = self.sc.model(self.sc.step(self.s, a))
            self._volt[a] = m1.KV @ self.m.J[NS], m1.vm - 1, VLIM - self.sc._etav[self.s][a]
        return self._volt[a]

    def region(self, z, C):
        m, h = self.m, ~np.isin(OWN, C)
        r, bd = (z - m.z0)[h], (self.eps + self.kap * SIG)[h]
        return sp.csr_matrix(np.vstack([m.H[h], -m.H[h], self.A0])), np.r_[r + bd, -r + bd, self.b0]

    def screen(self, z, C):
        """A quick valid bound that saves most linear programs. Every reading and schedule row says r x = mid +- 1 after scaling,
        so for any weights v with v r = w, w x lies within v mid +- sum|v|. The least-squares weights are used."""
        key = (z.tobytes(), tuple(C))
        if key not in self._regions:
            m, h, e = self.m, ~np.isin(OWN, C), self.eps
            G, glo, ghi = self.sc.shape(self.s)
            g0, ge = G @ m.inj0, abs(G) @ e[:n]
            bd = np.r_[(e + self.kap * SIG)[h], (self.hi - self.lo) / 2 + e[:n], (ghi - glo) / 2 + ge]
            mid = np.r_[(z - m.z0)[h], (self.hi + self.lo) / 2 - m.inj0, (ghi + glo) / 2 - g0]
            self._regions[key] = np.linalg.pinv(np.vstack([m.H[h], m.J, G @ m.J]) / bd[:, None]), mid / bd
        return self._regions[key]

    def explained(self, z, family):
        """Some set in the family fits the readings and the schedule. If none does, an assumption is broken and nothing may be released."""
        key = z.tobytes(), tuple(map(tuple, family))
        if key not in self._fits:
            self._fits[key] = any(lp(np.zeros(len(NS)), *self.region(z, C)).status == 0 for C in family)
        return self._fits[key]

    def certify(self, z, a, family):
        """The gate: release a only if the readings can be explained and no state that fits the readings outside C overloads a line or breaks a voltage limit after a, for every C."""
        if self.after(a) is None:
            return False
        W, f0, _, cap, todo, _ = self.after(a)
        V, v0, vcap = self.volt(a)
        W, f0, cap = np.vstack([W, V]), np.r_[f0, v0], np.r_[cap, vcap]
        todo = list(todo) + [L + b for b in g.pq]
        for C in family:
            y, mid = self.screen(z, C)
            v = W[todo] @ y
            near = ~(abs(f0[todo] + v @ mid) + abs(v).sum(1) <= cap[todo] + TOL)      # a NaN goes to the solver
            if not near.any():
                continue
            A, b = self.region(z, C)
            for l in np.array(todo)[near]:
                for sg in (1, -1):
                    r = lp(-sg * W[l], A, b)
                    if r.status == 2:
                        break
                    if r.status != 0 or -r.fun + sg * f0[l] > cap[l] + TOL:
                        return False
                else:
                    continue
                break
        return self.explained(z, family)

    def estimate(self, z, drop=()):
        """Least squares on the readings that arrive, with the schedule standing in for dark areas and for areas in drop."""
        gone = self.sc.dark + tuple(drop)
        m, h = self.m, ~np.isin(OWN, gone)
        w, half = 1 / (self.eps + self.kap * SIG), np.maximum((self.hi - self.lo) / 2, 0.01)
        d = np.isin(g.dom, gone)
        A = np.vstack([m.H[h] * w[h, None], m.J[d] / half[d, None]])
        y = np.r_[((z - m.z0) * w)[h], ((self.lo + self.hi) / 2 - m.inj0)[d] / half[d]]
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        return x, float(np.linalg.norm(((z - m.z0 - m.H @ x) * w)[h]))

    def predicted(self, x, a):
        W, f0, q, _, _, inn = self.after(a)
        return float((np.hypot(f0 + W @ x, q) / g.rate)[inn].max())

    def voltage(self, x, a):
        """Predicted worst voltage deviation after a, over its limit."""
        V, v0, _ = self.volt(a)
        return float(abs(v0 + V @ x).max() / VLIM)

    def plain(self, z, a, bdd, margin=1.0, drop=()):
        if self.after(a) is None:
            return False
        x, res = self.estimate(z, drop)
        return res <= bdd and self.predicted(x, a) <= margin and self.voltage(x, a) <= 1      # the margin is on lines only

    def lie(self, a, C, margin=1.0, state=False):
        """Best lie by C: a state that no honest meter can tell from the truth and that makes step a look as safe as possible.
        Returns the change in every MW reading (state=True: in the bus angles) and the loading the lie promises."""
        if self.after(a) is None:
            return None
        m, h = self.m, ~np.isin(OWN, tuple(C) + self.sc.dark)
        x = m.x(self.sc.truth(self.s)[0])
        W, f0, q, _, _, inn = self.after(a)
        lim = np.sqrt(np.maximum((margin * g.rate) ** 2 - q ** 2, 1e-4))
        inn = inn & RATED
        N = null(m.H[h])
        if N.shape[1] == 0:
            return None
        G, base = W[inn] @ N, (f0 + W @ x)[inn]
        k = N.shape[1]
        V, v0, _ = self.volt(a)
        VN, v, cap = (V @ N)[g.pq], (v0 + V @ x)[g.pq], np.full(len(g.pq), VLIM)
        A = np.vstack([np.c_[G, -lim[inn]], np.c_[-G, -lim[inn]], np.c_[VN, -cap], np.c_[-VN, -cap], np.c_[self.A0 @ N, np.zeros(len(self.A0))]])
        b = np.r_[-base, base, -v, v, np.maximum(self.b0 - self.A0 @ x, 0)]
        r = lp(np.r_[np.zeros(k), 1.0], A, b)
        if r.status != 0:
            return None
        d = N @ r.x[:k]
        return (d if state else m.H @ d), float(r.fun)


def null(H):
    """Directions the given meters cannot see."""
    u, s, v = np.linalg.svd(H, full_matrices=True)
    return v[(s > 1e-8 * s[0]).sum():].T
